"""Vision OCR service for detecting and extracting text from scanned PDF pages."""

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import io
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from PIL import Image
import requests

from config import Config

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore[assignment]


_OCR_SYSTEM_PROMPT = (
    "You are an expert OCR document transcription engine. "
    "Transcribe ALL visible text from the provided scanned document image verbatim. "
    "Rules:\n"
    "1. Preserve exact Vietnamese diacritics, spelling, punctuation, numbers, dates, and symbols.\n"
    "2. Preserve headings and layout structure using clean Markdown.\n"
    "3. Format any visible tables as standard Markdown tables.\n"
    "4. Do NOT summarize, translate, comment, or add markdown code fences (```).\n"
    "5. Output ONLY the extracted text. If the page is blank or contains no readable text, return an empty string."
)


@dataclass
class OCRPageResult:
    """Result of text extraction or OCR for a single PDF page."""

    page: int
    text: str
    method: str  # "native_text", "nim_vision_ocr", "local_rapidocr", "failed"
    char_count: int
    elapsed_seconds: float
    error: Optional[str] = None


class VisionOCRService:
    """Detects scanned PDF pages and performs OCR via NVIDIA NIM Vision with optional local fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
        max_retries: int = 2,
    ) -> None:
        """Initializes VisionOCRService."""
        self.api_key = api_key if api_key is not None else Config.NVIDIA_API_KEY
        self.model_name = model_name or Config.OCR_MODEL_NAME
        self.base_url = (base_url or Config.NVIDIA_BASE_URL).rstrip("/")
        self.timeout = timeout if timeout is not None else Config.OCR_TIMEOUT_SECONDS
        self.max_retries = max_retries
        self._rapidocr_engine: Any = None

    @staticmethod
    def is_scanned_page(
        extracted_text: str,
        page_area: float,
        image_area: float,
        has_images: bool,
    ) -> bool:
        """Determines whether a PDF page is likely a scanned image needing OCR."""
        if not has_images:
            return False

        text_len = len(extracted_text.strip())
        if text_len < Config.OCR_MIN_TEXT_CHARS:
            return True

        coverage = (image_area / page_area) if page_area > 0 else 0.0
        if text_len < Config.OCR_HEADER_TEXT_CHARS and coverage >= Config.OCR_MIN_IMAGE_COVERAGE:
            return True

        return False

    @staticmethod
    def compute_page_image_stats(fitz_page: Any) -> Tuple[float, float, bool]:
        """Computes page area, total embedded image area, and image presence for a PyMuPDF page."""
        rect = fitz_page.rect
        page_area = float(rect.width * rect.height)
        images = fitz_page.get_images(full=True)
        has_images = len(images) > 0

        if not has_images or page_area <= 0:
            return page_area, 0.0, has_images

        total_image_area = 0.0
        seen_xrefs = set()
        for img_info in images:
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            try:
                rects = fitz_page.get_image_rects(xref)
                for img_rect in rects:
                    clipped = img_rect & rect
                    if not clipped.is_empty:
                        total_image_area += float(clipped.width * clipped.height)
            except Exception:
                continue

        return page_area, min(total_image_area, page_area), has_images

    @staticmethod
    def prepare_image_bytes(
        image_bytes: bytes, max_side: Optional[int] = None
    ) -> bytes:
        """Normalizes image mode to RGB, resizes if exceeding max_side, and encodes as PNG."""
        limit = max_side if max_side is not None else Config.OCR_MAX_IMAGE_SIDE
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            width, height = img.size
            longest = max(width, height)
            if limit > 0 and longest > limit:
                scale = limit / float(longest)
                new_size = (
                    max(1, int(round(width * scale))),
                    max(1, int(round(height * scale))),
                )
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            out_buf = io.BytesIO()
            img.save(out_buf, format="PNG")
            return out_buf.getvalue()

    @staticmethod
    def render_pdf_page_to_png(
        pdf_path: Path, page_index: int, dpi: Optional[int] = None
    ) -> bytes:
        """Renders a 0-based PDF page index to PNG bytes using PyMuPDF."""
        if fitz is None:
            raise ImportError(
                "PyMuPDF (fitz) is required to render PDF pages for OCR. "
                "Install it with: pip install pymupdf"
            )
        target_dpi = dpi if dpi is not None else Config.OCR_DPI
        with fitz.open(str(pdf_path)) as doc:
            page = doc[page_index]
            pix = page.get_pixmap(dpi=target_dpi, alpha=False)
            return pix.tobytes("png")

    def _ocr_with_nim_vision(self, image_bytes: bytes) -> str:
        """Calls NVIDIA NIM Vision chat completions endpoint to transcribe image bytes."""
        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY is required for NIM Vision OCR.")

        prepared_png = self.prepare_image_bytes(image_bytes)
        b64_img = base64.b64encode(prepared_png).decode("utf-8")
        data_url = f"data:image/png;base64,{b64_img}"

        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _OCR_SYSTEM_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 2048,
        }

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                if response.status_code == 200:
                    data = response.json()
                    content = (
                        data.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content")
                    )
                    return (content or "").strip()

                retryable = response.status_code == 429 or response.status_code >= 500
                err = RuntimeError(
                    f"NIM Vision OCR HTTP {response.status_code}: {response.text[:250]}"
                )
                last_error = err
                if not retryable or attempt >= self.max_retries:
                    raise err
            except (requests.Timeout, requests.ConnectionError) as net_err:
                last_error = net_err
                if attempt >= self.max_retries:
                    raise

            time.sleep(2 ** attempt)

        assert last_error is not None
        raise last_error

    def _ocr_with_rapidocr(self, image_bytes: bytes) -> str:
        """Optional local OCR fallback using rapidocr-onnxruntime if installed."""
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        if self._rapidocr_engine is None:
            self._rapidocr_engine = RapidOCR()

        prepared_png = self.prepare_image_bytes(image_bytes)
        result, _ = self._rapidocr_engine(prepared_png)
        if not result:
            return ""
        lines = [item[1].strip() for item in result if len(item) >= 2 and item[1]]
        return "\n".join(lines).strip()

    def ocr_image_bytes(self, image_bytes: bytes) -> Tuple[str, str]:
        """Extracts text from raw image bytes using NIM Vision, falling back locally if available."""
        nim_error: Optional[Exception] = None
        if self.api_key:
            try:
                text = self._ocr_with_nim_vision(image_bytes)
                return text, "nim_vision_ocr"
            except Exception as err:
                nim_error = err
        else:
            nim_error = ValueError("NVIDIA_API_KEY is not configured for NIM Vision OCR.")

        try:
            text = self._ocr_with_rapidocr(image_bytes)
            return text, "local_rapidocr"
        except ImportError:
            raise nim_error

    def ocr_pdf_pages(
        self,
        pdf_path: Path,
        page_numbers: List[int],
        dpi: Optional[int] = None,
        max_workers: Optional[int] = None,
        on_progress: Optional[Callable[[int, int, OCRPageResult], None]] = None,
    ) -> Dict[int, OCRPageResult]:
        """Renders target 1-based PDF pages on the main thread and runs OCR concurrently."""
        if not page_numbers:
            return {}
        if fitz is None:
            raise ImportError(
                "PyMuPDF (fitz) is required to render PDF pages for OCR. "
                "Install it with: pip install pymupdf"
            )

        target_dpi = dpi if dpi is not None else Config.OCR_DPI
        rendered_pages: Dict[int, bytes] = {}

        # PyMuPDF documents are not thread-safe: render all required pages on the main thread first.
        with fitz.open(str(pdf_path)) as doc:
            for page_num in page_numbers:
                pix = doc[page_num - 1].get_pixmap(dpi=target_dpi, alpha=False)
                rendered_pages[page_num] = pix.tobytes("png")

        results: Dict[int, OCRPageResult] = {}
        total = len(page_numbers)
        workers = min(max_workers or Config.OCR_MAX_WORKERS, total)

        def _process_single(page_num: int, png_bytes: bytes) -> OCRPageResult:
            t0 = time.time()
            try:
                text, method = self.ocr_image_bytes(png_bytes)
                return OCRPageResult(
                    page=page_num,
                    text=text,
                    method=method,
                    char_count=len(text),
                    elapsed_seconds=round(time.time() - t0, 2),
                )
            except Exception as err:
                return OCRPageResult(
                    page=page_num,
                    text="",
                    method="failed",
                    char_count=0,
                    elapsed_seconds=round(time.time() - t0, 2),
                    error=str(err),
                )

        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(_process_single, pnum, rendered_pages[pnum]): pnum
                for pnum in page_numbers
            }
            for future in as_completed(future_map):
                page_res = future.result()
                results[page_res.page] = page_res
                completed += 1
                if on_progress:
                    on_progress(completed, total, page_res)

        return results
