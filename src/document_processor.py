"""Document extraction, enriched metadata processing, and semantic chunking."""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterator, List, Optional, Union
import docx
from pypdf import PdfReader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from config import Config
from src.ocr_service import OCRPageResult, VisionOCRService

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore[assignment]


@dataclass
class DocumentChunk:
    """Enriched document chunk containing citation ID and metadata."""

    chunk_id: str  # e.g., 'C1', 'C2', ...
    content: str
    source: str
    page: int = 1
    section: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_citation_header(self) -> str:
        """Returns standard citation formatted string for LLM context."""
        page_str = f"Trang {self.page}" if self.page > 0 else "Toàn văn"
        return f"[{self.chunk_id}] (Nguồn: {self.source} | {page_str}):\n{self.content}"


@dataclass
class DocumentProfile:
    """High-level summary of the uploaded document for agent routing."""

    file_name: str
    total_chars: int
    total_chunks: int
    keywords: List[str] = field(default_factory=list)
    sample_topics: List[str] = field(default_factory=list)

    def to_prompt_context(self) -> str:
        """Serializes profile into prompt-friendly text."""
        kw_str = ", ".join(self.keywords[:8]) if self.keywords else "Không xác định"
        topics_str = "; ".join(self.sample_topics[:5]) if self.sample_topics else "Chưa phân tích"
        return (
            f"Tài liệu: {self.file_name} (Dung lượng: {self.total_chars:,} ký tự, "
            f"{self.total_chunks} đoạn phân tích). "
            f"Từ khóa chính: [{kw_str}]. Chủ đề gợi ý: [{topics_str}]."
        )


class DocumentExtractor:
    """Extracts text content and page-level metadata from documents."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

    def __init__(
        self,
        file_path: Union[str, Path],
        enable_ocr: bool = Config.OCR_ENABLED,
        force_ocr: bool = False,
        ocr_service: Optional[VisionOCRService] = None,
        on_ocr_progress: Optional[Callable[[int, int, OCRPageResult], None]] = None,
    ) -> None:
        """Initializes DocumentExtractor.

        Args:
            file_path: Path to the target document.
            enable_ocr: Whether to automatically run Vision OCR on detected scanned PDF pages.
            force_ocr: Whether to force Vision OCR on all PDF pages regardless of selectable text.
            ocr_service: Optional VisionOCRService instance (for custom config or mocking).
            on_ocr_progress: Optional callback invoked as each OCR page completes.
        """
        self.file_path = Path(file_path).resolve()
        self.file_name = self.file_path.name
        self.file_extension = self.file_path.suffix.lower()
        self.enable_ocr = enable_ocr
        self.force_ocr = force_ocr
        self.ocr_service = ocr_service
        self.on_ocr_progress = on_ocr_progress
        self.text: str = ""
        self.pages: List[Dict[str, Any]] = []
        self.extraction_stats: Dict[str, Any] = {}

        if not self.file_path.exists():
            raise FileNotFoundError(f"Tệp không tồn tại: {self.file_path}")

        if self.file_extension not in self.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(self.SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Định dạng file '{self.file_extension}' không được hỗ trợ. Chỉ hỗ trợ: {supported}"
            )

    def _read_pdf_with_pypdf(self) -> str:
        """Fallback pure-text PDF extraction using pypdf when PyMuPDF is unavailable."""
        reader = PdfReader(str(self.file_path))
        pages_text: List[str] = []
        self.pages = []

        for index, page in enumerate(reader.pages, start=1):
            content = page.extract_text()
            if content and content.strip():
                clean_content = content.strip()
                pages_text.append(clean_content)
                self.pages.append({"page": index, "text": clean_content, "method": "native_text"})

        total_pages = len(reader.pages)
        self.extraction_stats = {
            "total_pages": total_pages,
            "native_pages": len(self.pages),
            "ocr_pages": 0,
            "failed_ocr_pages": 0,
            "ocr_model": None,
        }
        return "\n\n".join(pages_text)

    def _read_pdf(self) -> str:
        """Extracts text per page from PDF using hybrid native text + Vision OCR for scanned pages."""
        if fitz is None:
            return self._read_pdf_with_pypdf()

        native_texts: Dict[int, str] = {}
        ocr_needed_pages: List[int] = []
        total_pages = 0

        # Pass 1: inspect native text and embedded image coverage per page
        with fitz.open(str(self.file_path)) as doc:
            total_pages = len(doc)
            for index, page in enumerate(doc, start=1):
                raw_text = (page.get_text("text") or "").strip()
                native_texts[index] = raw_text
                page_area, image_area, has_images = VisionOCRService.compute_page_image_stats(page)
                if self.force_ocr or (
                    self.enable_ocr
                    and VisionOCRService.is_scanned_page(
                        raw_text, page_area, image_area, has_images
                    )
                ):
                    ocr_needed_pages.append(index)

        # Pass 2: run Vision OCR on detected scanned pages
        ocr_results: Dict[int, OCRPageResult] = {}
        active_ocr_service: Optional[VisionOCRService] = None
        if ocr_needed_pages:
            active_ocr_service = self.ocr_service or VisionOCRService()
            ocr_results = active_ocr_service.ocr_pdf_pages(
                pdf_path=self.file_path,
                page_numbers=ocr_needed_pages,
                on_progress=self.on_ocr_progress,
            )

        # Merge pages in 1..N order
        pages_text: List[str] = []
        self.pages = []
        native_count = 0
        ocr_count = 0
        failed_ocr_count = 0

        for page_num in range(1, total_pages + 1):
            native_content = native_texts.get(page_num, "")
            if page_num in ocr_results:
                ocr_res = ocr_results[page_num]
                if ocr_res.method != "failed" and ocr_res.text.strip():
                    clean_content = ocr_res.text.strip()
                    pages_text.append(clean_content)
                    self.pages.append({
                        "page": page_num,
                        "text": clean_content,
                        "method": ocr_res.method,
                    })
                    ocr_count += 1
                    continue

                if ocr_res.method == "failed":
                    failed_ocr_count += 1
                # Fallback to native text if OCR failed or produced empty string
                if native_content:
                    pages_text.append(native_content)
                    self.pages.append({
                        "page": page_num,
                        "text": native_content,
                        "method": "native_text",
                    })
                    native_count += 1
            elif native_content:
                pages_text.append(native_content)
                self.pages.append({
                    "page": page_num,
                    "text": native_content,
                    "method": "native_text",
                })
                native_count += 1

        self.extraction_stats = {
            "total_pages": total_pages,
            "native_pages": native_count,
            "ocr_pages": ocr_count,
            "failed_ocr_pages": failed_ocr_count,
            "ocr_model": active_ocr_service.model_name if active_ocr_service else None,
        }
        return "\n\n".join(pages_text)

    def _read_docx(self) -> str:
        """Extracts text from DOCX paragraphs."""
        doc = docx.Document(str(self.file_path))
        paragraphs: List[str] = [
            paragraph.text.strip()
            for paragraph in doc.paragraphs
            if paragraph.text and paragraph.text.strip()
        ]
        self.pages = [{"page": 1, "text": p} for p in paragraphs]
        return "\n\n".join(paragraphs)

    def _read_plaintext(self) -> str:
        """Extracts text from plain text or markdown files."""
        content = self.file_path.read_text(encoding="utf-8", errors="ignore").strip()
        self.pages = [{"page": 1, "text": content}]
        return content

    def extract(self) -> str:
        """Reads and extracts text from the document.

        Returns:
            Extracted text content as a string.
        """
        if self.file_extension == ".pdf":
            self.text = self._read_pdf()
        elif self.file_extension == ".docx":
            self.text = self._read_docx()
        elif self.file_extension in {".txt", ".md"}:
            self.text = self._read_plaintext()
        else:
            raise ValueError(f"Định dạng file không được hỗ trợ: {self.file_extension}")

        return self.text

    def extract_pages(self) -> List[Dict[str, Any]]:
        """Returns list of pages with page numbers and text."""
        if not self.text:
            self.extract()
        return self.pages


class DocumentChunker:
    """Splits text into semantically cohesive chunks using NVIDIA Embeddings."""

    def __init__(
        self,
        text: str,
        breakpoint_threshold_amount: Optional[float] = None,
        embedding: Optional[NVIDIAEmbeddings] = None,
    ) -> None:
        """Initializes DocumentChunker."""
        self.text = text
        self.threshold = (
            breakpoint_threshold_amount
            if breakpoint_threshold_amount is not None
            else Config.CHUNK_BREAKPOINT_THRESHOLD
        )
        self.chunks: List[str] = []
        self.document_chunks: List[DocumentChunk] = []

        if embedding is not None:
            self.embedding = embedding
        else:
            if not Config.NVIDIA_API_KEY:
                raise ValueError("LỖI: NVIDIA_API_KEY chưa được cấu hình trong .env")
            self.embedding = NVIDIAEmbeddings(
                model=Config.NVIDIA_MODEL_EMBEDDING,
                nvidia_api_key=Config.NVIDIA_API_KEY,
                base_url=Config.NVIDIA_BASE_URL,
            )

    def split_to_chunk(self) -> List[str]:
        """Performs semantic chunking on the raw text.

        Returns:
            List of chunk strings.
        """
        cleaned_text = self.text.strip()
        if not cleaned_text:
            self.chunks = []
            return self.chunks

        text_splitter = SemanticChunker(
            embeddings=self.embedding,
            breakpoint_threshold_amount=self.threshold,
        )
        self.chunks = text_splitter.split_text(cleaned_text)
        return self.chunks

    def split_to_document_chunks(
        self, source_name: str = "Tài liệu", pages: Optional[List[Dict[str, Any]]] = None
    ) -> List[DocumentChunk]:
        """Performs semantic chunking and wraps into Enriched DocumentChunk instances.

        Args:
            source_name: Name of the origin document file.
            pages: Optional list of page dictionaries to map page numbers.

        Returns:
            List of structured DocumentChunk objects with citation IDs (C1, C2...).
        """
        raw_chunks = self.split_to_chunk()
        self.document_chunks = []

        for index, chunk_text in enumerate(raw_chunks, start=1):
            chunk_id = f"C{index}"
            page_num = 1
            extraction_method = "native_text"

            # Approximate page mapping if pages list provided
            if pages:
                for p in pages:
                    # If start of chunk is inside page text
                    snippet = chunk_text[:50].strip()
                    if snippet and snippet in p.get("text", ""):
                        page_num = p.get("page", 1)
                        extraction_method = p.get("method", "native_text")
                        break

            doc_chunk = DocumentChunk(
                chunk_id=chunk_id,
                content=chunk_text,
                source=source_name,
                page=page_num,
                metadata={
                    "source": source_name,
                    "chunk_id": chunk_id,
                    "page": page_num,
                    "extraction_method": extraction_method,
                },
            )
            self.document_chunks.append(doc_chunk)

        return self.document_chunks

    def generate_profile(self, file_name: str = "document") -> DocumentProfile:
        """Generates a high-level summary profile from extracted text and chunks."""
        if not self.chunks:
            self.split_to_chunk()

        top_keywords = _extract_top_keywords(self.text)
        sample_topics = [c[:80].strip() + "..." for c in self.chunks[:3]]

        return DocumentProfile(
            file_name=file_name,
            total_chars=len(self.text),
            total_chunks=len(self.chunks),
            keywords=top_keywords,
            sample_topics=sample_topics,
        )


def _extract_top_keywords(text: str, limit: int = 10) -> List[str]:
    """Extracts frequent domain keywords from text while filtering common Vietnamese stopwords."""
    words = re.findall(r"\b[A-Za-zÀ-ỹ0-9_]{4,}\b", text.lower())
    stopwords = {
        "những", "chúng", "người", "trong", "được", "không", "nhiều", "thông",
        "trình", "trường", "thời", "chính", "thực", "phần", "pháp", "điểm",
        "theo", "khác", "dưới", "trên", "giữa", "hiện", "hoặc", "cũng", "đang",
    }
    word_freq: Dict[str, int] = {}
    for w in words:
        if w not in stopwords:
            word_freq[w] = word_freq.get(w, 0) + 1
    return sorted(word_freq.keys(), key=lambda x: word_freq[x], reverse=True)[:limit]


def iter_fast_chunks(
    text: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> Iterator[str]:
    """Lazily splits text on paragraph/line/word boundaries without embedding API calls."""
    cleaned = text.strip()
    if not cleaned:
        return

    size = max(1, chunk_size if chunk_size is not None else Config.SUMMARY_CHUNK_SIZE)
    raw_overlap = chunk_overlap if chunk_overlap is not None else Config.SUMMARY_CHUNK_OVERLAP
    overlap = max(0, min(raw_overlap, size - 1)) if size > 1 else 0

    total_len = len(cleaned)
    start = 0

    while start < total_len:
        if total_len - start <= size:
            tail = cleaned[start:].strip()
            if tail:
                yield tail
            break

        window_end = start + size
        min_break = start + (size // 2)

        cut_pos = -1
        for sep in ("\n\n", "\n", " "):
            pos = cleaned.rfind(sep, min_break, window_end)
            if pos != -1:
                cut_pos = pos + len(sep) if sep != " " else pos
                break

        if cut_pos <= start:
            cut_pos = window_end

        chunk = cleaned[start:cut_pos].strip()
        if chunk:
            yield chunk

        next_start = max(cut_pos - overlap, start + 1)
        if next_start <= start:
            next_start = start + 1
        start = next_start


def build_quick_profile(
    text: str,
    file_name: str = "document",
    pages: Optional[List[Dict[str, Any]]] = None,
) -> DocumentProfile:
    """Builds a lightweight DocumentProfile locally without SemanticChunker or API calls."""
    cleaned = text.strip()
    top_keywords = _extract_top_keywords(cleaned)

    snippets: List[str] = []
    if pages:
        for p in pages[:3]:
            p_text = str(p.get("text", "")).strip()
            if p_text:
                snippets.append(p_text[:80] + "...")
    if not snippets and cleaned:
        for ch in iter_fast_chunks(cleaned):
            snippets.append(ch[:80].strip() + "...")
            if len(snippets) >= 3:
                break

    if pages:
        estimated_chunks = len(pages)
    else:
        c_size = max(1, Config.SUMMARY_CHUNK_SIZE)
        estimated_chunks = max(1, (len(cleaned) + c_size - 1) // c_size) if cleaned else 0

    return DocumentProfile(
        file_name=file_name,
        total_chars=len(text),
        total_chunks=estimated_chunks,
        keywords=top_keywords,
        sample_topics=snippets,
    )


# Aliases for backward compatibility
ExtractFile = DocumentExtractor
Chunks = DocumentChunker
