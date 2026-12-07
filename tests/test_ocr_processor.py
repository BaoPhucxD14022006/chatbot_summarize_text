"""Unit tests for VisionOCRService and hybrid PDF Scan OCR in DocumentExtractor."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pymupdf as fitz
from PIL import Image, ImageDraw

from src.document_processor import DocumentChunker, DocumentExtractor
from src.ocr_service import VisionOCRService


def _make_png_bytes(width: int = 600, height: int = 300, text: str = "SCAN") -> bytes:
    """Creates an in-memory PNG image for synthetic scanned PDF tests."""
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_pure_scanned_pdf(pdf_path: Path, num_pages: int = 2) -> None:
    """Creates a synthetic PDF containing only embedded scanned images (zero selectable text)."""
    doc = fitz.open()
    for idx in range(1, num_pages + 1):
        page = doc.new_page(width=595, height=842)
        png_bytes = _make_png_bytes(600, 800, f"Scanned Page {idx}")
        page.insert_image(fitz.Rect(20, 20, 575, 820), stream=png_bytes)
    doc.save(str(pdf_path))
    doc.close()


def _create_mixed_pdf(pdf_path: Path) -> None:
    """Creates a 3-page mixed PDF: Page 1 native text, Page 2 scanned image, Page 3 native text."""
    doc = fitz.open()

    # Page 1: Native selectable text (> 50 chars, no images)
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (50, 80),
        "Page 1 Native Selectable Text: This document covers quarterly financial performance and strategy.",
        fontsize=12,
    )

    # Page 2: Pure scanned image (no text layer)
    p2 = doc.new_page(width=595, height=842)
    png_bytes = _make_png_bytes(600, 800, "Scanned Table Content")
    p2.insert_image(fitz.Rect(20, 20, 575, 820), stream=png_bytes)

    # Page 3: Native selectable text (> 50 chars, no images)
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text(
        (50, 80),
        "Page 3 Native Conclusion: All targets were achieved according to the fiscal 2026 operating plan.",
        fontsize=12,
    )

    doc.save(str(pdf_path))
    doc.close()


class TestScannedPageHeuristic(unittest.TestCase):
    """Tests for VisionOCRService.is_scanned_page and image preparation."""

    def test_pure_text_page_without_images(self):
        self.assertFalse(
            VisionOCRService.is_scanned_page(
                extracted_text="A" * 200,
                page_area=500_000.0,
                image_area=0.0,
                has_images=False,
            )
        )

    def test_blank_page_without_images_not_ocred(self):
        self.assertFalse(
            VisionOCRService.is_scanned_page(
                extracted_text="",
                page_area=500_000.0,
                image_area=0.0,
                has_images=False,
            )
        )

    def test_pure_scanned_image_page(self):
        self.assertTrue(
            VisionOCRService.is_scanned_page(
                extracted_text="",
                page_area=500_000.0,
                image_area=480_000.0,
                has_images=True,
            )
        )

    def test_header_plus_large_scan_image(self):
        # Short header/watermark (< 150 chars) + large embedded image (>= 60% page area)
        self.assertTrue(
            VisionOCRService.is_scanned_page(
                extracted_text="Confidential Document - Page 2 of 10",
                page_area=500_000.0,
                image_area=400_000.0,
                has_images=True,
            )
        )

    def test_rich_text_page_with_small_figure(self):
        # Rich native text (>= 150 chars) with a small illustration should NOT trigger OCR
        self.assertFalse(
            VisionOCRService.is_scanned_page(
                extracted_text="Normal document paragraph. " * 20,
                page_area=500_000.0,
                image_area=80_000.0,
                has_images=True,
            )
        )

    def test_prepare_image_bytes_resizes_oversized_image(self):
        big_png = _make_png_bytes(width=4000, height=2000)
        resized_png = VisionOCRService.prepare_image_bytes(big_png, max_side=1000)
        with Image.open(io.BytesIO(resized_png)) as out_img:
            self.assertEqual(out_img.mode, "RGB")
            self.assertEqual(out_img.size, (1000, 500))


class TestVisionOCRServiceHTTP(unittest.TestCase):
    """Tests for VisionOCRService NIM API calls, retries, and error handling."""

    @patch("src.ocr_service.requests.post")
    def test_ocr_image_bytes_success(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Doanh thu: 150 tỷ đồng"}}]
        }
        mock_post.return_value = mock_resp

        svc = VisionOCRService(api_key="nvapi-test", model_name="nvidia/test-vl")
        text, method = svc.ocr_image_bytes(_make_png_bytes())
        self.assertEqual(text, "Doanh thu: 150 tỷ đồng")
        self.assertEqual(method, "nim_vision_ocr")
        self.assertEqual(mock_post.call_count, 1)

    @patch("src.ocr_service.time.sleep", return_value=None)
    @patch("src.ocr_service.requests.post")
    def test_ocr_image_bytes_retries_on_500_then_succeeds(self, mock_post, _mock_sleep):
        err_resp = MagicMock()
        err_resp.status_code = 500
        err_resp.text = "Internal Server Error"

        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.json.return_value = {
            "choices": [{"message": {"content": "Recovered text"}}]
        }
        mock_post.side_effect = [err_resp, ok_resp]

        svc = VisionOCRService(api_key="nvapi-test", max_retries=2)
        text, method = svc.ocr_image_bytes(_make_png_bytes())
        self.assertEqual(text, "Recovered text")
        self.assertEqual(method, "nim_vision_ocr")
        self.assertEqual(mock_post.call_count, 2)

    @patch("src.ocr_service.time.sleep", return_value=None)
    @patch("src.ocr_service.requests.post")
    def test_ocr_image_bytes_raises_on_fatal_error(self, mock_post, _mock_sleep):
        bad_resp = MagicMock()
        bad_resp.status_code = 404
        bad_resp.text = "Model Not Found"
        mock_post.return_value = bad_resp

        svc = VisionOCRService(api_key="nvapi-test", max_retries=2)
        with self.assertRaises(RuntimeError):
            svc.ocr_image_bytes(_make_png_bytes())
        # Non-retryable 404 must not retry repeatedly
        self.assertEqual(mock_post.call_count, 1)


class TestHybridPDFExtraction(unittest.TestCase):
    """End-to-end extraction tests on synthetic pure-scanned and mixed PDFs."""

    def test_pure_scanned_pdf_triggers_ocr(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "pure_scan.pdf"
            _create_pure_scanned_pdf(pdf_path, num_pages=2)

            svc = VisionOCRService(api_key="nvapi-test")

            def _fake_ocr(image_bytes: bytes):
                return "Nội dung scan trích xuất thành công", "nim_vision_ocr"

            svc.ocr_image_bytes = _fake_ocr  # type: ignore[method-assign]

            extractor = DocumentExtractor(pdf_path, enable_ocr=True, ocr_service=svc)
            text = extractor.extract()

            self.assertIn("Nội dung scan trích xuất thành công", text)
            self.assertEqual(len(extractor.pages), 2)
            self.assertEqual(extractor.extraction_stats["total_pages"], 2)
            self.assertEqual(extractor.extraction_stats["native_pages"], 0)
            self.assertEqual(extractor.extraction_stats["ocr_pages"], 2)
            self.assertEqual(extractor.extraction_stats["failed_ocr_pages"], 0)

    def test_mixed_pdf_ocrs_only_scanned_page_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "mixed.pdf"
            _create_mixed_pdf(pdf_path)

            svc = VisionOCRService(api_key="nvapi-test")
            ocr_call_count = 0

            def _fake_ocr(image_bytes: bytes):
                nonlocal ocr_call_count
                ocr_call_count += 1
                return "OCR Page 2 Scanned Table: Doanh thu 200 tỷ đồng", "nim_vision_ocr"

            svc.ocr_image_bytes = _fake_ocr  # type: ignore[method-assign]

            extractor = DocumentExtractor(pdf_path, enable_ocr=True, ocr_service=svc)
            text = extractor.extract()
            pages = extractor.extract_pages()

            # Only page 2 should trigger OCR
            self.assertEqual(ocr_call_count, 1)
            self.assertEqual([p["page"] for p in pages], [1, 2, 3])
            self.assertEqual([p["method"] for p in pages], ["native_text", "nim_vision_ocr", "native_text"])
            self.assertEqual(extractor.extraction_stats["total_pages"], 3)
            self.assertEqual(extractor.extraction_stats["native_pages"], 2)
            self.assertEqual(extractor.extraction_stats["ocr_pages"], 1)

            # Verify ordering in combined text
            idx1 = text.index("Page 1 Native Selectable Text")
            idx2 = text.index("OCR Page 2 Scanned Table")
            idx3 = text.index("Page 3 Native Conclusion")
            self.assertTrue(idx1 < idx2 < idx3)

            # Verify DocumentChunker carries extraction_method metadata
            mock_emb = MagicMock()
            mock_emb.embed_documents.side_effect = lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
            chunker = DocumentChunker(text, embedding=mock_emb)
            # Bypass SemanticChunker sentence embedding complexity by patching split_to_chunk
            chunker.split_to_chunk = lambda: [p["text"] for p in pages]  # type: ignore[method-assign]
            chunks = chunker.split_to_document_chunks(source_name="mixed.pdf", pages=pages)
            self.assertEqual(len(chunks), 3)
            self.assertEqual(chunks[0].metadata["extraction_method"], "native_text")
            self.assertEqual(chunks[1].metadata["extraction_method"], "nim_vision_ocr")
            self.assertEqual(chunks[2].metadata["extraction_method"], "native_text")

    def test_force_ocr_processes_all_pages(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "mixed_force.pdf"
            _create_mixed_pdf(pdf_path)

            svc = VisionOCRService(api_key="nvapi-test")
            ocr_call_count = 0

            def _fake_ocr(image_bytes: bytes):
                nonlocal ocr_call_count
                ocr_call_count += 1
                return f"Forced OCR output #{ocr_call_count}", "nim_vision_ocr"

            svc.ocr_image_bytes = _fake_ocr  # type: ignore[method-assign]

            extractor = DocumentExtractor(
                pdf_path, enable_ocr=True, force_ocr=True, ocr_service=svc
            )
            extractor.extract()

            self.assertEqual(ocr_call_count, 3)
            self.assertEqual(extractor.extraction_stats["ocr_pages"], 3)
            self.assertEqual(extractor.extraction_stats["native_pages"], 0)


if __name__ == "__main__":
    unittest.main()
