"""Unit tests for document_processor module."""

import tempfile
from pathlib import Path
import unittest
from src.document_processor import DocumentExtractor, ExtractFile


class TestDocumentExtractor(unittest.TestCase):
    """Test DocumentExtractor functionality."""

    def test_nonexistent_file(self):
        with self.assertRaises(FileNotFoundError):
            DocumentExtractor("non_existent_file.pdf")

    def test_unsupported_format(self):
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with self.assertRaises(ValueError):
                DocumentExtractor(tmp_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_read_plaintext(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write("Dòng 1: Giới thiệu\n\nDòng 2: Nội dung chính.")
            tmp_path = Path(tmp.name)

        try:
            extractor = DocumentExtractor(tmp_path)
            extracted = extractor.extract()
            self.assertIn("Giới thiệu", extracted)
            self.assertIn("Nội dung chính", extracted)
            # Check backwards compatibility alias
            self.assertEqual(extractor.text, extracted)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_backward_compatibility_alias(self):
        self.assertIs(ExtractFile, DocumentExtractor)

    def test_existing_docx_sample(self):
        sample_path = Path("data/baomoihomnay.docx")
        if sample_path.exists():
            extractor = DocumentExtractor(sample_path)
            text = extractor.extract()
            self.assertIsInstance(text, str)
            self.assertTrue(len(text) > 0)

    def test_existing_pdf_sample(self):
        sample_path = Path("data/baomoihomnay.pdf")
        if sample_path.exists():
            extractor = DocumentExtractor(sample_path)
            text = extractor.extract()
            self.assertIsInstance(text, str)
            self.assertTrue(len(text) > 0)


if __name__ == "__main__":
    unittest.main()

