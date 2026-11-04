"""Document extraction, enriched metadata processing, and semantic chunking."""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Union
import docx
from pypdf import PdfReader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from config import Config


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

    def __init__(self, file_path: Union[str, Path]) -> None:
        """Initializes DocumentExtractor.

        Args:
            file_path: Path to the target document.
        """
        self.file_path = Path(file_path).resolve()
        self.file_name = self.file_path.name
        self.file_extension = self.file_path.suffix.lower()
        self.text: str = ""
        self.pages: List[Dict[str, Any]] = []

        if not self.file_path.exists():
            raise FileNotFoundError(f"Tệp không tồn tại: {self.file_path}")

        if self.file_extension not in self.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(self.SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Định dạng file '{self.file_extension}' không được hỗ trợ. Chỉ hỗ trợ: {supported}"
            )

    def _read_pdf(self) -> str:
        """Extracts text per page from PDF."""
        reader = PdfReader(str(self.file_path))
        pages_text: List[str] = []
        self.pages = []

        for index, page in enumerate(reader.pages, start=1):
            content = page.extract_text()
            if content and content.strip():
                clean_content = content.strip()
                pages_text.append(clean_content)
                self.pages.append({"page": index, "text": clean_content})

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

            # Approximate page mapping if pages list provided
            if pages:
                for p in pages:
                    # If start of chunk is inside page text
                    snippet = chunk_text[:50].strip()
                    if snippet and snippet in p.get("text", ""):
                        page_num = p.get("page", 1)
                        break

            doc_chunk = DocumentChunk(
                chunk_id=chunk_id,
                content=chunk_text,
                source=source_name,
                page=page_num,
                metadata={"source": source_name, "chunk_id": chunk_id, "page": page_num},
            )
            self.document_chunks.append(doc_chunk)

        return self.document_chunks

    def generate_profile(self, file_name: str = "document") -> DocumentProfile:
        """Generates a high-level summary profile from extracted text and chunks."""
        if not self.chunks:
            self.split_to_chunk()

        # Heuristic keywords extraction (words with length >= 4 appearing frequently)
        words = re.findall(r"\b[A-Za-zÀ-ỹ0-9_]{4,}\b", self.text.lower())
        stopwords = {
            "những", "chúng", "người", "trong", "được", "không", "nhiều", "thông",
            "trình", "trường", "thời", "chính", "thực", "phần", "pháp", "điểm",
            "theo", "khác", "dưới", "trên", "giữa", "hiện", "hoặc", "cũng", "đang"
        }
        word_freq: Dict[str, int] = {}
        for w in words:
            if w not in stopwords:
                word_freq[w] = word_freq.get(w, 0) + 1

        top_keywords = sorted(word_freq.keys(), key=lambda x: word_freq[x], reverse=True)[:10]

        # Sample topic snippets from first few chunks
        sample_topics = [c[:80].strip() + "..." for c in self.chunks[:3]]

        return DocumentProfile(
            file_name=file_name,
            total_chars=len(self.text),
            total_chunks=len(self.chunks),
            keywords=top_keywords,
            sample_topics=sample_topics,
        )


# Aliases for backward compatibility
ExtractFile = DocumentExtractor
Chunks = DocumentChunker
