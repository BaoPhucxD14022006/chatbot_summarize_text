"""Data models, structured schemas, and state objects for the Agentic RAG Pipeline."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field
from src.document_processor import DocumentChunk, DocumentProfile


# ==============================================================================
# Bước [1]: Router Schemas
# ==============================================================================
class RouterOutput(BaseModel):
    """Output schema for user intent classification and routing."""

    intent: Literal[
        "doc_qa",         # Hỏi đáp thông tin dựa trên tài liệu
        "doc_summary",    # Yêu cầu tóm tắt toàn cục tài liệu
        "chitchat",       # Chào hỏi, trò chuyện thân thiện, hỏi về AI
        "clarification",  # Câu hỏi quá mơ hồ, cụt lủn cần hỏi lại
        "out_of_scope"    # Câu hỏi ngoài phạm vi, không liên quan
    ] = Field(description="Mục đích của người dùng trong truy vấn.")
    confidence: float = Field(ge=0.0, le=1.0, description="Độ tin cậy của việc phân loại.")
    reasoning: str = Field(description="Giải thích ngắn gọn lý do phân loại.")
    direct_response: Optional[str] = Field(
        default=None,
        description="Câu trả lời trực tiếp cho chitchat, clarification, hoặc out_of_scope."
    )


# ==============================================================================
# Bước [2]: Query Rewriter Schemas
# ==============================================================================
class RewriteOutput(BaseModel):
    """Output schema for query reformulation, coreference resolution, and expansion."""

    standalone_query: str = Field(
        description="Câu hỏi hoàn chỉnh, độc lập, đã giải quyết đại từ chỉ định."
    )
    sub_queries: List[str] = Field(
        default_factory=list,
        description="Danh sách 1-3 câu truy vấn con ngữ nghĩa cho Dense Embedding."
    )
    bm25_keywords: List[str] = Field(
        default_factory=list,
        description="Danh sách các từ khóa chuyên ngành, số liệu, tên riêng cho BM25."
    )
    rewrite_strategy: str = Field(
        default="",
        description="Mô tả chiến lược viết lại (ví dụ: làm rõ đại từ, mở rộng từ đồng nghĩa...)."
    )


# ==============================================================================
# Bước [4]: GATE 1 Grader Schemas
# ==============================================================================
class Gate1Output(BaseModel):
    """Output schema for Gate 1 evidence sufficiency evaluation."""

    status: Literal["SUFFICIENT", "PARTIAL", "INSUFFICIENT"] = Field(
        description="Đánh giá mức độ đầy đủ của bằng chứng: đủ, một phần, hoặc không đủ."
    )
    relevant_chunk_ids: List[str] = Field(
        default_factory=list,
        description="Danh sách mã các chunk (C1, C2...) thực sự chứa thông tin liên quan."
    )
    missing_aspects: List[str] = Field(
        default_factory=list,
        description="Các thông tin hoặc khía cạnh câu hỏi còn thiếu chưa tìm thấy trong bằng chứng."
    )
    reasoning: str = Field(description="Giải thích lý do đánh giá bằng chứng.")


# ==============================================================================
# Bước [6]: GATE 2 Verifier Schemas
# ==============================================================================
class ClaimAudit(BaseModel):
    """Audit of a single factual claim in the generated answer."""

    claim_text: str = Field(description="Nội dung mệnh đề cần kiểm chứng.")
    cited_ids: List[str] = Field(
        default_factory=list,
        description="Mã các chunk được tác giả trích dẫn cho mệnh đề này (ví dụ: ['C1'])."
    )
    verdict: Literal["SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "WRONG_CITATION"] = Field(
        description="Kết luận kiểm chứng đối chiếu với tài liệu."
    )
    correct_chunk_id: Optional[str] = Field(
        default=None,
        description="Mã chunk đúng nếu claim bị gán sai trích dẫn (WRONG_CITATION)."
    )
    explanation: str = Field(description="Lý giải ngắn gọn bằng chứng đối chiếu.")


class VerificationReport(BaseModel):
    """Comprehensive verification report from Gate 2."""

    is_passed: bool = Field(description="True nếu câu trả lời đạt toàn bộ các tiêu chí.")
    faithfulness_score: float = Field(
        ge=0.0, le=1.0,
        description="Tỷ lệ mệnh đề được hỗ trợ trực tiếp (yêu cầu = 1.0)."
    )
    relevance_score: float = Field(
        ge=0.0, le=1.0,
        description="Điểm đánh giá câu trả lời có đúng trọng tâm câu hỏi không (0.0 - 1.0)."
    )
    is_consistent: bool = Field(
        description="True nếu câu trả lời nhất quán và không tự mâu thuẫn."
    )
    citation_accurate: bool = Field(
        description="True nếu tất cả trích dẫn đều tham chiếu đúng nguồn."
    )
    claims_audit: List[ClaimAudit] = Field(
        default_factory=list,
        description="Chi tiết kiểm chứng từng mệnh đề."
    )
    failed_claims: List[ClaimAudit] = Field(
        default_factory=list,
        description="Danh sách các mệnh đề không đạt (UNSUPPORTED, CONTRADICTED, WRONG_CITATION)."
    )
    revision_instructions: str = Field(
        default="",
        description="Hướng dẫn cụ thể cho bước Revise nếu có lỗi."
    )


# ==============================================================================
# Tracing & State Management
# ==============================================================================
@dataclass
class AgentStepLog:
    """Log entry representing an execution step for reasoning trace."""

    step_name: str
    status: Literal["running", "success", "warning", "retry", "failed"]
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentState:
    """State passed through the Agentic RAG pipeline."""

    user_query: str
    chat_history: List[Dict[str, str]] = field(default_factory=list)
    doc_profile: Optional[DocumentProfile] = None

    # Step 1: Router
    router_output: Optional[RouterOutput] = None

    # Step 2: Query Rewriter
    rewrite_output: Optional[RewriteOutput] = None
    attempt_count: int = 1
    previous_queries: List[str] = field(default_factory=list)

    # Step 3: Retrieval & Evidence Pool
    evidence_pool: Dict[str, DocumentChunk] = field(default_factory=dict)  # chunk_id -> DocumentChunk

    # Step 4: Gate 1
    gate1_output: Optional[Gate1Output] = None
    is_partial_evidence: bool = False

    # Step 5: Generation
    draft_answer: str = ""

    # Step 6: Gate 2 Verification
    verification_report: Optional[VerificationReport] = None
    revision_attempt: int = 0

    # Final Output & Logs
    final_answer: str = ""
    is_verified: bool = False
    logs: List[AgentStepLog] = field(default_factory=list)

