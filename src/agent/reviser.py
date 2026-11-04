"""Step [7]: Targeted Reviser and Deterministic Safe Fallback module."""

from typing import Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import Config, Prompt
from src.agent.schemas import ClaimAudit, VerificationReport
from src.document_processor import DocumentChunk


class TargetedReviser:
    """Revises draft answers based on Gate 2 audit or executes safe fallback."""

    def __init__(self, llm: Optional[ChatNVIDIA] = None) -> None:
        """Initializes TargetedReviser."""
        if llm is not None:
            self.llm = llm
        else:
            self.llm = ChatNVIDIA(
                model=Config.NVIDIA_MODEL_NAME,
                api_key=Config.NVIDIA_API_KEY,
                base_url=Config.NVIDIA_BASE_URL,
                temperature=0.0,
            )
        self.prompt_template = ChatPromptTemplate.from_template(Prompt.REVISER_PROMPT)

    def revise(
        self,
        draft_answer: str,
        verified_chunks: Dict[str, DocumentChunk],
        report: VerificationReport,
    ) -> str:
        """Executes targeted revision of the draft answer."""
        context_blocks = [chunk.to_citation_header() for chunk in verified_chunks.values()]
        verified_context = "\n\n---\n\n".join(context_blocks)

        failed_lines = []
        for c in report.failed_claims:
            failed_lines.append(f"- Mệnh đề: \"{c.claim_text}\" | Lỗi: {c.verdict} | Lý giải: {c.explanation}")
        failed_claims_text = "\n".join(failed_lines) if failed_lines else "Trích dẫn không hợp lệ."

        try:
            formatted_prompt = self.prompt_template.invoke({
                "verified_context": verified_context,
                "draft_answer": draft_answer,
                "failed_claims": failed_claims_text,
                "revision_instructions": report.revision_instructions,
            })
            response = self.llm.invoke(formatted_prompt).content
            return str(response).strip()
        except Exception:
            # Fallback to safe fallback
            return self.safe_fallback(report)

    @staticmethod
    def safe_fallback(report: VerificationReport) -> str:
        """Constructs deterministic safe fallback when revisions are exhausted."""
        supported_claims: List[ClaimAudit] = [
            c for c in report.claims_audit if c.verdict == "SUPPORTED"
        ]

        if supported_claims:
            paragraphs = []
            for c in supported_claims:
                cite_str = "".join([f"[{cid}]" for cid in c.cited_ids])
                paragraphs.append(f"- {c.claim_text} {cite_str}".strip())

            body = "\n".join(paragraphs)
            return (
                f"{body}\n\n"
                f"---\n"
                f"⚠️ *Lưu ý xác thực: Một số chi tiết chưa có đủ bằng chứng xác thực trong tài liệu "
                f"nên đã được lược bỏ để đảm bảo độ chính xác tuyệt đối.*"
            )

        return "Tài liệu hiện tại không cung cấp đủ thông tin xác thực để trả lời chính xác câu hỏi này."

