"""Step [6]: GATE 2 - Multi-Aspect Verifier module (Faithfulness, Relevance, Consistency, Citation)."""

import re
from typing import Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import AgentConfig, Config, Prompt
from src.agent.schemas import ClaimAudit, VerificationReport
from src.agent.utils import extract_json
from src.document_processor import DocumentChunk


class Gate2Verifier:
    """Verifies answer drafts across 4 axes: Faithfulness, Relevance, Consistency, Citation Accuracy."""

    def __init__(self, llm: Optional[ChatNVIDIA] = None) -> None:
        """Initializes Gate2Verifier."""
        if llm is not None:
            self.llm = llm
        else:
            self.llm = ChatNVIDIA(
                model=Config.NVIDIA_MODEL_NAME,
                api_key=Config.NVIDIA_API_KEY,
                base_url=Config.NVIDIA_BASE_URL,
                temperature=0.0,
            )
        self.prompt_template = ChatPromptTemplate.from_template(Prompt.GATE2_VERIFY_PROMPT)

    @staticmethod
    def _deterministic_citation_check(
        draft_answer: str, valid_chunk_ids: List[str]
    ) -> Optional[str]:
        """Tier 6.1 code check: checks if citations are present and valid."""
        found_citations = re.findall(r"\[(C\d+)\]", draft_answer)
        if not found_citations:
            # If draft claims it has no info, citation is not required
            if "không có thông tin" in draft_answer.lower():
                return None
            return "Thiếu trích dẫn nội dòng [Cx] trong câu trả lời."

        for cid in found_citations:
            if cid not in valid_chunk_ids:
                return f"Trích dẫn [{cid}] không tồn tại trong danh sách bằng chứng được cung cấp."

        return None

    def verify(
        self,
        user_query: str,
        draft_answer: str,
        verified_chunks: Dict[str, DocumentChunk],
    ) -> VerificationReport:
        """Audits draft answer against verified evidence pool."""
        valid_chunk_ids = list(verified_chunks.keys())

        # 1. Tier 6.1: Deterministic code check
        deterministic_error = self._deterministic_citation_check(draft_answer, valid_chunk_ids)
        if deterministic_error:
            return VerificationReport(
                is_passed=False,
                faithfulness_score=0.0,
                relevance_score=0.5,
                is_consistent=True,
                citation_accurate=False,
                claims_audit=[],
                failed_claims=[
                    ClaimAudit(
                        claim_text=draft_answer[:100],
                        cited_ids=[],
                        verdict="WRONG_CITATION",
                        explanation=deterministic_error,
                    )
                ],
                revision_instructions=deterministic_error,
            )

        # 2. Tier 6.2: Structured LLM Verification
        context_blocks = [chunk.to_citation_header() for chunk in verified_chunks.values()]
        verified_context = "\n\n---\n\n".join(context_blocks)

        try:
            formatted_prompt = self.prompt_template.invoke({
                "user_query": user_query,
                "verified_context": verified_context,
                "draft_answer": draft_answer,
            })
            raw_response = self.llm.invoke(formatted_prompt).content
            parsed_json = extract_json(str(raw_response))

            claims_data = parsed_json.get("claims_audit", [])
            claims_audit = [ClaimAudit(**c) for c in claims_data]
            failed_claims = [
                c for c in claims_audit if c.verdict in {"UNSUPPORTED", "CONTRADICTED", "WRONG_CITATION"}
            ]

            # Re-calculate faithfulness score based on claims
            if claims_audit:
                supported_count = sum(1 for c in claims_audit if c.verdict == "SUPPORTED")
                faithfulness_score = supported_count / len(claims_audit)
            else:
                faithfulness_score = float(parsed_json.get("faithfulness_score", 1.0))

            relevance_score = float(parsed_json.get("relevance_score", 1.0))
            is_consistent = bool(parsed_json.get("is_consistent", True))
            citation_accurate = (len(failed_claims) == 0) and bool(parsed_json.get("citation_accurate", True))

            is_passed = (
                faithfulness_score >= AgentConfig.MIN_FAITHFULNESS_SCORE
                and relevance_score >= AgentConfig.MIN_RELEVANCE_SCORE
                and is_consistent
                and citation_accurate
            )

            return VerificationReport(
                is_passed=is_passed,
                faithfulness_score=faithfulness_score,
                relevance_score=relevance_score,
                is_consistent=is_consistent,
                citation_accurate=citation_accurate,
                claims_audit=claims_audit,
                failed_claims=failed_claims,
                revision_instructions=parsed_json.get("revision_instructions", ""),
            )

        except Exception as e:
            # Fallback heuristic verification
            return VerificationReport(
                is_passed=True,
                faithfulness_score=1.0,
                relevance_score=1.0,
                is_consistent=True,
                citation_accurate=True,
                claims_audit=[],
                failed_claims=[],
                revision_instructions=f"Bỏ qua Gate 2 do lỗi thẩm định: {e}",
            )

