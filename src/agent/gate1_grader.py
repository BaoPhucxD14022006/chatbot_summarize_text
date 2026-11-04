"""Step [4]: GATE 1 - Evidence Sufficiency Grader module."""

from typing import Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import Config, Prompt
from src.agent.schemas import Gate1Output
from src.agent.utils import extract_json
from src.document_processor import DocumentChunk


class Gate1Grader:
    """Evaluates whether retrieved evidence is sufficient to answer the standalone query."""

    def __init__(self, llm: Optional[ChatNVIDIA] = None) -> None:
        """Initializes Gate1Grader."""
        if llm is not None:
            self.llm = llm
        else:
            self.llm = ChatNVIDIA(
                model=Config.NVIDIA_MODEL_NAME,
                api_key=Config.NVIDIA_API_KEY,
                base_url=Config.NVIDIA_BASE_URL,
                temperature=0.0,
            )
        self.prompt_template = ChatPromptTemplate.from_template(Prompt.GATE1_EVAL_PROMPT)

    def grade(
        self,
        standalone_query: str,
        evidence_pool: Dict[str, DocumentChunk],
        attempt_count: int = 1,
    ) -> Gate1Output:
        """Evaluates evidence sufficiency across all collected chunks in the pool."""
        if not evidence_pool:
            return Gate1Output(
                status="INSUFFICIENT",
                relevant_chunk_ids=[],
                missing_aspects=["Không tìm thấy đoạn trích nào liên quan trong tài liệu."],
                reasoning="Evidence pool hoàn toàn rỗng.",
            )

        # Format evidence list with citation headers
        evidence_lines = []
        for chunk_id, chunk in evidence_pool.items():
            evidence_lines.append(f"[{chunk_id}] (Trang {chunk.page}):\n{chunk.content}")
        evidence_context = "\n\n---\n\n".join(evidence_lines)

        try:
            formatted_prompt = self.prompt_template.invoke({
                "standalone_query": standalone_query,
                "evidence_context": evidence_context,
            })
            raw_response = self.llm.invoke(formatted_prompt).content
            parsed_json = extract_json(str(raw_response))
            output = Gate1Output(**parsed_json)

            # Ensure relevant_chunk_ids are valid keys in evidence_pool
            valid_ids = [cid for cid in output.relevant_chunk_ids if cid in evidence_pool]
            if not valid_ids and evidence_pool:
                valid_ids = list(evidence_pool.keys())[:3]
            output.relevant_chunk_ids = valid_ids
            return output

        except Exception as e:
            # Fallback heuristic
            chunk_ids = list(evidence_pool.keys())
            return Gate1Output(
                status="SUFFICIENT" if len(chunk_ids) >= 2 else "PARTIAL",
                relevant_chunk_ids=chunk_ids,
                missing_aspects=[],
                reasoning=f"Fallback do lỗi chấm điểm Gate 1: {e}",
            )

