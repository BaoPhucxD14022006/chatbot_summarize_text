"""Step [5]: Constrained Generator module enforcing inline citations [Cx]."""

from typing import Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import Config, Prompt
from src.document_processor import DocumentChunk


class ConstrainedGenerator:
    """Generates strictly grounded answers with inline citations [C1], [C2]..."""

    def __init__(self, llm: Optional[ChatNVIDIA] = None) -> None:
        """Initializes ConstrainedGenerator."""
        if llm is not None:
            self.llm = llm
        else:
            self.llm = ChatNVIDIA(
                model=Config.NVIDIA_MODEL_NAME,
                api_key=Config.NVIDIA_API_KEY,
                base_url=Config.NVIDIA_BASE_URL,
                temperature=0.0,
            )
        self.prompt_template = ChatPromptTemplate.from_template(Prompt.AGENT_GENERATE_PROMPT)

    def generate(
        self,
        user_query: str,
        verified_chunks: Dict[str, DocumentChunk],
        is_partial_evidence: bool = False,
        missing_aspects: Optional[List[str]] = None,
    ) -> str:
        """Generates grounded draft answer with inline citation tags."""
        if not verified_chunks:
            return "Tài liệu không có thông tin này."

        context_blocks = []
        for cid, chunk in verified_chunks.items():
            context_blocks.append(chunk.to_citation_header())
        verified_context = "\n\n---\n\n".join(context_blocks)

        partial_instruction = (
            f"Bằng chứng chỉ trả lời được một phần. Hãy trả lời các ý có chứng cứ kèm trích dẫn, "
            f"và thêm mục ngắn 'Thông tin chưa rõ trong tài liệu' cho các điểm: {', '.join(missing_aspects)}."
            if is_partial_evidence and missing_aspects
            else "Bằng chứng đầy đủ để trả lời câu hỏi."
        )

        formatted_prompt = self.prompt_template.invoke({
            "verified_context": verified_context,
            "user_query": user_query,
            "partial_instruction": partial_instruction,
        })
        response = self.llm.invoke(formatted_prompt).content
        return str(response).strip()

