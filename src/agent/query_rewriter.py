"""Step [2]: Query Rewriter and Domain Term Expansion module."""

from typing import Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import Config, Prompt
from src.agent.schemas import RewriteOutput
from src.agent.utils import extract_json
from src.document_processor import DocumentProfile


class QueryRewriter:
    """Reformulates queries, resolves coreferences, and extracts BM25 terms."""

    def __init__(self, llm: Optional[ChatNVIDIA] = None) -> None:
        """Initializes QueryRewriter."""
        if llm is not None:
            self.llm = llm
        else:
            self.llm = ChatNVIDIA(
                model=Config.NVIDIA_MODEL_NAME,
                api_key=Config.NVIDIA_API_KEY,
                base_url=Config.NVIDIA_BASE_URL,
                temperature=0.0,
            )
        self.prompt_template = ChatPromptTemplate.from_template(Prompt.QUERY_REWRITE_PROMPT)

    def rewrite(
        self,
        original_query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        doc_profile: Optional[DocumentProfile] = None,
        retry_context: Optional[str] = None,
    ) -> RewriteOutput:
        """Rewrites user query to be context-independent and optimized for hybrid search."""
        history = chat_history or []
        history_text = "\n".join(
            [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-6:]]
        ) if history else "Không có lịch sử trước đó."

        doc_context = (
            doc_profile.to_prompt_context()
            if doc_profile
            else "Tài liệu chưa được phân tích."
        )
        retry_info = retry_context or "Đây là lần tìm kiếm đầu tiên."

        try:
            formatted_prompt = self.prompt_template.invoke({
                "chat_history": history_text,
                "doc_profile": doc_context,
                "original_query": original_query,
                "retry_context": retry_info,
            })
            raw_response = self.llm.invoke(formatted_prompt).content
            parsed_json = extract_json(str(raw_response))
            return RewriteOutput(**parsed_json)

        except Exception as e:
            # Safe Fallback
            words = [w for w in original_query.strip().split() if len(w) > 2]
            return RewriteOutput(
                standalone_query=original_query,
                sub_queries=[original_query],
                bm25_keywords=words,
                rewrite_strategy=f"Fallback trực tiếp do lỗi: {e}",
            )

