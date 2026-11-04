"""Step [1]: Intent Router and Out-of-scope Guardrail module."""

from typing import Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import Config, Prompt
from src.agent.schemas import RouterOutput
from src.agent.utils import extract_json
from src.document_processor import DocumentProfile


class IntentRouter:
    """Classifies user intent into doc_qa, doc_summary, chitchat, clarification, or out_of_scope."""

    def __init__(self, llm: Optional[ChatNVIDIA] = None) -> None:
        """Initializes IntentRouter."""
        if llm is not None:
            self.llm = llm
        else:
            self.llm = ChatNVIDIA(
                model=Config.NVIDIA_MODEL_NAME,
                api_key=Config.NVIDIA_API_KEY,
                base_url=Config.NVIDIA_BASE_URL,
                temperature=0.0,
            )
        self.prompt_template = ChatPromptTemplate.from_template(Prompt.ROUTER_PROMPT)

    def route(
        self,
        user_query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        doc_profile: Optional[DocumentProfile] = None,
    ) -> RouterOutput:
        """Determines the intent of the incoming user query."""
        history = chat_history or []
        history_text = "\n".join(
            [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-4:]]
        ) if history else "Chưa có lịch sử."

        doc_context = (
            doc_profile.to_prompt_context()
            if doc_profile
            else "CHƯA NẠP TÀI LIỆU (Người dùng chưa upload tài liệu nào)."
        )

        # Fast heuristic checks
        q_lower = user_query.strip().lower()
        if q_lower in {"chào", "chào bạn", "hello", "hi", "xin chào", "alo"}:
            return RouterOutput(
                intent="chitchat",
                confidence=1.0,
                reasoning="Câu chào hỏi xã giao thông thường.",
                direct_response="Xin chào! Tôi là trợ lý AI phân tích và tóm tắt tài liệu. Tôi có thể giúp gì cho bạn hôm nay?",
            )

        if q_lower in {"cảm ơn", "cảm ơn bạn", "thank you", "thanks", "ok cảm ơn"}:
            return RouterOutput(
                intent="chitchat",
                confidence=1.0,
                reasoning="Lời cảm ơn từ người dùng.",
                direct_response="Rất vui được hỗ trợ bạn! Nếu cần thêm thông tin gì từ tài liệu, bạn cứ hỏi nhé.",
            )

        # If user asks to summarize the whole document
        if any(term in q_lower for term in ["tóm tắt tài liệu", "tóm tắt văn bản", "tóm tắt bài này", "tổng hợp tài liệu"]):
            if not doc_profile:
                return RouterOutput(
                    intent="doc_summary",
                    confidence=0.95,
                    reasoning="Yêu cầu tóm tắt nhưng chưa có tài liệu.",
                    direct_response="Bạn chưa tải lên tài liệu nào. Vui lòng tải tài liệu (PDF/Word/Text) ở thanh bên trái để tôi tóm tắt giúp bạn nhé!",
                )
            return RouterOutput(
                intent="doc_summary",
                confidence=0.98,
                reasoning="Yêu cầu tóm tắt toàn bộ tài liệu hiện tại.",
            )

        # Call LLM Router
        try:
            formatted_prompt = self.prompt_template.invoke({
                "doc_profile": doc_context,
                "chat_history": history_text,
                "user_query": user_query,
            })
            raw_response = self.llm.invoke(formatted_prompt).content
            parsed_json = extract_json(str(raw_response))
            output = RouterOutput(**parsed_json)

            # Safety check: if doc_qa requested but no document is loaded
            if output.intent == "doc_qa" and not doc_profile:
                output.direct_response = (
                    "Hiện tại bạn chưa tải lên tài liệu nào. "
                    "Vui lòng tải tệp PDF hoặc Word ở thanh menu bên trái để tôi có thể hỗ trợ tra cứu và trả lời chính xác!"
                )
            return output

        except Exception as e:
            # Fallback safe router output
            fallback_intent = "doc_qa" if doc_profile else "chitchat"
            return RouterOutput(
                intent=fallback_intent,
                confidence=0.5,
                reasoning=f"Fallback do lỗi phân loại router: {e}",
                direct_response="Tôi có thể giúp bạn trả lời các câu hỏi về tài liệu hoặc tóm tắt nội dung." if not doc_profile else None,
            )

