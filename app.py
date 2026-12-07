"""AI Document Summarizer & Agentic RAG Chatbot - ChatGPT-style UI with Streamlit."""

from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional
import uuid

import streamlit as st
from langchain_core.documents import Document

from config import AgentConfig, Config, STYLE_PATH
from src.ai_service import NvidiaLLMService
from src.database import HistoryChat, HistoryChatDatabase
from src.document_processor import (
    DocumentChunker,
    DocumentExtractor,
    DocumentProfile,
    build_quick_profile,
)
from src.ocr_service import VisionOCRService
from src.vector_service import VectorDatabase

# ==============================================================================
# Page Configuration
# ==============================================================================
st.set_page_config(
    page_title="Agentic RAG & Document AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
if STYLE_PATH.exists():
    with open(STYLE_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ==============================================================================
# State Initialization
# ==============================================================================
def init_session_state() -> None:
    """Initializes session state variables."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"session_{uuid.uuid4().hex[:10]}"

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "doc_info" not in st.session_state:
        st.session_state.doc_info = None  # {name, size, char_count, text, chunks, profile}

    if "is_indexed" not in st.session_state:
        st.session_state.is_indexed = False

    if "active_model" not in st.session_state:
        st.session_state.active_model = Config.NVIDIA_MODEL_NAME

    if "api_key" not in st.session_state:
        st.session_state.api_key = Config.NVIDIA_API_KEY or ""

    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    if "trigger_quick_summary" not in st.session_state:
        st.session_state.trigger_quick_summary = False

    if "subagent_models" not in st.session_state:
        st.session_state.subagent_models = {
            "router": AgentConfig.ROUTER_MODEL,
            "rewriter": AgentConfig.REWRITER_MODEL,
            "gate1": AgentConfig.GATE1_MODEL,
            "generator": AgentConfig.GENERATOR_MODEL,
            "gate2": AgentConfig.GATE2_MODEL,
            "reviser": AgentConfig.REVISER_MODEL,
        }


init_session_state()

# Database instance
db = HistoryChatDatabase(Config.DATABASE_PATH)


def load_session_messages(session_id: str) -> None:
    """Loads chat history for a session from SQLite database."""
    st.session_state.session_id = session_id
    history_records = db.get_history(session_id=session_id, limit=100)
    st.session_state.messages = [
        {"role": rec[2], "content": rec[3], "time": rec[4]}
        for rec in history_records
    ]


# ==============================================================================
# Sidebar Components
# ==============================================================================
with st.sidebar:
    st.markdown("### Trò Chuyện")

    # + New Chat Button
    if st.button("+ Cuộc trò chuyện mới", use_container_width=True, type="primary"):
        st.session_state.session_id = f"session_{uuid.uuid4().hex[:10]}"
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown("---")

    # Document Management Section
    st.markdown("### Quản Lý Tài Liệu")
    uploaded_file = st.file_uploader(
        "Kéo thả hoặc chọn tệp (.pdf, .docx, .txt, .md)",
        type=["pdf", "docx", "txt", "md"],
        help="Hỗ trợ trích xuất văn bản từ tài liệu PDF (gồm cả PDF scan), Word và Text.",
    )
    enable_ocr = st.checkbox(
        "Tự động OCR cho PDF scan",
        value=True,
        help="Tự động nhận diện trang PDF dạng ảnh scan và trích xuất bằng Vision OCR.",
    )
    force_ocr = st.checkbox(
        "Ép OCR toàn bộ trang PDF",
        value=False,
        help="Dùng khi PDF bị lỗi font tiếng Việt hoặc chứa nhiều bảng biểu phức tạp.",
    )

    if uploaded_file is not None:
        doc_cache_key = (uploaded_file.name, enable_ocr, force_ocr)
        current_key = (
            st.session_state.doc_info.get("cache_key")
            if st.session_state.doc_info
            else None
        )
        if st.session_state.doc_info is None or current_key != doc_cache_key:
            # Extract document content
            file_suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=file_suffix
            ) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = Path(tmp_file.name)

            ocr_progress_slot = st.empty()

            def _handle_ocr_progress(done: int, total: int, page_res: Any) -> None:
                ocr_progress_slot.info(
                    f"Đang OCR trang scan {done}/{total} (Trang {page_res.page})..."
                )

            try:
                with st.spinner("Đang trích xuất nội dung và phân tích hồ sơ tài liệu..."):
                    ocr_svc = VisionOCRService(
                        api_key=st.session_state.api_key or Config.NVIDIA_API_KEY
                    )
                    extractor = DocumentExtractor(
                        tmp_path,
                        enable_ocr=enable_ocr,
                        force_ocr=force_ocr,
                        ocr_service=ocr_svc,
                        on_ocr_progress=_handle_ocr_progress,
                    )
                    extracted_text = extractor.extract()
                    pages = extractor.extract_pages()
                    ocr_progress_slot.empty()

                    # Build quick profile locally without blocking on SemanticChunker API calls
                    doc_profile = build_quick_profile(
                        extracted_text, file_name=uploaded_file.name, pages=pages
                    )

                    st.session_state.doc_info = {
                        "name": uploaded_file.name,
                        "cache_key": doc_cache_key,
                        "size": f"{uploaded_file.size / 1024:.1f} KB",
                        "char_count": len(extracted_text),
                        "text": extracted_text,
                        "pages": pages,
                        "chunks": [],
                        "doc_chunks": [],
                        "profile": doc_profile,
                        "extraction_stats": extractor.extraction_stats,
                    }
                    st.session_state.is_indexed = False
                    st.toast(f"Đã đọc file: {uploaded_file.name}")
            except Exception as e:
                ocr_progress_slot.empty()
                st.error(f"Lỗi khi đọc file: {e}")
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

        # Display Document Info Card
        doc = st.session_state.doc_info
        if doc and doc.get("text"):
            stats = doc.get("extraction_stats") or {}
            ocr_pages = stats.get("ocr_pages", 0)
            total_pages = stats.get("total_pages", 0)
            ocr_badge = (
                f" | OCR: `{ocr_pages}/{total_pages} trang`"
                if ocr_pages > 0
                else ""
            )
            chunks_count = len(doc.get("chunks", []))
            chunk_status = (
                f"Đoạn RAG: `{chunks_count}`"
                if chunks_count > 0
                else "Sẵn sàng tóm tắt (Chưa nạp RAG)"
            )
            st.success(
                f"**{doc['name']}**  \n"
                f"Kích thước: `{doc['size']}` | Ký tự: `{doc['char_count']:,}` | {chunk_status}{ocr_badge}"
            )

            col1, col2 = st.columns(2)

            # Button 1: Quick Streaming Summarization
            with col1:
                if st.button("Tóm tắt", use_container_width=True):
                    st.session_state.trigger_quick_summary = True
                    st.rerun()

            # Button 2: Lazy Semantic Chunking + Index to Qdrant & BM25
            with col2:
                btn_label = "Đã nạp" if st.session_state.is_indexed else "Nạp RAG"
                if st.button(
                    btn_label,
                    use_container_width=True,
                    disabled=st.session_state.is_indexed,
                ):
                    with st.spinner("Đang phân đoạn ngữ nghĩa & lập chỉ mục Hybrid Search..."):
                        try:
                            doc_chunks = doc.get("doc_chunks") or []
                            if not doc_chunks:
                                chunker = DocumentChunker(doc["text"])
                                doc_chunks = chunker.split_to_document_chunks(
                                    source_name=doc["name"],
                                    pages=doc.get("pages"),
                                )
                                doc["doc_chunks"] = doc_chunks
                                doc["chunks"] = [dc.content for dc in doc_chunks]
                                doc["profile"] = chunker.generate_profile(file_name=doc["name"])

                            vdb = VectorDatabase(api_key=st.session_state.api_key)
                            langchain_docs = [
                                Document(
                                    page_content=dc.content,
                                    metadata={
                                        "source": dc.source,
                                        "chunk_id": dc.chunk_id,
                                        "page": dc.page,
                                        "extraction_method": dc.metadata.get(
                                            "extraction_method", "native_text"
                                        ),
                                    },
                                )
                                for dc in doc_chunks
                            ]
                            vdb.add_documents(langchain_docs)
                            st.session_state.is_indexed = True
                            st.toast("Đã lập chỉ mục Hybrid Search thành công!")
                            st.rerun()
                        except Exception as err:
                            st.error(f"Lỗi nạp vector: {err}")

    st.markdown("---")

    # History Sessions List
    st.markdown("### Lịch Sử Phiên Chat")
    past_sessions = db.get_all_sessions()
    if past_sessions:
        for s in past_sessions[:8]:
            is_active = s["session_id"] == st.session_state.session_id
            label = f"{'[Đang mở] ' if is_active else ''}{s['title']}"
            if st.button(label, key=f"sess_{s['session_id']}", use_container_width=True):
                load_session_messages(s["session_id"])
                st.rerun()
    else:
        st.caption("Chưa có phiên hội thoại nào được lưu.")

    # Settings Accordion
    with st.expander("Cài đặt Agent & Mô hình", expanded=False):
        selected_model = st.selectbox(
            "Mô hình AI mặc định:",
            options=Config.AVAILABLE_CHAT_MODELS,
            index=(
                Config.AVAILABLE_CHAT_MODELS.index(st.session_state.active_model)
                if st.session_state.active_model in Config.AVAILABLE_CHAT_MODELS
                else 0
            ),
        )
        st.session_state.active_model = selected_model

        api_input = st.text_input(
            "NVIDIA API Key:",
            value=st.session_state.api_key,
            type="password",
            help="Lấy API Key từ https://build.nvidia.com",
        )
        if api_input != st.session_state.api_key:
            st.session_state.api_key = api_input

        # Multi-Agent Subagent Configuration (Anti-Bias Architecture)
        st.markdown("---")
        st.markdown("#### Cấu Hình Subagents & Gates (Chống Bias)")
        st.caption(
            "Mỗi task và gate được vận hành bởi một Subagent độc lập. "
            "Để triệt tiêu hiện tượng tự thiên vị (Self-Preference Bias), "
            "Gate 2 Verifier nên dùng kiến trúc khác họ với Generator."
        )

        def _model_idx(current: str, opts: List[str]) -> int:
            return opts.index(current) if current in opts else 0

        sub_router = st.selectbox(
            "Task 1: Router Subagent",
            options=Config.AVAILABLE_CHAT_MODELS,
            index=_model_idx(st.session_state.subagent_models.get("router", AgentConfig.ROUTER_MODEL), Config.AVAILABLE_CHAT_MODELS),
            help="Phân loại ý định người dùng và lọc ngoài phạm vi.",
            key="sub_router_select",
        )
        sub_rewriter = st.selectbox(
            "Task 2: Rewriter Subagent",
            options=Config.AVAILABLE_CHAT_MODELS,
            index=_model_idx(st.session_state.subagent_models.get("rewriter", AgentConfig.REWRITER_MODEL), Config.AVAILABLE_CHAT_MODELS),
            help="Tái cấu trúc câu hỏi độc lập và mở rộng từ khóa tìm kiếm BM25.",
            key="sub_rewriter_select",
        )
        sub_gate1 = st.selectbox(
            "Gate 1: Evidence Grader Subagent",
            options=Config.AVAILABLE_CHAT_MODELS,
            index=_model_idx(st.session_state.subagent_models.get("gate1", AgentConfig.GATE1_MODEL), Config.AVAILABLE_CHAT_MODELS),
            help="Đánh giá bằng chứng ngữ cảnh trước khi sinh câu trả lời.",
            key="sub_gate1_select",
        )
        sub_generator = st.selectbox(
            "Task 3: Generator Subagent",
            options=Config.AVAILABLE_CHAT_MODELS,
            index=_model_idx(st.session_state.subagent_models.get("generator", AgentConfig.GENERATOR_MODEL), Config.AVAILABLE_CHAT_MODELS),
            help="Tổng hợp câu trả lời bám sát ngữ cảnh kèm trích dẫn [C1], [C2].",
            key="sub_generator_select",
        )
        sub_gate2 = st.selectbox(
            "Gate 2: Verifier Subagent (Thẩm định độc lập)",
            options=Config.AVAILABLE_CHAT_MODELS,
            index=_model_idx(st.session_state.subagent_models.get("gate2", AgentConfig.GATE2_MODEL), Config.AVAILABLE_CHAT_MODELS),
            help="Kiểm định 4 tiêu chí: Faithfulness, Relevance, Consistency, Citation.",
            key="sub_gate2_select",
        )
        sub_reviser = st.selectbox(
            "Task 4: Reviser Subagent",
            options=Config.AVAILABLE_CHAT_MODELS,
            index=_model_idx(st.session_state.subagent_models.get("reviser", AgentConfig.REVISER_MODEL), Config.AVAILABLE_CHAT_MODELS),
            help="Hiệu đính bản nháp theo đúng danh sách lỗi từ Gate 2.",
            key="sub_reviser_select",
        )

        st.session_state.subagent_models = {
            "router": sub_router,
            "rewriter": sub_rewriter,
            "gate1": sub_gate1,
            "generator": sub_generator,
            "gate2": sub_gate2,
            "reviser": sub_reviser,
        }

        # Bias Warning / Success Badge
        if sub_gate2 == sub_generator:
            st.warning("**Cảnh báo Bias:** Gate 2 đang dùng chung mô hình với Generator! Hãy chọn mô hình khác họ (ví dụ Poolside vs Nemotron) để loại bỏ hoàn toàn Self-Preference Bias.")
        else:
            st.success(f"**Anti-Bias Active:** Gate 2 (`{sub_gate2.split('/')[-1]}`) độc lập với Generator (`{sub_generator.split('/')[-1]}`).")

        st.markdown("---")
        # Pipeline Tuning
        AgentConfig.MAX_RETRIEVE_RETRIES = st.slider(
            "Số lần retry tối đa ở GATE 1:", min_value=1, max_value=3, value=2
        )
        AgentConfig.MAX_REVISION_LOOPS = st.slider(
            "Số vòng hiệu đính tối đa ở GATE 2:", min_value=1, max_value=3, value=2
        )

        # Reset Database
        if st.button("Xóa sạch lịch sử hội thoại", use_container_width=True):
            db.clear_all()
            st.session_state.messages = []
            st.toast("Đã xóa toàn bộ lịch sử trò chuyện!")
            st.rerun()


# ==============================================================================
# Main Chat Area
# ==============================================================================

# Top Bar Badge Status
top_col1, top_col2 = st.columns([3, 1])
with top_col1:
    if st.session_state.doc_info and st.session_state.is_indexed:
        st.markdown(
            f"<div class='doc-badge doc-badge-active'>"
            f"<b>Agentic RAG Sẵn sàng:</b> {st.session_state.doc_info['name']}"
            f"</div>",
            unsafe_allow_html=True,
        )
    elif st.session_state.doc_info:
        st.markdown(
            f"<div class='doc-badge doc-badge-inactive'>"
            f"<b>Đã nạp văn bản:</b> {st.session_state.doc_info['name']} (Chưa nạp chỉ mục RAG)"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='doc-badge doc-badge-inactive'>Chưa nạp tài liệu</div>",
            unsafe_allow_html=True,
        )
with top_col2:
    st.caption(f"Model: `{st.session_state.active_model.split('/')[-1]}`")

# Empty State: ChatGPT Hero & Prompt Cards
if not st.session_state.messages:
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-avatar">AI</div>
            <div class="hero-title">Tôi có thể giúp gì cho bạn hôm nay?</div>
            <div class="hero-subtitle">
                Hệ thống Agentic RAG thông minh với cơ chế tự kiểm tra bằng chứng (Gate 1) và thẩm định độ chính xác 4 tiêu chí (Gate 2).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 Suggestion Cards
    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "Tóm tắt toàn bộ tài liệu\n\nTổng hợp các luận điểm và ý chính cốt lõi nhất.",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = "Hãy tóm tắt ngắn gọn các nội dung cốt lõi nhất trong tài liệu này."
            st.rerun()

        if st.button(
            "Trích xuất các số liệu & mốc thời gian\n\nLiệt kê các số liệu thống kê hoặc sự kiện quan trọng.",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = "Hãy trích xuất tất cả các số liệu, thống kê và mốc thời gian quan trọng trong tài liệu."
            st.rerun()

    with c2:
        if st.button(
            "Tài liệu này giải quyết vấn đề gì?\n\nPhân tích mục tiêu và giải pháp được đưa ra.",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = "Tài liệu này đề cập đến vấn đề gì và những giải pháp chính là gì?"
            st.rerun()

        if st.button(
            "Đánh giá ưu điểm & hạn chế\n\nPhân tích góc nhìn khách quan về nội dung văn bản.",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = "Hãy đánh giá những ưu điểm và hạn chế được nêu trong tài liệu."
            st.rerun()

# Display Chat Messages
for msg in st.session_state.messages:
    role = msg.get("role", "assistant")
    with st.chat_message(role):
        # Verification badge
        if msg.get("is_verified"):
            st.caption("*Đã qua kiểm chứng Gate 2: 100% Faithfulness & Trích dẫn chuẩn xác.*")
        elif msg.get("is_partial"):
            st.caption("*Bằng chứng tài liệu chỉ đáp ứng một phần câu hỏi.*")

        st.markdown(msg.get("content", ""))

        # Display sources if available
        if msg.get("sources"):
            with st.expander("Nguồn trích dẫn đối chiếu từ tài liệu", expanded=False):
                for idx, src in enumerate(msg["sources"], start=1):
                    source_name = src.get("source", "Tài liệu")
                    chunk_id = src.get("chunk_id", f"C{idx}")
                    page_num = src.get("page", 1)
                    st.markdown(f"**[{chunk_id}]** *(Nguồn: `{source_name}`, trang {page_num})*:")
                    st.info(src.get("content", ""))

        # Offer download button if message is a full summary
        if "### Bản Tóm Tắt" in msg.get("content", ""):
            st.download_button(
                label="Tải xuống bản tóm tắt (.md)",
                data=msg.get("content", ""),
                file_name="tom_tat_tai_lieu.md",
                mime="text/markdown",
                key=f"dl_{hash(msg.get('content'))}",
            )


def _stream_summary_to_chat(ai_service: NvidiaLLMService, doc_info: Dict[str, Any]) -> str:
    """Streams document summary progressively into a placeholder and returns full Markdown."""
    header = f"### Bản Tóm Tắt Toàn Cục: `{doc_info['name']}`\n\n"
    placeholder = st.empty()
    acc_parts: List[str] = []
    for piece in ai_service.stream_summarize_document(doc_info.get("text", "")):
        acc_parts.append(piece)
        placeholder.markdown(header + "".join(acc_parts) + " |")
    final_msg = header + "".join(acc_parts).strip()
    placeholder.markdown(final_msg)
    return final_msg


# ==============================================================================
# Chat Input & Agentic Response Handling
# ==============================================================================
if st.session_state.trigger_quick_summary and st.session_state.doc_info:
    st.session_state.trigger_quick_summary = False
    target_doc = st.session_state.doc_info
    with st.chat_message("assistant"):
        try:
            ai_service = NvidiaLLMService(
                api_key=st.session_state.api_key,
                model_name=st.session_state.active_model,
                subagent_models=st.session_state.subagent_models,
            )
            summary_msg = _stream_summary_to_chat(ai_service, target_doc)
            st.session_state.messages.append(
                {"role": "assistant", "content": summary_msg}
            )
            db.insert_history(
                HistoryChat(
                    session_id=st.session_state.session_id,
                    chat_id=len(st.session_state.messages),
                    role="assistant",
                    content=summary_msg,
                )
            )
            st.download_button(
                label="Tải xuống bản tóm tắt (.md)",
                data=summary_msg,
                file_name="tom_tat_tai_lieu.md",
                mime="text/markdown",
                key=f"dl_live_{len(st.session_state.messages)}",
            )
        except Exception as err:
            st.error(f"Lỗi tóm tắt: {err}")

user_prompt = st.chat_input("Hỏi bất kỳ điều gì về tài liệu hoặc yêu cầu tóm tắt...")

# Handle clicked prompt card
if st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_prompt:
    # 1. Render and Save User Message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    db.insert_history(
        HistoryChat(
            session_id=st.session_state.session_id,
            chat_id=len(st.session_state.messages),
            role="user",
            content=user_prompt,
        )
    )

    # 2. Execute Agentic Pipeline
    with st.chat_message("assistant"):
        try:
            ai_service = NvidiaLLMService(
                api_key=st.session_state.api_key,
                model_name=st.session_state.active_model,
                subagent_models=st.session_state.subagent_models,
            )

            doc_profile = (
                st.session_state.doc_info.get("profile")
                if st.session_state.doc_info
                else None
            )

            # Agent Reasoning Status Container
            status_box = st.status("Agent đang phân tích & lập kế hoạch...", expanded=True)

            def trace_callback(log_item) -> None:
                icon_map = {
                    "running": "[...]",
                    "success": "[OK]",
                    "warning": "[WARN]",
                    "retry": "[RETRY]",
                    "failed": "[FAIL]",
                }
                status_box.write(
                    f"{icon_map.get(log_item.status, '[*]')} **{log_item.step_name}**: {log_item.summary}"
                )

            # Run full Agent State Machine
            agent_state = ai_service.ask_agent(
                user_query=user_prompt,
                chat_history=[
                    {"role": m.get("role", "user"), "content": m.get("content", "")}
                    for m in st.session_state.messages[:-1]
                ],
                doc_profile=doc_profile,
                on_step=trace_callback,
            )

            status_box.update(
                label="Hoàn thành phân tích & kiểm chứng!",
                state="complete",
                expanded=False,
            )

            # Check if router redirected to document summary
            already_streamed = False
            if agent_state.final_answer == "TRIGGER_DOC_SUMMARY" and st.session_state.doc_info:
                answer_text = _stream_summary_to_chat(ai_service, st.session_state.doc_info)
                sources = []
                is_verified = False
                already_streamed = True
            else:
                answer_text = agent_state.final_answer
                sources = [
                    {
                        "source": chunk.source,
                        "chunk_id": chunk.chunk_id,
                        "page": chunk.page,
                        "content": chunk.content,
                    }
                    for chunk in agent_state.evidence_pool.values()
                ]
                is_verified = agent_state.is_verified

            # Render Typewriter Output for non-streamed responses
            if not already_streamed:
                response_placeholder = st.empty()
                streamed_output = ""
                for char_token in answer_text.split(" "):
                    streamed_output += char_token + " "
                    response_placeholder.markdown(streamed_output + " |")
                    time.sleep(0.01)
                response_placeholder.markdown(streamed_output)

            # Verification Badge
            if is_verified:
                st.caption("*Đã qua kiểm chứng Gate 2: 100% Faithfulness & Trích dẫn chuẩn xác.*")
            elif agent_state.is_partial_evidence:
                st.caption("*Bằng chứng tài liệu chỉ đáp ứng một phần câu hỏi.*")

            # Display Sources Dropdown
            if sources:
                with st.expander("Nguồn trích dẫn đối chiếu từ tài liệu", expanded=False):
                    for idx, src in enumerate(sources, start=1):
                        st.markdown(
                            f"**[{src['chunk_id']}]** *(Nguồn: `{src['source']}`, trang {src['page']})*:"
                        )
                        st.info(src["content"])

            # Store to session and SQLite
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_text,
                "sources": sources,
                "is_verified": is_verified,
                "is_partial": agent_state.is_partial_evidence,
            })
            db.insert_history(
                HistoryChat(
                    session_id=st.session_state.session_id,
                    chat_id=len(st.session_state.messages),
                    role="assistant",
                    content=answer_text,
                )
            )

        except Exception as api_err:
            error_msg = (
                f"**Đã xảy ra sự cố trong quá trình xử lý Agent:** {api_err}\n\n"
                f"*Gợi ý:* Hãy kiểm tra lại `NVIDIA_API_KEY` hoặc chọn mô hình khác trong mục **Cài đặt Agent & Mô hình** ở thanh bên trái."
            )
            st.error(error_msg)


# ==============================================================================
# CLI Entrypoint launcher
# ==============================================================================
def main() -> None:
    """Launches the Streamlit web application if run directly via python."""
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
    sys.exit(stcli.main())


if __name__ == "__main__":
    if not st.runtime.exists():
        main()
