"""State Machine Orchestrator for the Agentic RAG Pipeline."""

from typing import Callable, Dict, List, Optional
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import AgentConfig, Config
from src.agent.gate1_grader import Gate1Grader
from src.agent.gate2_verifier import Gate2Verifier
from src.agent.generator import ConstrainedGenerator
from src.agent.query_rewriter import QueryRewriter
from src.agent.reviser import TargetedReviser
from src.agent.router import IntentRouter
from src.agent.retriever import HybridRetrieverCoordinator
from src.agent.schemas import AgentState, AgentStepLog
from src.document_processor import DocumentChunk, DocumentProfile
from src.vector_service import VectorDatabase


class AgentOrchestrator:
    """Coordinates the 7-step Agentic RAG pipeline with Gate 1 and Gate 2 loops.

    Multi-Agent Unbiased Architecture:
    Each task (Router, Rewriter, Generator, Reviser) and Gate (Gate 1 Grader, Gate 2 Verifier)
    is handled by a dedicated Subagent LLM instance with specialized models to eliminate
    Self-Preference Bias.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        vector_db: Optional[VectorDatabase] = None,
        router_model: Optional[str] = None,
        rewriter_model: Optional[str] = None,
        gate1_model: Optional[str] = None,
        generator_model: Optional[str] = None,
        gate2_model: Optional[str] = None,
        reviser_model: Optional[str] = None,
        subagent_models: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initializes Agent Orchestrator with dedicated Subagent models."""
        self.api_key = api_key or Config.NVIDIA_API_KEY
        self.default_model = model_name or Config.NVIDIA_MODEL_NAME

        # Resolve subagent models (specific arg > dict > AgentConfig > default)
        sub_models = subagent_models or {}
        r_model = router_model or sub_models.get("router") or AgentConfig.ROUTER_MODEL or self.default_model
        rw_model = rewriter_model or sub_models.get("rewriter") or AgentConfig.REWRITER_MODEL or self.default_model
        g1_model = gate1_model or sub_models.get("gate1") or AgentConfig.GATE1_MODEL or self.default_model
        gen_model = generator_model or sub_models.get("generator") or AgentConfig.GENERATOR_MODEL or self.default_model
        g2_model = gate2_model or sub_models.get("gate2") or AgentConfig.GATE2_MODEL or self.default_model
        rev_model = reviser_model or sub_models.get("reviser") or AgentConfig.REVISER_MODEL or self.default_model

        self.subagent_models: Dict[str, str] = {
            "router": r_model,
            "rewriter": rw_model,
            "gate1": g1_model,
            "generator": gen_model,
            "gate2": g2_model,
            "reviser": rev_model,
        }

        # Initialize Subagent LLM instances
        self.router_llm = self._create_llm(r_model)
        self.rewriter_llm = self._create_llm(rw_model)
        self.gate1_llm = self._create_llm(g1_model)
        self.generator_llm = self._create_llm(gen_model)
        self.gate2_llm = self._create_llm(g2_model)
        self.reviser_llm = self._create_llm(rev_model)

        # Backward compatibility reference
        self.llm = self.generator_llm
        self.model_name = gen_model

        self.vector_db = vector_db or VectorDatabase(api_key=self.api_key)

        # Subagent Components
        self.router = IntentRouter(llm=self.router_llm)
        self.rewriter = QueryRewriter(llm=self.rewriter_llm)
        self.retriever = HybridRetrieverCoordinator(vector_db=self.vector_db)
        self.gate1 = Gate1Grader(llm=self.gate1_llm)
        self.generator = ConstrainedGenerator(llm=self.generator_llm)
        self.gate2 = Gate2Verifier(llm=self.gate2_llm)
        self.reviser = TargetedReviser(llm=self.reviser_llm)

    def _create_llm(self, model: str) -> ChatNVIDIA:
        """Helper to create a configured ChatNVIDIA client."""
        return ChatNVIDIA(
            model=model,
            api_key=self.api_key,
            base_url=Config.NVIDIA_BASE_URL,
            temperature=0.0,
        )

    def run(
        self,
        user_query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        doc_profile: Optional[DocumentProfile] = None,
        on_step: Optional[Callable[[AgentStepLog], None]] = None,
    ) -> AgentState:
        """Executes the full agentic pipeline."""
        state = AgentState(
            user_query=user_query,
            chat_history=chat_history or [],
            doc_profile=doc_profile,
        )

        def log_step(name: str, status: str, summary: str, details: Optional[Dict] = None) -> None:
            step_log = AgentStepLog(step_name=name, status=status, summary=summary, details=details or {})
            state.logs.append(step_log)
            if on_step:
                on_step(step_log)

        # ======================================================================
        # [1] Intent Router & Guardrails
        # ======================================================================
        r_model = self.subagent_models["router"]
        log_step("[1] Router", "running", f"Subagent Router ({r_model}): Đang phân loại ý định cho: '{user_query}'...")
        state.router_output = self.router.route(
            user_query=user_query,
            chat_history=state.chat_history,
            doc_profile=doc_profile,
        )
        intent = state.router_output.intent

        if intent in {"chitchat", "clarification", "out_of_scope"} or state.router_output.direct_response:
            log_step(
                "[1] Router",
                "success",
                f"Định tuyến: {intent} -> Trả lời trực tiếp.",
                {"subagent": "Router", "model": r_model, "intent": intent},
            )
            state.final_answer = state.router_output.direct_response or "Tôi có thể giúp gì cho bạn?"
            return state

        if intent == "doc_summary":
            log_step(
                "[1] Router",
                "success",
                "Định tuyến: Yêu cầu tóm tắt tài liệu.",
                {"subagent": "Router", "model": r_model, "intent": intent},
            )
            state.final_answer = "TRIGGER_DOC_SUMMARY"
            return state

        log_step(
            "[1] Router",
            "success",
            "Định tuyến: Hỏi đáp tài liệu (doc_qa). Chuyển sang Bước [2].",
            {"subagent": "Router", "model": r_model, "intent": intent},
        )

        # ======================================================================
        # [2] - [4] Gate 1 Corrective Retrieval Loop
        # ======================================================================
        retry_context: Optional[str] = None
        max_attempts = AgentConfig.MAX_RETRIEVE_RETRIES + 1
        rw_model = self.subagent_models["rewriter"]
        g1_model = self.subagent_models["gate1"]

        while state.attempt_count <= max_attempts:
            # Bước [2]: Query Rewriter
            log_step(
                f"[2] Rewrite (Lần {state.attempt_count})",
                "running",
                f"Subagent Rewriter ({rw_model}): Viết lại truy vấn (Lần thử {state.attempt_count}/{max_attempts})...",
            )
            state.rewrite_output = self.rewriter.rewrite(
                original_query=user_query,
                chat_history=state.chat_history,
                doc_profile=doc_profile,
                retry_context=retry_context,
            )
            state.previous_queries.append(state.rewrite_output.standalone_query)
            log_step(
                f"[2] Rewrite (Lần {state.attempt_count})",
                "success",
                f"Truy vấn độc lập: '{state.rewrite_output.standalone_query}'",
                {
                    "subagent": "Query Rewriter",
                    "model": rw_model,
                    "standalone_query": state.rewrite_output.standalone_query,
                    "sub_queries": state.rewrite_output.sub_queries,
                    "bm25_keywords": state.rewrite_output.bm25_keywords,
                },
            )

            # Bước [3]: Hybrid Retrieval -> Rerank -> Evidence Pool
            log_step(
                f"[3] Hybrid Retrieve (Lần {state.attempt_count})",
                "running",
                "Đang chạy Hybrid Search (Qdrant Dense + BM25) và Cross-Encoder Rerank...",
            )
            state.evidence_pool = self.retriever.retrieve(
                rewrite=state.rewrite_output,
                existing_pool=state.evidence_pool,
                top_k=AgentConfig.RERANK_TOP_K,
            )
            log_step(
                f"[3] Hybrid Retrieve (Lần {state.attempt_count})",
                "success",
                f"Tích lũy được {len(state.evidence_pool)} đoạn bằng chứng trong Evidence Pool.",
                {"total_evidence_chunks": len(state.evidence_pool)},
            )

            # Bước [4]: GATE 1 Evaluation
            log_step(
                f"[4] GATE 1 (Lần {state.attempt_count})",
                "running",
                f"Subagent Gate 1 ({g1_model}): Đang thẩm định mức độ đầy đủ của bằng chứng...",
            )
            state.gate1_output = self.gate1.grade(
                standalone_query=state.rewrite_output.standalone_query,
                evidence_pool=state.evidence_pool,
                attempt_count=state.attempt_count,
            )

            g1_status = state.gate1_output.status
            log_step(
                f"[4] GATE 1 (Lần {state.attempt_count})",
                "success" if g1_status == "SUFFICIENT" else "warning",
                f"GATE 1 Đánh giá: {g1_status}. Chunks hợp lệ: {len(state.gate1_output.relevant_chunk_ids)}.",
                {
                    "subagent": "Gate 1 Grader",
                    "model": g1_model,
                    "status": g1_status,
                    "missing_aspects": state.gate1_output.missing_aspects,
                    "reasoning": state.gate1_output.reasoning,
                },
            )

            if g1_status == "SUFFICIENT":
                break

            # Handle PARTIAL or INSUFFICIENT
            if state.attempt_count < max_attempts:
                state.attempt_count += 1
                retry_context = (
                    f"Lần trước đã tìm: {', '.join(state.previous_queries)}. "
                    f"Còn thiếu thông tin về: {', '.join(state.gate1_output.missing_aspects)}. "
                    f"Hãy đổi chiến lược tìm kiếm để bổ sung các ý còn thiếu."
                )
                log_step("GATE 1 Retry", "retry", f"Bằng chứng chưa đủ. Kích hoạt viết lại query lần {state.attempt_count}...")
            else:
                # Exceeded retries
                if g1_status == "INSUFFICIENT" and not state.gate1_output.relevant_chunk_ids:
                    log_step("GATE 1 Stop", "failed", "Đã hết lượt retry và không có bằng chứng. Dừng luồng.")
                    state.final_answer = "Tài liệu không có thông tin này."
                    return state

                # If partial evidence remains, proceed with partial flag
                state.is_partial_evidence = True
                log_step("GATE 1 Partial", "warning", "Hết lượt retry. Chuyển sang Bước [5] ở chế độ trả lời một phần.")
                break

        # Filter verified chunks for generation
        relevant_ids = set(state.gate1_output.relevant_chunk_ids) if state.gate1_output else set()
        verified_chunks: Dict[str, DocumentChunk] = {
            cid: chunk for cid, chunk in state.evidence_pool.items()
            if (cid in relevant_ids or not relevant_ids)
        }
        if not verified_chunks:
            verified_chunks = state.evidence_pool

        # ======================================================================
        # [5] Constrained Generator
        # ======================================================================
        gen_model = self.subagent_models["generator"]
        log_step(
            "[5] Generate",
            "running",
            f"Subagent Generator ({gen_model}): Đang sinh câu trả lời bám sát ngữ cảnh kèm trích dẫn [C1], [C2]...",
        )
        state.draft_answer = self.generator.generate(
            user_query=user_query,
            verified_chunks=verified_chunks,
            is_partial_evidence=state.is_partial_evidence,
            missing_aspects=state.gate1_output.missing_aspects if state.gate1_output else [],
        )
        log_step(
            "[5] Generate",
            "success",
            "Đã tạo câu trả lời nháp. Chuyển sang GATE 2 Thẩm định độc lập.",
            {"subagent": "Constrained Generator", "model": gen_model},
        )

        # ======================================================================
        # [6] - [7] Gate 2 Multi-Aspect Verification & Revision Loop
        # ======================================================================
        state.revision_attempt = 0
        max_revisions = AgentConfig.MAX_REVISION_LOOPS
        g2_model = self.subagent_models["gate2"]
        rev_model = self.subagent_models["reviser"]
        is_anti_bias = g2_model != gen_model

        while state.revision_attempt <= max_revisions:
            bias_note = " (Mô hình độc lập - Chống Bias)" if is_anti_bias else ""
            log_step(
                f"[6] GATE 2 (Vòng {state.revision_attempt})",
                "running",
                f"Subagent Gate 2 ({g2_model}){bias_note}: Thẩm định 4 tiêu chí (Faithfulness, Relevance, Consistency, Citation)...",
            )
            state.verification_report = self.gate2.verify(
                user_query=user_query,
                draft_answer=state.draft_answer,
                verified_chunks=verified_chunks,
            )

            report = state.verification_report
            if report.is_passed:
                log_step(
                    f"[6] GATE 2 (Vòng {state.revision_attempt})",
                    "success",
                    f"GATE 2 ĐẠT CHUẨN! Faithfulness: {report.faithfulness_score:.0%}, Relevance: {report.relevance_score:.0%}.",
                    {
                        "subagent": "Gate 2 Verifier",
                        "model": g2_model,
                        "unbiased_critic": is_anti_bias,
                        "faithfulness": report.faithfulness_score,
                        "relevance": report.relevance_score,
                        "consistent": report.is_consistent,
                    },
                )
                state.final_answer = state.draft_answer
                state.is_verified = True
                break

            # If not passed
            log_step(
                f"[6] GATE 2 (Vòng {state.revision_attempt})",
                "warning",
                f"GATE 2 PHÁT HIỆN LỖI: {len(report.failed_claims)} mệnh đề vi phạm. Faithfulness: {report.faithfulness_score:.0%}.",
                {
                    "subagent": "Gate 2 Verifier",
                    "model": g2_model,
                    "unbiased_critic": is_anti_bias,
                    "failed_claims_count": len(report.failed_claims),
                    "instructions": report.revision_instructions,
                },
            )

            if state.revision_attempt < max_revisions:
                state.revision_attempt += 1
                log_step(
                    f"[7] Revise (Vòng {state.revision_attempt})",
                    "running",
                    f"Subagent Reviser ({rev_model}): Hiệu đính theo feedback của Gate 2 (Vòng {state.revision_attempt}/{max_revisions})...",
                )
                state.draft_answer = self.reviser.revise(
                    draft_answer=state.draft_answer,
                    verified_chunks=verified_chunks,
                    report=report,
                )
                log_step(
                    f"[7] Revise (Vòng {state.revision_attempt})",
                    "success",
                    "Đã hoàn thành bản hiệu đính. Quay lại GATE 2 để thẩm định lại.",
                    {"subagent": "Targeted Reviser", "model": rev_model},
                )
            else:
                # Exceeded revision loops -> Safe Fallback
                log_step("[7] Safe Fallback", "warning", "Đã hết lượt hiệu đính. Kích hoạt cơ chế Hạ Cánh An Toàn (Safe Fallback).")
                state.final_answer = self.reviser.safe_fallback(report)
                state.is_verified = False
                break

        return state

