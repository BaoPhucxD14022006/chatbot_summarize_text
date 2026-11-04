"""Unit and integration tests for the Agentic RAG Pipeline (Steps 1 to 7)."""

import tempfile
from pathlib import Path
import unittest
from src.agent.gate2_verifier import Gate2Verifier
from src.agent.reviser import TargetedReviser
from src.agent.router import IntentRouter
from src.agent.schemas import (
    ClaimAudit,
    Gate1Output,
    RewriteOutput,
    RouterOutput,
    VerificationReport,
)
from src.agent.utils import extract_json
from src.document_processor import DocumentChunk, DocumentChunker, DocumentProfile
from src.vector_service import VectorDatabase


class TestAgentSchemasAndUtils(unittest.TestCase):
    """Test data schemas and JSON extraction utility."""

    def test_json_extraction_raw(self):
        raw = '{"intent": "doc_qa", "confidence": 0.9, "reasoning": "Test", "direct_response": null}'
        parsed = extract_json(raw)
        self.assertEqual(parsed["intent"], "doc_qa")

    def test_json_extraction_markdown_fence(self):
        raw = '```json\n{"intent": "chitchat", "confidence": 1.0, "reasoning": "Greeting"}\n```'
        parsed = extract_json(raw)
        self.assertEqual(parsed["intent"], "chitchat")

    def test_json_extraction_with_surrounding_text(self):
        raw = 'Here is the result: {"status": "SUFFICIENT", "relevant_chunk_ids": ["C1"], "missing_aspects": [], "reasoning": "Done"} Thanks!'
        parsed = extract_json(raw)
        self.assertEqual(parsed["status"], "SUFFICIENT")

    def test_router_output_schema(self):
        output = RouterOutput(intent="doc_qa", confidence=0.95, reasoning="Test")
        self.assertEqual(output.intent, "doc_qa")
        self.assertIsNone(output.direct_response)

    def test_rewrite_output_schema(self):
        output = RewriteOutput(
            standalone_query="Hỏi về chi phí",
            sub_queries=["chi phí A", "chi phí B"],
            bm25_keywords=["chi phí", "ngân sách"],
        )
        self.assertEqual(len(output.sub_queries), 2)
        self.assertIn("chi phí", output.bm25_keywords)

    def test_gate1_output_schema(self):
        output = Gate1Output(
            status="PARTIAL",
            relevant_chunk_ids=["C1"],
            missing_aspects=["Thời gian hoàn thành"],
            reasoning="Chưa thấy mốc thời gian",
        )
        self.assertEqual(output.status, "PARTIAL")


class TestIntentRouterFastPath(unittest.TestCase):
    """Test deterministic fast-path of Intent Router."""

    def setUp(self):
        # Initialized without API call when hitting fast-path
        self.router = IntentRouter()

    def test_chitchat_greetings(self):
        res = self.router.route(user_query="Xin chào")
        self.assertEqual(res.intent, "chitchat")
        self.assertIsNotNone(res.direct_response)

    def test_chitchat_thanks(self):
        res = self.router.route(user_query="Cảm ơn bạn")
        self.assertEqual(res.intent, "chitchat")
        self.assertIsNotNone(res.direct_response)

    def test_doc_summary_without_document(self):
        res = self.router.route(user_query="Tóm tắt tài liệu này giúp tôi", doc_profile=None)
        self.assertEqual(res.intent, "doc_summary")
        self.assertIn("chưa tải lên tài liệu", res.direct_response)


class TestGate2VerifierDeterministic(unittest.TestCase):
    """Test deterministic citation checks in Gate 2."""

    def test_invalid_citation_id_caught(self):
        verified_chunks = {
            "C1": DocumentChunk(chunk_id="C1", content="Nội dung 1", source="doc.pdf"),
            "C2": DocumentChunk(chunk_id="C2", content="Nội dung 2", source="doc.pdf"),
        }
        draft_with_hallucinated_citation = "Chi phí là 100 triệu đồng [C99]."
        report = Gate2Verifier._deterministic_citation_check(
            draft_with_hallucinated_citation, list(verified_chunks.keys())
        )
        self.assertIsNotNone(report)
        self.assertIn("C99", report)

    def test_valid_citation_passes_deterministic(self):
        verified_chunks = {
            "C1": DocumentChunk(chunk_id="C1", content="Nội dung 1", source="doc.pdf"),
        }
        draft_valid = "Dự án bắt đầu vào năm 2026 [C1]."
        report = Gate2Verifier._deterministic_citation_check(
            draft_valid, list(verified_chunks.keys())
        )
        self.assertIsNone(report)


class TestTargetedReviserSafeFallback(unittest.TestCase):
    """Test deterministic safe fallback in Reviser."""

    def test_safe_fallback_with_supported_claims(self):
        report = VerificationReport(
            is_passed=False,
            faithfulness_score=0.5,
            relevance_score=0.8,
            is_consistent=True,
            citation_accurate=True,
            claims_audit=[
                ClaimAudit(
                    claim_text="Dự án có 5 giai đoạn",
                    cited_ids=["C1"],
                    verdict="SUPPORTED",
                    explanation="Có trong văn bản",
                ),
                ClaimAudit(
                    claim_text="Lợi nhuận ước tính 500 tỷ",
                    cited_ids=["C2"],
                    verdict="UNSUPPORTED",
                    explanation="Không có số liệu này",
                ),
            ],
            failed_claims=[],
        )
        fallback_text = TargetedReviser.safe_fallback(report)
        self.assertIn("Dự án có 5 giai đoạn [C1]", fallback_text)
        self.assertNotIn("500 tỷ", fallback_text)
        self.assertIn("Lưu ý xác thực", fallback_text)

    def test_safe_fallback_no_supported_claims(self):
        report = VerificationReport(
            is_passed=False,
            faithfulness_score=0.0,
            relevance_score=0.2,
            is_consistent=False,
            citation_accurate=False,
            claims_audit=[
                ClaimAudit(
                    claim_text="Thông tin sai",
                    cited_ids=["C1"],
                    verdict="CONTRADICTED",
                    explanation="Ngược nghĩa",
                )
            ],
        )
        fallback_text = TargetedReviser.safe_fallback(report)
        self.assertIn("không cung cấp đủ thông tin", fallback_text)


class TestDocumentChunkAndProfile(unittest.TestCase):
    """Test document chunking and profile generation."""

    def test_document_chunk_citation_header(self):
        chunk = DocumentChunk(
            chunk_id="C1",
            content="Đây là nội dung thử nghiệm.",
            source="baocao.pdf",
            page=3,
        )
        header = chunk.to_citation_header()
        self.assertIn("[C1]", header)
        self.assertIn("baocao.pdf", header)
        self.assertIn("Trang 3", header)

    def test_document_profile_context(self):
        profile = DocumentProfile(
            file_name="test.docx",
            total_chars=1200,
            total_chunks=4,
            keywords=["tài chính", "dự toán"],
        )
        prompt_text = profile.to_prompt_context()
        self.assertIn("test.docx", prompt_text)
        self.assertIn("tài chính", prompt_text)


class TestVectorServiceHybridBM25(unittest.TestCase):
    """Test BM25 and hybrid search in VectorDatabase."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.qdrant_dir = Path(self.temp_dir.name) / "qdrant"
        self.vdb = VectorDatabase(
            qdrant_path=self.qdrant_dir,
            collection_name="test_hybrid_collection",
        )

    def tearDown(self):
        self.vdb.close()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_bm25_search(self):
        from langchain_core.documents import Document

        docs = [
            Document(page_content="Công ty đạt doanh thu 50 tỷ đồng năm 2026", metadata={"chunk_id": "C1"}),
            Document(page_content="Chính sách bảo hành sản phẩm điện tử trong 12 tháng", metadata={"chunk_id": "C2"}),
        ]
        self.vdb.add_documents(docs)

        # Search for exact keyword
        results = self.vdb.search_bm25("doanh thu 50 tỷ", top_k=2)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].metadata.get("chunk_id"), "C1")


class TestMultiModelSubagentsAndAntiBias(unittest.TestCase):
    """Test multi-model subagent architecture and anti-bias model separation."""

    def test_subagent_models_configuration(self):
        from src.agent.orchestrator import AgentOrchestrator
        from unittest.mock import MagicMock

        custom_models = {
            "router": "nvidia/nemotron-3.5-bolt-e4b",
            "rewriter": "poolside/laguna-xs-2.1",
            "gate1": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "generator": "nvidia/nemotron-3.5-bolt-e4b",
            "gate2": "poolside/laguna-xs-2.1",
            "reviser": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        }

        mock_vdb = MagicMock()
        orchestrator = AgentOrchestrator(
            api_key="nvapi-test-dummy-key",
            subagent_models=custom_models,
            vector_db=mock_vdb,
        )

        self.assertEqual(orchestrator.subagent_models["router"], "nvidia/nemotron-3.5-bolt-e4b")
        self.assertEqual(orchestrator.subagent_models["rewriter"], "poolside/laguna-xs-2.1")
        self.assertEqual(orchestrator.subagent_models["gate1"], "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
        self.assertEqual(orchestrator.subagent_models["generator"], "nvidia/nemotron-3.5-bolt-e4b")
        self.assertEqual(orchestrator.subagent_models["gate2"], "poolside/laguna-xs-2.1")
        self.assertEqual(orchestrator.subagent_models["reviser"], "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")

        # Anti-bias verification: Generator and Gate 2 Verifier MUST use different models
        self.assertNotEqual(
            orchestrator.subagent_models["generator"],
            orchestrator.subagent_models["gate2"],
            "Gate 2 Verifier model must differ from Generator model to eliminate self-preference bias!"
        )

    def test_llm_service_subagent_models_injection(self):
        from src.ai_service import NvidiaLLMService
        from unittest.mock import MagicMock

        custom_subagents = {
            "router": "test-router",
            "rewriter": "test-rewriter",
            "gate1": "test-gate1",
            "generator": "test-gen",
            "gate2": "test-verifier",
            "reviser": "test-reviser",
        }

        service = NvidiaLLMService(
            api_key="nvapi-test-dummy-key",
            subagent_models=custom_subagents,
            vectordb=MagicMock(),
        )

        self.assertEqual(service.subagent_models, custom_subagents)
        self.assertEqual(service.agent.subagent_models["gate2"], "test-verifier")


if __name__ == "__main__":
    unittest.main()
