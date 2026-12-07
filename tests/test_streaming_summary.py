"""Unit tests for progressive streaming summarization and fast local chunking."""

import unittest
from unittest.mock import MagicMock

from src.ai_service import NvidiaLLMService
from src.document_processor import DocumentProfile, build_quick_profile, iter_fast_chunks


class TestFastChunkingAndProfile(unittest.TestCase):
    """Tests for iter_fast_chunks and build_quick_profile."""

    def test_iter_fast_chunks_empty(self):
        self.assertEqual(list(iter_fast_chunks("")), [])
        self.assertEqual(list(iter_fast_chunks("   \n\n  ")), [])

    def test_iter_fast_chunks_short_single_chunk(self):
        text = "Đây là một đoạn văn bản ngắn để kiểm tra."
        chunks = list(iter_fast_chunks(text, chunk_size=100, chunk_overlap=20))
        self.assertEqual(chunks, [text])

    def test_iter_fast_chunks_long_with_overlap_and_lazy_first_chunk(self):
        paragraphs = [f"Đoạn số {i}: Nội dung chi tiết về báo cáo kinh doanh quý {i}." for i in range(1, 20)]
        text = "\n\n".join(paragraphs)

        gen = iter_fast_chunks(text, chunk_size=220, chunk_overlap=40)
        first = next(gen)
        self.assertIn("Đoạn số 1", first)
        self.assertLessEqual(len(first), 220)

        rest = list(gen)
        self.assertGreaterEqual(len(rest), 2)
        all_chunks = [first] + rest
        # Verify final paragraph appears in last chunk
        self.assertIn("Đoạn số 19", all_chunks[-1])

    def test_build_quick_profile_without_api(self):
        text = (
            "Báo cáo tài chính doanh nghiệp năm 2026 phân tích doanh thu, lợi nhuận và chiến lược đầu tư.\n\n"
            "Doanh thu tăng trưởng ổn định qua từng quý nhờ chiến lược mở rộng thị trường."
        )
        pages = [{"page": 1, "text": text, "method": "native_text"}]
        profile = build_quick_profile(text, file_name="baocao.pdf", pages=pages)
        self.assertIsInstance(profile, DocumentProfile)
        self.assertEqual(profile.file_name, "baocao.pdf")
        self.assertEqual(profile.total_chunks, 1)
        self.assertTrue(len(profile.keywords) > 0)
        self.assertTrue(len(profile.sample_topics) > 0)


class TestStreamingSummarization(unittest.TestCase):
    """Tests for NvidiaLLMService progressive streaming and parallel summarization."""

    def _make_service_with_mock_chains(self) -> NvidiaLLMService:
        service = NvidiaLLMService(api_key="nvapi-test-dummy", vectordb=MagicMock())
        service._single_chunk_chain = MagicMock()
        service._total_summary_chain = MagicMock()
        return service

    def test_stream_summarize_document_fast_path(self):
        service = self._make_service_with_mock_chains()
        service._single_chunk_chain.stream.return_value = iter(["Tóm ", "tắt ", "nhanh."])

        tokens = list(
            service.stream_summarize_document(
                "Văn bản ngắn.",
                fast_path_max_chars=500,
            )
        )
        self.assertEqual("".join(tokens), "Tóm tắt nhanh.")
        service._single_chunk_chain.stream.assert_called_once()
        service._total_summary_chain.stream.assert_not_called()

    def test_stream_summarize_document_producer_consumer_long_doc(self):
        service = self._make_service_with_mock_chains()

        # Chunk 1 streams live via _single_chunk_chain.stream
        service._single_chunk_chain.stream.return_value = iter(["Ý chính ", "phần 1."])

        # Chunks 2..N run concurrently via invoke
        def _fake_invoke(payload):
            text = payload["chunk_text"]
            if "SectionB" in text:
                return "Ý chính phần 2."
            if "SectionC" in text:
                return "Ý chính phần 3."
            return "Ý chính bổ sung."

        service._single_chunk_chain.invoke.side_effect = _fake_invoke
        service._total_summary_chain.stream.return_value = iter(["Kết luận ", "chung."])

        long_text = (
            ("SectionA " * 18)
            + "\n\n"
            + ("SectionB " * 18)
            + "\n\n"
            + ("SectionC " * 18)
        )

        output_pieces = list(
            service.stream_summarize_document(
                long_text,
                fast_path_max_chars=50,
                chunk_size=180,
                chunk_overlap=0,
                max_workers=2,
            )
        )
        full_text = "".join(output_pieces)

        self.assertIn("#### Phần 1", full_text)
        self.assertIn("Ý chính phần 1.", full_text)
        self.assertIn("#### Phần 2", full_text)
        self.assertIn("Ý chính phần 2.", full_text)
        self.assertIn("#### Phần 3", full_text)
        self.assertIn("Ý chính phần 3.", full_text)
        self.assertIn("### Tổng Kết Toàn Cục", full_text)
        self.assertIn("Kết luận chung.", full_text)

        # Verify strict ordering: Phần 1 < Phần 2 < Phần 3 < Tổng Kết Toàn Cục
        self.assertLess(full_text.index("#### Phần 1"), full_text.index("#### Phần 2"))
        self.assertLess(full_text.index("#### Phần 2"), full_text.index("#### Phần 3"))
        self.assertLess(full_text.index("#### Phần 3"), full_text.index("### Tổng Kết Toàn Cục"))

        service._single_chunk_chain.stream.assert_called_once()
        service._total_summary_chain.stream.assert_called_once()

    def test_summarize_total_chunks_parallel_preserves_order_and_progress(self):
        service = self._make_service_with_mock_chains()
        service._single_chunk_chain.invoke.side_effect = lambda p: f"Sum({p['chunk_text']})"
        service._total_summary_chain.invoke.side_effect = lambda p: f"FINAL:[{p['final_text']}]"

        progress_calls = []
        result = service.summarize_total_chunks(
            ["C1", "C2", "C3"],
            on_progress=lambda done, total: progress_calls.append((done, total)),
        )

        self.assertEqual(result, "FINAL:[Sum(C1)\n\nSum(C2)\n\nSum(C3)]")
        self.assertEqual(len(progress_calls), 3)
        self.assertEqual(sorted(d for d, _ in progress_calls), [1, 2, 3])
        self.assertTrue(all(t == 3 for _, t in progress_calls))


if __name__ == "__main__":
    unittest.main()
