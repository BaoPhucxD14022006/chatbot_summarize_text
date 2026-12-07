"""Unit tests for the RAGBench evaluation module."""

from pathlib import Path
import tempfile
import unittest

from evaluation.dataset_loader import RAGBenchDatasetLoader, RAGBenchSample
from evaluation.evaluator import AgenticRAGEvaluator, BenchmarkSummary
from evaluation.metrics import (
    EvaluationResult,
    compute_citation_metrics,
    compute_token_f1,
    extract_citations,
    normalize_text,
)


class TestMetrics(unittest.TestCase):
    """Test metric computation functions."""

    def test_normalize_text(self):
        raw = "Hello, World! [C1] This is a TEST."
        norm = normalize_text(raw)
        self.assertEqual(norm, "hello world this is a test")

    def test_token_f1_exact_match(self):
        text = "COVID-19 spreads through droplets"
        res = compute_token_f1(text, text)
        self.assertEqual(res["f1"], 1.0)
        self.assertEqual(res["precision"], 1.0)
        self.assertEqual(res["recall"], 1.0)

    def test_token_f1_disjoint(self):
        res = compute_token_f1("apple banana", "orange grape")
        self.assertEqual(res["f1"], 0.0)

    def test_token_f1_partial(self):
        res = compute_token_f1("the vaccine is safe", "the vaccine is effective")
        self.assertTrue(0.0 < res["f1"] < 1.0)
        self.assertEqual(res["precision"], 0.75)  # 3 of 4 tokens match

    def test_citation_metrics_valid(self):
        text = "Bằng chứng cho thấy số liệu tăng [C1] và đạt đỉnh [C2]."
        res = compute_citation_metrics(text, valid_chunk_ids=["C1", "C2", "C3"])
        self.assertEqual(res["citation_count"], 2)
        self.assertEqual(res["valid_citation_ratio"], 1.0)
        self.assertFalse(res["has_hallucinated_citations"])

    def test_citation_metrics_hallucinated(self):
        text = "Số liệu chưa kiểm chứng [C99]."
        res = compute_citation_metrics(text, valid_chunk_ids=["C1", "C2"])
        self.assertEqual(res["citation_count"], 1)
        self.assertEqual(res["valid_citation_ratio"], 0.0)
        self.assertTrue(res["has_hallucinated_citations"])
        self.assertIn("C99", res["hallucinated_citations"])


class TestDatasetLoader(unittest.TestCase):
    """Test loading RAGBench parquet splits."""

    def setUp(self):
        self.loader = RAGBenchDatasetLoader()

    def test_list_available_datasets(self):
        available = self.loader.list_available_datasets()
        self.assertIn("covidqa", available)
        self.assertIn("hotpotqa", available)

    def test_load_split_with_limit(self):
        samples = self.loader.load_split("covidqa", split="test", limit=3, seed=123)
        self.assertEqual(len(samples), 3)
        s = samples[0]
        self.assertIsInstance(s, RAGBenchSample)
        self.assertTrue(len(s.question) > 0)
        self.assertTrue(len(s.documents) > 0)
        self.assertTrue(len(s.reference_response) > 0)


class TestBenchmarkSummaryAndReport(unittest.TestCase):
    """Test aggregation and report generation."""

    def test_summary_and_report_generation(self):
        res1 = EvaluationResult(
            sample_id="test_001",
            dataset_name="covidqa",
            question="What are symptoms?",
            reference_response="Fever and cough",
            generated_response="Fever and cough [C1]",
            is_verified=True,
            faithfulness_score=1.0,
            answer_relevance_score=1.0,
            token_f1=1.0,
            token_precision=1.0,
            token_recall=1.0,
            citation_count=1,
            valid_citation_ratio=1.0,
            has_hallucinated_citations=False,
            gate1_status="SUFFICIENT",
            attempt_count=1,
            revision_attempts=0,
            latency_seconds=1.5,
            baseline_metrics={"ragas_faithfulness": 1.0},
        )

        summary = BenchmarkSummary(
            dataset_name="covidqa",
            num_samples=1,
            verified_rate=1.0,
            avg_faithfulness=1.0,
            avg_relevance=1.0,
            avg_token_f1=1.0,
            avg_token_precision=1.0,
            avg_token_recall=1.0,
            avg_citation_count=1.0,
            avg_valid_citation_ratio=1.0,
            gate1_sufficient_rate=1.0,
            avg_latency_seconds=1.5,
            results=[res1],
            baseline_ragas_faithfulness=1.0,
        )

        evaluator = AgenticRAGEvaluator()
        report = evaluator.generate_markdown_report(summary)
        self.assertIn("covidqa", report)
        self.assertIn("100.0%", report)
        self.assertIn("Faithfulness", report)

        temp_dir = tempfile.TemporaryDirectory()
        try:
            saved = evaluator.save_results(summary, Path(temp_dir.name))
            self.assertTrue(saved["json"].exists())
            self.assertTrue(saved["csv"].exists())
            self.assertTrue(saved["report"].exists())
        finally:
            temp_dir.cleanup()


if __name__ == "__main__":
    unittest.main()

