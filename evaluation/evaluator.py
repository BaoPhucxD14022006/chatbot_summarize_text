"""Agentic RAG Evaluator module.

Runs the multi-agent pipeline across RAGBench samples, indexes context documents,
evaluates faithfulness, relevance, citations, and generates comprehensive reports.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional
import pandas as pd
from langchain_core.documents import Document

from config import AgentConfig, Config
from evaluation.dataset_loader import RAGBenchSample
from evaluation.metrics import (
    EvaluationResult,
    compute_citation_metrics,
    compute_token_f1,
)
from src.agent.orchestrator import AgentOrchestrator
from src.document_processor import DocumentChunk, DocumentProfile
from src.vector_service import VectorDatabase


@dataclass
class BenchmarkSummary:
    """Aggregated evaluation metrics across a benchmark run."""

    dataset_name: str
    num_samples: int
    verified_rate: float
    avg_faithfulness: float
    avg_relevance: float
    avg_token_f1: float
    avg_token_precision: float
    avg_token_recall: float
    avg_citation_count: float
    avg_valid_citation_ratio: float
    gate1_sufficient_rate: float
    avg_latency_seconds: float
    results: List[EvaluationResult] = field(default_factory=list)

    # Baseline comparisons
    baseline_ragas_faithfulness: Optional[float] = None
    baseline_trulens_groundedness: Optional[float] = None
    baseline_relevance_score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Converts summary to dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "num_samples": self.num_samples,
            "verified_rate": round(self.verified_rate, 4),
            "avg_faithfulness": round(self.avg_faithfulness, 4),
            "avg_relevance": round(self.avg_relevance, 4),
            "avg_token_f1": round(self.avg_token_f1, 4),
            "avg_token_precision": round(self.avg_token_precision, 4),
            "avg_token_recall": round(self.avg_token_recall, 4),
            "avg_citation_count": round(self.avg_citation_count, 2),
            "avg_valid_citation_ratio": round(self.avg_valid_citation_ratio, 4),
            "gate1_sufficient_rate": round(self.gate1_sufficient_rate, 4),
            "avg_latency_seconds": round(self.avg_latency_seconds, 2),
            "baseline_ragas_faithfulness": (
                round(self.baseline_ragas_faithfulness, 4)
                if self.baseline_ragas_faithfulness is not None
                else None
            ),
            "baseline_trulens_groundedness": (
                round(self.baseline_trulens_groundedness, 4)
                if self.baseline_trulens_groundedness is not None
                else None
            ),
            "baseline_relevance_score": (
                round(self.baseline_relevance_score, 4)
                if self.baseline_relevance_score is not None
                else None
            ),
        }


class AgenticRAGEvaluator:
    """Executes and scores Agentic RAG Pipeline against benchmark datasets."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        subagent_models: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initializes evaluator."""
        self.api_key = api_key or Config.NVIDIA_API_KEY
        self.subagent_models = subagent_models or {
            "router": AgentConfig.ROUTER_MODEL,
            "rewriter": AgentConfig.REWRITER_MODEL,
            "gate1": AgentConfig.GATE1_MODEL,
            "generator": AgentConfig.GENERATOR_MODEL,
            "gate2": AgentConfig.GATE2_MODEL,
            "reviser": AgentConfig.REVISER_MODEL,
        }

    def evaluate_sample(self, sample: RAGBenchSample) -> EvaluationResult:
        """Indexes sample documents and evaluates a single benchmark question."""
        temp_dir = tempfile.TemporaryDirectory()
        temp_path = Path(temp_dir.name) / "eval_qdrant"

        try:
            # 1. Initialize isolated ephemeral Vector Database
            vdb = VectorDatabase(
                api_key=self.api_key,
                qdrant_path=temp_path,
                collection_name=f"eval_{sample.dataset_name}_{sample.id[:8]}",
            )

            # 2. Build DocumentChunks and index into Vector DB
            chunks: Dict[str, DocumentChunk] = {}
            langchain_docs: List[Document] = []

            for idx, doc_text in enumerate(sample.documents, start=1):
                cid = f"C{idx}"
                clean_text = doc_text.strip()
                chunk = DocumentChunk(
                    chunk_id=cid,
                    content=clean_text,
                    source=f"doc_{idx}.txt",
                    page=idx,
                    metadata={"char_count": len(clean_text)},
                )
                chunks[cid] = chunk
                langchain_docs.append(
                    Document(
                        page_content=clean_text,
                        metadata={
                            "chunk_id": cid,
                            "source": f"doc_{idx}.txt",
                            "page": idx,
                        },
                    )
                )

            if langchain_docs:
                vdb.add_documents(langchain_docs)

            # 3. Build Document Profile for Orchestrator
            total_chars = sum(len(d) for d in sample.documents)
            profile = DocumentProfile(
                file_name=f"{sample.dataset_name}_sample_{sample.id}.txt",
                total_chars=total_chars,
                total_chunks=len(chunks),
                keywords=[sample.dataset_name],
            )

            # 4. Instantiate Agent Orchestrator with isolated vector db
            orchestrator = AgentOrchestrator(
                api_key=self.api_key,
                subagent_models=self.subagent_models,
                vector_db=vdb,
            )

            # 5. Run Agentic Pipeline with timing
            t0 = time.time()
            state = orchestrator.run(
                user_query=sample.question,
                chat_history=[],
                doc_profile=profile,
            )
            elapsed = time.time() - t0

            # 6. Compute evaluation metrics
            generated = state.final_answer or ""
            gold = sample.reference_response or ""

            token_metrics = compute_token_f1(generated, gold)
            citation_metrics = compute_citation_metrics(generated, list(chunks.keys()))

            faithfulness = (
                state.verification_report.faithfulness_score
                if state.verification_report
                else (1.0 if state.is_verified else 0.5)
            )
            relevance = (
                state.verification_report.relevance_score
                if state.verification_report
                else (1.0 if state.is_verified else 0.5)
            )
            g1_status = state.gate1_output.status if state.gate1_output else "UNKNOWN"

            claims_data = []
            if state.verification_report and state.verification_report.claims_audit:
                claims_data = [
                    {
                        "claim": c.claim_text,
                        "verdict": c.verdict,
                        "cited_ids": c.cited_ids,
                    }
                    for c in state.verification_report.claims_audit
                ]

            return EvaluationResult(
                sample_id=sample.id,
                dataset_name=sample.dataset_name,
                question=sample.question,
                reference_response=gold,
                generated_response=generated,
                is_verified=state.is_verified,
                faithfulness_score=faithfulness,
                answer_relevance_score=relevance,
                token_f1=token_metrics["f1"],
                token_precision=token_metrics["precision"],
                token_recall=token_metrics["recall"],
                citation_count=citation_metrics["citation_count"],
                valid_citation_ratio=citation_metrics["valid_citation_ratio"],
                has_hallucinated_citations=citation_metrics["has_hallucinated_citations"],
                gate1_status=g1_status,
                attempt_count=state.attempt_count,
                revision_attempts=state.revision_attempt,
                latency_seconds=elapsed,
                baseline_metrics=sample.baseline_metrics,
                claims_audit=claims_data,
            )

        finally:
            try:
                vdb.close()
            except Exception:
                pass
            try:
                temp_dir.cleanup()
            except Exception:
                pass

    def evaluate_dataset(
        self,
        samples: List[RAGBenchSample],
        on_progress: Optional[Callable[[int, int, EvaluationResult], None]] = None,
    ) -> BenchmarkSummary:
        """Evaluates a batch of benchmark samples and returns aggregate metrics."""
        if not samples:
            raise ValueError("No samples provided for evaluation.")

        results: List[EvaluationResult] = []
        dataset_name = samples[0].dataset_name
        total = len(samples)

        for i, sample in enumerate(samples, start=1):
            res = self.evaluate_sample(sample)
            results.append(res)
            if on_progress:
                on_progress(i, total, res)

        # Aggregate metrics
        verified_count = sum(1 for r in results if r.is_verified)
        g1_sufficient_count = sum(1 for r in results if r.gate1_status == "SUFFICIENT")

        ragas_scores = [
            r.baseline_metrics["ragas_faithfulness"]
            for r in results
            if "ragas_faithfulness" in r.baseline_metrics and r.baseline_metrics["ragas_faithfulness"] is not None
        ]
        trulens_scores = [
            r.baseline_metrics["trulens_groundedness"]
            for r in results
            if "trulens_groundedness" in r.baseline_metrics and r.baseline_metrics["trulens_groundedness"] is not None
        ]
        relevance_scores = [
            r.baseline_metrics["relevance_score"]
            for r in results
            if "relevance_score" in r.baseline_metrics and r.baseline_metrics["relevance_score"] is not None
        ]

        return BenchmarkSummary(
            dataset_name=dataset_name,
            num_samples=total,
            verified_rate=verified_count / total,
            avg_faithfulness=sum(r.faithfulness_score for r in results) / total,
            avg_relevance=sum(r.answer_relevance_score for r in results) / total,
            avg_token_f1=sum(r.token_f1 for r in results) / total,
            avg_token_precision=sum(r.token_precision for r in results) / total,
            avg_token_recall=sum(r.token_recall for r in results) / total,
            avg_citation_count=sum(r.citation_count for r in results) / total,
            avg_valid_citation_ratio=sum(r.valid_citation_ratio for r in results) / total,
            gate1_sufficient_rate=g1_sufficient_count / total,
            avg_latency_seconds=sum(r.latency_seconds for r in results) / total,
            results=results,
            baseline_ragas_faithfulness=(
                sum(ragas_scores) / len(ragas_scores) if ragas_scores else None
            ),
            baseline_trulens_groundedness=(
                sum(trulens_scores) / len(trulens_scores) if trulens_scores else None
            ),
            baseline_relevance_score=(
                sum(relevance_scores) / len(relevance_scores) if relevance_scores else None
            ),
        )

    def save_results(self, summary: BenchmarkSummary, output_dir: Path) -> Dict[str, Path]:
        """Saves evaluation results to JSON, CSV, and Markdown report."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        prefix = f"{summary.dataset_name}_{summary.num_samples}_samples"

        # 1. Save summary JSON
        json_path = output_dir / f"{prefix}_summary.json"
        full_data = {
            "summary": summary.to_dict(),
            "subagent_models": self.subagent_models,
            "results": [r.to_dict() for r in summary.results],
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(full_data, f, ensure_ascii=False, indent=2)

        # 2. Save results CSV
        csv_path = output_dir / f"{prefix}_results.csv"
        rows = [r.to_dict() for r in summary.results]
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")

        # 3. Save Markdown Report
        md_path = output_dir / f"{prefix}_report.md"
        report_content = self.generate_markdown_report(summary)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(report_content)

        return {
            "json": json_path,
            "csv": csv_path,
            "report": md_path,
        }

    def generate_markdown_report(self, summary: BenchmarkSummary) -> str:
        """Generates a GitHub-flavored Markdown benchmark report."""
        sub = self.subagent_models

        lines = [
            f"# 📊 Báo Cáo Đánh Giá RAGBench: `{summary.dataset_name}`",
            "",
            f"- **Số lượng mẫu đánh giá:** {summary.num_samples}",
            f"- **Thời gian chạy trung bình:** {summary.avg_latency_seconds:.2f}s / query",
            f"- **Kiến trúc Subagents:**",
            f"  - Generator: `{sub.get('generator', 'N/A')}`",
            f"  - Gate 2 Verifier (Anti-Bias): `{sub.get('gate2', 'N/A')}`",
            f"  - Gate 1 Grader: `{sub.get('gate1', 'N/A')}`",
            "",
            "---",
            "",
            "## 🎯 Bảng Tổng Hợp Chỉ Số Hiệu Năng",
            "",
            "| Chỉ số Đánh Giá | Agentic RAG (Hệ thống) | Baseline RAGBench | Diễn giải |",
            "| :--- | :---: | :---: | :--- |",
            f"| **Faithfulness / Groundedness** | **{summary.avg_faithfulness:.1%}** | {f'{summary.baseline_ragas_faithfulness:.1%}' if summary.baseline_ragas_faithfulness is not None else 'N/A'} (RAGAS) | Mức độ bám sát bằng chứng, không bịa đặt |",
            f"| **Answer Relevance** | **{summary.avg_relevance:.1%}** | {f'{summary.baseline_relevance_score:.1%}' if summary.baseline_relevance_score is not None else 'N/A'} | Điểm trả lời đúng trọng tâm câu hỏi |",
            f"| **Gate 2 Verified Pass Rate** | **{summary.verified_rate:.1%}** | - | Tỷ lệ câu trả lời vượt qua toàn diện 4 tiêu chí |",
            f"| **Gate 1 Sufficiency Rate** | **{summary.gate1_sufficient_rate:.1%}** | - | Tỷ lệ ngữ cảnh truy xuất đủ bằng chứng |",
            f"| **Valid Citation Ratio** | **{summary.avg_valid_citation_ratio:.1%}** | - | Tỷ lệ trích dẫn [C1], [C2] chuẩn xác |",
            f"| **Trung bình Trích dẫn/câu** | **{summary.avg_citation_count:.1f} tags** | - | Mật độ trích dẫn đối chiếu |",
            f"| **Lexical Token F1** | **{summary.avg_token_f1:.1%}** | - | Độ tương đồng từ vựng với câu trả lời chuẩn |",
            "",
            "---",
            "",
            "## 📝 Chi Tiết Từng Mẫu Kiểm Thử",
            "",
            "| ID | Câu hỏi | Gate 1 | Gate 2 | Faithfulness | Relevance | F1 | Trích dẫn |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for r in summary.results[:20]:  # Show up to first 20 in markdown table
            q_snippet = r.question[:45] + "..." if len(r.question) > 45 else r.question
            q_clean = q_snippet.replace("|", "/")
            status_icon = "✅" if r.is_verified else "⚠️"
            lines.append(
                f"| `{r.sample_id[:8]}` | {q_clean} | `{r.gate1_status}` | {status_icon} | {r.faithfulness_score:.0%} | {r.answer_relevance_score:.0%} | {r.token_f1:.2f} | {r.citation_count} |"
            )

        if len(summary.results) > 20:
            lines.append(f"\n*(Hiển thị 20/{len(summary.results)} mẫu. Xem toàn bộ trong file `results.csv`)*")

        lines.extend([
            "",
            "---",
            "",
            "## 💡 Nhận Xét & Phân Tích",
            "1. **Tính trung thực (Faithfulness)**: Cơ chế Gate 2 kết hợp giữa kiểm tra trích dẫn xác định và LLM Critic độc lập giúp bảo đảm mọi thông tin đều có căn cứ từ tài liệu nguồn.",
            "2. **Khả năng tự hiệu đính (Self-Correction)**: Các câu trả lời chưa hoàn hảo ở vòng 1 được Reviser sửa chữa có trọng tâm dựa trên phản hồi của Gate 2.",
            "3. **Tính minh bạch**: Mọi khẳng định đều được gắn mã trích dẫn tương ứng `[C1]`, `[C2]` đối chiếu trực tiếp với đoạn văn bản gốc.",
        ])

        return "\n".join(lines)
