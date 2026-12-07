"""CLI Runner for RAGBench Evaluation.

Usage:
    python evaluation/run_evaluation.py --dataset covidqa --split test --num_samples 5
    python evaluation/run_evaluation.py --dataset hotpotqa --num_samples 10
    python evaluation/run_evaluation.py --dry-run
"""

import argparse
import os
from pathlib import Path
import sys
import time

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Ensure UTF-8 output on Windows terminals
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import load_dotenv
load_dotenv(dotenv_path=BASE_DIR / ".env")

from evaluation.dataset_loader import RAGBenchDatasetLoader
from evaluation.evaluator import AgenticRAGEvaluator
from evaluation.metrics import compute_token_f1


def parse_args() -> argparse.Namespace:
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run RAGBench evaluation on Agentic RAG Pipeline."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="covidqa",
        help="Dataset name (e.g., 'covidqa', 'hotpotqa', 'emanual', 'finqa', 'all'). Default: 'covidqa'.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "validation", "train"],
        help="Dataset split to evaluate. Default: 'test'.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples to evaluate (0 for all samples in split). Default: 5.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation/results",
        help="Directory to save evaluation reports and CSVs. Default: 'evaluation/results'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sample reproducibility. Default: 42.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Runs dataset loading and schema validation without making LLM API calls.",
    )
    return parser.parse_args()


def run_dry_run(loader: RAGBenchDatasetLoader, dataset_name: str, split: str) -> None:
    """Validates dataset loading and structure without API calls."""
    print(f"\n[DRY RUN] Đang kiểm tra cấu trúc tập dữ liệu '{dataset_name}' ({split})...")
    samples = loader.load_split(dataset_name=dataset_name, split=split, limit=3)
    print(f"[DRY RUN] Đã nạp thành công {len(samples)} mẫu thử nghiệm.")

    for i, s in enumerate(samples, 1):
        print(f"\n--- Mẫu {i} (ID: {s.id}) ---")
        print(f"Câu hỏi: {s.question}")
        print(f"Số lượng đoạn tài liệu ngữ cảnh: {len(s.documents)}")
        print(f"Câu trả lời tham chiếu: {s.reference_response[:100]}...")
        f1_check = compute_token_f1(s.reference_response, s.reference_response)
        print(f"Kiểm tra F1 chuẩn tắc: {f1_check}")
        print(f"Baseline metrics: {s.baseline_metrics}")

    print("\n[OK] DRY RUN THANH CONG: Du lieu RAGBench hop le va san sang danh gia!")


def main() -> None:
    """Main CLI execution flow."""
    args = parse_args()
    loader = RAGBenchDatasetLoader()

    available = loader.list_available_datasets()
    if not available:
        print("[ERROR] LOI: Khong tim thay tap du lieu RAGBench nao trong thu muc 'evaluation/ragbench'!")
        sys.exit(1)

    print(f"Cac tap du lieu RAGBench kha dung: {', '.join(available)}")

    target_datasets = available if args.dataset == "all" else [args.dataset]

    for d in target_datasets:
        if d not in available:
            print(f"[ERROR] LOI: Tap du lieu '{d}' khong ton tai. Vui long chon mot trong: {available}")
            sys.exit(1)

    if args.dry_run:
        for d in target_datasets:
            run_dry_run(loader, d, args.split)
        return

    output_path = BASE_DIR / args.output_dir
    evaluator = AgenticRAGEvaluator()

    for d in target_datasets:
        print(f"\n{'='*70}")
        print(f"BAT DAU DANH GIA RAGBENCH: Tap '{d}' | Split '{args.split}'")
        limit_val = None if args.num_samples <= 0 else args.num_samples
        print(f"Số mẫu kiểm thử: {'Toàn bộ' if limit_val is None else limit_val} (Seed: {args.seed})")
        print(f"{'='*70}")

        samples = loader.load_split(
            dataset_name=d,
            split=args.split,
            limit=limit_val,
            seed=args.seed,
        )

        def progress_callback(idx: int, total: int, result) -> None:
            icon = "[PASS]" if result.is_verified else "[WARN]"
            print(
                f"[{idx}/{total}] {icon} ID: {result.sample_id[:8]} | "
                f"Gate 1: {result.gate1_status} | "
                f"Faithfulness: {result.faithfulness_score:.0%} | "
                f"Relevance: {result.answer_relevance_score:.0%} | "
                f"F1: {result.token_f1:.2f} | "
                f"Citations: {result.citation_count} | "
                f"Time: {result.latency_seconds:.1f}s"
            )

        t_start = time.time()
        summary = evaluator.evaluate_dataset(samples=samples, on_progress=progress_callback)
        total_time = time.time() - t_start

        saved_files = evaluator.save_results(summary=summary, output_dir=output_path)

        print(f"\n{'-'*70}")
        print(f"KET QUA TONG KET: {d.upper()}")
        print(f"{'-'*70}")
        print(f"• Số mẫu hoàn thành       : {summary.num_samples} mẫu (Tổng thời gian: {total_time:.1f}s)")
        print(f"• Tỷ lệ đạt chuẩn Gate 2  : {summary.verified_rate:.1%}")
        print(f"• Faithfulness trung bình : {summary.avg_faithfulness:.1%}")
        print(f"• Relevance trung bình    : {summary.avg_relevance:.1%}")
        print(f"• Token F1 trung bình     : {summary.avg_token_f1:.1%}")
        print(f"• Trích dẫn hợp lệ        : {summary.avg_valid_citation_ratio:.1%}")
        print(f"• Gate 1 đủ bằng chứng    : {summary.gate1_sufficient_rate:.1%}")
        print(f"• Thời gian trung bình    : {summary.avg_latency_seconds:.2f}s / query")
        print(f"{'-'*70}")
        print("Bao cao da duoc luu tai:")
        print(f"  - Markdown Report: {saved_files['report']}")
        print(f"  - Results CSV    : {saved_files['csv']}")
        print(f"  - Summary JSON   : {saved_files['json']}")


if __name__ == "__main__":
    main()
