"""RAGBench Dataset Loader module.

Loads industry benchmark splits from parquet files (covidqa, hotpotqa, finqa, etc.).
"""

from dataclasses import dataclass, field
from pathlib import Path
import random
from typing import Any, Dict, List, Optional
import pandas as pd


@dataclass
class RAGBenchSample:
    """Represents a single evaluation item from the RAGBench dataset."""

    id: str
    dataset_name: str
    question: str
    documents: List[str]
    reference_response: str
    baseline_metrics: Dict[str, Any] = field(default_factory=dict)


class RAGBenchDatasetLoader:
    """Loads and samples benchmark datasets from local RAGBench parquet archives."""

    SUPPORTED_DATASETS: List[str] = [
        "covidqa",
        "cuad",
        "delucionqa",
        "emanual",
        "expertqa",
        "finqa",
        "hagrid",
        "hotpotqa",
        "msmarco",
        "pubmedqa",
        "tatqa",
        "techqa",
    ]

    def __init__(self, base_path: Optional[Path] = None) -> None:
        """Initializes loader with base path to ragbench folder."""
        if base_path is None:
            self.base_path = Path(__file__).resolve().parent / "ragbench"
        else:
            self.base_path = Path(base_path)

    def list_available_datasets(self) -> List[str]:
        """Lists all existing dataset directories with valid parquet files."""
        if not self.base_path.exists():
            return []
        available: List[str] = []
        for d in self.SUPPORTED_DATASETS:
            d_path = self.base_path / d
            if d_path.exists() and list(d_path.glob("*.parquet")):
                available.append(d)
        return available

    def load_split(
        self,
        dataset_name: str,
        split: str = "test",
        limit: Optional[int] = None,
        seed: Optional[int] = 42,
    ) -> List[RAGBenchSample]:
        """Loads samples from a specific dataset and split.

        Args:
            dataset_name: Name of dataset (e.g. 'covidqa', 'hotpotqa').
            split: Split name ('test', 'validation', 'train').
            limit: Maximum number of samples to return (None for all).
            seed: Random seed for reproducible sampling if limit is specified.

        Returns:
            List of RAGBenchSample items.
        """
        dataset_dir = self.base_path / dataset_name
        if not dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {dataset_dir}. "
                f"Available datasets: {self.list_available_datasets()}"
            )

        parquet_files = sorted(dataset_dir.glob(f"{split}-*.parquet"))
        if not parquet_files:
            # Fallback to any parquet file with split in name
            parquet_files = sorted(dataset_dir.glob(f"*{split}*.parquet"))

        if not parquet_files:
            raise FileNotFoundError(
                f"No parquet files found for dataset '{dataset_name}' and split '{split}' at {dataset_dir}."
            )

        dfs: List[pd.DataFrame] = [pd.read_parquet(p) for p in parquet_files]
        combined_df = pd.concat(dfs, ignore_index=True)

        if limit is not None and limit > 0 and len(combined_df) > limit:
            if seed is not None:
                combined_df = combined_df.sample(n=limit, random_state=seed).reset_index(drop=True)
            else:
                combined_df = combined_df.iloc[:limit].reset_index(drop=True)

        samples: List[RAGBenchSample] = []
        for _, row in combined_df.iterrows():
            raw_docs = row.get("documents", [])
            docs_list: List[str] = []
            if isinstance(raw_docs, (list, tuple)):
                docs_list = [str(d) for d in raw_docs if d and str(d).strip()]
            elif hasattr(raw_docs, "tolist"):
                docs_list = [str(d) for d in raw_docs.tolist() if d and str(d).strip()]
            elif isinstance(raw_docs, str):
                docs_list = [raw_docs]

            baseline = {
                "ragas_faithfulness": row.get("ragas_faithfulness"),
                "ragas_context_relevance": row.get("ragas_context_relevance"),
                "trulens_groundedness": row.get("trulens_groundedness"),
                "trulens_context_relevance": row.get("trulens_context_relevance"),
                "adherence_score": row.get("adherence_score"),
                "relevance_score": row.get("relevance_score"),
            }

            samples.append(
                RAGBenchSample(
                    id=str(row.get("id", "")),
                    dataset_name=dataset_name,
                    question=str(row.get("question", "")).strip(),
                    documents=docs_list,
                    reference_response=str(row.get("response", "")).strip(),
                    baseline_metrics={k: v for k, v in baseline.items() if pd.notna(v)},
                )
            )

        return samples

