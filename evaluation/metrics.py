"""Metrics module for evaluating Agentic RAG performance against benchmarks."""

from collections import Counter
from dataclasses import dataclass, field
import re
import string
from typing import Any, Dict, List, Optional


def normalize_text(text: str) -> str:
    """Lowercases text, removes punctuation, articles, and extra whitespace."""
    text = re.sub(r"\[[cC]\d+\]", "", text)  # Remove citation markers before lowercasing
    text = text.lower()
    # Remove punctuation
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    # Remove extra spaces
    return " ".join(text.split())


def compute_token_f1(prediction: str, ground_truth: str) -> Dict[str, float]:
    """Computes token-level precision, recall, and F1 score."""
    pred_tokens = normalize_text(prediction).split()
    gold_tokens = normalize_text(ground_truth).split()

    if not pred_tokens or not gold_tokens:
        int_f1 = 1.0 if pred_tokens == gold_tokens else 0.0
        return {"precision": int_f1, "recall": int_f1, "f1": int_f1}

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gold_tokens)
    f1 = (2 * precision * recall) / (precision + recall)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def extract_citations(text: str) -> List[str]:
    """Extracts all citation tags like [C1], [C2] from text."""
    return re.findall(r"\[(C\d+)\]", text)


def compute_citation_metrics(text: str, valid_chunk_ids: List[str]) -> Dict[str, Any]:
    """Computes citation accuracy and validity ratios."""
    citations = extract_citations(text)
    if not citations:
        return {
            "citation_count": 0,
            "valid_citation_ratio": 0.0,
            "has_hallucinated_citations": False,
            "hallucinated_citations": [],
        }

    valid_set = set(valid_chunk_ids)
    hallucinated = [c for c in citations if c not in valid_set]
    valid_count = len(citations) - len(hallucinated)

    return {
        "citation_count": len(citations),
        "valid_citation_ratio": round(valid_count / len(citations), 4),
        "has_hallucinated_citations": len(hallucinated) > 0,
        "hallucinated_citations": list(set(hallucinated)),
    }


@dataclass
class EvaluationResult:
    """Results from evaluating a single benchmark sample."""

    sample_id: str
    dataset_name: str
    question: str
    reference_response: str
    generated_response: str

    # Agent State Metrics
    is_verified: bool
    faithfulness_score: float
    answer_relevance_score: float
    token_f1: float
    token_precision: float
    token_recall: float

    # Citation Metrics
    citation_count: int
    valid_citation_ratio: float
    has_hallucinated_citations: bool

    # Pipeline Dynamics
    gate1_status: str
    attempt_count: int
    revision_attempts: int
    latency_seconds: float

    # Ground-truth comparison
    baseline_metrics: Dict[str, Any] = field(default_factory=dict)
    claims_audit: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result object to flat dictionary for export."""
        return {
            "id": self.sample_id,
            "dataset": self.dataset_name,
            "question": self.question,
            "is_verified": self.is_verified,
            "faithfulness": self.faithfulness_score,
            "relevance": self.answer_relevance_score,
            "token_f1": self.token_f1,
            "token_precision": self.token_precision,
            "token_recall": self.token_recall,
            "citation_count": self.citation_count,
            "valid_citation_ratio": self.valid_citation_ratio,
            "has_hallucinated_citations": self.has_hallucinated_citations,
            "gate1_status": self.gate1_status,
            "gate1_attempts": self.attempt_count,
            "gate2_revisions": self.revision_attempts,
            "latency_sec": round(self.latency_seconds, 2),
            "generated_response": self.generated_response,
            "reference_response": self.reference_response,
            **{f"baseline_{k}": v for k, v in self.baseline_metrics.items()},
        }
