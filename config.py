import os
from pathlib import Path
from typing import Any, Dict, List
import yaml
from dotenv import load_dotenv

# Base paths
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
STATIC_DIR = BASE_DIR / "static"
PROMPT_PATH = STATIC_DIR / "prompt.yaml"
STYLE_PATH = STATIC_DIR / "style.css"
DATA_DIR = BASE_DIR / "data"
QDRANT_PATH = DATA_DIR / "qdrant"
DEFAULT_DB_PATH = DATA_DIR / "chat_history.db"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Load environment variables
load_dotenv(dotenv_path=ENV_PATH)


def load_prompts(path: Path = PROMPT_PATH) -> Dict[str, Any]:
    """Safely loads prompt templates from a YAML file."""
    if not path.exists():
        raise FileNotFoundError(f"Prompt configuration file not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        prompts = yaml.safe_load(f)
    if not isinstance(prompts, dict):
        raise ValueError(f"Invalid YAML structure in {path}: expected a dictionary.")
    return prompts


_prompts = load_prompts(PROMPT_PATH)


class Config:
    """Application configuration and constants."""

    # NVIDIA NIM API Settings
    NVIDIA_API_KEY: str | None = os.getenv("NVIDIA_API_KEY")
    NVIDIA_BASE_URL: str = os.getenv(
        "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
    )

    # Model identifiers
    NVIDIA_MODEL_NAME: str = os.getenv(
        "NVIDIA_MODEL_NAME", "nvidia/nemotron-3.5-bolt-e4b"
    )
    NVIDIA_MODEL_EMBEDDING: str = os.getenv(
        "NVIDIA_MODEL_EMBEDDING", "nvidia/nemotron-3.5-embed-1b"
    )

    # Preset Model Options for UI (Active NVIDIA NIM Models)
    AVAILABLE_CHAT_MODELS: List[str] = [
        "nvidia/nemotron-3.5-bolt-e4b",
        "poolside/laguna-xs-2.1",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "nvidia/nemotron-3-ultra-550b-a55b",
        "stepfun-ai/step-5-preview",
        "nvidia/llama-3.1-nemotron-safety-guard-8b-v3",
    ]

    AVAILABLE_EMBEDDING_MODELS: List[str] = [
        "nvidia/nemotron-3.5-embed-1b",
        "nvidia/nemotron-3.5-embed-8b",
    ]

    # Vector store & Database settings
    QDRANT_PATH: Path = QDRANT_PATH
    QDRANT_COLLECTION_NAME: str = "user_docs"
    VECTOR_SIZE: int = 2048
    DATABASE_PATH: Path = DEFAULT_DB_PATH

    # Chunking & Retrieval parameters
    CHUNK_BREAKPOINT_THRESHOLD: float = 0.85
    RETRIEVER_K: int = 4
    RETRIEVER_SCORE_THRESHOLD: float = 0.15

    # PDF Scan OCR settings
    OCR_ENABLED: bool = os.getenv("OCR_ENABLED", "true").lower() == "true"
    OCR_MODEL_NAME: str = os.getenv(
        "OCR_MODEL_NAME", "nvidia/nemotron-3.5-super-vl-120b-a12b"
    )
    OCR_MIN_TEXT_CHARS: int = int(os.getenv("OCR_MIN_TEXT_CHARS", "50"))
    OCR_HEADER_TEXT_CHARS: int = int(os.getenv("OCR_HEADER_TEXT_CHARS", "150"))
    OCR_MIN_IMAGE_COVERAGE: float = float(os.getenv("OCR_MIN_IMAGE_COVERAGE", "0.6"))
    OCR_DPI: int = int(os.getenv("OCR_DPI", "200"))
    OCR_MAX_IMAGE_SIDE: int = int(os.getenv("OCR_MAX_IMAGE_SIDE", "2048"))
    OCR_TIMEOUT_SECONDS: int = int(os.getenv("OCR_TIMEOUT_SECONDS", "60"))
    OCR_MAX_WORKERS: int = int(os.getenv("OCR_MAX_WORKERS", "3"))

    # Streaming Summarization settings
    SUMMARY_FAST_PATH_MAX_CHARS: int = int(
        os.getenv("SUMMARY_FAST_PATH_MAX_CHARS", "25000")
    )
    SUMMARY_CHUNK_SIZE: int = int(os.getenv("SUMMARY_CHUNK_SIZE", "6000"))
    SUMMARY_CHUNK_OVERLAP: int = int(os.getenv("SUMMARY_CHUNK_OVERLAP", "400"))
    SUMMARY_MAX_WORKERS: int = int(os.getenv("SUMMARY_MAX_WORKERS", "3"))


class AgentConfig:
    """Configuration specific to the Agentic RAG Pipeline (Gate 1 & Gate 2)."""

    # Retry and loop limits
    MAX_RETRIEVE_RETRIES: int = 2  # Tối đa 1-2 lần viết lại query ở Gate 1
    MAX_REVISION_LOOPS: int = 2    # Tối đa N=2 vòng sửa ở Gate 2 -> Bước 7

    # Multi-Agent Subagent Models (NVIDIA NIM) - Unbiased Architecture
    # Mỗi task và mỗi gate được vận hành bởi một Subagent chuyên biệt với model riêng để triệt tiêu Self-Preference Bias:
    ROUTER_MODEL: str = os.getenv("ROUTER_MODEL", "nvidia/nemotron-3.5-bolt-e4b")
    REWRITER_MODEL: str = os.getenv("REWRITER_MODEL", "poolside/laguna-xs-2.1")
    GATE1_MODEL: str = os.getenv("GATE1_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
    GENERATOR_MODEL: str = os.getenv("GENERATOR_MODEL", "nvidia/nemotron-3.5-bolt-e4b")
    # Gate 2 sử dụng model từ nhà phát triển khác (Poolside) để thẩm định Generator (NVIDIA), chống Self-Preference Bias:
    GATE2_MODEL: str = os.getenv("GATE2_MODEL", "poolside/laguna-xs-2.1")
    REVISER_MODEL: str = os.getenv("REVISER_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")

    # Hybrid Search & Reranking parameters
    DENSE_TOP_K: int = 12
    BM25_TOP_K: int = 12
    RRF_K: int = 60
    DENSE_WEIGHT: float = 0.6
    BM25_WEIGHT: float = 0.4
    RERANK_TOP_K: int = 5
    NVIDIA_RERANK_MODEL: str = "nvidia/llama-3.2-nv-rerankqa-1b-v2"

    # Verification thresholds for Gate 2
    MIN_FAITHFULNESS_SCORE: float = 1.0   # 100% claim phải có bằng chứng
    MIN_RELEVANCE_SCORE: float = 0.75     # Điểm trả lời đúng trọng tâm tối thiểu
    HISTORY_WINDOW_SIZE: int = 6          # Số tin nhắn lịch sử đưa vào Router/Rewriter


class Prompt:
    """Centralized prompt templates loaded from prompt.yaml."""

    SUMMARIZE_SINGLE_PROMPT: str = _prompts.get("summarize_single_prompt", "")
    SUMMARIZE_TOTAL_PROMPT: str = _prompts.get("summarize_total_prompt", "")
    RETRIEVE_PROMPT: str = _prompts.get("retrieve_prompt", "")

    # Agent Prompts
    ROUTER_PROMPT: str = _prompts.get("router_prompt", "")
    QUERY_REWRITE_PROMPT: str = _prompts.get("query_rewrite_prompt", "")
    GATE1_EVAL_PROMPT: str = _prompts.get("gate1_eval_prompt", "")
    AGENT_GENERATE_PROMPT: str = _prompts.get("agent_generate_prompt", "")
    GATE2_VERIFY_PROMPT: str = _prompts.get("gate2_verify_prompt", "")
    REVISER_PROMPT: str = _prompts.get("reviser_prompt", "")
