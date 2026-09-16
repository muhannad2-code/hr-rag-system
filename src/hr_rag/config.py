"""Central configuration for the HR Policy RAG platform.

Every tunable value is read once, here, from the environment (a ``.env`` file
is loaded automatically when present). Modules import the module-level
``settings`` object rather than calling ``os.getenv`` themselves, so the whole
pipeline has a single source of truth for paths, topics and model names.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(key: str, default: str) -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class KafkaSettings:
    """Connection details for the ingestion boundary."""

    bootstrap_servers: str = field(
        default_factory=lambda: _env("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    )
    topic: str = field(default_factory=lambda: _env("KAFKA_TOPIC", "hr.questions.raw"))
    dlq_topic: str = field(
        default_factory=lambda: _env("KAFKA_DLQ_TOPIC", "hr.questions.dlq")
    )
    consumer_group: str = field(
        default_factory=lambda: _env("KAFKA_CONSUMER_GROUP", "hr-rag-ingestion")
    )
    poll_timeout_ms: int = field(
        default_factory=lambda: _env_int("KAFKA_POLL_TIMEOUT_MS", 8000)
    )


@dataclass(frozen=True)
class LakehouseSettings:
    """Filesystem layout of the Bronze / Silver / Gold Delta tables."""

    root: Path = field(
        default_factory=lambda: Path(
            _env("LAKEHOUSE_ROOT", str(PROJECT_ROOT / "data" / "lakehouse"))
        )
    )

    @property
    def bronze_path(self) -> str:
        return str(self.root / "bronze" / "questions")

    @property
    def silver_path(self) -> str:
        return str(self.root / "silver" / "questions")

    @property
    def gold_path(self) -> str:
        return str(self.root / "gold" / "topic_demand")

    @property
    def quarantine_path(self) -> str:
        return str(self.root / "quarantine" / "questions")


@dataclass(frozen=True)
class RagSettings:
    """Chunking, retrieval, fusion and reranking parameters."""

    documents_dir: Path = field(
        default_factory=lambda: Path(
            _env("DOCUMENTS_DIR", str(PROJECT_ROOT / "data" / "documents"))
        )
    )
    chroma_dir: Path = field(
        default_factory=lambda: Path(
            _env("CHROMA_DIR", str(PROJECT_ROOT / "data" / "chroma"))
        )
    )
    collection_name: str = field(
        default_factory=lambda: _env("CHROMA_COLLECTION", "hr_policy_chunks")
    )
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 700))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 120))
    dense_top_k: int = field(default_factory=lambda: _env_int("DENSE_TOP_K", 8))
    sparse_top_k: int = field(default_factory=lambda: _env_int("SPARSE_TOP_K", 8))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    rerank_top_n: int = field(default_factory=lambda: _env_int("RERANK_TOP_N", 4))
    reranker_model: str = field(
        default_factory=lambda: _env(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    )


@dataclass(frozen=True)
class LLMSettings:
    """OpenAI-compatible endpoint used for grounded answer generation."""

    api_key: str = field(default_factory=lambda: _env("OPENROUTER_API_KEY", ""))
    base_url: str = field(
        default_factory=lambda: _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    )
    model: str = field(
        default_factory=lambda: _env("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    )
    temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.1))

    @property
    def enabled(self) -> bool:
        """Whether a key is configured; without one the extractive fallback runs."""
        return bool(self.api_key)


@dataclass(frozen=True)
class LineageSettings:
    """OpenLineage emission target."""

    namespace: str = field(
        default_factory=lambda: _env("OPENLINEAGE_NAMESPACE", "hr-rag-system")
    )
    url: str = field(default_factory=lambda: _env("OPENLINEAGE_URL", ""))
    events_file: Path = field(
        default_factory=lambda: Path(
            _env("OPENLINEAGE_EVENTS_FILE", str(PROJECT_ROOT / "logs" / "lineage.jsonl"))
        )
    )


@dataclass(frozen=True)
class Settings:
    """Aggregate settings object imported across the project."""

    kafka: KafkaSettings = field(default_factory=KafkaSettings)
    lakehouse: LakehouseSettings = field(default_factory=LakehouseSettings)
    rag: RagSettings = field(default_factory=RagSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    lineage: LineageSettings = field(default_factory=LineageSettings)
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    log_file: Path = field(
        default_factory=lambda: Path(
            _env("LOG_FILE", str(PROJECT_ROOT / "logs" / "pipeline.log"))
        )
    )

    def ensure_directories(self) -> None:
        """Create every directory the pipeline writes to."""
        for path in (
            self.lakehouse.root,
            self.rag.chroma_dir,
            self.log_file.parent,
            self.lineage.events_file.parent,
        ):
            Path(path).mkdir(parents=True, exist_ok=True)


settings = Settings()
