"""Stage functions shared by the Airflow DAG and the local runner.

Every stage is a plain function so it can be called from an Airflow
``PythonOperator``, from ``scripts/run_pipeline.py``, or from a test. Each one
opens an OpenLineage span, and each raises on failure so the orchestrator stops
the run instead of carrying bad data downstream.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import settings
from .ingestion import QuestionProducer, ValidatingConsumer
from .lakehouse import BronzeLayer, GoldLayer, SilverLayer
from .lineage import emitter
from .logging_setup import get_logger
from .quality import QualityGate
from .quality.gate import bronze_expectations, gold_expectations, silver_expectations
from .rag import RAGEngine

logger = get_logger(__name__)

SEED_FILE = Path(settings.lakehouse.root).parent / "seed" / "questions.json"


# --------------------------------------------------------------------------
# Stage 1 -- ingestion
# --------------------------------------------------------------------------

def stage_publish_seed(seed_file: str | Path | None = None) -> int:
    """Publish the seed dataset -- valid and deliberately malformed -- to Kafka."""
    path = Path(seed_file or SEED_FILE)
    with emitter.stage("ingestion.publish", f"publish seed from {path.name}"):
        with QuestionProducer() as producer:
            return producer.publish_from_file(path)


def stage_consume_and_land() -> dict[str, Any]:
    """Consume the topic, validate at the boundary, land Bronze and quarantine.

    Returns:
        Counts for the run report: accepted, quarantined, Bronze version.
    """
    with emitter.stage("ingestion.consume", "validate against HRQuestion contract"):
        with ValidatingConsumer() as consumer:
            result = consumer.consume_batch()

        bronze = BronzeLayer()
        accepted = bronze.append(result.valid)
        quarantined = bronze.quarantine(result.quarantined)

        return {
            "consumed": result.total,
            "accepted": accepted,
            "quarantined": quarantined,
            "rejection_rate": round(result.rejection_rate, 2),
            "bronze_version": bronze.version(),
            "rejection_reasons": [
                record.rejection_reason for record in result.quarantined
            ],
        }


# --------------------------------------------------------------------------
# Stage 2 -- quality gate on Bronze (blocking)
# --------------------------------------------------------------------------

def stage_gate_bronze() -> dict[str, Any]:
    """Block the run unless the Bronze batch satisfies its expectation suite."""
    with emitter.stage("quality.gate_bronze", "Great Expectations suite on Bronze"):
        rows = BronzeLayer().read().to_pylist()
        result = QualityGate("bronze_gate").run(rows, bronze_expectations())
        return {"rows": len(rows), "passed": result.success, "summary": result.summary()}


# --------------------------------------------------------------------------
# Stage 3 -- Silver MERGE and schema-enforcement proof
# --------------------------------------------------------------------------

def stage_merge_silver() -> dict[str, Any]:
    """Upsert Bronze into Silver on the business key."""
    with emitter.stage("lakehouse.silver_merge", "MERGE on question_id"):
        bronze_rows = BronzeLayer().read().to_pylist()
        silver = SilverLayer()
        metrics = silver.upsert(bronze_rows)
        return {
            "merge_metrics": {
                key: value
                for key, value in metrics.items()
                if isinstance(value, (int, float, bool))
            },
            "silver_version": silver.version(),
            "silver_rows": silver.read().num_rows,
        }


def stage_prove_schema_enforcement() -> dict[str, Any]:
    """Show Delta refusing a type-incompatible write to Bronze."""
    with emitter.stage("lakehouse.schema_enforcement", "reject invalid write"):
        reason = BronzeLayer().prove_schema_enforcement()
        return {"write_refused": True, "delta_error": reason}


# --------------------------------------------------------------------------
# Stage 4 -- quality gate on Silver, then Gold
# --------------------------------------------------------------------------

def stage_gate_silver() -> dict[str, Any]:
    """Block Gold and the RAG index unless Silver is clean."""
    with emitter.stage("quality.gate_silver", "Great Expectations suite on Silver"):
        rows = SilverLayer().rows()
        result = QualityGate("silver_gate").run(rows, silver_expectations())
        return {"rows": len(rows), "passed": result.success, "summary": result.summary()}


def stage_build_gold() -> dict[str, Any]:
    """Rebuild the department x topic aggregate and gate it."""
    with emitter.stage("lakehouse.gold_rebuild", "aggregate by department and topic"):
        gold = GoldLayer()
        written = gold.rebuild(SilverLayer().rows())
        rows = gold.rows()
        QualityGate("gold_gate").run(rows, gold_expectations())
        return {
            "aggregate_rows": written,
            "gold_version": gold.version(),
            "top_topics": gold.top_topics(3),
        }


# --------------------------------------------------------------------------
# Stage 5 -- RAG
# --------------------------------------------------------------------------

def stage_build_rag_index() -> dict[str, Any]:
    """Chunk and embed the policy corpus into the vector store."""
    with emitter.stage("rag.index", "chunk + embed policy corpus"):
        return RAGEngine().build_index()


def stage_answer_questions(limit: int = 5) -> dict[str, Any]:
    """Answer Silver questions with hybrid retrieval, reranking and citations."""
    with emitter.stage("rag.answer", "hybrid retrieval -> rerank -> grounded answer"):
        engine = RAGEngine()
        index_stats = engine.build_index()
        rows = SilverLayer().rows()[:limit]
        answers = engine.answer_batch(rows)
        return {"index": index_stats, "answers": answers}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def write_run_report(report: dict[str, Any], path: str | Path | None = None) -> Path:
    """Persist the run report as JSON evidence of an executed pipeline."""
    target = Path(path or Path(settings.log_file).parent / "run_report.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("Run report written to %s", target)
    return target
