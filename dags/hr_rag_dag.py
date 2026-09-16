"""Airflow DAG orchestrating the HR Policy RAG pipeline.

Dependency design
-----------------
The gates are placed *between* the layers they protect, so a failure stops the
run before downstream work happens:

    publish -> consume/land -> gate_bronze -> [silver_merge, schema_enforcement]
            -> gate_silver -> [gold_rebuild, rag_index] -> rag_answer -> report

``gate_bronze`` failing means ``silver_merge`` never runs; ``gate_silver``
failing means Gold is never rebuilt and the RAG index is never refreshed. All
downstream tasks use the default ``all_success`` trigger rule, which is what
makes the gate blocking rather than advisory.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# Make the project's src/ layout importable inside the Airflow worker.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hr_rag import pipeline  # noqa: E402

DEFAULT_ARGS = {
    "owner": "sdaia-capstone",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "depends_on_past": False,
}


def _report(**context) -> dict:
    """Collect every task's XCom return value into one run report."""
    task_instance = context["ti"]
    report = {
        "dag_run_id": context["run_id"],
        "generated_at": datetime.utcnow().isoformat(),
        "ingestion": task_instance.xcom_pull(task_ids="consume_and_land"),
        "gate_bronze": task_instance.xcom_pull(task_ids="gate_bronze"),
        "silver": task_instance.xcom_pull(task_ids="silver_merge"),
        "schema_enforcement": task_instance.xcom_pull(task_ids="prove_schema_enforcement"),
        "gate_silver": task_instance.xcom_pull(task_ids="gate_silver"),
        "gold": task_instance.xcom_pull(task_ids="gold_rebuild"),
        "rag": task_instance.xcom_pull(task_ids="rag_answer"),
    }
    pipeline.write_run_report(report)
    return report


with DAG(
    dag_id="hr_policy_rag_pipeline",
    description="Kafka -> Delta medallion -> quality gates -> hybrid RAG, with lineage",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 9, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["sdaia", "rag", "delta-lake", "kafka", "data-quality"],
) as dag:

    publish_seed = PythonOperator(
        task_id="publish_seed",
        python_callable=pipeline.stage_publish_seed,
        doc_md="Publish the seed dataset (valid + intentionally malformed) to Kafka.",
    )

    consume_and_land = PythonOperator(
        task_id="consume_and_land",
        python_callable=pipeline.stage_consume_and_land,
        doc_md="Validate every message against the data contract; land Bronze, "
        "route rejects to the quarantine table and the DLQ topic.",
    )

    gate_bronze = PythonOperator(
        task_id="gate_bronze",
        python_callable=pipeline.stage_gate_bronze,
        doc_md="BLOCKING gate. Raises QualityGateFailed, halting the run.",
    )

    silver_merge = PythonOperator(
        task_id="silver_merge",
        python_callable=pipeline.stage_merge_silver,
        doc_md="Delta MERGE (upsert) keyed on question_id.",
    )

    prove_schema_enforcement = PythonOperator(
        task_id="prove_schema_enforcement",
        python_callable=pipeline.stage_prove_schema_enforcement,
        doc_md="Failure-path evidence: Delta refuses a type-incompatible write.",
    )

    gate_silver = PythonOperator(
        task_id="gate_silver",
        python_callable=pipeline.stage_gate_silver,
        doc_md="BLOCKING gate protecting Gold and the RAG index.",
    )

    gold_rebuild = PythonOperator(
        task_id="gold_rebuild",
        python_callable=pipeline.stage_build_gold,
        doc_md="Rebuild the department x topic demand aggregate.",
    )

    rag_index = PythonOperator(
        task_id="rag_index",
        python_callable=pipeline.stage_build_rag_index,
        doc_md="Chunk and embed the policy corpus into Chroma.",
    )

    rag_answer = PythonOperator(
        task_id="rag_answer",
        python_callable=pipeline.stage_answer_questions,
        doc_md="Hybrid retrieval + RRF + cross-encoder rerank + cited answer.",
    )

    run_report = PythonOperator(
        task_id="run_report",
        python_callable=_report,
        doc_md="Write logs/run_report.json from the tasks' XComs.",
    )

    publish_seed >> consume_and_land >> gate_bronze
    gate_bronze >> [silver_merge, prove_schema_enforcement]
    silver_merge >> gate_silver
    gate_silver >> [gold_rebuild, rag_index]
    [gold_rebuild, rag_index] >> rag_answer >> run_report
