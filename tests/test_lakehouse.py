"""Lakehouse tests: MERGE semantics, Gold aggregation, schema enforcement."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from hr_rag.lakehouse import BronzeLayer, GoldLayer, SilverLayer
from hr_rag.lakehouse.bronze import SchemaEnforcementError


def _bronze_row(question_id: str, question: str, department: str = "finance"):
    now = datetime.now(timezone.utc).isoformat()
    return {
        "question_id": question_id,
        "employee_id": f"EMP-{question_id}",
        "department": department,
        "question": question,
        "language": "en",
        "submitted_at": now,
        "_kafka_topic": "test",
        "_kafka_partition": 0,
        "_kafka_offset": 0,
        "_ingested_at": now,
    }


@pytest.fixture()
def paths(tmp_path):
    return {
        "bronze": str(tmp_path / "bronze"),
        "silver": str(tmp_path / "silver"),
        "gold": str(tmp_path / "gold"),
        "quarantine": str(tmp_path / "quarantine"),
    }


def test_merge_updates_instead_of_duplicating(paths):
    silver = SilverLayer(path=paths["silver"])
    silver.upsert([_bronze_row("Q-1", "How many annual leave days do I get?")])
    silver.upsert([_bronze_row("Q-1", "How many paid sick leave days do I get?")])

    rows = silver.rows()
    assert len(rows) == 1, "MERGE on the business key must not duplicate the row"
    assert "sick leave" in rows[0]["question_normalized"]


def test_gold_is_an_aggregate_not_a_copy(paths):
    silver = SilverLayer(path=paths["silver"])
    silver.upsert(
        [
            _bronze_row("Q-1", "How many annual leave days do I get?"),
            _bronze_row("Q-2", "Can I carry over unused annual leave?"),
            _bronze_row("Q-3", "What is my salary increment?", department="sales"),
        ]
    )
    gold = GoldLayer(path=paths["gold"])
    written = gold.rebuild(silver.rows())

    assert written < 3, "Gold must collapse Silver rows into aggregates"
    assert sum(row["question_count"] for row in gold.rows()) == 3


def test_schema_enforcement_refuses_bad_write(paths):
    bronze = BronzeLayer(path=paths["bronze"], quarantine_path=paths["quarantine"])
    bronze.append([_bronze_row("Q-1", "How many annual leave days do I get?")])

    reason = bronze.prove_schema_enforcement()
    assert reason, "Delta should report why the write was refused"
    assert bronze.read().num_rows == 1, "the refused write must not land"


def test_prove_schema_enforcement_raises_if_write_succeeds(paths, monkeypatch):
    bronze = BronzeLayer(path=paths["bronze"], quarantine_path=paths["quarantine"])
    bronze.append([_bronze_row("Q-1", "How many annual leave days do I get?")])

    monkeypatch.setattr("hr_rag.lakehouse.bronze.write_deltalake", lambda *a, **k: None)
    with pytest.raises(SchemaEnforcementError):
        bronze.prove_schema_enforcement()
