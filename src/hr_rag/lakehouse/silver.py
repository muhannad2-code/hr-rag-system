"""Silver layer: cleaned, deduplicated questions maintained with a real MERGE.

Silver is an upsert target keyed on ``question_id``, the business key. Re-running
the pipeline with a corrected version of a question updates the existing row
instead of duplicating it, which is the property that makes the layer usable as
a source of truth for the RAG stage.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Sequence

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from ..config import settings
from ..logging_setup import get_logger
from .tables import SILVER_SCHEMA

logger = get_logger(__name__)

_WHITESPACE = re.compile(r"\s+")

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "leave": ("vacation", "leave", "holiday", "annual", "sick", "إجازة", "مرضية"),
    "working_hours": ("hours", "shift", "overtime", "friday", "remote", "دوام", "ساعات"),
    "payroll": ("salary", "payroll", "allowance", "bonus", "increment", "راتب", "بدل"),
    "performance": ("performance", "evaluation", "kpi", "promotion", "rating", "تقييم", "ترقية"),
    "benefits": ("insurance", "medical", "end of service", "gosi", "تأمين", "نهاية الخدمة"),
    "onboarding": ("onboarding", "probation", "contract", "id", "iqama", "عقد", "تجربة"),
}


def classify_topic(question: str) -> str:
    """Assign a coarse HR topic used for the Gold aggregate and for filtering."""
    lowered = question.lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return topic
    return "general"


class SilverLayer:
    """Conformed layer, upserted on the business key."""

    BUSINESS_KEY = "question_id"

    def __init__(self, path: str | None = None):
        self.path = path or settings.lakehouse.silver_path

    @staticmethod
    def _transform(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize text, derive topic and length, drop ingestion metadata."""
        processed_at = datetime.now(timezone.utc).isoformat()
        seen: dict[str, dict[str, Any]] = {}

        for row in rows:
            question = (row.get("question") or "").strip()
            normalized = _WHITESPACE.sub(" ", question).lower()
            record = {
                "question_id": row["question_id"],
                "employee_id": row["employee_id"],
                "department": row.get("department") or "unknown",
                "question": question,
                "question_normalized": normalized,
                "language": row.get("language") or "en",
                "topic": classify_topic(normalized),
                "question_length": len(question),
                "submitted_at": row["submitted_at"],
                "_processed_at": processed_at,
            }
            # Last write wins inside a single batch, so the MERGE source never
            # contains two rows for the same business key.
            seen[record["question_id"]] = record

        return list(seen.values())

    def upsert(self, bronze_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """MERGE the transformed batch into Silver on ``question_id``.

        Args:
            bronze_rows: Rows read from the Bronze layer.

        Returns:
            Delta's MERGE metrics (rows inserted, updated, source rows).
        """
        if not bronze_rows:
            logger.info("Silver: empty batch, nothing to merge")
            return {"num_source_rows": 0}

        records = self._transform(bronze_rows)
        source = pa.Table.from_pylist(records, schema=SILVER_SCHEMA)

        try:
            target = DeltaTable(self.path)
        except Exception:
            write_deltalake(self.path, source, mode="error")
            logger.info("Silver: initialised table with %d rows", source.num_rows)
            return {
                "num_source_rows": source.num_rows,
                "num_target_rows_inserted": source.num_rows,
                "num_target_rows_updated": 0,
                "initial_load": True,
            }

        metrics = (
            target.merge(
                source=source,
                predicate="target.question_id = source.question_id",
                source_alias="source",
                target_alias="target",
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
        logger.info(
            "Silver MERGE: inserted=%s updated=%s source_rows=%s",
            metrics.get("num_target_rows_inserted"),
            metrics.get("num_target_rows_updated"),
            metrics.get("num_source_rows"),
        )
        return metrics

    def read(self) -> pa.Table:
        return DeltaTable(self.path).to_pyarrow_table()

    def rows(self) -> list[dict[str, Any]]:
        return self.read().to_pylist()

    def version(self) -> int:
        return DeltaTable(self.path).version()

    def read_version(self, version: int) -> pa.Table:
        """Time travel: read an earlier version of Silver."""
        table = DeltaTable(self.path)
        table.load_as_version(version)
        return table.to_pyarrow_table()
