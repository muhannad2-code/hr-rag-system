"""Gold layer: a genuine aggregate, not a copy of Silver.

Gold answers a business question -- which HR topics each department asks about
most -- at one row per (department, topic). It is rebuilt with an overwrite
because it is a full recomputation from Silver, and Delta keeps the previous
versions for time travel.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Sequence

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from ..config import settings
from ..logging_setup import get_logger
from .tables import GOLD_SCHEMA

logger = get_logger(__name__)


class GoldLayer:
    """Department x topic demand aggregate."""

    def __init__(self, path: str | None = None):
        self.path = path or settings.lakehouse.gold_path

    @staticmethod
    def _aggregate(silver_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        buckets: dict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {
                "question_count": 0,
                "employees": set(),
                "length_total": 0,
                "first_seen_at": None,
                "last_seen_at": None,
            }
        )

        for row in silver_rows:
            key = (row["department"], row["topic"])
            bucket = buckets[key]
            bucket["question_count"] += 1
            bucket["employees"].add(row["employee_id"])
            bucket["length_total"] += int(row["question_length"])
            submitted = row["submitted_at"]
            if bucket["first_seen_at"] is None or submitted < bucket["first_seen_at"]:
                bucket["first_seen_at"] = submitted
            if bucket["last_seen_at"] is None or submitted > bucket["last_seen_at"]:
                bucket["last_seen_at"] = submitted

        aggregated_at = datetime.now(timezone.utc).isoformat()
        return [
            {
                "department": department,
                "topic": topic,
                "question_count": bucket["question_count"],
                "distinct_employees": len(bucket["employees"]),
                "avg_question_length": round(
                    bucket["length_total"] / bucket["question_count"], 2
                ),
                "first_seen_at": bucket["first_seen_at"],
                "last_seen_at": bucket["last_seen_at"],
                "_aggregated_at": aggregated_at,
            }
            for (department, topic), bucket in sorted(buckets.items())
        ]

    def rebuild(self, silver_rows: Sequence[dict[str, Any]]) -> int:
        """Recompute the aggregate from Silver and overwrite Gold.

        Returns:
            Number of aggregate rows written.
        """
        if not silver_rows:
            logger.info("Gold: Silver is empty, skipping rebuild")
            return 0

        rows = self._aggregate(silver_rows)
        table = pa.Table.from_pylist(rows, schema=GOLD_SCHEMA)
        write_deltalake(self.path, table, mode="overwrite", schema_mode="overwrite")
        logger.info(
            "Gold: wrote %d aggregate rows from %d Silver rows",
            table.num_rows,
            len(silver_rows),
        )
        return table.num_rows

    def read(self) -> pa.Table:
        return DeltaTable(self.path).to_pyarrow_table()

    def rows(self) -> list[dict[str, Any]]:
        return self.read().to_pylist()

    def top_topics(self, limit: int = 5) -> list[dict[str, Any]]:
        """Highest-demand (department, topic) pairs."""
        return sorted(self.rows(), key=lambda row: -row["question_count"])[:limit]

    def version(self) -> int:
        return DeltaTable(self.path).version()
