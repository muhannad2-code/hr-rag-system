"""Bronze layer: raw, append-only landing zone backed by Delta Lake.

Bronze keeps the ingested records exactly as the contract accepted them, plus
ingestion metadata. Nothing is cleaned here, so Bronze stays replayable. The
quarantine zone lives alongside it as its own Delta table.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from ..config import settings
from ..contracts import QuarantinedRecord
from ..logging_setup import get_logger
from .tables import BRONZE_SCHEMA, QUARANTINE_SCHEMA

logger = get_logger(__name__)


class SchemaEnforcementError(RuntimeError):
    """Raised when Delta refuses a write because the schema does not match."""


class BronzeLayer:
    """Append-only Delta table of validated raw questions."""

    def __init__(self, path: str | None = None, quarantine_path: str | None = None):
        self.path = path or settings.lakehouse.bronze_path
        self.quarantine_path = quarantine_path or settings.lakehouse.quarantine_path

    def append(self, rows: Sequence[dict[str, Any]]) -> int:
        """Append validated rows to Bronze.

        Args:
            rows: Records already accepted by the ``HRQuestion`` contract.

        Returns:
            Number of rows written.
        """
        if not rows:
            logger.info("Bronze: nothing to append")
            return 0

        stamped = []
        now = datetime.now(timezone.utc).isoformat()
        for row in rows:
            record = {field.name: row.get(field.name) for field in BRONZE_SCHEMA}
            record["_ingested_at"] = now
            stamped.append(record)

        table = pa.Table.from_pylist(stamped, schema=BRONZE_SCHEMA)
        write_deltalake(self.path, table, mode="append", schema_mode="merge")
        logger.info("Bronze: appended %d rows -> %s", table.num_rows, self.path)
        return table.num_rows

    def quarantine(self, records: Sequence[QuarantinedRecord]) -> int:
        """Persist rejected messages, with their reason, to the quarantine table."""
        if not records:
            logger.info("Quarantine: no rejected records this run")
            return 0

        rows = [record.to_row() for record in records]
        table = pa.Table.from_pylist(rows, schema=QUARANTINE_SCHEMA)
        write_deltalake(self.quarantine_path, table, mode="append", schema_mode="merge")
        logger.warning(
            "Quarantine: wrote %d rejected records -> %s", table.num_rows, self.quarantine_path
        )
        return table.num_rows

    def read(self) -> pa.Table:
        """Read the whole Bronze table."""
        return DeltaTable(self.path).to_pyarrow_table()

    def version(self) -> int:
        """Current Delta version of the Bronze table."""
        return DeltaTable(self.path).version()

    def history(self, limit: int = 10) -> list[dict[str, Any]]:
        """Transaction-log history, newest first."""
        return DeltaTable(self.path).history(limit)

    def prove_schema_enforcement(self) -> str:
        """Attempt an intentionally invalid write and report that Delta refuses it.

        The write adds an unannounced column with a type that cannot be merged,
        which the transaction log rejects. Proving the failure path is part of
        the deliverable: it shows the guardrail is real, not decorative.

        Returns:
            The first line of the rejection message.

        Raises:
            SchemaEnforcementError: if the bad write is accepted, which would
                mean enforcement is not in effect.
        """
        bad_schema = pa.schema(
            [
                pa.field("question_id", pa.int64(), nullable=False),  # was string
                pa.field("unexpected_column", pa.float64()),
            ]
        )
        bad_table = pa.Table.from_pylist(
            [{"question_id": 999, "unexpected_column": 1.5}], schema=bad_schema
        )
        try:
            write_deltalake(self.path, bad_table, mode="append")
        except Exception as exc:  # deltalake raises SchemaMismatchError / DeltaError
            reason = str(exc).splitlines()[0]
            logger.info("Schema enforcement held. Delta refused the write: %s", reason)
            return reason

        raise SchemaEnforcementError(
            "A type-incompatible write was accepted by Bronze -- schema enforcement "
            "is not active, which invalidates the lakehouse guarantees."
        )
