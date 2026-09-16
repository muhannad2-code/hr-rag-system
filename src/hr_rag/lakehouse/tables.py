"""Explicit Arrow schemas for every Delta table.

Declaring the schema up front is what makes Delta's schema enforcement
meaningful: a write whose columns do not match is refused by the transaction
log rather than silently widening the table.
"""

from __future__ import annotations

import pyarrow as pa

BRONZE_SCHEMA = pa.schema(
    [
        pa.field("question_id", pa.string(), nullable=False),
        pa.field("employee_id", pa.string(), nullable=False),
        pa.field("department", pa.string(), nullable=False),
        pa.field("question", pa.string(), nullable=False),
        pa.field("language", pa.string(), nullable=False),
        pa.field("submitted_at", pa.string(), nullable=False),
        pa.field("_kafka_topic", pa.string()),
        pa.field("_kafka_partition", pa.int32()),
        pa.field("_kafka_offset", pa.int64()),
        pa.field("_ingested_at", pa.string(), nullable=False),
    ]
)

SILVER_SCHEMA = pa.schema(
    [
        pa.field("question_id", pa.string(), nullable=False),
        pa.field("employee_id", pa.string(), nullable=False),
        pa.field("department", pa.string(), nullable=False),
        pa.field("question", pa.string(), nullable=False),
        pa.field("question_normalized", pa.string(), nullable=False),
        pa.field("language", pa.string(), nullable=False),
        pa.field("topic", pa.string(), nullable=False),
        pa.field("question_length", pa.int32(), nullable=False),
        pa.field("submitted_at", pa.string(), nullable=False),
        pa.field("_processed_at", pa.string(), nullable=False),
    ]
)

GOLD_SCHEMA = pa.schema(
    [
        pa.field("department", pa.string(), nullable=False),
        pa.field("topic", pa.string(), nullable=False),
        pa.field("question_count", pa.int64(), nullable=False),
        pa.field("distinct_employees", pa.int64(), nullable=False),
        pa.field("avg_question_length", pa.float64(), nullable=False),
        pa.field("first_seen_at", pa.string(), nullable=False),
        pa.field("last_seen_at", pa.string(), nullable=False),
        pa.field("_aggregated_at", pa.string(), nullable=False),
    ]
)

QUARANTINE_SCHEMA = pa.schema(
    [
        pa.field("raw_payload", pa.string(), nullable=False),
        pa.field("rejection_reason", pa.string(), nullable=False),
        pa.field("error_type", pa.string(), nullable=False),
        pa.field("kafka_topic", pa.string()),
        pa.field("kafka_partition", pa.int32()),
        pa.field("kafka_offset", pa.int64()),
        pa.field("quarantined_at", pa.string(), nullable=False),
    ]
)
