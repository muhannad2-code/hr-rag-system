"""Validating Kafka consumer: the ingestion boundary of the platform.

Each message is checked against the ``HRQuestion`` data contract. Valid records
continue to the Bronze layer; invalid ones are returned as
``QuarantinedRecord`` instances *and* republished to the dead-letter topic, with
the rejection reason preserved in both places.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from kafka import KafkaConsumer, KafkaProducer
try:  # kafka-python < 3.0
    from kafka.errors import NoBrokersAvailable
except ImportError:  # kafka-python >= 3.0 renamed this exception
    from kafka.errors import KafkaConnectionError as NoBrokersAvailable
from pydantic import ValidationError

from ..config import settings
from ..contracts import HRQuestion, QuarantinedRecord
from ..logging_setup import get_logger
from .producer import BrokerUnavailable

logger = get_logger(__name__)


@dataclass
class ConsumeResult:
    """Outcome of one consume pass over the topic."""

    valid: list[dict[str, Any]] = field(default_factory=list)
    quarantined: list[QuarantinedRecord] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.valid) + len(self.quarantined)

    @property
    def rejection_rate(self) -> float:
        return (len(self.quarantined) / self.total * 100) if self.total else 0.0

    def summary(self) -> str:
        return (
            f"consumed={self.total} accepted={len(self.valid)} "
            f"quarantined={len(self.quarantined)} "
            f"rejection_rate={self.rejection_rate:.1f}%"
        )


class ValidatingConsumer:
    """Drains the questions topic once, validating every message it reads."""

    def __init__(
        self,
        topic: str | None = None,
        bootstrap_servers: str | None = None,
        group_id: str | None = None,
    ) -> None:
        self._topic = topic or settings.kafka.topic
        self._dlq_topic = settings.kafka.dlq_topic
        self._servers = (bootstrap_servers or settings.kafka.bootstrap_servers).split(",")
        try:
            self._consumer = KafkaConsumer(
                self._topic,
                bootstrap_servers=self._servers,
                group_id=group_id or settings.kafka.consumer_group,
                auto_offset_reset="earliest",
                enable_auto_commit=True,
                consumer_timeout_ms=settings.kafka.poll_timeout_ms,
                value_deserializer=lambda raw: raw.decode("utf-8", errors="replace"),
            )
            self._dlq = KafkaProducer(
                bootstrap_servers=self._servers,
                value_serializer=lambda value: json.dumps(value, default=str).encode("utf-8"),
            )
        except NoBrokersAvailable as exc:
            raise BrokerUnavailable(
                f"No Kafka broker at {settings.kafka.bootstrap_servers}."
            ) from exc
        logger.info("Consumer subscribed to %s", self._topic)

    def _quarantine(self, message: Any, reason: str, error_type: str) -> QuarantinedRecord:
        record = QuarantinedRecord(
            raw_payload=str(message.value)[:4000],
            rejection_reason=reason[:1000],
            error_type=error_type,
            kafka_topic=message.topic,
            kafka_partition=message.partition,
            kafka_offset=message.offset,
        )
        self._dlq.send(self._dlq_topic, value=record.to_row())
        logger.warning(
            "Quarantined offset=%s reason=%s", message.offset, reason.splitlines()[0][:160]
        )
        return record

    def consume_batch(self, max_records: int | None = None) -> ConsumeResult:
        """Read until the poll timeout expires, validating as we go.

        Args:
            max_records: Optional cap on how many messages to process.

        Returns:
            A ``ConsumeResult`` holding accepted rows and quarantined records.
        """
        result = ConsumeResult()

        for message in self._consumer:
            try:
                payload = json.loads(message.value)
            except json.JSONDecodeError as exc:
                result.quarantined.append(
                    self._quarantine(message, f"malformed JSON: {exc}", "JSONDecodeError")
                )
                continue

            if not isinstance(payload, dict):
                result.quarantined.append(
                    self._quarantine(message, "payload is not a JSON object", "TypeError")
                )
                continue

            try:
                question = HRQuestion(**payload)
            except ValidationError as exc:
                reasons = "; ".join(
                    f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                    for err in exc.errors()
                )
                result.quarantined.append(
                    self._quarantine(message, reasons, "ValidationError")
                )
                continue

            row = question.model_dump()
            row["submitted_at"] = question.submitted_at.isoformat()
            row["_kafka_topic"] = message.topic
            row["_kafka_partition"] = message.partition
            row["_kafka_offset"] = message.offset
            result.valid.append(row)

            if max_records and result.total >= max_records:
                break

        self._dlq.flush(timeout=30)
        logger.info("Ingestion pass finished: %s", result.summary())
        return result

    def close(self) -> None:
        self._consumer.close()
        self._dlq.close(timeout=20)

    def __enter__(self) -> "ValidatingConsumer":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
