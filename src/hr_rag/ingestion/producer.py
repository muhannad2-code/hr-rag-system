"""Kafka producer for raw HR questions.

Deliberately does *not* validate before publishing. The producer represents an
untrusted upstream system, and the pipeline's guarantee is that validation
happens at the consumer -- the ingestion boundary -- where bad records can be
quarantined with a reason. Publishing a known-bad record is therefore a feature
of the demo, not an oversight: it is how the failure path gets proven.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from kafka import KafkaProducer
from kafka.errors import KafkaError

try:  # kafka-python < 3.0
    from kafka.errors import NoBrokersAvailable
except ImportError:  # kafka-python >= 3.0 renamed this exception
    from kafka.errors import KafkaConnectionError as NoBrokersAvailable

from ..config import settings
from ..logging_setup import get_logger

logger = get_logger(__name__)


class BrokerUnavailable(RuntimeError):
    """Raised when no Kafka broker can be reached."""


class QuestionProducer:
    """Publishes raw JSON payloads to the questions topic.

    Example:
        >>> with QuestionProducer() as producer:
        ...     producer.publish_many(records)
    """

    def __init__(self, topic: str | None = None, bootstrap_servers: str | None = None):
        self._topic = topic or settings.kafka.topic
        self._servers = bootstrap_servers or settings.kafka.bootstrap_servers
        try:
            self._producer = KafkaProducer(
                bootstrap_servers=self._servers.split(","),
                value_serializer=lambda value: json.dumps(value, default=str).encode("utf-8"),
                key_serializer=lambda key: None if key is None else str(key).encode("utf-8"),
                acks="all",
                retries=3,
                linger_ms=20,
            )
        except NoBrokersAvailable as exc:
            raise BrokerUnavailable(
                f"No Kafka broker at {self._servers}. Start it with "
                "`docker compose -f docker/docker-compose.yml up -d kafka`."
            ) from exc
        logger.info("Producer connected to %s (topic=%s)", self._servers, self._topic)

    def publish(self, payload: dict[str, Any], key: str | None = None) -> None:
        """Publish one payload, keyed by the business key when available."""
        business_key = key or payload.get("question_id")
        try:
            self._producer.send(self._topic, value=payload, key=business_key)
        except KafkaError as exc:
            logger.error("Publish failed for key=%s: %s", business_key, exc)
            raise

    def publish_many(self, payloads: Iterable[dict[str, Any]]) -> int:
        """Publish an iterable of payloads and flush. Returns the count sent."""
        count = 0
        for payload in payloads:
            self.publish(payload)
            count += 1
        self._producer.flush(timeout=30)
        logger.info("Published %d records to %s", count, self._topic)
        return count

    def publish_from_file(self, path: str | Path) -> int:
        """Publish every object from a JSON array file (the seed dataset)."""
        records = json.loads(Path(path).read_text(encoding="utf-8"))
        return self.publish_many(records)

    def close(self) -> None:
        self._producer.flush(timeout=30)
        self._producer.close(timeout=30)

    def __enter__(self) -> "QuestionProducer":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
