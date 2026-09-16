"""Ingestion boundary: Kafka producer, validating consumer, quarantine routing."""

from .producer import QuestionProducer
from .consumer import ConsumeResult, ValidatingConsumer

__all__ = ["QuestionProducer", "ValidatingConsumer", "ConsumeResult"]
