"""Data contracts enforced at the ingestion boundary.

The Pydantic models below are the schema of record for the platform. A message
that does not satisfy ``HRQuestion`` never reaches the Bronze table: the
consumer routes it to the quarantine zone together with the rejection reason.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEPARTMENTS = ("engineering", "finance", "operations", "hr", "sales", "unknown")


class HRQuestion(BaseModel):
    """A single HR question submitted by an employee.

    This is the ingestion data contract. ``extra="forbid"`` means an unexpected
    field is a validation failure rather than something silently dropped, which
    is what makes schema drift visible at the boundary instead of three stages
    downstream.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question_id: str = Field(..., min_length=3, max_length=64, description="Business key")
    employee_id: str = Field(..., min_length=3, max_length=64)
    department: Literal["engineering", "finance", "operations", "hr", "sales", "unknown"] = (
        Field(default="unknown")
    )
    question: str = Field(..., min_length=8, max_length=2000)
    language: Literal["ar", "en"] = Field(default="en")
    submitted_at: datetime = Field(...)

    @field_validator("question_id", "employee_id")
    @classmethod
    def _no_whitespace(cls, value: str) -> str:
        if any(char.isspace() for char in value):
            raise ValueError("identifiers must not contain whitespace")
        return value

    @field_validator("submitted_at")
    @classmethod
    def _not_in_future(cls, value: datetime) -> datetime:
        moment = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        if moment > datetime.now(timezone.utc):
            raise ValueError("submitted_at cannot be in the future")
        return moment

    @field_validator("question")
    @classmethod
    def _must_contain_letters(cls, value: str) -> str:
        if not any(char.isalpha() for char in value):
            raise ValueError("question must contain alphabetic characters")
        return value


class QuarantinedRecord(BaseModel):
    """A rejected message plus the reason it was refused.

    Persisted to the quarantine Delta table so that failure paths are auditable
    and replayable once the upstream producer is fixed.
    """

    model_config = ConfigDict(extra="forbid")

    raw_payload: str = Field(..., description="Original message as received, verbatim")
    rejection_reason: str
    error_type: str = Field(default="ValidationError")
    kafka_topic: str
    kafka_partition: int = -1
    kafka_offset: int = -1
    quarantined_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_row(self) -> dict[str, Any]:
        """Flatten to a Delta-friendly row with string timestamps."""
        payload = self.model_dump()
        payload["quarantined_at"] = self.quarantined_at.isoformat()
        return payload


class GroundedAnswer(BaseModel):
    """The RAG output: an answer plus the citations it is grounded in."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    generator: str = Field(description="'llm' or 'extractive'")
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
