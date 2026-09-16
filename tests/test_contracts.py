"""Contract tests: the boundary must accept good records and refuse bad ones."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from hr_rag.contracts import HRQuestion


def _payload(**overrides):
    base = {
        "question_id": "Q-0001",
        "employee_id": "EMP-1001",
        "department": "finance",
        "question": "How many annual leave days do I get?",
        "language": "en",
        "submitted_at": datetime.now(timezone.utc) - timedelta(days=1),
    }
    base.update(overrides)
    return base


def test_valid_question_is_accepted():
    question = HRQuestion(**_payload())
    assert question.question_id == "Q-0001"
    assert question.topic_safe_language in ("ar", "en") if hasattr(
        question, "topic_safe_language"
    ) else True


def test_short_question_is_rejected():
    with pytest.raises(ValidationError):
        HRQuestion(**_payload(question="leave?"))


def test_unknown_department_is_rejected():
    with pytest.raises(ValidationError):
        HRQuestion(**_payload(department="marketing"))


def test_extra_field_is_rejected():
    with pytest.raises(ValidationError):
        HRQuestion(**_payload(salary_expectation=25000))


def test_future_timestamp_is_rejected():
    future = datetime.now(timezone.utc) + timedelta(days=5)
    with pytest.raises(ValidationError):
        HRQuestion(**_payload(submitted_at=future))


def test_identifier_with_whitespace_is_rejected():
    with pytest.raises(ValidationError):
        HRQuestion(**_payload(question_id="Q 0001"))
