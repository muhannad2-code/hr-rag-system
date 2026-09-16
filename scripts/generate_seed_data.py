#!/usr/bin/env python
"""Generate the seed dataset: valid questions plus deliberate contract breaches.

The malformed rows exist so the quarantine path can be demonstrated rather than
asserted. Each one breaks the contract in a different way -- missing business
key, too-short text, unknown department, an extra field, a future timestamp.
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

OUTPUT = PROJECT_ROOT / "data" / "seed" / "questions.json"

DEPARTMENTS = ["engineering", "finance", "operations", "hr", "sales"]

VALID_QUESTIONS = [
    "How many days of annual leave do I get as a Saudi employee?",
    "How many paid sick leave days am I entitled to each year?",
    "Can I carry my unused annual leave over to next year?",
    "What are the official working hours and when does the weekend start?",
    "How many days per week am I allowed to work remotely?",
    "How is overtime calculated and is there a monthly cap?",
    "What allowances are included on top of my base salary?",
    "When is the annual performance evaluation held and how is it rated?",
    "What bonus can I expect for a rating of 4 out of 5?",
    "How is my end of service benefit calculated?",
    "Does the company health insurance cover my dependants?",
    "How long is the probation period for a new hire?",
    "كم عدد أيام الإجازة السنوية المستحقة لي؟",
    "ما هي ساعات العمل الرسمية ومتى تبدأ نهاية الأسبوع؟",
    "كيف يتم حساب مكافأة نهاية الخدمة؟",
]

MALFORMED = [
    # missing the business key entirely
    {
        "employee_id": "EMP-9001",
        "department": "finance",
        "question": "Will my housing allowance change next year?",
        "language": "en",
        "submitted_at": "2026-09-10T09:15:00+00:00",
    },
    # question far below the minimum length
    {
        "question_id": "Q-BAD-002",
        "employee_id": "EMP-9002",
        "department": "sales",
        "question": "leave?",
        "language": "en",
        "submitted_at": "2026-09-11T11:00:00+00:00",
    },
    # department outside the allowed set
    {
        "question_id": "Q-BAD-003",
        "employee_id": "EMP-9003",
        "department": "marketing",
        "question": "Do I qualify for the remote work policy in my role?",
        "language": "en",
        "submitted_at": "2026-09-11T12:30:00+00:00",
    },
    # unexpected field -> schema drift caught at the boundary
    {
        "question_id": "Q-BAD-004",
        "employee_id": "EMP-9004",
        "department": "hr",
        "question": "How do I request unpaid emergency leave?",
        "language": "en",
        "submitted_at": "2026-09-12T08:05:00+00:00",
        "salary_expectation": 25000,
    },
    # timestamp in the future
    {
        "question_id": "Q-BAD-005",
        "employee_id": "EMP-9005",
        "department": "engineering",
        "question": "What is the notice period if I resign during probation?",
        "language": "en",
        "submitted_at": "2099-01-01T00:00:00+00:00",
    },
    # empty identifier
    {
        "question_id": "  ",
        "employee_id": "EMP-9006",
        "department": "operations",
        "question": "Are public holidays counted against my annual leave?",
        "language": "en",
        "submitted_at": "2026-09-13T14:45:00+00:00",
    },
]


def build() -> list[dict]:
    random.seed(20260916)
    base = datetime.now(timezone.utc) - timedelta(days=20)
    records: list[dict] = []

    for index, question in enumerate(VALID_QUESTIONS, start=1):
        submitted = base + timedelta(days=index % 18, hours=index % 9)
        records.append(
            {
                "question_id": f"Q-{index:04d}",
                "employee_id": f"EMP-{1000 + index}",
                "department": DEPARTMENTS[index % len(DEPARTMENTS)],
                "question": question,
                "language": "ar" if any("\u0600" <= ch <= "\u06ff" for ch in question) else "en",
                "submitted_at": submitted.isoformat(),
            }
        )

    # A corrected resubmission of Q-0002: same business key, new text. This is
    # what the Silver MERGE updates instead of duplicating.
    records.append(
        {
            "question_id": "Q-0002",
            "employee_id": "EMP-1002",
            "department": "finance",
            "question": "How many paid sick leave days am I entitled to, and is a "
            "medical certificate required?",
            "language": "en",
            "submitted_at": (base + timedelta(days=19)).isoformat(),
        }
    )

    records.extend(MALFORMED)
    return records


def main() -> int:
    records = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    valid = len(records) - len(MALFORMED)
    print(f"Wrote {len(records)} records to {OUTPUT} ({valid} valid, {len(MALFORMED)} malformed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
