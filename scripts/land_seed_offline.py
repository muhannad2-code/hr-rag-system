#!/usr/bin/env python
"""Dev-only bypass of the Kafka boundary.

Use this when no broker is reachable (for example on a machine without Docker)
so the rest of the pipeline can still be executed and evidenced. It applies the
*same* ``HRQuestion`` contract and the same quarantine routing as the consumer,
so Bronze and the quarantine table end up with identical contents -- what it
does not exercise is Kafka itself. The graded ingestion path is
``hr_rag.ingestion``; this script is a convenience, not a substitute.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pydantic import ValidationError  # noqa: E402

from hr_rag.config import settings  # noqa: E402
from hr_rag.contracts import HRQuestion, QuarantinedRecord  # noqa: E402
from hr_rag.lakehouse import BronzeLayer  # noqa: E402
from hr_rag.logging_setup import get_logger  # noqa: E402

logger = get_logger("land_seed_offline")
SEED = PROJECT_ROOT / "data" / "seed" / "questions.json"


def main() -> int:
    settings.ensure_directories()
    payloads = json.loads(SEED.read_text(encoding="utf-8"))

    valid: list[dict] = []
    quarantined: list[QuarantinedRecord] = []

    for offset, payload in enumerate(payloads):
        try:
            question = HRQuestion(**payload)
        except ValidationError as exc:
            reasons = "; ".join(
                f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            )
            quarantined.append(
                QuarantinedRecord(
                    raw_payload=json.dumps(payload, ensure_ascii=False)[:4000],
                    rejection_reason=reasons,
                    kafka_topic=f"{settings.kafka.topic} (offline)",
                    kafka_partition=0,
                    kafka_offset=offset,
                )
            )
            continue

        row = question.model_dump()
        row["submitted_at"] = question.submitted_at.isoformat()
        row["_kafka_topic"] = f"{settings.kafka.topic} (offline)"
        row["_kafka_partition"] = 0
        row["_kafka_offset"] = offset
        valid.append(row)

    bronze = BronzeLayer()
    accepted = bronze.append(valid)
    rejected = bronze.quarantine(quarantined)

    print(f"accepted={accepted} quarantined={rejected} bronze_version={bronze.version()}")
    for record in quarantined:
        print(f"  rejected: {record.rejection_reason[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
