#!/usr/bin/env python
"""Run the whole pipeline in one process and capture the evidence.

Use this to produce the executed-run artefacts (``logs/pipeline.log``,
``logs/lineage.jsonl``, ``logs/run_report.json``) without standing up the
Airflow scheduler. The stage functions are the same ones the DAG calls, so the
output is evidence for the same code path.

    python scripts/run_pipeline.py            # full run
    python scripts/run_pipeline.py --no-kafka # skip publish/consume, reuse Bronze
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hr_rag import pipeline  # noqa: E402
from hr_rag.config import settings  # noqa: E402
from hr_rag.logging_setup import get_logger  # noqa: E402

logger = get_logger("run_pipeline")


def banner(text: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{text}\n{line}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the HR RAG pipeline end to end")
    parser.add_argument(
        "--no-kafka",
        action="store_true",
        help="skip the Kafka stages and reuse whatever is already in Bronze",
    )
    parser.add_argument(
        "--questions", type=int, default=5, help="how many questions to answer"
    )
    args = parser.parse_args()

    settings.ensure_directories()
    report: dict[str, object] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "mode": "no-kafka" if args.no_kafka else "full",
    }

    if not args.no_kafka:
        banner("STAGE 1/7  Kafka ingestion")
        report["published"] = pipeline.stage_publish_seed()
        report["ingestion"] = pipeline.stage_consume_and_land()

    banner("STAGE 2/7  Quality gate on Bronze (blocking)")
    report["gate_bronze"] = pipeline.stage_gate_bronze()

    banner("STAGE 3/7  Delta MERGE into Silver")
    report["silver"] = pipeline.stage_merge_silver()

    banner("STAGE 4/7  Schema enforcement (failure path)")
    report["schema_enforcement"] = pipeline.stage_prove_schema_enforcement()

    banner("STAGE 5/7  Quality gate on Silver (blocking)")
    report["gate_silver"] = pipeline.stage_gate_silver()

    banner("STAGE 6/7  Gold aggregate")
    report["gold"] = pipeline.stage_build_gold()

    banner("STAGE 7/7  Hybrid RAG with citations")
    rag = pipeline.stage_answer_questions(limit=args.questions)
    report["rag"] = rag

    for answer in rag["answers"]:
        print(f"\nQ ({answer['question_id']}): {answer['question']}")
        print(f"A: {answer['answer'][:600]}")
        print(f"Citations: {', '.join(answer['citations']) or 'none'}")

    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    path = pipeline.write_run_report(report)

    banner("PIPELINE COMPLETE")
    print(json.dumps({"run_report": str(path), "lineage": str(settings.lineage.events_file)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
