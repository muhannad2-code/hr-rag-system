"""OpenLineage emission: one START, then COMPLETE or FAIL, per pipeline stage.

Events are sent to an OpenLineage backend (Marquez) when ``OPENLINEAGE_URL`` is
set, and otherwise appended to ``logs/lineage.jsonl`` so a local run still
produces the lineage evidence a reviewer can inspect.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator
from uuid import uuid4

from openlineage.client import OpenLineageClient
from openlineage.client.event_v2 import Job, Run, RunEvent, RunState
from openlineage.client.facet_v2 import JobFacet, error_message_run, sql_job
from openlineage.client.transport.file import FileConfig, FileTransport
from openlineage.client.transport.http import HttpConfig, HttpTransport

from .config import settings
from .logging_setup import get_logger

logger = get_logger(__name__)

PRODUCER = "https://github.com/muhannad2-code/hr-rag-system"


def _build_client() -> OpenLineageClient:
    """Return an HTTP client when a backend URL is configured, else a file client."""
    if settings.lineage.url:
        logger.info("OpenLineage transport: HTTP -> %s", settings.lineage.url)
        return OpenLineageClient(
            transport=HttpTransport(HttpConfig(url=settings.lineage.url))
        )

    settings.lineage.events_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info("OpenLineage transport: file -> %s", settings.lineage.events_file)
    return OpenLineageClient(
        transport=FileTransport(
            FileConfig(log_file_path=str(settings.lineage.events_file), append=True)
        )
    )


class LineageEmitter:
    """Thin wrapper that keeps run ids consistent across a stage's events."""

    def __init__(self) -> None:
        self._client = _build_client()
        self._namespace = settings.lineage.namespace

    def _emit(
        self,
        state: RunState,
        job_name: str,
        run_id: str,
        run_facets: dict[str, object] | None = None,
        job_facets: dict[str, JobFacet] | None = None,
    ) -> None:
        event = RunEvent(
            eventType=state,
            eventTime=datetime.now(timezone.utc).isoformat(),
            run=Run(runId=run_id, facets=run_facets or {}),
            job=Job(namespace=self._namespace, name=job_name, facets=job_facets or {}),
            producer=PRODUCER,
        )
        try:
            self._client.emit(event)
        except Exception as exc:  # never let observability break the pipeline
            logger.warning("Could not emit %s for %s: %s", state.name, job_name, exc)

    @contextmanager
    def stage(self, job_name: str, description: str = "") -> Iterator[str]:
        """Emit START on entry and COMPLETE on success, FAIL on exception.

        Args:
            job_name: Logical stage name, e.g. ``"ingestion.consume"``.
            description: Optional human-readable note attached as a job facet.

        Yields:
            The OpenLineage run id, so a stage can reference it in its logs.
        """
        run_id = str(uuid4())
        job_facets: dict[str, JobFacet] = {}
        if description:
            job_facets["sql"] = sql_job.SQLJobFacet(query=description)

        logger.info("[lineage] START %s (run=%s)", job_name, run_id)
        self._emit(RunState.START, job_name, run_id, job_facets=job_facets)
        try:
            yield run_id
        except Exception as exc:
            self._emit(
                RunState.FAIL,
                job_name,
                run_id,
                run_facets={
                    "errorMessage": error_message_run.ErrorMessageRunFacet(
                        message=str(exc)[:900],
                        programmingLanguage="PYTHON",
                    )
                },
            )
            logger.error("[lineage] FAIL %s: %s", job_name, exc)
            raise
        else:
            self._emit(RunState.COMPLETE, job_name, run_id)
            logger.info("[lineage] COMPLETE %s", job_name)


emitter = LineageEmitter()


def read_local_events() -> list[dict]:
    """Read back file-transport events; used by the report and by tests."""
    path = settings.lineage.events_file
    if not path.exists():
        return []
    events: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events
