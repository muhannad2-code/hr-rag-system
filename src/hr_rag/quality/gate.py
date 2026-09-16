"""Quality gates built on Great Expectations.

These gates are blocking by design. ``QualityGate.run`` raises
``QualityGateFailed`` when an expectation is not met, and the Airflow DAG places
the gate upstream of the layers it protects, so a failed gate stops the run
before Silver, Gold or the RAG index are touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import great_expectations as gx
import pandas as pd
from great_expectations.core import ExpectationSuite
from great_expectations.core.validation_definition import ValidationDefinition

from ..logging_setup import get_logger

logger = get_logger(__name__)


class QualityGateFailed(RuntimeError):
    """Raised when a blocking expectation suite does not pass."""


@dataclass
class GateResult:
    """Outcome of one gate evaluation."""

    name: str
    success: bool
    evaluated_expectations: int = 0
    successful_expectations: int = 0
    failures: list[str] = field(default_factory=list)

    def summary(self) -> str:
        status = "PASS" if self.success else "FAIL"
        return (
            f"[{status}] {self.name}: "
            f"{self.successful_expectations}/{self.evaluated_expectations} expectations met"
        )


class QualityGate:
    """Wraps an ephemeral Great Expectations context around a pandas batch."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._context = gx.get_context(mode="ephemeral")

    def _validate(
        self, frame: pd.DataFrame, expectations: Sequence[Any]
    ) -> GateResult:
        suite_name = f"{self.name}_suite"
        suite = self._context.suites.add(ExpectationSuite(name=suite_name))
        for expectation in expectations:
            suite.add_expectation(expectation)

        data_source = self._context.data_sources.add_pandas(f"{self.name}_source")
        asset = data_source.add_dataframe_asset(f"{self.name}_asset")
        batch_definition = asset.add_batch_definition_whole_dataframe(
            f"{self.name}_batch"
        )

        validation_definition = self._context.validation_definitions.add(
            ValidationDefinition(
                name=f"{self.name}_validation",
                data=batch_definition,
                suite=suite,
            )
        )
        outcome = validation_definition.run(batch_parameters={"dataframe": frame})

        failures = [
            (
                f"{result['expectation_config']['type']} on "
                f"{result['expectation_config']['kwargs'].get('column', '-')}"
            )
            for result in outcome["results"]
            if not result["success"]
        ]
        statistics = outcome["statistics"]
        return GateResult(
            name=self.name,
            success=bool(outcome["success"]),
            evaluated_expectations=statistics["evaluated_expectations"],
            successful_expectations=statistics["successful_expectations"],
            failures=failures,
        )

    def run(
        self,
        rows: Sequence[dict[str, Any]],
        expectations: Sequence[Any],
        *,
        blocking: bool = True,
    ) -> GateResult:
        """Evaluate ``expectations`` against ``rows``.

        Args:
            rows: Records to validate.
            expectations: Great Expectations expectation objects.
            blocking: When True, a failure raises ``QualityGateFailed``.

        Returns:
            The ``GateResult`` for the evaluation.

        Raises:
            QualityGateFailed: on failure when ``blocking`` is True.
        """
        if not rows:
            raise QualityGateFailed(f"{self.name}: received an empty batch")

        result = self._validate(pd.DataFrame(rows), expectations)
        logger.info(result.summary())
        for failure in result.failures:
            logger.error("  unmet expectation -> %s", failure)

        if blocking and not result.success:
            raise QualityGateFailed(
                f"{self.name} failed: {'; '.join(result.failures) or 'see logs'}"
            )
        return result


def bronze_expectations() -> list[Any]:
    """Expectations the Bronze batch must satisfy before Silver runs."""
    return [
        gx.expectations.ExpectColumnValuesToNotBeNull(column="question_id"),
        # Bronze is append-only and replayable, so a business key may legitimately
        # appear twice (a resubmitted question). Uniqueness is asserted on Silver,
        # after the MERGE has collapsed the duplicates.
        gx.expectations.ExpectColumnValuesToNotBeNull(column="employee_id"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="question"),
        gx.expectations.ExpectColumnValueLengthsToBeBetween(
            column="question", min_value=8, max_value=2000
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="language", value_set=["ar", "en"]
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="department",
            value_set=["engineering", "finance", "operations", "hr", "sales", "unknown"],
        ),
    ]


def silver_expectations() -> list[Any]:
    """Expectations the Silver table must satisfy before Gold and RAG run."""
    return [
        gx.expectations.ExpectColumnValuesToBeUnique(column="question_id"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="topic"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="question_normalized"),
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="question_length", min_value=8, max_value=2000
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="topic",
            value_set=[
                "leave",
                "working_hours",
                "payroll",
                "performance",
                "benefits",
                "onboarding",
                "general",
            ],
        ),
    ]


def gold_expectations() -> list[Any]:
    """Expectations the Gold aggregate must satisfy to be published."""
    return [
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="question_count", min_value=1
        ),
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="distinct_employees", min_value=1
        ),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="department"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="topic"),
    ]
