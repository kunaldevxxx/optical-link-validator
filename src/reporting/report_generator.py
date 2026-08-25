"""
Test result accumulation and structured report generation.

Collects TestResult objects from individual test cases, computes summary
statistics, and serializes the complete report to JSON.
"""

import json
import logging
import statistics
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class TestStatus(Enum):
    """Pass/fail status for a single test."""

    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"
    ERROR = "ERROR"


@dataclass
class TestResult:
    """
    Result record for a single test execution.

    Attributes:
        test_name: Human-readable test name.
        status: Pass/fail/skip/error status.
        metrics: Dictionary of measured values (e.g. throughput_gbps, loss_rate).
        timestamp: Unix timestamp when the test completed.
        duration_seconds: How long the test ran.
        error_message: Failure or error detail message, if any.
        tags: Arbitrary key-value labels for grouping/filtering.
    """

    test_name: str
    status: TestStatus
    metrics: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    duration_seconds: float = 0.0
    error_message: Optional[str] = None
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == TestStatus.PASS

    @property
    def failed(self) -> bool:
        return self.status in (TestStatus.FAIL, TestStatus.ERROR)

    def to_dict(self) -> dict:
        return {
            "test_name": self.test_name,
            "status": self.status.value,
            "metrics": self.metrics,
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
            "error_message": self.error_message,
            "tags": self.tags,
        }


@dataclass
class SummaryStats:
    """Aggregate statistics computed across all test results."""

    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    errors: int = 0
    pass_rate: float = 0.0
    total_duration_seconds: float = 0.0
    avg_duration_seconds: float = 0.0

    # Metric aggregates (for numeric metrics that appear in multiple tests)
    metric_summaries: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "errors": self.errors,
            "pass_rate": self.pass_rate,
            "total_duration_seconds": self.total_duration_seconds,
            "avg_duration_seconds": self.avg_duration_seconds,
            "metric_summaries": self.metric_summaries,
        }


class ReportGenerator:
    """
    Accumulates test results and produces structured reports.

    Results can be added individually during a test run, then a JSON report
    can be generated at the end.  The HTML renderer in html_report.py consumes
    the data produced here.

    Example::

        gen = ReportGenerator(suite_name="RFC-2544 Throughput Suite")
        gen.add_result(TestResult("64B throughput", TestStatus.PASS, metrics={"gbps": 99.1}))
        gen.add_result(TestResult("1518B throughput", TestStatus.PASS, metrics={"gbps": 99.9}))
        gen.write_json("/tmp/report.json")
        summary = gen.summary()
        assert summary.pass_rate == 1.0
    """

    def __init__(
        self,
        suite_name: str = "Optical Link Validation",
        dut_name: str = "DUT",
        interface: str = "eth0",
        link_speed_gbps: float = 100.0,
    ) -> None:
        """
        Initialize the report generator.

        Args:
            suite_name: Name of the test suite.
            dut_name: Name of the device under test.
            interface: Network interface under test.
            link_speed_gbps: Link speed in Gbps (used in report metadata).
        """
        self.suite_name = suite_name
        self.dut_name = dut_name
        self.interface = interface
        self.link_speed_gbps = link_speed_gbps
        self._results: list[TestResult] = []
        self._start_time = time.time()

    # ------------------------------------------------------------------
    # Result accumulation
    # ------------------------------------------------------------------

    def add_result(self, result: TestResult) -> None:
        """Append a single test result."""
        self._results.append(result)
        status_icon = "PASS" if result.passed else "FAIL" if result.failed else result.status.value
        logger.info("[%s] %s (%.2fs)", status_icon, result.test_name, result.duration_seconds)

    def add_pass(
        self,
        test_name: str,
        metrics: Optional[dict[str, Any]] = None,
        duration_seconds: float = 0.0,
        tags: Optional[dict[str, str]] = None,
    ) -> TestResult:
        """Convenience method: record a passing test."""
        result = TestResult(
            test_name=test_name,
            status=TestStatus.PASS,
            metrics=metrics or {},
            duration_seconds=duration_seconds,
            tags=tags or {},
        )
        self.add_result(result)
        return result

    def add_fail(
        self,
        test_name: str,
        error_message: str,
        metrics: Optional[dict[str, Any]] = None,
        duration_seconds: float = 0.0,
        tags: Optional[dict[str, str]] = None,
    ) -> TestResult:
        """Convenience method: record a failing test."""
        result = TestResult(
            test_name=test_name,
            status=TestStatus.FAIL,
            metrics=metrics or {},
            duration_seconds=duration_seconds,
            error_message=error_message,
            tags=tags or {},
        )
        self.add_result(result)
        return result

    def clear(self) -> None:
        """Remove all accumulated results."""
        self._results.clear()

    # ------------------------------------------------------------------
    # Summary computation
    # ------------------------------------------------------------------

    def summary(self) -> SummaryStats:
        """Compute and return aggregate statistics across all accumulated results."""
        if not self._results:
            return SummaryStats()

        passed = sum(1 for r in self._results if r.status == TestStatus.PASS)
        failed = sum(1 for r in self._results if r.status == TestStatus.FAIL)
        errors = sum(1 for r in self._results if r.status == TestStatus.ERROR)
        skipped = sum(1 for r in self._results if r.status == TestStatus.SKIP)
        total = len(self._results)
        total_duration = sum(r.duration_seconds for r in self._results)

        pass_rate = passed / total if total > 0 else 0.0

        # Compute per-metric aggregates across all results
        metric_values: dict[str, list[float]] = {}
        for result in self._results:
            for key, value in result.metrics.items():
                if isinstance(value, (int, float)):
                    metric_values.setdefault(key, []).append(float(value))

        metric_summaries: dict[str, dict[str, float]] = {}
        for key, values in metric_values.items():
            metric_summaries[key] = {
                "min": min(values),
                "max": max(values),
                "mean": statistics.mean(values),
                "count": len(values),
            }
            if len(values) >= 2:
                metric_summaries[key]["stdev"] = statistics.stdev(values)

        return SummaryStats(
            total=total,
            passed=passed,
            failed=failed,
            skipped=skipped,
            errors=errors,
            pass_rate=pass_rate,
            total_duration_seconds=total_duration,
            avg_duration_seconds=total_duration / total if total > 0 else 0.0,
            metric_summaries=metric_summaries,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize the complete report to a plain dictionary."""
        summary = self.summary()
        return {
            "suite_name": self.suite_name,
            "dut_name": self.dut_name,
            "interface": self.interface,
            "link_speed_gbps": self.link_speed_gbps,
            "start_time": self._start_time,
            "end_time": time.time(),
            "summary": summary.to_dict(),
            "results": [r.to_dict() for r in self._results],
        }

    def write_json(
        self,
        output_path: str,
        indent: int = 2,
    ) -> Path:
        """
        Write the report as a JSON file.

        Args:
            output_path: Destination file path.
            indent: JSON indentation level.

        Returns:
            The Path object for the written file.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        with path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=indent, default=str)
        logger.info("JSON report written to %s", path)
        return path

    def get_results_by_status(self, status: TestStatus) -> list[TestResult]:
        """Return all results matching the given status."""
        return [r for r in self._results if r.status == status]

    def get_results_by_tag(self, key: str, value: str) -> list[TestResult]:
        """Return all results where the tag key equals the given value."""
        return [r for r in self._results if r.tags.get(key) == value]

    def get_metric_series(self, metric_name: str) -> list[tuple[str, float]]:
        """
        Extract a time series of values for a named metric.

        Returns a list of (test_name, value) tuples for all results that
        contain the specified metric.
        """
        series = []
        for result in self._results:
            value = result.metrics.get(metric_name)
            if isinstance(value, (int, float)):
                series.append((result.test_name, float(value)))
        return series

    def __len__(self) -> int:
        return len(self._results)

    def __repr__(self) -> str:
        s = self.summary()
        return (
            f"ReportGenerator(suite={self.suite_name!r}, "
            f"total={s.total}, passed={s.passed}, failed={s.failed})"
        )
