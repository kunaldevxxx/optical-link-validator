"""Reporting subsystem: result accumulation, JSON export, and HTML rendering."""

from .report_generator import ReportGenerator, TestResult, TestStatus
from .html_report import HTMLReportRenderer

__all__ = [
    "ReportGenerator",
    "TestResult",
    "TestStatus",
    "HTMLReportRenderer",
]
