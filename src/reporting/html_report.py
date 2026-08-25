"""
HTML report renderer for optical link validation results.

Generates a self-contained, single-file HTML report with inline CSS, pass/fail
color coding, summary tables, and an ASCII-art throughput curve.  No external
dependencies are required to view the report.
"""

import html
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

from .report_generator import ReportGenerator, TestResult, TestStatus, SummaryStats


# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

COLORS = {
    "pass_bg": "#d4edda",
    "pass_fg": "#155724",
    "fail_bg": "#f8d7da",
    "fail_fg": "#721c24",
    "skip_bg": "#fff3cd",
    "skip_fg": "#856404",
    "error_bg": "#f8d7da",
    "error_fg": "#721c24",
    "header_bg": "#343a40",
    "header_fg": "#ffffff",
    "card_bg": "#ffffff",
    "page_bg": "#f5f6fa",
    "border": "#dee2e6",
    "text": "#212529",
    "muted": "#6c757d",
    "accent": "#0d6efd",
}

# ---------------------------------------------------------------------------
# ASCII chart renderer
# ---------------------------------------------------------------------------


def _ascii_bar_chart(
    series: list[tuple[str, float]],
    width: int = 50,
    title: str = "Throughput (Gbps)",
) -> str:
    """
    Render a horizontal ASCII bar chart.

    Args:
        series: List of (label, value) pairs.
        width: Maximum bar width in characters.
        title: Chart title.

    Returns:
        Multi-line string containing the chart.
    """
    if not series:
        return "(no data)"

    max_val = max(v for _, v in series)
    label_width = max(len(lbl) for lbl, _ in series) + 1

    lines = [title, "-" * (label_width + width + 12)]
    for label, value in series:
        if max_val > 0:
            bar_len = int((value / max_val) * width)
        else:
            bar_len = 0
        bar = "#" * bar_len
        lines.append(f"{label:<{label_width}} | {bar:<{width}} {value:8.3f}")
    lines.append("-" * (label_width + width + 12))
    lines.append(f"{'Max':<{label_width}} | {max_val:.3f}")
    return "\n".join(lines)


def _ascii_sparkline(values: list[float], width: int = 40) -> str:
    """Render a single-line sparkline using block characters."""
    blocks = " _.-:=xX#"
    if not values:
        return ""
    min_v = min(values)
    max_v = max(values)
    span = max_v - min_v or 1

    # Resample to width
    step = max(1, len(values) // width)
    sampled = values[::step][:width]

    return "".join(blocks[int((v - min_v) / span * (len(blocks) - 1))] for v in sampled)


# ---------------------------------------------------------------------------
# CSS template
# ---------------------------------------------------------------------------

_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: %(page_bg)s;
  color: %(text)s;
  padding: 2rem;
  line-height: 1.5;
}
h1, h2, h3 { margin-bottom: 0.5rem; }
h1 { font-size: 1.8rem; color: %(header_bg)s; }
h2 { font-size: 1.3rem; color: %(header_bg)s; border-bottom: 2px solid %(border)s; padding-bottom: 0.3rem; margin-top: 2rem; }
h3 { font-size: 1.1rem; color: %(muted)s; margin-top: 1rem; }
.header {
  background: %(header_bg)s;
  color: %(header_fg)s;
  padding: 1.5rem 2rem;
  border-radius: 8px;
  margin-bottom: 2rem;
}
.header p { color: #adb5bd; margin-top: 0.3rem; font-size: 0.9rem; }
.summary-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 1rem;
  margin-bottom: 2rem;
}
.stat-card {
  background: %(card_bg)s;
  border: 1px solid %(border)s;
  border-radius: 8px;
  padding: 1.2rem;
  text-align: center;
}
.stat-card .number { font-size: 2rem; font-weight: 700; }
.stat-card .label { font-size: 0.8rem; color: %(muted)s; text-transform: uppercase; letter-spacing: 0.05em; }
.pass-card .number { color: %(pass_fg)s; }
.fail-card .number { color: %(fail_fg)s; }
.rate-card .number { color: %(accent)s; }
table {
  width: 100%%;
  border-collapse: collapse;
  background: %(card_bg)s;
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 1px 3px rgba(0,0,0,0.08);
  margin-bottom: 1.5rem;
}
th {
  background: %(header_bg)s;
  color: %(header_fg)s;
  padding: 0.75rem 1rem;
  text-align: left;
  font-size: 0.85rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
td {
  padding: 0.6rem 1rem;
  border-bottom: 1px solid %(border)s;
  font-size: 0.9rem;
  vertical-align: top;
}
tr:last-child td { border-bottom: none; }
.badge {
  display: inline-block;
  padding: 0.2rem 0.6rem;
  border-radius: 4px;
  font-size: 0.78rem;
  font-weight: 600;
  text-transform: uppercase;
}
.badge-pass { background: %(pass_bg)s; color: %(pass_fg)s; }
.badge-fail { background: %(fail_bg)s; color: %(fail_fg)s; }
.badge-skip { background: %(skip_bg)s; color: %(skip_fg)s; }
.badge-error { background: %(error_bg)s; color: %(error_fg)s; }
.metric-pill {
  display: inline-block;
  background: #e9ecef;
  border-radius: 4px;
  padding: 0.1rem 0.4rem;
  font-size: 0.78rem;
  margin: 0.1rem;
  font-family: monospace;
}
.chart-block {
  background: %(card_bg)s;
  border: 1px solid %(border)s;
  border-radius: 8px;
  padding: 1.2rem;
  margin-bottom: 1.5rem;
}
pre.ascii-chart {
  font-family: "Courier New", Courier, monospace;
  font-size: 0.8rem;
  color: %(text)s;
  white-space: pre;
  overflow-x: auto;
}
.error-msg {
  color: %(fail_fg)s;
  font-size: 0.82rem;
  font-style: italic;
}
.footer {
  text-align: center;
  color: %(muted)s;
  font-size: 0.8rem;
  margin-top: 3rem;
  padding-top: 1rem;
  border-top: 1px solid %(border)s;
}
""" % COLORS


# ---------------------------------------------------------------------------
# Main renderer
# ---------------------------------------------------------------------------


class HTMLReportRenderer:
    """
    Renders an optical link validation test report as a self-contained HTML page.

    The output file contains all CSS inline and requires no external resources.

    Example::

        renderer = HTMLReportRenderer(report_generator)
        renderer.write("/tmp/report.html")
    """

    def __init__(self, report_generator: ReportGenerator) -> None:
        self._gen = report_generator

    def render(self) -> str:
        """Render the complete HTML document and return it as a string."""
        data = self._gen.to_dict()
        summary = self._gen.summary()
        results = self._gen.to_dict()["results"]

        sections = [
            self._render_header(data),
            self._render_summary_cards(summary),
            self._render_throughput_chart(),
            self._render_results_table(results),
            self._render_metric_summaries(summary),
            self._render_footer(),
        ]

        body = "\n".join(sections)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{html.escape(data["suite_name"])} - Report</title>
  <style>{_CSS}</style>
</head>
<body>
{body}
</body>
</html>"""

    def write(self, output_path: str) -> Path:
        """Write the rendered HTML to a file.  Returns the file Path."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(), encoding="utf-8")
        return path

    # ------------------------------------------------------------------
    # Section renderers
    # ------------------------------------------------------------------

    def _render_header(self, data: dict) -> str:
        start_dt = datetime.fromtimestamp(data["start_time"]).strftime("%Y-%m-%d %H:%M:%S")
        return f"""
<div class="header">
  <h1>{html.escape(data["suite_name"])}</h1>
  <p>DUT: <strong>{html.escape(data["dut_name"])}</strong> &nbsp;|&nbsp;
     Interface: <strong>{html.escape(data["interface"])}</strong> &nbsp;|&nbsp;
     Link speed: <strong>{data["link_speed_gbps"]} Gbps</strong> &nbsp;|&nbsp;
     Run: <strong>{start_dt}</strong>
  </p>
</div>"""

    def _render_summary_cards(self, summary: SummaryStats) -> str:
        pass_rate_pct = summary.pass_rate * 100
        fail_count = summary.failed + summary.errors
        return f"""
<div class="summary-grid">
  <div class="stat-card"><div class="number">{summary.total}</div><div class="label">Total Tests</div></div>
  <div class="stat-card pass-card"><div class="number">{summary.passed}</div><div class="label">Passed</div></div>
  <div class="stat-card fail-card"><div class="number">{fail_count}</div><div class="label">Failed</div></div>
  <div class="stat-card"><div class="number">{summary.skipped}</div><div class="label">Skipped</div></div>
  <div class="stat-card rate-card"><div class="number">{pass_rate_pct:.1f}%</div><div class="label">Pass Rate</div></div>
  <div class="stat-card"><div class="number">{summary.total_duration_seconds:.1f}s</div><div class="label">Total Duration</div></div>
</div>"""

    def _render_throughput_chart(self) -> str:
        series = self._gen.get_metric_series("throughput_gbps")
        if not series:
            series = self._gen.get_metric_series("gbps")
        if not series:
            return ""

        chart_text = _ascii_bar_chart(series, width=45, title="Throughput by Frame Size (Gbps)")

        # Also render sparklines for latency if available
        latency_series = self._gen.get_metric_series("latency_p99_us")
        sparkline_html = ""
        if latency_series:
            values = [v for _, v in latency_series]
            sparkline = _ascii_sparkline(values, width=40)
            sparkline_html = f"""
  <h3>Latency p99 Trend</h3>
  <pre class="ascii-chart">[{sparkline}]  (min={min(values):.1f}us max={max(values):.1f}us)</pre>"""

        return f"""
<h2>Throughput Analysis</h2>
<div class="chart-block">
  <pre class="ascii-chart">{html.escape(chart_text)}</pre>
  {sparkline_html}
</div>"""

    def _render_results_table(self, results: list[dict]) -> str:
        if not results:
            return "<p>No test results recorded.</p>"

        rows = []
        for r in results:
            status = r["status"]
            badge_cls = f"badge-{status.lower()}"
            badge = f'<span class="badge {badge_cls}">{html.escape(status)}</span>'

            # Render metrics as pills
            metric_pills = " ".join(
                f'<span class="metric-pill">{html.escape(k)}: {self._fmt_metric(v)}</span>'
                for k, v in r["metrics"].items()
                if isinstance(v, (int, float, str)) and not isinstance(v, bool)
            )

            error_html = ""
            if r.get("error_message"):
                error_html = f'<br><span class="error-msg">{html.escape(r["error_message"])}</span>'

            duration = r.get("duration_seconds", 0)
            rows.append(
                f"<tr>"
                f"<td>{html.escape(r['test_name'])}{error_html}</td>"
                f"<td>{badge}</td>"
                f"<td>{metric_pills}</td>"
                f"<td>{duration:.2f}s</td>"
                f"</tr>"
            )

        rows_html = "\n".join(rows)
        return f"""
<h2>Test Results</h2>
<table>
  <thead>
    <tr>
      <th>Test Name</th>
      <th>Status</th>
      <th>Metrics</th>
      <th>Duration</th>
    </tr>
  </thead>
  <tbody>
    {rows_html}
  </tbody>
</table>"""

    def _render_metric_summaries(self, summary: SummaryStats) -> str:
        if not summary.metric_summaries:
            return ""

        rows = []
        for metric, stats in sorted(summary.metric_summaries.items()):
            rows.append(
                f"<tr>"
                f"<td><code>{html.escape(metric)}</code></td>"
                f"<td>{self._fmt_metric(stats.get('min', 0))}</td>"
                f"<td>{self._fmt_metric(stats.get('mean', 0))}</td>"
                f"<td>{self._fmt_metric(stats.get('max', 0))}</td>"
                f"<td>{int(stats.get('count', 0))}</td>"
                f"</tr>"
            )

        rows_html = "\n".join(rows)
        return f"""
<h2>Metric Aggregates</h2>
<table>
  <thead>
    <tr><th>Metric</th><th>Min</th><th>Mean</th><th>Max</th><th>Count</th></tr>
  </thead>
  <tbody>
    {rows_html}
  </tbody>
</table>"""

    def _render_footer(self) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"""
<div class="footer">
  Generated by optical-link-validator &nbsp;|&nbsp; {now}
</div>"""

    @staticmethod
    def _fmt_metric(value: object) -> str:
        """Format a metric value for display."""
        if isinstance(value, float):
            if abs(value) < 0.001 and value != 0:
                return f"{value:.3e}"
            return f"{value:.4g}"
        return html.escape(str(value))
