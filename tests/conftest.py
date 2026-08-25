"""
PyTest fixtures for the optical link validator test suite.

Provides session- and function-scoped fixtures for mock interfaces, traffic
generators, configuration, and report generators.  All fixtures default to
mock mode so tests run in CI without physical hardware.
"""

import logging
import os
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Import project modules via sys.path manipulation so tests can run from
# the project root without installing the package.
# ---------------------------------------------------------------------------

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from traffic_gen.ixia_interface import IxiaInterface
from link.link_manager import LinkInterface, LinkState
from link.ber_analyzer import BERAnalyzer
from link.negotiation import LinkNegotiator, LinkSpeed, ALL_SPEEDS
from reporting.report_generator import ReportGenerator
from utils.config import TestConfig, load_config
from utils.socket_driver import SocketDriver

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# Configuration fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def test_config() -> TestConfig:
    """
    Load the test configuration.

    Tries to load from config/test_config.yaml relative to the project root.
    Falls back to defaults if the file is not found.  Always forces mock_mode=True
    when the OPTICAL_MOCK environment variable is set (or unset, which is the
    default for CI).
    """
    config_path = Path(__file__).parent.parent / "config" / "test_config.yaml"
    config = load_config(str(config_path))

    # CI safety: force mock mode unless explicitly running on real hardware
    if os.environ.get("OPTICAL_REAL_HW", "0") != "1":
        config.interface.mock_mode = True

    return config


# ---------------------------------------------------------------------------
# Interface fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_interface(test_config) -> LinkInterface:
    """
    Provide a fresh mock LinkInterface for each test.

    The interface starts in the DOWN state.  Tests that need it UP must call
    link.bring_up() explicitly, which is intentional - it tests bring-up behavior.
    """
    link = LinkInterface(
        interface=test_config.interface.name,
        speed_gbps=test_config.interface.speed_gbps,
        mock_mode=True,
        fail_probability=0.0,
    )
    yield link
    # Teardown: ensure we leave the interface down
    if link._state != LinkState.DOWN:
        link.bring_down()


@pytest.fixture
def ready_interface(mock_interface) -> LinkInterface:
    """Provide a mock LinkInterface already in the READY state."""
    success = mock_interface.bring_up()
    assert success, "Failed to bring up mock interface"
    assert mock_interface._state == LinkState.READY
    return mock_interface


# ---------------------------------------------------------------------------
# Traffic generator fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def traffic_generator(test_config) -> IxiaInterface:
    """
    Session-scoped IxiaInterface running in mock mode.

    Using session scope avoids the overhead of recreating the generator for
    each test, since it has no persistent state between stream configurations.
    """
    gen = IxiaInterface(
        link_speed_gbps=test_config.interface.speed_gbps,
        mock_mode=True,
    )
    gen.connect()
    yield gen
    gen.disconnect()


# ---------------------------------------------------------------------------
# Socket driver fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def socket_driver(test_config) -> SocketDriver:
    """Provide a mock SocketDriver for each test, opened and ready."""
    driver = SocketDriver(
        interface=test_config.interface.name,
        mock_mode=True,
    )
    driver.open()
    yield driver
    driver.close()


# ---------------------------------------------------------------------------
# BER analyzer fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def ber_analyzer(test_config) -> BERAnalyzer:
    """Provide a BERAnalyzer configured for mock mode."""
    return BERAnalyzer(
        interface=test_config.interface.name,
        link_speed_gbps=test_config.interface.speed_gbps,
        mock_mode=True,
        sample_interval_seconds=0.1,  # Short intervals for fast tests
    )


# ---------------------------------------------------------------------------
# Negotiator fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def link_negotiator(test_config) -> LinkNegotiator:
    """Provide a LinkNegotiator configured for mock mode."""
    return LinkNegotiator(
        interface=test_config.interface.name,
        mock_mode=True,
        max_retries=2,
        partner_fail_probability=0.0,
        supported_speeds=list(ALL_SPEEDS),
    )


# ---------------------------------------------------------------------------
# Report generator fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def report_generator(test_config) -> ReportGenerator:
    """Provide a fresh ReportGenerator for each test."""
    return ReportGenerator(
        suite_name=test_config.report.suite_name,
        dut_name=test_config.report.dut_name,
        interface=test_config.interface.name,
        link_speed_gbps=test_config.interface.speed_gbps,
    )


@pytest.fixture(scope="session")
def session_report(test_config) -> ReportGenerator:
    """
    Session-scoped ReportGenerator that accumulates results across all tests.

    Individual test modules should NOT use this for their own assertions.
    It is intended for generating a final combined report at session teardown.
    """
    gen = ReportGenerator(
        suite_name=test_config.report.suite_name,
        dut_name=test_config.report.dut_name,
        interface=test_config.interface.name,
        link_speed_gbps=test_config.interface.speed_gbps,
    )
    yield gen

    # Session teardown: write combined report
    if test_config.report.generate_json:
        out_dir = Path(test_config.report.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        gen.write_json(str(out_dir / "combined_report.json"))

    if test_config.report.generate_html:
        from reporting.html_report import HTMLReportRenderer
        out_dir = Path(test_config.report.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        renderer = HTMLReportRenderer(gen)
        renderer.write(str(out_dir / "combined_report.html"))


# ---------------------------------------------------------------------------
# Shared helpers available to all tests
# ---------------------------------------------------------------------------


def assert_within(value: float, expected: float, tolerance_pct: float, label: str = "") -> None:
    """Assert that value is within tolerance_pct of expected."""
    low = expected * (1 - tolerance_pct / 100)
    high = expected * (1 + tolerance_pct / 100)
    assert low <= value <= high, (
        f"{label}: {value:.6g} is not within {tolerance_pct}% of {expected:.6g} "
        f"(expected [{low:.6g}, {high:.6g}])"
    )


def gbps_to_fps(gbps: float, frame_size_bytes: int) -> float:
    """Convert Gbps to frames per second for a given wire frame size."""
    bits_per_frame = (frame_size_bytes + 20) * 8  # +20 preamble+IFG
    return (gbps * 1e9) / bits_per_frame
