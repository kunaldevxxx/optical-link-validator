"""
Configuration loading and dataclass definitions for the optical link validator.

Loads YAML configuration files and validates all values against expected types
and ranges.  Also provides sane defaults for all parameters so tests can run
without a configuration file in mock/CI mode.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Nested configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass
class InterfaceConfig:
    """Configuration for a single network interface under test."""

    name: str = "eth0"
    peer_name: str = "eth1"
    speed_gbps: float = 100.0
    mtu: int = 9000
    src_mac: str = "02:00:00:00:00:01"
    dst_mac: str = "02:00:00:00:00:02"
    vlan_id: Optional[int] = None
    mock_mode: bool = True

    def validate(self) -> None:
        if self.speed_gbps not in (1, 10, 25, 40, 100, 400):
            raise ValueError(f"Unsupported speed: {self.speed_gbps} Gbps")
        if not (1280 <= self.mtu <= 9000):
            raise ValueError(f"MTU out of range: {self.mtu}")
        if self.vlan_id is not None and not (1 <= self.vlan_id <= 4094):
            raise ValueError(f"VLAN ID out of range: {self.vlan_id}")


@dataclass
class ThresholdConfig:
    """Pass/fail thresholds for all test categories."""

    # Throughput: minimum acceptable fraction of line rate (e.g. 0.999 = 99.9%)
    min_throughput_fraction: float = 0.999

    # Frame loss: maximum acceptable loss rate (e.g. 0.00001 = 0.001%)
    max_frame_loss_rate: float = 0.00001

    # Latency thresholds (microseconds)
    max_latency_p50_us: float = 5.0
    max_latency_p99_us: float = 50.0
    max_latency_max_us: float = 100.0

    # BER thresholds
    max_ber: float = 1e-12                  # ITU-T G.826 Class A
    max_ber_with_injection: float = 1e-6    # Alarm threshold under FEC stress

    # Negotiation
    max_negotiation_duration_ms: float = 2000.0
    require_highest_speed: bool = True

    # Reset cycle recovery
    reset_success_rate: float = 1.0   # All cycles must succeed

    def validate(self) -> None:
        if not (0 < self.min_throughput_fraction <= 1.0):
            raise ValueError("min_throughput_fraction must be in (0, 1]")
        if not (0 <= self.max_frame_loss_rate < 1.0):
            raise ValueError("max_frame_loss_rate must be in [0, 1)")
        if self.max_latency_p50_us >= self.max_latency_p99_us:
            raise ValueError("p50 latency threshold must be less than p99 threshold")


@dataclass
class TrafficConfig:
    """Parameters controlling traffic generation behavior."""

    # Frame sizes to test (wire size in bytes)
    frame_sizes: list[int] = field(
        default_factory=lambda: [64, 128, 256, 512, 1024, 1518, 9000]
    )

    # Load levels for frame loss test (percentage)
    load_levels: list[float] = field(
        default_factory=lambda: [10.0, 25.0, 50.0, 75.0, 90.0, 100.0]
    )

    # Duration for each throughput test step (seconds)
    throughput_duration_seconds: float = 5.0

    # Duration for each latency measurement (seconds)
    latency_duration_seconds: float = 3.0

    # Duration for each BER measurement window (seconds)
    ber_duration_seconds: float = 5.0

    # BER injection levels to test
    ber_injection_levels: list[float] = field(
        default_factory=lambda: [1e-6, 1e-9, 1e-12]
    )

    # Number of reset cycles to perform
    reset_cycle_count: int = 10

    # Payload pattern: "random", "zeroes", "ones", "incremental", "alternating"
    payload_pattern: str = "incremental"

    def validate(self) -> None:
        if not self.frame_sizes:
            raise ValueError("frame_sizes must not be empty")
        if any(s < 64 or s > 9022 for s in self.frame_sizes):
            raise ValueError("All frame sizes must be in range [64, 9022]")
        if not self.load_levels:
            raise ValueError("load_levels must not be empty")
        if any(l <= 0 or l > 100 for l in self.load_levels):
            raise ValueError("All load levels must be in range (0, 100]")
        if self.throughput_duration_seconds <= 0:
            raise ValueError("throughput_duration_seconds must be positive")


@dataclass
class ReportConfig:
    """Configuration for report generation."""

    output_dir: str = "./reports"
    suite_name: str = "Optical Link Validation Suite"
    dut_name: str = "DUT"
    generate_html: bool = True
    generate_json: bool = True

    def validate(self) -> None:
        pass  # All fields have valid defaults


@dataclass
class TestConfig:
    """
    Top-level configuration object aggregating all sub-configurations.

    Loaded from a YAML file via load_config().  All fields have defaults
    so tests can run without a configuration file.
    """

    interface: InterfaceConfig = field(default_factory=InterfaceConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    def validate(self) -> None:
        """Validate all nested configurations.  Raises ValueError on error."""
        self.interface.validate()
        self.thresholds.validate()
        self.traffic.validate()
        self.report.validate()

    def to_dict(self) -> dict:
        """Return a plain dictionary representation."""
        import dataclasses
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _from_dict(cls, data: dict):
    """Construct a dataclass from a flat-or-nested dict, ignoring unknown keys."""
    import dataclasses
    if not dataclasses.is_dataclass(cls):
        return data
    field_map = {f.name: f for f in dataclasses.fields(cls)}
    kwargs = {}
    for name, f in field_map.items():
        if name not in data:
            # Use the field default
            if f.default is not dataclasses.MISSING:
                kwargs[name] = f.default
            elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
                kwargs[name] = f.default_factory()  # type: ignore[misc]
        else:
            raw = data[name]
            # Recursively build nested dataclasses
            origin = getattr(f.type, "__origin__", None)
            if dataclasses.is_dataclass(f.type):
                kwargs[name] = _from_dict(f.type, raw) if isinstance(raw, dict) else raw
            else:
                kwargs[name] = raw
    return cls(**kwargs)


def load_config(config_path: Optional[str] = None) -> TestConfig:
    """
    Load a TestConfig from a YAML file.

    If config_path is None or the file does not exist, returns the default
    configuration (suitable for CI/mock mode).

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A fully-validated TestConfig instance.
    """
    try:
        import yaml
    except ImportError:
        logger.warning("PyYAML not installed; using default configuration")
        config = TestConfig()
        config.validate()
        return config

    if config_path is None:
        # Look in well-known locations
        candidates = [
            Path("config/test_config.yaml"),
            Path(__file__).parent.parent.parent / "config" / "test_config.yaml",
        ]
        for candidate in candidates:
            if candidate.exists():
                config_path = str(candidate)
                break

    if config_path and Path(config_path).exists():
        with open(config_path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        logger.info("Loaded configuration from %s", config_path)
    else:
        logger.info("No configuration file found; using defaults")
        raw = {}

    # Parse each section
    interface = _from_dict(InterfaceConfig, raw.get("interface", {}))
    thresholds = _from_dict(ThresholdConfig, raw.get("thresholds", {}))
    traffic = _from_dict(TrafficConfig, raw.get("traffic", {}))
    report = _from_dict(ReportConfig, raw.get("report", {}))

    config = TestConfig(
        interface=interface,
        thresholds=thresholds,
        traffic=traffic,
        report=report,
    )
    config.validate()
    return config
