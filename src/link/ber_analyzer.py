"""
Bit Error Rate (BER) measurement and analysis for optical links.

Provides tools to inject synthetic bit errors at configurable rates, measure the
actual BER observed by the receiver, compare against thresholds, and generate
time-series BER data for trend analysis.

Typical BER thresholds for production optical links:
  - FEC pre-correction:  <= 1e-4  (varies by FEC scheme)
  - FEC post-correction: <= 1e-12 (ITU-T G.826 Class A)
  - Alarm threshold:     >= 1e-6  (triggers optical alarm)
"""

import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# BER threshold constants
BER_THRESHOLD_EXCELLENT = 1e-15    # Effectively error-free
BER_THRESHOLD_GOOD = 1e-12         # ITU-T G.826 Class A requirement
BER_THRESHOLD_ACCEPTABLE = 1e-9    # Marginal link - may degrade further
BER_THRESHOLD_ALARM = 1e-6         # Alarm threshold; FEC stressed
BER_THRESHOLD_FAIL = 1e-4          # Above FEC correction capability


@dataclass
class BERSample:
    """A single BER measurement at a point in time."""

    timestamp: float               # Monotonic clock seconds
    bits_transmitted: int
    bit_errors: int
    ber: float                     # Computed bit error rate
    injected_ber: Optional[float]  # Target BER if error injection was active
    elapsed_seconds: float

    @property
    def is_below_threshold(self) -> bool:
        return self.ber <= BER_THRESHOLD_GOOD

    def quality_label(self) -> str:
        if self.ber <= BER_THRESHOLD_EXCELLENT:
            return "EXCELLENT"
        elif self.ber <= BER_THRESHOLD_GOOD:
            return "GOOD"
        elif self.ber <= BER_THRESHOLD_ACCEPTABLE:
            return "ACCEPTABLE"
        elif self.ber <= BER_THRESHOLD_ALARM:
            return "ALARM"
        else:
            return "FAIL"


@dataclass
class BERResult:
    """
    Aggregated BER measurement result for a complete test run.

    Encapsulates the full time-series samples plus summary statistics.
    """

    interface: str
    test_duration_seconds: float
    target_ber: Optional[float]           # Injected BER; None for passive measurement
    total_bits_transmitted: int = 0
    total_bit_errors: int = 0
    samples: list[BERSample] = field(default_factory=list)

    @property
    def measured_ber(self) -> float:
        """Overall BER for the entire test run."""
        if self.total_bits_transmitted == 0:
            return 0.0
        return self.total_bit_errors / self.total_bits_transmitted

    @property
    def peak_ber(self) -> float:
        """Worst (highest) BER seen in any single sample window."""
        if not self.samples:
            return 0.0
        return max(s.ber for s in self.samples)

    @property
    def min_ber(self) -> float:
        """Best (lowest) BER seen."""
        if not self.samples:
            return 0.0
        return min(s.ber for s in self.samples)

    @property
    def passes_threshold(self) -> bool:
        return self.measured_ber <= BER_THRESHOLD_GOOD

    def quality_label(self) -> str:
        ber = self.measured_ber
        if ber <= BER_THRESHOLD_EXCELLENT:
            return "EXCELLENT"
        elif ber <= BER_THRESHOLD_GOOD:
            return "GOOD"
        elif ber <= BER_THRESHOLD_ACCEPTABLE:
            return "ACCEPTABLE"
        elif ber <= BER_THRESHOLD_ALARM:
            return "ALARM"
        else:
            return "FAIL"

    def to_dict(self) -> dict:
        return {
            "interface": self.interface,
            "test_duration_seconds": self.test_duration_seconds,
            "target_ber": self.target_ber,
            "total_bits_transmitted": self.total_bits_transmitted,
            "total_bit_errors": self.total_bit_errors,
            "measured_ber": self.measured_ber,
            "peak_ber": self.peak_ber,
            "min_ber": self.min_ber,
            "passes_threshold": self.passes_threshold,
            "quality": self.quality_label(),
            "sample_count": len(self.samples),
        }


class BERAnalyzer:
    """
    BER measurement engine for optical link validation.

    Supports:
      - Passive BER measurement (no error injection)
      - Active error injection at a configurable BER target
      - Burst error injection to simulate real-world impairments
      - Time-series sampling for trend analysis

    In mock mode, bit error counts are computed stochastically using a Poisson
    model: given a link speed and BER target, the expected number of errors per
    sampling window follows Poisson(lambda = ber * bits_in_window).

    Example::

        analyzer = BERAnalyzer("eth0", link_speed_gbps=100.0, mock_mode=True)
        result = analyzer.measure(duration_seconds=5.0, target_ber=1e-9)
        assert result.passes_threshold
    """

    def __init__(
        self,
        interface: str,
        link_speed_gbps: float = 100.0,
        mock_mode: bool = True,
        sample_interval_seconds: float = 0.5,
    ) -> None:
        """
        Initialize the BER analyzer.

        Args:
            interface: Name of the network interface under test.
            link_speed_gbps: Line rate of the link in Gbps.
            mock_mode: If True, simulate error counts in software.
            sample_interval_seconds: How often to collect BER samples.
        """
        self.interface = interface
        self.link_speed_gbps = link_speed_gbps
        self.mock_mode = mock_mode
        self.sample_interval_seconds = sample_interval_seconds

        self._bits_per_second = link_speed_gbps * 1e9
        self._injection_active = False
        self._current_injection_ber: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def measure(
        self,
        duration_seconds: float,
        target_ber: Optional[float] = None,
        burst_error_rate: float = 0.0,
    ) -> BERResult:
        """
        Run a BER measurement for the specified duration.

        Args:
            duration_seconds: How long to measure.
            target_ber: If given, inject errors at approximately this BER
                        to stress the link.  None for passive measurement.
            burst_error_rate: Additional burst error injection rate (0-1).
                              Simulates optical impairments like fiber bending.

        Returns:
            A BERResult with all samples and aggregate statistics.
        """
        result = BERResult(
            interface=self.interface,
            test_duration_seconds=duration_seconds,
            target_ber=target_ber,
        )

        if target_ber is not None:
            self.start_error_injection(target_ber)

        t_start = time.monotonic()
        t_end = t_start + duration_seconds
        t_next_sample = t_start + self.sample_interval_seconds

        logger.info(
            "BER measurement on %s: duration=%.1fs, target_ber=%s",
            self.interface,
            duration_seconds,
            f"{target_ber:.1e}" if target_ber is not None else "None (passive)",
        )

        while time.monotonic() < t_end:
            now = time.monotonic()
            if now >= t_next_sample:
                elapsed = now - t_start
                sample = self._collect_sample(
                    elapsed=elapsed,
                    window_seconds=self.sample_interval_seconds,
                    injected_ber=target_ber,
                    burst_rate=burst_error_rate,
                )
                result.samples.append(sample)
                result.total_bits_transmitted += sample.bits_transmitted
                result.total_bit_errors += sample.bit_errors
                t_next_sample += self.sample_interval_seconds
            else:
                time.sleep(min(0.01, t_next_sample - now))

        # Collect any remaining partial window
        remaining = time.monotonic() - (t_end - self.sample_interval_seconds)
        if remaining > 0.01:
            sample = self._collect_sample(
                elapsed=duration_seconds,
                window_seconds=remaining,
                injected_ber=target_ber,
                burst_rate=burst_error_rate,
            )
            result.samples.append(sample)
            result.total_bits_transmitted += sample.bits_transmitted
            result.total_bit_errors += sample.bit_errors

        if target_ber is not None:
            self.stop_error_injection()

        logger.info(
            "BER result for %s: measured_ber=%.2e (%s)",
            self.interface,
            result.measured_ber,
            result.quality_label(),
        )
        return result

    def start_error_injection(self, target_ber: float) -> None:
        """
        Activate error injection at the specified BER.

        In a real implementation this would configure the PHY's PRBS error
        insertion register.

        Args:
            target_ber: Target bit error rate (e.g. 1e-9).
        """
        if target_ber <= 0 or target_ber > 1.0:
            raise ValueError(f"Invalid target_ber: {target_ber}")
        logger.info("Starting error injection on %s at BER=%.1e", self.interface, target_ber)
        self._injection_active = True
        self._current_injection_ber = target_ber

    def stop_error_injection(self) -> None:
        """Deactivate error injection."""
        logger.info("Stopping error injection on %s", self.interface)
        self._injection_active = False
        self._current_injection_ber = None

    def measure_clean_link(self, duration_seconds: float = 2.0) -> BERResult:
        """
        Passively measure a link with no error injection.

        Used to establish a baseline BER for a healthy link.
        """
        return self.measure(duration_seconds=duration_seconds, target_ber=None)

    def sweep_ber(
        self,
        ber_levels: list[float],
        duration_per_level_seconds: float = 2.0,
    ) -> list[BERResult]:
        """
        Run BER measurements at multiple injection levels.

        Args:
            ber_levels: List of target BER values to test in sequence.
            duration_per_level_seconds: Measurement duration at each level.

        Returns:
            List of BERResult, one per level.
        """
        results = []
        for ber in ber_levels:
            logger.info("BER sweep: testing level %.1e", ber)
            result = self.measure(duration_seconds=duration_per_level_seconds, target_ber=ber)
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # Internal sampling
    # ------------------------------------------------------------------

    def _collect_sample(
        self,
        elapsed: float,
        window_seconds: float,
        injected_ber: Optional[float],
        burst_rate: float = 0.0,
    ) -> BERSample:
        """
        Collect a single BER sample for a measurement window.

        In mock mode, error counts are drawn from a Poisson distribution whose
        expected value is set by the injected BER and the number of bits that
        would have been transmitted in the window.
        """
        bits_in_window = int(self._bits_per_second * window_seconds)

        if self.mock_mode:
            bit_errors = self._mock_count_errors(bits_in_window, injected_ber, burst_rate)
        else:
            bit_errors = self._read_hardware_errors(window_seconds)
            bits_in_window = self._estimate_bits_from_hardware(window_seconds)

        ber = bit_errors / bits_in_window if bits_in_window > 0 else 0.0

        return BERSample(
            timestamp=time.monotonic(),
            bits_transmitted=bits_in_window,
            bit_errors=bit_errors,
            ber=ber,
            injected_ber=injected_ber,
            elapsed_seconds=elapsed,
        )

    def _mock_count_errors(
        self,
        bits: int,
        target_ber: Optional[float],
        burst_rate: float,
    ) -> int:
        """
        Compute simulated bit error count using a Poisson process.

        For a clean link (no injection), uses a floor BER of ~1e-16 to simulate
        the residual error floor of a good optical transceiver.
        """
        # Background noise floor for a clean link
        floor_ber = 1e-16

        effective_ber = floor_ber
        if target_ber is not None:
            effective_ber = max(floor_ber, target_ber)

        # Poisson-distributed errors
        expected_errors = bits * effective_ber
        if expected_errors < 1e-6:
            # No errors expected in this window
            errors = 0
        else:
            errors = self._poisson_sample(expected_errors)

        # Add burst errors if configured
        if burst_rate > 0 and random.random() < burst_rate:
            burst_size = random.randint(1, 100)
            errors += burst_size
            logger.debug("Burst error event: %d additional errors", burst_size)

        return min(errors, bits)  # Cannot have more errors than bits

    @staticmethod
    def _poisson_sample(lam: float) -> int:
        """
        Draw a sample from a Poisson distribution.

        Uses the standard algorithm for small lambda, and a normal approximation
        for large lambda to avoid numerical overflow.
        """
        if lam < 30:
            # Knuth algorithm
            L = math.exp(-lam)
            k = 0
            p = 1.0
            while p > L:
                p *= random.random()
                k += 1
            return k - 1
        else:
            # Normal approximation for large lambda
            return max(0, int(random.gauss(lam, math.sqrt(lam))))

    def _read_hardware_errors(self, window_seconds: float) -> int:
        """
        Read hardware BER counters from the PHY via ethtool.

        This is a placeholder for real hardware integration.  A real implementation
        would call:  ethtool --ber <interface>  or read from sysfs PHY registers.
        """
        raise NotImplementedError(
            "Hardware BER reading requires root privileges and ethtool support. "
            "Use mock_mode=True for testing without real hardware."
        )

    def _estimate_bits_from_hardware(self, window_seconds: float) -> int:
        """Estimate bits transmitted from interface speed and elapsed time."""
        return int(self._bits_per_second * window_seconds)
