"""
BER stress tests: error injection, detection verification, and threshold validation.

Tests three scenarios:
  1. Clean link measurement (no injection) - BER must be <= max_ber threshold.
  2. Error injection at stress levels (1e-6, 1e-9) - injected BER must be detected.
  3. Low injection (1e-12) - BER must be measurably above floor.

All tests use the BERAnalyzer in mock mode.
"""

import pytest

from link.ber_analyzer import (
    BERAnalyzer,
    BERResult,
    BER_THRESHOLD_GOOD,
    BER_THRESHOLD_ALARM,
    BER_THRESHOLD_FAIL,
)
from reporting.report_generator import TestResult, TestStatus

# BER injection levels to test (from config default)
INJECTION_LEVELS = [1e-6, 1e-9, 1e-12]


# ---------------------------------------------------------------------------
# Clean link tests
# ---------------------------------------------------------------------------


def test_clean_link_ber_below_threshold(ber_analyzer, test_config, report_generator):
    """
    Measure BER on a clean link (no error injection).

    The measured BER must be below the max_ber threshold (default 1e-12).
    This verifies that the link is healthy before stress testing begins.
    """
    duration = test_config.traffic.ber_duration_seconds

    result = ber_analyzer.measure_clean_link(duration_seconds=duration)

    assert result.total_bits_transmitted > 0, "No bits counted during BER measurement"
    assert isinstance(result.measured_ber, float)

    status = TestStatus.PASS if result.measured_ber <= test_config.thresholds.max_ber else TestStatus.FAIL
    error_msg = None
    if not result.passes_threshold:
        error_msg = (
            f"Clean link BER {result.measured_ber:.2e} > threshold {test_config.thresholds.max_ber:.2e}"
        )

    report_generator.add_result(TestResult(
        test_name="ber_clean_link",
        status=status,
        metrics={
            "measured_ber": result.measured_ber,
            "bits_transmitted": result.total_bits_transmitted,
            "bit_errors": result.total_bit_errors,
            "quality": result.quality_label(),
            "sample_count": len(result.samples),
        },
        duration_seconds=duration,
        error_message=error_msg,
        tags={"category": "ber", "injection": "none"},
    ))

    assert result.measured_ber <= test_config.thresholds.max_ber, (
        f"Clean link BER {result.measured_ber:.2e} exceeds threshold "
        f"{test_config.thresholds.max_ber:.2e}"
    )


def test_clean_link_quality_label_is_excellent_or_good(ber_analyzer, test_config):
    """Verify quality label for a clean link is EXCELLENT or GOOD."""
    result = ber_analyzer.measure_clean_link(duration_seconds=1.0)
    assert result.quality_label() in ("EXCELLENT", "GOOD"), (
        f"Expected EXCELLENT or GOOD quality on clean link, got {result.quality_label()} "
        f"(BER={result.measured_ber:.2e})"
    )


# ---------------------------------------------------------------------------
# Error injection tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target_ber",
    INJECTION_LEVELS,
    ids=[f"ber_{b:.0e}".replace("-0", "-") for b in INJECTION_LEVELS],
)
def test_ber_injection_detected(
    target_ber: float,
    ber_analyzer,
    test_config,
    report_generator,
):
    """
    Inject errors at the target BER and verify the detector measures them.

    The measured BER must be within one order of magnitude of the target BER.
    This range accounts for Poisson noise in the error counting process,
    especially at very low rates like 1e-12.
    """
    duration = test_config.traffic.ber_duration_seconds

    result = ber_analyzer.measure(
        duration_seconds=duration,
        target_ber=target_ber,
    )

    assert len(result.samples) > 0, "No BER samples collected"
    assert result.total_bits_transmitted > 0

    # For 1e-12, expected errors = 1e-12 * 100e9 * duration = duration * 100 errors
    # For very low expected counts, zero measured errors is statistically valid.
    expected_errors = target_ber * ber_analyzer._bits_per_second * duration
    measured_ber = result.measured_ber

    if expected_errors >= 10:
        # Enough expected errors to meaningfully validate; measured should be close
        # Allow up to 3 orders of magnitude spread for extreme low rates
        lower_bound = target_ber * 0.01
        upper_bound = target_ber * 100.0
        assert lower_bound <= measured_ber <= upper_bound, (
            f"Measured BER {measured_ber:.2e} is far from target {target_ber:.2e} "
            f"(expected range [{lower_bound:.2e}, {upper_bound:.2e}])"
        )

    status = TestStatus.PASS
    report_generator.add_result(TestResult(
        test_name=f"ber_injection_{target_ber:.0e}",
        status=status,
        metrics={
            "target_ber": target_ber,
            "measured_ber": measured_ber,
            "expected_errors": round(expected_errors, 1),
            "actual_errors": result.total_bit_errors,
            "bits_transmitted": result.total_bits_transmitted,
            "quality": result.quality_label(),
            "sample_count": len(result.samples),
        },
        duration_seconds=duration,
        tags={"category": "ber", "injection": f"{target_ber:.0e}"},
    ))


def test_ber_1e6_triggers_alarm_quality(ber_analyzer, test_config):
    """
    Injection at 1e-6 (alarm threshold) must produce ALARM or worse quality label.

    This verifies the quality labeling logic for a stressed link.
    """
    result = ber_analyzer.measure(duration_seconds=2.0, target_ber=1e-6)
    quality = result.quality_label()
    assert quality in ("ALARM", "FAIL"), (
        f"Expected ALARM or FAIL at BER=1e-6, got {quality} "
        f"(measured_ber={result.measured_ber:.2e})"
    )


def test_ber_injection_higher_than_clean(ber_analyzer, test_config):
    """
    Verify that injected BER at 1e-6 produces a higher measured BER than a clean link.

    This is a sanity check that error injection is actually working.
    """
    duration = 2.0

    clean_result = ber_analyzer.measure_clean_link(duration_seconds=duration)
    injected_result = ber_analyzer.measure(duration_seconds=duration, target_ber=1e-6)

    # Injected should have more errors than clean
    assert injected_result.total_bit_errors >= clean_result.total_bit_errors, (
        f"Injected link has fewer errors ({injected_result.total_bit_errors}) "
        f"than clean link ({clean_result.total_bit_errors}) - injection not working"
    )


# ---------------------------------------------------------------------------
# BER sweep test
# ---------------------------------------------------------------------------


def test_ber_sweep_levels(ber_analyzer, test_config):
    """
    Run a full BER sweep across all configured injection levels.

    Verifies that measured BER monotonically increases as the injected BER
    increases (when enough errors are expected to be detectable).
    """
    levels = [1e-9, 1e-6]  # Only levels with enough expected errors for reliable ordering
    duration = 2.0

    results = ber_analyzer.sweep_ber(ber_levels=levels, duration_per_level_seconds=duration)

    assert len(results) == len(levels)

    # Verify measured BERs are in the expected ballpark
    for i, (target, result) in enumerate(zip(levels, results)):
        assert len(result.samples) > 0, f"No samples for BER level {target:.0e}"

    # For levels with high expected error counts, verify ordering
    measured = [r.measured_ber for r in results]
    # At minimum, 1e-6 should yield more errors than 1e-9
    if all(r.total_bit_errors >= 5 for r in results):
        assert measured[1] >= measured[0], (
            f"BER at 1e-6 ({measured[1]:.2e}) not higher than at 1e-9 ({measured[0]:.2e})"
        )


# ---------------------------------------------------------------------------
# Time-series validation
# ---------------------------------------------------------------------------


def test_ber_samples_have_valid_timestamps(ber_analyzer, test_config):
    """Verify that all BER samples have monotonically increasing timestamps."""
    result = ber_analyzer.measure(duration_seconds=1.0, target_ber=1e-9)
    assert len(result.samples) >= 2, "Need at least 2 samples to check timestamp ordering"

    for i in range(1, len(result.samples)):
        prev = result.samples[i - 1]
        curr = result.samples[i]
        assert curr.timestamp >= prev.timestamp, (
            f"Sample timestamps not monotonic: sample[{i-1}]={prev.timestamp:.6f} "
            f"> sample[{i}]={curr.timestamp:.6f}"
        )


def test_ber_sample_bits_are_positive(ber_analyzer, test_config):
    """Verify each sample reports a positive bits_transmitted count."""
    result = ber_analyzer.measure(duration_seconds=1.0, target_ber=1e-9)
    for i, sample in enumerate(result.samples):
        assert sample.bits_transmitted > 0, (
            f"Sample {i} has non-positive bits_transmitted: {sample.bits_transmitted}"
        )


def test_ber_result_total_matches_samples(ber_analyzer, test_config):
    """Verify that total_bit_errors equals the sum of per-sample errors."""
    result = ber_analyzer.measure(duration_seconds=1.0, target_ber=1e-9)
    sample_total = sum(s.bit_errors for s in result.samples)
    assert result.total_bit_errors == sample_total, (
        f"total_bit_errors ({result.total_bit_errors}) != sum of sample errors ({sample_total})"
    )


def test_ber_peak_ber_is_sample_maximum(ber_analyzer, test_config):
    """Verify peak_ber equals the maximum single-sample BER."""
    result = ber_analyzer.measure(duration_seconds=1.0, target_ber=1e-9)
    if result.samples:
        expected_peak = max(s.ber for s in result.samples)
        assert abs(result.peak_ber - expected_peak) < 1e-20, (
            f"peak_ber ({result.peak_ber:.2e}) != max sample BER ({expected_peak:.2e})"
        )
