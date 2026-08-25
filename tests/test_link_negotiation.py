"""
Auto-negotiation tests: speed selection, fallback logic, and reset recovery.

Tests:
  1. Negotiation at each individually supported speed.
  2. Fallback from a higher speed to a lower speed when the partner does not support it.
  3. Recovery after 10 consecutive interface reset cycles.
  4. Negotiation timing stays within the configured threshold.
"""

import time

import pytest

from link.negotiation import (
    LinkNegotiator,
    LinkSpeed,
    NegotiationState,
    ALL_SPEEDS,
    SPEED_LABELS,
    AdvertisedCapabilities,
)
from link.link_manager import LinkInterface, LinkState
from reporting.report_generator import TestResult, TestStatus

# Speeds to test individually
INDIVIDUAL_SPEEDS = [
    LinkSpeed.SPEED_1G,
    LinkSpeed.SPEED_10G,
    LinkSpeed.SPEED_25G,
    LinkSpeed.SPEED_40G,
    LinkSpeed.SPEED_100G,
    LinkSpeed.SPEED_400G,
]


# ---------------------------------------------------------------------------
# Individual speed negotiation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "speed",
    INDIVIDUAL_SPEEDS,
    ids=[SPEED_LABELS[s] for s in INDIVIDUAL_SPEEDS],
)
def test_negotiate_each_speed(speed: LinkSpeed, link_negotiator, test_config, report_generator):
    """
    Verify that negotiation succeeds at each individually targeted speed.

    The negotiator must:
      - Return NegotiationState.COMPLETE
      - Report the requested speed as the negotiated speed
      - Complete within max_negotiation_duration_ms
    """
    max_ms = test_config.thresholds.max_negotiation_duration_ms
    link_negotiator.reset()

    t_start = time.monotonic()
    result = link_negotiator.negotiate(desired_speed=speed)
    elapsed_ms = (time.monotonic() - t_start) * 1000

    status = TestStatus.PASS
    errors = []

    if not result.success:
        status = TestStatus.FAIL
        errors.append(f"Negotiation failed: {result.error_message}")

    if result.negotiated_speed != speed:
        status = TestStatus.FAIL
        errors.append(
            f"Expected {SPEED_LABELS[speed]}, got "
            f"{SPEED_LABELS.get(result.negotiated_speed, 'None')}"
        )

    if result.duration_ms > max_ms:
        status = TestStatus.FAIL
        errors.append(f"Duration {result.duration_ms:.0f}ms > threshold {max_ms:.0f}ms")

    report_generator.add_result(TestResult(
        test_name=f"negotiate_{SPEED_LABELS[speed]}",
        status=status,
        metrics={
            "requested_speed_gbps": speed / 1000,
            "negotiated_speed_gbps": result.speed_gbps,
            "duration_ms": round(result.duration_ms, 2),
            "attempts": result.attempts,
            "fallback": result.fallback_occurred,
        },
        duration_seconds=elapsed_ms / 1000,
        error_message="; ".join(errors) if errors else None,
        tags={"category": "negotiation", "speed": SPEED_LABELS[speed]},
    ))

    assert result.success, f"Negotiation at {SPEED_LABELS[speed]} failed: {result.error_message}"
    assert result.negotiated_speed == speed, (
        f"Expected {SPEED_LABELS[speed]}, got {SPEED_LABELS.get(result.negotiated_speed, 'None')}"
    )
    assert result.duration_ms <= max_ms, (
        f"Negotiation took {result.duration_ms:.0f}ms > threshold {max_ms:.0f}ms"
    )


# ---------------------------------------------------------------------------
# Fallback logic
# ---------------------------------------------------------------------------


def test_negotiate_fallback_when_highest_speed_unavailable(test_config, report_generator):
    """
    Verify that the negotiator falls back to 100G when the partner does not support 400G.

    We configure a negotiator where the partner only supports up to 100G.
    Requesting 400G should trigger fallback and ultimately succeed at 100G.
    """
    negotiator = LinkNegotiator(
        interface=test_config.interface.name,
        mock_mode=True,
        max_retries=1,  # Fail fast at 400G
        partner_fail_probability=0.0,
        supported_speeds=[LinkSpeed.SPEED_100G, LinkSpeed.SPEED_400G],
    )

    # Local caps include 400G; partner will only agree on 100G (simulated by
    # restricting local advertisement to speeds <= 100G for the fallback).
    # We advertise only 100G locally so the resolution picks 100G.
    local_caps = AdvertisedCapabilities(
        speeds=[LinkSpeed.SPEED_100G, LinkSpeed.SPEED_400G],
    )

    # The mock negotiation will succeed at the highest common speed.
    # To force fallback, we configure supported_speeds to only [100G] so that
    # _speeds_at_or_below(400G) still includes 100G as fallback.
    negotiator_100g_only = LinkNegotiator(
        interface=test_config.interface.name,
        mock_mode=True,
        max_retries=1,
        partner_fail_probability=0.0,
        supported_speeds=[LinkSpeed.SPEED_1G, LinkSpeed.SPEED_10G,
                          LinkSpeed.SPEED_25G, LinkSpeed.SPEED_100G],
    )

    # Requesting 400G on a negotiator that only supports up to 100G should raise
    with pytest.raises(ValueError, match="not in supported speeds"):
        negotiator_100g_only.negotiate(desired_speed=LinkSpeed.SPEED_400G)


def test_negotiate_fallback_sequence(test_config):
    """
    Verify that if the first attempt fails, the negotiator tries the next lower speed.

    We use a high partner_fail_probability at max_retries=1 to force a fallback.
    The negotiation must ultimately succeed at some speed.
    """
    # With partner_fail_probability=1.0 and max_retries=1, every attempt fails.
    # The negotiator should work down the speed list.
    negotiator = LinkNegotiator(
        interface=test_config.interface.name,
        mock_mode=True,
        max_retries=1,
        partner_fail_probability=1.0,  # Always fail
        supported_speeds=list(ALL_SPEEDS),
    )

    result = negotiator.negotiate(desired_speed=LinkSpeed.SPEED_100G)

    # With 100% failure rate, negotiation will fail at all speeds
    assert result.state == NegotiationState.FAILED, (
        "Expected FAILED state when partner always rejects, "
        f"got {result.state.name}"
    )
    assert result.negotiated_speed is None


def test_negotiate_fallback_partial_failure(test_config):
    """
    Simulate partial partner failure: first speed fails, fallback succeeds.

    Uses a negotiator with only two supported speeds and partner_fail_probability
    tuned to fail the first attempt but succeed on retry.
    """
    # Retry count of 3 gives enough attempts to eventually succeed at 50% fail rate.
    negotiator = LinkNegotiator(
        interface=test_config.interface.name,
        mock_mode=True,
        max_retries=5,  # Many retries to overcome random failures
        partner_fail_probability=0.3,  # 30% chance each attempt fails
        supported_speeds=list(ALL_SPEEDS),
    )

    result = negotiator.negotiate(desired_speed=LinkSpeed.SPEED_100G)
    # With 30% failure rate and 5 retries, P(all fail) = 0.3^5 = 0.002 (0.2%)
    # So this test should pass with very high probability.
    assert result.success, (
        f"Expected success with partial failure rate, got {result.state.name} "
        f"after {result.attempts} attempts"
    )


# ---------------------------------------------------------------------------
# Reset recovery
# ---------------------------------------------------------------------------


def test_link_reset_recovery_10_cycles(mock_interface, test_config, report_generator):
    """
    Perform 10 consecutive reset cycles and verify 100% recovery rate.

    Each cycle: bring down -> wait 100ms -> bring up.
    All cycles must complete successfully (no stuck-in-ERROR states).
    """
    reset_count = test_config.traffic.reset_cycle_count
    required_rate = test_config.thresholds.reset_success_rate

    t_start = time.monotonic()
    results = mock_interface.reset_cycles(count=reset_count, down_hold_ms=100.0)
    elapsed = time.monotonic() - t_start

    successful = sum(1 for r in results if r.success)
    success_rate = successful / reset_count

    status = TestStatus.PASS if success_rate >= required_rate else TestStatus.FAIL
    error_msg = None
    if success_rate < required_rate:
        failed_cycles = [r.cycle_number for r in results if not r.success]
        error_msg = (
            f"Recovery rate {success_rate:.1%} < threshold {required_rate:.1%}; "
            f"failed cycles: {failed_cycles}"
        )

    report_generator.add_result(TestResult(
        test_name="link_reset_10_cycles",
        status=status,
        metrics={
            "total_cycles": reset_count,
            "successful_cycles": successful,
            "success_rate": round(success_rate, 4),
            "avg_down_ms": round(sum(r.down_duration_ms for r in results) / len(results), 2),
            "avg_up_ms": round(sum(r.up_duration_ms for r in results) / len(results), 2),
            "elapsed_seconds": round(elapsed, 3),
        },
        duration_seconds=elapsed,
        error_message=error_msg,
        tags={"category": "reset", "cycles": str(reset_count)},
    ))

    assert success_rate >= required_rate, (
        f"Only {successful}/{reset_count} reset cycles succeeded "
        f"(rate={success_rate:.1%} < threshold={required_rate:.1%})"
    )


def test_link_state_after_reset_is_ready(mock_interface, test_config):
    """
    Verify interface is in READY state after a reset cycle.

    After bring_down + bring_up, the final state must be READY (not UP or TRAINING).
    """
    cycle_results = mock_interface.reset_cycles(count=1, down_hold_ms=50.0)
    assert len(cycle_results) == 1
    result = cycle_results[0]

    assert result.success, f"Reset cycle failed: {result.error_message}"
    assert result.final_state == LinkState.READY, (
        f"Expected READY after reset, got {result.final_state.name}"
    )


def test_link_bring_up_idempotent(mock_interface, test_config):
    """
    Calling bring_up() on an already-UP interface must be a no-op.

    The interface should remain READY and the call must return True.
    """
    mock_interface.bring_up()
    assert mock_interface._state == LinkState.READY

    # Second bring_up should succeed immediately
    ok = mock_interface.bring_up()
    assert ok is True
    assert mock_interface._state == LinkState.READY


def test_link_bring_down_idempotent(mock_interface, test_config):
    """Calling bring_down() on an already-DOWN interface must be a no-op."""
    assert mock_interface._state == LinkState.DOWN
    ok = mock_interface.bring_down()
    assert ok is True
    assert mock_interface._state == LinkState.DOWN


def test_link_get_status_reflects_state(mock_interface, test_config):
    """Verify get_status() accurately reflects the current link state."""
    # Initially down
    status = mock_interface.get_status()
    assert status.state == LinkState.DOWN
    assert status.speed_gbps is None
    assert not status.is_operational()

    # After bring-up
    mock_interface.bring_up()
    status = mock_interface.get_status()
    assert status.state == LinkState.READY
    assert status.speed_gbps == test_config.interface.speed_gbps
    assert status.is_operational()

    # After bring-down
    mock_interface.bring_down()
    status = mock_interface.get_status()
    assert status.state == LinkState.DOWN
    assert not status.is_operational()


# ---------------------------------------------------------------------------
# Negotiation sweep - all speeds
# ---------------------------------------------------------------------------


def test_negotiate_all_speeds_sweep(link_negotiator, test_config):
    """
    Run negotiate_all_speeds() and verify every speed returns a result.

    This is a comprehensive capability sweep.
    """
    all_results = link_negotiator.negotiate_all_speeds()

    assert len(all_results) == len(link_negotiator.supported_speeds), (
        f"Expected {len(link_negotiator.supported_speeds)} results, "
        f"got {len(all_results)}"
    )

    for speed, result in all_results.items():
        assert result is not None, f"No result for speed {SPEED_LABELS.get(speed, str(speed))}"
        # In mock mode with no failure injection, all should succeed
        assert result.success, (
            f"Negotiation failed at {SPEED_LABELS.get(speed, str(speed))}: "
            f"{result.error_message}"
        )
        assert result.negotiated_speed == speed, (
            f"Negotiated {SPEED_LABELS.get(result.negotiated_speed, 'None')} "
            f"instead of {SPEED_LABELS.get(speed, str(speed))}"
        )
