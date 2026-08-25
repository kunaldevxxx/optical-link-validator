"""
RFC 2544-style frame loss rate tests across multiple load levels.

Tests frame loss at loads of 10%, 25%, 50%, 75%, 90%, and 100% of line rate.
Also performs a binary search to find the zero-loss throughput rate (the highest
load at which frame loss is below the configured threshold).
"""

import time

import pytest

from reporting.report_generator import TestResult, TestStatus

# Load levels to sweep (percentage of line rate)
LOAD_LEVELS = [10.0, 25.0, 50.0, 75.0, 90.0, 100.0]

# Standard frame size for the loss test
DEFAULT_FRAME_SIZE = 1518  # bytes (maximum standard Ethernet frame)


# ---------------------------------------------------------------------------
# Per-load-level tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("load_pct", LOAD_LEVELS, ids=[f"{l:.0f}pct" for l in LOAD_LEVELS])
def test_frame_loss_at_load_level(
    load_pct: float,
    traffic_generator,
    test_config,
    report_generator,
):
    """
    Measure frame loss at a given percentage of line rate.

    At all tested load levels, the loss rate must remain below the configured
    max_frame_loss_rate threshold (default 0.001%).
    """
    duration = test_config.traffic.throughput_duration_seconds
    max_loss = test_config.thresholds.max_frame_loss_rate
    frame_size = DEFAULT_FRAME_SIZE

    stream_id = traffic_generator.configure_stream(
        frame_size=frame_size,
        line_rate_percent=load_pct,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.clear_stats(stream_id)

    t_start = time.monotonic()
    traffic_generator.start_traffic(stream_id, duration_seconds=duration)
    traffic_generator.wait_for_completion(stream_id, timeout=duration + 5.0)
    elapsed = time.monotonic() - t_start

    stats = traffic_generator.get_stats(stream_id)
    loss_rate = stats.frame_loss_rate
    lost_frames = stats.frame_loss_count

    status = TestStatus.PASS if loss_rate <= max_loss else TestStatus.FAIL
    error_msg = None
    if loss_rate > max_loss:
        error_msg = (
            f"Loss rate {loss_rate:.6%} > threshold {max_loss:.6%} "
            f"({lost_frames} frames lost out of {stats.tx_frames})"
        )

    result = TestResult(
        test_name=f"frame_loss_at_{load_pct:.0f}pct_load",
        status=status,
        metrics={
            "load_pct": load_pct,
            "frame_size_bytes": frame_size,
            "tx_frames": stats.tx_frames,
            "rx_frames": stats.rx_frames,
            "lost_frames": lost_frames,
            "frame_loss_rate": round(loss_rate, 8),
            "throughput_gbps": round(stats.throughput_gbps, 4),
            "elapsed_seconds": round(elapsed, 3),
        },
        duration_seconds=elapsed,
        error_message=error_msg,
        tags={"category": "frame_loss", "load_pct": str(load_pct)},
    )
    report_generator.add_result(result)

    assert loss_rate <= max_loss, (
        f"Frame loss {loss_rate:.6%} at {load_pct:.0f}% load "
        f"({lost_frames}/{stats.tx_frames} frames) "
        f"exceeds threshold {max_loss:.6%}"
    )


@pytest.mark.parametrize("frame_size", [64, 512, 1518], ids=["64B", "512B", "1518B"])
def test_frame_loss_varies_by_frame_size(
    frame_size: int,
    traffic_generator,
    test_config,
):
    """
    Verify loss is consistently low across small, medium, and large frames at 100%.

    Smaller frames generate more packets/second, which typically stresses the
    switching fabric more heavily.
    """
    duration = test_config.traffic.throughput_duration_seconds
    max_loss = test_config.thresholds.max_frame_loss_rate

    stream_id = traffic_generator.configure_stream(
        frame_size=frame_size,
        line_rate_percent=100.0,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.clear_stats(stream_id)
    traffic_generator.start_traffic(stream_id, duration_seconds=duration)
    traffic_generator.wait_for_completion(stream_id, timeout=duration + 5.0)
    stats = traffic_generator.get_stats(stream_id)

    assert stats.tx_frames > 0, f"No frames transmitted for {frame_size}B test"
    assert stats.frame_loss_rate <= max_loss, (
        f"Frame loss {stats.frame_loss_rate:.6%} at {frame_size}B "
        f"exceeds threshold {max_loss:.6%}"
    )


def test_zero_loss_throughput_binary_search(
    traffic_generator,
    test_config,
):
    """
    RFC 2544 binary search for maximum zero-loss throughput.

    Performs a binary search over load levels to find the highest rate at
    which frame loss stays below the threshold.  The result must be >= 99%
    of line rate for a healthy link.
    """
    duration = max(test_config.traffic.throughput_duration_seconds / 2, 1.0)
    max_loss = test_config.thresholds.max_frame_loss_rate
    frame_size = DEFAULT_FRAME_SIZE

    low = 0.0
    high = 100.0
    best_zero_loss_pct = 0.0
    iterations = 0
    max_iterations = 8  # Binary search converges in log2(100/0.5) ≈ 8 steps

    while high - low > 0.5 and iterations < max_iterations:
        mid = (low + high) / 2.0
        iterations += 1

        stream_id = traffic_generator.configure_stream(
            frame_size=frame_size,
            line_rate_percent=mid,
            src_mac=test_config.interface.src_mac,
            dst_mac=test_config.interface.dst_mac,
        )
        traffic_generator.clear_stats(stream_id)
        traffic_generator.start_traffic(stream_id, duration_seconds=duration)
        traffic_generator.wait_for_completion(stream_id, timeout=duration + 3.0)
        stats = traffic_generator.get_stats(stream_id)

        if stats.frame_loss_rate <= max_loss:
            best_zero_loss_pct = mid
            low = mid
        else:
            high = mid

    # For a healthy 100G link in mock mode, zero-loss rate should be >= 99%
    assert best_zero_loss_pct >= 99.0, (
        f"Zero-loss throughput {best_zero_loss_pct:.1f}% < 99% "
        f"after {iterations} binary search iterations"
    )


def test_loss_recovery_after_burst(
    traffic_generator,
    test_config,
):
    """
    Verify the link recovers cleanly after a momentary traffic burst.

    Runs at 100% for a short burst, then drops to 50%, and verifies that
    the loss rate at the lower load is within threshold.
    """
    duration = max(test_config.traffic.throughput_duration_seconds / 3, 0.5)
    max_loss = test_config.thresholds.max_frame_loss_rate

    # Phase 1: 100% load burst
    s1 = traffic_generator.configure_stream(
        frame_size=512,
        line_rate_percent=100.0,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.start_traffic(s1, duration_seconds=duration)
    traffic_generator.wait_for_completion(s1, timeout=duration + 3.0)

    # Phase 2: 50% load - should have minimal loss
    s2 = traffic_generator.configure_stream(
        frame_size=512,
        line_rate_percent=50.0,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.clear_stats(s2)
    traffic_generator.start_traffic(s2, duration_seconds=duration)
    traffic_generator.wait_for_completion(s2, timeout=duration + 3.0)
    stats = traffic_generator.get_stats(s2)

    assert stats.frame_loss_rate <= max_loss, (
        f"Frame loss {stats.frame_loss_rate:.6%} at 50% load after burst "
        f"exceeds threshold {max_loss:.6%}"
    )
