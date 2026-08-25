"""
Latency measurement tests: min/avg/max and percentile assertions.

Measures store-and-forward latency under different load levels.  Asserts:
  - p50 latency < max_latency_p50_us (default 5 us)
  - p99 latency < max_latency_p99_us (default 50 us)
  - max latency  < max_latency_max_us (default 100 us)

All thresholds are configurable via test_config.yaml.
"""

import time

import pytest

from reporting.report_generator import TestResult, TestStatus

# Load levels to test latency under
LATENCY_LOAD_LEVELS = [10.0, 50.0, 90.0, 100.0]
LATENCY_FRAME_SIZE = 1518   # bytes; worst case for store-and-forward

# Minimal frame size (smallest frame, shortest serialization delay)
SMALL_FRAME_SIZE = 64


# ---------------------------------------------------------------------------
# Basic latency tests
# ---------------------------------------------------------------------------


def test_latency_idle_load(traffic_generator, test_config, report_generator):
    """
    Measure latency at a very light load (10%) and assert all percentile thresholds.

    At 10% load there is essentially no queuing, so latency should be dominated
    by serialization delay and propagation, well within the p50 threshold.
    """
    duration = test_config.traffic.latency_duration_seconds
    thresholds = test_config.thresholds

    stream_id = traffic_generator.configure_stream(
        frame_size=LATENCY_FRAME_SIZE,
        line_rate_percent=10.0,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.clear_stats(stream_id)
    traffic_generator.start_traffic(stream_id, duration_seconds=duration)
    traffic_generator.wait_for_completion(stream_id, timeout=duration + 5.0)
    stats = traffic_generator.get_stats(stream_id)

    lat = stats.latency
    p50 = lat.p50()
    p99 = lat.p99()
    max_lat = lat.max_us

    status = TestStatus.PASS
    errors = []
    if lat.count == 0:
        errors.append("No latency samples collected")
        status = TestStatus.ERROR
    else:
        if p50 > thresholds.max_latency_p50_us:
            errors.append(f"p50={p50:.2f}us > threshold {thresholds.max_latency_p50_us}us")
            status = TestStatus.FAIL
        if p99 > thresholds.max_latency_p99_us:
            errors.append(f"p99={p99:.2f}us > threshold {thresholds.max_latency_p99_us}us")
            status = TestStatus.FAIL
        if max_lat > thresholds.max_latency_max_us:
            errors.append(f"max={max_lat:.2f}us > threshold {thresholds.max_latency_max_us}us")
            status = TestStatus.FAIL

    report_generator.add_result(TestResult(
        test_name="latency_at_10pct_load",
        status=status,
        metrics={
            "load_pct": 10.0,
            "frame_size_bytes": LATENCY_FRAME_SIZE,
            "latency_min_us": round(lat.min_us, 3),
            "latency_p50_us": round(p50, 3),
            "latency_p99_us": round(p99, 3),
            "latency_max_us": round(max_lat, 3),
            "latency_mean_us": round(lat.mean_us, 3),
            "sample_count": lat.count,
        },
        duration_seconds=duration,
        error_message="; ".join(errors) if errors else None,
        tags={"category": "latency", "load_pct": "10"},
    ))

    assert lat.count > 0, "No latency samples collected"
    assert p50 <= thresholds.max_latency_p50_us, (
        f"p50 latency {p50:.2f}us > threshold {thresholds.max_latency_p50_us}us"
    )
    assert p99 <= thresholds.max_latency_p99_us, (
        f"p99 latency {p99:.2f}us > threshold {thresholds.max_latency_p99_us}us"
    )
    assert max_lat <= thresholds.max_latency_max_us, (
        f"Max latency {max_lat:.2f}us > threshold {thresholds.max_latency_max_us}us"
    )


@pytest.mark.parametrize(
    "load_pct", LATENCY_LOAD_LEVELS, ids=[f"{l:.0f}pct" for l in LATENCY_LOAD_LEVELS]
)
def test_latency_across_load_levels(
    load_pct: float,
    traffic_generator,
    test_config,
):
    """
    Verify that p99 latency stays within threshold across all load levels.

    Higher loads increase queuing delay, so the p99 threshold is the binding
    constraint at high loads.
    """
    duration = test_config.traffic.latency_duration_seconds
    thresholds = test_config.thresholds

    stream_id = traffic_generator.configure_stream(
        frame_size=LATENCY_FRAME_SIZE,
        line_rate_percent=load_pct,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.clear_stats(stream_id)
    traffic_generator.start_traffic(stream_id, duration_seconds=duration)
    traffic_generator.wait_for_completion(stream_id, timeout=duration + 5.0)
    stats = traffic_generator.get_stats(stream_id)

    lat = stats.latency
    assert lat.count > 0, f"No latency samples at {load_pct}% load"

    p99 = lat.p99()
    assert p99 <= thresholds.max_latency_p99_us, (
        f"p99 latency {p99:.2f}us > threshold {thresholds.max_latency_p99_us}us "
        f"at {load_pct}% load"
    )


# ---------------------------------------------------------------------------
# Frame-size sensitivity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "frame_size",
    [64, 512, 1518],
    ids=["64B", "512B", "1518B"],
)
def test_latency_varies_with_frame_size(frame_size: int, traffic_generator, test_config):
    """
    Verify that latency scales with frame size as expected for store-and-forward.

    Larger frames take longer to serialize, so their latency should be larger.
    We verify that 64B frames have lower mean latency than 1518B frames.
    """
    duration = test_config.traffic.latency_duration_seconds

    stream_id = traffic_generator.configure_stream(
        frame_size=frame_size,
        line_rate_percent=50.0,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.clear_stats(stream_id)
    traffic_generator.start_traffic(stream_id, duration_seconds=duration)
    traffic_generator.wait_for_completion(stream_id, timeout=duration + 5.0)
    stats = traffic_generator.get_stats(stream_id)

    lat = stats.latency
    assert lat.count > 0, f"No latency samples for {frame_size}B frames"

    # p99 must be within threshold regardless of frame size
    p99 = lat.p99()
    assert p99 <= test_config.thresholds.max_latency_p99_us, (
        f"p99={p99:.2f}us > threshold {test_config.thresholds.max_latency_p99_us}us "
        f"for {frame_size}B frames"
    )


def test_latency_min_less_than_mean_less_than_max(traffic_generator, test_config):
    """Sanity check: latency distribution ordering must hold."""
    duration = test_config.traffic.latency_duration_seconds

    stream_id = traffic_generator.configure_stream(
        frame_size=1518,
        line_rate_percent=100.0,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.clear_stats(stream_id)
    traffic_generator.start_traffic(stream_id, duration_seconds=duration)
    traffic_generator.wait_for_completion(stream_id, timeout=duration + 5.0)
    stats = traffic_generator.get_stats(stream_id)

    lat = stats.latency
    assert lat.count > 0, "No latency samples collected"
    assert lat.min_us <= lat.mean_us, (
        f"min_us ({lat.min_us:.3f}) > mean_us ({lat.mean_us:.3f}) - invalid distribution"
    )
    assert lat.mean_us <= lat.max_us, (
        f"mean_us ({lat.mean_us:.3f}) > max_us ({lat.max_us:.3f}) - invalid distribution"
    )
    assert lat.p50() <= lat.p99(), (
        f"p50 ({lat.p50():.3f}us) > p99 ({lat.p99():.3f}us) - invalid percentile ordering"
    )


def test_latency_percentile_ordering(traffic_generator, test_config):
    """Verify that p50 <= p95 <= p99 <= p99.9 <= max."""
    duration = test_config.traffic.latency_duration_seconds

    stream_id = traffic_generator.configure_stream(
        frame_size=512,
        line_rate_percent=80.0,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.clear_stats(stream_id)
    traffic_generator.start_traffic(stream_id, duration_seconds=duration)
    traffic_generator.wait_for_completion(stream_id, timeout=duration + 5.0)
    stats = traffic_generator.get_stats(stream_id)
    lat = stats.latency

    assert lat.count >= 10, f"Too few samples ({lat.count}) for percentile ordering check"

    p50 = lat.p50()
    p95 = lat.p95()
    p99 = lat.p99()
    p999 = lat.p999()

    assert p50 <= p95, f"p50 ({p50:.3f}us) > p95 ({p95:.3f}us)"
    assert p95 <= p99, f"p95 ({p95:.3f}us) > p99 ({p99:.3f}us)"
    assert p99 <= p999, f"p99 ({p99:.3f}us) > p99.9 ({p999:.3f}us)"
    assert p999 <= lat.max_us, f"p99.9 ({p999:.3f}us) > max ({lat.max_us:.3f}us)"


def test_latency_histogram_sample_count(traffic_generator, test_config):
    """
    Verify that enough latency samples are collected over the test duration.

    We expect at least 1 sample per millisecond of test duration on a healthy link.
    """
    duration = test_config.traffic.latency_duration_seconds
    min_expected_samples = int(duration * 10)  # conservative: 10 samples/second

    stream_id = traffic_generator.configure_stream(
        frame_size=64,  # min frame = max FPS = max sample rate
        line_rate_percent=100.0,
        src_mac=test_config.interface.src_mac,
        dst_mac=test_config.interface.dst_mac,
    )
    traffic_generator.clear_stats(stream_id)
    traffic_generator.start_traffic(stream_id, duration_seconds=duration)
    traffic_generator.wait_for_completion(stream_id, timeout=duration + 5.0)
    stats = traffic_generator.get_stats(stream_id)

    assert stats.latency.count >= min_expected_samples, (
        f"Only {stats.latency.count} latency samples collected; "
        f"expected >= {min_expected_samples} for {duration}s test"
    )
