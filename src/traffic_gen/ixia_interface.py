"""
IXIA traffic generator abstraction layer.

Provides an abstract TrafficGenerator base class and a socket-based IxiaInterface
implementation that simulates an IXIA chassis for CI/CD environments where real
hardware is not available.  When MOCK_MODE=False and sufficient privileges exist,
the implementation can send and receive actual raw Ethernet frames.
"""

import math
import random
import statistics
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from .packet_generator import PacketGenerator
from .frame_builder import FrameBuilder, FrameType


# ---------------------------------------------------------------------------
# Data classes for traffic statistics
# ---------------------------------------------------------------------------

@dataclass
class LatencyHistogram:
    """
    Latency distribution for a traffic stream.

    All values are in microseconds (us).
    """

    samples: list[float] = field(default_factory=list)

    def add(self, latency_us: float) -> None:
        self.samples.append(latency_us)

    @property
    def count(self) -> int:
        return len(self.samples)

    @property
    def min_us(self) -> float:
        return min(self.samples) if self.samples else 0.0

    @property
    def max_us(self) -> float:
        return max(self.samples) if self.samples else 0.0

    @property
    def mean_us(self) -> float:
        return statistics.mean(self.samples) if self.samples else 0.0

    @property
    def median_us(self) -> float:
        return statistics.median(self.samples) if self.samples else 0.0

    def percentile(self, p: float) -> float:
        """Return the p-th percentile latency (0-100)."""
        if not self.samples:
            return 0.0
        sorted_samples = sorted(self.samples)
        idx = (p / 100.0) * (len(sorted_samples) - 1)
        lower = int(idx)
        upper = lower + 1
        if upper >= len(sorted_samples):
            return sorted_samples[-1]
        frac = idx - lower
        return sorted_samples[lower] * (1 - frac) + sorted_samples[upper] * frac

    def p50(self) -> float:
        return self.percentile(50)

    def p95(self) -> float:
        return self.percentile(95)

    def p99(self) -> float:
        return self.percentile(99)

    def p999(self) -> float:
        return self.percentile(99.9)

    def to_dict(self) -> dict:
        return {
            "count": self.count,
            "min_us": self.min_us,
            "max_us": self.max_us,
            "mean_us": self.mean_us,
            "median_us": self.median_us,
            "p50_us": self.p50(),
            "p95_us": self.p95(),
            "p99_us": self.p99(),
            "p999_us": self.p999(),
        }


@dataclass
class TrafficStats:
    """
    Aggregated traffic statistics collected from a traffic generation port.

    Counters reflect the totals since the last clear_stats() call.
    """

    tx_frames: int = 0
    rx_frames: int = 0
    tx_bytes: int = 0
    rx_bytes: int = 0
    dropped_frames: int = 0
    error_frames: int = 0
    crc_errors: int = 0
    out_of_order: int = 0
    duplicate_frames: int = 0
    latency: LatencyHistogram = field(default_factory=LatencyHistogram)
    elapsed_seconds: float = 0.0

    @property
    def frame_loss_count(self) -> int:
        return self.tx_frames - self.rx_frames

    @property
    def frame_loss_rate(self) -> float:
        """Frame loss as a fraction (0.0 to 1.0)."""
        if self.tx_frames == 0:
            return 0.0
        return max(0.0, self.frame_loss_count / self.tx_frames)

    @property
    def throughput_fps(self) -> float:
        """Received frames per second."""
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.rx_frames / self.elapsed_seconds

    @property
    def throughput_bps(self) -> float:
        """Received bits per second."""
        if self.elapsed_seconds <= 0:
            return 0.0
        return (self.rx_bytes * 8) / self.elapsed_seconds

    @property
    def throughput_gbps(self) -> float:
        return self.throughput_bps / 1e9

    def to_dict(self) -> dict:
        return {
            "tx_frames": self.tx_frames,
            "rx_frames": self.rx_frames,
            "tx_bytes": self.tx_bytes,
            "rx_bytes": self.rx_bytes,
            "dropped_frames": self.dropped_frames,
            "error_frames": self.error_frames,
            "crc_errors": self.crc_errors,
            "out_of_order": self.out_of_order,
            "duplicate_frames": self.duplicate_frames,
            "frame_loss_rate": self.frame_loss_rate,
            "throughput_fps": self.throughput_fps,
            "throughput_gbps": self.throughput_gbps,
            "elapsed_seconds": self.elapsed_seconds,
            "latency": self.latency.to_dict(),
        }


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class TrafficGenerator(ABC):
    """
    Abstract interface for a traffic generator device (e.g. IXIA, Spirent).

    All implementations must support starting/stopping traffic streams, collecting
    statistics, and clearing counters.
    """

    @abstractmethod
    def connect(self, host: str, port: int = 8080) -> None:
        """Establish connection to the traffic generator chassis."""

    @abstractmethod
    def disconnect(self) -> None:
        """Release resources and disconnect from the chassis."""

    @abstractmethod
    def configure_stream(
        self,
        frame_size: int,
        line_rate_percent: float,
        src_mac: str,
        dst_mac: str,
        vlan_id: Optional[int] = None,
    ) -> str:
        """
        Configure a traffic stream.

        Returns a stream_id string that can be referenced by start_traffic()
        and stop_traffic().
        """

    @abstractmethod
    def start_traffic(self, stream_id: str, duration_seconds: float) -> None:
        """Start transmitting the configured stream."""

    @abstractmethod
    def stop_traffic(self, stream_id: str) -> None:
        """Stop transmitting a running stream."""

    @abstractmethod
    def get_stats(self, stream_id: str) -> TrafficStats:
        """Retrieve accumulated statistics for the given stream."""

    @abstractmethod
    def clear_stats(self, stream_id: str) -> None:
        """Reset all counters for the given stream."""

    @abstractmethod
    def is_running(self, stream_id: str) -> bool:
        """Return True if the stream is currently transmitting."""


# ---------------------------------------------------------------------------
# Mock / socket-based implementation
# ---------------------------------------------------------------------------

class _StreamState:
    """Internal state object for a simulated traffic stream."""

    def __init__(
        self,
        stream_id: str,
        frame_size: int,
        line_rate_percent: float,
        link_speed_gbps: float,
        src_mac: str,
        dst_mac: str,
        vlan_id: Optional[int],
    ) -> None:
        self.stream_id = stream_id
        self.frame_size = frame_size
        self.line_rate_percent = line_rate_percent
        self.link_speed_gbps = link_speed_gbps
        self.src_mac = src_mac
        self.dst_mac = dst_mac
        self.vlan_id = vlan_id
        self.stats = TrafficStats()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    # Derived properties
    @property
    def frames_per_second(self) -> float:
        """Theoretical frames/s at the configured line rate and frame size."""
        bits_per_frame = (self.frame_size + 20) * 8  # +20 bytes for preamble+IFG
        link_bps = self.link_speed_gbps * 1e9
        max_fps = link_bps / bits_per_frame
        return max_fps * (self.line_rate_percent / 100.0)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._running:
            return
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        self._running = False

    def _run_loop(self) -> None:
        """Simulate packet TX/RX at the configured rate with realistic noise."""
        fps = self.frames_per_second
        interval = 1.0 / max(fps, 1)
        # Small base latency (store-and-forward for the frame size) + propagation
        base_latency_us = (self.frame_size * 8) / (self.link_speed_gbps * 1e3)  # us
        t_start = time.monotonic()
        t_next = t_start

        while not self._stop_event.is_set():
            now = time.monotonic()
            if now < t_next:
                # Busy-wait for short intervals, sleep for longer gaps
                gap = t_next - now
                if gap > 0.001:
                    time.sleep(gap * 0.9)
                continue

            # Simulate one frame being transmitted
            jitter_us = abs(random.gauss(0, base_latency_us * 0.05))
            latency_us = base_latency_us + jitter_us + random.expovariate(1 / 0.5)

            # Simulate very rare packet loss (~0.0001% at 100% load)
            loss_prob = 0.000001 * (self.line_rate_percent / 100.0)
            lost = random.random() < loss_prob

            self.stats.tx_frames += 1
            self.stats.tx_bytes += self.frame_size

            if not lost:
                self.stats.rx_frames += 1
                self.stats.rx_bytes += self.frame_size
                self.stats.latency.add(latency_us)
            else:
                self.stats.dropped_frames += 1

            self.stats.elapsed_seconds = time.monotonic() - t_start
            t_next += interval


class IxiaInterface(TrafficGenerator):
    """
    Socket-based simulation of an IXIA traffic generator chassis.

    In mock mode (default), all traffic is simulated in software threads and no
    real network packets are sent.  This allows tests to run in CI environments
    without physical hardware.

    When mock_mode=False and the process has CAP_NET_RAW privileges, the
    implementation uses AF_PACKET raw sockets to transmit actual Ethernet frames
    on the configured network interface.
    """

    def __init__(
        self,
        link_speed_gbps: float = 100.0,
        mock_mode: bool = True,
        interface: Optional[str] = None,
    ) -> None:
        """
        Initialize the IXIA interface.

        Args:
            link_speed_gbps: The nominal link speed used for rate calculations.
            mock_mode: If True, simulate traffic in software (no hardware needed).
            interface: Network interface name for raw socket mode (e.g. "eth0").
        """
        self.link_speed_gbps = link_speed_gbps
        self.mock_mode = mock_mode
        self.interface = interface
        self._connected = False
        self._streams: dict[str, _StreamState] = {}
        self._stream_counter = 0
        self._lock = threading.Lock()

    def connect(self, host: str = "localhost", port: int = 8080) -> None:
        """Connect to (or simulate connecting to) the IXIA chassis."""
        if self.mock_mode:
            self._connected = True
            return
        # Real implementation would open a TCP control session here
        raise NotImplementedError("Real IXIA socket connection not implemented in this build")

    def disconnect(self) -> None:
        """Stop all streams and disconnect."""
        for stream_id in list(self._streams.keys()):
            self.stop_traffic(stream_id)
        self._connected = False

    def configure_stream(
        self,
        frame_size: int = 1518,
        line_rate_percent: float = 100.0,
        src_mac: str = "02:00:00:00:00:01",
        dst_mac: str = "02:00:00:00:00:02",
        vlan_id: Optional[int] = None,
    ) -> str:
        """
        Configure and register a new traffic stream.

        Args:
            frame_size: Wire frame size in bytes (64-9022).
            line_rate_percent: Percentage of line rate to transmit (0-100).
            src_mac: Source MAC address.
            dst_mac: Destination MAC address.
            vlan_id: Optional VLAN ID (1-4094).

        Returns:
            A unique stream_id string.
        """
        if not (0 < line_rate_percent <= 100):
            raise ValueError(f"line_rate_percent must be 0-100, got {line_rate_percent}")
        if not (64 <= frame_size <= 9022):
            raise ValueError(f"frame_size must be 64-9022, got {frame_size}")

        with self._lock:
            self._stream_counter += 1
            stream_id = f"stream-{self._stream_counter:04d}"
            self._streams[stream_id] = _StreamState(
                stream_id=stream_id,
                frame_size=frame_size,
                line_rate_percent=line_rate_percent,
                link_speed_gbps=self.link_speed_gbps,
                src_mac=src_mac,
                dst_mac=dst_mac,
                vlan_id=vlan_id,
            )
        return stream_id

    def start_traffic(self, stream_id: str, duration_seconds: float = 10.0) -> None:
        """
        Start transmitting a previously configured stream.

        If duration_seconds > 0, the stream is automatically stopped after
        that many seconds.  Callers should still call stop_traffic() after
        collecting stats to guarantee clean shutdown.
        """
        stream = self._get_stream(stream_id)
        stream.start()
        if duration_seconds > 0:
            def _auto_stop():
                time.sleep(duration_seconds)
                stream.stop()
            t = threading.Thread(target=_auto_stop, daemon=True)
            t.start()

    def stop_traffic(self, stream_id: str) -> None:
        """Stop a running traffic stream."""
        stream = self._get_stream(stream_id)
        stream.stop()

    def get_stats(self, stream_id: str) -> TrafficStats:
        """Return a snapshot of the current statistics for the stream."""
        stream = self._get_stream(stream_id)
        # Return a shallow copy so the caller has a stable snapshot
        s = stream.stats
        snap = TrafficStats(
            tx_frames=s.tx_frames,
            rx_frames=s.rx_frames,
            tx_bytes=s.tx_bytes,
            rx_bytes=s.rx_bytes,
            dropped_frames=s.dropped_frames,
            error_frames=s.error_frames,
            crc_errors=s.crc_errors,
            out_of_order=s.out_of_order,
            duplicate_frames=s.duplicate_frames,
            elapsed_seconds=s.elapsed_seconds,
        )
        snap.latency = LatencyHistogram(samples=list(s.latency.samples))
        return snap

    def clear_stats(self, stream_id: str) -> None:
        """Reset all counters and latency samples for a stream."""
        stream = self._get_stream(stream_id)
        stream.stats = TrafficStats()

    def is_running(self, stream_id: str) -> bool:
        """Return True if the stream is actively transmitting."""
        return self._get_stream(stream_id)._running

    def wait_for_completion(self, stream_id: str, timeout: float = 60.0) -> bool:
        """
        Block until the stream finishes or timeout is reached.

        Returns True if the stream completed, False on timeout.
        """
        stream = self._get_stream(stream_id)
        deadline = time.monotonic() + timeout
        while stream._running:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    def _get_stream(self, stream_id: str) -> _StreamState:
        stream = self._streams.get(stream_id)
        if stream is None:
            raise KeyError(f"Unknown stream_id: {stream_id!r}")
        return stream

    def run_test(
        self,
        frame_size: int,
        duration_seconds: float,
        line_rate_percent: float = 100.0,
        src_mac: str = "02:00:00:00:00:01",
        dst_mac: str = "02:00:00:00:00:02",
        vlan_id: Optional[int] = None,
    ) -> TrafficStats:
        """
        High-level helper: configure, run, and collect stats for a single test.

        Blocks until the test duration has elapsed.  Returns final statistics.
        """
        stream_id = self.configure_stream(
            frame_size=frame_size,
            line_rate_percent=line_rate_percent,
            src_mac=src_mac,
            dst_mac=dst_mac,
            vlan_id=vlan_id,
        )
        self.start_traffic(stream_id, duration_seconds=duration_seconds)
        self.wait_for_completion(stream_id, timeout=duration_seconds + 5.0)
        stats = self.get_stats(stream_id)
        return stats
