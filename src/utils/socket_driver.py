"""
Raw socket driver for packet injection and capture.

Provides low-level Ethernet frame transmission and capture using AF_PACKET raw
sockets (Linux-only).  Includes a full mock mode for CI environments or platforms
where raw socket privileges are not available.
"""

import logging
import os
import queue
import random
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Ethernet frame limits
ETH_MIN_FRAME = 64
ETH_MAX_FRAME = 9022

# Mock mode capture delay simulation (seconds)
_MOCK_PROPAGATION_US = 5.0


@dataclass
class InterfaceStats:
    """Counters from a network interface."""

    rx_packets: int = 0
    tx_packets: int = 0
    rx_bytes: int = 0
    tx_bytes: int = 0
    rx_errors: int = 0
    tx_errors: int = 0
    rx_dropped: int = 0
    tx_dropped: int = 0
    rx_overruns: int = 0
    tx_overruns: int = 0

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class CapturedFrame:
    """A raw Ethernet frame received from the wire or from the mock loopback."""

    data: bytes                            # Raw frame bytes (including headers)
    timestamp: float                       # Capture timestamp (monotonic clock)
    interface: str
    length: int = field(init=False)

    def __post_init__(self) -> None:
        self.length = len(self.data)

    @property
    def dst_mac(self) -> str:
        if len(self.data) < 6:
            return "??:??:??:??:??:??"
        return ":".join(f"{b:02x}" for b in self.data[:6])

    @property
    def src_mac(self) -> str:
        if len(self.data) < 12:
            return "??:??:??:??:??:??"
        return ":".join(f"{b:02x}" for b in self.data[6:12])

    @property
    def ether_type(self) -> int:
        if len(self.data) < 14:
            return 0
        return struct.unpack_from("!H", self.data, 12)[0]

    @property
    def payload(self) -> bytes:
        return self.data[14:] if len(self.data) > 14 else b""


class SocketDriver:
    """
    Raw socket driver for Ethernet frame injection and capture.

    In mock mode, sent frames are placed in a loopback queue and can be
    retrieved by capture_frames().  This allows full round-trip testing of
    the frame generation and parsing logic without physical hardware.

    In live mode (requires Linux and CAP_NET_RAW), frames are transmitted and
    captured on the real interface using AF_PACKET / SOCK_RAW sockets.

    Example (mock mode)::

        driver = SocketDriver("eth0", mock_mode=True)
        driver.open()
        raw = bytes(64)  # minimal frame
        driver.send_frame(raw)
        captured = driver.capture_frames(timeout=1.0, max_frames=10)
        driver.close()
    """

    def __init__(
        self,
        interface: str,
        mock_mode: bool = True,
        buffer_size: int = 65536,
        promiscuous: bool = True,
    ) -> None:
        """
        Initialize the socket driver.

        Args:
            interface: Network interface name (e.g. "eth0").
            mock_mode: If True, use in-memory loopback instead of a real socket.
            buffer_size: Receive buffer size in bytes.
            promiscuous: Enable promiscuous mode (live mode only).
        """
        self.interface = interface
        self.mock_mode = mock_mode
        self.buffer_size = buffer_size
        self.promiscuous = promiscuous

        self._socket = None
        self._mock_queue: queue.Queue[CapturedFrame] = queue.Queue()
        self._stats = InterfaceStats()
        self._open = False
        self._capture_thread: Optional[threading.Thread] = None
        self._capture_stop = threading.Event()
        self._captured_frames: list[CapturedFrame] = []
        self._capture_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open the socket / initialize mock mode."""
        if self._open:
            return
        if self.mock_mode:
            logger.info("SocketDriver: mock mode on %s", self.interface)
            self._open = True
        else:
            self._open_live_socket()

    def close(self) -> None:
        """Close the socket and release resources."""
        self.stop_capture()
        if self._socket is not None:
            try:
                self._socket.close()
            except OSError:
                pass
            self._socket = None
        self._open = False

    def __enter__(self) -> "SocketDriver":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Transmission
    # ------------------------------------------------------------------

    def send_frame(self, raw_frame: bytes) -> int:
        """
        Transmit a raw Ethernet frame.

        Args:
            raw_frame: The complete raw frame bytes, including Ethernet header.

        Returns:
            Number of bytes sent.

        Raises:
            RuntimeError: If the driver is not open.
            ValueError: If the frame is outside valid size bounds.
        """
        if not self._open:
            raise RuntimeError("SocketDriver is not open; call open() first")
        if len(raw_frame) < ETH_MIN_FRAME:
            raise ValueError(
                f"Frame too short: {len(raw_frame)}B < {ETH_MIN_FRAME}B minimum"
            )
        if len(raw_frame) > ETH_MAX_FRAME:
            raise ValueError(
                f"Frame too long: {len(raw_frame)}B > {ETH_MAX_FRAME}B maximum"
            )

        if self.mock_mode:
            return self._mock_send(raw_frame)
        return self._live_send(raw_frame)

    def send_burst(self, frames: list[bytes], inter_frame_gap_us: float = 0.0) -> int:
        """
        Transmit a burst of raw frames.

        Args:
            frames: List of raw frame byte sequences.
            inter_frame_gap_us: Gap between frames in microseconds.

        Returns:
            Total number of bytes sent.
        """
        total = 0
        for i, frame in enumerate(frames):
            total += self.send_frame(frame)
            if inter_frame_gap_us > 0 and i < len(frames) - 1:
                time.sleep(inter_frame_gap_us / 1_000_000)
        return total

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    def capture_frames(
        self,
        timeout: float = 1.0,
        max_frames: Optional[int] = None,
    ) -> list[CapturedFrame]:
        """
        Capture frames from the interface for up to `timeout` seconds.

        In mock mode, returns frames that were previously sent via send_frame().
        In live mode, reads from the raw socket.

        Args:
            timeout: Maximum time to wait for frames (seconds).
            max_frames: Stop after this many frames (None = no limit).

        Returns:
            List of CapturedFrame objects.
        """
        if not self._open:
            raise RuntimeError("SocketDriver is not open")

        if self.mock_mode:
            return self._mock_capture(timeout, max_frames)
        return self._live_capture(timeout, max_frames)

    def start_capture(self) -> None:
        """
        Start a background capture thread.

        Captured frames accumulate and can be retrieved with
        get_captured_frames().
        """
        if self._capture_thread and self._capture_thread.is_alive():
            return
        self._capture_stop.clear()
        with self._capture_lock:
            self._captured_frames.clear()
        self._capture_thread = threading.Thread(
            target=self._background_capture_loop, daemon=True
        )
        self._capture_thread.start()
        logger.debug("Background capture started on %s", self.interface)

    def stop_capture(self) -> None:
        """Stop the background capture thread."""
        self._capture_stop.set()
        if self._capture_thread:
            self._capture_thread.join(timeout=2.0)
            self._capture_thread = None

    def get_captured_frames(self) -> list[CapturedFrame]:
        """Return all frames captured since start_capture() was called."""
        with self._capture_lock:
            return list(self._captured_frames)

    def clear_captured_frames(self) -> None:
        """Discard all captured frames."""
        with self._capture_lock:
            self._captured_frames.clear()

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_interface_stats(self) -> InterfaceStats:
        """
        Return interface-level statistics.

        In live mode, reads from /sys/class/net/<iface>/statistics.
        In mock mode, returns tracked counters.
        """
        if not self.mock_mode:
            self._refresh_live_stats()
        return InterfaceStats(
            rx_packets=self._stats.rx_packets,
            tx_packets=self._stats.tx_packets,
            rx_bytes=self._stats.rx_bytes,
            tx_bytes=self._stats.tx_bytes,
            rx_errors=self._stats.rx_errors,
            tx_errors=self._stats.tx_errors,
            rx_dropped=self._stats.rx_dropped,
            tx_dropped=self._stats.tx_dropped,
        )

    def clear_stats(self) -> None:
        """Reset all tracked counters."""
        self._stats = InterfaceStats()

    # ------------------------------------------------------------------
    # Mock implementations
    # ------------------------------------------------------------------

    def _mock_send(self, raw_frame: bytes) -> int:
        """Put the frame into the loopback queue and update counters."""
        # Simulate propagation delay
        delay = _MOCK_PROPAGATION_US / 1_000_000
        captured = CapturedFrame(
            data=raw_frame,
            timestamp=time.monotonic() + delay,
            interface=self.interface,
        )
        self._mock_queue.put(captured)
        self._stats.tx_packets += 1
        self._stats.tx_bytes += len(raw_frame)
        return len(raw_frame)

    def _mock_capture(
        self,
        timeout: float,
        max_frames: Optional[int],
    ) -> list[CapturedFrame]:
        """Drain the mock loopback queue within the timeout window."""
        frames: list[CapturedFrame] = []
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                frame = self._mock_queue.get(timeout=min(remaining, 0.05))
                frames.append(frame)
                self._stats.rx_packets += 1
                self._stats.rx_bytes += len(frame.data)
                if max_frames is not None and len(frames) >= max_frames:
                    break
            except queue.Empty:
                continue

        return frames

    def _background_capture_loop(self) -> None:
        """Background thread: continuously drain the mock queue."""
        while not self._capture_stop.is_set():
            try:
                frame = self._mock_queue.get(timeout=0.05)
                with self._capture_lock:
                    self._captured_frames.append(frame)
                self._stats.rx_packets += 1
                self._stats.rx_bytes += len(frame.data)
            except queue.Empty:
                continue

    # ------------------------------------------------------------------
    # Live (AF_PACKET) implementations
    # ------------------------------------------------------------------

    def _open_live_socket(self) -> None:
        """Open an AF_PACKET raw socket on the configured interface."""
        import socket as _socket
        try:
            sock = _socket.socket(
                _socket.AF_PACKET,
                _socket.SOCK_RAW,
                _socket.htons(0x0003),  # ETH_P_ALL
            )
            sock.bind((self.interface, 0))
            sock.settimeout(0.1)
            if self.promiscuous:
                self._set_promisc(sock)
            self._socket = sock
            self._open = True
            logger.info("SocketDriver: live mode on %s (AF_PACKET)", self.interface)
        except PermissionError:
            raise PermissionError(
                f"CAP_NET_RAW required to open raw socket on {self.interface}. "
                "Run as root or set mock_mode=True."
            )
        except OSError as exc:
            raise OSError(f"Failed to open socket on {self.interface}: {exc}") from exc

    def _live_send(self, raw_frame: bytes) -> int:
        """Send a frame via the AF_PACKET socket."""
        sent = self._socket.send(raw_frame)
        self._stats.tx_packets += 1
        self._stats.tx_bytes += sent
        return sent

    def _live_capture(
        self,
        timeout: float,
        max_frames: Optional[int],
    ) -> list[CapturedFrame]:
        """Receive frames from the AF_PACKET socket."""
        frames: list[CapturedFrame] = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                data, _ = self._socket.recvfrom(self.buffer_size)
                frames.append(CapturedFrame(
                    data=data,
                    timestamp=time.monotonic(),
                    interface=self.interface,
                ))
                self._stats.rx_packets += 1
                self._stats.rx_bytes += len(data)
                if max_frames is not None and len(frames) >= max_frames:
                    break
            except OSError:
                continue
        return frames

    def _set_promisc(self, sock) -> None:
        """Enable promiscuous mode on the socket (Linux only)."""
        import socket as _socket
        import fcntl
        SIOCGIFFLAGS = 0x8913
        SIOCSIFFLAGS = 0x8914
        IFF_PROMISC = 0x100
        try:
            ifreq = struct.pack("16sh", self.interface.encode()[:15], 0)
            flags = struct.unpack("16sh", fcntl.ioctl(sock, SIOCGIFFLAGS, ifreq))[1]
            ifreq = struct.pack("16sh", self.interface.encode()[:15], flags | IFF_PROMISC)
            fcntl.ioctl(sock, SIOCSIFFLAGS, ifreq)
        except OSError as exc:
            logger.warning("Could not set promiscuous mode on %s: %s", self.interface, exc)

    def _refresh_live_stats(self) -> None:
        """Read counters from /sys/class/net/<iface>/statistics."""
        stat_base = f"/sys/class/net/{self.interface}/statistics"
        mapping = {
            "rx_packets": "rx_packets",
            "tx_packets": "tx_packets",
            "rx_bytes": "rx_bytes",
            "tx_bytes": "tx_bytes",
            "rx_errors": "rx_errors",
            "tx_errors": "tx_errors",
            "rx_dropped": "rx_dropped",
            "tx_dropped": "tx_dropped",
        }
        for fname, attr in mapping.items():
            try:
                with open(f"{stat_base}/{fname}") as fh:
                    setattr(self._stats, attr, int(fh.read().strip()))
            except (OSError, ValueError):
                pass
