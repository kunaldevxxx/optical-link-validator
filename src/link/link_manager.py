"""
Interface lifecycle management for optical/network links.

Manages the full lifecycle of a network interface: bring-up, bring-down, reset
cycles, and real-time status polling.  Supports both live subprocess execution
(via 'ip link') and a mock mode for CI environments without physical interfaces.
"""

import logging
import random
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

logger = logging.getLogger(__name__)


class LinkState(Enum):
    """Operational state of a network link."""

    DOWN = auto()        # Interface is administratively or physically down
    TRAINING = auto()    # PHY layer training / autonegotiation in progress
    UP = auto()          # Interface is up and passing traffic
    READY = auto()       # Interface is up, negotiated, and validated
    ERROR = auto()       # Interface encountered a hardware or configuration error
    UNKNOWN = auto()     # State cannot be determined


@dataclass
class LinkStatus:
    """Snapshot of the current link status."""

    interface: str
    state: LinkState
    speed_gbps: Optional[float]
    duplex: Optional[str]             # "full", "half", or None
    mtu: int
    mac_address: Optional[str]
    rx_packets: int = 0
    tx_packets: int = 0
    rx_errors: int = 0
    tx_errors: int = 0
    rx_dropped: int = 0
    tx_dropped: int = 0
    timestamp: float = field(default_factory=time.monotonic)

    def is_operational(self) -> bool:
        """Return True if the link is in a state that can pass traffic."""
        return self.state in (LinkState.UP, LinkState.READY)


@dataclass
class ResetCycleResult:
    """Result from a single reset cycle (bring-down + bring-up)."""

    cycle_number: int
    success: bool
    down_duration_ms: float
    up_duration_ms: float
    final_state: LinkState
    error_message: Optional[str] = None


class LinkInterface:
    """
    Network interface lifecycle manager.

    Handles administrative up/down transitions and reset cycles.  In mock mode,
    all operations are simulated with realistic timing jitter.  In live mode,
    calls are delegated to 'ip link' via subprocess.

    Example::

        link = LinkInterface("eth0", mock_mode=True, speed_gbps=100.0)
        link.bring_up()
        status = link.get_status()
        assert status.state == LinkState.READY
        link.bring_down()
    """

    # Timing constants for mock mode (seconds)
    _MOCK_UP_BASE = 0.05      # Base bring-up time
    _MOCK_UP_JITTER = 0.02    # Random jitter on bring-up
    _MOCK_DOWN_BASE = 0.01    # Base bring-down time
    _MOCK_TRAINING_TIME = 0.1 # PHY training duration

    def __init__(
        self,
        interface: str,
        speed_gbps: float = 100.0,
        mock_mode: bool = True,
        fail_probability: float = 0.0,
    ) -> None:
        """
        Initialize the link manager.

        Args:
            interface: OS interface name (e.g. "eth0", "ens3f0").
            speed_gbps: Negotiated link speed in Gbps (used in mock mode).
            mock_mode: If True, simulate all operations without touching the OS.
            fail_probability: Probability (0-1) that a bring-up attempt fails
                              in mock mode (used for negative testing).
        """
        self.interface = interface
        self.speed_gbps = speed_gbps
        self.mock_mode = mock_mode
        self.fail_probability = fail_probability

        self._state: LinkState = LinkState.DOWN
        self._rx_packets: int = 0
        self._tx_packets: int = 0
        self._rx_errors: int = 0
        self._tx_errors: int = 0
        self._rx_dropped: int = 0
        self._tx_dropped: int = 0
        self._mtu: int = 9000
        self._mac: str = "02:00:00:00:00:01"
        self._up_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def bring_up(self) -> bool:
        """
        Bring the interface to the operational (READY) state.

        Transitions: DOWN -> TRAINING -> UP -> READY

        Returns:
            True on success, False if the operation failed.
        """
        if self._state in (LinkState.UP, LinkState.READY):
            logger.debug("%s already up", self.interface)
            return True

        logger.info("Bringing up %s", self.interface)

        if self.mock_mode:
            return self._mock_bring_up()
        return self._live_bring_up()

    def bring_down(self) -> bool:
        """
        Bring the interface to the DOWN state.

        Returns:
            True on success, False if the operation failed.
        """
        if self._state == LinkState.DOWN:
            logger.debug("%s already down", self.interface)
            return True

        logger.info("Bringing down %s", self.interface)

        if self.mock_mode:
            return self._mock_bring_down()
        return self._live_bring_down()

    def reset(self) -> ResetCycleResult:
        """
        Perform a single reset cycle: bring down, wait, bring back up.

        Returns:
            A ResetCycleResult describing the outcome.
        """
        return self.reset_cycles(1)[0]

    def reset_cycles(self, count: int, down_hold_ms: float = 100.0) -> list[ResetCycleResult]:
        """
        Perform multiple sequential reset cycles.

        Args:
            count: Number of reset cycles to perform.
            down_hold_ms: Time to hold the interface down between transitions (ms).

        Returns:
            List of ResetCycleResult objects, one per cycle.
        """
        results: list[ResetCycleResult] = []
        for i in range(count):
            logger.info("Reset cycle %d/%d for %s", i + 1, count, self.interface)
            t_down_start = time.monotonic()
            down_ok = self.bring_down()
            time.sleep(down_hold_ms / 1000.0)
            down_ms = (time.monotonic() - t_down_start) * 1000

            t_up_start = time.monotonic()
            up_ok = self.bring_up()
            up_ms = (time.monotonic() - t_up_start) * 1000

            success = down_ok and up_ok
            error_msg = None
            if not success:
                error_msg = f"down_ok={down_ok}, up_ok={up_ok}"

            results.append(ResetCycleResult(
                cycle_number=i + 1,
                success=success,
                down_duration_ms=down_ms,
                up_duration_ms=up_ms,
                final_state=self._state,
                error_message=error_msg,
            ))

        return results

    def get_status(self) -> LinkStatus:
        """Return a snapshot of the current link status."""
        if not self.mock_mode:
            self._refresh_live_counters()

        return LinkStatus(
            interface=self.interface,
            state=self._state,
            speed_gbps=self.speed_gbps if self._state not in (LinkState.DOWN, LinkState.UNKNOWN) else None,
            duplex="full" if self._state not in (LinkState.DOWN, LinkState.UNKNOWN) else None,
            mtu=self._mtu,
            mac_address=self._mac,
            rx_packets=self._rx_packets,
            tx_packets=self._tx_packets,
            rx_errors=self._rx_errors,
            tx_errors=self._tx_errors,
            rx_dropped=self._rx_dropped,
            tx_dropped=self._tx_dropped,
        )

    def simulate_traffic(self, frames: int, frame_size_bytes: int = 1518) -> None:
        """
        In mock mode, simulate traffic counter increments.

        Useful for testing reporting logic without a real traffic generator.
        """
        if self._state not in (LinkState.UP, LinkState.READY):
            raise RuntimeError(f"Cannot simulate traffic: interface {self.interface} is {self._state.name}")
        self._tx_packets += frames
        self._rx_packets += frames
        # Simulate occasional errors (~0.001%)
        error_rate = 0.00001
        self._rx_errors += int(frames * error_rate * random.uniform(0.5, 1.5))

    # ------------------------------------------------------------------
    # Mock implementations
    # ------------------------------------------------------------------

    def _mock_bring_up(self) -> bool:
        """Simulate the bring-up sequence with realistic timing."""
        if random.random() < self.fail_probability:
            self._state = LinkState.ERROR
            logger.warning("Simulated bring-up failure on %s", self.interface)
            return False

        self._state = LinkState.TRAINING
        training_time = self._MOCK_TRAINING_TIME + random.uniform(0, self._MOCK_UP_JITTER)
        time.sleep(training_time)

        self._state = LinkState.UP
        up_time = self._MOCK_UP_BASE + random.uniform(0, self._MOCK_UP_JITTER)
        time.sleep(up_time)

        self._state = LinkState.READY
        self._up_time = time.monotonic()
        logger.info("%s is READY (%.0f ms training)", self.interface, training_time * 1000)
        return True

    def _mock_bring_down(self) -> bool:
        """Simulate the bring-down sequence."""
        time.sleep(self._MOCK_DOWN_BASE + random.uniform(0, 0.005))
        self._state = LinkState.DOWN
        self._up_time = None
        return True

    # ------------------------------------------------------------------
    # Live (subprocess) implementations
    # ------------------------------------------------------------------

    def _live_bring_up(self) -> bool:
        """Execute 'ip link set <iface> up' via subprocess."""
        try:
            result = subprocess.run(
                ["ip", "link", "set", self.interface, "up"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode != 0:
                logger.error("ip link up failed: %s", result.stderr)
                self._state = LinkState.ERROR
                return False

            # Poll for carrier
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if self._check_carrier():
                    self._state = LinkState.READY
                    return True
                time.sleep(0.1)

            logger.warning("Timeout waiting for carrier on %s", self.interface)
            self._state = LinkState.UP  # Up but no carrier yet
            return True

        except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
            logger.error("Failed to bring up %s: %s", self.interface, exc)
            self._state = LinkState.ERROR
            return False

    def _live_bring_down(self) -> bool:
        """Execute 'ip link set <iface> down' via subprocess."""
        try:
            result = subprocess.run(
                ["ip", "link", "set", self.interface, "down"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode != 0:
                logger.error("ip link down failed: %s", result.stderr)
                return False
            self._state = LinkState.DOWN
            return True
        except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
            logger.error("Failed to bring down %s: %s", self.interface, exc)
            return False

    def _check_carrier(self) -> bool:
        """Check if the interface has carrier (link beat detected)."""
        try:
            result = subprocess.run(
                ["cat", f"/sys/class/net/{self.interface}/carrier"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            return result.stdout.strip() == "1"
        except Exception:
            return False

    def _refresh_live_counters(self) -> None:
        """Read /sys/class/net/<iface>/statistics for live counter values."""
        stat_path = f"/sys/class/net/{self.interface}/statistics"
        counters = {
            "rx_packets": "_rx_packets",
            "tx_packets": "_tx_packets",
            "rx_errors": "_rx_errors",
            "tx_errors": "_tx_errors",
            "rx_dropped": "_rx_dropped",
            "tx_dropped": "_tx_dropped",
        }
        for filename, attr in counters.items():
            try:
                with open(f"{stat_path}/{filename}") as f:
                    setattr(self, attr, int(f.read().strip()))
            except (OSError, ValueError):
                pass

    def __repr__(self) -> str:
        return f"LinkInterface(iface={self.interface!r}, state={self._state.name}, speed={self.speed_gbps}G)"
