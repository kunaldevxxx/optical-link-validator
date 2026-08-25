"""
Auto-negotiation state machine for Ethernet/optical links.

Implements the link-speed auto-negotiation protocol as defined by IEEE 802.3
Clause 28 (copper) and Clause 37 (optical/fiber).  Supports speed negotiation
across the full modern Ethernet speed portfolio and includes fallback logic for
cases where the highest advertised speed cannot be achieved.
"""

import logging
import math
import random
import time
from dataclasses import dataclass, field
from enum import Enum, auto, IntEnum
from typing import Optional

logger = logging.getLogger(__name__)


class LinkSpeed(IntEnum):
    """Supported Ethernet link speeds in Mbps."""

    SPEED_1G = 1_000
    SPEED_10G = 10_000
    SPEED_25G = 25_000
    SPEED_40G = 40_000
    SPEED_100G = 100_000
    SPEED_400G = 400_000


# Ordered from highest to lowest for fallback negotiation
ALL_SPEEDS = [
    LinkSpeed.SPEED_400G,
    LinkSpeed.SPEED_100G,
    LinkSpeed.SPEED_40G,
    LinkSpeed.SPEED_25G,
    LinkSpeed.SPEED_10G,
    LinkSpeed.SPEED_1G,
]

# Human-readable labels
SPEED_LABELS: dict[LinkSpeed, str] = {
    LinkSpeed.SPEED_1G: "1G",
    LinkSpeed.SPEED_10G: "10G",
    LinkSpeed.SPEED_25G: "25G",
    LinkSpeed.SPEED_40G: "40G",
    LinkSpeed.SPEED_100G: "100G",
    LinkSpeed.SPEED_400G: "400G",
}


class NegotiationState(Enum):
    """States in the auto-negotiation state machine."""

    IDLE = auto()           # Not started
    ADVERTISING = auto()    # Sending capability advertisement
    DETECTING = auto()      # Waiting for partner's advertisement
    RESOLVING = auto()      # Computing agreed speed from advertisements
    TRAINING = auto()       # PHY layer training at negotiated speed
    COMPLETE = auto()       # Negotiation succeeded; link is operational
    FAILED = auto()         # Negotiation failed after all retries
    FALLBACK = auto()       # Attempting fallback to lower speed


@dataclass
class AdvertisedCapabilities:
    """Set of link speeds a port is advertising during negotiation."""

    speeds: list[LinkSpeed] = field(default_factory=lambda: list(ALL_SPEEDS))
    full_duplex: bool = True
    flow_control: bool = True
    fec_enabled: bool = True

    def highest_speed(self) -> Optional[LinkSpeed]:
        """Return the highest advertised speed."""
        for speed in ALL_SPEEDS:
            if speed in self.speeds:
                return speed
        return None


@dataclass
class NegotiationResult:
    """Result of a completed (or failed) negotiation attempt."""

    interface: str
    state: NegotiationState
    negotiated_speed: Optional[LinkSpeed]
    local_caps: AdvertisedCapabilities
    partner_caps: Optional[AdvertisedCapabilities]
    attempts: int
    fallback_occurred: bool
    duration_ms: float
    error_message: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.state == NegotiationState.COMPLETE

    @property
    def speed_gbps(self) -> Optional[float]:
        if self.negotiated_speed is None:
            return None
        return self.negotiated_speed / 1000.0

    def to_dict(self) -> dict:
        return {
            "interface": self.interface,
            "state": self.state.name,
            "negotiated_speed": SPEED_LABELS.get(self.negotiated_speed, "N/A") if self.negotiated_speed else None,
            "speed_gbps": self.speed_gbps,
            "attempts": self.attempts,
            "fallback_occurred": self.fallback_occurred,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error_message": self.error_message,
        }


class LinkNegotiator:
    """
    IEEE 802.3 auto-negotiation state machine implementation.

    Models the complete negotiation lifecycle:
      IDLE -> ADVERTISING -> DETECTING -> RESOLVING -> TRAINING -> COMPLETE

    On failure, retries with a backoff before attempting fallback to the next
    lower speed.  The negotiation is fully simulated in mock mode.

    Example::

        negotiator = LinkNegotiator("eth0", mock_mode=True)
        result = negotiator.negotiate(desired_speed=LinkSpeed.SPEED_100G)
        assert result.success
        assert result.negotiated_speed == LinkSpeed.SPEED_100G
    """

    # Timing parameters for mock mode (seconds)
    _ADVERTISE_TIME = 0.02
    _DETECT_TIME_BASE = 0.05
    _DETECT_TIME_JITTER = 0.02
    _RESOLVE_TIME = 0.01
    _TRAINING_BASE = 0.1
    _TRAINING_JITTER = 0.05

    def __init__(
        self,
        interface: str,
        mock_mode: bool = True,
        max_retries: int = 3,
        partner_fail_probability: float = 0.0,
        supported_speeds: Optional[list[LinkSpeed]] = None,
    ) -> None:
        """
        Initialize the link negotiator.

        Args:
            interface: Network interface name.
            mock_mode: If True, simulate negotiation without hardware.
            max_retries: Maximum negotiation attempts before declaring failure.
            partner_fail_probability: Probability (0-1) that the simulated
                                      partner fails to respond (for negative tests).
            supported_speeds: Speeds this port supports; defaults to ALL_SPEEDS.
        """
        self.interface = interface
        self.mock_mode = mock_mode
        self.max_retries = max_retries
        self.partner_fail_probability = partner_fail_probability
        self.supported_speeds = supported_speeds or list(ALL_SPEEDS)

        self._state = NegotiationState.IDLE
        self._current_speed: Optional[LinkSpeed] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def negotiate(
        self,
        desired_speed: Optional[LinkSpeed] = None,
        local_caps: Optional[AdvertisedCapabilities] = None,
    ) -> NegotiationResult:
        """
        Perform auto-negotiation with the link partner.

        Args:
            desired_speed: Preferred speed to negotiate.  If the partner does not
                           support this speed, falls back to the next lower speed.
                           Defaults to the highest locally supported speed.
            local_caps: Local capabilities to advertise.  Defaults to all speeds.

        Returns:
            A NegotiationResult describing the outcome.
        """
        if local_caps is None:
            local_caps = AdvertisedCapabilities(speeds=list(self.supported_speeds))

        target_speed = desired_speed or local_caps.highest_speed()
        if target_speed not in self.supported_speeds:
            raise ValueError(
                f"Desired speed {SPEED_LABELS.get(target_speed, str(target_speed))} "
                f"is not in supported speeds for {self.interface}"
            )

        t_start = time.monotonic()
        attempt = 0
        fallback_occurred = False
        speeds_to_try = self._speeds_at_or_below(target_speed)

        for speed in speeds_to_try:
            for retry in range(self.max_retries):
                attempt += 1
                logger.info(
                    "Negotiation attempt %d/%d on %s at %s",
                    retry + 1,
                    self.max_retries,
                    self.interface,
                    SPEED_LABELS[speed],
                )

                result = self._run_negotiation_attempt(speed, local_caps, attempt)

                if result.state == NegotiationState.COMPLETE:
                    result.fallback_occurred = fallback_occurred
                    result.duration_ms = (time.monotonic() - t_start) * 1000
                    self._current_speed = speed
                    return result

                # Exponential backoff before retry
                backoff = min(0.05 * (2 ** retry), 0.5)
                time.sleep(backoff)

            # All retries exhausted for this speed; try fallback
            if speed != speeds_to_try[-1]:
                fallback_occurred = True
                logger.warning(
                    "Negotiation failed at %s; falling back to lower speed",
                    SPEED_LABELS[speed],
                )

        # All speeds exhausted
        duration_ms = (time.monotonic() - t_start) * 1000
        return NegotiationResult(
            interface=self.interface,
            state=NegotiationState.FAILED,
            negotiated_speed=None,
            local_caps=local_caps,
            partner_caps=None,
            attempts=attempt,
            fallback_occurred=fallback_occurred,
            duration_ms=duration_ms,
            error_message="All negotiation attempts failed",
        )

    def get_current_speed(self) -> Optional[LinkSpeed]:
        """Return the currently negotiated speed, or None if not negotiated."""
        return self._current_speed

    def reset(self) -> None:
        """Reset negotiation state to IDLE."""
        self._state = NegotiationState.IDLE
        self._current_speed = None
        logger.debug("Negotiation reset on %s", self.interface)

    def negotiate_all_speeds(
        self,
        duration_per_speed: float = 0.5,
    ) -> dict[LinkSpeed, NegotiationResult]:
        """
        Negotiate each supported speed in sequence and return all results.

        Useful for a capability sweep to verify every speed works.
        """
        results: dict[LinkSpeed, NegotiationResult] = {}
        for speed in self.supported_speeds:
            logger.info("Testing speed %s on %s", SPEED_LABELS[speed], self.interface)
            self.reset()
            result = self.negotiate(desired_speed=speed)
            results[speed] = result
            time.sleep(0.01)  # Brief pause between tests
        return results

    # ------------------------------------------------------------------
    # Internal state machine
    # ------------------------------------------------------------------

    def _run_negotiation_attempt(
        self,
        speed: LinkSpeed,
        local_caps: AdvertisedCapabilities,
        attempt_number: int,
    ) -> NegotiationResult:
        """Run a single negotiation attempt at the specified speed."""

        if self.mock_mode:
            return self._mock_negotiation(speed, local_caps, attempt_number)
        return self._live_negotiation(speed, local_caps, attempt_number)

    def _mock_negotiation(
        self,
        speed: LinkSpeed,
        local_caps: AdvertisedCapabilities,
        attempt_number: int,
    ) -> NegotiationResult:
        """Simulate the full negotiation state machine."""
        t_start = time.monotonic()

        # ADVERTISING phase
        self._state = NegotiationState.ADVERTISING
        time.sleep(self._ADVERTISE_TIME)

        # DETECTING phase - simulate partner response
        self._state = NegotiationState.DETECTING
        detect_time = self._DETECT_TIME_BASE + random.uniform(0, self._DETECT_TIME_JITTER)
        time.sleep(detect_time)

        # Simulate partner failure (for negative testing)
        if random.random() < self.partner_fail_probability:
            logger.warning("Simulated partner failure during detection on %s", self.interface)
            return NegotiationResult(
                interface=self.interface,
                state=NegotiationState.FAILED,
                negotiated_speed=None,
                local_caps=local_caps,
                partner_caps=None,
                attempts=attempt_number,
                fallback_occurred=False,
                duration_ms=(time.monotonic() - t_start) * 1000,
                error_message="Partner did not respond to advertisement",
            )

        # Simulate partner capabilities (partner always matches our speeds in mock)
        partner_caps = AdvertisedCapabilities(
            speeds=[s for s in ALL_SPEEDS if s <= speed],
            full_duplex=True,
            flow_control=random.random() > 0.2,
            fec_enabled=speed >= LinkSpeed.SPEED_25G,
        )

        # RESOLVING phase
        self._state = NegotiationState.RESOLVING
        time.sleep(self._RESOLVE_TIME)

        # Find common highest speed
        common_speeds = set(local_caps.speeds) & set(partner_caps.speeds)
        negotiated = None
        for s in ALL_SPEEDS:
            if s in common_speeds:
                negotiated = s
                break

        if negotiated is None or negotiated != speed:
            return NegotiationResult(
                interface=self.interface,
                state=NegotiationState.FAILED,
                negotiated_speed=negotiated,
                local_caps=local_caps,
                partner_caps=partner_caps,
                attempts=attempt_number,
                fallback_occurred=False,
                duration_ms=(time.monotonic() - t_start) * 1000,
                error_message=f"Could not agree on speed {SPEED_LABELS[speed]}",
            )

        # TRAINING phase
        self._state = NegotiationState.TRAINING
        training_time = self._TRAINING_BASE + random.uniform(0, self._TRAINING_JITTER)
        # Higher speeds need more PHY training time
        speed_factor = math.log10(speed / 1000) / math.log10(400)
        time.sleep(training_time * (0.5 + speed_factor))

        # COMPLETE
        self._state = NegotiationState.COMPLETE
        return NegotiationResult(
            interface=self.interface,
            state=NegotiationState.COMPLETE,
            negotiated_speed=negotiated,
            local_caps=local_caps,
            partner_caps=partner_caps,
            attempts=attempt_number,
            fallback_occurred=False,
            duration_ms=(time.monotonic() - t_start) * 1000,
        )

    def _live_negotiation(
        self,
        speed: LinkSpeed,
        local_caps: AdvertisedCapabilities,
        attempt_number: int,
    ) -> NegotiationResult:
        """
        Real negotiation via ethtool.

        Requires ethtool and sufficient privileges.  This is a placeholder that
        delegates to the mock when not implemented.
        """
        logger.warning("Live negotiation not implemented; falling back to mock mode")
        return self._mock_negotiation(speed, local_caps, attempt_number)

    def _speeds_at_or_below(self, target: LinkSpeed) -> list[LinkSpeed]:
        """Return supported speeds from target downwards."""
        return [s for s in ALL_SPEEDS if s <= target and s in self.supported_speeds]


