"""
Frame types and builder pattern for Ethernet frame construction.

Provides a fluent builder interface for constructing Ethernet II, VLAN-tagged,
jumbo, and PAUSE (IEEE 802.3x) frames with validated size constraints.
"""

import random
import struct
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from .packet_generator import EthernetFrame, PacketGenerator, VlanTag


class FrameType(Enum):
    """Supported Ethernet frame formats."""

    ETHERNET_II = auto()    # Standard Ethernet II (DIX) frame
    VLAN_TAGGED = auto()    # IEEE 802.1Q VLAN-tagged frame
    JUMBO = auto()          # Jumbo frame (payload > 1500 bytes)
    PAUSE = auto()          # IEEE 802.3x flow-control PAUSE frame


# Frame size constants (bytes, wire size including FCS)
ETHERNET_MIN_SIZE = 64
ETHERNET_MAX_SIZE = 1518
VLAN_MAX_SIZE = 1522        # 1518 + 4 bytes VLAN tag
JUMBO_MAX_SIZE = 9022       # 9000 payload + 14 header + 4 FCS + 4 VLAN (optional)

# Standard RFC 2544 frame sizes
RFC2544_FRAME_SIZES = [64, 128, 256, 512, 1024, 1280, 1518]

# PAUSE frame multicast destination
PAUSE_DST_MAC = "01:80:c2:00:00:01"
PAUSE_ETHER_TYPE = 0x8808


@dataclass
class FrameSpec:
    """Describes the parameters for a frame generation run."""

    frame_type: FrameType
    size: int                         # Wire frame size in bytes
    src_mac: str
    dst_mac: str
    ether_type: int
    vlan_tag: Optional[VlanTag]
    payload_pattern: str
    count: int                        # Number of frames in the burst


class FrameBuilder:
    """
    Fluent builder for Ethernet frames.

    Supports chained configuration of frame type, size, MAC addresses, VLAN tags,
    and payload patterns, then materializes frames via build() or build_burst().

    Example::

        frames = (
            FrameBuilder()
            .of_type(FrameType.VLAN_TAGGED)
            .with_src_mac("02:aa:bb:cc:dd:ee")
            .with_dst_mac("02:11:22:33:44:55")
            .with_vlan(vlan_id=100, priority=3)
            .with_size(512)
            .with_payload_pattern("incremental")
            .build_burst(count=1000)
        )
    """

    def __init__(self) -> None:
        self._frame_type: FrameType = FrameType.ETHERNET_II
        self._size: Optional[int] = None
        self._src_mac: str = "02:00:00:00:00:01"
        self._dst_mac: str = "ff:ff:ff:ff:ff:ff"
        self._ether_type: int = 0x0800
        self._vlan_tag: Optional[VlanTag] = None
        self._payload_pattern: str = "random"
        self._include_fcs: bool = True

    # ------------------------------------------------------------------
    # Fluent configuration methods
    # ------------------------------------------------------------------

    def of_type(self, frame_type: FrameType) -> "FrameBuilder":
        """Set the frame type."""
        self._frame_type = frame_type
        return self

    def with_src_mac(self, mac: str) -> "FrameBuilder":
        """Set the source MAC address."""
        self._src_mac = mac
        return self

    def with_dst_mac(self, mac: str) -> "FrameBuilder":
        """Set the destination MAC address."""
        self._dst_mac = mac
        return self

    def with_ether_type(self, etype: int) -> "FrameBuilder":
        """Set the EtherType field."""
        self._ether_type = etype
        return self

    def with_vlan(
        self,
        vlan_id: int = 1,
        priority: int = 0,
        dei: int = 0,
    ) -> "FrameBuilder":
        """
        Configure a VLAN tag.  Automatically sets frame type to VLAN_TAGGED
        if it is currently ETHERNET_II.
        """
        self._vlan_tag = VlanTag(vlan_id=vlan_id, priority=priority, dei=dei)
        if self._frame_type == FrameType.ETHERNET_II:
            self._frame_type = FrameType.VLAN_TAGGED
        return self

    def with_size(self, size: int) -> "FrameBuilder":
        """Set the target wire frame size in bytes (including headers and FCS)."""
        self._size = size
        return self

    def with_min_size(self) -> "FrameBuilder":
        """Use the Ethernet minimum frame size (64 bytes)."""
        self._size = ETHERNET_MIN_SIZE
        return self

    def with_max_size(self) -> "FrameBuilder":
        """Use the maximum frame size for the configured frame type."""
        self._size = self._max_wire_size()
        return self

    def with_random_size(self) -> "FrameBuilder":
        """Use a random valid frame size for the configured frame type."""
        self._size = random.randint(ETHERNET_MIN_SIZE, self._max_wire_size())
        return self

    def with_payload_pattern(self, pattern: str) -> "FrameBuilder":
        """
        Set the payload fill pattern.

        Valid values: "random", "zeroes", "ones", "incremental", "alternating".
        """
        valid = {"random", "zeroes", "ones", "incremental", "alternating"}
        if pattern not in valid:
            raise ValueError(f"Unknown payload pattern {pattern!r}; choose from {valid}")
        self._payload_pattern = pattern
        return self

    def include_fcs(self, value: bool = True) -> "FrameBuilder":
        """Control whether a CRC32 FCS is appended."""
        self._include_fcs = value
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _max_wire_size(self) -> int:
        if self._frame_type == FrameType.JUMBO:
            return JUMBO_MAX_SIZE
        if self._frame_type == FrameType.VLAN_TAGGED:
            return VLAN_MAX_SIZE
        if self._frame_type == FrameType.PAUSE:
            return 64  # PAUSE frames are always exactly 64 bytes
        return ETHERNET_MAX_SIZE

    def _wire_size_to_payload(self, wire_size: int) -> int:
        """Convert a desired wire size to the required payload size."""
        # Header: 6 (dst) + 6 (src) + 2 (etype) = 14 bytes
        # VLAN tag: 4 bytes extra
        # FCS: 4 bytes
        overhead = 14 + (4 if self._include_fcs else 0)
        if self._vlan_tag is not None:
            overhead += 4
        return max(0, wire_size - overhead)

    def _validate_size(self, wire_size: int) -> None:
        if wire_size < ETHERNET_MIN_SIZE:
            raise ValueError(
                f"Frame size {wire_size}B is below Ethernet minimum ({ETHERNET_MIN_SIZE}B)"
            )
        max_size = self._max_wire_size()
        if wire_size > max_size:
            raise ValueError(
                f"Frame size {wire_size}B exceeds maximum for {self._frame_type.name} ({max_size}B)"
            )

    def _spec(self, count: int = 1) -> FrameSpec:
        size = self._size or ETHERNET_MIN_SIZE
        self._validate_size(size)
        return FrameSpec(
            frame_type=self._frame_type,
            size=size,
            src_mac=self._src_mac,
            dst_mac=self._dst_mac,
            ether_type=self._ether_type,
            vlan_tag=self._vlan_tag,
            payload_pattern=self._payload_pattern,
            count=count,
        )

    # ------------------------------------------------------------------
    # Build methods
    # ------------------------------------------------------------------

    def build(self, embed_seq: bool = True) -> EthernetFrame:
        """Build and return a single EthernetFrame according to the current configuration."""
        spec = self._spec()
        if spec.frame_type == FrameType.PAUSE:
            return self._build_pause_frame()
        payload_size = self._wire_size_to_payload(spec.size)
        gen = PacketGenerator(
            src_mac=spec.src_mac,
            dst_mac=spec.dst_mac,
            ether_type=spec.ether_type,
            include_fcs=self._include_fcs,
            payload_pattern=spec.payload_pattern,
        )
        return gen.build_frame(payload_size=payload_size, vlan_tag=spec.vlan_tag, embed_seq=embed_seq)

    def build_burst(self, count: int, embed_seq: bool = True) -> list[EthernetFrame]:
        """Build a burst of frames.  Each frame gets its own sequence number."""
        spec = self._spec(count)
        if spec.frame_type == FrameType.PAUSE:
            return [self._build_pause_frame() for _ in range(count)]
        payload_size = self._wire_size_to_payload(spec.size)
        gen = PacketGenerator(
            src_mac=spec.src_mac,
            dst_mac=spec.dst_mac,
            ether_type=spec.ether_type,
            include_fcs=self._include_fcs,
            payload_pattern=spec.payload_pattern,
        )
        return [
            gen.build_frame(payload_size=payload_size, vlan_tag=spec.vlan_tag, embed_seq=embed_seq)
            for _ in range(count)
        ]

    def build_raw(self) -> bytes:
        """Build a single frame and return its raw wire bytes."""
        return self.build().to_bytes()

    # ------------------------------------------------------------------
    # Specialized frame constructors
    # ------------------------------------------------------------------

    def _build_pause_frame(self) -> EthernetFrame:
        """
        Build an IEEE 802.3x MAC PAUSE frame.

        Structure: [DST:6][SRC:6][ETYPE:0x8808:2][OPCODE:0x0001:2][PAUSE_TIME:2][PAD:42][FCS:4]
        Total: 64 bytes on wire.
        """
        opcode = struct.pack("!H", 0x0001)   # PAUSE opcode
        pause_time = struct.pack("!H", 65535)  # maximum quanta
        pad = bytes(42)
        payload = opcode + pause_time + pad
        return EthernetFrame(
            dst_mac=PAUSE_DST_MAC,
            src_mac=self._src_mac,
            ether_type=PAUSE_ETHER_TYPE,
            payload=payload,
            vlan_tag=None,
            include_fcs=self._include_fcs,
        )

    @classmethod
    def rfc2544_suite(
        cls,
        src_mac: str = "02:00:00:00:00:01",
        dst_mac: str = "02:00:00:00:00:02",
    ) -> dict[int, "FrameBuilder"]:
        """
        Return a dict of FrameBuilder instances pre-configured for each RFC 2544 frame size.

        Keys are wire frame sizes in bytes.
        """
        builders: dict[int, FrameBuilder] = {}
        for size in RFC2544_FRAME_SIZES:
            b = cls()
            b.of_type(FrameType.ETHERNET_II).with_src_mac(src_mac).with_dst_mac(dst_mac)
            b.with_size(size).with_payload_pattern("incremental")
            builders[size] = b
        return builders

    def __repr__(self) -> str:
        size = self._size or "unset"
        return (
            f"FrameBuilder(type={self._frame_type.name}, size={size}B, "
            f"src={self._src_mac}, dst={self._dst_mac})"
        )
