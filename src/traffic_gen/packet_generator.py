"""
L1/L2 packet construction for Ethernet frames and raw byte sequences.

Builds raw Ethernet frames byte-by-byte, supporting configurable source/destination
MACs, EtherType, payload sizes, VLAN tags, and CRC32 calculation per IEEE 802.3.
"""

import struct
import random
import zlib
from dataclasses import dataclass, field
from typing import Optional


def _parse_mac(mac: str) -> bytes:
    """Parse a colon-separated MAC address string into 6 bytes."""
    parts = mac.replace("-", ":").split(":")
    if len(parts) != 6:
        raise ValueError(f"Invalid MAC address: {mac!r}")
    return bytes(int(p, 16) for p in parts)


def _random_mac() -> str:
    """Generate a random locally-administered unicast MAC address."""
    octets = [random.randint(0, 255) for _ in range(6)]
    octets[0] = (octets[0] & 0xFE) | 0x02  # locally administered, unicast
    return ":".join(f"{o:02x}" for o in octets)


def crc32_ethernet(data: bytes) -> bytes:
    """
    Compute the Ethernet FCS (Frame Check Sequence) as a 4-byte little-endian CRC32.

    IEEE 802.3 uses CRC-32 with polynomial 0x04C11DB7, reflected, initial value
    0xFFFFFFFF, final XOR 0xFFFFFFFF.  Python's zlib.crc32 implements exactly this
    variant, and the result is stored little-endian in the frame trailer.
    """
    crc = zlib.crc32(data) & 0xFFFFFFFF
    return struct.pack("<I", crc)


@dataclass
class VlanTag:
    """IEEE 802.1Q VLAN tag parameters."""

    vlan_id: int = 1          # 1-4094
    priority: int = 0         # 802.1p PCP (0-7)
    dei: int = 0              # Drop Eligible Indicator (0 or 1)

    def to_bytes(self) -> bytes:
        """Encode the VLAN tag as 4 bytes (TPID + TCI)."""
        tpid = 0x8100
        tci = ((self.priority & 0x07) << 13) | ((self.dei & 0x01) << 12) | (self.vlan_id & 0x0FFF)
        return struct.pack("!HH", tpid, tci)


@dataclass
class EthernetFrame:
    """
    Represents a complete Ethernet II frame including header, payload, and FCS.

    Attributes:
        dst_mac: Destination MAC address string (colon-separated hex).
        src_mac: Source MAC address string (colon-separated hex).
        ether_type: EtherType field (e.g. 0x0800 for IPv4, 0x8100 for 802.1Q).
        payload: Raw payload bytes.
        vlan_tag: Optional 802.1Q VLAN tag.
        include_fcs: Whether to append a CRC32 FCS to the frame.
    """

    dst_mac: str = "ff:ff:ff:ff:ff:ff"
    src_mac: str = field(default_factory=_random_mac)
    ether_type: int = 0x0800
    payload: bytes = field(default_factory=lambda: bytes(46))
    vlan_tag: Optional[VlanTag] = None
    include_fcs: bool = True

    def to_bytes(self) -> bytes:
        """
        Serialize the frame to a raw byte sequence ready for wire transmission.

        The layout is:
          [DST MAC 6B][SRC MAC 6B][VLAN TAG 4B?][ETHERTYPE 2B][PAYLOAD][FCS 4B?]
        """
        dst = _parse_mac(self.dst_mac)
        src = _parse_mac(self.src_mac)

        header = dst + src
        if self.vlan_tag is not None:
            header += self.vlan_tag.to_bytes()
        header += struct.pack("!H", self.ether_type)

        frame_without_fcs = header + self.payload
        if self.include_fcs:
            return frame_without_fcs + crc32_ethernet(frame_without_fcs)
        return frame_without_fcs

    @property
    def wire_length(self) -> int:
        """Total frame size on the wire including FCS (if enabled)."""
        base = 6 + 6 + 2 + len(self.payload)
        if self.vlan_tag is not None:
            base += 4
        if self.include_fcs:
            base += 4
        return base

    def validate(self) -> bool:
        """Return True if the frame passes basic sanity checks."""
        if self.wire_length < 64:
            return False  # Ethernet minimum frame size (with FCS)
        if self.wire_length > 9022:
            return False  # Jumbo frame maximum (9000 payload + headers + FCS)
        if not (0 <= self.ether_type <= 0xFFFF):
            return False
        return True

    def __repr__(self) -> str:
        return (
            f"EthernetFrame(src={self.src_mac}, dst={self.dst_mac}, "
            f"etype=0x{self.ether_type:04x}, len={self.wire_length}B)"
        )


class PacketGenerator:
    """
    L1/L2 packet generator for constructing Ethernet frames with configurable parameters.

    Supports Ethernet II, VLAN-tagged, and jumbo frames.  All frames are validated
    against minimum/maximum size constraints before being returned.

    Example usage::

        gen = PacketGenerator(src_mac="de:ad:be:ef:00:01", dst_mac="de:ad:be:ef:00:02")
        frame = gen.build_frame(payload_size=512)
        raw = frame.to_bytes()
    """

    # Ethernet minimum and maximum payload sizes
    MIN_PAYLOAD = 46      # bytes (to reach 64B minimum frame with headers)
    MAX_PAYLOAD = 8982    # bytes (jumbo: 9000B payload - 14B header - 4B FCS = 8982)
    MAX_VLAN_PAYLOAD = 8978  # 4 fewer bytes for VLAN tag overhead

    def __init__(
        self,
        src_mac: str = "02:00:00:00:00:01",
        dst_mac: str = "02:00:00:00:00:02",
        ether_type: int = 0x0800,
        include_fcs: bool = True,
        payload_pattern: str = "random",
    ) -> None:
        """
        Initialize the packet generator.

        Args:
            src_mac: Source MAC address.
            dst_mac: Destination MAC address.
            ether_type: EtherType value for generated frames.
            include_fcs: Whether to append FCS to frames.
            payload_pattern: One of "random", "zeroes", "ones", "incremental",
                             "alternating" (0xAA/0x55).
        """
        self.src_mac = src_mac
        self.dst_mac = dst_mac
        self.ether_type = ether_type
        self.include_fcs = include_fcs
        self.payload_pattern = payload_pattern
        self._seq: int = 0

    def _build_payload(self, size: int) -> bytes:
        """Generate payload bytes according to the configured pattern."""
        if size <= 0:
            return b""
        if self.payload_pattern == "zeroes":
            return bytes(size)
        elif self.payload_pattern == "ones":
            return bytes([0xFF] * size)
        elif self.payload_pattern == "incremental":
            return bytes(i % 256 for i in range(size))
        elif self.payload_pattern == "alternating":
            pattern = [0xAA, 0x55]
            return bytes(pattern[i % 2] for i in range(size))
        else:  # random (default)
            return bytes(random.getrandbits(8) for _ in range(size))

    def _embed_sequence_number(self, payload: bytearray, seq: int) -> bytearray:
        """Embed a 4-byte big-endian sequence number at the start of the payload."""
        if len(payload) >= 4:
            struct.pack_into("!I", payload, 0, seq & 0xFFFFFFFF)
        return payload

    def build_frame(
        self,
        payload_size: int = 46,
        vlan_tag: Optional[VlanTag] = None,
        embed_seq: bool = True,
    ) -> EthernetFrame:
        """
        Build a single Ethernet frame with the requested payload size.

        Args:
            payload_size: Desired payload size in bytes.  Will be clamped to valid range.
            vlan_tag: Optional 802.1Q VLAN tag to include.
            embed_seq: If True, embed a sequence counter in the first 4 payload bytes.

        Returns:
            A fully-constructed EthernetFrame ready for serialization.
        """
        max_p = self.MAX_VLAN_PAYLOAD if vlan_tag else self.MAX_PAYLOAD
        payload_size = max(self.MIN_PAYLOAD, min(max_p, payload_size))

        raw_payload = bytearray(self._build_payload(payload_size))
        if embed_seq:
            self._embed_sequence_number(raw_payload, self._seq)
            self._seq += 1

        frame = EthernetFrame(
            dst_mac=self.dst_mac,
            src_mac=self.src_mac,
            ether_type=self.ether_type,
            payload=bytes(raw_payload),
            vlan_tag=vlan_tag,
            include_fcs=self.include_fcs,
        )
        return frame

    def build_burst(
        self,
        count: int,
        payload_size: int = 46,
        vlan_tag: Optional[VlanTag] = None,
    ) -> list[EthernetFrame]:
        """
        Build a burst of identical-sized frames.

        Args:
            count: Number of frames to generate.
            payload_size: Payload size per frame.
            vlan_tag: Optional VLAN tag.

        Returns:
            List of EthernetFrame instances.
        """
        return [self.build_frame(payload_size, vlan_tag) for _ in range(count)]

    def build_raw_bytes(self, payload_size: int = 46, vlan_tag: Optional[VlanTag] = None) -> bytes:
        """
        Build a frame and return its raw wire bytes directly.

        Convenience wrapper around build_frame() + to_bytes().
        """
        return self.build_frame(payload_size, vlan_tag).to_bytes()

    def reset_sequence(self) -> None:
        """Reset the sequence number counter to zero."""
        self._seq = 0

    @staticmethod
    def extract_sequence_number(raw_frame: bytes) -> Optional[int]:
        """
        Extract the sequence number embedded in a received frame's payload.

        Accounts for standard Ethernet header (14 bytes) or VLAN-tagged (18 bytes).

        Args:
            raw_frame: Raw bytes of a received Ethernet frame.

        Returns:
            The 4-byte sequence number or None if the frame is too short.
        """
        # Detect VLAN tag by checking EtherType at offset 12
        if len(raw_frame) < 18:
            return None
        etype_at_12 = struct.unpack_from("!H", raw_frame, 12)[0]
        payload_offset = 18 if etype_at_12 == 0x8100 else 14
        if len(raw_frame) < payload_offset + 4:
            return None
        return struct.unpack_from("!I", raw_frame, payload_offset)[0]
