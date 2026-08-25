"""Link management subsystem: lifecycle, BER analysis, and auto-negotiation."""

from .link_manager import LinkInterface, LinkState
from .ber_analyzer import BERAnalyzer, BERResult
from .negotiation import LinkNegotiator, NegotiationState, LinkSpeed

__all__ = [
    "LinkInterface",
    "LinkState",
    "BERAnalyzer",
    "BERResult",
    "LinkNegotiator",
    "NegotiationState",
    "LinkSpeed",
]
