"""Public facade for bronze-disease chloride-spike detection and quarantine arbitration."""

from .contracts import GateArbitrationReport, GatedCandidate, GatePolicyLimits
from .service import ChlorideSafetyGate

__all__ = [
    "ChlorideSafetyGate",
    "GateArbitrationReport",
    "GatePolicyLimits",
    "GatedCandidate",
]
