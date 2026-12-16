"""SI comparison record types.

The comparison itself is ``extract.compare.StructuralComparator`` (codebook-normalised,
structure-aware), run post-hoc by ``extract.run`` and ``recompare``. These records are
shared by the comparator, the writers (``disk_io``) and the SQLite sidecar.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class DriftViolationType(str, Enum):
    NL_IR_MISMATCH      = "nl_ir_mismatch"
    IR_VIS_MISMATCH     = "ir_vis_mismatch"
    NL_VIS_MISMATCH     = "nl_vis_mismatch"
    IR_VIS_ADDED        = "ir_vis_added"      # chart shows what the reference marks absent (verify-v4)
    NL_VIS_ADDED        = "nl_vis_added"
    MISSING_IN_IR       = "missing_in_ir"
    MISSING_IN_VIS      = "missing_in_vis"


class DriftCriticality(str, Enum):
    WARN  = "warn"
    ERROR = "error"


@dataclass
class DriftViolation:
    """A semantic drift violation between two representation stages."""

    field_id: str
    violation_type: DriftViolationType
    criticality: DriftCriticality
    expected: Any           # value from the source representation
    observed: Any           # value from the target representation
    message: str


# ── Warning type ──────────────────────────────────────────────────────────────

@dataclass
class ExtractionWarning:
    """Logged when extraction cannot produce a value — not a semantic violation."""

    field_id: str
    representation: str      # "nl", "ir", or "vis"
    message: str


# ── Comparison result ─────────────────────────────────────────────────────────

@dataclass
class SIComparison:
    field_id: str
    nl_value: Any
    ir_value: Any            # None for No IR
    vis_value: Any
    nl_ir_pass: Optional[bool]
    ir_vis_pass: Optional[bool]
    nl_vis_pass: Optional[bool]
    nl_ir_similarity: Optional[float]
    ir_vis_similarity: Optional[float]
    nl_vis_similarity: Optional[float]
    violations: list[DriftViolation] = field(default_factory=list)
    scores: list[dict] = field(default_factory=list)
