"""Input/output dataclasses for the Campsite pipeline."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class HypothesisRecord:
    """One row from the input hypotheses CSV."""

    hypothesis_id: str
    hypothesis_text: str
    nl_si_bundle: dict[str, Any]   # ground-truth SI values from the CSV
    metadata: dict[str, Any] = field(default_factory=dict)
    # metadata keys: persona, vagueness, type, scope, notes, etc.
    dataset_name: str = ""          # value of the "data" column; used to route to the correct summary


@dataclass
class SIBundle:
    """A set of extracted semantic invariant values for one representation stage."""

    representation: str            # "nl", "ir", or "vis"
    fields: dict[str, Any]         # field_id → extracted value
    warnings: list[dict] = field(default_factory=list)   # ExtractionWarning records
    source_locations: dict[str, Any] = field(default_factory=dict)  # field_id → location


@dataclass
class IRResult:
    """Artifacts produced by the IR condition (grammar-guided)."""

    hypothesis_id: str
    ir_text: str                   # raw LLM IR output
    ir_ast: Optional[dict]         # parsed AST dict, None if parse failed
    vega_lite_spec: dict           # Vega-Lite JSON spec
    python_code: str               # Altair Python code
    nl_bundle: SIBundle            # NL ground truth (CSV); IR / VIS SI are extracted post-hoc
    error: Optional[str] = None    # set if a stage failed


@dataclass
class NoIRResult:
    """Artifacts produced by the No IR condition (flat NL→VIS)."""

    hypothesis_id: str
    vega_lite_spec: dict
    python_code: str
    nl_bundle: SIBundle            # NL ground truth (CSV); VIS SI is extracted post-hoc
    error: Optional[str] = None


@dataclass
class HypothesisResult:
    """Collected results for one hypothesis across all conditions run."""

    hypothesis_id: str
    ir: Optional[IRResult] = None
    no_ir: Optional[NoIRResult] = None


@dataclass
class RunSummary:
    """Metadata and aggregate counts for a completed pipeline run."""

    run_id: str
    total: int
    ir_success: int
    no_ir_success: int
    total_violations: int
    violations_by_field: dict[str, int] = field(default_factory=dict)
    errors: list[dict] = field(default_factory=list)   # {hypothesis_id, condition, message}
