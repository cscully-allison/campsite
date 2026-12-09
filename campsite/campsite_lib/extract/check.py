"""In-memory extraction + comparison for one set of artifacts.

Shared by the interactive paths (``Campsite.check_pipeline``, the server's ``/parse``
route, ``PipelineDebugger``), so they use the same extractors as the post-hoc
``extract.run`` command:

    result = check_artifacts(nl_fields, ir_text, code, df)
    result["failures"]   # violations in the widget's dict format
"""

from __future__ import annotations

from typing import Any, Optional

from ..ir_parser import parse_hypothesis, parse_result_to_dict
from .compare import StructuralComparator
from .ground_truth import FIELDS
from .ir_extractor import extract_ir
from .orientation import ir_order, nl_order, vis_order


class _Bundle:
    def __init__(self, fields: dict):
        self.fields = fields


def violation_dicts(comparisons) -> list[dict]:
    """SIComparison violations → the widget's failure format."""
    return [{"invariantID": v.field_id, "violationType": v.violation_type.value, "message": v.message,
             "criticality": v.criticality.value, "expected": v.expected, "observed": v.observed}
            for c in comparisons for v in c.violations]


def nl_fields_from_text(nl_text: str) -> dict:
    """NL field values via the LLM NL extractors (unchanged NL side)."""
    from ..nl_extractors import NLExtractor
    return {k: v.value for k, v in NLExtractor().extract_all(nl_text).items() if v.exists}


def check_artifacts(nl_fields: Optional[dict] = None, ir_text: Optional[str] = None,
                    code: Optional[str] = None, df=None, disk_spec: Optional[dict] = None,
                    columns: Optional[list] = None) -> dict[str, Any]:
    """Extract IR / VIS semantic invariants and compare them with the NL values.

    Any of the inputs may be missing: with no NL the comparison is IR→VIS only; with no
    code (or no DataFrame to run it on) only NL→IR is compared.
    """
    out: dict[str, Any] = {"ir": None, "vis": None, "facts": None, "comparisons": [], "failures": []}
    ir_fields = None
    orders: dict = {"nl": nl_order(nl_fields or {})}
    if ir_text:
        pr = parse_hypothesis(ir_text)
        try:
            orders["ir"] = ir_order(parse_result_to_dict(pr))
        except Exception:                         # orientation is best-effort
            orders["ir"] = None
        x = extract_ir(pr)
        ir_fields = x.fields
        out["ir"] = {"fields": x.fields, "provenance": x.provenance, "errors": x.errors}
        out["failures"] += [{"invariantID": "ir.parse", "violationType": "malformed",
                             "message": f"IR parse error in {e.boundary}: {e.message}", "criticality": "fail",
                             "expected": None, "observed": e.text} for e in pr.errors]
    vis_fields = None
    if code and df is not None:
        from .vis_facts import build_vis_facts
        from .vis_fields import extract_vis
        facts = build_vis_facts(code, df, ir_text=ir_text or "", disk_spec=disk_spec)
        vis_fields, prov = extract_vis(facts)
        out["facts"] = facts
        out["vis"] = {"fields": vis_fields, "provenance": prov, "render_failed": facts["render_failed"],
                      "error": facts["error"]}
    if code and vis_fields is not None:
        orders["vis"] = vis_order(code, vis_fields.get("ref.value"))
    cmp = StructuralComparator(columns or (list(df.columns) if df is not None else None))
    nl = _Bundle(nl_fields or {})
    if ir_fields is not None:
        comps = cmp.compare_ir(nl, _Bundle(ir_fields), _Bundle(vis_fields or {}), orders)
        if not nl_fields:                         # IR→VIS only: drop NL pairs
            for c in comps:
                c.violations = [v for v in c.violations if not v.violation_type.value.startswith(("nl_", "missing_in_ir"))]
        if vis_fields is None:                    # NL→IR only
            for c in comps:
                c.violations = [v for v in c.violations if not v.violation_type.value.startswith(("ir_vis", "missing_in_vis"))]
    elif vis_fields is not None:
        comps = cmp.compare_no_ir(nl, _Bundle(vis_fields), orders)
    else:
        comps = []
    out["comparisons"] = comps
    out["failures"] += violation_dicts(comps)
    return out


__all__ = ["check_artifacts", "nl_fields_from_text", "violation_dicts", "FIELDS"]
