"""In-memory extraction + comparison for one set of artifacts.

Shared by the interactive paths (``Campsite.check_pipeline``, the server's ``/parse``
route, ``PipelineDebugger``), so they use the same extractors as the post-hoc
``extract.run`` command. The VIS side is the verifier, run in memory (phase 5);
``legacy_vis=True`` restores the SI-inversion rules (``vis_fields``):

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
                    columns: Optional[list] = None, legacy_vis: bool = False) -> dict[str, Any]:
    """Extract the IR semantic invariants, compare them with the NL values, and verify the
    visualization against the NL fields and the IR.

    Any of the inputs may be missing: with no code (or no DataFrame to run it on) only NL→IR
    is compared; with no NL the VIS check is against the IR only. ``out["vis"]``:
    ``{"fields": verdict per field, "verdicts": {source: rows}, "provenance": {},
    "render_failed", "error"}``; ``legacy_vis`` gives the old SI-inversion bundle instead.
    """
    if not legacy_vis:
        return _check_verified(nl_fields, ir_text, code, df, disk_spec, columns)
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


def _check_verified(nl_fields, ir_text, code, df, disk_spec, columns) -> dict[str, Any]:
    from .verify.pipeline import field_displays, nl_ir_only, vis_comparisons, verify_in_memory
    from .verify.run import verdict_row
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
    results = None
    if code and df is not None and (nl_fields or ir_text):
        facts, results = verify_in_memory(code, df, nl_fields=nl_fields, ir_text=ir_text, disk_spec=disk_spec)
        legacy = facts.get("legacy") or {}
        primary = results.get("nl") or results.get("ir") or (None, [])
        out["facts"] = facts
        out["vis"] = {"fields": field_displays(primary[1]), "provenance": {},
                      "verdicts": {src: [verdict_row(v) for v in vs] for src, (_, vs) in results.items()},
                      "render_failed": bool(legacy.get("render_failed")), "error": legacy.get("error")}
    cmp = StructuralComparator(columns or (list(df.columns) if df is not None else None))
    nl = _Bundle(nl_fields or {})
    nl_ir = None
    if ir_fields is not None and nl_fields:
        nl_ir = nl_ir_only(cmp.compare_ir(nl, _Bundle(ir_fields), _Bundle({}), orders))
    if nl_ir is not None or results is not None:
        comps = vis_comparisons(nl_fields or {}, ir_fields, nl_ir, results, "not verified (no code or data)")
        if results is None:                        # NL→IR only: no VIS column
            for c in comps:
                c.vis_value = None
        comps = [c for c in comps if nl_ir is not None or c.vis_value is not None]
    else:
        comps = []
    out["comparisons"] = comps
    out["failures"] += violation_dicts(comps)
    return out


__all__ = ["check_artifacts", "nl_fields_from_text", "violation_dicts", "FIELDS"]
