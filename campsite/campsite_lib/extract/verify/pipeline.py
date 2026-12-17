"""Verification in the default pipeline (verification plan, phase 5).

The VIS side of ``extract.run`` and of ``extract.check.check_artifacts`` is the verifier;
the legacy SI inversion (``vis_fields`` / ``vis_coder``) only runs behind
``--legacy-vis-extraction`` / ``legacy_vis=True``. This module turns verdicts into what
those paths emit:

  - ``vis_record``: the per-artifact ``vis_verdicts.json`` (verdict rows and witnesses per
    reference, code lines the witnesses cite, the opt-in compatibility tier in its own
    section);
  - ``vis_comparisons``: the comparison rows the review UI / ``campsite.db`` read. NL→IR
    stays the structural comparison; the VIS column shows the verdict (``vis_value``), the
    VIS pass flags are True for ``realized_*``, False for ``contradicted`` and for ``added``
    in the chart, None otherwise. ``contradicted`` verdicts become violations
    (``nl_vis_mismatch`` / ``ir_vis_mismatch``, ERROR); ``added`` in the chart becomes its own
    kind (``nl_vis_added`` / ``ir_vis_added``, WARN), code-only additions none;
  - ``verify_in_memory``: facts from code + DataFrame and verdicts, no run directory.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from ..ground_truth import FIELDS
from ...pipeline.si_comparators import DriftCriticality, DriftViolation, DriftViolationType, SIComparison
from .verifier import VERIFIER_VERSION, verify
from .witness import FieldVerdict

NOT_VERIFIED = "not verified"
NOT_CHECKED = "not checked"           # a field with no verdict (every coded field has a check since verify-v7)
_VIS_TYPES = ("ir_vis", "nl_vis", "missing_in_vis")


def display(v: FieldVerdict) -> str:
    """One verdict as a short string (``abstain: no_match``, ``specialized: >= (chart)``)."""
    if v.outcome == "abstain":
        return f"abstain: {v.reason}"
    if v.outcome == "specialized" and v.witness is not None:
        d = v.witness.data
        return f"specialized: {d.get('value')} ({d.get('where')})"
    if v.outcome == "added" and v.witness is not None:
        return f"added ({str(v.witness.data.get('where') or '').replace('_', ' ')})"
    return v.outcome


def field_displays(verdicts: list[FieldVerdict]) -> dict[str, str]:
    """Per SI field: its verdict, with its open-slot rows appended."""
    out: dict[str, str] = {}
    for v in verdicts:
        if not v.field_id.startswith(("slot:", "verifier:")):
            out[v.field_id] = display(v)
    for v in verdicts:
        if v.field_id.startswith("slot:"):
            parent = re.match(r"slot:([\w.]+?)(?:\[|\.underspecified|$)", v.field_id).group(1)
            slot = display(v)
            out[parent] = f"{out[parent]} · slot {slot}" if parent in out else f"slot {slot}"
    return out


def _passed(v: Optional[FieldVerdict]) -> Optional[bool]:
    if v is None:
        return None
    if v.outcome.startswith("realized_"):
        return True
    if v.outcome == "contradicted":
        return False
    if v.outcome == "added" and v.witness is not None and v.witness.data.get("where") == "chart":
        return False
    return None


def _added_in_chart(v: Optional[FieldVerdict]) -> bool:
    return v is not None and v.outcome == "added" and v.witness is not None and v.witness.data.get("where") == "chart"


def source_locations(verdicts: list[FieldVerdict]) -> dict[str, list[int]]:
    """Script lines the witnesses cite (traced calls, computed families), for code highlighting."""
    out: dict[str, set] = {}
    for v in verdicts:
        if v.witness is None:
            continue
        d = v.witness.data
        lines = {int(m) for e in d.get("elements") or [] for m in re.findall(r"@L(\d+)$|^computed:(\d+)$", str(e))
                 for m in m if m}
        if isinstance(d.get("line"), int):
            lines.add(d["line"])
        if lines:
            out.setdefault(v.field_id.removeprefix("slot:").split("[")[0], set()).update(lines)
    return {f: sorted(x) for f, x in sorted(out.items())}


def vis_record(results: Optional[dict], facts: Optional[dict] = None, compat: Optional[dict] = None,
               reason: str = "") -> dict:
    """``vis_verdicts.json`` for one artifact. ``results``: ``{source: (reference, verdicts)}``,
    or None when the artifact was not verified (``reason``)."""
    from .run import verdict_row
    if results is None:
        return {"verifier_version": VERIFIER_VERSION, "status": NOT_VERIFIED, "reason": reason}
    refs, locations = {}, {}
    for source, (ref, verdicts) in sorted(results.items()):
        refs[source] = {"reference_available": ref is not None,
                        "fields": {v.field_id: verdict_row(v) for v in verdicts},
                        "display": field_displays(verdicts),
                        "witnesses": {v.witness.id: v.witness.to_dict() for v in verdicts if v.witness is not None}}
        for f, lines in source_locations(verdicts).items():
            locations.setdefault(f, set()).update(lines)
    out = {"verifier_version": VERIFIER_VERSION, "status": "verified", "references": refs,
           "source_locations": {f: sorted(x) for f, x in sorted(locations.items())}}
    if facts is not None:
        out["facts"] = {"reproducibility": (facts.get("reproducibility") or {}).get("status"),
                        "render_failed": bool((facts.get("legacy") or {}).get("render_failed")),
                        "hashes": facts.get("hashes")}
    if compat is not None:
        out["compat"] = compat                    # never mixed with the deterministic verdicts
    return out


def vis_comparisons(nl_fields: dict, ir_fields: Optional[dict], nl_ir: Optional[list],
                    results: Optional[dict], reason: str = NOT_VERIFIED) -> list[SIComparison]:
    """Comparison rows: NL→IR as compared, VIS from the verdicts (see module docstring)."""
    base = {c.field_id: c for c in nl_ir or []}
    by_src: dict[str, dict[str, FieldVerdict]] = {}
    shown: dict[str, dict[str, str]] = {}
    for src, (_, verdicts) in (results or {}).items():
        by_src[src] = {v.field_id: v for v in verdicts}
        shown[src] = field_displays(verdicts)
    out = []
    for f in FIELDS:
        c = base.get(f) or SIComparison(f, nl_fields.get(f), (ir_fields or {}).get(f) if ir_fields is not None else None,
                                        None, None, None, None, None, None, None)
        c.violations = [v for v in c.violations if not v.violation_type.value.startswith(_VIS_TYPES)]
        if results is None:
            c.vis_value = reason
        elif len(shown) > 1:
            c.vis_value = " | ".join(f"{s.upper()}: {shown[s].get(f, NOT_CHECKED)}" for s in sorted(shown))
        else:
            c.vis_value = next(iter(shown.values())).get(f, NOT_CHECKED) if shown else reason
        nl_v, ir_v = by_src.get("nl", {}).get(f), by_src.get("ir", {}).get(f)
        c.nl_vis_pass, c.ir_vis_pass = _passed(nl_v), _passed(ir_v)
        c.nl_vis_similarity = c.ir_vis_similarity = None
        for v, kind, label, expected in ((nl_v, DriftViolationType.NL_VIS_MISMATCH, "NL", c.nl_value),
                                         (ir_v, DriftViolationType.IR_VIS_MISMATCH, "IR", c.ir_value)):
            if v is not None and v.outcome == "contradicted":
                c.violations.append(DriftViolation(f, kind, DriftCriticality.ERROR, expected, "contradicted",
                                                   f"VIS contradicts the {label} reference on {f} "
                                                   f"(witness {v.witness.id})"))
        for v, kind, label, expected in ((nl_v, DriftViolationType.NL_VIS_ADDED, "NL", c.nl_value),
                                         (ir_v, DriftViolationType.IR_VIS_ADDED, "IR", c.ir_value)):
            if _added_in_chart(v):
                c.violations.append(DriftViolation(f, kind, DriftCriticality.WARN, expected, "added",
                                                   f"VIS shows {f} that the {label} reference marks absent "
                                                   f"({v.detail or 'added'}; witness {v.witness.id})"))
        out.append(c)
    return out


def nl_ir_only(comps: list[SIComparison]) -> list[SIComparison]:
    """Drop the VIS pairs of a structural NL→IR→VIS comparison run with an empty VIS bundle."""
    for c in comps:
        c.violations = [v for v in c.violations if not v.violation_type.value.startswith(_VIS_TYPES)]
        c.vis_value = c.ir_vis_pass = c.nl_vis_pass = c.ir_vis_similarity = c.nl_vis_similarity = None
    return comps


def verify_in_memory(code: str, df, nl_fields: Optional[dict] = None, ir_text: Optional[str] = None,
                     disk_spec: Optional[dict] = None) -> tuple[dict, dict]:
    """``(facts, {source: (reference, verdicts)})`` for code + DataFrame, against the NL fields
    and / or the IR (references built leniently: problems become per-field abstentions)."""
    import polars as pl
    from .facts import facts_in_memory
    from .reference import _build, ir_reference

    facts, evidence = facts_in_memory(code, df, ir_text=ir_text or "", disk_spec=disk_spec)
    lf = pl.from_pandas(df).lazy()
    schema = dict(lf.collect_schema())
    refs: dict[str, Any] = {}
    if nl_fields:
        refs["nl"] = _build("", "nl", dict(nl_fields), strict=False, columns=list(schema))
    if ir_text:
        try:
            refs["ir"] = ir_reference("", ir_text, list(schema))
        except Exception:                          # an unparseable IR is reported on the NL→IR side
            refs["ir"] = None
    results = {}
    for src, ref in refs.items():
        verdicts = [] if ref is None else verify(facts, evidence, ref, lf, schema, code=code)
        results[src] = (ref, verdicts)
    return facts, results
