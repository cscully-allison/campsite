"""Structural SI comparison through the codebook.

Replaces the former bag-of-words SIComparatorRunner (same
``compare_ir`` / ``compare_no_ir`` interface and ``SIComparison`` records, so the
existing writers, SQLite sidecar and review frontend work unchanged):

  - every value is normalised with ``codebook.normalize`` (vocabulary aliases, ᚦ/Þ,
    number formats, column snapping, prose templates, model-name keys);
  - two values pass iff their normalised forms are equal;
  - similarity is 1/0 for scalars, Jaccard for set-valued fields and item lists
    (conditions, models), and a token overlap for expressions (qty.root, ref.value);
  - a side with no value (``None``) yields a MISSING_IN_* violation, a mismatch an
    *_MISMATCH violation (both WARN), matching the existing semantics;
  - comparator and ref.value are orientation-aware: when ``orders`` (from
    ``orientation.orders_for``) show the two sides take the difference in opposite
    operand orders, the second side is reflected (``b - a <= -k`` → ``a - b >= k``)
    before comparing. Without known orders the comparison is strict.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from ..pipeline.si_comparators import (
    DriftCriticality,
    DriftViolation,
    DriftViolationType,
    SIComparison,
)
from .codebook import normalize
from .orientation import reflect, reversed_orders
from .ground_truth import FIELDS

_TOKENS = re.compile(r"[A-Za-z_][\w.]*|\d+(?:\.\d+)?")


def _similarity(field_id: str, a: Any, b: Any) -> float:
    if a == b:
        return 1.0
    if isinstance(a, list) and isinstance(b, list):
        sa, sb = set(map(str, a)), set(map(str, b))
        return len(sa & sb) / len(sa | sb) if sa | sb else 1.0
    if field_id in ("qty.root", "ref.value"):
        ta, tb = set(_TOKENS.findall(str(a))), set(_TOKENS.findall(str(b)))
        return len(ta & tb) / len(ta | tb) if ta | tb else 0.0
    return 0.0


class StructuralComparator:
    """Codebook-normalised, structure-aware SI comparison."""

    def __init__(self, columns: Optional[list[str]] = None):
        self.columns = columns or []

    def compare_ir(self, nl_bundle, ir_bundle, vis_bundle, orders: Optional[dict] = None) -> list[SIComparison]:
        return [self._compare(f, nl_bundle.fields.get(f), ir_bundle.fields.get(f), vis_bundle.fields.get(f), True,
                              orders or {})
                for f in FIELDS]

    def compare_no_ir(self, nl_bundle, vis_bundle, orders: Optional[dict] = None) -> list[SIComparison]:
        return [self._compare(f, nl_bundle.fields.get(f), None, vis_bundle.fields.get(f), False, orders or {})
                for f in FIELDS]

    def _pair(self, field_id, a, b, src: str, tgt: str, violations: list,
              orders: Optional[dict] = None) -> tuple[Optional[bool], Optional[float]]:
        if a is None and b is None:
            return None, None
        if a is None or b is None:
            missing = DriftViolationType.MISSING_IN_IR if tgt == "ir" and b is None else \
                DriftViolationType.MISSING_IN_VIS if b is None else None
            if missing is not None:
                violations.append(DriftViolation(field_id, missing, DriftCriticality.WARN, a, b,
                                                 f"{src.upper()} value has no counterpart in {tgt.upper()}"))
            return False, 0.0
        note = ""
        if field_id in ("comparator", "ref.value") and reversed_orders((orders or {}).get(src), (orders or {}).get(tgt)):
            b_cmp, note = reflect(field_id, b), f" ({tgt.upper()} difference reversed relative to {src.upper()})"
        else:
            b_cmp = b
        na, nb = normalize(field_id, a, self.columns), normalize(field_id, b_cmp, self.columns)
        ok = na == nb
        if not ok:
            kind = {("nl", "ir"): DriftViolationType.NL_IR_MISMATCH, ("ir", "vis"): DriftViolationType.IR_VIS_MISMATCH,
                    ("nl", "vis"): DriftViolationType.NL_VIS_MISMATCH}[(src, tgt)]
            violations.append(DriftViolation(field_id, kind, DriftCriticality.WARN, a, b,
                                             f"{src.upper()}→{tgt.upper()} mismatch: {na!r} vs {nb!r}{note}"))
        return ok, _similarity(field_id, na, nb)

    def _compare(self, field_id, nl, ir, vis, with_ir: bool, orders: Optional[dict] = None) -> SIComparison:
        violations: list[DriftViolation] = []
        nl_ir = self._pair(field_id, nl, ir, "nl", "ir", violations, orders) if with_ir else (None, None)
        ir_vis = self._pair(field_id, ir, vis, "ir", "vis", violations, orders) if with_ir else (None, None)
        nl_vis = self._pair(field_id, nl, vis, "nl", "vis", violations, orders) if not with_ir else (None, None)
        return SIComparison(
            field_id=field_id, nl_value=nl, ir_value=ir if with_ir else None, vis_value=vis,
            nl_ir_pass=nl_ir[0], ir_vis_pass=ir_vis[0], nl_vis_pass=nl_vis[0],
            nl_ir_similarity=nl_ir[1], ir_vis_similarity=ir_vis[1], nl_vis_similarity=nl_vis[1],
            violations=violations,
            scores=[{"pair": p, "similarity": s} for p, (_, s) in
                    (("nl_ir", nl_ir), ("ir_vis", ir_vis), ("nl_vis", nl_vis)) if s is not None],
        )
