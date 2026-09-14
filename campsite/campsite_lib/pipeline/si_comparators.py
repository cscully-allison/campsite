"""Deterministic SI comparison between NL, IR, and VIS extraction bundles.

Comparison methods per field:
- Exact match: comparator, ref.type, qty.type, qty.uncertainty.propagation, event.partition
- List-set (any-match): qty.uncertainty.type, qty.uncertainty.form
- BoW cosine (threshold 0.90): ref.value, qty.root
- Greedy all-to-all BoW: qty.model, conditions (unordered lists)

Score logging: all cosine and list-set comparisons always emit an entry in
SIComparison.scores regardless of pass/fail. Exact-match fields do not.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from ..contracts import BOW_COSINE_THRESHOLD
from .records import SIBundle

try:
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False


# ── Local violation type (pipeline-specific, no dep on si_checkers) ───────────

class DriftViolationType(str, Enum):
    NL_IR_MISMATCH      = "nl_ir_mismatch"
    IR_VIS_MISMATCH     = "ir_vis_mismatch"
    NL_VIS_MISMATCH     = "nl_vis_mismatch"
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


# ── BoW helpers ───────────────────────────────────────────────────────────────

def _bow_cosine(text_a: str, text_b: str) -> float:
    """Return BoW cosine similarity between two strings.

    Falls back to exact string match (0.0 or 1.0) if sklearn is unavailable.
    """
    if not text_a and not text_b:
        return 1.0
    if not text_a or not text_b:
        return 0.0
    if not _SKLEARN_AVAILABLE:
        return 1.0 if text_a.strip().lower() == text_b.strip().lower() else 0.0
    try:
        vec = CountVectorizer().fit_transform([str(text_a), str(text_b)])
        sim = cosine_similarity(vec[0], vec[1])
        return float(sim[0, 0])
    except Exception:
        return 1.0 if str(text_a).strip().lower() == str(text_b).strip().lower() else 0.0


def _greedy_match_lists(
    source: list[str],
    target: list[str],
    threshold: float = BOW_COSINE_THRESHOLD,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """All-to-all BoW cosine + greedy best-match assignment.

    Returns:
        matched: list of (src_idx, tgt_idx, similarity)
        unmatched_src: source indices with no match above threshold
        unmatched_tgt: target indices with no match above threshold
    """
    if not source or not target:
        return [], list(range(len(source))), list(range(len(target)))

    n, m = len(source), len(target)
    matrix = [[_bow_cosine(source[i], target[j]) for j in range(m)] for i in range(n)]

    used_src: set[int] = set()
    used_tgt: set[int] = set()
    matched: list[tuple[int, int, float]] = []

    candidates = sorted(
        [(matrix[i][j], i, j) for i in range(n) for j in range(m) if matrix[i][j] >= threshold],
        key=lambda t: -t[0],
    )
    for sim, i, j in candidates:
        if i not in used_src and j not in used_tgt:
            matched.append((i, j, sim))
            used_src.add(i)
            used_tgt.add(j)

    unmatched_src = [i for i in range(n) if i not in used_src]
    unmatched_tgt = [j for j in range(m) if j not in used_tgt]
    return matched, unmatched_src, unmatched_tgt


def _list_item_text(item: Any) -> str:
    """Flatten a condition or model dict to a comparison string."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        parts = []
        for key in ("attr", "outcome", "model_class", "role", "values", "predictors", "assumptions"):
            val = item.get(key)
            if val is not None:
                if isinstance(val, list):
                    parts.append(" ".join(str(v) for v in val))
                else:
                    parts.append(str(val))
        return " ".join(parts)
    return str(item)


# ── Core comparator ───────────────────────────────────────────────────────────

_EXACT_FIELDS = frozenset([
    "comparator", "ref.type", "qty.type",
    "qty.uncertainty.propagation",
    "event.partition",
])

_LIST_SET_FIELDS = frozenset(["qty.uncertainty.type", "qty.uncertainty.form"])

_BOW_SCALAR_FIELDS = frozenset(["ref.value", "qty.root"])

_BOW_LIST_FIELDS = frozenset(["qty.model", "conditions"])

_ALL_FIELDS = sorted(_EXACT_FIELDS | _LIST_SET_FIELDS | _BOW_SCALAR_FIELDS | _BOW_LIST_FIELDS)


class SIComparatorRunner:
    """Runs deterministic SI comparison for one hypothesis's SI bundles."""

    threshold: float = BOW_COSINE_THRESHOLD

    def compare_ir(
        self,
        nl_bundle: SIBundle,
        ir_bundle: SIBundle,
        vis_bundle: SIBundle,
    ) -> list[SIComparison]:
        results = []
        for fid in _ALL_FIELDS:
            nl_val = nl_bundle.fields.get(fid)
            ir_val = ir_bundle.fields.get(fid)
            vis_val = vis_bundle.fields.get(fid)
            results.append(self._compare(fid, nl_val, ir_val, vis_val, condition=1))
        return results

    def compare_no_ir(
        self,
        nl_bundle: SIBundle,
        vis_bundle: SIBundle,
    ) -> list[SIComparison]:
        results = []
        for fid in _ALL_FIELDS:
            nl_val = nl_bundle.fields.get(fid)
            vis_val = vis_bundle.fields.get(fid)
            results.append(self._compare(fid, nl_val, None, vis_val, condition=2))
        return results

    def _compare(
        self, field_id: str, nl: Any, ir: Any, vis: Any, condition: int
    ) -> SIComparison:
        if field_id in _EXACT_FIELDS:
            return self._exact_match(field_id, nl, ir, vis, condition)
        if field_id in _LIST_SET_FIELDS:
            return self._list_set_match(field_id, nl, ir, vis, condition)
        if field_id in _BOW_SCALAR_FIELDS:
            return self._bow_scalar(field_id, nl, ir, vis, condition)
        if field_id in _BOW_LIST_FIELDS:
            return self._bow_list(field_id, nl, ir, vis, condition)
        return self._exact_match(field_id, nl, ir, vis, condition)

    # ── Exact match ───────────────────────────────────────────────────────────

    def _exact_match(
        self, field_id: str, nl: Any, ir: Any, vis: Any, condition: int
    ) -> SIComparison:
        violations: list[DriftViolation] = []

        nl_ir_pass = nl_ir_sim = None
        ir_vis_pass = ir_vis_sim = None

        if condition == 1:
            if nl is not None and ir is not None:
                nl_ir_pass = nl == ir
                nl_ir_sim = 1.0 if nl_ir_pass else 0.0
                if not nl_ir_pass:
                    violations.append(DriftViolation(
                        field_id=field_id,
                        violation_type=DriftViolationType.NL_IR_MISMATCH,
                        criticality=DriftCriticality.WARN,
                        expected=nl, observed=ir,
                        message=f"NL→IR mismatch: {nl!r} vs {ir!r}",
                    ))
            elif nl is None and ir is None:
                nl_ir_pass, nl_ir_sim = True, 1.0
            else:
                nl_ir_pass, nl_ir_sim = False, 0.0

            if ir is not None and vis is not None:
                ir_vis_pass = ir == vis
                ir_vis_sim = 1.0 if ir_vis_pass else 0.0
                if not ir_vis_pass:
                    violations.append(DriftViolation(
                        field_id=field_id,
                        violation_type=DriftViolationType.IR_VIS_MISMATCH,
                        criticality=DriftCriticality.WARN,
                        expected=ir, observed=vis,
                        message=f"IR→VIS mismatch: {ir!r} vs {vis!r}",
                    ))
            elif ir is None and vis is None:
                ir_vis_pass, ir_vis_sim = True, 1.0
            else:
                ir_vis_pass, ir_vis_sim = False, 0.0

        nl_vis_pass = nl_vis_sim = None
        if nl is not None and vis is not None:
            nl_vis_pass = nl == vis
            nl_vis_sim = 1.0 if nl_vis_pass else 0.0
            if not nl_vis_pass and condition == 2:
                violations.append(DriftViolation(
                    field_id=field_id,
                    violation_type=DriftViolationType.NL_VIS_MISMATCH,
                    criticality=DriftCriticality.WARN,
                    expected=nl, observed=vis,
                    message=f"NL→VIS mismatch: {nl!r} vs {vis!r}",
                ))
        elif nl is None and vis is None:
            nl_vis_pass, nl_vis_sim = True, 1.0
        else:
            nl_vis_pass, nl_vis_sim = False, 0.0

        return SIComparison(
            field_id=field_id,
            nl_value=nl, ir_value=ir, vis_value=vis,
            nl_ir_pass=nl_ir_pass, ir_vis_pass=ir_vis_pass, nl_vis_pass=nl_vis_pass,
            nl_ir_similarity=nl_ir_sim, ir_vis_similarity=ir_vis_sim,
            nl_vis_similarity=nl_vis_sim, violations=violations,
        )

    # ── BoW scalar ────────────────────────────────────────────────────────────

    def _bow_scalar(
        self, field_id: str, nl: Any, ir: Any, vis: Any, condition: int
    ) -> SIComparison:
        violations: list[DriftViolation] = []
        scores: list[dict] = []
        threshold = self.threshold

        nl_ir_pass = nl_ir_sim = None
        ir_vis_pass = ir_vis_sim = None

        if condition == 1:
            if nl is not None and ir is not None:
                nl_ir_sim = _bow_cosine(str(nl), str(ir))
                nl_ir_pass = nl_ir_sim >= threshold
                scores.append({"pair": "nl_ir", "similarity": round(nl_ir_sim, 4)})
                if not nl_ir_pass:
                    violations.append(DriftViolation(
                        field_id=field_id,
                        violation_type=DriftViolationType.NL_IR_MISMATCH,
                        criticality=DriftCriticality.WARN,
                        expected=nl, observed=ir,
                        message=f"NL→IR BoW similarity {nl_ir_sim:.2f} below threshold {threshold}",
                    ))
            elif nl is None and ir is None:
                nl_ir_pass, nl_ir_sim = True, 1.0
            else:
                nl_ir_pass, nl_ir_sim = False, 0.0

            if ir is not None and vis is not None:
                ir_vis_sim = _bow_cosine(str(ir), str(vis))
                ir_vis_pass = ir_vis_sim >= threshold
                scores.append({"pair": "ir_vis", "similarity": round(ir_vis_sim, 4)})
                if not ir_vis_pass:
                    violations.append(DriftViolation(
                        field_id=field_id,
                        violation_type=DriftViolationType.IR_VIS_MISMATCH,
                        criticality=DriftCriticality.WARN,
                        expected=ir, observed=vis,
                        message=f"IR→VIS BoW similarity {ir_vis_sim:.2f} below threshold {threshold}",
                    ))
            elif ir is None and vis is None:
                ir_vis_pass, ir_vis_sim = True, 1.0
            else:
                ir_vis_pass, ir_vis_sim = False, 0.0

        nl_vis_pass = nl_vis_sim = None
        if nl is not None and vis is not None:
            nl_vis_sim = _bow_cosine(str(nl), str(vis))
            nl_vis_pass = nl_vis_sim >= threshold
            scores.append({"pair": "nl_vis", "similarity": round(nl_vis_sim, 4)})
            if not nl_vis_pass and condition == 2:
                violations.append(DriftViolation(
                    field_id=field_id,
                    violation_type=DriftViolationType.NL_VIS_MISMATCH,
                    criticality=DriftCriticality.WARN,
                    expected=nl, observed=vis,
                    message=f"NL→VIS BoW similarity {nl_vis_sim:.2f} below threshold {threshold}",
                ))
        elif nl is None and vis is None:
            nl_vis_pass, nl_vis_sim = True, 1.0
        else:
            nl_vis_pass, nl_vis_sim = False, 0.0

        return SIComparison(
            field_id=field_id,
            nl_value=nl, ir_value=ir, vis_value=vis,
            nl_ir_pass=nl_ir_pass, ir_vis_pass=ir_vis_pass, nl_vis_pass=nl_vis_pass,
            nl_ir_similarity=nl_ir_sim, ir_vis_similarity=ir_vis_sim,
            nl_vis_similarity=nl_vis_sim, violations=violations, scores=scores,
        )

    # ── BoW list (conditions, qty.model) ─────────────────────────────────────

    def _bow_list(
        self, field_id: str, nl: Any, ir: Any, vis: Any, condition: int
    ) -> SIComparison:
        violations: list[DriftViolation] = []
        scores: list[dict] = []
        threshold = self.threshold

        nl_list: list = nl if isinstance(nl, list) else ([nl] if nl is not None else [])
        ir_list: list = ir if isinstance(ir, list) else ([ir] if ir is not None else [])
        vis_list: list = vis if isinstance(vis, list) else ([vis] if vis is not None else [])

        nl_texts = [_list_item_text(x) for x in nl_list]
        ir_texts = [_list_item_text(x) for x in ir_list]
        vis_texts = [_list_item_text(x) for x in vis_list]

        nl_ir_pass = nl_ir_sim = None
        ir_vis_pass = ir_vis_sim = None

        if condition == 1:
            if not nl_texts and not ir_texts:
                nl_ir_pass, nl_ir_sim = True, 1.0
            elif nl_texts or ir_texts:
                matched, unmatched_nl, unmatched_ir = _greedy_match_lists(nl_texts, ir_texts, threshold)
                sims = [s for _, _, s in matched]
                nl_ir_sim = sum(sims) / max(len(nl_texts), len(ir_texts)) if sims else 0.0
                nl_ir_pass = not unmatched_nl and not unmatched_ir
                scores.append({"pair": "nl_ir", "similarity": round(nl_ir_sim, 4)})
                for idx in unmatched_nl:
                    violations.append(DriftViolation(
                        field_id=field_id,
                        violation_type=DriftViolationType.MISSING_IN_IR,
                        criticality=DriftCriticality.WARN,
                        expected=nl_texts[idx], observed=None,
                        message=f"NL item not matched in IR: {nl_texts[idx]!r}",
                    ))

            if not ir_texts and not vis_texts:
                ir_vis_pass, ir_vis_sim = True, 1.0
            elif ir_texts or vis_texts:
                matched2, unmatched_ir2, _ = _greedy_match_lists(ir_texts, vis_texts, threshold)
                sims2 = [s for _, _, s in matched2]
                ir_vis_sim = sum(sims2) / max(len(ir_texts), len(vis_texts)) if sims2 else 0.0
                ir_vis_pass = not unmatched_ir2
                scores.append({"pair": "ir_vis", "similarity": round(ir_vis_sim, 4)})
                for idx in unmatched_ir2:
                    violations.append(DriftViolation(
                        field_id=field_id,
                        violation_type=DriftViolationType.MISSING_IN_VIS,
                        criticality=DriftCriticality.WARN,
                        expected=ir_texts[idx], observed=None,
                        message=f"IR item not matched in VIS: {ir_texts[idx]!r}",
                    ))

        nl_vis_pass = nl_vis_sim = None
        if not nl_texts and not vis_texts:
            nl_vis_pass, nl_vis_sim = True, 1.0
        elif nl_texts or vis_texts:
            matched3, unmatched_nl3, _ = _greedy_match_lists(nl_texts, vis_texts, threshold)
            sims3 = [s for _, _, s in matched3]
            nl_vis_sim = sum(sims3) / max(len(nl_texts), len(vis_texts)) if sims3 else 0.0
            nl_vis_pass = not unmatched_nl3
            scores.append({"pair": "nl_vis", "similarity": round(nl_vis_sim, 4)})
            if not nl_vis_pass and condition == 2:
                for idx in unmatched_nl3:
                    violations.append(DriftViolation(
                        field_id=field_id,
                        violation_type=DriftViolationType.NL_VIS_MISMATCH,
                        criticality=DriftCriticality.WARN,
                        expected=nl_texts[idx], observed=None,
                        message=f"NL item not matched in VIS: {nl_texts[idx]!r}",
                    ))

        return SIComparison(
            field_id=field_id,
            nl_value=nl, ir_value=ir, vis_value=vis,
            nl_ir_pass=nl_ir_pass, ir_vis_pass=ir_vis_pass, nl_vis_pass=nl_vis_pass,
            nl_ir_similarity=nl_ir_sim, ir_vis_similarity=ir_vis_sim,
            nl_vis_similarity=nl_vis_sim, violations=violations, scores=scores,
        )

    # ── List-set match (qty.uncertainty.type, qty.uncertainty.form) ───────────

    def _list_set_match(
        self, field_id: str, nl: Any, ir: Any, vis: Any, condition: int
    ) -> SIComparison:
        """Any-one-element match. Pass if source ∩ target is non-empty.

        Treats scalar values as single-element sets. Always emits a score entry
        with matched/extra_source/extra_target counts. Violation messages include
        element counts for both sides.
        """
        violations: list[DriftViolation] = []
        scores: list[dict] = []

        def _to_set(v: Any) -> set:
            if v is None:
                return set()
            if isinstance(v, list):
                return {str(x) for x in v if x is not None}
            return {str(v)}

        def _jaccard(a: set, b: set) -> float:
            union = a | b
            if not union:
                return 1.0
            return len(a & b) / len(union)

        def _measure(src: set, tgt: set, pair: str) -> tuple[bool, float]:
            """Compute and log a score entry. Returns (passed, jaccard_sim)."""
            intersection = src & tgt
            matched = len(intersection)
            scores.append({
                "pair": pair,
                "matched": matched,
                "extra_source": len(src - intersection),
                "extra_target": len(tgt - intersection),
            })
            return matched >= 1, _jaccard(src, tgt)

        nl_set = _to_set(nl)
        ir_set = _to_set(ir)
        vis_set = _to_set(vis)

        nl_ir_pass = nl_ir_sim = None
        ir_vis_pass = ir_vis_sim = None

        if condition == 1:
            if not nl_set and not ir_set:
                nl_ir_pass, nl_ir_sim = True, 1.0
            elif nl_set or ir_set:
                nl_ir_pass, nl_ir_sim = _measure(nl_set, ir_set, "nl_ir")
                if not nl_ir_pass:
                    violations.append(DriftViolation(
                        field_id=field_id,
                        violation_type=DriftViolationType.NL_IR_MISMATCH,
                        criticality=DriftCriticality.WARN,
                        expected=sorted(nl_set), observed=sorted(ir_set),
                        message=(
                            f"NL→IR no match: NL has {len(nl_set)} element(s) {sorted(nl_set)}, "
                            f"IR has {len(ir_set)} element(s) {sorted(ir_set)}"
                        ),
                    ))

            if not ir_set and not vis_set:
                ir_vis_pass, ir_vis_sim = True, 1.0
            elif ir_set or vis_set:
                ir_vis_pass, ir_vis_sim = _measure(ir_set, vis_set, "ir_vis")
                if not ir_vis_pass:
                    violations.append(DriftViolation(
                        field_id=field_id,
                        violation_type=DriftViolationType.IR_VIS_MISMATCH,
                        criticality=DriftCriticality.WARN,
                        expected=sorted(ir_set), observed=sorted(vis_set),
                        message=(
                            f"IR→VIS no match: IR has {len(ir_set)} element(s) {sorted(ir_set)}, "
                            f"VIS has {len(vis_set)} element(s) {sorted(vis_set)}"
                        ),
                    ))

        nl_vis_pass = nl_vis_sim = None
        if not nl_set and not vis_set:
            nl_vis_pass, nl_vis_sim = True, 1.0
        elif nl_set or vis_set:
            nl_vis_pass, nl_vis_sim = _measure(nl_set, vis_set, "nl_vis")
            if not nl_vis_pass and condition == 2:
                violations.append(DriftViolation(
                    field_id=field_id,
                    violation_type=DriftViolationType.NL_VIS_MISMATCH,
                    criticality=DriftCriticality.WARN,
                    expected=sorted(nl_set), observed=sorted(vis_set),
                    message=(
                        f"NL→VIS no match: NL has {len(nl_set)} element(s) {sorted(nl_set)}, "
                        f"VIS has {len(vis_set)} element(s) {sorted(vis_set)}"
                    ),
                ))

        return SIComparison(
            field_id=field_id,
            nl_value=nl, ir_value=ir, vis_value=vis,
            nl_ir_pass=nl_ir_pass, ir_vis_pass=ir_vis_pass, nl_vis_pass=nl_vis_pass,
            nl_ir_similarity=nl_ir_sim, ir_vis_similarity=ir_vis_sim,
            nl_vis_similarity=nl_vis_sim, violations=violations, scores=scores,
        )
