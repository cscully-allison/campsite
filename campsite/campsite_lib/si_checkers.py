"""Semantic Invariant Checkers for the 11-field SI field set.

Each CanonicalFieldChecker extracts one SI field from IR and/or artifact,
then compares across representation pairs (NL→IR, IR→VIS, NL→VIS).

The 11 SI fields:
  comparator, ref.type, ref.value, qty.type, qty.root,
  qty.uncertainty.type, qty.uncertainty.form, qty.uncertainty.propagation,
  qty.model, event.partition, conditions
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from .ir_ast import VALID_COMPARATORS
from .contracts import (
    BOW_COSINE_THRESHOLD,
    REF_TYPES, QTY_TYPES,
    UNCERTAINTY_TYPES, UNCERTAINTY_FORMS, UNCERTAINTY_PROPAGATIONS,
    PARTITION_STRUCTURES,
    COLLAPSING_AGGREGATES, UNCERTAINTY_FUNCS, ASSOCIATION_FUNCS,
)

# ── Enums ─────────────────────────────────────────────────────────────────────

class ViolationType(str, Enum):
    MISSING_IN_NL       = "missing_in_nl"
    MISSING_IN_IR       = "missing_in_ir"
    MISSING_IN_ARTIFACT = "missing_in_artifact"
    NL_IR_MISMATCH      = "nl_ir_mismatch"
    IR_ARTIFACT_MISMATCH = "ir_artifact_mismatch"
    NL_ARTIFACT_MISMATCH = "nl_artifact_mismatch"
    MALFORMED           = "malformed"


class Criticality(str, Enum):
    WARN = "warn"
    FAIL = "fail"


# ── Comparator decomposition ──────────────────────────────────────────────────

class ComparatorDirection(str, Enum):
    GREATER = "greater"
    LESS    = "less"
    NONE    = "none"

class ComparatorStrictness(str, Enum):
    STRICT    = "strict"
    INCLUSIVE = "inclusive"
    NA        = "na"

class ComparatorPolarity(str, Enum):
    EQUAL   = "equal"
    UNEQUAL = "unequal"
    NA      = "na"

class ComparatorForm(str, Enum):
    BINARY      = "binary"
    RANGE       = "range"
    SET         = "set"
    UNSPECIFIED = "unspecified"


_COMPARATOR_DECOMPOSITION: dict[str, dict[str, str]] = {
    ">":       {"direction": "greater", "strictness": "strict",    "polarity": "na",      "form": "binary"},
    "<":       {"direction": "less",    "strictness": "strict",    "polarity": "na",      "form": "binary"},
    ">=":      {"direction": "greater", "strictness": "inclusive", "polarity": "na",      "form": "binary"},
    "<=":      {"direction": "less",    "strictness": "inclusive", "polarity": "na",      "form": "binary"},
    "=":       {"direction": "none",    "strictness": "na",        "polarity": "equal",   "form": "binary"},
    "!=":      {"direction": "none",    "strictness": "na",        "polarity": "unequal", "form": "binary"},
    "BETWEEN": {"direction": "none",    "strictness": "na",        "polarity": "na",      "form": "range"},
    "IN":      {"direction": "none",    "strictness": "na",        "polarity": "na",      "form": "set"},
}


def decompose_comparator(operator: Optional[str]) -> dict[str, str]:
    if operator and operator in _COMPARATOR_DECOMPOSITION:
        return dict(_COMPARATOR_DECOMPOSITION[operator])
    return {"direction": "none", "strictness": "na", "polarity": "na", "form": "unspecified"}


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class Violation:
    invariantID:  str
    violationType: ViolationType
    message:      str
    criticality:  Criticality
    expected:     Optional[Any] = None
    observed:     Any = None

    def to_dict(self) -> dict:
        return {
            "invariantID":   self.invariantID,
            "violationType": self.violationType.value,
            "message":       self.message,
            "criticality":   self.criticality.value,
            "expected":      self.expected,
            "observed":      self.observed,
        }


@dataclass
class ExtractedValue:
    value:      Any = None
    exists:     bool = False
    confidence: float = 1.0
    metadata:   dict = field(default_factory=dict)


@dataclass
class ConditionRecord:
    attr:    str = ""
    role:    str = ""
    values:  str = ""
    ordered: bool = False


# ── Representation labels ─────────────────────────────────────────────────────

_VIOLATION_TYPE_MAP = {
    "NL":  ViolationType.MISSING_IN_NL,
    "IR":  ViolationType.MISSING_IN_IR,
    "ART": ViolationType.MISSING_IN_ARTIFACT,
}

_PAIRWISE_VIOLATION_TYPE_MAP = {
    "PW-NLIR":  ViolationType.NL_IR_MISMATCH,
    "PW-IRART": ViolationType.IR_ARTIFACT_MISMATCH,
    "PW-NLART": ViolationType.NL_ARTIFACT_MISMATCH,
}


# ── BoW cosine similarity ─────────────────────────────────────────────────────

def _bow_cosine(text_a: str, text_b: str) -> float:
    """Bag-of-Words cosine similarity. Falls back to exact-match on import error."""
    if not text_a or not text_b:
        return 1.0 if text_a == text_b else 0.0
    try:
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vec = CountVectorizer()
        mat = vec.fit_transform([text_a, text_b])
        return float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
    except Exception:
        return 1.0 if text_a == text_b else 0.0


def _greedy_match_lists(
    source_texts: list[str],
    target_texts: list[str],
    threshold: float = BOW_COSINE_THRESHOLD,
) -> list[tuple[int, int, float]]:
    """All-to-all BoW cosine + greedy best-match assignment.

    Returns list of (source_idx, target_idx, similarity) for pairs
    above threshold. Unmatched items are absent from the result.
    """
    if not source_texts or not target_texts:
        return []
    matrix = [
        [_bow_cosine(s, t) for t in target_texts]
        for s in source_texts
    ]
    matched, s_used, t_used = [], set(), set()
    while True:
        best_sim, best_si, best_ti = -1.0, -1, -1
        for si, row in enumerate(matrix):
            if si in s_used:
                continue
            for ti, sim in enumerate(row):
                if ti in t_used or sim <= best_sim:
                    continue
                best_sim, best_si, best_ti = sim, si, ti
        if best_si < 0 or best_sim < threshold:
            break
        matched.append((best_si, best_ti, best_sim))
        s_used.add(best_si)
        t_used.add(best_ti)
    return matched


# ── IR walking helpers ────────────────────────────────────────────────────────

def _dataclass_to_dict(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {f: _dataclass_to_dict(getattr(obj, f)) for f in obj.__dataclass_fields__}
    if isinstance(obj, list):
        return [_dataclass_to_dict(i) for i in obj]
    if isinstance(obj, tuple):
        return list(obj)
    return obj


def _ensure_dict(ir: Any) -> dict:
    if ir is None:
        return {}
    if hasattr(ir, "to_dict"):
        return ir.to_dict()
    if hasattr(ir, "__dataclass_fields__"):
        return _dataclass_to_dict(ir)
    return ir


def _is_error_node(node: Any) -> bool:
    return isinstance(node, dict) and node.get("type") == "error"


def _malformed_extracted(node: dict) -> ExtractedValue:
    return ExtractedValue(
        value=None, exists=False,
        metadata={
            "malformed": True,
            "boundary": node.get("boundary", ""),
            "message": node.get("message", ""),
        },
    )


def _collect_predicates(node: dict) -> list[dict]:
    """Walk event/quantity subtree and collect all simple predicates."""
    if not isinstance(node, dict):
        return []
    predicates = []
    pred = node.get("predicate")
    if isinstance(pred, dict):
        predicates.extend(_flatten_predicate(pred))
    for key in ("quantity", "referent", "estimand", "expr", "lhs", "rhs"):
        child = node.get(key)
        if isinstance(child, dict):
            predicates.extend(_collect_predicates(child))
    return predicates


def _flatten_predicate(pred: dict) -> list[dict]:
    if pred.get("kind") in ("conjunction", "disjunction"):
        parts = []
        if pred.get("lhs"):
            parts.extend(_flatten_predicate(pred["lhs"]))
        if pred.get("rhs"):
            parts.extend(_flatten_predicate(pred["rhs"]))
        return parts
    return [{"attr": pred.get("attr"), "comparator": pred.get("comparator"), "value": pred.get("value")}]


def _extract_partition_attrs(partition: dict) -> list[str]:
    if not isinstance(partition, dict):
        return []
    t = partition.get("type")
    if t == "partition":
        attr = partition.get("attr", "")
        return [attr] if attr else []
    if t == "each_partition":
        gk = partition.get("grouping_key", {})
        attr = gk.get("attr", "") if isinstance(gk, dict) else ""
        return [attr] if attr else []
    if t == "pairs_partition":
        gk = partition.get("grouping_key", {})
        attr = gk.get("attr", "") if isinstance(gk, dict) else ""
        return [attr] if attr else []
    if t == "cross_partition":
        return (
            _extract_partition_attrs(partition.get("lhs", {}))
            + _extract_partition_attrs(partition.get("rhs", {}))
        )
    return []


def _walk_quantity(node: dict, depth: int = 0, inside_predicate: bool = False) -> list[dict]:
    """Walk quantity/expr subtree, yielding all non-predicate AST nodes."""
    if not isinstance(node, dict) or depth > 20:
        return []
    result = []
    if not inside_predicate:
        result.append(node)
    for key in ("expr", "lhs", "rhs", "func_call"):
        child = node.get(key)
        if isinstance(child, dict):
            result.extend(_walk_quantity(child, depth + 1, inside_predicate))
    for child in node.get("args", []):
        if isinstance(child, dict):
            result.extend(_walk_quantity(child, depth + 1, inside_predicate))
    pred = node.get("predicate")
    if isinstance(pred, dict):
        result.extend(_walk_quantity(pred, depth + 1, inside_predicate=True))
    for child in node.get("grouping", []):
        if isinstance(child, dict):
            result.extend(_walk_quantity(child, depth + 1, inside_predicate))
    return result


def _classify_contrast(node: dict) -> Optional[str]:
    """Return the contrast type of a binary expression node, or None."""
    if not isinstance(node, dict) or node.get("type") != "binary":
        return None
    op = node.get("op")
    if op not in ("-", "/"):
        return None
    lhs = node.get("lhs", {})
    rhs = node.get("rhs", {})
    lhs_op = lhs.get("op") if isinstance(lhs, dict) and lhs.get("type") == "binary" else None
    rhs_op = rhs.get("op") if isinstance(rhs, dict) and rhs.get("type") == "binary" else None
    inner_op = lhs_op or rhs_op
    if op == "-":
        if inner_op == "-":
            return "diff-in-diff-contrast"
        if inner_op == "/":
            return "diff-in-ratio-contrast"
        return "diff-contrast"
    # op == "/"
    if inner_op == "-":
        return "ratio-of-diff-contrast"
    if inner_op == "/":
        return "ratio-of-ratio-contrast"
    return "ratio-contrast"


def _qty_root_str(node: dict) -> str:
    """Extract a root expression string from a quantity node for BoW comparison."""
    if not isinstance(node, dict):
        return ""
    t = node.get("type")
    if t == "attr":
        return node.get("name", "")
    if t == "func":
        name = node.get("name", "")
        args = node.get("args", [])
        arg_strs = [_qty_root_str(a) for a in args if isinstance(a, dict)]
        return f"{name}({', '.join(s for s in arg_strs if s)})"
    if t == "binary":
        return _qty_root_str(node.get("lhs", {}))
    if t == "distribution":
        return _qty_root_str(node.get("expr", {}))
    if t == "extract":
        extract_type = node.get("extract_type", "")
        model_ident = node.get("model", {}).get("ident", "") if isinstance(node.get("model"), dict) else ""
        return f"{extract_type}({model_ident})"
    if t == "unit_series":
        return _qty_root_str(node.get("func_call", {}))
    if t in ("conditioned_expr", "plain_expr"):
        return _qty_root_str(node.get("expr", {}))
    if t in ("subject_chain_node", "expr_chain"):
        lhs = node.get("lhs", {})
        return _qty_root_str(lhs) if isinstance(lhs, dict) else ""
    return ""


def _collect_extract_nodes(node: dict, visited: Optional[set] = None) -> list[dict]:
    """Collect all Extract nodes from a quantity subtree."""
    if visited is None:
        visited = set()
    if not isinstance(node, dict):
        return []
    node_id = id(node)
    if node_id in visited:
        return []
    visited.add(node_id)
    results = []
    if node.get("type") == "extract":
        results.append(node)
    for key in ("expr", "lhs", "rhs", "func_call", "model"):
        child = node.get(key)
        if isinstance(child, dict):
            results.extend(_collect_extract_nodes(child, visited))
    for child in (node.get("args") or []):
        if isinstance(child, dict):
            results.extend(_collect_extract_nodes(child, visited))
    return results


def _has_func_in_subtree(node: dict, func_names: frozenset[str], inside_pred: bool = False) -> bool:
    """Check if any FuncCall in the subtree matches func_names (ignoring predicates)."""
    if not isinstance(node, dict):
        return False
    t = node.get("type")
    if not inside_pred and t == "func" and node.get("name", "").upper() in func_names:
        return True
    pred = node.get("predicate")
    for key in ("expr", "lhs", "rhs", "func_call"):
        child = node.get(key)
        if isinstance(child, dict) and _has_func_in_subtree(child, func_names, inside_pred):
            return True
    for child in (node.get("args") or []):
        if isinstance(child, dict) and _has_func_in_subtree(child, func_names, inside_pred):
            return True
    return False


def _has_bare_attr(node: dict) -> bool:
    """True if the quantity is (or contains) an AttrVar not wrapped by any function."""
    if not isinstance(node, dict):
        return False
    t = node.get("type")
    if t == "attr":
        return True
    if t == "func":
        return False
    for key in ("expr", "lhs", "rhs"):
        child = node.get(key)
        if isinstance(child, dict) and _has_bare_attr(child):
            return True
    return False


def _uncertainty_source_is_collapsed(quantity: dict) -> bool:
    """True when an uncertainty-producing function is nested inside a collapsing aggregate."""
    if not isinstance(quantity, dict):
        return False
    t = quantity.get("type")
    if t == "func":
        name = quantity.get("name", "").upper()
        if name in COLLAPSING_AGGREGATES:
            # Check if any arg contains an uncertainty source
            for arg in (quantity.get("args") or []):
                if isinstance(arg, dict) and (
                    _has_func_in_subtree(arg, UNCERTAINTY_FUNCS)
                    or _has_func_in_subtree(arg, frozenset(["EXTRACT"]))
                ):
                    return True
    for key in ("lhs", "rhs", "expr"):
        child = quantity.get(key)
        if isinstance(child, dict) and _uncertainty_source_is_collapsed(child):
            return True
    return False


# ── Base checker ──────────────────────────────────────────────────────────────

class CanonicalFieldChecker(ABC):
    """Base class for a single SI field checker."""

    field_id:             str = ""
    required_in:          tuple[str, ...] = ()
    confidence_threshold: float = 0.5

    @abstractmethod
    def extract_from_ir(self, ir: dict) -> ExtractedValue: ...

    def extract_from_artifact(self, artifact: dict) -> ExtractedValue:
        return ExtractedValue(value=None, exists=False)

    def check_existence(self, representation: str, extracted: ExtractedValue) -> Optional[Violation]:
        if representation not in self.required_in:
            return None
        if extracted.metadata.get("malformed"):
            boundary = extracted.metadata.get("boundary", "")
            msg = extracted.metadata.get("message", "")
            return Violation(
                invariantID=f"{self.field_id}-MALFORMED-{representation}",
                violationType=ViolationType.MALFORMED,
                message=f"'{self.field_id}' malformed in {representation}"
                        + (f": {boundary} — {msg}" if boundary else ""),
                criticality=Criticality.FAIL,
                expected="well-formed subtree",
                observed=f"ErrorNode(boundary={boundary})",
            )
        if not extracted.exists:
            return Violation(
                invariantID=f"{self.field_id}-EX-{representation}",
                violationType=_VIOLATION_TYPE_MAP.get(representation, ViolationType.MALFORMED),
                message=f"'{self.field_id}' not found in {representation}",
                criticality=Criticality.WARN,
                expected="present",
                observed=extracted.value,
            )
        return None

    def check_pairwise(
        self, source: ExtractedValue, target: ExtractedValue, pair_label: str,
    ) -> Optional[Violation]:
        if not source.exists or not target.exists:
            return None
        if not self._values_match(source.value, target.value):
            low_conf = (
                source.confidence < self.confidence_threshold
                or target.confidence < self.confidence_threshold
            )
            return Violation(
                invariantID=f"{self.field_id}-{pair_label}",
                violationType=_PAIRWISE_VIOLATION_TYPE_MAP.get(pair_label, ViolationType.NL_IR_MISMATCH),
                message=f"'{self.field_id}' differs between representations",
                criticality=Criticality.WARN if low_conf else Criticality.FAIL,
                expected=source.value,
                observed=target.value,
            )
        return None

    def _values_match(self, source_value: Any, target_value: Any) -> bool:
        return source_value == target_value

    def check(
        self,
        ir: Any = None,
        nl_values: Optional[dict[str, ExtractedValue]] = None,
        artifact: Optional[dict] = None,
    ) -> list[Violation]:
        violations = []
        ir_dict = _ensure_dict(ir)
        nl_val  = (nl_values or {}).get(self.field_id, ExtractedValue())
        ir_val  = self.extract_from_ir(ir_dict) if ir_dict else ExtractedValue()
        art_val = self.extract_from_artifact(artifact) if artifact else ExtractedValue()
        has_nl  = nl_val.exists or (nl_values is not None and self.field_id in nl_values)

        for rep, ev in [("NL", nl_val), ("IR", ir_val), ("ART", art_val)]:
            if rep == "NL" and not has_nl:
                continue
            if rep == "IR" and not ir_dict:
                continue
            if rep == "ART" and not artifact:
                continue
            v = self.check_existence(rep, ev)
            if v:
                violations.append(v)

        for src, tgt, label in [
            (nl_val, ir_val,  "PW-NLIR"),
            (ir_val, art_val, "PW-IRART"),
            (nl_val, art_val, "PW-NLART"),
        ]:
            if label == "PW-NLIR"  and not (has_nl and ir_dict):     continue
            if label == "PW-IRART" and not (ir_dict and artifact):   continue
            if label == "PW-NLART" and not (has_nl and artifact):    continue
            result = self.check_pairwise(src, tgt, label)
            if isinstance(result, list):
                violations.extend(result)
            elif result is not None:
                violations.append(result)
        return violations


# Helper for checkers that use list-style check_pairwise returns
class _ListPairwiseChecker(CanonicalFieldChecker, ABC):
    """Mixin: check() properly flattens list-returning check_pairwise."""

    def check(
        self,
        ir: Any = None,
        nl_values: Optional[dict[str, ExtractedValue]] = None,
        artifact: Optional[dict] = None,
    ) -> list[Violation]:
        violations = []
        ir_dict = _ensure_dict(ir)
        nl_val  = (nl_values or {}).get(self.field_id, ExtractedValue())
        ir_val  = self.extract_from_ir(ir_dict) if ir_dict else ExtractedValue()
        art_val = self.extract_from_artifact(artifact) if artifact else ExtractedValue()
        has_nl  = nl_val.exists or (nl_values is not None and self.field_id in nl_values)

        for rep, ev in [("NL", nl_val), ("IR", ir_val), ("ART", art_val)]:
            if rep == "NL" and not has_nl: continue
            if rep == "IR" and not ir_dict: continue
            if rep == "ART" and not artifact: continue
            v = self.check_existence(rep, ev)
            if v:
                violations.append(v)

        for src, tgt, label in [
            (nl_val, ir_val,  "PW-NLIR"),
            (ir_val, art_val, "PW-IRART"),
            (nl_val, art_val, "PW-NLART"),
        ]:
            if label == "PW-NLIR"  and not (has_nl and ir_dict):     continue
            if label == "PW-IRART" and not (ir_dict and artifact):   continue
            if label == "PW-NLART" and not (has_nl and artifact):    continue
            result = self.check_pairwise(src, tgt, label)
            if isinstance(result, list):
                violations.extend(result)
            elif result is not None:
                violations.append(result)
        return violations


# ── Comparator ────────────────────────────────────────────────────────────────

class ComparatorChecker(_ListPairwiseChecker):
    """comparator — decomposed into direction / strictness / polarity / form."""

    field_id    = "comparator"
    required_in = ("IR",)

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)
        comparator = event.get("comparator")
        decomposed = decompose_comparator(comparator)
        exists = comparator is not None and comparator in VALID_COMPARATORS | {"ᚦ"}
        return ExtractedValue(value=decomposed, exists=exists, metadata={"raw_operator": comparator})

    def check_pairwise(
        self, source: ExtractedValue, target: ExtractedValue, pair_label: str,
    ) -> Optional[list[Violation]]:
        if "ART" in pair_label or not source.exists or not target.exists:
            return None
        if not isinstance(source.value, dict) or not isinstance(target.value, dict):
            return None
        violations = []
        low_conf = (
            source.confidence < self.confidence_threshold
            or target.confidence < self.confidence_threshold
        )
        for key in ("direction", "strictness", "polarity", "form"):
            s_val = source.value.get(key)
            t_val = target.value.get(key)
            if s_val != t_val:
                violations.append(Violation(
                    invariantID=f"comparator.{key}-{pair_label}",
                    violationType=_PAIRWISE_VIOLATION_TYPE_MAP.get(pair_label, ViolationType.NL_IR_MISMATCH),
                    message=f"Comparator sub-field '{key}' differs",
                    criticality=Criticality.WARN if low_conf else Criticality.FAIL,
                    expected=s_val,
                    observed=t_val,
                ))
        return violations or None


# ── ref.type ──────────────────────────────────────────────────────────────────

class RefTypeChecker(CanonicalFieldChecker):
    """ref.type — absent | threshold | computed."""

    field_id    = "ref.type"
    required_in = ("IR",)

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)
        referent = event.get("referent")
        if referent is None:
            return ExtractedValue(value="absent", exists=True)
        if not isinstance(referent, dict):
            return ExtractedValue(value="threshold", exists=True)
        t = referent.get("type")
        if t in ("unspecified", None):
            return ExtractedValue(value="absent", exists=True)
        if t == "const":
            return ExtractedValue(value="threshold", exists=True)
        if t in ("func", "binary", "set_referent"):
            return ExtractedValue(value="computed", exists=True)
        if _is_error_node(referent):
            return _malformed_extracted(referent)
        return ExtractedValue(value="absent", exists=True)


# ── ref.value ─────────────────────────────────────────────────────────────────

class RefValueChecker(CanonicalFieldChecker):
    """ref.value — literal number/string or expression text from referent."""

    field_id    = "ref.value"
    required_in = ()

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)
        referent = event.get("referent")
        if referent is None:
            return ExtractedValue(value=None, exists=False)
        if not isinstance(referent, dict):
            return ExtractedValue(value=str(referent), exists=True)
        t = referent.get("type")
        if t in ("unspecified", None):
            return ExtractedValue(value=None, exists=False)
        if t == "const":
            return ExtractedValue(value=str(referent.get("value", "")), exists=True)
        if t == "func":
            name = referent.get("name", "")
            args = referent.get("args", [])
            arg_strs = [str(a.get("name", a)) if isinstance(a, dict) else str(a) for a in args]
            return ExtractedValue(value=f"{name}({', '.join(arg_strs)})", exists=True)
        if t == "set_referent":
            items = referent.get("items", [])
            return ExtractedValue(value=str([i.get("value", i) for i in items if isinstance(i, dict)]), exists=True)
        return ExtractedValue(value=None, exists=False)

    def _values_match(self, source_value: Any, target_value: Any) -> bool:
        if source_value == target_value:
            return True
        a = str(source_value or "").strip().lower()
        b = str(target_value or "").strip().lower()
        if a == b:
            return True
        return _bow_cosine(a, b) >= BOW_COSINE_THRESHOLD


# ── qty.type ──────────────────────────────────────────────────────────────────

class QtyTypeChecker(CanonicalFieldChecker):
    """qty.type — 9-value taxonomy; detected from quantity subtree structure."""

    field_id    = "qty.type"
    required_in = ("IR",)

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)
        quantity = event.get("quantity", {}) or {}
        if _is_error_node(quantity):
            return _malformed_extracted(quantity)

        # 1. Contrast — top-level binary with - or /
        contrast = _classify_contrast(quantity)
        if contrast:
            return ExtractedValue(value=contrast, exists=True)

        # Also scan for binary at expr-chain level
        nodes = _walk_quantity(quantity)
        for node in nodes:
            contrast = _classify_contrast(node)
            if contrast:
                return ExtractedValue(value=contrast, exists=True)

        # 2. Association — CORR or association functions
        if _has_func_in_subtree(quantity, ASSOCIATION_FUNCS):
            return ExtractedValue(value="association", exists=True)

        # 3. Distribution — DistributionQuantity wrapper or bare attr (no collapsing aggregate)
        if quantity.get("type") == "distribution":
            return ExtractedValue(value="distribution", exists=True)
        if not _has_func_in_subtree(quantity, COLLAPSING_AGGREGATES) and _has_bare_attr(quantity):
            return ExtractedValue(value="distribution", exists=True)

        # 4. Level — default for aggregated scalars
        return ExtractedValue(value="level", exists=True)


# ── qty.root ──────────────────────────────────────────────────────────────────

class QtyRootChecker(CanonicalFieldChecker):
    """qty.root — primary attribute(s) + direct summary function; BoW cosine comparison."""

    field_id    = "qty.root"
    required_in = ()

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)
        quantity = event.get("quantity", {}) or {}
        if _is_error_node(quantity):
            return _malformed_extracted(quantity)
        root_str = _qty_root_str(quantity)
        return ExtractedValue(value=root_str, exists=bool(root_str))

    def _values_match(self, source_value: Any, target_value: Any) -> bool:
        if source_value == target_value:
            return True
        a = str(source_value or "").strip().upper()
        b = str(target_value or "").strip().upper()
        return _bow_cosine(a, b) >= BOW_COSINE_THRESHOLD


# ── qty.uncertainty.type ──────────────────────────────────────────────────────

class UncertaintyTypeChecker(CanonicalFieldChecker):
    """qty.uncertainty.type — none | underspecified | derived | modeled."""

    field_id    = "qty.uncertainty.type"
    required_in = ("IR",)

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)
        quantity = event.get("quantity", {}) or {}
        if _is_error_node(quantity):
            return _malformed_extracted(quantity)

        nodes = _walk_quantity(quantity)

        # modeled → any Extract node
        if any(n.get("type") == "extract" for n in nodes):
            return ExtractedValue(value="modeled", exists=True)

        # derived → STDDEV/VARIANCE in non-predicate subtree
        if _has_func_in_subtree(quantity, UNCERTAINTY_FUNCS):
            return ExtractedValue(value="derived", exists=True)

        # underspecified → bare AttrVar with no aggregate
        if _has_bare_attr(quantity) and not _has_func_in_subtree(quantity, COLLAPSING_AGGREGATES):
            return ExtractedValue(value="underspecified", exists=True)

        # none → everything else (aggregated scalar)
        return ExtractedValue(value="none", exists=True)

    def extract_from_artifact(self, artifact: dict) -> ExtractedValue:
        return ExtractedValue(value=None, exists=False)


# ── qty.uncertainty.form ──────────────────────────────────────────────────────

class UncertaintyFormChecker(CanonicalFieldChecker):
    """qty.uncertainty.form — form of uncertainty representation in the IR."""

    field_id    = "qty.uncertainty.form"
    required_in = ()

    _CHAR_IC = frozenset(["BIC", "WAIC", "AIC", "LOO"])

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)
        quantity = event.get("quantity", {}) or {}
        if _is_error_node(quantity):
            return _malformed_extracted(quantity)

        # information-criterion / p-value — Extract with matching extract_type
        _IC_KEYWORDS = frozenset(["bic", "waic", "aic", "loo"])
        for ext_node in _collect_extract_nodes(quantity):
            et = ext_node.get("extract_type", "").lower()
            if et in _IC_KEYWORDS:
                return ExtractedValue(value="information-criterion", exists=True)
            if et in ("p_value", "pvalue", "p-value"):
                return ExtractedValue(value="p-value", exists=True)

        # distribution
        if quantity.get("type") == "distribution":
            return ExtractedValue(value="distribution", exists=True)

        # interval — CI function
        if _has_func_in_subtree(quantity, frozenset(["CI"])):
            return ExtractedValue(value="interval", exists=True)

        # variance — STDDEV / VARIANCE
        if _has_func_in_subtree(quantity, frozenset(["STDDEV", "VARIANCE"])):
            return ExtractedValue(value="variance", exists=True)

        return ExtractedValue(value="NA", exists=True)


# ── qty.uncertainty.propagation ───────────────────────────────────────────────

class UncertaintyPropagationChecker(CanonicalFieldChecker):
    """qty.uncertainty.propagation — captured | collapsed | NA."""

    field_id    = "qty.uncertainty.propagation"
    required_in = ()

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)
        quantity = event.get("quantity", {}) or {}
        if _is_error_node(quantity):
            return _malformed_extracted(quantity)

        has_uncertainty = (
            _has_func_in_subtree(quantity, UNCERTAINTY_FUNCS)
            or quantity.get("type") == "distribution"
            or any(n.get("type") == "extract" for n in _walk_quantity(quantity))
        )
        if not has_uncertainty:
            return ExtractedValue(value="NA", exists=True)

        if _uncertainty_source_is_collapsed(quantity):
            return ExtractedValue(value="collapsed", exists=True)
        return ExtractedValue(value="captured", exists=True)


# ── qty.model ─────────────────────────────────────────────────────────────────

class QtyModelChecker(_ListPairwiseChecker):
    """qty.model — list of {model_name, characteristic} from Extract nodes; BoW matching."""

    field_id    = "qty.model"
    required_in = ()

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)
        quantity = event.get("quantity", {}) or {}
        if _is_error_node(quantity):
            return _malformed_extracted(quantity)

        models = []
        for ext in _collect_extract_nodes(quantity):
            model_dict = ext.get("model", {})
            model_name = model_dict.get("ident", "") if isinstance(model_dict, dict) else ""
            char_name = ext.get("extract_type", "")
            models.append({"model_name": model_name, "characteristic": char_name})
        return ExtractedValue(value=models, exists=bool(models))

    @staticmethod
    def _model_text(m: dict) -> str:
        return f"{m.get('model_name', '')} {m.get('characteristic', '')}".strip()

    def check_pairwise(
        self, source: ExtractedValue, target: ExtractedValue, pair_label: str,
    ) -> Optional[list[Violation]]:
        if not source.exists or not target.exists:
            return None
        s_list = source.value if isinstance(source.value, list) else []
        t_list = target.value if isinstance(target.value, list) else []
        if not s_list and not t_list:
            return None

        s_texts = [self._model_text(m) for m in s_list]
        t_texts = [self._model_text(m) for m in t_list]
        matched = _greedy_match_lists(s_texts, t_texts)
        matched_si = {m[0] for m in matched}
        matched_ti = {m[1] for m in matched}

        violations = []
        vtype = _PAIRWISE_VIOLATION_TYPE_MAP.get(pair_label, ViolationType.NL_IR_MISMATCH)
        low_conf = (
            source.confidence < self.confidence_threshold
            or target.confidence < self.confidence_threshold
        )
        crit = Criticality.WARN if low_conf else Criticality.FAIL

        for si, m in enumerate(s_list):
            if si not in matched_si:
                violations.append(Violation(
                    invariantID=f"qty.model[{m.get('model_name', si)}]-UNMATCHED-{pair_label}",
                    violationType=vtype,
                    message=f"Model '{m.get('model_name')}' in source has no match in target",
                    criticality=crit,
                    expected=m, observed=None,
                ))
        for ti, m in enumerate(t_list):
            if ti not in matched_ti:
                violations.append(Violation(
                    invariantID=f"qty.model[{m.get('model_name', ti)}]-MISSING-{pair_label}",
                    violationType=vtype,
                    message=f"Model '{m.get('model_name')}' in target has no counterpart in source",
                    criticality=crit,
                    expected=None, observed=m,
                ))
        return violations or None


# ── event.partition ───────────────────────────────────────────────────────────

class EventPartitionChecker(CanonicalFieldChecker):
    """event.partition — single | omnibus | pairwise | stratified."""

    field_id    = "event.partition"
    required_in = ("IR",)

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        within = ir.get("within_partition")
        across = ir.get("across_partition")

        if within is not None:
            return ExtractedValue(value="stratified", exists=True)
        if isinstance(across, dict):
            t = across.get("type")
            if t == "pairs_partition":
                return ExtractedValue(value="pairwise", exists=True)
            if t in ("each_partition", "partition", "cross_partition"):
                return ExtractedValue(value="omnibus", exists=True)
        if across is None:
            return ExtractedValue(value="single", exists=True)
        return ExtractedValue(value="single", exists=True)


# ── conditions ────────────────────────────────────────────────────────────────

class ConditionsChecker(_ListPairwiseChecker):
    """conditions — unordered list of {attr, role, values, ordered}; BoW cosine matching."""

    field_id    = "conditions"
    required_in = ()

    def extract_from_ir(self, ir: dict) -> ExtractedValue:
        conditions: list[dict] = []
        event = ir.get("event", {})
        if _is_error_node(event):
            return _malformed_extracted(event)

        quantity = event.get("quantity", {}) or {}
        predicates = _collect_predicates(event)

        is_contrast = isinstance(quantity, dict) and quantity.get("type") == "binary"
        if is_contrast:
            lhs_attrs = {p.get("attr") for p in _collect_predicates(quantity.get("lhs", {}))}
            rhs_attrs = {p.get("attr") for p in _collect_predicates(quantity.get("rhs", {}))}
            shared_attrs = lhs_attrs & rhs_attrs
            for pred in predicates:
                attr = pred.get("attr", "")
                role = "filter" if attr in shared_attrs else "contrast-arm"
                conditions.append({"attr": attr, "role": role,
                                   "values": str(pred.get("value", "")), "ordered": False})
        else:
            for pred in predicates:
                conditions.append({"attr": pred.get("attr", ""), "role": "filter",
                                   "values": str(pred.get("value", "")), "ordered": False})

        # unit-change role from UnitSeries grouping keys
        quantity_nodes = _walk_quantity(quantity)
        for node in quantity_nodes:
            if node.get("type") == "unit_series":
                for gk in (node.get("grouping") or []):
                    if isinstance(gk, dict):
                        attr = gk.get("attr", "")
                        if attr:
                            conditions.append({"attr": attr, "role": "unit-change",
                                               "values": "each", "ordered": False})

        across = ir.get("across_partition")
        if isinstance(across, dict):
            t = across.get("type")
            if t in ("each_partition", "partition"):
                for attr in _extract_partition_attrs(across):
                    conditions.append({"attr": attr, "role": "partition-key",
                                       "values": "each", "ordered": False})
            elif t == "pairs_partition":
                gk = across.get("grouping_key", {})
                attr = gk.get("attr", "") if isinstance(gk, dict) else ""
                if attr:
                    conditions.append({"attr": attr, "role": "contrast-arm",
                                       "values": "pairs", "ordered": False})
            elif t == "cross_partition":
                for attr in _extract_partition_attrs(across):
                    conditions.append({"attr": attr, "role": "partition-key",
                                       "values": "each", "ordered": False})

        within = ir.get("within_partition")
        if isinstance(within, dict):
            for attr in _extract_partition_attrs(within):
                conditions.append({"attr": attr, "role": "stratification-key",
                                   "values": "each", "ordered": False})

        return ExtractedValue(value=conditions, exists=len(conditions) > 0)

    @staticmethod
    def _cond_text(c: dict) -> str:
        return f"{c.get('attr', '')} {c.get('values', '')}".strip()

    def check_pairwise(
        self, source: ExtractedValue, target: ExtractedValue, pair_label: str,
    ) -> Optional[list[Violation]]:
        if not source.exists or not target.exists:
            return None
        s_list = source.value if isinstance(source.value, list) else []
        t_list = target.value if isinstance(target.value, list) else []
        if not s_list and not t_list:
            return None

        s_texts = [self._cond_text(c) for c in s_list]
        t_texts = [self._cond_text(c) for c in t_list]
        matched = _greedy_match_lists(s_texts, t_texts)
        matched_si = {m[0]: m[1] for m in matched}
        matched_ti = {m[1] for m in matched}

        violations = []
        vtype = _PAIRWISE_VIOLATION_TYPE_MAP.get(pair_label, ViolationType.NL_IR_MISMATCH)
        low_conf = (
            source.confidence < self.confidence_threshold
            or target.confidence < self.confidence_threshold
        )
        crit = Criticality.WARN if low_conf else Criticality.FAIL

        for si, s_cond in enumerate(s_list):
            if si not in matched_si:
                violations.append(Violation(
                    invariantID=f"conditions[{s_cond.get('attr', si)}]-UNMATCHED-{pair_label}",
                    violationType=vtype,
                    message=f"Condition on '{s_cond.get('attr')}' in source has no target match",
                    criticality=crit,
                    expected=s_cond, observed=None,
                ))
                continue
            t_cond = t_list[matched_si[si]]
            for key in ("role", "ordered"):
                s_val = s_cond.get(key)
                t_val = t_cond.get(key)
                if s_val != t_val:
                    violations.append(Violation(
                        invariantID=f"conditions[{s_cond.get('attr')}].{key}-{pair_label}",
                        violationType=vtype,
                        message=f"Condition '{s_cond.get('attr')}' field '{key}' differs",
                        criticality=crit,
                        expected=s_val, observed=t_val,
                    ))

        for ti, t_cond in enumerate(t_list):
            if ti not in matched_ti:
                violations.append(Violation(
                    invariantID=f"conditions[{t_cond.get('attr', ti)}]-MISSING-{pair_label}",
                    violationType=vtype,
                    message=f"Condition on '{t_cond.get('attr')}' in target has no source match",
                    criticality=crit,
                    expected=None, observed=t_cond,
                ))

        return violations or None


# ── Runner ────────────────────────────────────────────────────────────────────

class SICheckRunner:
    """Orchestrates all 11 SI field checkers."""

    def __init__(self):
        self._all_checkers: list[CanonicalFieldChecker] = [
            ComparatorChecker(),
            RefTypeChecker(),
            RefValueChecker(),
            QtyTypeChecker(),
            QtyRootChecker(),
            UncertaintyTypeChecker(),
            UncertaintyFormChecker(),
            UncertaintyPropagationChecker(),
            QtyModelChecker(),
            EventPartitionChecker(),
            ConditionsChecker(),
        ]

    def run_all(
        self,
        ir: Any = None,
        nl_values: Optional[dict[str, ExtractedValue]] = None,
        artifact: Optional[dict] = None,
    ) -> list[Violation]:
        ir_dict = _ensure_dict(ir)
        violations: list[Violation] = []
        for checker in self._all_checkers:
            violations.extend(checker.check(ir=ir_dict, nl_values=nl_values, artifact=artifact))
        return violations

    def run_ir_only(self, ir: Any) -> list[Violation]:
        return self.run_all(ir=ir)

    def run_field(
        self,
        field_id: str,
        ir: Any = None,
        nl_values: Optional[dict[str, ExtractedValue]] = None,
        artifact: Optional[dict] = None,
    ) -> list[Violation]:
        for checker in self._all_checkers:
            if checker.field_id == field_id:
                return checker.check(ir=ir, nl_values=nl_values, artifact=artifact)
        return []

    def get_checker(self, field_id: str) -> Optional[CanonicalFieldChecker]:
        for checker in self._all_checkers:
            if checker.field_id == field_id:
                return checker
        return None
