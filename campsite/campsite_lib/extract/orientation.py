"""Difference orientation: which operand is the minuend.

A claim on a difference ``a - b`` can be written either way round:
``a - b >= 10`` and ``b - a <= -10`` are the same claim. The per-field comparator
cannot see this, so equal claims written in opposite orientations show up as
comparator / ref.value mismatches (H28, H32, H36: "BIC/WAIC at least 10 lower").

Each representation's operand order is derived from what it actually records:

  - NL: CB-16, the first listed operand is the minuend (C082 applies it to model
    lists: H28 is "k=2 minus k=1"). Read from a two-entry ``qty.model``;
  - IR: the top-level ``lhs - rhs`` of the event quantity in ``ir_ast.json``, each
    side resolved through its LET binding to the fitted model where possible;
  - VIS: the ``delta = a - b`` assignment of the variable that the script compares
    against the threshold, in ``visualization.py``.

Operands are keyed by component / regime count (``("count", 2)``), which is what
distinguishes the operands of every model comparison in the codebook (mixture k,
HMM states). An order is only returned when both operands get distinct keys;
anything else returns ``None`` and the comparator stays strict, as before.

``reflect`` maps a value into the opposite orientation: comparator mirrored,
ref.value negated.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Optional

from .values import _model_count

Order = tuple  # (minuend_key, subtrahend_key)

_MIRROR = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "=", "==": "=", "!=": "!="}
_SINGLE_WORDS = re.compile(r"lognormal|log-normal|\bnormal\b|gaussian|baseline|single")
_MULTI_WORDS = re.compile(r"mixture")


def _name_count(name: str) -> Optional[int]:
    """Component / regime count implied by an identifier or model name.

    ``bic1`` / ``hmm2`` / ``waic_two`` / ``one_component_lognormal`` /
    ``two_component_mixture_model`` / ``bic_lognormal`` (a single fit) / ``bic_mixture``.
    """
    n = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name)).lower().lstrip("@").split(".")[-1]
    k = _model_count({}, [n])                       # number words, single fitted distribution
    if k is not None:
        return k
    digits = re.findall(r"(?<![0-9])([1-9])(?![0-9])", n)
    if len(set(digits)) == 1:                       # bic1, waic2, k2
        return int(digits[0])
    if _MULTI_WORDS.search(n):
        return 2                                    # "mixture" with no count: the multi-component side
    if _SINGLE_WORDS.search(n):
        return 1
    return None


def _order(a: Optional[int], b: Optional[int]) -> Optional[Order]:
    if a is None or b is None or a == b:
        return None
    return (("count", a), ("count", b))


# ── NL ───────────────────────────────────────────────────────────────────────

def nl_order(fields: dict) -> Optional[Order]:
    models = fields.get("qty.model") if isinstance(fields, dict) else None
    if isinstance(models, str):
        try:
            models = json.loads(models)
        except ValueError:
            return None
    if not isinstance(models, list) or len(models) != 2 or not all(isinstance(m, dict) for m in models):
        return None

    def count(m: dict) -> Optional[int]:
        names = [str(m.get("family", ""))] + [str(s) for s in m.get("spec") or []] \
            + [str(s) for s in m.get("assumptions") or []]
        return _model_count(m, names)

    return _order(count(models[0]), count(models[1]))


# ── IR ───────────────────────────────────────────────────────────────────────

def _binding_count(name: str, bindings: dict) -> Optional[int]:
    b = bindings.get(name) or {}
    model = (b.get("expr") or {}).get("model") if isinstance(b.get("expr"), dict) else None
    if isinstance(model, dict) and model.get("ident"):
        k = _name_count(model["ident"])
        if k is not None:
            return k
    return _name_count(name)


def _operand_count(node: Any, bindings: dict) -> Optional[int]:
    if not isinstance(node, dict):
        return None
    if node.get("type") in ("expr_ref", "subject_ref"):
        return _binding_count(node.get("name", ""), bindings)
    if node.get("type") == "extract" and isinstance(node.get("model"), dict):
        return _name_count(node["model"].get("ident", ""))
    return None


def ir_order(ast_json: Any) -> Optional[Order]:
    if not isinstance(ast_json, dict):
        return None
    h = ast_json.get("hypothesis", ast_json)
    bindings = {b.get("name"): b for b in h.get("bindings") or [] if isinstance(b, dict)}
    event = (h.get("body") or h).get("event") or {}
    q = event.get("quantity")
    if not isinstance(q, dict) or q.get("type") != "binary" or q.get("op") != "-":
        return None
    return _order(_operand_count(q.get("lhs"), bindings), _operand_count(q.get("rhs"), bindings))


# ── VIS ──────────────────────────────────────────────────────────────────────

def _terminal(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return str(node.slice.value)
    return None


def _number(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _number(node.operand)
        return -v if v is not None else None
    return None


def vis_order(code: str, ref_value: Any = None) -> Optional[Order]:
    """Order of the difference the script thresholds.

    The thresholded variable is a ``Name`` compared (<, <=, >, >=) with a numeric
    constant, preferring constants whose magnitude equals ``|ref_value|``; its
    ``Name = a - b`` assignment gives the operands.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    try:
        target = abs(float(ref_value))
    except (TypeError, ValueError):
        target = None
    diffs: dict[str, tuple] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Sub):
            a, b = _terminal(node.value.left), _terminal(node.value.right)
            if a and b:
                diffs[node.targets[0].id] = (a, b)
    hits: list[tuple[bool, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 \
                or not isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            continue
        for var, const in ((node.left, node.comparators[0]), (node.comparators[0], node.left)):
            v = _number(const)
            if isinstance(var, ast.Name) and var.id in diffs and v is not None:
                hits.append((target is not None and abs(v) == target, var.id))
    orders = {_order(*map(_name_count, diffs[var])) for exact, var in hits
              if exact or not any(e for e, _ in hits)}
    orders.discard(None)
    return orders.pop() if len(orders) == 1 else None


# ── assembly and reflection ──────────────────────────────────────────────────

def orders_for(nl_fields: Optional[dict], art: Optional[Path], vis_fields: Optional[dict] = None,
               with_ir: bool = True) -> dict:
    """``{"nl": order, "ir": order, "vis": order}`` for one condition's artifacts."""
    out: dict = {"nl": nl_order(nl_fields or {})}
    if art is not None:
        art = Path(art)
        p = art / "ir_ast.json"
        if with_ir and p.exists():
            try:
                out["ir"] = ir_order(json.loads(p.read_text(encoding="utf-8")))
            except ValueError:
                out["ir"] = None
        p = art / "visualization.py"
        if p.exists():
            out["vis"] = vis_order(p.read_text(encoding="utf-8"), (vis_fields or {}).get("ref.value"))
    return out


def reversed_orders(a: Optional[Order], b: Optional[Order]) -> bool:
    return a is not None and b is not None and a != b and tuple(reversed(a)) == tuple(b)


def reflect(field_id: str, value: Any) -> Any:
    """``value`` written for the opposite operand order (``a - b`` ↔ ``b - a``)."""
    if field_id == "comparator":
        return _MIRROR.get(str(value).strip(), value) if value is not None else value
    if field_id == "ref.value":
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, float)):
            return -value
        try:
            v = float(str(value).strip())
        except ValueError:
            return value                            # ᚦ, expressions, intervals: left as is
        return -v
    return value
