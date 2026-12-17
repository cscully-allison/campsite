"""Deterministic semantic-invariant extraction from the formal IR.

Pipeline:
  1. ``to_expr`` converts the parsed AST into the ``values`` expression tree,
     substituting every LET binding (``@s/@e/@p``) so rules never see references.
  2. Field rules (one function per field) read the resolved tree using the
     codebook tables. They follow the human coding conventions recorded in
     ``results/run_20260825_combined/gt_adjudication.md`` (rule numbers refer to
     the Stage 3 table in the extractor plan).

Every field also gets a provenance record ``{confidence, method, notes}``;
``confidence="low"`` marks values that depend on information the formal IR does
not carry (NL labels, binding names, unknown model families) — Stage 4 fills
those from comments.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .. import ir_ast as A
from ..ir_parser import parse_hypothesis
from . import codebook as C
from .values import (
    THORN, BinOp, BoolOp, Cmp, Func, ListLit, Name, Node, Not, Num, SetLit, Str, Text, Where,
    fmt_number,
)

DIST_NAMES = {"NORMAL", "BETA", "POISSON", "BINOMIAL", "DIRICHLET", "GAMMA", "EXPONENTIAL",
              "LAPLACE", "UNIFORM", "DISTRIBUTION"}


# ── Extended nodes for models ─────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelCall(Node):
    ident: str
    predictors: tuple
    outcomes: tuple

    def render(self):
        p = ", ".join(x.render() for x in self.predictors)
        o = ", ".join(x.render() for x in self.outcomes)
        return f"{self.ident}([{p}], [{o}])"


@dataclass(frozen=True)
class ExtractCall(Node):
    kind: str            # p_value, expectation, confidence_interval, ...
    model: Node

    def render(self):
        return f"{self.kind}({self.model.render()})"


# ── AST → expression tree with binding resolution ────────────────────────────


class _Resolver:
    def __init__(self, bindings: Iterable):
        self.defs = {}
        for b in bindings or []:
            if isinstance(b, A.SubjectBinding):
                self.defs[b.name] = b.subject
            elif isinstance(b, A.ExprBinding):
                self.defs[b.name] = b.expr
            elif isinstance(b, A.PredicateBinding):
                self.defs[b.name] = b.predicate
        self.used: set[str] = set()
        self._stack: list[str] = []

    def ref(self, name: str) -> Node:
        if name not in self.defs or name in self._stack:
            return Name(name)        # unbound or cyclic: keep the reference
        self.used.add(name)
        self._stack.append(name)
        try:
            return self.conv(self.defs[name])
        finally:
            self._stack.pop()

    def value(self, v: Any) -> Node:
        if isinstance(v, bool):
            return Name(str(v).lower())
        if isinstance(v, (int, float)):
            return Num(float(v))
        if isinstance(v, tuple):
            return ListLit(tuple(self.value(x) for x in v))
        if isinstance(v, str):
            if v.startswith("@"):
                return self.ref(v)
            if v == "*":
                return Name("*")
            return Str(v)
        return self.conv(v)

    def conv(self, n: Any) -> Node:
        if n is None:
            return Name(C.NA)
        if not hasattr(n, "type"):
            return self.value(n)
        t = n.type
        if t == "const":
            return self.value(n.value)
        if t == "attr":
            return self.ref(n.name) if n.name.startswith("@") else Name(n.name)
        if t == "partition_var":
            return Name("$" + n.name)
        if t == "unspecified":
            return Name(THORN)
        if t == "error":
            return Text(n.text or n.message)
        if t == "func":
            name = THORN if n.name == "ᚦ" else n.name.upper()
            name = C.FUNCTION_ALIASES.get(name, name)
            return Func(name, tuple(self.conv(a) for a in n.args))
        if t == "binary":
            return BinOp(n.op, self.conv(n.lhs), self.conv(n.rhs))
        if t == "conditioned_expr":
            return Where(self.conv(n.expr), self.conv(n.predicate))
        if t == "unit_series":
            keys = tuple(self.key(g) for g in n.grouping)
            return Func("BY", (self.conv(n.func_call), ListLit(keys)))
        if t == "extract":
            return ExtractCall(n.extract_type.lower(), self.conv(n.model))
        if t == "model":
            return ModelCall(n.ident, tuple(self.conv(x) for x in n.predictors),
                             tuple(self.conv(x) for x in n.outcomes))
        if t in ("subject_ref", "expr_ref", "predicate_ref"):
            return self.ref(n.name)
        if t == "distribution":
            return Func(n.dist_name.upper(), (self.conv(n.expr),))
        if t == "set_referent":
            return SetLit(tuple(self.conv(i) for i in n.items))
        if t == "predicate":
            return self.pred(n)
        if t == "grouping_key":
            return self.key(n)
        return Text(repr(n))

    def key(self, g) -> Node:
        if g.func:
            return Func(g.func.upper(), (Name(g.attr), *(self.value(a) for a in g.args)))
        return Name(g.attr)

    def pred(self, p) -> Node:
        if p.kind == "conjunction":
            return BoolOp("AND", (self.conv(p.lhs), self.conv(p.rhs)))
        if p.kind == "disjunction":
            return BoolOp("OR", (self.conv(p.lhs), self.conv(p.rhs)))
        if p.kind == "negation":
            return Not(self.conv(p.lhs))
        lhs = self.value(p.attr) if isinstance(p.attr, str) and p.attr.startswith("@") else \
            (Name(p.attr) if isinstance(p.attr, str) else self.conv(p.attr))
        if p.kind == "set":
            return Cmp("IN", lhs, self.conv(p.value))
        if p.kind == "range":
            return Cmp("BETWEEN", lhs, self.value(p.value.value if hasattr(p.value, "value") else p.value))
        return Cmp(p.comparator, lhs, self.value(p.value))


# ── Tree helpers ──────────────────────────────────────────────────────────────


def _children(n: Node) -> list[Node]:
    if isinstance(n, Func):
        return list(n.args)
    if isinstance(n, (BinOp, Cmp)):
        return [n.lhs, n.rhs]
    if isinstance(n, Where):
        return [n.expr, n.pred]
    if isinstance(n, BoolOp):
        return list(n.items)
    if isinstance(n, Not):
        return [n.item]
    if isinstance(n, (SetLit, ListLit)):
        return list(n.items)
    if isinstance(n, ExtractCall):
        return [n.model]
    if isinstance(n, ModelCall):
        return [*n.predictors, *n.outcomes]
    return []


def _walk(n: Node, ancestors: tuple = ()):
    yield n, ancestors
    for c in _children(n):
        yield from _walk(c, ancestors + (n,))


def _strip_where(n: Node) -> Node:
    """Remove every WHERE wrapper (used to compare contrast operands)."""
    if isinstance(n, Where):
        return _strip_where(n.expr)
    if isinstance(n, Func):
        return Func(n.name, tuple(_strip_where(a) for a in n.args))
    if isinstance(n, BinOp):
        return BinOp(n.op, _strip_where(n.lhs), _strip_where(n.rhs))
    return n


def _strip_dist(n: Node) -> Node:
    while isinstance(n, Func) and n.name in DIST_NAMES and len(n.args) == 1:
        n = n.args[0]
    return n


def _strip_top_where(n: Node) -> tuple[Node, list[Node]]:
    preds = []
    while isinstance(n, Where):
        preds.append(n.pred)
        n = n.expr
    return n, preds


def _columns(n: Node) -> set[str]:
    """Measured columns of an expression (grouping keys and comparison values excluded)."""
    if isinstance(n, Func) and n.name == "BY":
        return _columns(n.args[0])
    if isinstance(n, Cmp):
        return _columns(n.lhs)
    if not isinstance(n, Name):
        return set().union(set(), *(_columns(c) for c in _children(n)))
    out = set()
    for x, anc in _walk(n):
        if isinstance(x, Name) and x.name not in ("*", THORN, C.NA) and not x.name.startswith(("$", "@")):
            if not any(isinstance(a, (Cmp,)) and a.rhs is x for a in anc):
                out.add(x.name)
    return out


def _is_extract(n: Node) -> bool:
    return isinstance(n, ExtractCall)


def _contains_extract(n: Node) -> bool:
    return any(isinstance(x, ExtractCall) for x, _ in _walk(n))


def _is_interval(n: Node) -> bool:
    """An interval: ``CI(...)`` or an ``*_interval`` model extraction. MAX / MIN of one is a
    bound of the interval (the estimate is kept); MAX / MIN of anything else is an aggregate."""
    n = _strip_top_where(n)[0]
    return (isinstance(n, ExtractCall) and "interval" in n.kind) or (isinstance(n, Func) and n.name == "CI")


def _extraction_core(n: Node) -> Optional[ExtractCall]:
    """The model extraction an aggregate chain reduces to (through aggregates, ``BY`` and
    ``WHERE``), or None: ``MAX(MEDIAN(prediction(m)) BY HOST WHERE p)`` → ``prediction(m)``."""
    while True:
        n = _strip_top_where(n)[0]
        if isinstance(n, ExtractCall):
            return n if isinstance(n.model, ModelCall) and not _is_interval(n) else None
        if isinstance(n, Func) and n.args and n.name != "CI":
            n = n.args[0]
            continue
        return None


def _is_contrast(n: Node) -> bool:
    return isinstance(n, BinOp) and n.op in ("-", "/")


def _is_iqr(n: BinOp) -> bool:
    """PERCENTILE(x, hi) - PERCENTILE(x, lo) on one column is a spread (level), rule 1."""
    l, r = n.lhs, n.rhs
    return (n.op == "-" and all(isinstance(s, Func) and s.name == "PERCENTILE" for s in (l, r))
            and l.args[:1] == r.args[:1])


def _model_family(m: ModelCall) -> Optional[str]:
    return C.test_family(m.ident)


# ── qty.root ─────────────────────────────────────────────────────────────────


def _strip_thorn_call(n: Node) -> Node:
    """ᚦ(x) stands for an unnamed transformation of x; the root keeps x (rule 4)."""
    if isinstance(n, Func):
        args = tuple(_strip_thorn_call(a) for a in n.args)
        if n.name == THORN and len(args) == 1:
            return args[0]
        return Func(n.name, args)
    if isinstance(n, BinOp):
        return BinOp(n.op, _strip_thorn_call(n.lhs), _strip_thorn_call(n.rhs))
    if isinstance(n, Where):
        return Where(_strip_thorn_call(n.expr), n.pred)
    if isinstance(n, ModelCall):
        return ModelCall(n.ident, tuple(_strip_thorn_call(x) for x in n.predictors),
                         tuple(_strip_thorn_call(x) for x in n.outcomes))
    if isinstance(n, ExtractCall):
        return ExtractCall(n.kind, _strip_thorn_call(n.model))
    return n


def _model_root(m: ModelCall) -> Node:
    """Measured quantity of a test/model (rules 3, 4, 6 and adjudications A7, A8)."""
    fam = _model_family(m)
    outs = [o for o in m.outcomes if not (isinstance(o, Name) and o.name == THORN)]
    preds = [p for p in m.predictors if not (isinstance(p, Name) and p.name == THORN)]
    key = C.test_key(m.ident)
    rank = any(w in key for w in ("kruskal", "wilcoxon", "mann whitney"))
    if fam == "regression" and outs:
        rhs = preds[0] if len(preds) == 1 else ListLit(tuple(preds)) if preds else Name(THORN)
        return Func("SLOPE", (BinOp("~", outs[0], rhs),))
    if fam in ("correlation", "independence") and (outs or preds):
        return Func("CORR", tuple(sorted([*preds, *outs], key=lambda x: x.render())))
    if not outs:                                   # one-sample / shape tests on predictors
        outs, preds = preds, []
    if not outs:
        return Name(THORN)
    target = outs[0] if len(outs) == 1 else ListLit(tuple(outs))
    if rank and not (isinstance(target, Func) and target.name == C.RANK_TESTS_STATISTIC):
        return Func(C.RANK_TESTS_STATISTIC, (target,))
    return target


def _finish_root(n: Node) -> Node:
    n = _strip_dist(n)
    n, _ = _strip_top_where(n)
    if isinstance(n, Func) and n.name == "BY":                      # unit series → its aggregate
        return _finish_root(n.args[0])
    if isinstance(n, Func) and n.name in C.DISPERSION_FUNCS and len(n.args) == 1:
        return _finish_root(n.args[0])                              # the uncertainty, not the quantity
    if isinstance(n, Func) and n.name == "SLOPE" and n.args and isinstance(n.args[0], ExtractCall) \
            and isinstance(n.args[0].model, ModelCall):
        return _model_root(n.args[0].model)                         # SLOPE(model, "segment") → SLOPE(y ~ x)
    if isinstance(n, Func) and n.name == "CI" and n.args:
        inner = _strip_top_where(n.args[0])[0]                      # interval around the estimate
        return qty_root(inner) if _is_contrast(inner) else _finish_root(inner)
    if isinstance(n, ExtractCall) and isinstance(n.model, ModelCall):
        if n.kind in ("prediction", "posterior_probability") and n.model.outcomes:
            return Func("P", (n.model.outcomes[0],))                # rule 5
        return _model_root(n.model)
    if isinstance(n, Func) and len(n.args) >= 1:
        inner = n.args[0]
        if isinstance(inner, Where) and _contains_extract(inner.pred):
            inner = inner.expr                                      # claim predicate, not a filter
        if n.name in C.BOUND_ACCESSORS and len(n.args) == 1 and _is_interval(inner):
            return _finish_root(inner)                              # MAX/MIN of an interval
        if _contains_extract(inner) or (isinstance(inner, Func) and inner.name == "BY"):
            inner = _finish_root(inner)
        if isinstance(inner, Func) and inner.name == n.name and len(n.args) == 1:
            return inner                                            # MEDIAN(MEDIAN(x)) → MEDIAN(x)
        return Func(n.name, (inner, *n.args[1:]))
    return n


def _first_model(nodes: list[Node]) -> Optional[ModelCall]:
    for root in nodes:
        for x, _ in _walk(root):
            if isinstance(x, ExtractCall) and isinstance(x.model, ModelCall):
                return x.model
    return None


def qty_root(q: Node) -> Node:
    q = _strip_thorn_call(_strip_dist(q))
    q, preds = _strip_top_where(q)
    if (isinstance(q, Func) and q.name == "COUNT" and len(q.args) == 1 and isinstance(q.args[0], Name)
            and q.args[0].name.startswith("$")):
        model = _first_model(preds)
        if model is not None:                    # COUNT($p) WHERE <claim on a model> → COUNT(model root)
            return Func("COUNT", (_model_root(model),))
    if _is_contrast(q) and not _is_iqr(q):
        a, b = _strip_where(q.lhs), _strip_where(q.rhs)
        if a == b:
            return _finish_root(_drop_preds(q.lhs, _operand_preds(q.lhs)))
        fa, fb = _strip_top_where(a)[0], _strip_top_where(b)[0]
        if (isinstance(fa, Func) and isinstance(fb, Func) and fa.name == fb.name and fa.args
                and fa.args[:1] == fb.args[:1] and len(fa.args) == len(fb.args)
                and all(x == y or (isinstance(x, Str) and isinstance(y, Str))
                        for x, y in zip(fa.args[1:], fb.args[1:]))):
            return _finish_root(Func(fa.name, fa.args[:1]))  # same estimate under two labels
        if (isinstance(fa, Func) and isinstance(fb, Func) and fa.name != fb.name
                and fa.args[:1] == fb.args[:1] and fa.args and not _contains_extract(fa)):
            return _finish_root(fa.args[0])        # MAX(x)/PERCENTILE(x,75), VARIANCE(d)/MEAN(d) → x, d
        ea, eb = _extraction_core(a), _extraction_core(b)
        if ea is not None and ea == eb:
            return _finish_root(ea)                # different aggregates of one model output (H12) → P(y)
        if _is_extract(_strip_top_where(a)[0]) and _is_extract(_strip_top_where(b)[0]):
            ma, mb = _strip_top_where(a)[0].model, _strip_top_where(b)[0].model
            if isinstance(ma, ModelCall) and isinstance(mb, ModelCall):
                return _model_root(ma)
        ca, cb = _columns(a), _columns(b)
        if len(ca) == 1 and ca == cb:
            col = next(iter(ca))
            if not (isinstance(a, Func) and isinstance(b, Func) and a.name == b.name):
                return Name(col)
        return BinOp(q.op, _finish_root(q.lhs), _finish_root(q.rhs))
    if isinstance(q, BinOp) and _is_iqr(q):
        return Name(next(iter(_columns(q))))
    return _finish_root(q)


# ── qty.type ─────────────────────────────────────────────────────────────────


def _contrast_kind(op: str) -> str:
    return "diff" if op == "-" else "ratio"


def _is_slope(n: Node) -> bool:
    return isinstance(n, Func) and n.name == "SLOPE"


def qty_type(q: Node) -> tuple[str, str]:
    q = _strip_thorn_call(_strip_dist(q))
    q, _ = _strip_top_where(q)
    probe = q
    while isinstance(probe, Func) and probe.args and (
            (probe.name == "CI" and _contains_extract(probe.args[0]))
            or (probe.name in C.BOUND_ACCESSORS and _is_interval(probe.args[0]))):
        probe = _strip_top_where(probe.args[0])[0]
    if _is_contrast(probe):
        q = probe                                    # MAX(CI(a - b)) is about a - b
    if _is_contrast(q):
        if _is_iqr(q):
            return "level", "high"
        inner = {_strip_top_where(_strip_where(s))[0] for s in (q.lhs, q.rhs)}
        nested = [s for s in inner if _is_contrast(s)]
        outer = _contrast_kind(q.op)
        if nested:
            return f"{outer}-of-{_contrast_kind(nested[0].op)}-contrast", "high"
        if all(_is_slope(s) for s in inner) or (len(inner) == 1 and _is_slope(next(iter(inner)))):
            return f"{outer}-of-diff-contrast", "high"  # a slope is a rate of change (H16)
        return f"{outer}-contrast", "high"
    target = q
    while isinstance(target, Func) and target.name in C.BOUND_ACCESSORS and len(target.args) == 1 \
            and _is_interval(target.args[0]):
        target = _strip_top_where(target.args[0])[0]
    if isinstance(target, ExtractCall) and isinstance(target.model, ModelCall):
        fam = _model_family(target.model)
        if fam is None:
            return "level", "low"
        return C.FAMILY_QTY_TYPE[fam], "high"
    if isinstance(target, Func) and target.name == "CORR":
        return "association", "high"
    if isinstance(target, Func) and target.name in C.DISPERSION_FUNCS:
        return "distribution", "high"
    return "level", "high"


# ── Uncertainty ──────────────────────────────────────────────────────────────

_PROPAGATION_COLLAPSERS = frozenset({"SUM", "MEAN", "MEDIAN", "PERCENTILE"})


def uncertainty(q: Node) -> dict[str, Any]:
    q = _strip_dist(q)
    types, forms, collapsed = set(), set(), False
    for n, anc in _walk(q):
        src = None
        if isinstance(n, ExtractCall):
            types.add("modeled")
            form = C.extract_form(n.kind)
            if form:
                forms.add(form)
            src = n
        elif isinstance(n, Func) and n.name in ("CI",):
            types.add("derived")
            forms.add("interval")
            src = n
        elif isinstance(n, Func) and n.name in C.DISPERSION_FUNCS:
            types.add("derived")
            forms.add("variance")
            src = n
        elif isinstance(n, BinOp) and _is_iqr(n):
            types.add("derived")
            forms.add("interval")
            src = n
        if src is not None and any(isinstance(a, Func) and a.name in _PROPAGATION_COLLAPSERS
                                   for a in anc):
            collapsed = True
    if not types:
        return {"qty.uncertainty.type": "none", "qty.uncertainty.form": "NA",
                "qty.uncertainty.propagation": "NA"}
    return {
        "qty.uncertainty.type": ", ".join(sorted(types)),
        "qty.uncertainty.form": ", ".join(sorted(forms)) if forms else "NA",
        "qty.uncertainty.propagation": "collapsed" if collapsed else "captured",
    }


# ── qty.model ────────────────────────────────────────────────────────────────


def models(*roots: Node) -> list[dict]:
    out, seen = [], set()
    for root in roots:
        for n, _ in _walk(_strip_thorn_call(root)):
            if isinstance(n, ExtractCall) and isinstance(n.model, ModelCall):
                m = _strip_thorn_call(n.model)
                preds = [x.render() for x in m.predictors]
                outs = [x.render() for x in m.outcomes]
                if not outs and preds:
                    outs, preds = preds, []                         # A13: one-sample / shape
                entry = {"assumptions": [C.test_display(m.ident)], "predictors": preds, "outcomes": outs}
                key = repr(entry)
                if key not in seen:
                    seen.add(key)
                    out.append(entry)
    return out


# ── event.partition and conditions ───────────────────────────────────────────


def _partition_kind(p) -> Optional[str]:
    if p is None:
        return None
    if isinstance(p, A.PairsPartition):
        return "pairwise"
    if isinstance(p, A.CrossPartition):
        return _partition_kind(p.lhs) or _partition_kind(p.rhs)
    return "omnibus"


def event_partition(hyp: A.Hypothesis) -> str:
    if hyp.within_partition is not None:
        return "stratified"                                   # A3
    return _partition_kind(hyp.across_partition) or "single"


def _attr_render(n: Node) -> str:
    if isinstance(n, Func) and n.name == "BY":               # unit series used as an attribute
        return _attr_render(n.args[0])
    if (isinstance(n, Func) and n.name in C.COLLAPSING_AGGREGATES and len(n.args) == 1
            and isinstance(n.args[0], Name) and n.args[0].name != "*"):
        return n.args[0].name                                 # MEDIAN(col) as an arm attribute → col
    return n.render()


def _is_aggregate_pred(atom: Node) -> bool:
    lhs = getattr(atom, "lhs", None)
    return any(isinstance(x, Func) and x.name in C.COLLAPSING_AGGREGATES for x, _ in _walk(lhs)) \
        if lhs is not None else False


def _agg_label(n: Node) -> str:
    """Arm label for an order statistic (A5: ``{max, Q3}``)."""
    if isinstance(n, Func) and n.name == "PERCENTILE" and len(n.args) > 1 and isinstance(n.args[1], Num):
        pct = n.args[1].value * (100 if n.args[1].value <= 1 else 1)
        return {25: "Q1", 50: "median", 75: "Q3"}.get(round(pct), f"p{fmt_number(pct)}")
    return n.name.lower() if isinstance(n, Func) else n.render()


def _atom(p: Node) -> tuple[Optional[str], str]:
    """(attribute, values) of an atomic predicate in the human condition syntax."""
    if isinstance(p, Cmp):
        attr = _attr_render(p.lhs)
        if p.op == "IN":
            return attr, p.rhs.render()
        if p.op == "BETWEEN" and isinstance(p.rhs, ListLit):
            lo, hi = p.rhs.items[:2]
            return attr, f"BETWEEN {lo.render()} AND {hi.render()}"
        return attr, f"{p.op} {p.rhs.render()}"
    if isinstance(p, Not):
        attr, vals = _atom(p.item)
        return attr, f"NOT {vals}"
    if isinstance(p, BoolOp):
        parts = [_atom(i) for i in p.items]
        attrs = {a for a, _ in parts}
        if len(attrs) == 1 and None not in attrs:          # A10: one condition per attribute
            return parts[0][0], f" {p.op} ".join(v for _, v in parts)
        cols = set().union(*(_columns(i) for i in p.items))
        return (sorted(cols)[0] if len(cols) == 1 else None), p.render()
    return None, p.render()


def _flatten_and(p: Node) -> list[Node]:
    if isinstance(p, BoolOp) and p.op == "AND":
        return [x for i in p.items for x in _flatten_and(i)]
    return [p]


def _is_rate(n: Node) -> bool:
    """``(X WHERE p) / X``: p defines the rate's numerator, it is not a filter."""
    return (isinstance(n, BinOp) and n.op == "/" and isinstance(n.lhs, Where)
            and _strip_where(n.lhs) == _strip_where(n.rhs))


def _definitional_preds(n: Node, top: bool = True) -> list[Node]:
    out = []
    for x, anc in _walk(n):
        if _is_rate(x) and not (top and x is n):
            out.extend(_flatten_and(x.lhs.pred))
    return out


def _operand_preds(n: Node) -> list[Node]:
    defs = _definitional_preds(n, top=False)
    preds = []
    for x, _ in _walk(n):
        if isinstance(x, Where):
            preds.extend(a for a in _flatten_and(x.pred) if a not in defs)
    return preds


def _drop_preds(n: Node, drop: list[Node]) -> Node:
    """Remove the given predicate atoms (keeping the rest of each WHERE)."""
    if isinstance(n, Where):
        keep = [a for a in _flatten_and(n.pred) if a not in drop]
        inner = _drop_preds(n.expr, drop)
        if not keep:
            return inner
        return Where(inner, keep[0] if len(keep) == 1 else BoolOp("AND", tuple(keep)))
    if isinstance(n, Func):
        return Func(n.name, tuple(_drop_preds(a, drop) for a in n.args))
    if isinstance(n, BinOp):
        return BinOp(n.op, _drop_preds(n.lhs, drop), _drop_preds(n.rhs, drop))
    return n


def _cond(attr, role, values) -> dict:
    return {"attr": attr, "role": role, "values": values,
            "ordered": C.condition_ordered(attr, role, values)}


def _refs_partition_var(p: Node) -> bool:
    return any(isinstance(x, Name) and x.name.startswith("$") for x, _ in _walk(p))


def _partition_conditions(p, role: str, resolver: _Resolver) -> list[dict]:
    if p is None:
        return []
    if isinstance(p, A.CrossPartition):
        return _partition_conditions(p.lhs, role, resolver) + _partition_conditions(p.rhs, role, resolver)
    key = resolver.key(p.grouping_key)
    key_attr = key.render() if isinstance(key, Func) else key.name
    out = []
    if isinstance(p, A.PairsPartition):
        out.append(_cond(key_attr, "pairwise-key", f"{{${p.lhs_var.name}, ${p.rhs_var.name}}}"))
        out.append(_cond(key_attr, "contrast-arm", "pairs"))
    else:
        vals = f"each as ${p.var.name}" if getattr(p, "var", None) else "each"
        out.append(_cond(key_attr, role, vals))
    if getattr(p, "pred", None) is not None:
        for atom in _flatten_and(resolver.conv(p.pred)):
            attr, vals = _atom(atom)
            if attr is None or _is_aggregate_pred(atom):
                # predicate over a group aggregate: recorded on the partition attribute (B1)
                out.append(_cond(key_attr, "filter", atom.render()))
            else:
                out.append(_cond(attr, "filter", vals))
    return out


def _unit_series_conditions(q: Node) -> list[dict]:
    out = []
    for n, _ in _walk(q):
        if isinstance(n, Func) and n.name == "BY" and isinstance(n.args[1], ListLit):
            keys = n.args[1].items
            attrs = []
            for k in keys:
                if isinstance(k, Func):
                    attr, vals = k.args[0].render(), k.name.lower()
                else:
                    attr, vals = k.render(), "each"
                attrs.append(attr)
                out.append(_cond(attr, "unit-change", vals))
            if len(keys) > 1:
                out.append({"attr": sorted(attrs), "role": "cross-product", "values": "each",
                            "ordered": False})
    return out


def _merge_filters(conds: list[dict]) -> list[dict]:
    """A10: several filters on one attribute are one condition joined by AND."""
    out, by_attr = [], {}
    for c in conds:
        if c["role"] == "filter" and isinstance(c["attr"], str):
            if c["attr"] in by_attr:
                prev = by_attr[c["attr"]]
                if c["values"] not in prev["values"].split(" AND "):
                    prev["values"] = f"{prev['values']} AND {c['values']}"
                    prev["ordered"] = prev["ordered"] or c["ordered"]
                continue
            by_attr[c["attr"]] = c = dict(c)
        out.append(c)
    return out


def conditions(q: Node, hyp: A.Hypothesis, resolver: _Resolver) -> list[dict]:
    q = _strip_dist(q)
    out: list[dict] = []
    core, top_preds = _strip_top_where(q)
    for p in top_preds:
        for atom in _flatten_and(p):
            attr, vals = _atom(atom)
            out.append(_cond(attr or atom.render(), "filter", vals if attr else atom.render()))

    if _is_contrast(core) and not _is_iqr(core):
        lp = [x for x in _operand_preds(core.lhs) if not _refs_partition_var(x)]
        rp = [x for x in _operand_preds(core.rhs) if not _refs_partition_var(x)]
        shared = [x for x in lp if x in rp]
        for atom in shared:
            attr, vals = _atom(atom)
            out.append(_cond(attr or atom.render(), "filter", vals))
        ldiff = [x for x in lp if x not in shared]
        rdiff = [x for x in rp if x not in shared]
        arms: dict[str, list[str]] = {}
        for side in (ldiff, rdiff):
            for atom in side:
                attr, vals = _atom(atom)
                arms.setdefault(attr or atom.render(), [[], []])
        for attr in arms:
            for i, side in enumerate((ldiff, rdiff)):
                vals = [v for a, v in (_atom(x) for x in side) if (a or "") == attr or (a is None and attr == "")]
                arms[attr][i] = vals
        for attr, (lv, rv) in arms.items():
            items = [" AND ".join(lv) or "all", " AND ".join(rv) or "all"]
            out.append(_cond(attr, "contrast-arm", "{" + ", ".join(items) + "}"))
        a, b = _strip_where(core.lhs), _strip_where(core.rhs)
        ca, cb = _columns(a), _columns(b)
        order_stats = {"MAX", "MIN", "PERCENTILE", "MEDIAN"}
        if (not arms and len(ca) == 1 and ca == cb and isinstance(a, Func) and isinstance(b, Func)
                and a.name != b.name and {a.name, b.name} <= order_stats):
            # same column under different order statistics (A5)
            out.append(_cond(next(iter(ca)), "contrast-arm", "{" + f"{_agg_label(a)}, {_agg_label(b)}" + "}"))
    else:
        for atom in _operand_preds(core):
            if _contains_extract(atom) and not isinstance(atom, Cmp):
                continue
            attr, vals = _atom(atom)
            out.append(_cond(attr or atom.render(), "filter", vals if attr else atom.render()))

    out = [c for c in out if not c["attr"].startswith("p_value(")] if out else out   # criterion, not filter
    out = _merge_filters(out)
    out += _unit_series_conditions(q)
    out += _partition_conditions(hyp.across_partition, "partition-key", resolver)
    out += _partition_conditions(hyp.within_partition, "stratification-key", resolver)

    uniq, seen = [], set()
    for c in out:
        k = repr(c)
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


# ── Referent ─────────────────────────────────────────────────────────────────


def referent(r: Node) -> tuple[Optional[str], Any]:
    if isinstance(r, Name) and r.name == THORN:
        return "absent", THORN                                     # rule 13
    if isinstance(r, Num):
        return "threshold", fmt_number(r.value)
    if isinstance(r, ListLit) and all(isinstance(i, Num) for i in r.items):
        return "threshold", ", ".join(fmt_number(i.value) for i in r.items)
    if isinstance(r, SetLit):
        return "threshold", r.render()
    if isinstance(r, Str):
        return "threshold", r.value
    if isinstance(r, Text):
        return None, None
    return "computed", r.render()


# ── Unresolved markers ───────────────────────────────────────────────────────

def json_dumps(v) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


_EXPR_IN_ARM = re.compile(r"[A-Z_]+\(|NOT ")


def _flag_unresolved(f: dict, prov: dict, q: Node) -> None:
    """Mark values whose human code depends on information the formal IR lacks."""
    def low(field_id, why):
        prov[field_id] = {"confidence": "low", "notes": why}

    names = [m["assumptions"][0] for m in f.get("qty.model", [])]
    unknown = [n for n in names if C.test_family(n) is None]
    if THORN in str(f.get("qty.root")):
        low("qty.root", "root contains ᚦ")
    elif any(isinstance(x, ExtractCall) and x.kind in ("prediction", "posterior_probability")
             for x, _ in _walk(q)):
        low("qty.root", "probability of an outcome event: the event definition is often NL-only")
        low("conditions", "predicates define the outcome event of a probability")
    elif re.match(r"COUNT\((?!\*\))", str(f.get("qty.root"))):
        low("qty.root", "count of derived units; human codes name the unit in NL")
    elif unknown:
        low("qty.root", f"model family unknown: {unknown}")
    if unknown:
        low("qty.model", f"model names not in the codebook: {unknown}")
    if prov.get("qty.type", {}).get("confidence") == "low":
        prov["qty.type"]["notes"] = "model family unknown"
    if any(C.test_family(n) == "regression" for n in names) and f.get("qty.type") == "association":
        low("qty.type", "regression coefficient contrasts are not expressible in the grammar")
    # ᚦ(x) wrappers are stripped to x; what ᚦ stands for is unknown to the formal channel
    thorn_calls = {_attr_render(x.args[0]) for x, _ in _walk(q) if isinstance(x, Func) and x.name == THORN
                   and len(x.args) == 1}
    if thorn_calls:
        for fid in ("qty.root", "qty.model", "conditions"):
            if any(c in json_dumps(f.get(fid)) for c in thorn_calls) and \
                    prov.get(fid, {}).get("confidence") != "low":
                low(fid, "a ᚦ(...) transformation was stripped; its meaning is unknown")
    for c in f.get("conditions", []):
        attr = c["attr"] if isinstance(c["attr"], str) else ""
        if (c["role"].startswith("contrast-arm") and _EXPR_IN_ARM.search(str(c["values"]))) \
                or ("(" in attr and c["role"] != "partition-key"):
            low("conditions", "arm or attribute is an expression; human codes use NL labels")
            break


# ── Entry point ──────────────────────────────────────────────────────────────


@dataclass
class IRExtraction:
    fields: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, dict] = field(default_factory=dict)
    bindings_used: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def extract_ir(parse_result: A.ParseResult) -> IRExtraction:
    h = parse_result.hypothesis
    bindings = h.bindings if isinstance(h, A.BoundHypothesis) else []
    hyp = h.body if isinstance(h, A.BoundHypothesis) else h
    out = IRExtraction(errors=[e.message for e in parse_result.errors])
    ev = hyp.event
    if not isinstance(ev, A.Comparison):
        out.errors.append("event did not parse")
        return out

    res = _Resolver(bindings)
    q = res.conv(ev.quantity)
    r = res.conv(ev.referent)
    f, prov = out.fields, out.provenance

    f["comparator"] = ev.comparator
    f["ref.type"], f["ref.value"] = referent(r)
    root = qty_root(q)
    f["qty.root"] = root.render()
    prov["qty.root"] = {"confidence": "low" if THORN in f["qty.root"] or isinstance(root, Text) else "high"}
    f["qty.type"], conf = qty_type(q)
    prov["qty.type"] = {"confidence": conf}
    f.update(uncertainty(q))
    f["qty.model"] = models(q, r)
    f["event.partition"] = event_partition(hyp)
    f["conditions"] = conditions(q, hyp, res)
    _flag_unresolved(f, prov, q)
    f.update(C.canonical_fields(f))       # emit the standardized vocabulary (rules above use working names)
    for k in f:
        prov.setdefault(k, {"confidence": "high"})
        prov[k]["method"] = "rule"
        prov[k]["source"] = "formal"
    out.bindings_used = sorted(res.used)
    return out


def extract_ir_text(ir_text: str) -> IRExtraction:
    return extract_ir(parse_hypothesis(ir_text))
