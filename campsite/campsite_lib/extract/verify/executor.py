"""Execute a reference SI (qty.root + conditions) on the dataset (verification plan, phase 2).

Grown from the ``si_exec`` prototype (kept frozen for reproducibility). Differences:

  - failures carry a **reason code** (``Unsupported.code``): ``prose_root``,
    ``nested_aggregate``, ``unknown_column``, ``unsupported_function``,
    ``unsupported_predicate``, ``unsupported_role``, ``arm_label_unresolved``,
    ``model_estimated_unsupported``, ``model_prediction_unsupported``;
  - conditions in CB-11 syntax (``values.cb11_condition`` converts legacy values first):
    full-predicate filters including ``attr IN TOP(k, BY agg)`` and ``NONMISSING(attr)``,
    ``EACH(attr) [AS $a]`` group keys, contrast arms as a list of two predicates;
  - the CB-06 functions QUANTILE, STANDARDIZE, LOGIT and ``PROPORTION(x = each)``;
    ``DISTRIBUTION`` / ``FUNCTION`` / bare-column roots return status ``depicted``
    with their source columns (the verifier checks them by recoverability);
  - **model-estimated roots** (CB-04 ``P(...)``, CB-20 roots under a regression-structure
    model) are fitted only where a fitter exists (``FITTERS``); otherwise
    ``model_estimated_unsupported``. The raw share is never substituted for ``P``.
    ``P(y)`` of a column under a model (the model's predicted outcome, the IR extractor's
    rule 5) is ``model_prediction_unsupported``; without a model it stays ``unsupported_function``;
  - roles: unit-change with a time grain (CB-09), ``cross`` (CB-13), contrast arms in
    CB-16 order (first arm is the minuend / numerator; the reversed contrast is kept,
    labelled ``orientation="reversed"``), an outer arm against every level of a
    partition key (``["ALLOCATION_AWARD_CATEGORY = Discretionary", "$a"]``), and arms that are aggregates of the root;
  - ``roots_equivalent``: extensional NL→IR root equivalence on the full data and on K
    seeded subsamples.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import polars as pl

from ..codebook import TIME_GRAINS
from ..values import (
    BinOp,
    BoolOp,
    Cmp,
    ColumnIndex,
    Func,
    ListLit,
    Name,
    Node,
    Not,
    Num,
    SetLit,
    Str,
    Text,
    Where,
    cb11_arm_items,
    cb11_arm_label,
    cb11_condition,
    cb11_each,
    decode_json,
    parse_expr,
    split_set,
)
from .families import structure
from .reference import ARM_ROLES  # noqa: F401  (re-exported)

AGGREGATES = {"MEDIAN", "MEAN", "SUM", "MIN", "MAX", "STDDEV", "VARIANCE", "COUNT", "P", "SLOPE",
              "PROPORTION", "ASSOCIATION", "CORR", "QUANTILE", "PERCENTILE", "LOGIT"}
DEPICTED = {"DISTRIBUTION", "FUNCTION"}
ELEMENTWISE = {"LOG1P", "LOG10", "LOG", "LN", "ABS", "SQRT", "EXP", "STANDARDIZE"}
MAX_CELLS = 2000
_TRUNC = {"hour": "1h", "day": "1d", "week": "1w", "month": "1mo"}

REASON_CODES = ("prose_root", "nested_aggregate", "unknown_column", "unsupported_function",
                "unsupported_predicate", "unsupported_role", "arm_label_unresolved",
                "filter_label_unresolved", "model_estimated_unsupported",
                "model_prediction_unsupported", "empty_result", "polars_error")


class Unsupported(Exception):
    """A construct the executor does not compile (reported with a reason code, never guessed)."""

    def __init__(self, code: str, detail: str = ""):
        assert code in REASON_CODES, code
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail = code, detail


# ── Dataset access ────────────────────────────────────────────────────────────


def dataset_path(name: str):
    from ...pipeline.pipeline_runner import DATASET_REGISTRY
    from ..datasets import DATA_DIR, _parquet_path

    src = DATA_DIR / DATASET_REGISTRY[name]["datafile"]
    return src if src.suffix == ".parquet" else _parquet_path(DATASET_REGISTRY[name]["datafile"])


def scan(name: str) -> pl.LazyFrame:
    return pl.scan_parquet(dataset_path(name))


# ── Model-estimated roots ─────────────────────────────────────────────────────


def _beta_binomial_mean(p: pl.Expr) -> pl.Expr:
    """Posterior mean of a Beta(1, 1)–binomial model: (successes + 1) / (n + 2)."""
    return (p.sum() + 1) / (p.count() + 2)


FITTERS = {"bayesian_binomial"}         # P / PROPORTION roots; linear_model handled as OLS SLOPE


def model_context(models: Any) -> tuple[Optional[str], bool]:
    """(estimating family, is the root model-estimated?) from a reference's qty.model (CB-20)."""
    fams = []
    for m in models if isinstance(models, list) else []:
        fam = m.get("family") if isinstance(m, dict) else getattr(m, "family", None)
        if fam:
            fams.append(str(fam))
    regression = [f for f in fams if structure(f) == "regression"]
    return (regression[0] if regression else (fams[0] if fams else None)), bool(regression)


# ── Compilation ───────────────────────────────────────────────────────────────


class Compiler:
    def __init__(self, schema: dict, family: Optional[str] = None, model_estimated: bool = False):
        self.schema = schema
        self.cols = ColumnIndex(list(schema))
        self.used: set[str] = set()
        self.family = family
        self.model_estimated = model_estimated

    def column(self, name: str) -> pl.Expr:
        snapped = self.cols.snap(name)
        if snapped not in self.schema:
            raise Unsupported("unknown_column", repr(name))
        self.used.add(snapped)
        return pl.col(snapped)

    def is_column(self, node: Node) -> bool:
        return isinstance(node, Name) and self.cols.snap(node.name) in self.schema

    def literal(self, node: Node, like: Optional[str] = None) -> Any:
        if isinstance(node, Num):
            return node.value
        raw = node.value if isinstance(node, Str) else node.name if isinstance(node, Name) else None
        if raw is None:
            if isinstance(node, BinOp) and node.op == "-":
                return f"{self.literal(node.lhs)}-{self.literal(node.rhs)}"
            raise Unsupported("unsupported_predicate", f"literal {node.render()!r}")
        raw = raw.strip().strip("\"'")
        if raw.lower() in ("true", "false"):
            return raw.lower() == "true"
        dtype = self.schema.get(like) if like else None
        if dtype is not None and dtype.is_numeric():
            try:
                return float(raw)
            except ValueError:
                pass
        return raw

    def value(self, node: Node) -> pl.Expr:
        if isinstance(node, Name):
            if node.name == "*":
                raise Unsupported("unsupported_function", "'*' outside COUNT")
            col = self.column(node.name)
            dtype = self.schema.get(self.cols.snap(node.name))
            if dtype is not None and isinstance(dtype, pl.Duration):      # durations in seconds
                return col.dt.total_microseconds().cast(pl.Float64) / 1e6
            return col.cast(pl.Float64)
        if isinstance(node, Num):
            return pl.lit(node.value)
        if isinstance(node, BinOp) and node.op in "+-*/":
            a, b = self.value(node.lhs), self.value(node.rhs)
            return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[node.op]
        if isinstance(node, Func) and node.name.upper() in ELEMENTWISE and len(node.args) == 1:
            x = self.value(node.args[0])
            name = node.name.upper()
            if name == "STANDARDIZE":                     # CB-06: (x - mean) / sd over the evaluation set
                return (x - x.mean()) / x.std()
            return {"LOG1P": x.log1p(), "LOG10": x.log10(), "LOG": x.log(), "LN": x.log(),
                    "ABS": x.abs(), "SQRT": x.sqrt(), "EXP": x.exp()}[name]
        if isinstance(node, (Cmp, BoolOp, Not)):
            return self.predicate(node).cast(pl.Float64)
        if isinstance(node, Func) and node.name.upper() in AGGREGATES:
            raise Unsupported("nested_aggregate", node.render())
        if isinstance(node, Func):
            raise Unsupported("unsupported_function", node.render())
        raise Unsupported("unsupported_predicate", f"value {node.render()!r}")

    def predicate(self, node: Node) -> pl.Expr:
        if isinstance(node, BoolOp):
            parts = [self.predicate(i) for i in node.items]
            out = parts[0]
            for p in parts[1:]:
                out = (out & p) if node.op == "AND" else (out | p)
            return out
        if isinstance(node, Not):
            return ~self.predicate(node.item)
        if isinstance(node, Func) and node.name.upper() == "CONTAINS" and len(node.args) == 2:
            return self.column(node.args[0].name).cast(pl.Utf8).str.contains(
                str(self.literal(node.args[1])), literal=True)
        if isinstance(node, Func) and node.name.upper() == "NONMISSING" and len(node.args) == 1:
            if not self.is_column(node.args[0]):
                raise Unsupported("unsupported_predicate", f"NONMISSING of {node.args[0].render()!r}")
            col = self.column(node.args[0].name)
            dtype = self.schema.get(self.cols.snap(node.args[0].name))
            nn = col.is_not_null()
            return nn & col.is_not_nan() if dtype is not None and dtype.is_float() else nn
        if isinstance(node, Cmp):
            if isinstance(node.lhs, Func) and node.lhs.name.upper() in ("CONTAINS", "NONMISSING"):
                p = self.predicate(node.lhs)
                return p if self.literal(node.rhs) is True else ~p
            col_name = node.lhs.name if self.is_column(node.lhs) else None
            lhs = self.column(node.lhs.name) if col_name else self.value(node.lhs)
            like = self.cols.snap(col_name) if col_name else None
            if node.op == "IN":
                items = node.rhs.items if isinstance(node.rhs, (SetLit, ListLit)) else (node.rhs,)
                return lhs.is_in([self.literal(i, like) for i in items])
            if node.op == "BETWEEN":
                raise Unsupported("unsupported_predicate", "BETWEEN")
            rhs = self.literal(node.rhs, like) if not isinstance(node.rhs, (BinOp, Func)) else self.value(node.rhs)
            return {"=": lhs == rhs, "!=": lhs != rhs, ">": lhs > rhs, "<": lhs < rhs,
                    ">=": lhs >= rhs, "<=": lhs <= rhs}[node.op]
        raise Unsupported("unsupported_predicate", f"predicate {node.render()!r}")

    def aggregate(self, node: Node, where: Optional[pl.Expr] = None) -> list[tuple[str, pl.Expr]]:
        """Candidate aggregate expressions ``[(label, expr)]`` (ASSOCIATION has two readings)."""
        if isinstance(node, Where):
            pred = self.predicate(node.pred)
            return self.aggregate(node.expr, pred if where is None else where & pred)
        if isinstance(node, BinOp) and node.op in "+-*/":
            lhs, rhs = self.aggregate(node.lhs, where), self.aggregate(node.rhs, where)
            return [(f"{la} {node.op} {lb}", {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[node.op])
                    for la, a in lhs for lb, b in rhs]
        if not isinstance(node, Func) or node.name.upper() not in AGGREGATES:
            raise Unsupported("unsupported_function", f"not an aggregate: {node.render()!r}")
        name = node.name.upper()

        def arg(e: pl.Expr) -> pl.Expr:
            return e.filter(where) if where is not None else e

        if name == "LOGIT":
            if len(node.args) != 1:
                raise Unsupported("unsupported_function", "LOGIT arity")
            return [(f"LOGIT({lab})", (e / (1 - e)).log()) for lab, e in self.aggregate(node.args[0], where)]
        if name == "COUNT":
            a = node.args[0] if node.args else Name("*")
            if isinstance(a, Name) and a.name == "*":
                return [("COUNT", where.sum() if where is not None else pl.len())]
            if self.is_column(a):
                nn = self.column(a.name).is_not_null()
                return [("COUNT", (nn & where).sum() if where is not None else nn.sum())]
            raise Unsupported("unsupported_function", f"COUNT of {a.render()!r}")
        if name in ("P", "PROPORTION"):
            if len(node.args) != 1 or not isinstance(node.args[0], (Cmp, BoolOp, Not)):
                if name == "P" and self.family:            # a model's predicted outcome, P(y) (IR rule 5)
                    raise Unsupported("model_prediction_unsupported",
                                      f"{node.render()}: predicted outcome of {self.family}")
                raise Unsupported("unsupported_function", f"{name} of a non-predicate: {node.render()!r}")
            p = arg(self.predicate(node.args[0]).cast(pl.Float64))
            if name == "P" or self.model_estimated:       # CB-04 / CB-20: the value comes from the model
                if self.family == "bayesian_binomial":
                    return [("BETA_BINOMIAL_MEAN", _beta_binomial_mean(p))]
                raise Unsupported("model_estimated_unsupported", f"{name} under {self.family or 'no model'}")
            return [("PROPORTION", p.mean())]
        if any(isinstance(a, Func) and a.name.upper() == "P" for a in node.args):
            raise Unsupported("model_estimated_unsupported", f"{node.render()} (P under {self.family or 'no model'})")
        if any(isinstance(a, Func) and a.name.upper() in AGGREGATES for a in node.args):
            raise Unsupported("nested_aggregate", node.render())
        if name in ("CORR", "ASSOCIATION"):
            if len(node.args) != 2:
                raise Unsupported("unsupported_function", f"{name} arity")
            a, b = arg(self.value(node.args[0])), arg(self.value(node.args[1]))
            return [("PEARSON", pl.corr(a, b, method="pearson")), ("SPEARMAN", pl.corr(a, b, method="spearman"))]
        if name == "SLOPE":
            f = node.args[0] if node.args else None
            if not (isinstance(f, BinOp) and f.op == "~") or len(node.args) != 1:
                raise Unsupported("unsupported_function", f"SLOPE form {node.render()!r}")
            if self.model_estimated and self.family != "linear_model":
                raise Unsupported("model_estimated_unsupported", f"SLOPE under {self.family}")
            y, x = arg(self.value(f.lhs)), arg(self.value(f.rhs))
            return [("OLS_SLOPE", pl.cov(x, y) / x.var())]
        if name in ("QUANTILE", "PERCENTILE"):
            if len(node.args) != 2 or not isinstance(node.args[1], Num):
                raise Unsupported("unsupported_function", f"{name} form {node.render()!r}")
            q = node.args[1].value
            q = q / 100 if name == "PERCENTILE" and q > 1 else q
            if not 0 <= q <= 1:
                raise Unsupported("unsupported_function", f"quantile {q} outside [0, 1]")
            return [(f"QUANTILE_{q:g}", arg(self.value(node.args[0])).quantile(q, interpolation="linear"))]
        if len(node.args) != 1:
            raise Unsupported("unsupported_function", f"{name} arity")
        if self.model_estimated:
            raise Unsupported("model_estimated_unsupported", f"{name} under {self.family}")
        x = arg(self.value(node.args[0]))
        return [(name, {"MEDIAN": x.median(), "MEAN": x.mean(), "SUM": x.sum(), "MIN": x.min(),
                        "MAX": x.max(), "STDDEV": x.std(), "VARIANCE": x.var()}[name])]


# ── Conditions ────────────────────────────────────────────────────────────────

GROUP_ROLES = {"partition-key", "stratification-key", "pairwise-key"}
_TOP = re.compile(r"^(.+?)\s+IN\s+TOP\(\s*([0-9]*\.?[0-9]+)\s*,\s*BY\s+(.+)\)$", re.I)
_IN_SET = re.compile(r"^(.+?)\s+IN\s+(\{.*\})$", re.I)
_split_set = split_set                                  # kept for callers that import it from here


def _top(comp: Compiler, attr: str, k: float, by: str) -> pl.Expr:
    """``attr IN TOP(k, BY agg)``: the k levels of ``attr`` with the largest ``agg`` (k < 1: that
    fraction of the levels, rounded up). Levels tied at the cut-off are all kept."""
    col = comp.column(attr)
    aggs = comp.aggregate(parse_expr(by, comp.cols))
    if len(aggs) != 1:
        raise Unsupported("unsupported_predicate", f"TOP BY {by!r} has {len(aggs)} readings")
    rank = aggs[0][1].over(col).rank("dense", descending=True)
    n = (pl.lit(k) * col.n_unique()).ceil() if k < 1 else pl.lit(k)
    return rank <= n


def _predicate(comp: Compiler, text: str) -> pl.Expr:
    """A CB-11 predicate ('attr = v', 'attr IN {a, b}', 'attr IN TOP(k, BY agg)',
    'CONTAINS(attr, "s") = True', 'NONMISSING(attr) = True', AND / OR of these) → polars."""
    s = text.strip()
    m = _TOP.match(s)
    if m:
        return _top(comp, m.group(1).strip(), float(m.group(2)), m.group(3).strip())
    m = _IN_SET.match(s)
    if m and comp.is_column(parse_expr(m.group(1).strip(), comp.cols)):     # set items as written
        attr = m.group(1).strip()
        like = comp.cols.snap(attr)
        return comp.column(attr).is_in([comp.literal(Name(i), like) for i in split_set(m.group(2))])
    node = parse_expr(s, comp.cols)
    if isinstance(node, Text):
        raise Unsupported("unsupported_predicate", f"condition value {s!r}")
    return comp.predicate(node)


@dataclass
class Condition:
    raw: dict
    role: str
    attr: str
    kind: str                          # filter | group | arms | absorbed | unsupported
    pred: Optional[pl.Expr] = None
    group: Optional[tuple] = None      # (alias, expr)
    arms: list = field(default_factory=list)       # [(label, pred or None for ALL)]
    pairwise: bool = False
    binds: Optional[str] = None        # "$a" bound by "EACH(attr) AS $a"
    vs_each: Optional[str] = None      # arms [label, $a]: the label arm against every level
    agg_arms: list = field(default_factory=list)   # arms that are aggregates of the root column
    reason: str = ""
    detail: str = ""

    def describe(self) -> str:
        return f"{self.role}:{self.attr}={self.raw.get('values')}"


def _time_group(comp: Compiler, attr: str, grain: str) -> tuple:
    col = comp.column(attr)
    dtype = comp.schema.get(comp.cols.snap(attr))
    if dtype is not None and dtype == pl.Utf8:
        col = col.str.to_datetime(strict=False)
    elif dtype is not None and not dtype.is_temporal():
        raise Unsupported("unsupported_role", f"unit-change on non-time column {attr!r}")
    alias = f"{comp.cols.snap(attr)}@{grain}"
    return alias, col.dt.truncate(_TRUNC[grain]).alias(alias)


def _is_aggregate_text(item: str, comp: Compiler) -> Optional[Node]:
    node = parse_expr(item, comp.cols)
    return node if isinstance(node, Func) and node.name.upper() in AGGREGATES else None


def compile_condition(comp: Compiler, cond: dict) -> Condition:
    """One condition (CB-11 values; legacy values are converted first by ``cb11_condition``)."""
    cond = cb11_condition(cond)
    role = str(cond.get("role", "")).strip()
    attr = cond.get("attr")
    values = cond.get("values")
    attr_s = ", ".join(attr) if isinstance(attr, list) else str(attr)
    c = Condition(raw=cond, role=role, attr=attr_s, kind="unsupported")
    try:
        if isinstance(attr, list):
            raise Unsupported("unsupported_role", "multi-attribute condition")
        if isinstance(parse_expr(attr_s, comp.cols), Func):
            raise Unsupported("nested_aggregate", f"condition attribute {attr_s!r}")
        if role == "filter":
            if not isinstance(values, str) or not values.strip():
                raise Unsupported("unsupported_predicate", f"filter values {values!r}")
            c.pred, c.kind = _predicate(comp, values), "filter"
        elif role in GROUP_ROLES:
            each = cb11_each(values)
            vs = str(values or "").strip()
            pairwise = role == "pairwise-key" and bool(re.fullmatch(r"\{\s*\$\w+\s*,\s*\$\w+\s*\}", vs))
            if not (each or pairwise):
                raise Unsupported("unsupported_predicate", f"group values {values!r} (CB-11: EACH(attr))")
            comp.column(attr)
            snapped = comp.cols.snap(attr)
            c.pairwise, c.binds = pairwise, (each[1] if each else None)
            c.group, c.kind = (snapped, pl.col(snapped)), "group"
        elif role == "unit-change":
            if str(values).lower() not in TIME_GRAINS:
                raise Unsupported("unsupported_role", f"unit-change grain {values!r} (non-time unit)")
            c.group, c.kind = _time_group(comp, attr, str(values).lower()), "group"
        elif role in ARM_ROLES and str(values).strip().lower() == "pairs":
            c.kind = "absorbed"
        elif role in ARM_ROLES:
            items = cb11_arm_items(values, attr)
            if not items or len(items) < 2 or not all(isinstance(i, str) for i in items):
                raise Unsupported("unsupported_predicate", f"arm values {values!r} (CB-11: two predicates)")
            labels = [cb11_arm_label(i, attr) for i in items]
            vars_ = [lab for lab in labels if lab.startswith("$")]       # '$a' or 'attr = $a'
            if vars_:
                if len(items) != 2 or len(vars_) != 1:
                    raise Unsupported("arm_label_unresolved", f"arm values {values!r}")
                k = 0 if labels[1].startswith("$") else 1
                c.vs_each, c.arms = vars_[0], [(labels[k], _arm_predicate(comp, items[k]))]
                c.kind = "arms"
                return c
            aggs = [_is_aggregate_text(i, comp) for i in items]
            if all(aggs):
                c.agg_arms, c.kind = list(zip(items, aggs)), "arms"
                return c
            c.arms = [(lab, None if i == "COMPLEMENT" else _arm_predicate(comp, i)) for lab, i in zip(labels, items)]
            comp_idx = [k for k, i in enumerate(items) if i == "COMPLEMENT"]
            if comp_idx:                                    # CB-08: analysis set minus the other arm
                others = [pr for k, (_, pr) in enumerate(c.arms) if k not in comp_idx]
                if len(c.arms) != 2 or len(comp_idx) != 1 or others[0] is None:
                    raise Unsupported("unsupported_role", f"COMPLEMENT arm {values!r}")
                c.arms[comp_idx[0]] = (c.arms[comp_idx[0]][0], ~others[0])
            c.kind = "arms"
        else:
            raise Unsupported("unsupported_role", repr(role))
    except Unsupported as e:
        c.kind, c.reason, c.detail = "unsupported", e.code, e.detail
    except pl.exceptions.PolarsError as e:
        c.kind, c.reason, c.detail = "unsupported", "polars_error", str(e).splitlines()[0]
    return c


def _arm_predicate(comp: Compiler, item: str) -> Optional[pl.Expr]:
    """One CB-11 arm item → predicate (None = ALL, every row)."""
    return None if item == "ALL" else _predicate(comp, item)


def _compile_conditions(comp: Compiler, conditions: Any) -> list[Condition]:
    conds = decode_json(conditions) if isinstance(conditions, str) else conditions
    if isinstance(conds, dict):
        conds = [conds]
    if not isinstance(conds, list):
        return []
    out: list[Condition] = []
    for c in conds:
        if hasattr(c, "to_dict"):                       # reference.Cond / Cross
            c = c.to_dict()
        if not isinstance(c, dict):
            continue
        if "cross" in c:                                 # CB-13: crossed units → a multi-key grouping
            members = [compile_condition(comp, m.to_dict() if hasattr(m, "to_dict") else m) for m in c["cross"]]
            if all(m.kind == "group" for m in members):
                out.extend(members)
            else:
                bad = next(m for m in members if m.kind != "group")
                out.append(Condition(raw=c, role="cross", attr="cross", kind="unsupported",
                                     reason=bad.reason or "unsupported_role", detail=bad.detail or "cross member"))
            continue
        out.append(compile_condition(comp, c))
    return out


# ── Query ─────────────────────────────────────────────────────────────────────


@dataclass
class RefQuery:
    root: str
    filters: list[Condition]
    groups: list[Condition]
    arms: Optional[Condition]
    unsupported: list[Condition]
    aggs: list[tuple[str, pl.Expr]]
    depicted: Optional[dict] = None          # {"function", "columns", "text"} for DISTRIBUTION / FUNCTION / bare roots
    share_attr: Optional[str] = None         # PROPORTION(x = each)
    family: Optional[str] = None
    model_estimated: bool = False

    def describe(self) -> str:
        parts = [self.root] + [f.describe() for f in self.filters + self.groups]
        if self.arms:
            parts.append(self.arms.describe())
        return " | ".join(parts)


def _columns(node: Node) -> list[str]:
    out: list[str] = []

    def walk(n):
        if isinstance(n, Name) and n.name != "*":
            out.append(n.name)
        for k in ("args", "items"):
            for a in getattr(n, k, ()) or ():
                walk(a)
        for k in ("lhs", "rhs", "expr", "pred", "item"):
            if getattr(n, k, None) is not None:
                walk(getattr(n, k))
    walk(node)
    return list(dict.fromkeys(out))


def _has_aggregate(node: Node) -> bool:
    if isinstance(node, Where):
        return True
    if isinstance(node, Func):
        return node.name.upper() in AGGREGATES or any(_has_aggregate(a) for a in node.args)
    if isinstance(node, BinOp):
        return _has_aggregate(node.lhs) or _has_aggregate(node.rhs)
    return False


def build_query(root: Any, conditions: Any, schema: dict, models: Any = None) -> RefQuery:
    """Compile a reference SI; raises ``Unsupported`` if the root cannot be compiled."""
    family, model_estimated = model_context(models)
    comp = Compiler(schema, family, model_estimated)
    root_s = getattr(root, "text", root)
    root_s = root_s if isinstance(root_s, str) else str(root_s)
    node = getattr(root, "tree", None) or parse_expr(root_s, comp.cols)
    if isinstance(node, Text):
        raise Unsupported("prose_root", root_s)

    depicted, aggs, share_attr = None, [], None
    if isinstance(node, Func) and node.name.upper() in DEPICTED:
        for c in _columns(node):
            comp.column(c)
        depicted = {"function": node.name.upper(), "columns": [comp.cols.snap(c) for c in _columns(node)],
                    "text": root_s}
    elif not _has_aggregate(node):
        comp.value(node)                                  # raises on unknown columns
        depicted = {"function": "VALUES", "columns": [comp.cols.snap(c) for c in _columns(node)], "text": root_s}
    elif (isinstance(node, Func) and node.name.upper() == "PROPORTION" and len(node.args) == 1
          and isinstance(node.args[0], Cmp) and isinstance(node.args[0].rhs, Name)
          and node.args[0].rhs.name.lower() == "each"):
        share_attr = comp.cols.snap(node.args[0].lhs.render())
        comp.column(share_attr)
        aggs = [("SHARE", pl.len())]
    else:
        aggs = comp.aggregate(node)

    compiled = _compile_conditions(comp, conditions)
    arms = [c for c in compiled if c.kind == "arms"]
    unsupported = [c for c in compiled if c.kind == "unsupported"] + arms[1:]
    groups = [c for c in compiled if c.kind == "group"]
    arm = arms[0] if arms else None
    if arm is not None and arm.vs_each and not any(g.binds == arm.vs_each for g in groups):
        unsupported.append(arm)
        arm = None
    return RefQuery(root=root_s, filters=[c for c in compiled if c.kind == "filter"], groups=groups, arms=arm,
                    unsupported=unsupported, aggs=aggs, depicted=depicted, share_attr=share_attr,
                    family=family, model_estimated=model_estimated)


# ── Execution ─────────────────────────────────────────────────────────────────


@dataclass
class Cell:
    key: tuple                  # ((attr, value), ...) of the partition cell / arm
    agg: str                    # which aggregate reading
    value: float
    derived: bool = False       # a contrast between arms (difference / ratio)
    kind: str = ""              # difference | ratio (derived cells)
    orientation: str = ""       # primary (CB-16 order) | reversed


@dataclass
class ExecResult:
    status: str                 # ok | unexecutable | depicted
    cells: list = field(default_factory=list)
    reason: str = ""            # reason code when unexecutable
    detail: str = ""
    depicted: Optional[dict] = None


def _contrasts(a: float, b: float) -> list[tuple[float, str, str]]:
    out = [(a - b, "difference", "primary"), (b - a, "difference", "reversed")]
    if b:
        out.append((a / b, "ratio", "primary"))
    if a:
        out.append((b / a, "ratio", "reversed"))
    return out


def execute(q: RefQuery, lf: pl.LazyFrame, filters: Optional[list] = None, groups: Optional[list] = None,
            use_arms: bool = True) -> ExecResult:
    """Evaluate ``q`` (optionally with a different filter / group set, for relaxations)."""
    filters = q.filters if filters is None else filters
    groups = q.groups if groups is None else groups
    agg_arms = use_arms and q.arms is not None and bool(q.arms.agg_arms)
    if q.depicted is not None and not agg_arms:
        return ExecResult("depicted", depicted=q.depicted, reason="depicted", detail=q.depicted["text"])
    if not q.aggs and not agg_arms:
        return ExecResult("unexecutable", reason="unsupported_function", detail="no aggregate")

    base = lf
    for f in filters:
        base = base.filter(f.pred)
    gexprs: dict = {}
    for g in groups:
        alias, expr = g.group
        gexprs.setdefault(alias, expr.alias(alias))
    keys = list(gexprs)
    arm = q.arms if use_arms else None
    cells: list[Cell] = []
    try:
        if arm is not None and arm.agg_arms:                 # arms are aggregates of the root column
            target = parse_expr(q.root)
            vals = []
            for label, node in arm.agg_arms:
                wrapped = Func(node.name, (target,) + tuple(node.args[1:])) if node.args else node
                expr = Compiler(dict(lf.collect_schema())).aggregate(wrapped)[0][1]
                v = base.select(expr.alias("v")).collect()["v"][0]
                if v is not None and v == v:
                    vals.append(float(v))
                    cells.append(Cell((("arm", label),), node.name.upper(), float(v)))
            if len(vals) == 2:
                for v, kind, orient in _contrasts(*vals):
                    cells.append(Cell((("contrast", "arms"),), "ARMS", v, True, kind, orient))
            return ExecResult("ok", cells=cells) if cells else ExecResult("unexecutable", reason="empty_result")

        aggs = [e.alias(f"__{i}") for i, (_, e) in enumerate(q.aggs)]

        def run(frame: pl.LazyFrame, extra_keys: list) -> pl.DataFrame:
            ks = keys + extra_keys
            exprs = [gexprs[k] for k in keys] + [pl.col(k) for k in extra_keys]
            if ks:
                # sorted before capping: group_by order is not deterministic
                return frame.group_by(exprs).agg(aggs).sort(ks, nulls_last=True).head(MAX_CELLS).collect()
            return frame.select(aggs).collect()

        def emit(out: pl.DataFrame, ks: list, arm_label=None, per_arm=None):
            for row in out.iter_rows(named=True):
                gkey = tuple((k, row[k]) for k in ks)
                key = gkey + ((("arm", arm_label),) if arm_label is not None else ())
                for i, (agg_label, _) in enumerate(q.aggs):
                    v = row[f"__{i}"]
                    if v is None or v != v:
                        continue
                    cells.append(Cell(key, agg_label, float(v)))
                    if per_arm is not None:
                        per_arm.setdefault((gkey, agg_label), []).append(float(v))

        if q.share_attr:                                    # shares of each level within the cell
            out = run(base, [q.share_attr])
            tot: dict = {}
            for row in out.iter_rows(named=True):
                ck = tuple(row[k] for k in keys)
                tot[ck] = tot.get(ck, 0) + row["__0"]
            for row in out.iter_rows(named=True):
                ck = tuple(row[k] for k in keys)
                cells.append(Cell(tuple((k, row[k]) for k in keys + [q.share_attr]), "SHARE",
                                  row["__0"] / tot[ck] if tot[ck] else float("nan")))
        elif arm is not None and arm.vs_each:               # {label, $a}: the label arm against each level
            label, pred = arm.arms[0]
            ref_frame = base.filter(pred) if pred is not None else base
            ref_keys = [k for k in keys if not any(g.binds == arm.vs_each and g.group[0] == k for g in groups)]
            ref_out = run(ref_frame, []) if not ref_keys else None
            if ref_out is None or ref_out.height == 0:
                return ExecResult("unexecutable", reason="arm_label_unresolved", detail=f"arm {label!r}")
            ref_vals = {agg: ref_out[f"__{i}"][0] for i, (agg, _) in enumerate(q.aggs)}
            emit(ref_out, [], arm_label=label)
            level_out = run(base, [])
            emit(level_out, keys)
            for row in level_out.iter_rows(named=True):
                gkey = tuple((k, row[k]) for k in keys)
                for i, (agg, _) in enumerate(q.aggs):
                    a, b = ref_vals.get(agg), row[f"__{i}"]
                    if a is None or b is None or a != a or b != b:
                        continue
                    for v, kind, orient in _contrasts(float(a), float(b)):
                        cells.append(Cell(gkey + (("contrast", label),), agg, v, True, kind, orient))
        else:
            per_arm: dict = {}
            for label, pred in (arm.arms if arm is not None else [(None, None)]):
                frame = base.filter(pred) if pred is not None else base
                if label is not None and pred is not None and frame.select(pl.len()).collect().item() == 0:
                    return ExecResult("unexecutable", reason="arm_label_unresolved", detail=f"arm {label!r} matches no rows")
                emit(run(frame, []), keys, label, per_arm)
            pair_keys = [g.group[0] for g in groups if g.pairwise]
            if pair_keys:
                by_agg: dict = {}
                for c in cells:
                    by_agg.setdefault(c.agg, []).append(c)
                for agg_label, cs in by_agg.items():
                    if len(cs) > 60:
                        continue
                    for i, a in enumerate(cs):
                        for b in cs[i + 1:]:
                            for v, kind, orient in _contrasts(a.value, b.value):
                                cells.append(Cell(a.key + b.key, agg_label, v, True, kind, orient))
            if arm is not None and len(arm.arms) == 2:
                for (gkey, agg_label), vals in per_arm.items():
                    if len(vals) == 2:
                        for v, kind, orient in _contrasts(*vals):
                            cells.append(Cell(gkey + (("contrast", "arms"),), agg_label, v, True, kind, orient))
    except pl.exceptions.PolarsError as e:
        return ExecResult("unexecutable", reason="polars_error", detail=str(e).splitlines()[0])
    if not cells:
        for f in filters:                                # name the filter that empties the analysis set
            if f.pred is not None and lf.filter(f.pred).select(pl.len()).collect().item() == 0:
                return ExecResult("unexecutable", reason="filter_label_unresolved",
                                  detail=f"{f.describe()} matches no rows")
        return ExecResult("unexecutable", reason="empty_result")
    return ExecResult("ok", cells=cells)


# ── Result cache ──────────────────────────────────────────────────────────────


def query_key(q: RefQuery, dataset_fp: str, filters: Optional[list] = None, groups: Optional[list] = None,
              use_arms: bool = True) -> str:
    """Stable key for one execution: dataset fingerprint + compiled query + analysis set."""
    import hashlib
    import json as _json
    filters = q.filters if filters is None else filters
    groups = q.groups if groups is None else groups
    arm = q.arms if use_arms else None
    payload = {
        # v3: v2 lost "root" / "aggs" to a comment, so queries differing only in their
        # aggregate shared one cache entry
        "v": 3, "data": dataset_fp, "root": q.root, "aggs": [(lab, str(e)) for lab, e in q.aggs],
        "depicted": q.depicted, "share": q.share_attr, "family": q.family, "me": q.model_estimated,
        "filters": sorted(str(f.pred) for f in filters),
        "groups": sorted(f"{g.group[0]}={g.group[1]}|{g.pairwise}|{g.binds}" for g in groups),
        "arm": None if arm is None else [arm.raw, [(lab, str(pr)) for lab, pr in arm.arms], arm.vs_each,
                                         [lab for lab, _ in arm.agg_arms]],
    }
    return hashlib.sha256(_json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:24]


def execute_cached(q: RefQuery, lf: pl.LazyFrame, cache_dir, dataset_fp: str, **kw) -> ExecResult:
    """``execute`` with an on-disk cache (polars over the full data is the slow part)."""
    import json as _json
    from pathlib import Path
    path = Path(cache_dir) / f"{query_key(q, dataset_fp, **kw)}.json"
    if path.exists():
        d = _json.loads(path.read_text(encoding="utf-8"))
        cells = [Cell(tuple(tuple(k) for k in c["key"]), c["agg"], c["value"], c["derived"], c["kind"],
                      c["orientation"]) for c in d["cells"]]
        return ExecResult(d["status"], cells, d["reason"], d["detail"], d["depicted"])
    res = execute(q, lf, **kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json.dumps({
        "status": res.status, "reason": res.reason, "detail": res.detail, "depicted": res.depicted,
        "cells": [{"key": [list(k) for k in c.key], "agg": c.agg, "value": c.value, "derived": c.derived,
                   "kind": c.kind, "orientation": c.orientation} for c in res.cells],
    }, default=str), encoding="utf-8")
    return res


# ── NL → IR root equivalence ──────────────────────────────────────────────────


def subsample(lf: pl.LazyFrame, frac: float, seed: int) -> pl.LazyFrame:
    """Deterministic, lazy row subsample (hash of the row index)."""
    return (lf.with_row_index("__row").filter((pl.col("__row").hash(seed) % 10_000) < int(frac * 10_000))
            .drop("__row"))


def _primary(res: ExecResult) -> dict:
    out: dict = {}
    for c in res.cells:
        if not c.derived:
            out.setdefault(c.agg, {})[c.key] = c.value
    return out


def roots_equivalent(root_a: Any, root_b: Any, conditions: Any, lf: pl.LazyFrame, schema: dict,
                     models: Any = None, k: int = 5, frac: float = 0.2, seed: int = 0,
                     rel_tol: float = 1e-9) -> dict:
    """Are two roots the same quantity? Their values must agree (for some pair of readings)
    on the full data *and* on ``k`` seeded subsamples (guards against coincidence)."""
    try:
        qa = build_query(root_a, conditions, schema, models)
        qb = build_query(root_b, conditions, schema, models)
    except Unsupported as e:
        return {"equivalent": None, "reason": e.code, "detail": e.detail}
    if qa.depicted or qb.depicted:
        same = qa.depicted and qb.depicted and qa.depicted["columns"] == qb.depicted["columns"] \
            and qa.depicted["function"] == qb.depicted["function"]
        return {"equivalent": bool(same), "reason": "depicted", "detail": "compared by function and columns"}
    frames = [lf] + [subsample(lf, frac, seed + i) for i in range(k)]
    results = [(_primary(execute(qa, f)), _primary(execute(qb, f))) for f in frames]
    if not results[0][0] or not results[0][1]:
        return {"equivalent": None, "reason": "empty_result", "detail": ""}

    def close(x: float, y: float) -> bool:
        return abs(x - y) <= rel_tol * max(abs(x), abs(y), 1e-12)

    for la in results[0][0]:
        for lb in results[0][1]:
            if all(set(a.get(la, {})) == set(b.get(lb, {})) and a.get(la)
                   and all(close(a[la][key], b[lb][key]) for key in a[la]) for a, b in results):
                return {"equivalent": True, "reason": "values agree", "detail": f"{la} ≡ {lb} on full data + {k} subsamples"}
    return {"equivalent": False, "reason": "values differ", "detail": ""}
