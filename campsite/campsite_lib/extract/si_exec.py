"""Execute a reference SI (qty.root + conditions) on the dataset.

The reference values are codebook-syntax expressions (``MEDIAN(QUEUED_WAIT_SECONDS)``,
``COUNT(*) WHERE EXIT_CODE != 0 / COUNT(*)``, ``P(EXIT_CODE != 0)``) plus condition
records (filters, partition / stratification keys, contrast arms). This module
compiles them to polars expressions and evaluates them lazily over the dataset's
parquet file, on the *full* data, which is what the stored Vega-Lite specs were
rendered from.

The result is a set of numbers, the values the reference quantity takes per
partition cell / contrast arm, which ``si_verify`` then looks for in the chart's
plotted data. Equivalent spellings of one quantity (``P(x != 0)``,
``COUNT WHERE x != 0 / COUNT``) produce the same numbers, so no rewrite rules are
needed to recognise them.

Anything the executor cannot compile is reported, never guessed:
``RefQuery.unsupported`` lists conditions that were skipped, and ``ExecResult.status``
is ``"unexecutable"`` when the root itself cannot be compiled (prose codes,
nested aggregates, unknown columns).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import polars as pl

from .values import (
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
    decode_json,
    parse_expr,
)

AGGREGATES = {"MEDIAN", "MEAN", "SUM", "MIN", "MAX", "STDDEV", "VARIANCE", "COUNT", "P", "CORR", "SLOPE",
              "PROPORTION", "ASSOCIATION"}   # standardized codebook: PROPORTION ≡ observed P, ASSOCIATION ≡ CORR
ELEMENTWISE = {"LOG1P", "LOG10", "LOG", "LN", "ABS", "SQRT", "EXP"}
MAX_CELLS = 2000


class Unsupported(Exception):
    """A construct the executor does not compile (reported, not guessed)."""


# ── Dataset access ────────────────────────────────────────────────────────────


def dataset_path(name: str) -> Path:
    from ..pipeline.pipeline_runner import DATASET_REGISTRY
    from .datasets import DATA_DIR, _parquet_path

    src = DATA_DIR / DATASET_REGISTRY[name]["datafile"]
    return src if src.suffix == ".parquet" else _parquet_path(DATASET_REGISTRY[name]["datafile"])


def scan(name: str) -> pl.LazyFrame:
    return pl.scan_parquet(dataset_path(name))


# ── Compilation ───────────────────────────────────────────────────────────────


class Compiler:
    def __init__(self, schema: dict[str, pl.DataType]):
        self.schema = schema
        self.cols = ColumnIndex(list(schema))
        self.used: set[str] = set()

    # columns -------------------------------------------------------------
    def column(self, name: str) -> pl.Expr:
        snapped = self.cols.snap(name)
        if snapped not in self.schema:
            raise Unsupported(f"unknown column {name!r}")
        self.used.add(snapped)
        return pl.col(snapped)

    def is_column(self, node: Node) -> bool:
        return isinstance(node, Name) and self.cols.snap(node.name) in self.schema

    def literal(self, node: Node, like: Optional[str] = None) -> Any:
        """A comparison right-hand side, typed after the column it is compared with."""
        if isinstance(node, Num):
            return node.value
        raw = node.value if isinstance(node, Str) else node.name if isinstance(node, Name) else None
        if raw is None:
            if isinstance(node, BinOp) and node.op == "-":     # nre-priority
                return f"{self.literal(node.lhs)}-{self.literal(node.rhs)}"
            raise Unsupported(f"literal {node.render()!r}")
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

    # element-wise values ---------------------------------------------------
    def value(self, node: Node) -> pl.Expr:
        if isinstance(node, Name):
            if node.name == "*":
                raise Unsupported("'*' outside COUNT")
            return self.column(node.name).cast(pl.Float64)
        if isinstance(node, Num):
            return pl.lit(node.value)
        if isinstance(node, BinOp) and node.op in "+-*/":
            a, b = self.value(node.lhs), self.value(node.rhs)
            return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[node.op]
        if isinstance(node, Func) and node.name in ELEMENTWISE and len(node.args) == 1:
            x = self.value(node.args[0])
            return {"LOG1P": x.log1p(), "LOG10": x.log10(), "LOG": x.log(), "LN": x.log(),
                    "ABS": x.abs(), "SQRT": x.sqrt(), "EXP": x.exp()}[node.name]
        if isinstance(node, (Cmp, BoolOp, Not)):
            return self.predicate(node).cast(pl.Float64)
        raise Unsupported(f"value {node.render()!r}")

    # predicates ------------------------------------------------------------
    def predicate(self, node: Node) -> pl.Expr:
        if isinstance(node, BoolOp):
            parts = [self.predicate(i) for i in node.items]
            out = parts[0]
            for p in parts[1:]:
                out = (out & p) if node.op == "AND" else (out | p)
            return out
        if isinstance(node, Not):
            return ~self.predicate(node.item)
        if isinstance(node, Func) and node.name == "CONTAINS" and len(node.args) == 2:
            return self.column(node.args[0].name).cast(pl.Utf8).str.contains(
                str(self.literal(node.args[1])), literal=True)
        if isinstance(node, Cmp):
            if isinstance(node.lhs, Func) and node.lhs.name == "CONTAINS":
                truth = self.literal(node.rhs)
                p = self.predicate(node.lhs)
                return p if truth is True else ~p
            col_name = node.lhs.name if self.is_column(node.lhs) else None
            lhs = self.column(node.lhs.name) if col_name else self.value(node.lhs)
            like = self.cols.snap(col_name) if col_name else None
            if node.op == "IN":
                items = node.rhs.items if isinstance(node.rhs, (SetLit, ListLit)) else (node.rhs,)
                return lhs.is_in([self.literal(i, like) for i in items])
            if node.op == "BETWEEN":
                raise Unsupported("BETWEEN")
            rhs = self.literal(node.rhs, like) if not isinstance(node.rhs, (BinOp, Func)) else self.value(node.rhs)
            return {"=": lhs == rhs, "!=": lhs != rhs, ">": lhs > rhs, "<": lhs < rhs,
                    ">=": lhs >= rhs, "<=": lhs <= rhs}[node.op]
        raise Unsupported(f"predicate {node.render()!r}")

    # aggregates ------------------------------------------------------------
    def aggregate(self, node: Node, where: Optional[pl.Expr] = None) -> list[tuple[str, pl.Expr]]:
        """Candidate aggregate expressions ``[(label, expr)]`` (CORR has two readings)."""
        if isinstance(node, Where):
            pred = self.predicate(node.pred)
            return self.aggregate(node.expr, pred if where is None else where & pred)
        if isinstance(node, BinOp) and node.op in "+-*/":
            lhs, rhs = self.aggregate(node.lhs, where), self.aggregate(node.rhs, where)
            return [(f"{la} {node.op} {lb}", {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[node.op])
                    for la, a in lhs for lb, b in rhs]
        if not isinstance(node, Func) or node.name not in AGGREGATES:
            raise Unsupported(f"not an aggregate: {node.render()!r}")
        name = node.name
        if name == "COUNT":
            a = node.args[0] if node.args else Name("*")
            if isinstance(a, Name) and a.name == "*":
                return [("COUNT", where.sum() if where is not None else pl.len())]
            if self.is_column(a):                          # non-null count of a column
                nn = self.column(a.name).is_not_null()
                return [("COUNT", (nn & where).sum() if where is not None else nn.sum())]
            raise Unsupported(f"COUNT of {a.render()!r}")
        if name in ("P", "PROPORTION"):
            if len(node.args) != 1 or not isinstance(node.args[0], (Cmp, BoolOp, Not)):
                raise Unsupported(f"{name} of a non-predicate: {node.render()!r}")
            p = self.predicate(node.args[0]).cast(pl.Float64)
            return [(name, (p.filter(where) if where is not None else p).mean())]
        if any(isinstance(a, Func) and a.name in AGGREGATES for a in node.args):
            raise Unsupported(f"nested aggregate {node.render()!r}")

        def arg(e: pl.Expr) -> pl.Expr:
            return e.filter(where) if where is not None else e

        if name in ("CORR", "ASSOCIATION"):
            if len(node.args) != 2:
                raise Unsupported(f"{name} arity")
            a, b = arg(self.value(node.args[0])), arg(self.value(node.args[1]))
            return [("PEARSON", pl.corr(a, b, method="pearson")), ("SPEARMAN", pl.corr(a, b, method="spearman"))]
        if name == "SLOPE":
            f = node.args[0] if node.args else None
            if not (isinstance(f, BinOp) and f.op == "~") or len(node.args) != 1:
                raise Unsupported(f"SLOPE form {node.render()!r}")
            y, x = arg(self.value(f.lhs)), arg(self.value(f.rhs))
            return [("OLS_SLOPE", pl.cov(x, y) / x.var())]
        if len(node.args) != 1:
            raise Unsupported(f"{name} arity")
        x = arg(self.value(node.args[0]))
        return [(name, {"MEDIAN": x.median(), "MEAN": x.mean(), "SUM": x.sum(), "MIN": x.min(),
                        "MAX": x.max(), "STDDEV": x.std(), "VARIANCE": x.var()}[name])]


# ── Conditions ────────────────────────────────────────────────────────────────

GROUP_ROLES = {"partition-key", "stratification-key", "pairwise-key"}
ARM_ROLES = {"contrast-arm", "contrast-arm-outer"}
_LEADING_OP = re.compile(r"^\s*(<=|>=|!=|==|=|<|>|≥|≤|≠)")


def _split_set(values: str) -> Optional[list[str]]:
    s = values.strip()
    if s.startswith("{") and s.endswith("}"):
        return [x.strip().strip("\"'") for x in s[1:-1].split(",") if x.strip()]
    return None


@dataclass
class Condition:
    raw: dict
    role: str
    attr: str
    kind: str                         # filter | group | arms | unsupported
    pred: Optional[pl.Expr] = None
    group: Optional[str] = None
    arms: list = field(default_factory=list)     # [(label, pred or None for "all")]
    pairwise: bool = False                       # pairwise-key: contrasts between every two levels
    reason: str = ""

    def describe(self) -> str:
        return f"{self.role}:{self.attr}={self.raw.get('values')}"


def _item_predicate(comp: Compiler, attr: str, item: str) -> Optional[pl.Expr]:
    """One filter / arm item ('>= 16', '= COMPLETED', 'tiny', 'all') → predicate (None = all rows)."""
    item = item.strip()
    if item.lower() in ("all", "any", "*"):
        return None
    if _LEADING_OP.match(item):
        text = f"{attr} {item}"
    elif item.lower().startswith("contains"):
        text = f"CONTAINS({attr}, {item.split(None, 1)[1]})"
    elif re.search(r"\s(OR|AND)\s", item):
        parts = re.split(r"\s+(OR|AND)\s+", item)
        text = " ".join(p if p in ("OR", "AND") else (f"{attr} {p}" if _LEADING_OP.match(p) else p) for p in parts)
    else:
        text = f"{attr} = \"{item}\""
    node = parse_expr(text, comp.cols)
    if isinstance(node, Text):
        raise Unsupported(f"predicate text {text!r}")
    return comp.predicate(node)


def compile_condition(comp: Compiler, cond: dict) -> Condition:
    role = str(cond.get("role", "")).strip()
    attr = cond.get("attr")
    values = str(cond.get("values", "")).strip()
    attr_s = ", ".join(attr) if isinstance(attr, list) else str(attr)
    c = Condition(raw=cond, role=role, attr=attr_s, kind="unsupported")
    try:
        if isinstance(attr, list):
            raise Unsupported("multi-attribute condition")
        if role == "filter":
            items = _split_set(values)
            if items is not None:
                col = comp.column(attr)
                c.pred = col.is_in([comp.literal(Name(i), comp.cols.snap(attr)) for i in items])
            else:
                c.pred = _item_predicate(comp, attr, values)
            c.kind = "filter" if c.pred is not None else "unsupported"
        elif role in GROUP_ROLES:
            pairwise = role == "pairwise-key" and bool(re.fullmatch(r"\{\s*\$\w+\s*,\s*\$\w+\s*\}", values))
            if not (values.lower().startswith("each") or pairwise):
                raise Unsupported(f"group values {values!r}")
            c.pairwise = pairwise
            comp.column(attr)
            c.group, c.kind = comp.cols.snap(attr), "group"
        elif role in ARM_ROLES and values.strip().lower() == "pairs":
            c.kind = "absorbed"                            # the arms of a pairwise key
            return c
        elif role in ARM_ROLES:
            items = _split_set(values)
            if not items or len(items) < 2 or any(i.startswith("$") for i in items):
                raise Unsupported(f"arm values {values!r}")
            c.arms = [(i, None if i.upper() == "COMPLEMENT" else _item_predicate(comp, attr, i)) for i in items]
            comp_idx = [k for k, (i, _) in enumerate(c.arms) if i.upper() == "COMPLEMENT"]
            if comp_idx:                                   # CB-08: analysis set minus the other arm
                others = [pr for k, (_, pr) in enumerate(c.arms) if k not in comp_idx]
                if len(c.arms) != 2 or len(comp_idx) != 1 or others[0] is None:
                    raise Unsupported(f"COMPLEMENT arm {values!r}")
                c.arms[comp_idx[0]] = (c.arms[comp_idx[0]][0], ~others[0])
            c.kind = "arms"
        else:
            raise Unsupported(f"role {role!r}")
    except (Unsupported, pl.exceptions.PolarsError) as e:
        c.kind, c.reason = "unsupported", str(e)
    return c


# ── Query ─────────────────────────────────────────────────────────────────────


@dataclass
class RefQuery:
    root: str
    filters: list[Condition]
    groups: list[Condition]
    arms: Optional[Condition]
    unsupported: list[Condition]
    aggs: list[tuple[str, pl.Expr]]
    raw_column: Optional[str] = None     # root is a bare column / element-wise value (a distribution)

    def describe(self) -> str:
        parts = [self.root]
        parts += [f.describe() for f in self.filters + self.groups]
        if self.arms:
            parts.append(self.arms.describe())
        return " | ".join(parts)


def build_query(root: Any, conditions: Any, schema: dict) -> RefQuery:
    """Compile a reference SI; raises ``Unsupported`` if the root cannot be compiled."""
    comp = Compiler(schema)
    root_s = root if isinstance(root, str) else str(root)
    node = parse_expr(root_s, comp.cols)
    if isinstance(node, Text):
        raise Unsupported(f"prose root {root_s!r}")
    raw_column = None
    if isinstance(node, (Name, BinOp, Func)) and not _has_aggregate(node):
        comp.value(node)                                   # raises if columns are unknown
        raw_column = node.render()
        aggs = []
    else:
        aggs = comp.aggregate(node)

    conds = decode_json(conditions) or []
    if isinstance(conds, dict):
        conds = [conds]
    if not isinstance(conds, list):
        conds = []
    compiled = [compile_condition(comp, c) for c in conds if isinstance(c, dict)]
    arms = [c for c in compiled if c.kind == "arms"]
    unsupported = [c for c in compiled if c.kind == "unsupported"] + arms[1:]
    return RefQuery(
        root=root_s,
        filters=[c for c in compiled if c.kind == "filter"],
        groups=[c for c in compiled if c.kind == "group"],
        arms=arms[0] if arms else None,
        unsupported=unsupported,
        aggs=aggs,
        raw_column=raw_column,
    )


def _has_aggregate(node: Node) -> bool:
    if isinstance(node, (Where,)):
        return True
    if isinstance(node, Func):
        return node.name in AGGREGATES or any(_has_aggregate(a) for a in node.args)
    if isinstance(node, BinOp):
        return _has_aggregate(node.lhs) or _has_aggregate(node.rhs)
    return False


@dataclass
class Cell:
    key: tuple                  # ((attr, value), ...) of the partition cell / arm
    agg: str                    # which aggregate reading
    value: float
    derived: bool = False       # a contrast between arms (difference / ratio)


@dataclass
class ExecResult:
    status: str                 # ok | unexecutable | distribution
    cells: list[Cell] = field(default_factory=list)
    reason: str = ""


def execute(q: RefQuery, lf: pl.LazyFrame, filters: Optional[list[Condition]] = None,
            groups: Optional[list[Condition]] = None, use_arms: bool = True) -> ExecResult:
    """Evaluate ``q`` (optionally with a different filter / group set, for relaxations)."""
    filters = q.filters if filters is None else filters
    groups = q.groups if groups is None else groups
    if q.raw_column is not None:
        return ExecResult("distribution", reason=f"root is a distribution of {q.raw_column}")
    if not q.aggs:
        return ExecResult("unexecutable", reason="no aggregate")

    base = lf
    for f in filters:
        base = base.filter(f.pred)
    keys = list(dict.fromkeys(g.group for g in groups))
    arms = q.arms.arms if (use_arms and q.arms) else [(None, None)]
    cells: list[Cell] = []
    try:
        per_arm: dict = {}
        for label, pred in arms:
            frame = base.filter(pred) if pred is not None else base
            aggs = [e.alias(f"__{i}") for i, (_, e) in enumerate(q.aggs)]
            out = (frame.group_by(keys).agg(aggs) if keys else frame.select(aggs)).head(MAX_CELLS).collect()
            for row in out.iter_rows(named=True):
                gkey = tuple((k, row[k]) for k in keys)
                key = gkey + ((("arm", label),) if label is not None else ())
                for i, (agg_label, _) in enumerate(q.aggs):
                    v = row[f"__{i}"]
                    if v is None or v != v:
                        continue
                    cells.append(Cell(key, agg_label, float(v)))
                    per_arm.setdefault((gkey, agg_label), []).append(float(v))
        pair_keys = [g.group for g in groups if g.pairwise]
        if pair_keys:                                               # pairwise contrasts between levels
            by_agg: dict = {}
            for c in cells:
                by_agg.setdefault(c.agg, []).append(c)
            for agg_label, cs in by_agg.items():
                if len(cs) > 60:
                    continue
                for i, a in enumerate(cs):
                    for b in cs[i + 1:]:
                        for v in (a.value - b.value, b.value - a.value) + \
                                ((a.value / b.value,) if b.value else ()) + ((b.value / a.value,) if a.value else ()):
                            cells.append(Cell(a.key + b.key, agg_label, v, derived=True))
        if use_arms and q.arms and len(q.arms.arms) == 2:          # the contrast itself
            for (gkey, agg_label), vals in per_arm.items():
                if len(vals) == 2:
                    a, b = vals
                    for v in (a - b, b - a) + ((a / b,) if b else ()) + ((b / a,) if a else ()):
                        cells.append(Cell(gkey + (("contrast", "arms"),), agg_label, v, derived=True))
    except pl.exceptions.PolarsError as e:
        return ExecResult("unexecutable", reason=f"polars: {str(e).splitlines()[0]}")
    if not cells:
        return ExecResult("unexecutable", reason="empty result")
    return ExecResult("ok", cells=cells)
