"""Runtime tracer for generated visualization code.

Re-executes ``visualization.py`` with instrumentation and records *what the code
computed*, independent of how it was written (aliases, loops, ``rows.append``,
helper functions, ``base = alt.Chart(...)``):

  - lineage of pandas objects: root columns, filters (predicate text), group keys
    (including ``for key, g in df.groupby(k)`` iteration), derived columns;
  - every aggregate value computed by numpy / pandas, with its lineage
    (``MEDIAN(QUEUED_WAIT_SECONDS) | QUEUE_NAME=tiny``), so plotted numbers can be
    matched back to the computation that produced them (value-provenance matching);
  - resampling (``rng.choice`` / ``rng.integers`` + aggregate): bootstrap statistics
    and the percentile bounds taken from them;
  - statistical tests (scipy.stats) and models (statsmodels) with argument lineage
    and their numeric outputs (statistics, p-values, parameters, intervals, ICs);
  - the data object given to every ``alt.Chart(...)``.

Instrumentation is scoped: pandas methods are patched for the duration of one run
and restored afterwards; numpy / scipy / statsmodels are proxied through a hooked
``__import__`` in the exec namespace. Only calls made *from the script* are
recorded (library-internal calls are ignored).
"""

from __future__ import annotations

import builtins
import math
import signal
import sys
import time
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as _np
import pandas as pd

TRACE_FILENAME = "<campsite-vis>"
MAX_RECORDED_ARRAY = 2000          # record element values of outputs up to this size


# ── Lineage ───────────────────────────────────────────────────────────────────


@dataclass
class Lin:
    columns: tuple = ()             # root dataset columns
    filters: tuple = ()             # predicate texts applied to the rows
    group: tuple = ()               # ((key, value), ...) of the enclosing group
    agg: Optional[str] = None       # aggregate that produced this value/array
    q: Optional[float] = None       # percentile level, when agg is a percentile
    inner: Optional["Lin"] = None   # lineage of the aggregated input (for stats of stats)
    resampled: bool = False
    transform: tuple = ()           # element-wise transforms applied (LOG1P, RANK, ...)
    kind: str = "data"              # data | aggregate | test | model | derived | label
    detail: dict = field(default_factory=dict)

    def describe(self) -> str:
        if self.kind == "expr":
            return self.detail.get("expr", "?")
        base = self.detail.get("expr") or ",".join(self.columns) or "?"
        for t in self.transform:
            base = f"{t}({base})"
        if self.inner is not None and self.agg:
            base = f"{self.agg}({self.inner.describe()})"
        elif self.agg:
            base = f"{self.agg}({base}{', ' + format(self.q, 'g') if self.q is not None else ''})"
        parts = [base]
        if self.filters:
            parts.append("WHERE " + " AND ".join(self.filters))
        if self.group:
            parts.append("BY " + ", ".join(f"{k}={v}" for k, v in self.group))
        if self.resampled:
            parts.append("[resampled]")
        return " ".join(parts)

    def to_dict(self) -> dict:
        d = {"columns": list(self.columns), "filters": list(self.filters),
             "group": [[k, _jsonable(v)] for k, v in self.group], "agg": self.agg, "q": self.q,
             "resampled": self.resampled, "transform": list(self.transform), "kind": self.kind,
             "describe": self.describe()}
        if self.inner is not None:
            d["inner"] = self.inner.to_dict()
        if self.detail:
            d["detail"] = {k: _jsonable(v) for k, v in self.detail.items()}
        return d


def _jsonable(v):
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, (_np.integer,)):
        return int(v)
    if isinstance(v, (_np.floating,)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return str(v)


@dataclass
class Trace:
    events: list = field(default_factory=list)
    values: list = field(default_factory=list)      # (float, Lin, line)
    charts: list = field(default_factory=list)      # {"line", "data_id", "columns", "column_lineage"}
    spec: Optional[dict] = None
    error: Optional[str] = None
    seconds: float = 0.0
    frame_columns: dict = field(default_factory=dict)   # id(frame) -> {col: Lin}


class _State:
    """Mutable tracing state for one run."""

    def __init__(self, base_columns):
        self.base_columns = set(base_columns)
        self.lin: dict[int, Lin] = {}              # id(obj) -> lineage
        self.frame_cols: dict[int, dict] = {}      # id(frame) -> {column: Lin} for derived columns
        self.keep: list = []                       # keep tracked objects alive (stable ids)
        self.group: tuple = ()
        self.pending_resample = False
        self.trace = Trace()
        self.arrays: list = []                     # recently tracked numeric arrays (for subset search)
        self.sorted_cache: dict = {}               # id(array) -> sorted unique values

    # registration
    def set(self, obj, lin: Lin):
        if obj is None or isinstance(obj, (int, float, str, bool)):
            return
        self.lin[id(obj)] = lin
        self.keep.append(obj)
        if isinstance(obj, (_np.ndarray, pd.Series)) and lin.kind in ("data", "derived"):
            self.arrays.append(obj)
            if len(self.arrays) > 64:
                self.arrays.pop(0)

    def get(self, obj) -> Optional[Lin]:
        return self.lin.get(id(obj))


_S: Optional[_State] = None


def _script_line() -> Optional[int]:
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_filename == TRACE_FILENAME:
            return f.f_lineno
        f = f.f_back
    return None


def _from_script(depth: int = 2) -> bool:
    try:
        return sys._getframe(depth).f_code.co_filename == TRACE_FILENAME
    except ValueError:
        return False


def _event(kind: str, **kw):
    if _S is not None:
        _S.trace.events.append({"kind": kind, "line": _script_line(), **{k: _jsonable(v) for k, v in kw.items()}})


def _record(value, lin: Lin):
    """Record numeric outputs for value-provenance matching."""
    if _S is None:
        return
    line = _script_line()
    for v in _iter_numbers(value):
        _S.trace.values.append((v, lin, line))


def _iter_numbers(value, limit=MAX_RECORDED_ARRAY):
    if isinstance(value, (bool, _np.bool_)):
        return
    if isinstance(value, (int, float, _np.integer, _np.floating)):
        f = float(value)
        if math.isfinite(f):
            yield f
        return
    if isinstance(value, pd.Series):
        value = value.to_numpy()
    if isinstance(value, _np.ndarray) and value.dtype.kind in "fiu" and value.size <= limit:
        for x in value.ravel():
            f = float(x)
            if math.isfinite(f):
                yield f
    elif isinstance(value, (list, tuple)) and len(value) <= limit:
        for x in value:
            yield from _iter_numbers(x, limit)


# ── Frame / series lineage helpers ────────────────────────────────────────────


def _frame_lin(frame) -> Lin:
    lin = _S.get(frame) if _S else None
    return lin or Lin(group=_S.group if _S else ())


def _column_lin(frame, col) -> Lin:
    fl = _frame_lin(frame)
    derived = _S.frame_cols.get(id(frame), {}).get(col) if _S else None
    if derived is not None and derived.kind == "label":
        return Lin(**{**derived.__dict__, "filters": fl.filters, "group": fl.group})
    if derived is not None and derived.kind == "mask":         # d["failed"] = d.EXIT_CODE != 0
        return Lin(columns=derived.columns, filters=fl.filters, group=fl.group,
                   transform=(f"[{derived.detail.get('pred')}]",), kind="data")
    if derived is not None:
        return Lin(columns=derived.columns, filters=fl.filters or derived.filters, group=fl.group,
                   agg=derived.agg, q=derived.q, inner=derived.inner, resampled=derived.resampled,
                   transform=derived.transform, kind=derived.kind, detail=derived.detail)
    cols = (col,) if col in _S.base_columns else ()
    return Lin(columns=cols, filters=fl.filters, group=fl.group,
               kind="data" if cols else "derived", detail={} if cols else {"name": str(col)})


def _inherit_frame(src, dst, extra_filter: Optional[str] = None, keep_cols=True):
    if _S is None or not isinstance(dst, (pd.DataFrame, pd.Series)):
        return dst
    fl = _frame_lin(src)
    filters = fl.filters + ((extra_filter,) if extra_filter else ())
    if isinstance(dst, pd.DataFrame):
        _S.set(dst, Lin(columns=fl.columns, filters=filters, group=fl.group, kind="data"))
        if keep_cols and id(src) in _S.frame_cols:
            _S.frame_cols[id(dst)] = dict(_S.frame_cols[id(src)])
    else:
        lin = _S.get(src)
        if lin is not None:
            _S.set(dst, Lin(**{**lin.__dict__, "filters": lin.filters + ((extra_filter,) if extra_filter else ())}))
    return dst


def _pred_of(mask) -> Optional[str]:
    lin = _S.get(mask) if _S else None
    return lin.detail.get("pred") if lin is not None and lin.kind == "mask" else None


def _fmt_value(v) -> str:
    if isinstance(v, (list, tuple, set, pd.Index, _np.ndarray, pd.Series)):
        items = list(v)[:20]
        return "{" + ", ".join(str(x) for x in items) + ("…" if len(v) > 20 else "") + "}"
    return repr(v) if isinstance(v, str) else str(v)


def _series_name(s) -> str:
    lin = _S.get(s) if _S else None
    if lin is not None and lin.columns:
        name = ",".join(lin.columns)
        for t in lin.transform:
            name = f"{t}({name})"
        return name
    return str(getattr(s, "name", "?"))


# ── pandas patches ────────────────────────────────────────────────────────────

_PATCHES: list[tuple[Any, str, Any]] = []


def _patch(cls, name, make):
    orig = cls.__dict__.get(name, getattr(cls, name))
    _PATCHES.append((cls, name, orig))
    setattr(cls, name, make(orig))


def _restore():
    while _PATCHES:
        cls, name, orig = _PATCHES.pop()
        setattr(cls, name, orig)


_AGG_NAMES = {"median": "MEDIAN", "mean": "MEAN", "sum": "SUM", "count": "COUNT", "std": "STDDEV",
              "var": "VARIANCE", "min": "MIN", "max": "MAX", "quantile": "PERCENTILE", "size": "COUNT",
              "nunique": "COUNT_DISTINCT", "sem": "SEM", "first": "FIRST", "last": "LAST", "prod": "PROD",
              "average": "MEAN", "nanmedian": "MEDIAN", "nanmean": "MEAN", "percentile": "PERCENTILE",
              "nanpercentile": "PERCENTILE", "nanquantile": "PERCENTILE", "nanstd": "STDDEV",
              "nanvar": "VARIANCE", "nansum": "SUM", "amax": "MAX", "amin": "MIN"}


def _agg_name(func) -> str:
    if isinstance(func, str):
        return _AGG_NAMES.get(func, func.upper())
    name = getattr(func, "__name__", str(func))
    return _AGG_NAMES.get(name, "LAMBDA" if name == "<lambda>" else name.upper())


def _install_pandas():
    from pandas.core.groupby.generic import DataFrameGroupBy, SeriesGroupBy
    from pandas.core.groupby.groupby import GroupBy
    from pandas.core.indexing import _LocIndexer
    from pandas.core.strings.accessor import StringMethods

    DF, S = pd.DataFrame, pd.Series

    def df_getitem(orig):
        def f(self, key):
            out = orig(self, key)
            if _S is None or not _from_script():
                return out
            if isinstance(key, str) or (not isinstance(key, (list, tuple, S, _np.ndarray, slice)) and key in getattr(self, "columns", [])):
                if isinstance(out, S):
                    _S.set(out, _column_lin(self, key))
            elif isinstance(key, S) and key.dtype == bool:
                pred = _pred_of(key) or "<mask>"
                _inherit_frame(self, out, pred)
                _event("filter", pred=pred)
            elif isinstance(key, (list, tuple)) and isinstance(out, DF):
                _inherit_frame(self, out)
            return out
        return f

    def df_setitem(orig):
        def f(self, key, value):
            orig(self, key, value)
            if _S is None or not _from_script() or not isinstance(key, str):
                return
            lin = _S.get(value)
            if lin is None and isinstance(value, S) and value.name is not None:
                prev = _column_lin(self, value.name)          # e.g. d[c] = pd.to_numeric(d[c])
                if prev.columns or prev.agg:
                    lin = prev
            if lin is None and isinstance(value, S) and value.name in _S.base_columns:
                lin = Lin(columns=(value.name,), kind="data")
            if lin is None:
                lin = Lin(kind="derived", detail={"name": key, "line": _script_line()})
            _S.frame_cols.setdefault(id(self), {})[key] = lin
            _S.keep.append(self)
            _event("derive_column", column=key, lineage=lin.describe())
        return f

    def loc_getitem(orig):
        def f(self, key):
            out = orig(self, key)
            if _S is None or not _from_script():
                return out
            mask = key[0] if isinstance(key, tuple) else key
            if isinstance(mask, S) and mask.dtype == bool:
                pred = _pred_of(mask) or "<mask>"
                _inherit_frame(self.obj, out, pred)
                _event("filter", pred=pred)
                if isinstance(key, tuple) and isinstance(key[1], str) and isinstance(out, S):
                    lin = _column_lin(self.obj, key[1])
                    _S.set(out, Lin(**{**lin.__dict__, "filters": lin.filters + (pred,)}))
            elif isinstance(out, (DF, S)):
                _inherit_frame(self.obj, out)
            return out
        return f

    def df_query(orig):
        def f(self, expr, *a, **k):
            out = orig(self, expr, *a, **k)
            if _S is not None and _from_script():
                _inherit_frame(self, out, expr)
                _event("filter", pred=expr)
            return out
        return f

    def carry(orig):
        def f(self, *a, **k):
            out = orig(self, *a, **k)
            if _S is not None and _from_script() and isinstance(out, (DF, S)):
                _inherit_frame(self, out)
            return out
        return f

    def cmp(op):
        def make(orig):
            def f(self, other):
                out = orig(self, other)
                if _S is not None and _from_script() and isinstance(out, S):
                    lin = _S.get(self)
                    pred = f"{_series_name(self)} {op} {_fmt_value(other)}"
                    if lin is not None and lin.kind == "label" and op in ("=", "!="):
                        # g == "Multi GPU" where g = np.where(gpus > 1, "Multi GPU", ...)
                        base = lin.detail.get("pred")
                        is_true = str(other) == lin.detail.get("true")
                        if (is_true and op == "=") or (not is_true and op == "!="):
                            pred = base
                        else:
                            pred = f"NOT ({base})"
                    _S.set(out, Lin(kind="mask", columns=lin.columns if lin else (), detail={"pred": pred}))
                return out
            return f
        return make

    def boolop(op):
        def make(orig):
            def f(self, other):
                out = orig(self, other)
                if _S is not None and _from_script() and isinstance(out, S):
                    a, b = _pred_of(self), _pred_of(other) if isinstance(other, S) else None
                    if a or b:
                        _S.set(out, Lin(kind="mask", detail={"pred": f"({a or '?'}) {op} ({b or '?'})"}))
                return out
            return f
        return make

    def invert(orig):
        def f(self):
            out = orig(self)
            if _S is not None and _from_script() and _pred_of(self):
                _S.set(out, Lin(kind="mask", detail={"pred": f"NOT ({_pred_of(self)})"}))
            return out
        return f

    def isin(orig):
        def f(self, values):
            out = orig(self, values)
            if _S is not None and _from_script():
                _S.set(out, Lin(kind="mask", detail={"pred": f"{_series_name(self)} IN {_fmt_value(values)}"}))
            return out
        return f

    def between(orig):
        def f(self, left, right, *a, **k):
            out = orig(self, left, right, *a, **k)
            if _S is not None and _from_script():
                _S.set(out, Lin(kind="mask", detail={"pred": f"{_series_name(self)} BETWEEN {left} AND {right}"}))
            return out
        return f

    def str_contains(orig):
        def f(self, pat, *a, **k):
            out = orig(self, pat, *a, **k)
            if _S is not None and _from_script():
                _S.set(out, Lin(kind="mask", detail={"pred": f"CONTAINS({_series_name(self._data)}, {pat!r})"}))
            return out
        return f

    def to_numpy(orig):
        def f(self, *a, **k):
            out = orig(self, *a, **k)
            if _S is not None and _from_script() and _S.get(self) is not None:
                _S.set(out, _S.get(self))
            return out
        return f

    values_prop = S.__dict__["values"]

    def values_get(self):
        out = values_prop.fget(self)
        if _S is not None and _from_script() and _S.get(self) is not None:
            _S.set(out, _S.get(self))
        return out

    def series_agg(name):
        def make(orig):
            def f(self, *a, **k):
                out = orig(self, *a, **k)
                if _S is not None and _from_script():
                    lin = _S.get(self) or Lin(columns=(self.name,) if self.name in _S.base_columns else (),
                                              group=_S.group)
                    q = a[0] if name == "quantile" and a else k.get("q")
                    rec = Lin(columns=lin.columns, filters=lin.filters, group=lin.group or _S.group,
                              agg=_AGG_NAMES.get(name, name.upper()),
                              q=float(q) if isinstance(q, (int, float)) else None,
                              transform=lin.transform, resampled=lin.resampled, kind="aggregate",
                              inner=lin if lin.agg and lin.detail.get("by") else None,
                              detail={"expr": lin.detail["expr"]} if lin.kind == "expr" else {})
                    _record(out, rec)
                    _event("aggregate", op=rec.agg, of=lin.describe())
                return out
            return f
        return make

    def transform(name):
        def make(orig):
            def f(self, *a, **k):
                out = orig(self, *a, **k)
                if _S is not None and _from_script() and _S.get(self) is not None and isinstance(out, S):
                    lin = _S.get(self)
                    _S.set(out, Lin(**{**lin.__dict__, "transform": lin.transform + (name.upper(),)}))
                return out
            return f
        return make

    def groupby(orig):
        def f(self, by=None, *a, **k):
            out = orig(self, by, *a, **k)
            if _S is not None and _from_script():
                keys = tuple(by) if isinstance(by, (list, tuple)) else (by,)
                keys = tuple(_series_name(x) if isinstance(x, S) else str(x) for x in keys)
                if isinstance(self, DF):                      # renamed / derived keys → source column
                    keys = tuple((_column_lin(self, k).columns or (k,))[0] if k in self.columns else k
                                 for k in keys)
                fl = _frame_lin(self) if isinstance(self, DF) else (_S.get(self) or Lin())
                _S.set(out, Lin(columns=fl.columns, filters=fl.filters, group=fl.group, kind="groupby",
                                detail={"by": keys, "src": id(self)}))
                _S.keep.append(self)
                _event("groupby", by=keys)
            return out
        return f

    def gb_iter(orig):
        def f(self):
            lin = _S.get(self) if _S else None
            if lin is None or not _from_script():
                yield from orig(self)
                return
            by = lin.detail["by"]
            src = next((o for o in _S.keep if id(o) == lin.detail["src"]), None)
            saved = _S.group
            try:
                for key, sub in orig(self):
                    vals = key if isinstance(key, tuple) else (key,)
                    _S.group = saved + tuple(zip(by, vals))
                    if isinstance(sub, DF):
                        _S.set(sub, Lin(filters=lin.filters, group=_S.group, kind="data"))
                        if src is not None and id(src) in _S.frame_cols:
                            _S.frame_cols[id(sub)] = dict(_S.frame_cols[id(src)])
                    elif isinstance(sub, S):
                        base = _S.get(src) or Lin()
                        _S.set(sub, Lin(columns=base.columns, filters=lin.filters, group=_S.group,
                                        transform=base.transform, kind="data"))
                    yield key, sub
            finally:
                _S.group = saved
        return f

    def gb_getitem(orig):
        def f(self, key):
            out = orig(self, key)
            lin = _S.get(self) if _S else None
            if lin is not None and _from_script():
                _S.set(out, Lin(**{**lin.__dict__, "detail": {**lin.detail, "col": key}}))
            return out
        return f

    def gb_agg(name):
        def make(orig):
            def f(self, *a, **k):
                out = orig(self, *a, **k)
                lin = _S.get(self) if _S else None
                if lin is None or not _from_script():
                    return out
                _record_groupby_result(self, lin, name, a, k, out)
                return out
            return f
        return make

    def df_rename(orig):
        def f(self, *a, **k):
            out = orig(self, *a, **k)
            if _S is None or not _from_script() or not isinstance(out, DF):
                return out
            _inherit_frame(self, out)
            mapping = k.get("columns") or (a[0] if a and isinstance(a[0], dict) else None)
            if isinstance(mapping, dict):
                cols = _S.frame_cols.setdefault(id(out), {})
                for old_name, new_name in mapping.items():
                    cols[new_name] = _column_lin(self, old_name)
                _S.keep.append(out)
            return out
        return f

    _patch(DF, "__getitem__", df_getitem)
    _patch(DF, "rename", df_rename)
    _patch(DF, "__setitem__", df_setitem)
    _patch(_LocIndexer, "__getitem__", loc_getitem)
    _patch(DF, "query", df_query)
    for m in ("copy", "dropna", "sort_values", "reset_index", "head", "tail", "sample", "assign",
              "set_index", "fillna", "astype", "drop", "drop_duplicates", "nlargest", "nsmallest", "replace"):
        _patch(DF, m, carry)
    for m in ("copy", "dropna", "astype", "sort_values", "fillna", "reset_index", "head", "sample"):
        _patch(S, m, carry)
    for op, dunder in (("=", "__eq__"), ("!=", "__ne__"), ("<", "__lt__"), ("<=", "__le__"),
                       (">", "__gt__"), (">=", "__ge__")):
        _patch(S, dunder, cmp(op))
    def arith(op, reflected=False):
        def make(orig):
            def f(self, other):
                out = orig(self, other)
                if _S is None or not _from_script() or not isinstance(out, S):
                    return out
                a = _S.get(self)
                if isinstance(other, (int, float, _np.integer, _np.floating)) and not isinstance(other, bool):
                    if a is not None and a.kind != "mask":
                        c = _fmt_value(float(other))
                        t = f"{c}{op}·" if reflected else f"·{op}{c}"
                        lin = Lin(**{**a.__dict__, "transform": a.transform + (t,)})
                        _S.set(out, lin)
                        if out.size <= MAX_RECORDED_ARRAY and (a.columns or a.agg):
                            _record(out, lin)               # only informative lineage
                    return out
                b = _S.get(other) if isinstance(other, S) else None
                if a is not None or b is not None:
                    def core(l):
                        return Lin(**{**l.__dict__, "filters": (), "group": ()}).describe() if l else "?"
                    da, db = core(a), core(b)
                    if reflected:
                        da, db = db, da
                    cols = tuple(dict.fromkeys((a.columns if a else ()) + (b.columns if b else ())))
                    lin = Lin(columns=cols, kind="expr", filters=(a or b).filters,
                              detail={"expr": f"({da} {op} {db})"})
                    _S.set(out, lin)
                    if out.size <= MAX_RECORDED_ARRAY and cols:
                        _record(out, lin)
                return out
            return f
        return make

    for op, dunder, rdunder in (("/", "__truediv__", "__rtruediv__"), ("*", "__mul__", "__rmul__"),
                                ("-", "__sub__", "__rsub__"), ("+", "__add__", "__radd__")):
        _patch(S, dunder, arith(op))
        _patch(S, rdunder, arith(op, reflected=True))
    _patch(S, "__and__", boolop("AND"))
    _patch(S, "__or__", boolop("OR"))
    _patch(S, "__invert__", invert)
    _patch(S, "isin", isin)
    _patch(S, "between", between)
    _patch(StringMethods, "contains", str_contains)
    _patch(S, "to_numpy", to_numpy)
    _PATCHES.append((S, "values", values_prop))
    S.values = property(values_get)
    for m in ("median", "mean", "sum", "count", "std", "var", "min", "max", "quantile", "nunique", "sem"):
        _patch(S, m, series_agg(m))
    for m in ("rank", "abs", "clip", "apply", "map", "diff", "pct_change", "cumsum"):
        _patch(S, m, transform(m))
    _patch(DF, "groupby", groupby)
    _patch(S, "groupby", groupby)
    _patch(GroupBy, "__iter__", gb_iter)
    _patch(DataFrameGroupBy, "__getitem__", gb_getitem)
    for cls in (SeriesGroupBy, DataFrameGroupBy):
        for m in ("agg", "aggregate", "median", "mean", "sum", "count", "size", "std", "var", "min", "max",
                  "quantile", "nunique", "sem"):
            if m in cls.__dict__ or hasattr(cls, m):
                _patch(cls, m, gb_agg(m))
    _patch(S, "value_counts", gb_agg_value_counts)

    def corr(orig):
        def f(self, other=None, *a, **k):
            out = orig(self, other, *a, **k) if other is not None else orig(self, *a, **k)
            if _S is not None and _from_script():
                ca = (_S.get(self) or Lin()).columns if isinstance(self, S) else tuple(map(str, self.columns))
                cb = (_S.get(other) or Lin()).columns if isinstance(other, S) else ()
                method = k.get("method", a[0] if a else "pearson")
                _record(out, Lin(columns=tuple(dict.fromkeys(ca + cb)), agg="CORR", kind="aggregate",
                                 detail={"method": str(method)}))
                _event("test", name=f"corr_{method}", module="pandas", outputs={}, columns=list(ca + cb), groups=[])
            return out
        return f

    _patch(S, "corr", corr)
    _patch(DF, "corr", corr)


def gb_agg_value_counts(orig):
    def f(self, *a, **k):
        out = orig(self, *a, **k)
        if _S is not None and _from_script():
            lin = _S.get(self) or Lin(columns=(self.name,) if self.name in _S.base_columns else ())
            for key, v in out.items():
                _S.trace.values.append((float(v), Lin(columns=lin.columns, filters=lin.filters,
                                                     group=_S.group + ((_series_name(self), key),),
                                                     agg="COUNT", kind="aggregate"), _script_line()))
            _event("aggregate", op="COUNT", of=f"value_counts({_series_name(self)})")
        return out
    return f


def _record_groupby_result(gb, lin: Lin, method: str, a, k, out):
    """Record each cell of a groupby aggregation with its group key and source column."""
    by = lin.detail["by"]
    src_col = lin.detail.get("col")
    src = next((o for o in _S.keep if id(o) == lin.detail["src"]), None)

    def col_lin(c) -> Lin:
        if src is not None and isinstance(src, pd.DataFrame):
            return _column_lin(src, c)
        base = _S.get(src) if src is not None else None
        return base or Lin(columns=(c,) if c in _S.base_columns else ())

    # mapping result column -> (source column, aggregate name)
    mapping: dict = {}
    if method in ("agg", "aggregate"):
        func = a[0] if a else None
        if k and func is None:
            for new, spec in k.items():
                if isinstance(spec, tuple) and len(spec) == 2:
                    mapping[new] = (spec[0], _agg_name(spec[1]))
                elif hasattr(spec, "column"):
                    mapping[new] = (spec.column, _agg_name(spec.aggfunc))
        elif isinstance(func, dict):
            for c, fn in func.items():
                fns = fn if isinstance(fn, (list, tuple)) else [fn]
                for fn1 in fns:
                    mapping[(c, fn1 if isinstance(fn1, str) else getattr(fn1, "__name__", ""))] = (c, _agg_name(fn1))
                    mapping.setdefault(c, (c, _agg_name(fns[0])))
        elif isinstance(func, (list, tuple)) and len(func) > 1:
            for fn in func:                        # MultiIndex columns (col, fn) or fn names
                fname = fn if isinstance(fn, str) else getattr(fn, "__name__", "")
                mapping[fname] = (src_col, _agg_name(fn))
        elif func is not None:
            name = _agg_name(func[0] if isinstance(func, (list, tuple)) and len(func) == 1 else func)
            mapping["__all__"] = (src_col, name)
    else:
        mapping["__all__"] = (src_col, _AGG_NAMES.get(method, method.upper()))

    def rec_for(col_key, src_name, agg):
        cl = col_lin(src_name) if src_name is not None else Lin()
        detail = {"by": list(by)}
        if cl.kind == "expr":
            detail["expr"] = cl.detail.get("expr")
        return Lin(columns=cl.columns, filters=lin.filters or cl.filters, group=(), agg=agg,
                   transform=cl.transform, kind="aggregate", detail=detail)

    frame = out.to_frame() if isinstance(out, pd.Series) else out
    if not isinstance(frame, pd.DataFrame):
        return
    names = list(frame.index.names) if frame.index.names else list(by)
    derived = {}
    for col in frame.columns:
        if col in mapping:
            src_name, agg = mapping[col]
        elif "__all__" in mapping:
            src_name, agg = mapping["__all__"]
            if src_name is None:
                src_name = col if not isinstance(col, tuple) else col[0]
        else:
            src_name, agg = (col[0], _agg_name(col[1])) if isinstance(col, tuple) else (col, "?")
        base = rec_for(col, src_name, agg)
        base.detail["by"] = list(names) if names else list(by)
        derived[col if not isinstance(col, tuple) else "_".join(map(str, col))] = base
        series = frame[col]
        for idx, v in series.items():
            keyvals = idx if isinstance(idx, tuple) else (idx,)
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                g = tuple(zip([str(n) for n in names], keyvals))
                _S.trace.values.append((fv, Lin(**{**base.__dict__, "group": _S.group + g}), _script_line()))
    _S.set(out, Lin(filters=lin.filters, group=_S.group, kind="data"))
    _S.frame_cols[id(out)] = {c: Lin(**{**d.__dict__}) for c, d in derived.items()}
    for n in names:                         # group keys become columns after reset_index
        _S.frame_cols[id(out)].setdefault(str(n), Lin(columns=(str(n),) if str(n) in _S.base_columns else (),
                                                      kind="data"))
    _event("aggregate", op=",".join(sorted({m[1] for m in mapping.values()})) or method, by=list(by))


# ── numpy proxy ───────────────────────────────────────────────────────────────

_NP_AGGS = {"median", "mean", "average", "sum", "std", "var", "percentile", "quantile", "nanmedian", "nanmean",
            "nanpercentile", "nanquantile", "nanstd", "nanvar", "nansum", "max", "min", "amax", "amin"}
_NP_TRANSFORMS = {"log": "LOG", "log1p": "LOG1P", "log10": "LOG10", "log2": "LOG2", "sqrt": "SQRT",
                  "exp": "EXP", "abs": "ABS", "expm1": "EXPM1"}


def _lookup_or_subset(x) -> Optional[Lin]:
    lin = _S.get(x)
    if lin is not None:
        return lin
    try:
        arr = _np.asarray(x)
    except Exception:
        return None
    if arr.dtype.kind not in "fiu" or arr.size == 0:
        return None
    flat = arr.ravel()
    sample = flat[_np.linspace(0, flat.size - 1, num=min(32, flat.size)).astype(int)]
    sample = sample[_np.isfinite(sample)] if sample.dtype.kind == "f" else sample
    if sample.size == 0:
        return None
    for cand in reversed(_S.arrays):
        cl = _S.get(cand)
        if cl is None or cl.group != _S.group and cl.group:
            continue
        uniq = _S.sorted_cache.get(id(cand))
        if uniq is None:                       # sorted unique values, computed once per array
            cv = _np.asarray(cand)
            if cv.dtype.kind not in "fiu" or cv.size < 1:
                _S.sorted_cache[id(cand)] = _np.array([])
                continue
            uniq = _S.sorted_cache[id(cand)] = _np.unique(cv[:5_000_000])
        if uniq.size == 0:
            continue
        pos = _np.searchsorted(uniq, sample)
        pos[pos >= uniq.size] = uniq.size - 1
        if (uniq[pos] == sample).all():
            # values drawn from a tracked array: a subset (or resample) of it
            return Lin(**{**cl.__dict__, "resampled": cl.resampled or _S.pending_resample or arr.ndim > 1})
    return None


class _ModuleProxy(types.ModuleType):
    def __init__(self, real, wrapper):
        super().__init__(real.__name__)
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_wrapper", wrapper)
        object.__setattr__(self, "_cache", {})

    def __getattr__(self, name):
        cache = object.__getattribute__(self, "_cache")
        if name in cache:
            return cache[name]
        real = object.__getattribute__(self, "_real")
        val = getattr(real, name)
        out = object.__getattribute__(self, "_wrapper")(real, name, val)
        cache[name] = out
        return out

    def __dir__(self):
        return dir(object.__getattribute__(self, "_real"))


def _np_wrap(real_mod, name, val):
    if isinstance(val, types.ModuleType) and val.__name__ == "numpy.random":
        return _ModuleProxy(val, _np_random_wrap)
    if name in _NP_AGGS and callable(val):
        def agg(*a, **k):
            out = val(*a, **k)
            if _S is None or not _from_script() or not a:
                return out
            lin = _lookup_or_subset(a[0]) or Lin(group=_S.group)
            q = a[1] if name in ("percentile", "quantile", "nanpercentile", "nanquantile") and len(a) > 1 else k.get("q")
            axis = k.get("axis", a[2] if len(a) > 2 and name in ("percentile", "quantile") else None)
            aggn = _AGG_NAMES.get(name, name.upper())
            if lin.kind == "aggregate" or lin.agg or lin.detail.get("by"):   # statistic of statistics
                rec = Lin(columns=lin.columns, filters=lin.filters, group=_S.group or lin.group, agg=aggn,
                          inner=lin, resampled=lin.resampled, kind="aggregate")
            else:
                rec = Lin(columns=lin.columns, filters=lin.filters, group=_S.group or lin.group, agg=aggn,
                          transform=lin.transform, resampled=lin.resampled, kind="aggregate",
                          detail={"expr": lin.detail["expr"]} if lin.kind == "expr" else {})
            if q is not None and _np.ndim(q) == 1 and _np.ndim(out) >= 1 and axis is None:
                for qi, oi in zip(_np.atleast_1d(q), _np.atleast_1d(out)):
                    _record(oi, Lin(**{**rec.__dict__, "q": float(qi)}))
            else:
                if q is not None and _np.ndim(q) == 0:
                    rec.q = float(q)
                if axis is not None and isinstance(out, _np.ndarray) and out.size > 1:
                    _S.set(out, rec)                             # array of statistics (e.g. bootstrap)
                    _S.trace.events.append({"kind": "aggregate_array", "line": _script_line(),
                                            "op": aggn, "of": lin.describe(), "resampled": rec.resampled})
                else:
                    _record(out, rec)
            if lin.resampled or rec.resampled:
                _S.pending_resample = False
            return out
        return agg
    if name in _NP_TRANSFORMS and callable(val):
        def tr(*a, **k):
            out = val(*a, **k)
            if _S is not None and _from_script() and a:
                lin = _S.get(a[0])
                if lin is not None and isinstance(out, (_np.ndarray, pd.Series)):
                    _S.set(out, Lin(**{**lin.__dict__, "transform": lin.transform + (_NP_TRANSFORMS[name],)}))
            return out
        return tr
    if name in ("asarray", "array", "sort", "ravel", "concatenate") and callable(val):
        def pas(*a, **k):
            out = val(*a, **k)
            if _S is not None and _from_script() and a:
                src = a[0][0] if name == "concatenate" and isinstance(a[0], (list, tuple)) and a[0] else a[0]
                lin = _S.get(src)
                if lin is not None:
                    _S.set(out, lin)
            return out
        return pas
    if name == "where" and callable(val):
        def where(*a, **k):
            out = val(*a, **k)
            if _S is not None and _from_script() and len(a) == 3 and _pred_of(a[0]) is not None:
                _S.set(out, Lin(kind="label", detail={"pred": _pred_of(a[0]), "true": str(a[1]),
                                                      "false": str(a[2])}))
                _event("label", pred=_pred_of(a[0]), true=a[1], false=a[2])
            return out
        return where
    if name == "histogram" and callable(val):
        def hist(*a, **k):
            out = val(*a, **k)
            if _S is not None and _from_script() and a:
                lin = _lookup_or_subset(a[0]) or Lin()
                counts, edges = out
                _S.set(counts, Lin(**{**lin.__dict__, "agg": "HISTOGRAM_COUNT", "kind": "aggregate"}))
                _S.set(edges, Lin(**{**lin.__dict__, "agg": "BIN_EDGE", "kind": "aggregate"}))
                _record(counts, Lin(**{**lin.__dict__, "agg": "HISTOGRAM_COUNT", "kind": "aggregate"}))
                _record(edges, Lin(**{**lin.__dict__, "agg": "BIN_EDGE", "kind": "aggregate"}))
                _event("histogram", of=lin.describe())
            return out
        return hist
    return val


class _GeneratorProxy:
    def __init__(self, g):
        self._g = g

    def __getattr__(self, name):
        val = getattr(self._g, name)
        if name in ("choice", "integers", "permutation", "random", "normal", "poisson", "binomial",
                    "uniform", "exponential", "multinomial", "dirichlet", "beta", "gamma"):
            return _rng_method(name, val)
        return val


def _rng_method(name, val):
    def f(*a, **k):
        out = val(*a, **k)
        if _S is not None and _from_script():
            _S.pending_resample = True
            lin = _S.get(a[0]) if a and name in ("choice", "permutation") else None
            if lin is not None and isinstance(out, _np.ndarray):
                _S.set(out, Lin(**{**lin.__dict__, "resampled": True}))
            _event("random", op=name, of=lin.describe() if lin else None)
        return out
    return f


def _np_random_wrap(real_mod, name, val):
    if name in ("default_rng", "RandomState", "Generator") and callable(val):
        def make(*a, **k):
            return _GeneratorProxy(val(*a, **k))
        return make
    if name in ("choice", "randint", "permutation", "normal", "rand", "randn", "random", "poisson", "binomial"):
        return _rng_method(name, val)
    return val


# ── scipy / statsmodels proxies ───────────────────────────────────────────────


def _arg_lineages(args) -> list:
    out = []
    for x in args:
        if isinstance(x, (list, tuple)) and x and not isinstance(x[0], (int, float, str)):
            out.append([(_lookup_or_subset(e) or Lin()).describe() for e in x])
        elif isinstance(x, pd.DataFrame):
            out.append(_frame_lin(x).describe())
        elif isinstance(x, (pd.Series, _np.ndarray)):
            out.append((_lookup_or_subset(x) or Lin()).describe())
        elif isinstance(x, (int, float, str)):
            out.append(x)
        else:
            out.append(type(x).__name__)
    return out


def _arg_columns(args) -> list:
    import re as _re
    cols, groups = [], []
    flat = []
    for x in args:
        flat.extend(x if isinstance(x, (list, tuple)) else [x])
    eq_filters: dict = {}
    for x in flat:
        if isinstance(x, pd.DataFrame):
            lin = _S.get(x)
            if lin is not None and lin.detail.get("crosstab_index"):     # contingency table
                groups.extend(lin.detail["crosstab_index"])
                cols.extend(lin.detail["crosstab_columns"])
            continue
        lin = _lookup_or_subset(x) if isinstance(x, (pd.Series, _np.ndarray)) else None
        if lin is not None:
            cols.extend(lin.columns)
            groups.extend(k for k, _ in lin.group)
            for f in lin.filters:                 # d[d.partition == "a"] per argument
                m = _re.match(r"^\(?([A-Za-z_]\w*) = (.+?)\)?$", f)
                if m:
                    eq_filters.setdefault(m.group(1), set()).add(m.group(2))
    groups.extend(a for a, vals in eq_filters.items() if len(vals) >= 2)
    return [sorted(set(cols) - set(groups)), sorted(set(groups))]


def _result_numbers(res) -> dict:
    out = {}
    if isinstance(res, pd.DataFrame) and res.size <= 200:
        for c in res.columns:
            if any(t in str(c) for t in ("PR(", "F", "p", "stat", "chi")):
                for i, v in enumerate(res[c].tolist()):
                    if isinstance(v, (int, float)) and math.isfinite(float(v)):
                        out[f"{c}[{i}]"] = float(v)
        return out
    for attr in ("statistic", "pvalue", "correlation", "slope", "intercept", "rvalue", "stderr", "low", "high"):
        v = getattr(res, attr, None)
        if isinstance(v, (int, float, _np.floating)):
            out[attr] = float(v)
    ci = getattr(res, "confidence_interval", None)
    if callable(ci):
        try:
            c = ci()
            out["ci_low"], out["ci_high"] = float(c.low), float(c.high)
        except Exception:
            pass
    if not out and isinstance(res, tuple):
        for i, v in enumerate(res[:4]):
            if isinstance(v, (int, float, _np.floating)):
                out[f"out{i}"] = float(v)
    return out


def _test_wrap(module, name, val):
    if isinstance(val, types.ModuleType):
        return _ModuleProxy(val, _test_wrap) if val.__name__.startswith(("scipy", "statsmodels")) else val
    if isinstance(val, type):
        # only model classes, statsmodels.stats helpers (e.g. Table) and scipy.stats classes
        # (gaussian_kde); families, links and other building blocks stay real classes
        if (val.__module__.startswith("statsmodels") and (hasattr(val, "fit")
                                                          or val.__module__.startswith("statsmodels.stats"))) \
                or (val.__module__.startswith("scipy.stats") and not name.startswith("rv_")):
            return _model_class(val)
        return val
    if not isinstance(val, (types.FunctionType, types.BuiltinFunctionType, types.MethodType)) or name.startswith("_"):
        return val          # distribution objects (stats.chi2), constants, ... stay real

    def f(*a, **k):
        out = val(*a, **k)
        if _S is None or not _from_script():
            return out
        if type(out).__module__.startswith("statsmodels") and hasattr(out, "fit"):
            return _wrap_instance(out, name, a, k)
        nums = _result_numbers(out)
        parts = out if isinstance(out, tuple) else (out,)
        arrays = [(i, x) for i, x in enumerate(parts)
                  if isinstance(x, (_np.ndarray, pd.Series)) and getattr(x, "dtype", None) is not None
                  and x.dtype.kind in "fiu" and x.size <= MAX_RECORDED_ARRAY]
        if not nums and not arrays:
            return out                      # helper (add_constant, ...), not a test
        cols, groups = _arg_columns(a)
        for i, x in arrays:                 # e.g. proportion_confint -> (lo_array, hi_array)
            _record(x, Lin(columns=tuple(cols), agg=f"{name}[{i}]", kind="test",
                           detail={"test": name, "groups": groups}))
        _event("test", name=name, module=module.__name__, args=_arg_lineages(a),
               kwargs={kk: vv for kk, vv in k.items() if isinstance(vv, (str, int, float, bool))},
               outputs=nums, columns=cols, groups=groups)
        for key, v in nums.items():
            _S.trace.values.append((v, Lin(columns=tuple(cols), agg=key, kind="test",
                                           detail={"test": name, "groups": groups}), _script_line()))
        return out
    return f


def _resolve_vars(formula: Optional[str], data) -> dict:
    """Formula variable -> source column(s) via the data frame's lineage."""
    import re as _re
    if not formula or not isinstance(data, pd.DataFrame):
        return {}
    out = {}
    for name in set(_re.findall(r"[A-Za-z_][\w.]*", formula)):
        if name in data.columns:
            lin = _column_lin(data, name)
            out[name] = {"columns": list(lin.columns), "transform": list(lin.transform),
                         "describe": lin.describe()}
    return out


def _wrap_instance(obj, cls_name, args, kwargs=None):
    if _S is None:
        return obj
    kwargs = kwargs or {}
    formula = args[0] if args and isinstance(args[0], str) else kwargs.get("formula")
    data = kwargs.get("data", args[1] if len(args) > 1 and isinstance(args[1], pd.DataFrame) else None)
    arrays = [x for x in list(args) + [kwargs.get("endog"), kwargs.get("exog")]
              if isinstance(x, (pd.Series, pd.DataFrame, _np.ndarray))]
    arg_cols = []
    def rep(lin: Lin, fallback: str = "") -> list:
        preds = [t[1:-1] for t in lin.transform if t.startswith("[")]
        if preds:                                  # (state_simple == 'TIMEOUT').astype(int)
            return [preds[0].replace("'", "")]
        if lin.kind == "mask" and lin.detail.get("pred"):
            return [lin.detail["pred"].replace("'", "")]
        return list(lin.columns) or ([fallback] if fallback else [])

    for x in arrays:
        if isinstance(x, pd.DataFrame):
            arg_cols.append([c for col in x.columns for c in rep(_column_lin(x, col), str(col))])
        else:
            arg_cols.append(rep(_lookup_or_subset(x) or Lin()))
    _event("model", name=cls_name, module=type(obj).__module__, args=_arg_lineages(args),
           formula=formula, variables=_resolve_vars(formula, data), arg_columns=arg_cols)
    if hasattr(obj, "fit"):
        return _ModelProxy(obj, cls_name, arg_cols)
    return _ObjectProxy(obj, cls_name)


class _ClassProxy:
    """Callable stand-in for a statsmodels class that keeps its class attributes
    (``MixedLM.from_formula``, constants); constructed objects are proxied."""

    def __init__(self, cls):
        self._cls = cls

    def __call__(self, *a, **k):
        obj = self._cls(*a, **k)
        return _wrap_instance(obj, self._cls.__name__, a, k) if _from_script() else obj

    def __getattr__(self, name):
        val = getattr(self._cls, name)
        if name in ("from_formula",) and callable(val):
            def make(*a, **k):
                obj = val(*a, **k)
                return _wrap_instance(obj, self._cls.__name__, a, k) if _from_script() else obj
            return make
        return val

    def __instancecheck__(self, inst):
        return isinstance(inst, self._cls)


def _model_class(cls):
    return _ClassProxy(cls)


def _safe_attr(obj, attr):
    try:
        return getattr(obj, attr, None)
    except Exception:          # statsmodels raises NotImplementedError for e.g. RLM.aic
        return None


_GENERIC_NAMES = {"y", "endog", "const", "intercept"}


def _model_columns(model, arg_cols=None) -> tuple:
    import re as _re
    names = []
    for attr in ("endog_names", "exog_names"):
        v = _safe_attr(model, attr)
        if isinstance(v, str):
            names.append(v)
        elif isinstance(v, (list, tuple)):
            names.extend(str(x) for x in v if str(x) not in ("const", "Intercept"))
    generic = all(n.lower() in _GENERIC_NAMES or _re.fullmatch(r"x\d*", n) for n in names) if names else True
    if generic and arg_cols:                       # arrays were passed: use their lineage
        flat = [c for group in arg_cols for c in group]
        if flat:
            return tuple(dict.fromkeys(flat))
    return tuple(dict.fromkeys(names))


def _record_results(res, name: str, arg_cols=None):
    cols = _model_columns(_safe_attr(res, "model"), arg_cols)
    for attr in ("params", "pvalues", "bse", "tvalues"):
        v = _safe_attr(res, attr)
        if v is not None:
            try:
                items = v.items() if hasattr(v, "items") else enumerate(_np.ravel(v))
                for key, x in items:
                    _S.trace.values.append((float(x), Lin(columns=cols, agg=attr, kind="model",
                                                          detail={"model": name, "term": str(key)}), None))
            except Exception:
                pass
    for attr in ("aic", "bic", "llf", "rsquared", "fvalue", "f_pvalue", "statistic", "pvalue"):
        v = _safe_attr(res, attr)
        if isinstance(v, (int, float, _np.floating)):
            _S.trace.values.append((float(v), Lin(columns=cols, agg=attr, kind="model", detail={"model": name}), None))
    ci = _safe_attr(res, "conf_int")
    if callable(ci):
        try:
            c = _np.asarray(ci())
            for x in c.ravel():
                _S.trace.values.append((float(x), Lin(columns=cols, agg="conf_int", kind="model",
                                                      detail={"model": name}), None))
        except Exception:
            pass


class _ModelProxy:
    def __init__(self, obj, name, arg_cols=None):
        object.__setattr__(self, "_obj", obj)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_arg_cols", arg_cols or [])

    def __getattr__(self, attr):
        val = getattr(object.__getattribute__(self, "_obj"), attr)
        name = object.__getattribute__(self, "_name")
        if attr == "fit" and callable(val):
            def fit(*a, **k):
                res = val(*a, **k)
                if _S is not None:
                    model = _safe_attr(res, "model")
                    arg_cols = object.__getattribute__(self, "_arg_cols")
                    cols = _model_columns(model, arg_cols)
                    _event("model_fit", name=name,
                           endog=cols[0] if cols else _safe_attr(model, "endog_names"),
                           exog=list(cols[1:]) if cols else _safe_attr(model, "exog_names"),
                           formula=_safe_attr(_safe_attr(model, "formula"), "__str__") and str(_safe_attr(model, "formula")))
                    _record_results(res, name, arg_cols)
                return res
            return fit
        return val

    def __setattr__(self, k, v):
        setattr(object.__getattribute__(self, "_obj"), k, v)


class _ObjectProxy(_ModelProxy):
    """Constructed helper objects (sm.stats.Table, stats.gaussian_kde): record numeric outputs."""

    def __call__(self, *a, **k):
        out = object.__getattribute__(self, "_obj")(*a, **k)
        if _S is not None and _from_script():
            name = object.__getattribute__(self, "_name")
            _record(out, Lin(agg=f"{name}()", kind="model", detail={"model": name}))
            _event("model_output", name=name, method="__call__")
        return out

    def __getattr__(self, attr):
        val = getattr(object.__getattribute__(self, "_obj"), attr)
        name = object.__getattribute__(self, "_name")
        if callable(val) and not attr.startswith("_"):
            def call(*a, **k):
                out = val(*a, **k)
                if _S is not None:
                    if isinstance(out, (_np.ndarray, pd.Series)):
                        _record(out, Lin(agg=f"{name}.{attr}", kind="model", detail={"model": name}))
                    nums = _result_numbers(out)
                    _event("test", name=f"{name}.{attr}", module="statsmodels", outputs=nums, args=[], columns=[], groups=[])
                    for key, v in nums.items():
                        _S.trace.values.append((v, Lin(agg=key, kind="test", detail={"test": f"{name}.{attr}"}), None))
                return out
            return call
        return val


def _install_crosstab():
    orig = pd.crosstab

    def crosstab(index, columns, *a, **k):
        out = orig(index, columns, *a, **k)
        if _S is not None and _from_script() and isinstance(out, pd.DataFrame):
            def cols(x):
                return list(((_S.get(x) or Lin()).columns or (str(getattr(x, "name", "")),)))
            _S.set(out, Lin(kind="data", detail={"crosstab_index": cols(index), "crosstab_columns": cols(columns)}))
            _event("crosstab", index=cols(index), columns=cols(columns))
        return out

    _PATCHES.append((pd, "crosstab", orig))
    pd.crosstab = crosstab


def _install_get_dummies():
    orig = pd.get_dummies

    def get_dummies(data, *a, **k):
        out = orig(data, *a, **k)
        if _S is not None and _from_script() and isinstance(out, pd.DataFrame):
            cols = _S.frame_cols.setdefault(id(out), {})
            if isinstance(data, pd.Series):
                lin = _S.get(data) or Lin(columns=(str(data.name),))
                for c in out.columns:
                    cols[c] = Lin(columns=lin.columns or (str(data.name),), kind="data")
            elif isinstance(data, pd.DataFrame):
                for c in out.columns:
                    src = next((s for s in data.columns if str(c).startswith(f"{s}_")), None)
                    if src is not None:
                        cols[c] = _column_lin(data, src)
            _S.keep.append(out)
        return out

    _PATCHES.append((pd, "get_dummies", orig))
    pd.get_dummies = get_dummies


def _install_statsmodels_results():
    """Record outputs of results methods (fit lines, prediction intervals) during a run."""
    from statsmodels.base.model import LikelihoodModelResults, Results
    targets = [(Results, ("predict",)), (LikelihoodModelResults, ("get_prediction", "conf_int"))]
    try:
        from statsmodels.regression._prediction import PredictionResults
        targets.append((PredictionResults, ("summary_frame", "conf_int")))
    except ImportError:
        pass
    try:
        from statsmodels.genmod._prediction import PredictionResultsMean
        targets.append((PredictionResultsMean, ("summary_frame", "conf_int")))
    except ImportError:
        pass

    def make(method):
        def wrap(orig):
            def f(self, *a, **k):
                out = orig(self, *a, **k)
                if _S is not None and _from_script():
                    mobj = getattr(self, "model", None)
                    model = type(mobj if mobj is not None else self).__name__
                    cols = _model_columns(mobj)
                    vals = out.to_numpy() if isinstance(out, (pd.DataFrame, pd.Series)) else out
                    if isinstance(vals, _np.ndarray) and vals.dtype.kind in "fiu" and vals.size <= 20000:
                        for x in vals.ravel():
                            if math.isfinite(float(x)):
                                _S.trace.values.append((float(x), Lin(columns=cols, agg=method, kind="model",
                                                                      detail={"model": model}), _script_line()))
                    _event("model_output", name=model, method=method)
                return out
            return f
        return wrap

    for cls, methods in targets:
        for m in methods:
            if m in cls.__dict__:
                _patch(cls, m, make(m))


# ── altair hook ───────────────────────────────────────────────────────────────


def _install_altair():
    import altair as alt

    orig = alt.Chart.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        data = a[0] if a else k.get("data")
        if _S is not None and _from_script() and isinstance(data, pd.DataFrame):
            cols = {}
            for c in data.columns:
                cols[str(c)] = _column_lin(data, c)
            _S.trace.charts.append({"line": _script_line(), "columns": list(map(str, data.columns)),
                                    "n_rows": len(data), "column_lineage": cols})
            _S.keep.append(data)

    _PATCHES.append((alt.Chart, "__init__", orig))
    alt.Chart.__init__ = init


# ── Runner ────────────────────────────────────────────────────────────────────

_TRACKED_IMPORTS = ("numpy", "scipy", "statsmodels")


def _hooked_import(real_import):
    def imp(name, globals=None, locals=None, fromlist=(), level=0):
        mod = real_import(name, globals, locals, fromlist, level)
        top = name.split(".")[0]
        if top not in _TRACKED_IMPORTS:
            return mod
        if fromlist:
            return _proxy_for(mod)
        return _proxy_for(mod)
    return imp


def _proxy_for(mod):
    n = mod.__name__
    if n == "numpy":
        return _ModuleProxy(mod, _np_wrap)
    if n == "numpy.random":
        return _ModuleProxy(mod, _np_random_wrap)
    if n.startswith(("scipy", "statsmodels")):
        return _ModuleProxy(mod, _test_wrap)
    return mod


class _Timeout(Exception):
    pass


@contextmanager
def _time_limit(seconds: int):
    def handler(signum, frame):
        raise _Timeout(f"timed out after {seconds}s")
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def run_traced(code: str, df: pd.DataFrame, timeout: int = 600) -> Trace:
    """Execute generated visualization code with instrumentation; return the trace and spec."""
    global _S
    import altair as alt
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    _S = _State(df.columns)
    _S.set(df, Lin(kind="data"))
    real_import = builtins.__import__
    bltns = dict(builtins.__dict__)
    bltns["__import__"] = _hooked_import(real_import)
    real_len = builtins.len

    def traced_len(obj):
        n = real_len(obj)
        if _S is not None and isinstance(obj, (pd.DataFrame, pd.Series, _np.ndarray)) and _from_script():
            lin = _S.get(obj) or (_frame_lin(obj) if isinstance(obj, pd.DataFrame) else None)
            if lin is not None:
                _S.trace.values.append((float(n), Lin(columns=lin.columns, filters=lin.filters,
                                                      group=_S.group or lin.group, agg="COUNT",
                                                      transform=lin.transform, kind="aggregate"),
                                        _script_line()))
        return n

    bltns["len"] = traced_len
    ns = {"__builtins__": bltns, "__name__": "__campsite_vis__", "df": df, "pd": pd,
          "np": _ModuleProxy(_np, _np_wrap), "alt": alt,
          "sm": _ModuleProxy(sm, _test_wrap), "smf": _ModuleProxy(smf, _test_wrap)}
    trace = _S.trace
    start = time.time()
    try:
        _install_pandas()
        _install_altair()
        _install_statsmodels_results()
        _install_get_dummies()
        _install_crosstab()
        with _time_limit(timeout):
            exec(compile(code, TRACE_FILENAME, "exec"), ns)  # noqa: S102
        chart = ns.get("chart")
        _restore()
        if chart is None:
            trace.error = "no variable named 'chart'"
        else:
            trace.spec = chart.to_dict()
    except BaseException as e:  # noqa: BLE001 — record any failure of generated code
        trace.error = f"{type(e).__name__}: {e}"
    finally:
        _restore()
        trace.seconds = round(time.time() - start, 2)
        _S = None
    return trace
