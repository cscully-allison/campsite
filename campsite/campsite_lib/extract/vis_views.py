"""View tree of a Vega-Lite spec: leaf views, layer roles, view roles and visible text.

Generated charts are usually compositions (``bars + ci + ref``, ``a | b``, ``a & b``,
``alt.vconcat``). The executed spec already contains the resolved tree, so no Python
parsing is needed here:

  - concat nodes (hconcat / vconcat / concat) are split into **leaf views**;
    a layer, a single unit, a facet or a repeat is one view;
  - each unit (mark) gets a **layer role**: estimate, interval, reference, observed,
    distribution, text;
  - each view gets a **view role**: T (text panel), A (answer: reference + estimate on
    the same axis, or a hypothesis/test/verdict title), D (diagnostic), C (context).
    If no view qualifies as A, the last non-T data view is the answer view.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

CONCAT_KEYS = ("hconcat", "vconcat", "concat")
POSITION = ("x", "y")
INTERVAL_MARKS = {"errorbar", "errorband"}
POINT_MARKS = {"point", "circle", "square", "tick", "bar", "line", "trail"}

_ANSWER_TITLE = re.compile(
    r"hypothes|\bvs\.?\b.*(threshold|reference)|threshold|Δ|delta|supported|reject|"
    r"p\s*[<=]|alpha|α", re.I)
_DIAG_TITLE = re.compile(r"\b(bic|aic|waic|residual|regime prob|diagnostic|posterior predictive)\b", re.I)


@dataclass
class Unit:
    path: str
    mark: str
    encoding: dict
    data: Optional[str]            # dataset name (inherited)
    datum_values: dict             # channel -> literal datum/value
    transforms: list
    role: str = ""
    n_rows: Optional[int] = None


@dataclass
class View:
    index: int
    path: str
    units: list[Unit] = field(default_factory=list)
    title: str = ""
    facet: list[str] = field(default_factory=list)
    role: str = ""
    role_reason: str = ""

    def channels(self) -> set[str]:
        return {c for u in self.units for c in u.encoding}


def _mark_type(n: dict) -> Optional[str]:
    m = n.get("mark")
    return m.get("type") if isinstance(m, dict) else m


def _title_text(t: Any) -> str:
    if t is None:
        return ""
    if isinstance(t, str):
        return t
    if isinstance(t, list):
        return " ".join(_title_text(x) for x in t)
    if isinstance(t, dict):
        return " ".join(_title_text(t.get(k)) for k in ("text", "subtitle"))
    return str(t)


def _data_name(n: dict, inherited: Optional[str]) -> Optional[str]:
    d = n.get("data")
    if isinstance(d, dict) and "name" in d:
        return d["name"]
    if isinstance(d, dict) and "values" in d:
        return f"inline@{id(d)}"
    return inherited


def _units(n: dict, path: str, data: Optional[str], datasets: dict, out: list[Unit]) -> None:
    data = _data_name(n, data)
    if "layer" in n:
        for i, c in enumerate(n["layer"]):
            _units(c, f"{path}.layer[{i}]", data, datasets, out)
        return
    for key in ("spec",):                     # facet / repeat inner spec
        if key in n:
            _units(n[key], f"{path}.{key}", data, datasets, out)
            return
    mark = _mark_type(n)
    if mark is None:
        return
    enc = {k: v for k, v in (n.get("encoding") or {}).items()}
    datum = {k: v.get("datum", v.get("value")) for k, v in enc.items()
             if isinstance(v, dict) and ("datum" in v or "value" in v) and "field" not in v}
    rows = datasets.get(data)
    inline = n.get("data", {}).get("values") if isinstance(n.get("data"), dict) else None
    n_rows = len(inline) if isinstance(inline, list) else (len(rows) if isinstance(rows, list) else None)
    out.append(Unit(path=path, mark=mark, encoding=enc, data=data, datum_values=datum,
                    transforms=n.get("transform", []), n_rows=n_rows))


def _leaf_views(n: dict, path: str, data: Optional[str], datasets: dict, views: list[View],
                title: str = "") -> None:
    data = _data_name(n, data)
    for key in CONCAT_KEYS:
        if key in n:
            # a concat's own title describes the whole chart, not its first view (kept in texts)
            for i, c in enumerate(n[key]):
                _leaf_views(c, f"{path}.{key}[{i}]", data, datasets, views, title)
            return
    v = View(index=len(views), path=path, title=_title_text(n.get("title")))
    facet = n.get("facet") or {}
    if isinstance(facet, dict):
        v.facet = [f.get("field") for f in facet.values() if isinstance(f, dict) and f.get("field")] \
            if "field" not in facet else [facet["field"]]
    enc = n.get("encoding") or {}
    for ch in ("row", "column", "facet"):
        if isinstance(enc.get(ch), dict) and enc[ch].get("field"):
            v.facet.append(enc[ch]["field"])
    _units(n, path, data, datasets, v.units)
    if v.units:
        views.append(v)


# ── Layer roles ───────────────────────────────────────────────────────────────


def _field(enc: dict, ch: str) -> Optional[str]:
    e = enc.get(ch)
    return e.get("field") if isinstance(e, dict) else None


def _is_binned(u: Unit) -> bool:
    for ch in POSITION:
        e = u.encoding.get(ch)
        if isinstance(e, dict) and (e.get("bin") or re.search(r"bin|edge", str(e.get("field", "")), re.I)):
            return True
    return any("bin" in t or "density" in t for t in u.transforms if isinstance(t, dict))


def _layer_role(u: Unit, view_units: list[Unit]) -> str:
    enc, mark = u.encoding, u.mark
    has2 = any(c in enc for c in ("x2", "y2"))
    if mark == "text":
        return "text"
    if mark in INTERVAL_MARKS or (mark in ("rule", "area", "bar") and has2 and mark != "rect"):
        if mark == "bar" and _is_binned(u):
            return "distribution"
        return "interval"
    if mark == "rect":
        return "distribution" if "color" in enc else "interval"
    if mark == "rule":
        if u.datum_values or (u.n_rows == 1):
            return "reference"
        return "reference-series"
    if mark == "area" or _is_binned(u):
        return "distribution"
    if mark in ("point", "circle") and u.n_rows and u.n_rows > 60 \
            and all(isinstance(enc.get(c), dict) and enc[c].get("type") == "quantitative" for c in POSITION):
        return "distribution"                                  # scatter of observations
    if mark == "line" and any(isinstance(t, dict) and "density" in t for t in u.transforms):
        return "distribution"
    return "estimate"


def _reference_axis(u: Unit) -> Optional[str]:
    for ch in POSITION:
        if ch in u.encoding:
            return ch
    return None


def _estimate_axis(u: Unit) -> Optional[str]:
    """The axis carrying the measured value: the quantitative axis opposite a categorical
    one; for two quantitative axes (scatter, fit line) the dependent axis y."""
    types = {c: (u.encoding.get(c) or {}).get("type") if isinstance(u.encoding.get(c), dict) else None
             for c in POSITION}
    quant = [c for c in POSITION if types[c] == "quantitative"]
    if len(quant) == 1:
        return quant[0]
    if len(quant) == 2:
        return "y"
    return next((c for c in POSITION if c in u.encoding), None)


_DIAG_FIELD = re.compile(r"resid|regime|waic|\bbic\b|\baic\b|_bic|_aic|prob_state|posterior_state", re.I)


# ── View roles ────────────────────────────────────────────────────────────────


def _view_role(v: View) -> tuple[str, str]:
    roles = [u.role for u in v.units]
    data_units = [u for u in v.units if u.role != "text"]
    quant_pos = any(isinstance(u.encoding.get(c), dict) and u.encoding[c].get("field")
                    for u in v.units for c in POSITION)
    if not data_units or (all(r == "text" for r in roles) and not quant_pos):
        return "T", "text marks only"
    if all(u.role == "text" or (u.mark == "text") for u in v.units):
        return "T", "text marks only"
    refs = [u for u in v.units if u.role == "reference"]
    ests = [u for u in v.units if u.role in ("estimate", "interval")]
    for r in refs:
        ax = _reference_axis(r)
        if ax and any(_estimate_axis(e) == ax for e in ests):
            return "A", f"reference rule + estimate on {ax}"
    fields = " ".join(str(_field(u.encoding, c) or "") for u in v.units
                      for c in (*POSITION, *(("color",) if u.mark == "rect" else ())))
    if (_DIAG_TITLE.search(v.title) or _DIAG_FIELD.search(fields)) and not refs:
        return "D", "diagnostic title or fields"
    if _ANSWER_TITLE.search(v.title) and ests and not any(u.role == "distribution" for u in v.units):
        return "A", "hypothesis/test title"
    return "C", "context"


@dataclass
class ViewTree:
    views: list[View]
    texts: list[dict]           # {"source": ..., "text": ...}
    datasets: dict

    def to_dict(self) -> dict:
        return {
            "views": [{"index": v.index, "path": v.path, "role": v.role, "role_reason": v.role_reason,
                       "title": v.title, "facet": v.facet,
                       "units": [{"path": u.path, "mark": u.mark, "role": u.role, "data": u.data,
                                  "n_rows": u.n_rows, "datum": u.datum_values,
                                  "encoding": {c: ({k: e.get(k) for k in ("field", "type", "aggregate", "bin", "title")
                                                    if isinstance(e, dict) and k in e} if isinstance(e, dict) else e)
                                               for c, e in u.encoding.items()}}
                                 for u in v.units]}
                      for v in self.views],
            "texts": self.texts,
        }


def _collect_text(spec: dict, views: list[View], datasets: dict) -> list[dict]:
    out = []

    def walk(n, path):
        if isinstance(n, dict):
            if "title" in n and not isinstance(n.get("title"), dict) or isinstance(n.get("title"), dict):
                t = _title_text(n.get("title"))
                if t:
                    out.append({"source": f"title@{path}", "text": t})
            for k, v in n.items():
                if k in ("datasets", "data", "config"):
                    continue
                if k == "encoding" and isinstance(v, dict):
                    for ch, e in v.items():
                        if isinstance(e, dict):
                            for key in ("title",):
                                if isinstance(e.get(key), str):
                                    out.append({"source": f"{ch}.title@{path}", "text": e[key]})
                            axis = e.get("axis") if isinstance(e.get("axis"), dict) else {}
                            if isinstance(axis.get("title"), str):
                                out.append({"source": f"{ch}.axis@{path}", "text": axis["title"]})
                walk(v, f"{path}.{k}")
        elif isinstance(n, list):
            for i, c in enumerate(n):
                walk(c, f"{path}[{i}]")

    walk(spec, "$")
    for v in views:
        for u in v.units:
            if u.mark != "text":
                continue
            if "text" in u.datum_values:
                out.append({"source": f"text-mark@{u.path}", "text": str(u.datum_values["text"])})
            f = _field(u.encoding, "text")
            rows = datasets.get(u.data) if u.data else None
            if f and isinstance(rows, list):
                for r in rows[:50]:
                    if r.get(f) not in (None, ""):
                        out.append({"source": f"text-mark@{u.path}", "text": str(r[f])})
    seen, uniq = set(), []
    for t in out:
        if t["text"] not in seen:
            seen.add(t["text"])
            uniq.append(t)
    return uniq


def build_view_tree(spec: dict) -> ViewTree:
    datasets = spec.get("datasets", {}) or {}
    views: list[View] = []
    _leaf_views(spec, "$", None, datasets, views)
    for v in views:
        for u in v.units:
            u.role = _layer_role(u, v.units)
        v.role, v.role_reason = _view_role(v)
    data_views = [v for v in views if v.role != "T"]
    has_text_panel = len(data_views) < len(views)
    if data_views and not any(v.role == "A" for v in views):
        if not has_text_panel:
            data_views[-1].role, data_views[-1].role_reason = "A", "fallback: last data view"
        else:
            # beside a text panel, a summary view (estimates with intervals, no raw
            # distribution) is the answer; a raw-data view stays context
            summary = [v for v in data_views
                       if any(u.role == "interval" for u in v.units)
                       and any(u.role == "estimate" for u in v.units)
                       and not any(u.role == "distribution" for u in v.units)]
            if len(summary) == 1:
                summary[0].role, summary[0].role_reason = "A", "summary view beside a text panel"
    return ViewTree(views=views, texts=_collect_text(spec, views, datasets), datasets=datasets)
