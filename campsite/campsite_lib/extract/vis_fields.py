"""Deterministic VIS field rules over ``vis_facts.json``.

Policies follow the human coding of multi-view charts (subchart audit + adjudication):

  ref / comparator  the answer view's literal reference rule; else a criterion stated in
                    text ("p < 0.01", "alpha = 0.01"); a rule at a computed statistic is
                    ``computed``; no criterion → NA / absent / ᚦ (C1)
  qty.root          lineage of the answer view's estimate; a difference / ratio of the same
                    statistic peels to that statistic; different statistics of one column
                    peel to the column (as in the IR rules)
  uncertainty       union over data views: resampled / CI intervals → interval, model
                    intervals → modeled; distributions → distribution; any rendered p-value
                    → p-value (C5); information criteria; plotted spread → variance
  qty.model         traced tests and models (+ tests named in non-leaked comments / strings)
  conditions        filters on the estimate's lineage; differing operand filters → contrast
                    arm; category axes with ≥ 3 groups → partition key
  qty.type          arithmetic of the estimate, else the test family, else the view's marks
  event.partition   test fingerprint, pairwise differences, or k ≥ 3 groups vs a reference

Every field gets provenance ``{confidence, method: "rule", evidence}``.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from . import codebook as C

THORN = "ᚦ"
_P_TEXT = re.compile(r"\bp\s*(=|<|>|≤|≥|<=)\s*[\d.e\-]+|p[-_ ]?value|\bp\s*=|pvalue", re.I)
_ALPHA_TEXT = re.compile(r"(?:α|alpha)\s*(<=|<|=|≤)\s*(0?\.\d+)", re.I)
_P_CRITERION = re.compile(r"\bp\s*(<=|<|≤)\s*(0?\.1|0?\.05|0?\.01|0?\.001)\b(?!\d)", re.I)
_IC_TEXT = re.compile(r"\b(BIC|AIC|WAIC)\b")
_CMP_TEXT = re.compile(r"(>=|<=|!=|≥|≤|≠|>|<)\s*(-?\d+(?:\.\d+)?)")
_CMP_CANON = {"≥": ">=", "≤": "<=", "≠": "!="}
_TEST_SKIP = re.compile(r"confint|descrstat|add_constant", re.I)
_CI_Q = {2.5, 97.5, 5.0, 95.0, 0.025, 0.975, 0.05, 0.95, 0.5, 99.5}


# ── Rendering lineage in the human code syntax ───────────────────────────────


def _base(lin: dict) -> tuple[str, Optional[str]]:
    """(expression, indicator predicate) of a lineage's input."""
    expr = (lin.get("detail") or {}).get("expr")
    base = expr.strip() if expr else ", ".join(lin.get("columns") or []) or "?"
    if base.startswith("(") and base.endswith(")") and base.count("(") == 1:
        base = base[1:-1]
    pred = None
    for t in lin.get("transform") or []:
        if t.startswith("["):
            pred = t[1:-1]
        elif "·" in t:
            continue                                  # unit scaling / offsets
        else:
            base = f"{t}({base})"
    return base, pred


def _clean_expr(expr: Optional[str]) -> Optional[str]:
    """Indicator aggregates in traced expressions → human rate syntax."""
    if not expr:
        return expr
    e = re.sub(r"MEAN\(\[([^\]]+)\]\([^()]*\)\)", r"COUNT(*) WHERE \1 / COUNT(*)", expr)
    e = re.sub(r"(?:SUM|COUNT)\(\[([^\]]+)\]\([^()]*\)\)", r"COUNT(*) WHERE \1", e)
    e = re.sub(r"COUNT\([^()]*\)", "COUNT(*)", e)
    e = re.sub(r"·[/*+\-][\d.e+]+\(([^()]*)\)", r"\1", e)       # unit scalings
    e = e.replace("'", "")
    if e.startswith("(") and e.endswith(")"):
        e = e[1:-1]
    return e


def render(lin: Optional[dict]) -> Optional[str]:
    if not lin:
        return None
    kind, agg = lin.get("kind"), lin.get("agg")
    if kind == "literal":
        return None
    if kind == "model":
        cols = lin.get("columns") or []
        if len(cols) >= 2:
            return f"SLOPE({cols[0]} ~ {', '.join(cols[1:])})"
        return cols[0] if cols else None
    if kind == "test":
        cols = lin.get("columns") or []
        return f"MEDIAN({cols[0]})" if len(cols) == 1 else (", ".join(cols) or None)
    if lin.get("inner") and agg == "PERCENTILE":
        return render(lin["inner"])
    if kind == "expr":
        return _clean_expr((lin.get("detail") or {}).get("expr"))
    base, pred = _base(lin)
    if base == "?" and not pred:
        return None
    if agg is None:
        return base
    if pred and agg == "MEAN":
        return f"COUNT(*) WHERE {pred} / COUNT(*)"
    if pred and agg in ("SUM", "COUNT"):
        return f"COUNT(*) WHERE {pred.replace(chr(39), '')}"
    if agg == "COUNT":
        return "COUNT(*)"
    if agg == "PERCENTILE" and lin.get("q") is not None:
        q = lin["q"] * (100 if lin["q"] <= 1 else 1)
        return f"PERCENTILE({base}, {q:g})"
    if agg in ("HISTOGRAM_COUNT", "BIN_EDGE"):
        return base
    return f"{agg}({base})"


# ── Fact helpers ──────────────────────────────────────────────────────────────


def _views(facts):
    return facts["views"]["views"]


def _answer_views(facts) -> list[int]:
    a = [v["index"] for v in _views(facts) if v["role"] == "A"]
    return a or [v["index"] for v in _views(facts) if v["role"] != "T"][-1:]


def _plotted(facts, views=None, roles=None):
    out = []
    seen = set()
    for p in facts["plotted"]:
        if views is not None and p["view"] not in views:
            continue
        if roles is not None and p["role"] not in roles:
            continue
        k = (p["view"], p["data"], p["field"], p["role"])
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def _lin(p) -> Optional[dict]:
    return (p.get("lineage") or {}).get("lineage")


def _texts(facts) -> list[str]:
    return [t["text"] for t in facts["views"]["texts"]]


def _tests(facts) -> list[dict]:
    return [t for t in facts["tests"] if t["kind"] == "test" and not _TEST_SKIP.search(t.get("name", ""))]


def _models(facts) -> list[dict]:
    return [t for t in facts["tests"] if t["kind"] == "model_fit"]


def _num(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ── Field rules ───────────────────────────────────────────────────────────────


def _estimate(facts) -> tuple[Optional[dict], Optional[dict]]:
    """(plotted record, lineage) of the answer view's main estimate."""
    for roles in (("estimate",), ("distribution",), ("reference-series",)):
        for p in _plotted(facts, _answer_views(facts), roles):
            lin = _lin(p)
            if lin and lin.get("kind") != "literal" and render(lin):
                return p, lin
    for p in _plotted(facts, None, ("estimate", "distribution")):
        lin = _lin(p)
        if lin and lin.get("kind") != "literal" and render(lin):
            return p, lin
    return None, None


def rule_root_and_type(facts) -> dict:
    p, lin = _estimate(facts)
    out = {"qty.root": None, "qty.type": "level", "_evidence": p}
    answer_units = []
    if lin is None:
        out["qty.root"] = None
    else:
        how = lin.get("arithmetic", "") or ""
        ops = lin.get("operands") or []
        if how.startswith(("difference", "ratio")):
            kind = "diff" if how.startswith("difference") else "ratio"
            aggs = {o.get("agg") for o in ops}
            nested = any((o.get("detail") or {}).get("expr", "").count("/") or
                         any(t.startswith("[") for t in o.get("transform") or []) and o.get("agg") == "MEAN"
                         for o in ops)
            out["qty.type"] = f"{kind}-of-ratio-contrast" if nested and kind == "diff" else f"{kind}-contrast"
            preds = [any(t.startswith("[") for t in o.get("transform") or []) for o in ops]
            if kind == "ratio" and len(ops) == 2 and any(preds):
                # SUM([p]) / COUNT → a rate
                p_txt = next(t[1:-1] for o in ops for t in o.get("transform") or [] if t.startswith("["))
                out["qty.root"] = f"COUNT(*) WHERE {p_txt} / COUNT(*)"
                out["qty.type"] = "ratio-contrast"        # part-of-whole (IR rule 10, A5)
            elif len(aggs) > 1:                     # MAX(x) / PERCENTILE(x, 75) → x
                out["qty.root"] = ", ".join(lin.get("columns") or []) or render(lin)
            else:
                out["qty.root"] = render(lin)
        else:
            out["qty.root"] = render(lin)
            if lin.get("kind") == "model":
                term = str((lin.get("detail") or {}).get("term", ""))
                dummy = re.search(r"\[T\.|C\(|_", term) and lin.get("agg") in ("params", "conf_int", "bse")
                out["qty.type"] = "diff-contrast" if dummy else "association"
            elif lin.get("agg") in ("STDDEV", "VARIANCE"):
                out["qty.type"] = "distribution"
    if out["qty.type"] == "level" and lin is not None and lin.get("agg") == "CORR":
        out["qty.type"] = "association"
    answer = [v for v in _views(facts) if v["index"] in _answer_views(facts)]
    answer_text = " ".join(v["title"] for v in answer) + " " + " ".join(
        str((u["encoding"].get(c) or {}).get("field", "")) for v in answer for u in v["units"] for c in ("x", "y"))
    ic_plotted = any((_lin(q) or {}).get("agg") in ("aic", "bic") for q in _plotted(facts, _answer_views(facts)))
    if ic_plotted or re.search(r"(?<![a-z])(bic|aic|waic)(?![a-z])", answer_text, re.I):
        out["qty.type"] = "diff-contrast"               # V2: model comparison by information criterion
        out["_rule"] = "V2"
        return out
    if not out["qty.type"].endswith("contrast") and re.search(
            r"ratio|\bvmr\b|variance[- ]to[- ]mean|dispersion index|fano", answer_text, re.I):
        out["qty.type"] = "ratio-contrast"              # V3: a ratio of two statistics
        return out
    if out["qty.type"] == "level":
        two_groups = p is not None and (p.get("lineage") or {}).get("group_keys") and \
            facts["datasets"].get(p["data"], {}).get("n_rows") == 2
        fams = [C.test_family(t["name"]) for t in _tests(facts)] + \
               [C.test_family(m["name"]) for m in _models(facts)] + \
               [C.test_family(w) for m in facts["static"]["test_mentions"] if not m["leaked"] for w in m["tests"]]
        fams = [f for f in fams if f]
        answer_units = [u for v in _views(facts) if v["index"] in _answer_views(facts) for u in v["units"]]
        strong = [f for f in fams if f in ("correlation", "independence", "k-sample")]
        field = (p or {}).get("field", "") or ""
        if two_groups or "two-sample" in fams:
            out["qty.type"] = "diff-contrast"           # two compared groups
        elif strong:
            out["qty.type"] = C.FAMILY_QTY_TYPE[strong[0]]
        elif (any(u["role"] == "distribution" for u in answer_units)
              and not any(u["role"] in ("estimate", "interval", "reference-series") for u in answer_units)) \
                or (p is not None and p["role"] == "distribution" and not answer_units):
            out["qty.type"] = "distribution"            # V4: a histogram alone; with a drawn estimate → level
        elif fams:
            out["qty.type"] = C.FAMILY_QTY_TYPE[fams[0]]
        elif re.search(r"ratio", field, re.I):
            out["qty.type"] = "ratio-contrast"
        elif re.search(r"diff|delta|gap", field, re.I):
            out["qty.type"] = "diff-contrast"
    return out


def rule_uncertainty(facts) -> dict:
    types, forms = set(), set()
    resampling = facts.get("resampling")
    for p in _plotted(facts, None, ("interval",)):
        lin = _lin(p) or {}
        kind = lin.get("kind")
        if kind == "model":
            types.add("modeled")
        elif kind == "test" and not _TEST_SKIP.search(str((lin.get("detail") or {}).get("test", ""))):
            types.add("modeled")
        else:
            types.add("derived")
        forms.add("interval")
    hist = any((_lin(p) or {}).get("agg") in ("HISTOGRAM_COUNT", "BIN_EDGE") for p in _plotted(facts))
    vega_hist = any(isinstance(e, dict) and e.get("bin") or (isinstance(e, dict) and e.get("aggregate") == "count")
                    for v in _views(facts) for u in v["units"] for e in u["encoding"].values())
    if _plotted(facts, None, ("distribution",)) or hist or vega_hist:
        types.add("derived")
        forms.add("distribution")
    for p in _plotted(facts, None, ("estimate",)):
        lin = _lin(p) or {}
        if lin.get("agg") in ("STDDEV", "VARIANCE", "SEM"):
            types.add("derived")
            forms.add("variance")
    text = " ".join(_texts(facts))
    if _P_TEXT.search(text):                     # C5: any rendered p-value
        types.add("modeled")
        forms.add("p-value")
    if _IC_TEXT.search(text) or any((_lin(p) or {}).get("agg") in ("aic", "bic")
                                    for p in _plotted(facts)):
        types.add("modeled")
        forms.add("information criterion")
    if re.search(r"posterior probability|survival", text, re.I):
        types.add("modeled")
        forms.add("probability")
    if not types:
        return {"qty.uncertainty.type": "none", "qty.uncertainty.form": "NA",
                "qty.uncertainty.propagation": "NA"}
    return {"qty.uncertainty.type": ", ".join(sorted(types)),
            "qty.uncertainty.form": ", ".join(sorted(forms)),
            "qty.uncertainty.propagation": "captured"}


_VERBAL = [
    (re.compile(r"\bexclud\w*\b.*\b0\b|not between|outside", re.I), "NOT BETWEEN"),
    (re.compile(r"\bat least\b|≥|>=", re.I), ">="),
    (re.compile(r"\bat most\b|≤|<=", re.I), "<="),
    (re.compile(r"\bdiffer\w*|≠|!=|\bnot equal", re.I), "!="),
    (re.compile(r"\b(exceed\w*|greater|higher|above|larger|more than|increase\w*)\b", re.I), ">"),
    (re.compile(r"\b(below|less than|lower|smaller|fewer|decrease\w*|under)\b", re.I), "<"),
]


def _verbal_comparator(facts) -> Optional[str]:
    texts = _texts(facts)
    ordered = [t for t in texts if re.search(r"hypothes|H1|claim|\?", t, re.I)] + texts
    for t in ordered:
        for pattern, op in _VERBAL:
            if pattern.search(t):
                return op
    return None


def _comparator_for(value: Optional[float], facts) -> Optional[str]:
    for t in facts["tests"]:
        alt = (t.get("kwargs") or {}).get("alternative")
        if alt in ("greater", "larger"):
            return ">"
        if alt in ("less", "smaller"):
            return "<"
    for text in _texts(facts):
        for m in _CMP_TEXT.finditer(text):
            if value is not None and _num(m.group(2)) is not None and abs(_num(m.group(2)) - value) < 1e-9 * max(1, abs(value)):
                op = m.group(1)
                return _CMP_CANON.get(op, op)
    return None


def rule_reference(facts) -> dict:
    refs = _plotted(facts, _answer_views(facts), ("reference",)) or _plotted(facts, None, ("reference",))
    for p in refs:
        lin = _lin(p) or {}
        if lin.get("kind") == "literal":
            vals = lin.get("values") or []
            v = vals[0] if len(vals) == 1 else None
            value = C.normalize("ref.value", v) if v is not None else ", ".join(f"{x:g}" for x in vals)
            comp = _comparator_for(v, facts) or ("NOT BETWEEN" if len(vals) == 2 else None) \
                or _verbal_comparator(facts)
            return {"comparator": comp or "NA", "ref.type": "threshold", "ref.value": value,
                    "_conf": "high" if comp else "low"}
    for pattern in (_ALPHA_TEXT, _P_CRITERION):    # an explicit alpha first, then "p < 0.01"
        for text in _texts(facts):
            m = pattern.search(text)
            if m:
                return {"comparator": "<", "ref.type": "threshold",
                        "ref.value": C.normalize("ref.value", m.group(2)), "_conf": "high"}
    for p in refs:
        r = render(_lin(p))
        if r:
            return {"comparator": _comparator_for(None, facts) or _verbal_comparator(facts) or "NA",
                    "ref.type": "computed",
                    "ref.value": r, "_conf": "low"}
    return {"comparator": "NA", "ref.type": "absent", "ref.value": THORN, "_conf": "low"}


def _parse_formula(formula: Optional[str]) -> tuple[list, list]:
    if not formula or "~" not in formula:
        return [], []
    lhs, rhs = formula.split("~", 1)
    preds = [re.sub(r"^C\((.*)\)$", r"\1", t.strip()) for t in re.split(r"[+*:]", rhs) if t.strip() and t.strip() != "1"]
    return [lhs.strip()], preds


_GENERIC_VAR = re.compile(r"^(y|x\d*|endog|exog|const|intercept)$", re.I)


def _collapse_dummies(names: list) -> list:
    """partition_standard, partition_short → partition; C(q)[T.a] → q."""
    out = []
    for n in names:
        n = re.sub(r"^C\((.*?)\)(\[.*\])?$", r"\1", str(n))
        n = re.sub(r"\[T\..*\]$", "", n)
        out.append(n)
    prefixes = {}
    for n in out:
        if "_" in n:
            prefixes.setdefault(n.split("_", 1)[0], []).append(n)
    collapsed = []
    for n in out:
        pre = n.split("_", 1)[0] if "_" in n else None
        name = pre if pre and len(prefixes.get(pre, [])) >= 2 else n
        if name not in collapsed:
            collapsed.append(name)
    return collapsed


def _model_vars(m: dict, model_events: list) -> tuple[list, list]:
    outs, preds = _parse_formula(m.get("formula"))
    ev = next((e for e in model_events if e.get("name") == m.get("name")), {})
    variables = ev.get("variables") or {}
    if outs or preds:
        def res(v):
            info = variables.get(v)
            if info and info.get("columns"):
                base = ", ".join(info["columns"])
                for t in info.get("transform") or []:
                    if not t.startswith("[") and "·" not in t:
                        base = f"{t}({base})"
                return base
            return v
        return [res(v) for v in outs], _collapse_dummies([res(v) for v in preds])
    en, ex = m.get("endog"), m.get("exog")
    outs = [en] if isinstance(en, str) else []
    preds = [x for x in (ex or []) if not _GENERIC_VAR.match(str(x))]
    arg_cols = ev.get("arg_columns") or []
    if (not outs or _GENERIC_VAR.match(outs[0])) and arg_cols and arg_cols[0]:
        outs = arg_cols[0][:1]
    if (not preds) and len(arg_cols) > 1:
        preds = [c for c in arg_cols[1] if not _GENERIC_VAR.match(str(c))]
    return [o for o in outs if not _GENERIC_VAR.match(str(o))], _collapse_dummies(preds)


def rule_models(facts) -> tuple[list, str]:
    out, names = [], set()
    for t in _tests(facts):
        name = C.test_display(t["name"])
        if name in names:
            continue
        names.add(name)
        out.append({"assumptions": [name], "outcomes": list(t.get("columns") or []),
                    "predictors": list(t.get("groups") or [])})
    for m in _models(facts):
        name = C.test_display(m["name"])
        if name in names:
            continue
        names.add(name)
        outs, preds = _model_vars(m, [e for e in facts["tests"] if e["kind"] == "model"])
        out.append({"assumptions": [name], "outcomes": outs, "predictors": preds})
    conf = "high"
    if not out:                                   # tests named only in comments / labels
        for mtn in facts["static"]["test_mentions"]:
            if mtn["leaked"]:
                continue
            for w in mtn["tests"]:
                if w in ("bootstrap", "regression", "binomial", "poisson", "permutation"):
                    continue
                name = C.test_display(w)
                if name not in names:
                    names.add(name)
                    out.append({"assumptions": [name], "outcomes": [], "predictors": []})
                    conf = "low"
    return out, conf


_PRED = re.compile(r"^\(?\s*([A-Za-z_][\w.]*)\s*(IN|BETWEEN|>=|<=|!=|=|>|<)\s*(.+?)\s*\)?$")
_FUNC_PRED = re.compile(r"^\(?\s*([A-Z_]+\(.*\))\s*\)?$")


def _pred_condition(pred: str) -> Optional[dict]:
    if not pred or "<mask>" in pred or "?" in pred:
        return None
    p = _unwrap(pred)
    fm = _FUNC_PRED.match(p)
    if fm:                                         # CONTAINS(partition, 'gpu')
        return {"attr": fm.group(1).replace("'", ""), "role": "filter", "values": "= true"}
    m = _PRED.match(p)
    if not m:
        return None
    attr, op, val = m.groups()
    val = val.strip().strip("'\"")
    if op in (">=", ">") and _num(val) is not None and _num(val) < 0 or (op == ">=" and _num(val) == 0):
        return None                                # data cleaning (non-negativity), not a condition
    values = val if op == "IN" else f"{op} {val}"
    return {"attr": attr, "role": "filter", "values": values}


def _unwrap(p: str) -> str:
    """Remove outer parentheses only when they enclose the whole predicate."""
    p = p.strip()
    while p.startswith("(") and p.endswith(")"):
        depth = 0
        for i, ch in enumerate(p):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(p) - 1:
                return p
        p = p[1:-1].strip()
    return p


def _split_and(filters: list) -> list[str]:
    out = []
    for f in filters:
        depth, cur, parts = 0, "", []
        tokens = re.split(r"(\s+AND\s+)", f)
        for t in tokens:
            if re.fullmatch(r"\s+AND\s+", t) and depth == 0:
                parts.append(cur)
                cur = ""
                continue
            depth += t.count("(") - t.count(")")
            cur += t
        parts.append(cur)
        out.extend(_unwrap(x) for x in parts if x.strip())
    return out


def rule_conditions(facts) -> list[dict]:
    p, lin = _estimate(facts)
    conds: list[dict] = []
    if lin:
        ops = lin.get("operands") or []
        base_filters = _split_and(lin.get("filters") or [])
        if len(ops) == 2:
            fa, fb = set(_split_and(ops[0].get("filters") or [])), set(_split_and(ops[1].get("filters") or []))
            shared = fa & fb
            arms = {}
            for side, fs in enumerate((fa - shared, fb - shared)):
                for f in fs:
                    c = _pred_condition(f)
                    if c:
                        arms.setdefault(c["attr"], ["", ""])[side] = c["values"]
            for attr, (va, vb) in arms.items():
                conds.append({"attr": attr, "role": "contrast-arm", "values": "{" + f"{va or 'all'}, {vb or 'all'}" + "}"})
            base_filters = sorted(shared)
            ga = dict(ops[0].get("group") or [])
            gb = dict(ops[1].get("group") or [])
            for k in set(ga) & set(gb):
                if ga[k] != gb[k] and k not in arms:
                    conds.append({"attr": k, "role": "contrast-arm", "values": f"{{{ga[k]}, {gb[k]}}}"})
        arm_attrs = {c["attr"] for c in conds}
        # union of filters across the plotted estimates / distributions of all data views
        all_filters = list(base_filters)
        for q in _plotted(facts, None, ("estimate", "distribution", "reference-series")):
            ql = _lin(q) or {}
            if ql.get("kind") in ("aggregate", "data", "expr"):
                all_filters += _split_and(ql.get("filters") or [])
        by_attr: dict = {}
        for f in dict.fromkeys(all_filters):
            c = _pred_condition(f)
            if c and c["attr"] not in arm_attrs:
                by_attr.setdefault(c["attr"], []).append(c["values"])
        sets = {a: [v for v in vals if not v[:1] in "<>=!"] for a, vals in by_attr.items()}
        for attr, vals in by_attr.items():
            vals = list(dict.fromkeys(vals))
            eq = [v for v in vals if v.startswith("= ")]
            if len(vals) == 2 and all(v[:1] in "<>=!" for v in vals) and vals[0][:1] != vals[1][:1]:
                conds.append({"attr": attr, "role": "contrast-arm", "values": "{" + ", ".join(vals) + "}"})
            elif eq and (len(eq) >= 3 or any(e[2:] in s_ for e in eq for s_ in sets.get(attr, []))):
                # one "= value" filter per group (or inside the attribute's IN-set): a grouping
                conds.append({"attr": attr, "role": "partition-key", "values": "each"})
                for v in vals:
                    if v not in eq:
                        conds.append({"attr": attr, "role": "filter", "values": v})
            else:
                for v in vals:
                    conds.append({"attr": attr, "role": "filter", "values": v})
        # unit series: aggregates of per-unit aggregates (groupby([HOST, HOUR]) then MEDIAN)
        by = []
        for src in [lin] + list(lin.get("operands") or []):
            inner = src.get("inner") or {}
            by = by or (inner.get("detail") or {}).get("by") or []
        if by and lin.get("agg") and not lin.get("resampled"):
            for k in by:
                conds.append({"attr": k, "role": "unit-change",
                              "values": "hour" if re.search("hour", k, re.I) else "each"})
            if len(by) >= 2:
                conds.append({"attr": sorted(by), "role": "cross-product", "values": "each"})
        # category axis of the estimate with ≥ 3 groups → partition key
        keys = (p.get("lineage") or {}).get("group_keys") or []
        arm_keys = {c["attr"] for c in conds if c["role"] == "contrast-arm"}
        if keys and p is not None:
            ds = facts["datasets"].get(p["data"], {})
            has_arm = bool(arm_keys)
            for k in keys:
                if k in arm_keys:
                    continue
                if has_arm:                            # groups beside a contrast: strata
                    conds.append({"attr": k, "role": "stratification-key", "values": "each"})
                elif ds.get("n_rows", 0) >= 3:
                    conds.append({"attr": k, "role": "partition-key", "values": "each"})
    # V9: colored / faceted categories in any data view are partition keys
    derived_flag = re.compile(r"signif|support|verdict|reject|excl|ci_|p_?val|hypothes|differs", re.I)
    have = {c["attr"] for c in conds if isinstance(c["attr"], str)}
    for v in _views(facts):
        if v["role"] == "T":
            continue
        fields = list(v.get("facet") or [])
        for u in v["units"]:
            for ch in ("color", "row", "column", "facet", "shape"):
                e = u["encoding"].get(ch)
                if isinstance(e, dict) and e.get("field") and e.get("type") in ("nominal", "ordinal", None):
                    fields.append((e["field"], u.get("data")))
        for item in fields:
            fname, data = item if isinstance(item, tuple) else (item, None)
            if derived_flag.search(str(fname)):
                continue
            rec = (facts["datasets"].get(data, {}).get("columns", {}) if data else {}).get(fname) or {}
            lin = rec.get("lineage") or {}
            src = lin.get("columns") or []
            # only dataset categories: legend columns made up by the script (Group, side,
            # Model, is_target, ...) are labels, not partitions
            if lin.get("kind") != "data" or lin.get("agg") or len(src) != 1 or lin.get("transform"):
                continue
            attr = src[0]
            if attr not in have:
                have.add(attr)
                conds.append({"attr": attr, "role": "partition-key", "values": "each"})
    uniq, seen = [], set()
    for c in conds:
        c["ordered"] = False if isinstance(c["attr"], list) else C.condition_ordered(c["attr"], c["role"], c["values"])
        key = repr(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


def rule_partition(facts, conds: list[dict]) -> str:
    names = [C.test_key(t["name"]) for t in _tests(facts)] + [C.test_key(m["name"]) for m in _models(facts)]
    fams = [C.test_family(n) for n in names]
    if any(f in ("k-sample", "independence") for f in fams) or any("anova" in n for n in names):
        return "omnibus"
    two = [f for f in fams if f == "two-sample"]
    if len(two) >= 2:
        return "pairwise"
    p, lin = _estimate(facts)
    if lin and (lin.get("arithmetic") or "").startswith("difference"):
        ds = facts["datasets"].get(p["data"], {}) if p else {}
        if ds.get("n_rows", 0) >= 3:
            return "pairwise"
    if any(v.get("facet") for v in _views(facts)) and len(_tests(facts)) >= 2:
        return "stratified"
    if any(c["role"] == "partition-key" for c in conds):
        return "omnibus"
    return "single"


def extract_vis(facts: dict) -> tuple[dict, dict]:
    """Return (fields, provenance) for one visualization's facts."""
    f, prov = {}, {}
    if not facts or not facts.get("views", {}).get("views"):
        return {}, {"_all": {"confidence": "low", "notes": "no views (render failed, no spec)"}}
    rt = rule_root_and_type(facts)
    f["qty.root"], f["qty.type"] = rt["qty.root"], rt["qty.type"]
    prov["qty.root"] = {"confidence": "high" if f["qty.root"] and "?" not in f["qty.root"] else "low",
                        "evidence": (rt["_evidence"] or {}).get("field")}
    prov["qty.type"] = {"confidence": "high"}
    f.update(rule_uncertainty(facts))
    ref = rule_reference(facts)
    conf = ref.pop("_conf")
    f.update(ref)
    for k in ("comparator", "ref.type", "ref.value"):
        prov[k] = {"confidence": conf}
    f["qty.model"], mconf = rule_models(facts)
    prov["qty.model"] = {"confidence": mconf}
    f["conditions"] = rule_conditions(facts)
    f["event.partition"] = rule_partition(facts, f["conditions"])
    f.update(C.canonical_fields(f))       # emit the standardized vocabulary (rules above use working names)
    for k in f:
        prov.setdefault(k, {"confidence": "high"})
        prov[k]["method"] = "rule"
        prov[k]["source"] = "rendered+code"
    if facts.get("render_failed"):
        for k in prov:
            prov[k]["confidence"] = "low"
    return f, prov
