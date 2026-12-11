"""VIS facts: view tree + runtime trace + static facts, linked by value provenance.

``build_vis_facts`` re-executes a visualization script on its dataset, then links
every plotted column to the computation that produced it:

  1. lineage carried by the plotted DataFrame itself (columns taken straight from the
     data, or produced by a groupby aggregation), else
  2. **value-provenance matching**: each plotted number is matched to traced aggregate,
     test or model outputs with the same value (relative tolerance 1e-9), preferring
     records whose group key matches the row's categorical values. The column's
     lineage is the pattern most rows agree on.

The executed spec is used for views and datasets, so spec values and traced values
come from the same run. Scripts that fail are recorded as ``render_failed``; their
on-disk spec (if any) still yields views.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from .vis_static import static_facts
from .vis_trace import Lin, Trace, run_traced
from .vis_views import build_view_tree

DEFAULT_SAMPLE = {"GPU Node": 5_000_000}   # rows; others run on full data
REL_TOL = 1e-9


def _strip_group(lin: Lin) -> Lin:
    return replace(lin, group=(), inner=_strip_group(lin.inner) if lin.inner else None)


def _vkey(x: float) -> float:
    return float(f"{x:.12g}")


class _ValueIndex:
    """value (12 significant digits) -> {pattern: (representative lineage, line, {group keys})}."""

    MAX_GROUPS = 5000

    def __init__(self, values: list):
        self.index: dict = {}
        for v, lin, line in values:
            pats = self.index.setdefault(_vkey(v), {})
            pat = _strip_group(lin).describe()
            entry = pats.get(pat)
            if entry is None:
                entry = pats[pat] = (lin, line, set())
            if len(entry[2]) < self.MAX_GROUPS:
                entry[2].add(tuple(str(gv) for _, gv in lin.group))

        # distinct values per family (same aggregate, columns and transform; filters and
        # groups may differ), for differences / ratios such as med_high - med_low
        self.by_pattern: dict = {}
        for v, pats in self.index.items():
            for pat, entry in pats.items():
                lin = entry[0]
                fam = (lin.agg, lin.columns, lin.transform, lin.inner.agg if lin.inner else None, lin.kind,
                       lin.resampled)
                self.by_pattern.setdefault(fam, (lin, entry[1], set()))[2].add(v)
                if lin.kind == "aggregate" and not lin.resampled:   # MAX(x) / PERCENTILE(x, 75)
                    self.by_pattern.setdefault(("*", lin.columns, lin.transform, None, "aggregate", False),
                                               (lin, entry[1], set()))[2].add(v)

    def find(self, x: float) -> dict:
        return self.index.get(_vkey(x), {})

    def find_derived(self, x: float, literals: frozenset = frozenset()) -> Optional[tuple]:
        """(lineage, line, how) for x = scale·v, v ± literal, v · literal, or x = v1 ∘ v2.

        For x = v1 ∘ v2 the operands' lineages are left in ``self.last_operands``."""
        self.last_operands = []
        for s in SCALES:
            for raw, how in ((x * s, f"/{s:g}"), (x / s, f"*{s:g}")):
                c = self.find(raw)
                if c:
                    pat, (lin, line, _) = next(iter(c.items()))
                    return lin, line, how
        for lit in literals:                        # base_rate + 0.02, max_count * 1.05
            if lit in (0.0, 1.0, -1.0):
                continue
            for raw, how in ((x - lit, f"+{lit:g}"), (x + lit, f"-{lit:g}"), (x / lit, f"*{lit:g}")):
                c = self.find(raw)
                if c:
                    pat, (lin, line, _) = next(iter(c.items()))
                    return lin, line, how
        hits = []
        for fam, (lin, line, vals) in self.by_pattern.items():
            if len(vals) > 400 or lin.kind != "aggregate":
                continue                       # differences / ratios of data aggregates only
            for xs, sdesc in ((x, ""), *((x * s, f" /{s:g}") for s in SCALES), *((x / s, f" *{s:g}") for s in SCALES)):
                if not xs:
                    continue
                for v in vals:
                    other = {"difference": _vkey(v - xs), "sum": _vkey(xs - v), "ratio": _vkey(v / xs) if xs else None}
                    for cond, how in ((_vkey(v - xs) in vals and _vkey(v - xs) != v, "difference"),
                                      (lin.agg != "COUNT" and _vkey(xs - v) in vals and _vkey(xs - v) != v
                                       and xs - v > 0, "sum"),
                                      (v != 0 and _vkey(v / xs) in vals and _vkey(v / xs) != v, "ratio")):
                        if cond:
                            # prefer non-count aggregates and specific (small) families
                            prio = (lin.agg == "COUNT" and how != "ratio", fam[0] == "*", len(vals))
                            hits.append((prio, lin, line, how + sdesc, (v, other[how])))
                            break
        if hits:
            _, lin, line, how, (va, vb) = min(hits, key=lambda h: h[0])
            ops = []
            for val in (va, vb):                     # the two operands' own lineages (filters, groups)
                pats = self.find(val)
                if pats:
                    ops.append(next(iter(pats.values()))[0])
            self.last_operands = ops
            return lin, line, how
        return None


MAX_MATCH_ROWS = 500
SCALES = (60.0, 3600.0, 86400.0, 100.0, 1000.0, 1e6)


def _match_column(rows: list[dict], col: str, index: _ValueIndex,
                  literals: frozenset = frozenset()) -> Optional[dict]:
    patterns: Counter = Counter()
    examples: dict = {}
    variants: dict = {}
    numeric = 0
    step = max(1, len(rows) // MAX_MATCH_ROWS)
    for r in rows[::step]:
        v = r.get(col)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        numeric += 1
        cands = index.find(float(v))
        if not cands:
            continue
        row_vals = {str(x) for k, x in r.items() if k != col and not isinstance(x, float)}

        def score(item):
            pat, (lin, line, groups) = item
            best_g = max((sum(1 for g in grp if g in row_vals) - (len(grp) - sum(1 for g in grp if g in row_vals))
                          for grp in groups), default=0)
            return (best_g, lin.kind == "aggregate")

        pat, (lin, line, groups) = max(cands.items(), key=score)
        patterns[pat] += 1
        examples.setdefault(pat, (lin, line))
        variants.setdefault(pat, set())
        if len(variants[pat]) < 12:
            best = max(groups, key=lambda g: sum(1 for x in g if x in row_vals), default=())
            variants[pat].add(tuple(x for x in best if x in row_vals))
    if not numeric:
        return None
    if not patterns:
        derived = Counter()
        ex = {}
        for r in rows[::step][:60]:
            v = r.get(col)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                hit = index.find_derived(float(v), literals)
                if hit:
                    key = (_strip_group(hit[0]).describe(), hit[2])
                    derived[key] += 1
                    ex.setdefault(key, (*hit, list(index.last_operands)))
        if not derived:
            return None
        key, n = derived.most_common(1)[0]
        lin, line, how, operands = ex[key]
        d = _strip_group(lin).to_dict()
        d["arithmetic"] = how
        if operands:
            d["operands"] = [o.to_dict() for o in operands]
        return {"lineage": d, "coverage": round(n / min(numeric, 60), 3), "line": line,
                "group_keys": sorted({k for k, _ in lin.group}), "method": "value-match-derived"}
    pat, n = patterns.most_common(1)[0]
    lin, line = examples[pat]
    return {"lineage": _strip_group(lin).to_dict(), "coverage": round(n / numeric, 3), "line": line,
            "group_keys": sorted({k for k, _ in lin.group}), "method": "value-match",
            "group_values": sorted({x for v in variants.get(pat, ()) for x in v})[:12]}


def _code_literals(code: str) -> set:
    import ast
    out = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            out.add(_vkey(float(n.value)))
            out.add(_vkey(-float(n.value)))
    return out


def _literal_column(rows: list[dict], col: str, literals: set) -> Optional[dict]:
    vals = [r.get(col) for r in rows[:200] if isinstance(r.get(col), (int, float)) and not isinstance(r.get(col), bool)]
    if vals and all(_vkey(float(v)) in literals for v in vals):
        uniq = sorted({float(v) for v in vals})
        return {"lineage": {"kind": "literal", "values": uniq[:10], "describe": f"literal {uniq[:10]}",
                            "columns": [], "agg": None}, "coverage": 1.0, "method": "literal", "line": None}
    return None


def _dataset_lineage(spec: dict, trace: Trace, literals: set = frozenset()) -> dict:
    """Per dataset: {column: lineage record}."""
    index = _ValueIndex(trace.values)
    out = {}
    for name, rows in (spec.get("datasets") or {}).items():
        if not isinstance(rows, list) or not rows:
            continue
        cols = list(rows[0].keys())
        chart = next((c for c in trace.charts if set(c["columns"]) == set(cols) and c["n_rows"] == len(rows)), None) \
            or next((c for c in trace.charts if set(cols) <= set(c["columns"])), None)
        colmap = {}
        for col in cols:
            carried = chart["column_lineage"].get(col) if chart else None
            if carried is not None and (carried.columns or carried.agg) and carried.kind not in ("derived", "expr"):
                colmap[col] = {"lineage": _strip_group(carried).to_dict(), "coverage": 1.0, "method": "carried",
                               "line": chart["line"] if chart else None}
                continue
            lit = _literal_column(rows, col, literals) if len(rows) <= 3 else None
            if lit is not None:                    # short constant tables: code literal wins
                colmap[col] = lit
                continue
            m = _match_column(rows, col, index, frozenset(literals))
            if m is not None and m["method"] == "value-match-derived":
                lit = _literal_column(rows, col, literals)
                m = lit or m
            if m is None:
                m = _literal_column(rows, col, literals)
            if m is None and carried is not None and carried.kind == "expr":
                m = {"lineage": carried.to_dict(), "coverage": 1.0, "method": "carried-expr",
                     "line": chart["line"] if chart else None}
            if m is not None:
                colmap[col] = m
            elif carried is not None and carried.kind == "derived":
                colmap[col] = {"lineage": carried.to_dict(), "coverage": 0.0, "method": "derived",
                               "line": carried.detail.get("line")}
        out[name] = {"n_rows": len(rows), "chart_line": chart["line"] if chart else None, "columns": colmap}
    return out


def _estimate_columns(tree) -> list[dict]:
    """Quantitative position fields of estimate / interval / reference / distribution units."""
    out = []
    for v in tree.views:
        for u in v.units:
            for ch in ("x", "y", "x2", "y2", "theta"):
                e = u.encoding.get(ch)
                if isinstance(e, dict) and e.get("field") and (e.get("type") == "quantitative" or ch.endswith("2")):
                    out.append({"view": v.index, "unit": u.path, "role": u.role, "channel": ch,
                                "data": u.data, "field": e["field"], "aggregate": e.get("aggregate")})
    return out


COMPUTED_PER_FAMILY = 5000
COMPUTED_TOTAL = 200_000


def computed_values(trace: Trace) -> dict:
    """Every number the script computed, grouped by lineage family (verification: the
    computed pool). Printed or logged values are computed too; whether they were *shown*
    is decided from the spec alone."""
    buckets: dict = {}                             # (Lin object, line) → values; Lins are shared
    lins: dict = {}
    for v, lin, line in trace.values:
        k = (id(lin), line)
        b = buckets.get(k)
        if b is None:
            b = buckets[k] = []
            lins[k] = lin
        b.append(v)
    fams: dict = {}
    for k, vals in buckets.items():
        d = lins[k].to_dict()
        line = k[1]
        # one family per computation site; per-group lineage (group keys / predicates) is folded in
        key = (d["kind"], str(d["agg"]), tuple(d["columns"]), tuple(d["transform"]), line)
        f = fams.get(key)
        if f is None:
            f = fams[key] = {"kind": d["kind"], "agg": d["agg"], "columns": d["columns"], "filters": d["filters"],
                             "describe": d["describe"], "line": line, "values": set(), "groups": set()}
        f["values"].update(float(x) for x in vals)
        f["groups"].add(json.dumps(d["group"], default=str))
    out, total, truncated = [], 0, False
    for key in sorted(fams, key=lambda k: (str(k[0]), k[1], str(k[2]), str(k[3]), k[4] if k[4] is not None else -1)):
        f = fams[key]
        vals = sorted(f["values"])
        if len(vals) > COMPUTED_PER_FAMILY:
            vals, truncated = vals[:: -(-len(vals) // COMPUTED_PER_FAMILY)], True
        if total + len(vals) > COMPUTED_TOTAL:
            truncated = True
            break
        total += len(vals)
        out.append({**f, "values": vals, "groups": len(f["groups"])})
    return {"families": out, "truncated": truncated}


def code_literals(code: str) -> list:
    """The script's numeric constants (with sign), sorted."""
    import ast
    out = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            out.add(float(n.value))
            out.add(-float(n.value))
    return sorted(out)


def build_vis_facts(code: str, df, ir_text: str = "", disk_spec: Optional[dict] = None,
                    timeout: int = 600, keep_spec: bool = False, keep_values: bool = False) -> dict:
    trace = run_traced(code, df, timeout=timeout)
    spec = trace.spec or disk_spec or {}
    tree = build_view_tree(spec)
    lineage = _dataset_lineage(spec, trace, _code_literals(code)) if trace.spec else {}
    plotted = _estimate_columns(tree)
    for p in plotted:
        rec = lineage.get(p["data"], {}).get("columns", {}).get(p["field"])
        p["lineage"] = rec
    out = {
        "render_failed": trace.error is not None,
        "error": trace.error,
        "seconds": trace.seconds,
        "views": tree.to_dict(),
        "datasets": lineage,
        "plotted": plotted,
        "events": trace.events[:2000],
        "tests": [e for e in trace.events if e["kind"] in ("test", "model", "model_fit")],
        "resampling": any(e["kind"] == "random" for e in trace.events),
        "static": static_facts(code, ir_text),
    }
    if keep_spec:                                  # the executed spec (verification: reproducibility check)
        out["executed_spec"] = trace.spec
    if keep_values:                                # verification: computed pool + literal lineage
        out["computed_values"] = computed_values(trace)
        out["code_literals"] = code_literals(code)
    return out


def _read_spec(art: Path) -> dict:
    for n in ("vega_lite.json", "vega_lite_baked.json"):
        p = art / n
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8"))
            if s:
                return s
    return {}


def facts_for_run(run_dir: Path, hyp_ids: Optional[list] = None, write: bool = True,
                  sample: Optional[dict] = None) -> dict:
    """Build vis_facts.json for every (hypothesis, condition) of a run."""
    from .datasets import load_dataset

    run_dir = Path(run_dir)
    sample = DEFAULT_SAMPLE if sample is None else sample
    meta = {r["hypothesis_id"]: r for r in json.loads((run_dir / "hypotheses.json").read_text())}
    hyp_ids = hyp_ids or sorted(meta)
    out = {}
    for h in hyp_ids:
        ds = meta[h]["data"]
        df = load_dataset(ds, sample.get(ds))
        ir_path = run_dir / "ir" / h / "ir.txt"
        ir_text = ir_path.read_text(encoding="utf-8") if ir_path.exists() else ""
        for cond, base in (("vis_c1", "ir"), ("vis_c2", "no_ir")):
            art = run_dir / base / h
            code_path = art / "visualization.py"
            if not code_path.exists():
                continue
            facts = build_vis_facts(code_path.read_text(encoding="utf-8"), df,
                                    ir_text=ir_text if cond == "vis_c1" else "", disk_spec=_read_spec(art))
            out[(h, cond)] = facts
            if write:
                (art / "vis_facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False, default=str),
                                                    encoding="utf-8")
    return out
