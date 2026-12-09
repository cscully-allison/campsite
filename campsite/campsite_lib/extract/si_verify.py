"""Forward verification: does a chart realise the reference SI?

Instead of extracting an SI from the chart and string-comparing it to the reference
(an inverse problem: one chart is consistent with many hypotheses), this module
checks the forward direction *extensionally*:

  1. execute the reference ``qty.root`` under its conditions on the dataset
     (``si_exec``), giving the numbers the reference quantity takes per cell;
  2. look for those numbers in what the chart actually plots (the Vega-Lite spec's
     data, in-spec aggregates, reference-line datums, numbers in titles / text);
  3. re-run under relaxed analysis sets (drop a filter, pool the groups, use the
     chart's own traced filters / group keys) to tell *which* part differs.

Per field the verdict is ``pass`` / ``fail`` / ``abstain`` with the evidence (matched
cells). Nothing is fit to the human codes; abstentions are reported as coverage.

Usage::

    python -m campsite.campsite_lib.extract.si_verify results/run_20260825_combined --split dev
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import polars as pl

from .ground_truth import REPRESENTATIONS, dataset_columns, hypothesis_ids, load_ground_truth, load_split
from .si_exec import Compiler, Condition, ExecResult, RefQuery, Unsupported, build_query, execute, scan
from .values import Text, parse_expr

VERIFIED_FIELDS = ("qty.root", "conditions")
REFERENCE_OF = {"vis_c1": "ir", "vis_c2": "nl"}
SCALES = (1.0, 100.0, 0.01, 60.0, 1 / 60, 3600.0, 1 / 3600, 86400.0, 1 / 86400, 1000.0, 1e-3)
REL_TOL = 1e-6
ALPHA = 0.05                    # target-decoy significance level for a set of matches
DECOY_OFFSETS = tuple(sgn * k / 100 for k in range(1, 21) for sgn in (1, -1))   # ±1%..±20%
P_FLOOR = 1e-3                  # chance-hit probability floor


# ── Plotted numbers ───────────────────────────────────────────────────────────


def _decimals(x: float) -> int:
    s = repr(float(x))
    if "e" in s:
        return 99
    frac = s.split(".")[1].rstrip("0") if "." in s else ""
    return len(frac)


@dataclass
class PlottedIndex:
    exact: np.ndarray                                     # sorted, every plotted number
    summary: list[tuple[float, float, str]]               # (value, half-width, source), rounded numbers allowed
    sources: dict = field(default_factory=dict)           # value → source label (for evidence)

    def match(self, target: float) -> Optional[str]:
        hit = self.locate(target)
        return hit[0] if hit else None

    def locate(self, target: float, rounded: bool = True) -> Optional[tuple[str, float, bool]]:
        """(source, matcher window in target units, rounded?) of the first plotted number
        equal to ``target`` under one of ``SCALES``; exact matches are preferred."""
        if not math.isfinite(target) or target == 0:
            return None
        for s in SCALES:
            t = target * s
            tol = REL_TOL * max(abs(t), 1e-12)
            i = np.searchsorted(self.exact, t - tol)
            if i < len(self.exact) and abs(self.exact[i] - t) <= tol:
                return (f"{self.sources.get(float(self.exact[i]), 'data')}{'' if s == 1 else f' (x{s:g})'}",
                        2 * tol / s, False)
        if rounded:
            for s in SCALES:
                t = target * s
                for v, hw, src in self.summary:
                    if abs(v - t) <= hw + 1e-12:
                        return f"{src} ~{v:g}{'' if s == 1 else f' (x{s:g})'}", 2 * hw / s, True
        return None


def _walk(x, fn, key=None):
    fn(x, key)
    if isinstance(x, dict):
        for k, v in x.items():
            _walk(v, fn, k)
    elif isinstance(x, list):
        for v in x:
            _walk(v, fn, key)


_NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")


def _spec_tables(spec: dict) -> dict[str, list[dict]]:
    tables = {k: v for k, v in (spec.get("datasets") or {}).items() if isinstance(v, list)}
    n = 0

    def inline(x, key):
        nonlocal n
        if isinstance(x, dict) and key == "data" and isinstance(x.get("values"), list):
            tables[f"inline{n}"] = x["values"]
            n += 1
    _walk(spec, inline)
    return tables


def _has_spec_aggregate(spec: dict) -> bool:
    found = []
    _walk(spec, lambda x, k: found.append(1) if isinstance(x, dict) and isinstance(x.get("aggregate"), str) else None)
    return bool(found)


def plotted_index(spec: dict) -> PlottedIndex:
    exact: list[float] = []
    summary: list[tuple[float, float, str]] = []
    sources: dict = {}

    def add(v: Any, src: str, rounded_ok: bool, text: Optional[str] = None):
        """Full-precision numbers (data, datums) go to the exact pool; displayed text
        numbers, which are rounded, only to the rounded pool. Zero identifies nothing."""
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v == 0:
            return
        v = float(v)
        if not rounded_ok:
            exact.append(v)
            sources.setdefault(v, src)
        else:
            d = len(text.split(".")[1]) if text and "." in text and "e" not in text.lower() else \
                0 if text else _decimals(v)
            if d <= 3 and abs(v) * 10 ** d >= 10:          # at least two significant digits
                summary.append((v, 0.5 * 10 ** -d, src))

    tables = _spec_tables(spec)
    for name, rows in tables.items():
        for r in rows[:5000] if len(rows) > 5000 else rows:
            if isinstance(r, dict):
                for k, v in r.items():
                    if isinstance(v, str):                 # labels / text-mark strings: displayed, rounded
                        for m in _NUM_RE.findall(v):
                            add(float(m), f"{name[:16]}.{k} (text)", True, m)
        for r in rows:
            if isinstance(r, dict):
                for k, v in r.items():
                    add(v, f"{name[:16]}.{k}", False)

    def constants(x, key):                     # datum / value constants (reference rules), titles, text
        if key in ("datum", "value") and isinstance(x, (int, float)):
            add(x, f"{key}", False)
        if key in ("title", "text", "subtitle") and isinstance(x, str):
            for m in _NUM_RE.findall(x):
                add(float(m), "text", True, m)
        if key in ("title", "text", "subtitle") and isinstance(x, list):
            for s in x:
                if isinstance(s, str):
                    for m in _NUM_RE.findall(s):
                        add(float(m), "text", True, m)
    _walk({k: v for k, v in spec.items() if k != "datasets"}, constants)

    if _has_spec_aggregate(spec):              # encodings aggregate raw rows in the chart
        import pandas as pd
        for name, rows in tables.items():
            if not rows or not isinstance(rows[0], dict):
                continue
            df = pd.DataFrame(rows)
            num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
            nom = [c for c in df.columns if c not in num and df[c].nunique() <= 100]
            for keys in [[]] + [[c] for c in nom]:
                g = df.groupby(keys) if keys else None
                if g is None:
                    add(float(len(df)), f"{name[:16]}.count()", False)
                else:
                    for v in g.size().tolist():
                        add(float(v), f"{name[:16]}.count() by {keys[0]}", False)
                for c in num:
                    for agg in ("median", "mean", "sum", "min", "max"):
                        vals = [getattr(df[c], agg)()] if g is None else getattr(g[c], agg)().tolist()
                        for v in vals:
                            add(v, f"{name[:16]}.{agg}({c}){' by ' + keys[0] if keys else ''}", False)

    arr = np.array(sorted(exact), dtype=float)
    return PlottedIndex(arr, summary, sources)


def read_spec(art: Path) -> dict:
    best: dict = {}
    for n in ("vega_lite.json", "vega_lite_baked.json"):
        p = art / n
        if p.exists():
            try:
                s = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(s, dict) and _spec_tables(s):
                return s
            best = best or (s if isinstance(s, dict) else {})
    return best


# ── Matching a query against the chart ────────────────────────────────────────


@dataclass
class Match:
    config: str
    status: str                     # full | partial | none | unexecutable | distribution
    coverage: float = 0.0
    hits: int = 0
    cells: int = 0
    evidence: list = field(default_factory=list)
    reason: str = ""


def _resolution(v: float) -> float:
    """Decimal resolution of a value (146.0 → 1, 32.5 → 0.1, 199.5675 → 1e-4)."""
    d = _decimals(v)
    if d > 8:
        return max(abs(v), 1.0) * 1e-9
    return 10.0 ** -d


def decoys(v: float) -> list[float]:
    """Decoys for v: v·(1 ± 1..20%), snapped onto v's own decimal lattice (so integer
    medians get integer decoys) and kept distinct from v."""
    r = _resolution(v)
    out = []
    for d in DECOY_OFFSETS:
        x = round(v * (1 + d) / r) * r
        if abs(x - v) < r / 2:
            x = v + math.copysign(r, d)
        out.append(x)
    return out


def chance_probability(v: float, index: PlottedIndex) -> float:
    """Target-decoy estimate of the probability that ``v`` hits a plotted number by
    chance: the hit rate of its decoys under the same matcher (exact data, rounded
    text, every scale). It measures how densely the plotted numbers occupy the value
    lattice around v at v's own precision."""
    ds = decoys(v)
    return max(sum(index.locate(x) is not None for x in ds) / len(ds), P_FLOOR)


def _binom_tail(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if p >= 1.0:
        return 1.0
    from math import comb, log, exp
    total = 0.0
    for i in range(k, n + 1):
        total += exp(log(comb(n, i)) + i * log(p) + (n - i) * log(1 - p))
    return min(total, 1.0)


def _significant(values: list[float], index: PlottedIndex) -> tuple[int, int, float, list]:
    """(hits, n, tail probability, [(value, source)]) for a set of reference values.

    The tail is P(X >= hits) for X ~ Binomial(n, p̄), p̄ the mean decoy hit rate: the
    chance of seeing this many matches if the chart were unrelated to the reference."""
    values = [v for v in values if v != 0 and math.isfinite(v)]
    found = [(v, index.locate(v)) for v in values]
    hit_vals = [(v, h[0]) for v, h in found if h]
    if not hit_vals:
        return 0, len(values), 1.0, []
    sample = values[:: max(1, len(values) // 200)]
    p = sum(chance_probability(v, index) for v in sample) / len(sample)
    return len(hit_vals), len(values), _binom_tail(len(hit_vals), len(values), p), hit_vals


def match_result(res: ExecResult, index: PlottedIndex, config: str) -> Match:
    if res.status != "ok":
        return Match(config, res.status, reason=res.reason)
    best = Match(config, "none")
    rank = {"full": 2, "partial": 1, "none": 0}
    by_agg = defaultdict(list)
    for c in res.cells:
        by_agg[c.agg].append(c)
    for agg, cells in by_agg.items():
        primary = [c for c in cells if not c.derived]
        derived = [c for c in cells if c.derived]
        hits, n, tail, hit_vals = _significant([c.value for c in primary], index)
        d_hits, d_n, d_tail, d_vals = _significant([c.value for c in derived], index) if derived else (0, 0, 1.0, [])
        cov = hits / n if n else 0.0
        sig = tail < ALPHA
        d_sig = d_tail < ALPHA and d_hits > 0
        status = "full" if (sig and cov >= 0.5) or d_sig else "partial" if sig else "none"
        evidence = [{"agg": agg, "value": v, "in": s} for v, s in hit_vals[:4]]
        if d_vals:
            evidence += [{"contrast": agg, "value": v, "in": s} for v, s in d_vals[:2]]
        m = Match(config, status, cov, hits, n, evidence,
                  reason=f"p_chance={tail:.2g}" + (f", contrasts {d_hits}/{d_n} p={d_tail:.2g}" if derived else ""))
        if rank[status] > rank[best.status] or (status == best.status and cov >= best.coverage):
            best = m
    return best


# ── Chart-side conditions (from the trace) ────────────────────────────────────


def chart_conditions(facts: dict, comp: Compiler) -> tuple[list[Condition], list[Condition]]:
    """Filters and group keys the traced script applied to the plotted estimates."""
    filters, groups, seen = [], [], set()
    for p in facts.get("plotted") or []:
        rec = (p.get("lineage") or {})
        lin = rec.get("lineage") or {}
        for text in lin.get("filters") or []:
            if text in seen:
                continue
            seen.add(text)
            node = parse_expr(text, comp.cols)
            if isinstance(node, Text):
                continue
            try:
                filters.append(Condition(raw={"values": text}, role="filter", attr="chart", kind="filter",
                                         pred=comp.predicate(node)))
            except (Unsupported, pl.exceptions.PolarsError, KeyError):
                continue
        for k in rec.get("group_keys") or []:
            snapped = comp.cols.snap(str(k))
            if snapped in comp.schema and ("g", snapped) not in seen:
                seen.add(("g", snapped))
                groups.append(Condition(raw={"values": "each"}, role="partition-key", attr=snapped,
                                        kind="group", group=snapped))
    return filters, groups


# ── Distribution roots: lineage check ─────────────────────────────────────────


def _distribution_match(q: RefQuery, facts: dict) -> Match:
    node = parse_expr(q.raw_column)
    cols, funcs = set(), set()

    def walk(n):
        from .values import BinOp, Func, Name
        if isinstance(n, Name):
            cols.add(n.name.lower())
        elif isinstance(n, Func):
            funcs.add(n.name.upper())
            for a in n.args:
                walk(a)
        elif isinstance(n, BinOp):
            walk(n.lhs), walk(n.rhs)
    walk(node)
    for p in facts.get("plotted") or []:
        lin = ((p.get("lineage") or {}).get("lineage") or {})
        pcols = {str(c).lower() for c in lin.get("columns") or []}
        ptrans = {str(t).upper().split("(")[0] for t in lin.get("transform") or []}
        if cols and cols <= pcols and funcs <= ptrans:
            return Match("lineage", "full", 1.0, 1, 1,
                         [{"plotted": p.get("field"), "lineage": lin.get("describe")}])
    return Match("lineage", "none", reason=f"no plotted field derives from {q.raw_column}")


# ── Verification of one artifact ──────────────────────────────────────────────


@dataclass
class Verdict:
    field_id: str
    verdict: str                    # pass | fail | abstain
    why: str


def verify(ref: dict, facts: dict, spec: dict, lf: pl.LazyFrame, schema: dict) -> dict:
    """Return ``{"verdicts": {field: Verdict}, "matches": [...], "query": str}``."""
    out: dict = {"matches": [], "query": None, "verdicts": {}}
    try:
        q = build_query(ref.get("qty.root"), ref.get("conditions"), schema)
    except Unsupported as e:
        for f in VERIFIED_FIELDS:
            out["verdicts"][f] = Verdict(f, "abstain", f"reference not executable: {e}")
        return out
    out["query"] = q.describe()
    out["unsupported"] = [f"{c.describe()} ({c.reason})" for c in q.unsupported]

    if q.raw_column is not None:
        m = _distribution_match(q, facts)
        out["matches"].append(m)
        out["verdicts"]["qty.root"] = Verdict("qty.root", "pass" if m.status == "full" else "fail",
                                              f"lineage: {m.evidence or m.reason}")
        out["verdicts"]["conditions"] = Verdict("conditions", "abstain", "distribution root: no numbers to match")
        return out

    index = plotted_index(spec)
    comp = Compiler(schema)
    c_filters, c_groups = chart_conditions(facts, comp)

    configs: list[tuple[str, dict]] = [("reference", {})]
    for i, f in enumerate(q.filters):
        configs.append((f"drop filter {f.describe()}", {"filters": [g for j, g in enumerate(q.filters) if j != i]}))
    if len(q.filters) > 1:
        configs.append(("drop all filters", {"filters": []}))
    if q.groups:
        configs.append(("pool groups", {"groups": []}))
    if q.arms:
        configs.append(("pool arms", {"use_arms": False}))
    if c_filters:
        configs.append(("reference + chart filters", {"filters": q.filters + c_filters}))
    if c_groups:
        configs.append(("reference + chart groups", {"groups": q.groups + c_groups}))
    if c_filters or c_groups:
        configs.append(("chart analysis set", {"filters": c_filters, "groups": c_groups, "use_arms": False}))

    matches = []
    for label, kw in configs:
        res = execute(q, lf, **kw)
        m = match_result(res, index, label)
        matches.append(m)
        if label == "reference" and m.status == "full":
            break
    out["matches"] = matches
    ref_m = matches[0]

    # Broader analysis set: the chart also plots the quantity on rows a reference filter excludes.
    broader = []
    if ref_m.status == "full":
        for i, f in enumerate(q.filters):
            comp_f = Condition(raw=f.raw, role="filter", attr=f.attr, kind="filter", pred=~f.pred)
            m = match_result(execute(q, lf, filters=[g if j != i else comp_f for j, g in enumerate(q.filters)]),
                             index, f"complement of {f.describe()}")
            matches.append(m)
            if m.status in ("full", "partial"):
                broader.append(m)

    if ref_m.status in ("unexecutable",):
        for f in VERIFIED_FIELDS:
            out["verdicts"][f] = Verdict(f, "abstain", f"reference not executable: {ref_m.reason}")
        return out

    relaxed = [m for m in matches[1:] if m.status in ("full", "partial")]
    unsupported = bool(q.unsupported)
    if ref_m.status == "full":
        out["verdicts"]["qty.root"] = Verdict("qty.root", "pass", f"reference values plotted ({ref_m.hits}/{ref_m.cells})")
        if broader:
            out["verdicts"]["conditions"] = Verdict(
                "conditions", "fail", f"chart also plots rows the reference excludes ('{broader[0].config}')")
        elif unsupported:
            out["verdicts"]["conditions"] = Verdict(
                "conditions", "abstain", "reference realised, but some conditions were not executed")
        else:
            out["verdicts"]["conditions"] = Verdict(
                "conditions", "pass", "reference analysis set reproduces the plotted values")
    elif ref_m.status == "partial" or relaxed:
        best = ref_m if ref_m.status == "partial" else max(relaxed, key=lambda m: (m.status == "full", m.coverage))
        out["verdicts"]["qty.root"] = Verdict("qty.root", "pass", f"plotted under '{best.config}' ({best.hits}/{best.cells})")
        out["verdicts"]["conditions"] = (
            Verdict("conditions", "abstain", f"matched under '{best.config}', but some conditions were not executed")
            if unsupported else
            Verdict("conditions", "fail", f"values only match under '{best.config}'"))
    elif unsupported:
        out["verdicts"]["qty.root"] = Verdict(
            "qty.root", "abstain", "no match, but unexecuted conditions may explain it: "
            + "; ".join(out["unsupported"]))
        out["verdicts"]["conditions"] = Verdict("conditions", "abstain", "root not realised; conditions undetermined")
    else:
        out["verdicts"]["qty.root"] = Verdict("qty.root", "fail", "reference values not plotted under any analysis set tried")
        out["verdicts"]["conditions"] = Verdict("conditions", "abstain", "root not realised; conditions undetermined")
    return out


# ── Evaluation against the human codes ────────────────────────────────────────


def _label(field_id: str, ref_val: Any, vis_val: Any, columns: list[str]) -> Optional[bool]:
    from .evaluate import codebook_equal
    if ref_val is None or vis_val is None:
        return None
    return codebook_equal(field_id, vis_val, ref_val, columns)


def _baseline(extractor: str, run_dir: Path, hyp: str, rep: str, gt_rep: dict) -> dict:
    from .evaluate import EXTRACTORS
    try:
        return EXTRACTORS[extractor](run_dir, hyp, rep, gt_rep)
    except Exception:
        return {}


def evaluate_run(run_dir: Path, hyp_ids: list[str], baselines=("v2", "v2llm")) -> dict:
    gt = load_ground_truth(run_dir)
    columns = dataset_columns(run_dir)
    meta = {r["hypothesis_id"]: r for r in json.loads((run_dir / "hypotheses.json").read_text())}
    rows = []
    frames: dict = {}
    for hyp in hyp_ids:
        ds = meta[hyp]["data"]
        if ds not in frames:
            lf = scan(ds)
            frames[ds] = (lf, dict(lf.collect_schema()))
        lf, schema = frames[ds]
        for rep, ref_rep in REFERENCE_OF.items():
            art = run_dir / REPRESENTATIONS[rep][3] / hyp
            fp = art / "vis_facts.json"
            if not fp.exists():
                continue
            facts = json.loads(fp.read_text(encoding="utf-8"))
            ref = {f: gt[hyp][ref_rep][f].value for f in ("qty.root", "conditions")}
            t0 = time.time()
            res = verify(ref, facts, read_spec(art), lf, schema)
            secs = time.time() - t0
            base = {b: _baseline(b, run_dir, hyp, rep, gt[hyp][rep]) for b in baselines}
            for f in VERIFIED_FIELDS:
                e_ref, e_vis = gt[hyp][ref_rep][f], gt[hyp][rep][f]
                if not (e_ref.verified and e_vis.verified):
                    continue
                label = _label(f, e_ref.value, e_vis.value, columns[hyp])
                if label is None:
                    continue
                v = res["verdicts"][f]
                rows.append({
                    "hypothesis_id": hyp, "rep": rep, "field_id": f, "label": label,
                    "verdict": v.verdict, "why": v.why, "query": res.get("query"),
                    "unsupported": res.get("unsupported", []),
                    "reference": e_ref.value, "vis_gt": e_vis.value,
                    "baselines": {b: _label(f, e_ref.value, base[b].get(f), columns[hyp]) for b in baselines},
                    "matches": [m.__dict__ for m in res["matches"]],
                    "seconds": round(secs, 2),
                })
    return {"rows": rows, "summary": summarize(rows, baselines)}


def summarize(rows: list[dict], baselines=("v2", "v2llm")) -> dict:
    out = {}
    for key in [*((f,) for f in VERIFIED_FIELDS), ("all",)]:
        sel = [r for r in rows if key == ("all",) or r["field_id"] == key[0]]
        cov = [r for r in sel if r["verdict"] != "abstain"]
        correct = sum((r["verdict"] == "pass") == r["label"] for r in cov)
        conf = Counter((r["label"], r["verdict"]) for r in sel)
        s = {
            "n": len(sel),
            "covered": len(cov),
            "verify_correct_on_covered": correct,
            "confusion (label, verdict)": {f"{l}/{v}": n for (l, v), n in sorted(conf.items(), key=str)},
        }
        for b in baselines:
            s[f"{b}_correct_all"] = sum(r["baselines"][b] == r["label"] for r in sel)
            s[f"{b}_correct_on_covered"] = sum(r["baselines"][b] == r["label"] for r in cov)
        out[key[0]] = s
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--hyp", nargs="*", help="only these hypotheses")
    ap.add_argument("--show", action="store_true", help="print every row")
    args = ap.parse_args(argv)
    hyp_ids = args.hyp or (hypothesis_ids(args.run_dir) if args.split == "all" else load_split()[args.split])
    report = evaluate_run(args.run_dir, hyp_ids)
    out = args.run_dir / "eval" / f"verify_{args.split if not args.hyp else 'adhoc'}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    if args.show:
        for r in report["rows"]:
            ok = "  " if r["verdict"] == "abstain" else ("OK" if (r["verdict"] == "pass") == r["label"] else "XX")
            print(f"{ok} {r['hypothesis_id']} {r['rep']:6} {r['field_id']:10} label={str(r['label']):5} "
                  f"verify={r['verdict']:7} v2={r['baselines']['v2']!s:5} | {r['why']}")
    print(json.dumps(report["summary"], indent=1))
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
