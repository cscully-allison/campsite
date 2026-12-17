"""Verify a VIS artifact against a reference SI (verification plan, phase 4).

``verify(facts, evidence, reference, lf, schema, ...) -> list[FieldVerdict]``, one
verdict per field (plus one per ᚦ position inside conditions / qty.model). The
reference is a parameter (NL for every artifact, IR as well for c1).

Revision 2: only the stored chart counts as shown (D1); every value-based ``realized_*``
needs ``computed`` lineage (A4: ``literal`` → ``asserted_unsupported``, ``unknown`` →
``abstain(lineage_unknown)``); a reference value the script computed but never plotted →
``computed_not_shown``; open slots (ᚦ / ``underspecified``) get their own ``slot:`` rows from
``specialize.py``; chart content no reference element accounts for goes to the additions
inventory (``additions.py``), never into field verdicts.

Field checks:

  1. ``qty.root``: the executor's values are looked up **per pool** (one pool per spec
     table field / constant / text source). A pool matches when the binomial tail of
     its hits under the pool's own decoy hit rate is below ``ALPHA / n_pools``. A match
     → ``realized_asserted``. Depicted roots (DISTRIBUTION, FUNCTION, bare columns) and
     associations are recomputed from plotted rows → ``realized_recoverable``. A
     ``contradicted`` needs an alternative root (from the traced lineage aggregate) that
     itself matches a pool.
  2. ``qty.model``: traced calls → families (``families.call_family``), compared through
     the Families sheet.
  3. ``conditions``: relaxation search; ``contradicted`` only when a relaxation matches.
  4. ``qty.uncertainty.*``: traced intervals / tests / resampling / information criteria.
     Propagation (v6): uncertainty in the chart is ``captured``, computed but not shown
     ``collapsed``; reference captured + collapsed → ``computed_not_shown``, reference
     collapsed + captured → ``added``.
  5. ``ref.value`` / ``comparator``: an explicit witness (a stated claim in the chart text, or
     a reference rule at the value) realizes them (``realized_asserted``). v6: the comparator
     is ``realized_recoverable`` when every reference cell is plotted under the reference
     analysis set and every operand is in the chart (among cells, or the quantity plus a
     drawn / stated threshold); whether it holds is recorded, not judged. Otherwise ``unencoded``.
     A neutral ref.value (0 / 1) is ``realized_recoverable`` with such a comparator. An association
     / slope recovered from plotted points is readable only with a line of best fit or a reference
     line in the chart (``trend_lines``); a bare point cloud stays ``unencoded``.
  6. ᚦ positions: an artifact that commits to a value is ``specialized`` on the slot row; v6
     composes the slot into its field (``compose_slots``): kept open → ``realized_asserted``,
     specialized → ``added``.

  7. v7 ``qty.type`` / ``ref.type`` / ``event.partition`` (``check_types``), read off the evidence above.
     qty.type: the kind of cells the root matched. A contrast reference is ``realized_asserted`` when
     its contrast cell (difference / ratio) is plotted, ``realized_recoverable`` when only its operands
     are (all of them), ``contradicted`` when only the other kind is; a level reference is
     contradicted when contrasts between its cells are plotted instead; an association recovered from
     points needs a trend line. ref.type: referent elements (reference rules, stated inequality
     claims; rules at the quantity's own values excluded) by lineage: literal = threshold, computed =
     computed; an absent referent with a drawn / stated one → ``added(chart)``. event.partition:
     single is realized by the reference cells, omnibus / pairwise / stratified need every partition
     cell plotted; pooled groups → ``contradicted``, a finer chart partition → ``added(chart)``.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Optional

import numpy as np

from ..orientation import reversed_orders, vis_order
from .executor import (
    Compiler,
    Condition,
    ExecResult,
    RefQuery,
    Unsupported,
    build_query,
    execute,
    execute_cached,
)
from .families import family_info, structure
from .facts import SCALES
from .reference import EMPTY, NA, THORN, UNDERSPECIFIED, Cond, Cross, Model, Reference, is_marker, is_open
from .witness import PRECEDENCE, FieldVerdict, Witness, abstain

VERIFIER_VERSION = "verify-v7"
FINER = "reference + chart groups"
REL_TOL = 1e-6
ALPHA = 0.05
DECOY_OFFSETS = tuple(sgn * k / 100 for k in range(1, 21) for sgn in (1, -1))
P_FLOOR = 1e-3
UNCERTAINTY_FIELDS = ("qty.uncertainty.type", "qty.uncertainty.value", "qty.uncertainty.form",
                      "qty.uncertainty.propagation")
TYPE_FIELDS = ("qty.type", "ref.type", "event.partition")          # v7
VERIFIED_FIELDS = ("qty.root", "conditions", "qty.model", *UNCERTAINTY_FIELDS, "ref.value", "comparator", *TYPE_FIELDS)
F17_HYPOTHESES = {"H25", "H27", "H33"}          # Flags sheet F17 (data spread vs uncertainty): pending
_CLAIM = re.compile(r"(>=|<=|≥|≤|!=|≠|>|<|=)\s*(-?\d+(?:\.\d+)?)")
_CLAIM_CANON = {"≥": ">=", "≤": "<=", "≠": "!="}
_MIRROR = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "=", "!=": "!="}


# ── per-pool matching ─────────────────────────────────────────────────────────


def _decimals(x: float) -> int:
    s = repr(float(x))
    if "e" in s:
        return 99
    frac = s.split(".")[1].rstrip("0") if "." in s else ""
    return len(frac)


def _resolution(v: float) -> float:
    d = _decimals(v)
    return max(abs(v), 1.0) * 1e-9 if d > 8 else 10.0 ** -d


def decoys(v: float) -> list[float]:
    """v·(1 ± 1..20%), snapped onto v's decimal lattice and kept distinct from v."""
    r = _resolution(v)
    out = []
    for d in DECOY_OFFSETS:
        x = round(v * (1 + d) / r) * r
        if abs(x - v) < r / 2:
            x = v + math.copysign(r, d)
        out.append(x)
    return out


def locate(pool: dict, target: float) -> Optional[tuple[float, float]]:
    """(scale, matched value) of ``target`` in one pool, or None."""
    if not math.isfinite(target) or target == 0:
        return None
    vals = pool["values"]
    if not len(vals):
        return None
    for s in SCALES:
        t = target * s
        if pool["kind"] == "exact":
            tol = REL_TOL * max(abs(t), 1e-12)
            i = int(np.searchsorted(vals, t - tol))
            if i < len(vals) and abs(vals[i] - t) <= tol:
                return s, float(vals[i])
        else:
            hit = np.nonzero(np.abs(vals - t) <= pool["halfwidth"] + 1e-12)[0]
            if len(hit):
                return s, float(vals[hit[0]])
    return None


def chance(pool: dict, v: float) -> float:
    ds = decoys(v)
    return max(sum(locate(pool, x) is not None for x in ds) / len(ds), P_FLOOR)


def binom_tail(k: int, n: int, p: float) -> float:
    if k <= 0:
        return 1.0
    if p >= 1.0:
        return 1.0
    from math import comb, exp, log
    return min(sum(exp(log(comb(n, i)) + i * log(p) + (n - i) * log(1 - p)) for i in range(k, n + 1)), 1.0)


def _assigned(pool: dict, hits: list) -> int:
    """Hits after one-to-one assignment: a plotted value depicts at most as many reference
    cells as it occurs in the pool (one rounded label "38.5" cannot show 17 hosts' means).
    Numbers in text (labels, titles) count once per distinct value: a label string repeated
    on every row still states one number."""
    vals = np.asarray(pool["values"], dtype=float)
    n = 0
    for x, k in Counter(h[1] for _, _, h in hits).items():
        mult = int(np.count_nonzero(np.abs(vals - x) <= REL_TOL * max(abs(x), 1e-12))) \
            if pool["kind"] == "exact" else 1
        n += min(k, max(mult, 1))
    return n


def match_pools(values: list[tuple[Any, float]], pools: dict) -> Optional[dict]:
    """Best pool for a set of (key, value) targets: ``{pool, hits, n, tail, p, coverage, matched}``,
    or None if no pool passes ``ALPHA / n_pools`` (Bonferroni over the pools tried)."""
    values = [(k, v) for k, v in values if v != 0 and math.isfinite(v)]
    if not values or not pools:
        return None
    threshold = ALPHA / len(pools)
    best = None
    for pid, pool in pools.items():
        found = [(k, v, locate(pool, v)) for k, v in values]
        hits = [(k, v, h) for k, v, h in found if h]
        if not hits:
            continue
        n_hits = _assigned(pool, hits)
        sample = [v for _, v in values][:: max(1, len(values) // 100)]
        p = sum(chance(pool, v) for v in sample) / len(sample)
        tail = binom_tail(n_hits, len(values), p)
        if tail < threshold and (best is None or tail < best["tail"]):
            best = {"pool": pid, "hits": n_hits, "n": len(values), "tail": tail, "p": p,
                    "coverage": n_hits / len(values),
                    **({"hits_unassigned": len(hits) - n_hits} if n_hits < len(hits) else {}),
                    "matched": [{"cell": k, "value": v, "scale": h[0], "plotted": h[1]} for k, v, h in hits[:6]]}
    return best


def match_result(res: ExecResult, pools: dict) -> Optional[dict]:
    """Best match over the readings (aggregate labels) of an execution; primary cells first,
    contrasts (derived cells) as a second chance."""
    if res.status != "ok":
        return None
    by_agg = defaultdict(list)
    for c in res.cells:
        by_agg[c.agg].append(c)
    best = None
    for agg, cells in sorted(by_agg.items()):
        for derived in (False, True):
            sel = [c for c in cells if c.derived == derived]
            m = match_pools([(_cell_key(c), c.value) for c in sel], pools)
            if m is None:
                continue
            hit = [c for c in sel if c.derived and
                   any(x["cell"] == _cell_key(c) and x["value"] == c.value for x in m["matched"])]
            m.update({"reading": agg, "contrast": derived,
                      "orientations": sorted({c.orientation for c in hit}),
                      "contrast_kinds": sorted({c.kind for c in hit})})
            full = m["coverage"] >= 0.5 or derived
            m["full"] = full
            if best is None or (full, -m["tail"]) > (best["full"], -best["tail"]):
                best = m
    return best


def text_id(t: dict) -> str:
    return f"text:{t.get('source', '')}"


def _num_in_text(v: float, text: str) -> bool:
    for m in re.findall(r"-?\d+(?:\.\d+)?", str(text)):
        try:
            x = float(m)
        except ValueError:
            continue
        d = len(m.split(".")[1]) if "." in m else 0
        if abs(x - v) <= 0.5 * 10 ** -d + 1e-12:
            return True
    return False


def _cell_key(c) -> str:
    return "|".join(f"{k}={v}" for k, v in c.key) + (f"|{c.kind}:{c.orientation}" if c.derived else "")


# ── context ───────────────────────────────────────────────────────────────────


def _aliased(legacy: dict, alias: dict) -> dict:
    """The legacy facts with executed-spec table names mapped to the stored spec's."""
    if not alias:
        return legacy
    out = dict(legacy)
    out["datasets"] = {alias.get(k, k): v for k, v in (legacy.get("datasets") or {}).items()}
    out["plotted"] = [{**p, "data": alias.get(p.get("data"), p.get("data"))} for p in legacy.get("plotted") or []]
    return out


class Context:
    def __init__(self, facts: dict, evidence, reference: Reference, lf, schema: dict,
                 exec_cache=None, dataset_fp: str = ""):
        self.facts, self.evidence, self.ref = facts, evidence, reference
        self.lf, self.schema = lf, schema
        self.exec_cache, self.dataset_fp = exec_cache, dataset_fp
        self.legacy = _aliased(facts.get("legacy") or {}, facts.get("table_alias") or {})
        self.shown = facts.get("shown") or {"views": [], "texts": []}       # the stored chart (D1)
        self.repro = (facts.get("reproducibility") or {}).get("status", "unknown")
        self._pools = None
        self._computed = None
        # chart orientation of an ordered two-arm contrast, set by the root check when the
        # root matched plotted contrast cells of one orientation (phase 7: reverse_arms)
        self.orientation: Optional[dict] = None
        self.code: Optional[str] = None
        self.root: Optional[FieldVerdict] = None          # the qty.root verdict (comparator recoverability, v6)
        self.root_cells: Optional[dict] = None            # reference cells plotted under the reference set (v6)
        # v7 (qty.type / event.partition): the root's query and reference execution, the match it
        # was realized by (with the config label), and the contrast kinds of plotted contrast cells
        self.root_query: Optional[RefQuery] = None
        self.ref_res: Optional[ExecResult] = None
        self.root_match: Optional[dict] = None
        self.contrast_kinds: list = []

    @property
    def pools(self) -> dict:
        if self._pools is None:
            self._pools = self.evidence.pools()
        return self._pools

    @property
    def computed_pools(self) -> dict:
        """The computed pool; empty when the trace ran on a row sample (values not comparable)."""
        if self._computed is None:
            sampled = (self.facts.get("computed") or {}).get("sampled", False)
            get = getattr(self.evidence, "computed_pools", None)
            self._computed = {} if sampled or get is None else get()
        return self._computed

    def lineage(self, pool: str) -> str:
        return ((self.facts.get("pool_lineage") or {}).get(pool) or {}).get("status", "unknown")

    def units(self) -> list[dict]:
        return [u for v in self.shown.get("views") or [] for u in v.get("units") or []]

    def texts(self) -> list[dict]:
        return list(self.shown.get("texts") or [])

    def value_elements(self, pool: str, matched: Optional[list] = None) -> list[str]:
        """Elements of the matched pool plus of every other shown pool that shows the same
        values (a median plotted as a bar and printed in its label is one realization)."""
        out = set(self.pool_elements(pool, matched))
        vals = [float(x["plotted"]) for x in matched or [] if x.get("plotted") is not None]
        if vals:
            for pid, p in self.pools.items():
                if pid != pool and any(locate(p, v) is not None for v in vals[:20]):
                    out |= set(self.pool_elements(pid, [{"plotted": v} for v in vals]))
        return sorted(out)

    def pool_elements(self, pool: str, matched: Optional[list] = None) -> list[str]:
        """Chart elements a matched pool accounts for (additions accounting, phase 4b)."""
        parts = pool.split(":")
        out = []
        if parts[0] in ("data", "text", "agg") and len(parts) >= 3:
            table = parts[1]
            fld = ":".join(parts[2:])
            if parts[0] == "agg":
                m = re.match(r"\w+\((.*)\)", fld.split("|")[0])
                fld = m.group(1) if m else ""
            if fld:
                out.append(f"field:{table}:{fld}")
            for u in self.units():
                if u.get("data") == table and any(isinstance(e, dict) and e.get("field") == fld
                                                  for e in (u.get("encoding") or {}).values()):
                    out.append(f"unit:{u['path']}")
        elif pool == "const:datum":
            vals = {float(x["plotted"]) for x in matched or [] if "plotted" in x}
            for u in self.units():
                if any(isinstance(d, (int, float)) and float(d) in vals for d in (u.get("datum") or {}).values()):
                    out.append(f"unit:{u['path']}")
        elif pool == "text:spec":
            vals = [x.get("plotted") for x in matched or []]
            for t in self.texts():
                if any(v is not None and _num_in_text(v, t.get("text", "")) for v in vals):
                    out.append(text_id(t))
        return sorted(set(out))

    def run(self, q: RefQuery, **kw) -> ExecResult:
        if self.exec_cache is not None:
            return execute_cached(q, self.lf, self.exec_cache, self.dataset_fp, **kw)
        return execute(q, self.lf, **kw)


# ── chart-side conditions (traced) ────────────────────────────────────────────


GROUP_CHANNELS = ("x", "y", "color", "column", "row", "facet", "xOffset", "yOffset", "shape", "detail")


def chart_conditions(legacy: dict, comp: Compiler, units: Optional[list] = None) -> tuple[list[Condition], list[Condition]]:
    """Filters and groupings the chart applies: traced filters / group keys of the plotted
    lineage, plus (stored chart) nominal / ordinal encodings named after a data column in
    the table of a plotted aggregate (a carried lineage drops its group keys)."""
    from ..values import Text, parse_expr
    import polars as pl
    filters, groups, seen = [], [], set()

    def add_group(k) -> None:
        snapped = comp.cols.snap(str(k))
        if snapped in comp.schema and ("g", snapped) not in seen:
            seen.add(("g", snapped))
            groups.append(Condition(raw={"values": "each"}, role="partition-key", attr=snapped,
                                    kind="group", group=(snapped, pl.col(snapped))))

    agg_tables = set()
    for p in legacy.get("plotted") or []:
        rec = p.get("lineage") or {}
        lin = rec.get("lineage") or {}
        if lin.get("kind") == "aggregate" and lin.get("agg"):
            agg_tables.add(p.get("data"))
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
            except (Unsupported, pl.exceptions.PolarsError, KeyError, AttributeError):
                continue
        for k in rec.get("group_keys") or []:
            add_group(k)
    for u in units or []:
        if u.get("data") not in agg_tables:
            continue
        for ch, e in (u.get("encoding") or {}).items():
            if ch in GROUP_CHANNELS and isinstance(e, dict) and e.get("field") and \
                    e.get("type") in ("nominal", "ordinal") and not e.get("aggregate"):
                add_group(e["field"])
    return filters, groups


# ── 1 + 3: qty.root and conditions ────────────────────────────────────────────


def _refq(ctx: Context) -> RefQuery:
    r = ctx.ref
    models = r.get("qty.model")
    return build_query(r.get("qty.root"), r.get("conditions") if isinstance(r.get("conditions"), list) else [],
                       ctx.schema, [m.to_dict() for m in models] if isinstance(models, list) else None)


def _lineage_records(legacy: dict) -> list[dict]:
    out = []
    for name, d in (legacy.get("datasets") or {}).items():
        for col, rec in (d.get("columns") or {}).items():
            lin = (rec or {}).get("lineage") or {}
            out.append({"table": name, "column": col, "columns": [str(c) for c in lin.get("columns") or []],
                        "agg": lin.get("agg"), "transform": [str(t) for t in lin.get("transform") or []],
                        "filters": lin.get("filters") or [], "describe": lin.get("describe")})
    return out


def _table_rows(ctx: Context, table: str) -> list:
    return ctx.evidence.tables().get(table) or []


def _recover_association(ctx: Context, q: RefQuery, res: ExecResult) -> Optional[FieldVerdict]:
    """Recompute an ASSOCIATION / SLOPE from two plotted columns whose lineage maps to the
    reference columns (a scatter of the raw rows, or a fitted line)."""
    from ..values import Func, parse_expr
    node = parse_expr(q.root)
    if not (isinstance(node, Func) and node.name.upper() in ("ASSOCIATION", "CORR", "SLOPE")):
        return None
    targets = {c.agg: c.value for c in res.cells if not c.derived and len(c.key) == 0}
    if not targets:
        return None
    cols = [c.lower() for c in _root_columns(node)]
    recs = _lineage_records(ctx.legacy)
    by_table = defaultdict(list)
    for r in recs:
        if r["agg"] in (None, "", "none") and len(r["columns"]) == 1 and r["columns"][0].lower() in cols:
            by_table[r["table"]].append(r)
    import pandas as pd
    for table, rs in by_table.items():
        if len({r["columns"][0].lower() for r in rs}) < 2:
            continue
        rows = _table_rows(ctx, table)
        if len(rows) < 3:
            continue
        df = pd.DataFrame(rows)
        a = next(r for r in rs if r["columns"][0].lower() == cols[0])
        b = next((r for r in rs if r["columns"][0].lower() == cols[-1] and r is not a), None)
        if b is None or a["column"] not in df or b["column"] not in df:
            continue
        x, y = df[a["column"]].astype(float), df[b["column"]].astype(float)
        got = {"PEARSON": x.corr(y, method="pearson"), "SPEARMAN": x.corr(y, method="spearman")}
        if "OLS_SLOPE" in targets:
            got["OLS_SLOPE"] = float(np.cov(y, x, ddof=1)[0, 1] / np.var(y, ddof=1)) if node.name.upper() == "SLOPE" else None
        for reading, want in targets.items():
            v = got.get(reading)
            if v is None or not math.isfinite(v):
                continue
            exact = abs(v - want) <= 1e-6 * max(abs(want), 1e-12)
            approx = abs(v - want) <= 0.02
            if exact or approx:
                w = Witness("recompute", {"table": table, "columns": [a["column"], b["column"]],
                                          "reading": reading, "recomputed": v, "reference": want,
                                          "rows": len(rows), "exact": exact})
                pa, pb = f"data:{table}:{a['column']}", f"data:{table}:{b['column']}"
                st = {ctx.lineage(pa), ctx.lineage(pb)}
                pool = pa if ctx.lineage(pa) != "computed" else pb      # the weaker column decides
                if "literal" in st:
                    pool = pa if ctx.lineage(pa) == "literal" else pb
                v = _gate(ctx, "qty.root", "realized_recoverable", w, pool, _grade(q, reading))
                return FieldVerdict(v.field_id, v.outcome, Witness(v.witness.kind, {
                    **v.witness.data, "elements": sorted(set(ctx.pool_elements(pa) + ctx.pool_elements(pb)))}),
                    v.reason, v.detail) if v.witness else v
    return None


def _root_columns(node) -> list[str]:
    from .executor import _columns
    return _columns(node)


def _depicted_witness(ctx: Context, q: RefQuery) -> Optional[Witness]:
    """A plotted field derives from the depicted root's columns (and transforms)."""
    want = {c.lower() for c in q.depicted["columns"]}
    funcs = {f.upper() for f in re.findall(r"([A-Za-z_][\w]*)\(", q.depicted["text"])} - \
        {"DISTRIBUTION", "FUNCTION", "VALUES"}
    for p in ctx.legacy.get("plotted") or []:
        lin = ((p.get("lineage") or {}).get("lineage") or {})
        pcols = {str(c).lower() for c in lin.get("columns") or []}
        ptrans = {str(t).upper().split("(")[0].strip("[") for t in lin.get("transform") or []}
        if want and want <= pcols | _sibling_columns(ctx, p) and (not funcs or funcs <= ptrans | {"STANDARDIZE"}):
            return Witness("lineage", {"plotted": p.get("field"), "table": p.get("data"),
                                       "lineage": lin.get("describe"), "columns": sorted(want)})
    return None


def _sibling_columns(ctx: Context, plotted: dict) -> set:
    """Columns of the other plotted fields in the same table (a scatter's x and y)."""
    out = set()
    for p in ctx.legacy.get("plotted") or []:
        if p.get("data") == plotted.get("data"):
            lin = ((p.get("lineage") or {}).get("lineage") or {})
            out |= {str(c).lower() for c in lin.get("columns") or []}
    return out


def _alternative_roots(ctx: Context, q: RefQuery) -> list[str]:
    """Roots the chart's traced lineage suggests (same columns, a different aggregate)."""
    from ..values import Func, parse_expr
    node = parse_expr(q.root)
    ref_agg = node.name.upper() if isinstance(node, Func) else None
    cols = {c.lower() for c in _root_columns(node)}
    out = []
    for r in _lineage_records(ctx.legacy):
        agg = str(r["agg"] or "").upper()
        if agg in ("MEDIAN", "MEAN", "SUM", "MIN", "MAX") and agg != ref_agg and \
                cols and {c.lower() for c in r["columns"]} == cols and len(cols) == 1:
            alt = f"{agg}({next(iter(r['columns']))})"
            if alt not in out:
                out.append(alt)
    return out[:4]


def _gate(ctx: Context, field_id: str, outcome: str, witness: Witness, pool: str, detail: str = "",
          matched: Optional[list] = None) -> FieldVerdict:
    """Lineage gate for value-match verdicts (rev. 2, A4): a matched *shown* value must
    trace to a computation on the data. ``literal`` → ``asserted_unsupported``;
    ``unknown`` → ``abstain(lineage_unknown)``."""
    status = ctx.lineage(pool)
    data = {**witness.data, "lineage": status, "elements": ctx.value_elements(pool, matched)}
    w = Witness(witness.kind, data)
    if status == "computed":
        return FieldVerdict(field_id, outcome, w, detail=detail)
    if status == "literal":
        return FieldVerdict(field_id, "asserted_unsupported", w,
                            detail=f"matched value is a literal in the script ({outcome} otherwise)")
    return abstain(field_id, "lineage_unknown", f"pool {pool}: no traced lineage ({outcome} otherwise)")


def _pick(*verdicts: Optional[FieldVerdict]) -> Optional[FieldVerdict]:
    """Highest-precedence verdict among candidates (rev. 2 order)."""
    cands = [v for v in verdicts if v is not None]
    if not cands:
        return None
    return min(cands, key=lambda v: PRECEDENCE.index(v.outcome) if v.outcome in PRECEDENCE else len(PRECEDENCE))


def check_root_and_conditions(ctx: Context) -> list[FieldVerdict]:
    r = ctx.ref
    out: dict[str, FieldVerdict] = {}
    for f in ("qty.root", "conditions"):
        if f in r.issues:
            out[f] = abstain(f, "reference_invalid", r.issues[f])
    if "qty.root" in out:
        return list(out.values()) + ([] if "conditions" in out else [abstain("conditions", "reference_invalid",
                                                                                 "root not executable")])
    try:
        q = _refq(ctx)
    except Unsupported as e:
        return [abstain("qty.root", e.code, e.detail),
                out.get("conditions") or abstain("conditions", e.code, "root not executable")]
    unsupported = list(q.unsupported)
    pending = sorted({c.reason for c in unsupported if c.reason.startswith("pending_codebook")})
    ctx.root_query = q

    # depicted roots: recoverability by lineage (lineage implies computed)
    if q.depicted is not None and not (q.arms and q.arms.agg_arms):
        w = _depicted_witness(ctx, q)
        root = FieldVerdict("qty.root", "realized_recoverable", w, detail="depicted root") if w else \
            abstain("qty.root", "depicted_not_found", f"no plotted field derives from {q.depicted['text']}")
        cond = out.get("conditions") or abstain("conditions", "depicted_root", "no reference values to match")
        return [root, cond]

    if ctx.repro == "irreproducible":
        reason = "irreproducible_spec"
        return [abstain("qty.root", reason, (ctx.facts.get("reproducibility") or {}).get("detail", "")),
                out.get("conditions") or abstain("conditions", reason)]

    pools = ctx.pools
    ref_res = ctx.run(q)
    ctx.ref_res = ref_res
    if ref_res.status == "unexecutable":
        return [abstain("qty.root", ref_res.reason, ref_res.detail),
                out.get("conditions") or abstain("conditions", ref_res.reason, ref_res.detail)]
    ref_m = match_result(ref_res, pools)

    comp = Compiler(ctx.schema)
    c_filters, c_groups = chart_conditions(ctx.legacy, comp, ctx.units())
    configs: list[tuple[str, dict]] = []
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
        configs.append((FINER, {"groups": q.groups + c_groups}))
    if c_filters or c_groups:
        configs.append(("chart analysis set", {"filters": c_filters, "groups": c_groups, "use_arms": False}))
    for i, f in enumerate(q.filters):
        comp_f = Condition(raw=f.raw, role="filter", attr=f.attr, kind="filter", pred=~f.pred)
        configs.append((f"complement of {f.describe()}",
                        {"filters": [g if j != i else comp_f for j, g in enumerate(q.filters)]}))

    def root_witness(m: dict, config: str) -> Witness:
        return Witness("value_match", {"config": config, "query": q.describe(), **{k: m[k] for k in (
            "pool", "reading", "contrast", "hits", "n", "tail", "p", "coverage", "matched", "orientations")}})

    def relax_witness(label: str, m: dict, explanation: str, **extra) -> Witness:
        return Witness("relaxation", {"relaxation": label, "explanation": explanation,
                                      "match": {k: m[k] for k in ("pool", "hits", "n", "tail", "coverage")}, **extra})

    def note_orientation(m: dict, res: ExecResult) -> None:
        """Chart orientation of the contrast: from the root match if it matched contrast
        cells, else from the contrast cells of the same execution matched on their own."""
        if not m.get("contrast") and q.arms is not None and res.status == "ok":
            derived = [c for c in res.cells if c.derived]
            m2 = match_pools([(_cell_key(c), c.value) for c in derived], pools) if derived else None
            if m2 is not None:
                hit = [c for c in derived if any(x["cell"] == _cell_key(c) and x["value"] == c.value
                                                 for x in m2["matched"])]
                m = {**m2, "contrast": True, "orientations": sorted({c.orientation for c in hit}),
                     "contrast_kinds": sorted({c.kind for c in hit})}
        if m.get("contrast"):
            ctx.contrast_kinds = list(m.get("contrast_kinds") or [])
        if m.get("contrast") and len(m.get("orientations") or []) == 1 and len(m.get("contrast_kinds") or []) == 1:
            ctx.orientation = {"orientation": m["orientations"][0], "kind": m["contrast_kinds"][0],
                               "pool": m["pool"]}

    # 1. root shown under the reference analysis set
    if ref_m is not None:
        note_orientation(ref_m, ref_res)
        ctx.root_cells = _root_cells(ref_m, ref_res, pools)
        ctx.root_match = {**ref_m, "config": "reference"}
        root = _gate(ctx, "qty.root", "realized_asserted", root_witness(ref_m, "reference"), ref_m["pool"],
                     _grade(q, ref_m["reading"]), ref_m["matched"])
        # (a chart that also plots the complement or other groups shows context; that is not a contradiction)
        if "conditions" in out:
            cond = out["conditions"]
        elif ref_m["coverage"] < 1.0:          # the chart shows part of the reference cells: why?
            cond = _relaxed_conditions(ctx, q, configs, pools, ref_m, pending, unsupported, relax_witness)
        elif pending:
            cond = abstain("conditions", pending[0], "; ".join(f"{c.describe()}" for c in unsupported))
        elif unsupported:
            cond = abstain("conditions", "unexecuted_conditions",
                           "; ".join(f"{c.describe()} ({c.reason})" for c in unsupported))
        else:
            cond = _gate(ctx, "conditions", "realized_asserted", Witness("value_match", {
                "config": "reference", "explanation": "the reference analysis set reproduces the plotted values",
                "pool": ref_m["pool"], "hits": ref_m["hits"], "n": ref_m["n"], "tail": ref_m["tail"]}),
                ref_m["pool"], matched=ref_m["matched"])
        return [root, cond]

    # 2. root shown under a relaxed analysis set
    for label, kw in configs:
        res_kw = ctx.run(q, **kw)
        m = match_result(res_kw, pools)
        if m is None:
            continue
        note_orientation(m, res_kw)
        ctx.root_match = {**m, "config": label}
        root = _gate(ctx, "qty.root", "realized_asserted", root_witness(m, label), m["pool"],
                     _grade(q, m["reading"]), m["matched"])
        if "conditions" in out:
            cond = out["conditions"]
        elif pending or unsupported:
            cond = abstain("conditions", pending[0] if pending else "unexecuted_conditions",
                           f"matched under '{label}', but some conditions were not executed")
        elif label == FINER:
            cond = abstain("conditions", "chart_finer_partition",
                           "the chart stratifies the reference analysis set further; its pooled values are not shown")
        else:
            cond = _gate(ctx, "conditions", "contradicted",
                         relax_witness(label, m, f"values only match under '{label}'"), m["pool"],
                         matched=m["matched"])
        return [root, cond]

    # 3. not shown: recoverable from plotted rows, contradicted by an alternative root, or
    #    computed by the script but never shown; precedence decides
    recov = _recover_association(ctx, q, ref_res)
    contra = None
    for alt in _alternative_roots(ctx, q):
        try:
            qa = build_query(alt, ctx.ref.get("conditions") if isinstance(ctx.ref.get("conditions"), list) else [],
                             ctx.schema)
        except Unsupported:
            continue
        m = match_result(ctx.run(qa), pools)
        if m is not None:
            contra = _gate(ctx, "qty.root", "contradicted", Witness("value_match", {
                "alternative_root": alt, "reference_root": q.root, "pool": m["pool"], "hits": m["hits"],
                "n": m["n"], "tail": m["tail"], "matched": m["matched"]}), m["pool"], matched=m["matched"])
            break
    hidden = None
    cpools = ctx.computed_pools
    if cpools:
        m = match_result(ref_res, cpools)
        if m is not None:
            fam = (ctx.facts.get("computed") or {}).get("families", {}).get(m["pool"], {})
            hidden = FieldVerdict("qty.root", "computed_not_shown", Witness("computed", {
                "explanation": "the script computed the reference value, but it is not in the chart",
                "family": m["pool"], "line": fam.get("line"), "describe": fam.get("describe"),
                "hits": m["hits"], "n": m["n"], "tail": m["tail"], "matched": m["matched"],
                "elements": [f"computed:{fam.get('line')}"]}))
    best = _pick(contra, recov, hidden)
    if best is not None:
        cond_reason = {"contradicted": "root_contradicted", "realized_recoverable": "recovered_only",
                       "computed_not_shown": "root_not_shown"}.get(best.outcome, "root_not_shown")
        return [best, out.get("conditions") or abstain("conditions", cond_reason, "reference values not shown")]

    reason = pending[0] if pending else "unexecuted_conditions" if unsupported else \
        "sampled_trace" if ctx.repro == "sampled" and not pools else "no_match"
    return [abstain("qty.root", reason, "reference values not found in any pool"),
            out.get("conditions") or abstain("conditions", reason, "root not realised; conditions undetermined")]


def _root_cells(m: dict, res: ExecResult, pools: dict) -> dict:
    """The reference cells the chart plots under the reference analysis set (v6: the operands a
    reader compares). Primary cells, or the derived contrast cells of the one orientation / kind
    the root matched; ``complete`` when every one of them is plotted (one plotted value per cell)."""
    if m["contrast"] and (len(m.get("orientations") or []) != 1 or len(m.get("contrast_kinds") or []) != 1):
        return {"contrast": True, "orientation_unknown": True, "complete": False, "cells": []}
    if m["contrast"]:
        kind, orient = m["contrast_kinds"][0], m["orientations"][0]
        sel = [c for c in res.cells if c.derived and c.agg == m["reading"] and c.kind == kind and c.orientation == orient]
    else:
        kind, orient = "", ""
        sel = [c for c in res.cells if not c.derived and c.agg == m["reading"]]
    sel = [c for c in sel if c.value != 0 and math.isfinite(c.value)]
    pool = pools.get(m["pool"]) or {"values": [], "kind": "exact"}
    cells = []
    for c in sel:
        h = locate(pool, c.value)
        cells.append({"cell": _cell_key(c), "value": c.value, "plotted": h[1] if h else None})
    complete = bool(sel) and (m["coverage"] == 1.0 if not m["contrast"] else m["hits"] >= len(sel))
    return {"contrast": m["contrast"], "kind": kind, "orientation": orient, "complete": complete, "cells": cells}


def _relaxed_conditions(ctx, q, configs, pools, ref_m, pending, unsupported, relax_witness) -> FieldVerdict:
    """Root partially matched under the reference: does a relaxation match fully?"""
    for label, kw in configs:
        m = match_result(ctx.run(q, **kw), pools)
        if m is not None and m["full"] and m["coverage"] > ref_m["coverage"]:
            if pending or unsupported:
                return abstain("conditions", pending[0] if pending else "unexecuted_conditions",
                               f"relaxation '{label}' matches, but some conditions were not executed")
            if label == FINER:
                return abstain("conditions", "chart_finer_partition",
                               "the chart stratifies the reference analysis set further")
            return _gate(ctx, "conditions", "contradicted", relax_witness(
                label, m, f"'{label}' reproduces more plotted values than the reference",
                reference_coverage=ref_m["coverage"]), m["pool"], matched=m["matched"])
    return abstain("conditions", "partial_match", f"reference cells partly plotted ({ref_m['hits']}/{ref_m['n']})")


def _grade(q: RefQuery, reading: str) -> str:
    """Association hierarchy: association → monotone / linear → specific measure."""
    if reading == "SPEARMAN":
        return "monotone (spearman)"
    if reading == "PEARSON":
        return "linear (pearson)"
    if reading == "OLS_SLOPE":
        return "specific (slope)"
    return reading


# ── 2: qty.model ──────────────────────────────────────────────────────────────


_FUNC_TOKENS = ("LOG1P", "LOG", "MEDIAN", "STANDARDIZE", "P", "PROPORTION", "C", "NP", "T")


def _tokens(v) -> set:
    """Identifiers in a resolved variable expression (string literals and keywords dropped)."""
    import keyword
    text = re.sub(r"(['\"]).*?\1", " ", str(v))
    return {t.lower() for t in re.findall(r"[A-Za-z_][\w]*", text)
            if t.upper() not in _FUNC_TOKENS and not keyword.iskeyword(t) and t.lower() not in ("true", "false")}


def _call_columns(call: dict, legacy: Optional[dict] = None) -> set:
    """Data columns a traced call uses: its columns and argument names, plus (repurposed from
    the legacy VIS rule, now ``model_vars._model_vars``, phase 5) the formula / endog / exog
    variables resolved through the traced model events, dummies collapsed."""
    cols = {str(c).lower() for c in call.get("columns") or []}
    for a in call.get("args") or []:
        cols |= {m.lower() for m in re.findall(r"[A-Za-z_][\w]*", str(a))}
    if legacy is not None:
        from ..model_vars import _model_vars as resolve
        tests = legacy.get("tests") or []
        ev = next((e for e in tests if e.get("name") == call.get("name") and e.get("line") == call.get("line")), None)
        if ev is not None and ev.get("kind") in ("model", "model_fit"):
            outs, preds = resolve(ev, [e for e in tests if e.get("kind") == "model"])
            for v in outs + preds:
                cols |= _tokens(v)
    return cols


def _model_vars(m: Model) -> set:
    out = set()
    for v in list(m.outcome) + list(m.predictors):
        if v == THORN.text:
            continue
        out |= {t.lower() for t in re.findall(r"[A-Za-z_][\w]*", str(v))
                if t.upper() not in ("LOG1P", "MEDIAN", "STANDARDIZE", "P", "PROPORTION")}
    return out


def call_id(c: dict) -> str:
    return f"call:{c.get('name')}@L{c.get('line')}"


def _call_shown(ctx: Context, call: dict) -> Optional[bool]:
    """Did the call's outputs reach the chart (D1)? True / False, or None when undeterminable
    (no computed pool: the trace ran on a row sample)."""
    name = str(call.get("name") or "").split(".")[-1].lower()
    for p in ctx.legacy.get("plotted") or []:
        lin = ((p.get("lineage") or {}).get("lineage") or {})
        if lin.get("kind") in ("model", "test") and (not name or name in str(lin).lower()):
            return True
    fams = (ctx.facts.get("computed") or {}).get("families") or {}
    cp = ctx.computed_pools
    if not cp:
        return None
    mine = [pid for pid, f in fams.items() if f.get("kind") in ("model", "test") and
            (f.get("line") == call.get("line") or (name and name in str(f.get("describe", "")).lower()))]
    shown = [p for pid, p in ctx.pools.items()]
    for pid in mine:
        vals = cp.get(pid, {}).get("values")
        if vals is None:
            continue
        for v in vals[:200]:
            if any(locate(p, float(v)) is not None for p in shown):
                return True
    return False


def _call_witness(ctx: Context, c: dict, **data) -> Witness:
    return Witness("call", {"call": c["name"], "module": c.get("module"), "family": c.get("family"),
                            "line": c.get("line"), **data, "elements": [call_id(c)]})


_SIDES = {"two-sided", "greater", "less"}


def _sidedness(m: Any, c: dict) -> dict:
    """CB-12: the reference's ``params.alternative`` against the traced call's ``alternative``
    (scipy's default is two-sided). One-sided vs two-sided is orientation-free; greater vs less
    is compared only for symmetric families (for two-sample tests it flips with argument order).
    ``{}`` when the reference states no concrete alternative."""
    ref = str((getattr(m, "params", None) or {}).get("alternative", "")).strip().lower()
    if ref not in _SIDES:
        return {}
    kw = c.get("kwargs") if isinstance(c.get("kwargs"), dict) else {}
    raw = kw.get("alternative")
    traced = str(raw).strip("'\" ").lower() if raw is not None else (
        "two-sided" if str(c.get("module") or "").startswith("scipy") else None)
    out = {"reference": ref, "traced": traced, "default": raw is None}
    if traced not in _SIDES:
        return {**out, "status": "traced_unknown"}
    if (ref == "two-sided") != (traced == "two-sided"):
        return {**out, "status": "contradicted", "contradicted": True}
    if ref == traced:
        return {**out, "status": "matched"}
    if structure(m.family) == "symmetric":
        return {**out, "status": "contradicted", "contradicted": True}
    return {**out, "status": "orientation_unknown"}


def check_model(ctx: Context) -> FieldVerdict:
    f = "qty.model"
    ref = ctx.ref.get(f)
    if f in ctx.ref.issues:
        return abstain(f, "reference_invalid", ctx.ref.issues[f])
    fam_calls = [c for c in ctx.facts.get("calls") or [] if c.get("family")]
    if ctx.legacy.get("render_failed"):
        return abstain(f, "render_failed")
    if ref is EMPTY or ref == []:
        if not fam_calls:
            return FieldVerdict(f, "realized_asserted", Witness("search", {
                "explanation": "complete trace, no model or test calls",
                "calls": [c["name"] for c in ctx.facts.get("calls") or []]}))
        # a test / model the reference does not name: added information (v4), on the chart
        # when some call's output reaches it, else code only
        shown = [_call_shown(ctx, c) for c in fam_calls]
        if not any(shown) and None in shown:
            return abstain(f, "shown_undetermined", "sampled trace: cannot tell whether the added call's output is shown")
        where = "chart" if any(shown) else "code_only"
        return FieldVerdict(f, "added", Witness("call", {
            "explanation": "the reference names no test or model; the script runs "
                           + ", ".join(sorted({c["name"] for c in fam_calls})),
            "where": where,
            "models": [{"call": c["name"], "module": c.get("module"), "family": c.get("family"),
                        "line": c.get("line"), "shown": s} for c, s in zip(fam_calls, shown)],
            "elements": sorted({call_id(c) for c in fam_calls})}),
            detail=", ".join(sorted({c["name"] for c in fam_calls})))
    if is_open(ref):
        return abstain(f, "open_slot")
    if not isinstance(ref, list):
        return abstain(f, "reference_invalid", str(ref))
    if not fam_calls:
        return abstain(f, "no_traced_model_call", "the model may be computed without a traced library call")
    verdicts = []
    for m in ref:
        same = [c for c in fam_calls if c["family"] == m.family]
        info = family_info(m.family) or {}
        if same:
            want = _model_vars(m)
            hit = next((c for c in same if not want or want <= _call_columns(c, ctx.legacy)), None)
            c = hit or same[0]
            side = _sidedness(m, c)
            if side.get("contradicted"):
                verdicts.append(("contradicted", _call_witness(
                    ctx, c, explanation=f"sidedness: reference {side['reference']}, call {side['traced']} (CB-12)",
                    sidedness=side)))
                continue
            shown = _call_shown(ctx, c)
            outcome = {True: "realized_asserted", False: "computed_not_shown", None: "abstain"}[shown]
            verdicts.append((outcome, _call_witness(
                ctx, c, variables=sorted(want), variables_traced=sorted(_call_columns(c, ctx.legacy))[:12],
                variables_matched=hit is not None, compare_as_set=info.get("structure") == "symmetric",
                shown=shown, **({"sidedness": side} if side else {}))))
            continue
        rivals = [c for c in fam_calls if structure(c["family"]) == structure(m.family)]
        if rivals:
            c = rivals[0]
            verdicts.append(("contradicted", _call_witness(
                ctx, c, explanation=f"same structure ({structure(m.family)}), different family",
                reference_family=m.family)))
        else:
            verdicts.append(("missing", None))
    for o in PRECEDENCE:
        hits = [w for oo, w in verdicts if oo == o]
        if hits and (o == "contradicted" or all(oo == o for oo, _ in verdicts)):
            w = hits[0] if len(hits) == 1 else Witness("call", {"models": [w.data for w in hits],
                                                                "elements": sorted({e for w in hits for e in w.data["elements"]})})
            return FieldVerdict(f, o, w)
    if any(o == "abstain" for o, _ in verdicts):
        return abstain(f, "shown_undetermined", "sampled trace: cannot tell whether the model output is shown")
    if any(o == "missing" for o, _ in verdicts):
        return abstain(f, "family_not_traced", "some reference models have no traced call of their family")
    return abstain(f, "mixed_model_outcomes", "; ".join(o for o, _ in verdicts))


# ── 4: uncertainty ────────────────────────────────────────────────────────────

_P_TEXT = re.compile(r"\bp\s*[=<>≤]|p-value|\bα\b|alpha", re.I)
_IC_TEXT = re.compile(r"\b(BIC|AIC|WAIC|LOO)\b")
_POST_TEXT = re.compile(r"posterior|credible", re.I)
_CI_TEXT = re.compile(r"\bCI\b|confidence|interval|bootstrap", re.I)


def _unit_fields_status(ctx: Context, units: list[dict]) -> str:
    sts = set()
    for u in units:
        for e in (u.get("encoding") or {}).values():
            if isinstance(e, dict) and e.get("field") and u.get("data"):
                sts.add(ctx.lineage(f"data:{u['data']}:{e['field']}"))
    if not sts:
        return "computed" if units else "unknown"       # datum-only bands carry no data lineage
    return "computed" if "computed" in sts else "literal" if sts == {"literal"} else "unknown"


def uncertainty_evidence(ctx: Context) -> dict:
    """Shown evidence from the stored chart only (D1); computed evidence from the trace."""
    units = ctx.units()
    texts = " ".join(str(t.get("text", "")) for t in ctx.texts())
    interval = [u for u in units if u.get("role") == "interval" or u.get("mark") in ("errorbar", "errorband")]
    dist = [u for u in units if u.get("role") == "distribution" or u.get("mark") == "boxplot"]
    calls = ctx.facts.get("calls") or []
    shown = {
        "interval_units": [u["path"] for u in interval],
        "distribution_units": [u["path"] for u in dist],
        "p_value_text": bool(_P_TEXT.search(texts)),
        "information_criterion": sorted(set(_IC_TEXT.findall(texts))),
        "posterior_text": bool(_POST_TEXT.search(texts)),
        "interval_text": bool(_CI_TEXT.search(texts)),
    }
    computed = {
        "interval_calls": [c["name"] for c in calls if c.get("interval")],
        "test_calls": [c["name"] for c in calls if c.get("family") and (family_info(c["family"]) or {}).get("kind") == "test"],
        "model_calls": [c["name"] for c in calls if c.get("family") and (family_info(c["family"]) or {}).get("kind") == "model"],
        "resampling": bool(ctx.legacy.get("resampling")),
    }
    forms_shown = set()
    if interval or shown["interval_text"]:
        forms_shown.add("interval")
    if shown["p_value_text"]:
        forms_shown.add("p-value")
    if shown["information_criterion"]:
        forms_shown.add("information criterion")
    if shown["posterior_text"]:
        forms_shown.add("probability")
    if dist:
        forms_shown.add("distribution")
    forms_computed = set()
    if computed["interval_calls"] or computed["resampling"]:
        forms_computed.add("interval")
    if computed["test_calls"]:
        forms_computed.add("p-value")
    elements = [f"unit:{p}" for p in shown["interval_units"] + shown["distribution_units"]]
    elements += [text_id(t) for t in ctx.texts() if _P_TEXT.search(str(t.get("text", ""))) or
                 _IC_TEXT.search(str(t.get("text", ""))) or _POST_TEXT.search(str(t.get("text", "")))]
    return {"shown": shown, "computed": computed, "forms_shown": sorted(forms_shown),
            "forms_computed": sorted(forms_computed), "lineage": _unit_fields_status(ctx, interval),
            "elements": sorted(set(elements))}


def _uncertainty_values(ref: Any) -> set:
    return {x.strip() for x in str(ref).split(",") if x.strip() and x.strip() != UNDERSPECIFIED.text}


def check_uncertainty(ctx: Context) -> list[FieldVerdict]:
    out = []
    ev = uncertainty_evidence(ctx)
    for f in UNCERTAINTY_FIELDS:
        ref = ctx.ref.get(f)
        if f in ctx.ref.issues:
            out.append(abstain(f, "reference_invalid", ctx.ref.issues[f]))
        elif ctx.ref.hyp_id in F17_HYPOTHESES:
            # TODO(F17): data spread vs uncertainty is undecided in the codebook
            out.append(abstain(f, "pending_codebook:F17", "data spread vs uncertainty is undecided"))
        elif isinstance(ref, str) and re.search(r"tail|sided", ref, re.I):
            # legacy coding: CB-12 moved sidedness to qty.model params.alternative (checked in check_model)
            out.append(abstain(f, "pending_codebook:CB-12", f"sidedness ({ref})"))
        elif _absent_uncertainty(ref):
            out.append(_absent_uncertainty_field(ctx, f, ev))
        elif ref is NA or ref is None:
            out.append(abstain(f, "reference_not_applicable"))
        elif is_open(ref):
            out.append(abstain(f, "open_slot", "see the slot row"))
        elif _uncertainty_values(ref) <= {"none"}:
            # shown uncertainty where the reference says none is an addition (phase 4b), not drift
            out.append(abstain(f, "reference_none"))
        else:
            out.append(_uncertainty_field(ctx, f, _uncertainty_values(ref), ev))
    return out


def _absent_uncertainty(ref: Any) -> bool:
    """This uncertainty subfield is absent from the reference: NA / null (the hypothesis does
    not mention it, read as ``none``, v5) or ``none``, whatever the other subfields say."""
    return ref is NA or ref is None or (isinstance(ref, str) and bool(_uncertainty_values(ref))
                                        and _uncertainty_values(ref) <= {"none"})


def _absent_uncertainty_field(ctx: Context, f: str, ev: dict) -> FieldVerdict:
    """This subfield absent from the reference (v4; NA read as ``none``, v5): uncertainty in the
    chart is ``added`` (where=chart),
    uncertainty only in the trace is ``added`` (where=code_only), neither confirms the absence."""
    sh, co = ev["shown"], ev["computed"]
    if ctx.legacy.get("render_failed"):
        return abstain(f, "render_failed")
    shown_any = bool(ev["forms_shown"])
    computed_any = bool(co["interval_calls"] or co["test_calls"] or co["model_calls"] or co["resampling"])
    calls = [c for c in ctx.facts.get("calls") or [] if c.get("interval") or
             (c.get("family") and (family_info(c["family"]) or {}).get("kind") in ("test", "model"))]
    base = {**sh, **co, "lineage": ev["lineage"]}
    sub = f.rsplit(".", 1)[-1]
    if not shown_any and not computed_any:
        return FieldVerdict(f, "realized_asserted", Witness("search", {
            **base, "explanation": f"the reference does not mention uncertainty {sub}; neither the chart nor "
                                   "the trace shows any uncertainty",
            "elements": []}))
    where = "chart" if shown_any else "code_only"
    forms = ev["forms_shown"] if shown_any else ev["forms_computed"]
    if f == "qty.uncertainty.propagation":          # v6: captured in the chart, collapsed in code
        what = ["captured" if shown_any else "collapsed"]
    elif f == "qty.uncertainty.type":
        what = sorted({"modeled"} if co["model_calls"] or co["test_calls"] else set()) + \
            sorted({"derived"} if co["resampling"] or co["interval_calls"] else set()) or ["undetermined"]
    else:
        what = forms
    elements = (ev["elements"] if shown_any else []) + [call_id(c) for c in calls]
    return FieldVerdict(f, "added", Witness("search", {
        **base, "explanation": f"the reference does not mention uncertainty {sub}; the " + ("chart shows" if shown_any else
                                                                         "script computes (not shown)")
        + " " + ", ".join(forms or ["uncertainty"]),
        "where": where, "what": what, "forms_shown": ev["forms_shown"], "forms_computed": ev["forms_computed"],
        "elements": sorted(set(elements))}), detail=", ".join(what))


def _uncertainty_field(ctx: Context, f: str, values: set, ev: dict) -> FieldVerdict:
    sh, co = ev["shown"], ev["computed"]
    w = lambda **extra: Witness("search", {**sh, **co, **extra, "lineage": ev["lineage"], "elements": ev["elements"]})
    shown_any = bool(ev["forms_shown"])
    computed_any = bool(co["interval_calls"] or co["test_calls"] or co["model_calls"] or co["resampling"])

    def gated(outcome: str, wit: Witness) -> FieldVerdict:
        if outcome != "realized_asserted" or not sh["interval_units"] or ev["lineage"] == "computed":
            return FieldVerdict(f, outcome, wit)
        if ev["lineage"] == "literal":
            return FieldVerdict(f, "asserted_unsupported", wit, detail="interval bounds are script literals")
        return abstain(f, "lineage_unknown", "interval bounds have no traced lineage")

    if not shown_any and not computed_any:
        return FieldVerdict(f, "unencoded", w(explanation="no uncertainty in the chart or the trace"))
    if f == "qty.uncertainty.type":
        modeled = "modeled" in values and bool(co["model_calls"] or co["test_calls"])
        derived = "derived" in values and bool(co["resampling"] or co["interval_calls"])
        if not (modeled or derived):
            return abstain(f, "type_not_confirmed", f"reference {sorted(values)}")
        if shown_any:
            return gated("realized_asserted", w(type=sorted(values)))
        return FieldVerdict(f, "computed_not_shown", w(type=sorted(values)))
    if f == "qty.uncertainty.form":
        if values & set(ev["forms_shown"]):
            return gated("realized_asserted", w(forms=sorted(values & set(ev["forms_shown"]))))
        if values & set(ev["forms_computed"]):
            return FieldVerdict(f, "computed_not_shown", w(forms=sorted(values & set(ev["forms_computed"]))))
        return abstain(f, "form_not_confirmed", f"reference {sorted(values)}, shown {ev['forms_shown']}")
    if f == "qty.uncertainty.value":
        tokens = [t.lower() for v in values for t in re.findall(r"[A-Za-z]{3,}|\d+%?", v)]
        texts = " ".join(str(t.get("text", "")) for t in ctx.texts()).lower()
        blob = " ".join(map(str, co["test_calls"] + co["model_calls"] + co["interval_calls"])).lower()
        if tokens and any(t in texts for t in tokens):
            return gated("realized_asserted", w(value=sorted(values)))
        if tokens and any(t in blob for t in tokens):
            return FieldVerdict(f, "computed_not_shown", w(value=sorted(values)))
        return abstain(f, "value_not_confirmed")
    # propagation (v6): uncertainty in the chart is carried to the reader (captured); computed
    # but not shown, it is collapsed; read as information carried, not as a value to match
    vis = "captured" if shown_any else "collapsed"
    if values == {"captured"}:
        if vis == "captured":
            return gated("realized_asserted", w(propagation=vis, explanation="the chart shows the uncertainty"))
        return FieldVerdict(f, "computed_not_shown", w(
            propagation=vis, explanation="the script computes uncertainty but the chart does not carry it"))
    if values == {"collapsed"}:
        if vis == "collapsed":
            return FieldVerdict(f, "realized_asserted", w(
                propagation=vis, explanation="the script computes uncertainty and the chart shows none of it"))
        return FieldVerdict(f, "added", w(
            propagation=vis, where="chart", what=["captured"],
            explanation="the reference collapses the uncertainty; the chart shows "
            + ", ".join(ev["forms_shown"])), detail="captured")
    return abstain(f, "reference_invalid", f"propagation {sorted(values)}")


# ── 5: ref.value and comparator ───────────────────────────────────────────────


def stated_claims(ctx: Context) -> list[dict]:
    """``<op> <number>`` claims in the stored chart's titles / text marks (D1: printed output
    never counts)."""
    out, seen = [], set()
    for t in ctx.texts():
        text = str(t.get("text", ""))
        for m in _CLAIM.finditer(text):
            op, num = _CLAIM_CANON.get(m.group(1), m.group(1)), m.group(2)
            key = (op, float(num), text)
            if key not in seen:
                seen.add(key)
                out.append({"op": op, "value": float(num), "text": text[:200], "element": text_id(t),
                            "lineage": "literal" if _contains_literal(ctx, float(num)) else "computed-or-unknown",
                            "p_claim": bool(_P_BEFORE.search(text[max(0, m.start() - 12):m.start()]))})
    return out


_P_BEFORE = re.compile(r"(?:\bp(?:[\s-]?value)?|\bα|\balpha)\s*[=:]?\s*$", re.I)


def value_claims(ctx: Context) -> list[dict]:
    """Claims that can state the reference threshold: a significance claim (``p < 0.01``)
    only when the reference's uncertainty form is a p-value (H14), otherwise it is about the
    test, not the quantity."""
    pform = "p-value" in str(ctx.ref.get("qty.uncertainty.form") or "")
    return [c for c in stated_claims(ctx) if pform or not c["p_claim"]]


def _contains_literal(ctx: Context, v: float) -> bool:
    return any(abs(v - x) <= 1e-9 * max(abs(v), 1.0) for x in ctx.facts.get("code_literals") or [])


def reference_rules(ctx: Context) -> list[dict]:
    """Constant positions of reference-role rules in the stored chart."""
    out = []
    for u in ctx.units():
        if u.get("role") not in ("reference", "reference-series"):
            continue
        for ch, d in (u.get("datum") or {}).items():
            if isinstance(d, (int, float)) and not isinstance(d, bool):
                out.append({"value": float(d), "unit": u["path"], "channel": ch, "source": "datum"})
        for ch, e in (u.get("encoding") or {}).items():
            if isinstance(e, dict) and e.get("field") and u.get("data") and ch in ("x", "y"):
                vals = (ctx.pools.get(f"data:{u['data']}:{e['field']}") or {}).get("values")
                if vals is not None and 0 < len(set(map(float, vals))) <= 3:
                    for v in sorted(set(map(float, vals))):
                        out.append({"value": v, "unit": u["path"], "channel": ch, "source": "data",
                                    "lineage": ctx.lineage(f"data:{u['data']}:{e['field']}")})
    return out


def _orientation_reversed(ctx: Context, code: Optional[str]) -> bool:
    from ..orientation import nl_order
    if not code:
        return False
    return reversed_orders(nl_order(ctx.ref.to_json()), vis_order(code, ctx.ref.get("ref.value")))


def ref_arms(ref: Reference) -> Optional[tuple]:
    """The arms of an ordered two-arm contrast, in reference order (CB-16: the first listed
    arm is the minuend / numerator)."""
    from ..values import cb11_arm_items, cb11_arm_label
    from .executor import ARM_ROLES
    conds = ref.get("conditions")
    for c in conds if isinstance(conds, list) else []:
        if isinstance(c, Cond) and c.role in ARM_ROLES:
            items = cb11_arm_items(c.values, c.attr)
            if items and len(items) == 2:
                return tuple(cb11_arm_label(i, c.attr) for i in items)
    return None


def orientation_state(ctx: Context, code: Optional[str]) -> dict:
    """How the chart's claims are oriented relative to the reference.

    Ordered two-arm contrasts: known only when the root matched plotted contrast cells of
    one orientation (``ctx.orientation``); ``rev`` is None otherwise. Other references keep
    the model-count orientation (``orientation.vis_order``), defaulting to not reversed."""
    arms = ref_arms(ctx.ref)
    if arms is None:
        return {"ordered": False, "rev": _orientation_reversed(ctx, code), "kind": "difference"}
    o = ctx.orientation
    if o is None:
        return {"ordered": True, "rev": None, "kind": None, "arms": list(arms)}
    return {"ordered": True, "rev": o["orientation"] == "reversed", "kind": o["kind"], "arms": list(arms),
            "source": f"root matched {o['kind']} cells ({o['orientation']}) in {o['pool']}"}


def _reflect(v: float, kind: str) -> Optional[float]:
    """A threshold written for the opposite operand order."""
    if kind == "ratio":
        return 1.0 / v if v else None
    return -v


_CMP = {"<": lambda a, b: a < b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b}


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= REL_TOL * max(abs(a), abs(b), 1e-12)


def _holds(cmp_: str, xs: list[float], k: Optional[float]) -> Optional[bool]:
    """Does the comparison hold on the plotted values (informational; v6)?"""
    if k is None:                                   # among cells: != / = over all of them
        if len(xs) < 2 or cmp_ not in ("!=", "="):
            return None
        distinct = all(not _same(a, b) for i, a in enumerate(xs) for b in xs[i + 1:])
        return distinct if cmp_ == "!=" else all(_same(a, xs[0]) for a in xs)
    if cmp_ == "!=":
        return all(not _same(x, k) for x in xs)
    if cmp_ == "=":
        return all(_same(x, k) for x in xs)
    return all(_CMP[cmp_](x, k) for x in xs) if cmp_ in _CMP else None


def _arm_pairs(cells: list[dict], labels: Optional[tuple]) -> list[tuple[float, float]]:
    """(minuend, subtrahend) values of the plotted arm cells, one pair per stratum."""
    if not labels:
        return []
    groups: dict[str, dict] = defaultdict(dict)
    for c in cells:
        parts = c["cell"].split("|")
        arm = next((p[4:] for p in parts if p.startswith("arm=")), None)
        groups["|".join(p for p in parts if not p.startswith("arm="))][arm] = c["value"]
    return [(g[labels[0]], g[labels[1]]) for g in groups.values() if labels[0] in g and labels[1] in g]


FIT_OUTPUTS = {"predict", "get_prediction", "summary_frame"}     # traced model outputs (vis_trace)


def trend_lines(ctx: Context) -> list[dict]:
    """Lines in the stored chart that make a trend over plotted points readable (v6): a line of
    best fit (a Vega-Lite ``regression`` transform, or a line of traced model predictions) or a
    reference line (a reference rule, or a diagonal). A loess smoother is not a fit: its trend
    can be as ambiguous as the points."""
    from ..vis_views import build_view_tree
    spec = getattr(ctx.evidence, "spec", None)
    units = [u for v in build_view_tree(spec).views for u in v.units] if isinstance(spec, dict) and spec else []
    preds = {(r["table"], r["column"]) for r in _lineage_records(ctx.legacy) if str(r["agg"]) in FIT_OUTPUTS}
    out = []
    for u in units:
        el = f"unit:{u.path}"
        reg = next((t for t in u.transforms if isinstance(t, dict) and "regression" in t), None)
        fields = [e.get("field") for c, e in u.encoding.items() if c in ("x", "y") and isinstance(e, dict)]
        if reg is not None:
            out.append({"kind": "fit", "how": f"regression ({reg.get('method', 'linear')})", "element": el})
        elif u.mark in ("line", "rule") and any((u.data, fd) in preds for fd in fields):
            out.append({"kind": "fit", "how": "model prediction", "element": el})
        elif u.role in ("reference", "reference-series"):
            out.append({"kind": "reference", "how": f"{u.mark} at {u.datum_values or 'data'}", "element": el})
        elif u.mark == "line" and _diagonal(ctx, u):
            out.append({"kind": "reference", "how": "diagonal y = x", "element": el})
    return out


def _diagonal(ctx: Context, u) -> bool:
    x, y = (u.encoding.get(c, {}).get("field") if isinstance(u.encoding.get(c), dict) else None for c in ("x", "y"))
    rows = ctx.evidence.tables().get(u.data) or [] if u.data else []
    if not x or not y or not 2 <= len(rows) <= 3:
        return False
    try:
        return all(_same(float(r[x]), float(r[y])) for r in rows)
    except (KeyError, TypeError, ValueError):
        return False


def _trend_recoverable(ctx: Context, cmp_: str, k: Any, claims: list[dict],
                       rules: list[dict]) -> Optional[FieldVerdict]:
    """v6: an association / slope recovered from plotted points. The trend of a point cloud is
    ambiguous and depends on how the points fall, so the comparison is readable only when the
    chart encodes a line of best fit or a reference line; against a non-neutral threshold the
    threshold must also be drawn or stated. Otherwise None (the caller keeps ``unencoded``)."""
    lines = trend_lines(ctx)
    if not lines:
        return None
    rw = ctx.root.witness.data
    num = float(k) if isinstance(k, (int, float)) and not isinstance(k, bool) else None
    among = ctx.ref.among_cells()
    threshold = None
    if not among:
        if num is None:
            return None
        hit = next(({"claim": c} for c in claims if _same(c["value"], num)), None) or \
            next(({"rule": r} for r in rules for s_ in SCALES if _same(r["value"], num * s_)), None)
        if hit is None:
            return None
        threshold = {**hit, "element": hit["claim"]["element"] if "claim" in hit else f"unit:{hit['rule']['unit']}"}
    x = rw.get("recomputed")
    holds = _holds(cmp_, [float(x)], num) if num is not None and x is not None and math.isfinite(float(x)) else None
    kinds = sorted({l["kind"] for l in lines})
    elements = sorted(set(rw.get("elements") or []) | {l["element"] for l in lines}
                      | ({threshold["element"]} if threshold else set()))
    return FieldVerdict("comparator", "realized_recoverable", Witness("recompute", {
        "explanation": f"the comparison '{cmp_}' can be read off the "
                       + " and ".join("line of best fit" if k_ == "fit" else "reference line" for k_ in kinds)
                       + " over the plotted points" + (" and the threshold" if threshold else ""),
        "comparison": "trend line" if among else "threshold", "lines": lines, "reading": rw.get("reading"),
        "recomputed": x, "threshold": threshold, "holds": holds, "elements": elements}), detail=f"holds={holds}")


def comparator_recoverable(ctx: Context, cmp_: str, k: Any, st: dict, claims: list[dict],
                           rules: list[dict]) -> Optional[FieldVerdict]:
    """v6: the comparator can be read off the chart. Every reference cell is plotted under the
    reference analysis set, and every operand of the comparison is in the chart: among cells
    (ref.value ᚦ / NA or the contrast's neutral value) the cells suffice; against a threshold the
    threshold must be drawn (a reference rule) or stated (D1). Whether it holds is recorded,
    not judged. None when not recoverable (the caller keeps ``unencoded``)."""
    f = "comparator"
    root, rc = ctx.root, ctx.root_cells
    if root is not None and root.outcome == "realized_recoverable" and root.witness is not None \
            and "recomputed" in root.witness.data:
        return _trend_recoverable(ctx, cmp_, k, claims, rules)
    if root is None or not root.outcome.startswith("realized_") or not rc:
        return None
    if rc.get("orientation_unknown"):
        return abstain(f, "orientation_unknown", "the chart plots the contrast, but its operand order is not established")
    if not rc["complete"]:
        return None
    num = float(k) if isinstance(k, (int, float)) and not isinstance(k, bool) else None
    neutral = ctx.ref.neutral_value()
    open_k = is_open(k) or k is NA or k is None
    arms = ref_arms(ctx.ref) is not None
    among = ctx.ref.among_cells()
    cells = rc["cells"]
    if not (among or num is not None):
        return None                                 # a computed reference value: not an operand in the chart
    rev = rc["orientation"] == "reversed"
    kind = rc["kind"] or ("ratio" if neutral == 1.0 else "difference")
    threshold = None
    if among:
        if not arms and len(cells) < 2:
            return None                             # one cell and no second operand
    else:
        targets = [_reflect(num, kind) if rev else num] if rc["contrast"] else [num]
        targets = [t for t in targets if t is not None]
        hit = next(({"claim": c} for c in claims for t in targets if _same(c["value"], t)), None) or \
            next(({"rule": r} for r in rules for t in targets for s_ in SCALES if _same(r["value"], t * s_)), None)
        if hit is None:
            return None                             # the threshold is not in the chart
        threshold = {**hit, "element": hit["claim"]["element"] if "claim" in hit else f"unit:{hit['rule']['unit']}"}
    # holds, on the executor values of the plotted cells, in the reference's operand order
    xs = [c["value"] for c in cells]
    if rc["contrast"] and rev:
        xs = [_reflect(x, kind) for x in xs]
    if arms and not rc["contrast"]:                 # arm cells: minuend vs subtrahend per stratum
        pairs = _arm_pairs(cells, ref_arms(ctx.ref))
        if not pairs or (open_k and cmp_ not in ("!=", "=")):
            holds = None                            # no pair plotted, or an open extent
        elif among:
            holds = all(_holds(cmp_, [a], b) for a, b in pairs)          # a - b vs 0  ⟺  a vs b
        else:
            holds = all(_holds(cmp_, [a / b if kind == "ratio" else a - b], num)
                        for a, b in pairs if b or kind != "ratio")
    elif open_k:                                    # cells compared with each other (an open extent: unknown)
        holds = None if rc["contrast"] else _holds(cmp_, xs, None)
    else:                                           # against the neutral value or the threshold
        holds = _holds(cmp_, xs, num)
    elements = sorted(set((root.witness.data.get("elements") or []) if root.witness else [])
                      | ({threshold["element"]} if threshold else set()))
    what = "the plotted cells" + (" and the threshold" if threshold else "")
    return FieldVerdict(f, "realized_recoverable", Witness("recompute", {
        "explanation": f"the comparison '{cmp_}' can be read off {what}",
        "comparison": "threshold" if threshold else "among cells",
        "operands": [{"cell": c["cell"], "plotted": c["plotted"]} for c in cells[:24]],
        "n_cells": len(cells), "contrast": rc["contrast"], "orientation": rc["orientation"] or None,
        "threshold": threshold, "holds": holds, "elements": elements}), detail=f"holds={holds}")


def check_reference(ctx: Context, code: Optional[str] = None) -> list[FieldVerdict]:
    """ref.value / comparator: realized only by an explicit witness (a stated claim, or a
    reference rule at the value). Exempt from the lineage gate (project decision): a
    threshold necessarily comes from the hypothesis; its lineage is recorded.

    Orientation: for an ordered two-arm contrast a claim is about one operand order. When
    the chart's order is unknown, a claim that would realize the field is not a witness
    (``abstain(orientation_unknown)``); when it is reversed, claims are read reflected and a
    claim restating the reference literally is a claim about the opposite contrast."""
    out = []
    k = ctx.ref.get("ref.value")
    cmp_ = ctx.ref.get("comparator")
    claims = value_claims(ctx)
    st = orientation_state(ctx, code)
    unknown = st["ordered"] and st["rev"] is None
    rev = bool(st["rev"])
    kind = st["kind"] or "difference"
    rules = reference_rules(ctx)
    search = Witness("search", {"explanation": "no stated claim or reference rule in the chart",
                                "claims": claims[:6], "rules": rules[:6]})
    orient = {k_: v for k_, v in st.items() if v is not None}

    def eq(a, b):
        return a is not None and b is not None and abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1.0)

    num = float(k) if isinstance(k, (int, float)) and not isinstance(k, bool) else None
    symmetric_k = num == 0 and kind == "difference"        # 0 reads the same either way round

    f = "ref.value"
    if f in ctx.ref.issues:
        out.append(abstain(f, "reference_invalid", ctx.ref.issues[f]))
    elif is_open(k):
        out.append(abstain(f, "open_slot", "see the slot row"))
    elif num is not None:
        if not st["ordered"]:
            targets = [(num, False)] + ([(-num, True)] if rev else [])
        elif unknown or symmetric_k or not rev:
            targets = [(num, False)]
        else:
            targets = [(_reflect(num, kind), True)]
        if unknown and not symmetric_k:                     # either reading would do: not a witness
            either = [num, -num] + ([1.0 / num] if num else [])
            hit = next((c for c in claims for t in either if eq(c["value"], t)), None) or \
                next((r for r in rules for t in either for s in SCALES if eq(r["value"], t * s)), None)
            if hit is not None:
                out.append(abstain(f, "orientation_unknown",
                                   f"the chart states {hit.get('value')} but its operand order for "
                                   f"{st['arms']} is not established"))
                targets = []
        c_hits = [(c, refl) for c in claims for t, refl in targets if eq(c["value"], t)]
        r_hits = [(r, refl, s) for r in rules for t, refl in targets for s in SCALES if eq(r["value"], t * s)]
        t_hits = [text_id(t) for t in ctx.texts() for tv, _ in targets if _num_in_text(tv, t.get("text", ""))]
        literal_rev = [c for c in claims if st["ordered"] and rev and not symmetric_k and eq(c["value"], num)]
        if not targets:
            pass
        elif c_hits or r_hits:
            hit = {"claim": c_hits[0][0], "reflected": c_hits[0][1]} if c_hits else \
                {"rule": r_hits[0][0], "reflected": r_hits[0][1], "scale": r_hits[0][2]}
            hit["elements"] = sorted({c["element"] for c, _ in c_hits} | {f"unit:{r['unit']}" for r, _, _ in r_hits}
                                     | set(t_hits if r_hits else []))
            if orient.get("ordered"):
                hit["orientation"] = orient
            out.append(FieldVerdict(f, "realized_asserted", Witness("claim", hit)))
        elif literal_rev:
            out.append(FieldVerdict(f, "contradicted", Witness("claim", {
                "explanation": "the chart states the reference threshold for the opposite operand order",
                "claim": literal_rev[0], "reference": k, "orientation": orient,
                "elements": [literal_rev[0]["element"]]})))
        elif len(claims) == 1 and claims[0]["op"] in ("<", "<=", ">", ">=") and claims[0]["value"] != 0 \
                and not unknown:
            out.append(FieldVerdict(f, "contradicted", Witness("claim", {
                "explanation": "the chart states a different threshold", "claim": claims[0], "reference": k,
                "reflected_allowed": rev, "elements": [claims[0]["element"]]})))
        else:
            out.append(FieldVerdict(f, "unencoded", search))
    elif k is NA:
        out.append(abstain(f, "reference_not_applicable"))
    else:
        out.append(abstain(f, "non_numeric_reference", str(k)))

    f = "comparator"
    if f in ctx.ref.issues:
        out.append(abstain(f, "reference_invalid", ctx.ref.issues[f]))
    elif is_open(cmp_):
        out.append(abstain(f, "open_slot", "see the slot row"))
    elif isinstance(cmp_, str) and cmp_ in _MIRROR:
        at = (lambda c, v: num is None or eq(c["value"], v))
        directional = cmp_ not in ("=", "!=") or not symmetric_k
        if not st["ordered"]:
            ok = [c for c in claims if at(c, num) and c["op"] == cmp_]
            ok += [c for c in claims if rev and (num is None or eq(c["value"], -num)) and c["op"] == _MIRROR[cmp_]]
            contra = [c for c in claims if num is not None and (eq(c["value"], num) or (rev and eq(c["value"], -num)))]
        elif unknown and directional:
            either = [c for c in claims if num is None or any(eq(c["value"], t) for t in
                                                                ([num, -num] + ([1.0 / num] if num else [])))]
            either = [c for c in either if c["op"] in (cmp_, _MIRROR[cmp_])]
            if either:
                out.append(abstain(f, "orientation_unknown",
                                   f"the chart states '{either[0]['op']} {either[0]['value']:g}' but its operand "
                                   f"order for {st['arms']} is not established"))
            ok, contra = [], (None if either else [])        # None: the abstain row is already out
        elif not rev or not directional:
            ok = [c for c in claims if at(c, num) and c["op"] == cmp_]
            contra = [c for c in claims if num is not None and eq(c["value"], num)]
        else:                                               # reversed: read claims reflected
            r_num = _reflect(num, kind) if num is not None else None
            ok = [c for c in claims if (num is None or eq(c["value"], r_num)) and c["op"] == _MIRROR[cmp_]]
            contra = [c for c in claims if (num is None or eq(c["value"], num)) and c["op"] == cmp_ and
                      not symmetric_k]                      # the reference claim, about the opposite contrast
            contra += [c for c in claims if num is not None and eq(c["value"], r_num) and c["op"] != _MIRROR[cmp_]]
        if contra is None:
            pass
        elif ok:
            data = {"claim": ok[0], "reflected": ok[0]["op"] != cmp_, "elements": [ok[0]["element"]]}
            if orient.get("ordered"):
                data["orientation"] = orient
            out.append(FieldVerdict(f, "realized_asserted", Witness("claim", data)))
        elif contra:
            out.append(FieldVerdict(f, "contradicted", Witness("claim", {
                "explanation": "the chart states a different comparator for the reference value"
                + (" (operand order reversed)" if st["ordered"] and rev else ""),
                "claim": contra[0], "reference": cmp_, "elements": [contra[0]["element"]],
                **({"orientation": orient} if orient.get("ordered") else {})})))
        else:
            out.append(comparator_recoverable(ctx, cmp_, k, st, claims, rules) or FieldVerdict(f, "unencoded", search))
    else:
        out.append(abstain(f, "reference_not_applicable" if cmp_ in (NA, None) else "non_standard_comparator",
                           str(cmp_)))
    return _neutral_ref_value(out, k)


def _neutral_ref_value(out: list[FieldVerdict], k: Any) -> list[FieldVerdict]:
    """v6: a neutral ref.value (0 for a difference / association, 1 for a ratio) is the point at
    which the cells are compared with each other; when that comparison can be read off the
    plotted cells (comparator ``realized_recoverable`` among cells), so can the value."""
    by = {v.field_id: v for v in out}
    rv, cmp_v = by.get("ref.value"), by.get("comparator")
    if rv is None or rv.outcome != "unencoded" or cmp_v is None or cmp_v.outcome != "realized_recoverable" \
            or cmp_v.witness.data.get("comparison") not in ("among cells", "trend line"):
        return out
    rec = FieldVerdict("ref.value", "realized_recoverable", Witness("recompute", {
        "explanation": f"{_fmt(k)} is the neutral point of the comparison; the comparison can be read off "
                       "the chart",
        "comparison": cmp_v.witness.data["comparison"], "neutral": k, "comparator_witness": cmp_v.witness.id,
        "elements": cmp_v.witness.data.get("elements") or []}), detail=f"neutral {_fmt(k)}")
    return [rec if v is rv else v for v in out]


# ── entry point ───────────────────────────────────────────────────────────────


def verify(facts: dict, evidence, reference: Reference, lf, schema: dict, *, code: Optional[str] = None,
           exec_cache=None, dataset_fp: str = "") -> list[FieldVerdict]:
    """One verdict per verified field and per open slot for one (artifact, reference) pair."""
    from .specialize import detect_slots

    ctx = Context(facts, evidence, reference, lf, schema, exec_cache, dataset_fp)
    ctx.code = code
    if facts.get("error"):
        return [abstain(f, "no_artifact", facts["error"]) for f in VERIFIED_FIELDS]
    if "_parse" in reference.issues:
        return [abstain(f, "reference_invalid", reference.issues["_parse"]) for f in VERIFIED_FIELDS]
    verdicts: list[FieldVerdict] = []
    try:
        verdicts += check_root_and_conditions(ctx)
    except Exception as e:                                # a verifier bug must not hide other fields
        verdicts += [abstain("qty.root", "verifier_error", repr(e)[:200]),
                     abstain("conditions", "verifier_error", repr(e)[:200])]
    ctx.root = next((v for v in verdicts if v.field_id == "qty.root"), None)
    for name, fn in (("qty.model", lambda: [check_model(ctx)]), ("qty.uncertainty", lambda: check_uncertainty(ctx)),
                     ("ref.value", lambda: check_reference(ctx, code)),
                     ("types", lambda: check_types(ctx, verdicts)), ("slot", lambda: detect_slots(ctx))):
        try:
            verdicts += fn()
        except Exception as e:
            verdicts.append(abstain(f"verifier:{name}", "verifier_error", repr(e)[:200]))
    return compose_slots(verdicts)


# ── qty.type / ref.type / event.partition (v7) ────────────────────────────────

_ASSOCIATION_READINGS = {"PEARSON", "SPEARMAN", "OLS_SLOPE"}
_KIND = {"diff": "difference", "ratio": "ratio"}
_INEQUALITY = {">", "<", ">=", "<=", "!="}
PARTITIONS = ("single", "omnibus", "pairwise", "stratified")     # codebook.PARTITIONS
MAX_PAIRWISE_GROUPS = 60


def check_types(ctx: Context, verdicts: list[FieldVerdict]) -> list[FieldVerdict]:
    """v7: the descriptive fields, read off the evidence the other checks collected."""
    by = {v.field_id: v for v in verdicts}
    return [check_qty_type(ctx), check_ref_type(ctx, by.get("ref.value")),
            check_event_partition(ctx, by.get("conditions"))]


def _root_elements(ctx: Context) -> list[str]:
    w = ctx.root.witness if ctx.root is not None else None
    return list((w.data.get("elements") or []) if w is not None else [])


def _root_not_realized(f: str, ctx: Context) -> FieldVerdict:
    r = ctx.root
    why = "no qty.root verdict" if r is None else f"qty.root {r.outcome}" + (f" ({r.reason})" if r.reason else "")
    return abstain(f, "root_not_realized", why)


def _ref_kind(qty_type: Any) -> Optional[str]:
    """level | association | distribution | difference | ratio (the outer contrast decides)."""
    t = str(qty_type or "").strip().lower()
    if not t or is_marker(qty_type):
        return None
    if t.endswith("contrast"):
        return _KIND.get(t.split("-")[0])
    return t if t in ("level", "association", "distribution") else None


def _root_contrast_op(q: Optional[RefQuery]) -> Optional[str]:
    """``a - b`` / ``a / b`` written in the root itself (no arms): the contrast kind it computes."""
    from ..values import BinOp, parse_expr
    if q is None or q.arms is not None:
        return None
    node = parse_expr(q.root)
    return _KIND.get({"-": "diff", "/": "ratio"}.get(getattr(node, "op", None), "")) if isinstance(node, BinOp) else None


def check_qty_type(ctx: Context) -> FieldVerdict:
    f = "qty.type"
    want = _ref_kind(ctx.ref.get("qty.type"))
    if f in ctx.ref.issues:
        return abstain(f, "reference_invalid", ctx.ref.issues[f])
    if want is None:
        return abstain(f, "reference_invalid", f"qty.type {ctx.ref.get('qty.type')!r} not in the vocabulary")
    root, m = ctx.root, ctx.root_match
    if root is None or root.outcome not in ("realized_asserted", "realized_recoverable"):
        if want == "level":
            contra = _level_shown_as_contrast(ctx)
            if contra is not None:
                return contra
        return _root_not_realized(f, ctx)
    elements = _root_elements(ctx)

    def ok(outcome: str, explanation: str, detail: str = "", **extra) -> FieldVerdict:
        return FieldVerdict(f, outcome, Witness("type", {"reference": ctx.ref.get("qty.type"), "kind": want,
                                                          "explanation": explanation, "root_witness": root.witness.id,
                                                          "elements": elements, **extra}), detail=detail)

    if root.witness.kind == "lineage":                        # depicted root (DISTRIBUTION / bare column)
        dist = uncertainty_evidence(ctx)["shown"]["distribution_units"]
        if want == "distribution" and dist:
            return ok("realized_recoverable", "a distribution mark shows the depicted root",
                      elements=sorted(set(elements) | {f"unit:{p}" for p in dist}))
        return abstain(f, "depicted_root", f"depicted root; reference kind {want}")
    if "recomputed" in root.witness.data:                     # association recovered from plotted points
        lines = trend_lines(ctx)
        if want == "association" and lines:
            return ok("realized_recoverable", "the association is readable from a trend line over the points",
                      lines=lines, elements=sorted(set(elements) | {x["element"] for x in lines}))
        if want == "association":
            return FieldVerdict(f, "unencoded", Witness("search", {
                "explanation": "points only: no line of best fit or reference line makes the trend readable",
                "elements": elements}))
        return abstain(f, "recovered_root", f"root recovered from points; reference kind {want}")
    if m is None:
        return abstain(f, "root_not_realized", f"qty.root {root.outcome} without a value match")

    reading = str(m.get("reading") or "")
    kinds = sorted(set(m.get("contrast_kinds") or []) if m.get("contrast") else set(ctx.contrast_kinds))
    own_op = _root_contrast_op(ctx.root_query)
    shown = kinds or ([own_op] if own_op else [])
    extra = {"reading": reading, "contrast_cells": bool(m.get("contrast")), "kinds_shown": shown,
             "config": m.get("config")}
    if want in ("difference", "ratio"):
        if want in shown:
            return ok("realized_asserted", f"the chart plots the {want} itself", **extra)
        if shown:
            return ok("contradicted", f"the chart plots the {shown[0]}, not the {want}",
                      detail=f"{'/'.join(shown)} shown, {want} expected", **extra)
        missing = _unplotted_operands(ctx)
        if missing:
            return FieldVerdict(f, "unencoded", Witness("search", {
                "explanation": f"neither the {want} nor all of its operands are plotted", "missing": missing[:6],
                "elements": elements, **extra}), detail=f"operand(s) not plotted: {', '.join(missing[:3])}")
        return ok("realized_recoverable", f"the chart plots the operands; the {want} can be computed from them",
                  detail="operands only", **extra)
    if want == "level":
        if m.get("contrast") or own_op:
            return ok("contradicted", "the chart plots contrasts, not the levels",
                      detail=f"{'/'.join(shown)} shown, level expected", **extra)
        return ok("realized_asserted", "the chart plots the levels", **extra)
    if want == "association":
        if reading in _ASSOCIATION_READINGS:
            return ok("realized_asserted", f"the chart shows the association ({reading})", **extra)
        return ok("realized_recoverable", "the chart plots group levels; the association across groups can be read "
                                          "off them", detail="group levels", **extra)
    return ok("realized_asserted", "the chart shows the reference quantity", **extra)    # distribution


def _unplotted_operands(ctx: Context) -> list[str]:
    """Operand cells (the reference's primary cells, every reading: aggregate arms are separate
    readings) that no shown pool plots specifically (found, with a chance rate below ALPHA)."""
    res = ctx.ref_res
    if res is None or res.status != "ok":
        return ["(reference not executed)"]
    out = []
    for c in res.cells:
        if c.derived or not math.isfinite(c.value) or c.value == 0:
            continue
        if not any(locate(p, c.value) is not None and chance(p, c.value) < ALPHA for p in ctx.pools.values()):
            out.append(_cell_key(c))
    return out


def _level_shown_as_contrast(ctx: Context) -> Optional[FieldVerdict]:
    """A level reference whose cells are not plotted, while differences / ratios between them
    are (computed here from the reference execution, every ordered pair, both kinds)."""
    from .executor import _contrasts
    res = ctx.ref_res
    if res is None or res.status != "ok":
        return None
    by_agg = defaultdict(list)
    for c in res.cells:
        if not c.derived:
            by_agg[c.agg].append(c)
    for agg, cells in sorted(by_agg.items()):
        if not 2 <= len(cells) <= MAX_PAIRWISE_GROUPS:
            continue
        targets = []
        for i, a in enumerate(cells):
            for b in cells[i + 1:]:
                for v, kind, orient in _contrasts(a.value, b.value):
                    a_, b_ = (a, b) if orient == "primary" else (b, a)
                    targets.append((f"{kind}:{_cell_key(a_)}|{_cell_key(b_)}", v))
        m = match_pools(targets, ctx.pools)
        if m is not None:
            kinds = sorted({x["cell"].split(":")[0] for x in m["matched"]})
            return _gate(ctx, "qty.type", "contradicted", Witness("value_match", {
                "explanation": "the chart plots contrasts between the reference cells, not the cells (levels)",
                "reading": agg, "kinds_shown": kinds, "pool": m["pool"], "hits": m["hits"], "n": m["n"],
                "tail": m["tail"], "matched": m["matched"]}), m["pool"],
                detail=f"{'/'.join(kinds)} between cells shown, level expected", matched=m["matched"])
    return None


def _referent_elements(ctx: Context) -> list[dict]:
    """Referent elements in the stored chart with their lineage (literal | computed | unknown):
    reference rules (data rules from their pool's lineage; datum rules literal when the value
    is a script literal) and stated inequality claims (``>= 0.10``; a statistic reported with
    ``=`` is not a referent)."""
    own = _quantity_values(ctx)
    out = []
    for r in reference_rules(ctx):
        if any(_same(r["value"], x) for x in own):
            continue                                    # a rule at an estimate marks the quantity, not a referent
        if r["source"] == "data":
            lin = r.get("lineage") or "unknown"
        else:
            lin = "literal" if _contains_literal(ctx, r["value"]) else ctx.lineage("const:datum")
        out.append({"element": f"unit:{r['unit']}", "value": r["value"], "lineage": lin, "kind": "rule"})
    for c in value_claims(ctx):
        if c["op"] in _INEQUALITY and not any(_same(c["value"], x) for x in own):
            out.append({"element": c["element"], "value": c["value"], "kind": "claim", "text": c["text"][:120],
                        "lineage": "literal" if c["lineage"] == "literal" else "unknown"})
    return out


def _quantity_values(ctx: Context) -> list[float]:
    """The quantity's own values: every reference cell (levels and contrasts) and the plotted
    values the root matched."""
    vals = [c.value for c in (ctx.ref_res.cells if ctx.ref_res is not None and ctx.ref_res.status == "ok" else [])]
    vals += [float(x["plotted"]) for x in (ctx.root_match or {}).get("matched") or [] if x.get("plotted") is not None]
    return [v for v in vals if math.isfinite(v)]


def _at_ref_value(ctx: Context, els: list[dict]) -> set[str]:
    """Referent elements at a numeric ref.value k, read under either operand order (k, -k, 1/k;
    rules at any scale, claims as stated): which element is the referent does not depend on
    the orientation, only the reading of the claim does."""
    k = ctx.ref.get("ref.value")
    if not isinstance(k, (int, float)) or isinstance(k, bool) or not math.isfinite(k):
        return set()
    targets = [k, -k] + ([1.0 / k] if k else [])
    out = set()
    for e in els:
        scales = SCALES if e["kind"] == "rule" else (1.0,)
        if any(_same(e["value"], t * s) for t in targets for s in scales):
            out.add(e["element"])
    return out


def check_ref_type(ctx: Context, ref_value: Optional[FieldVerdict]) -> FieldVerdict:
    f = "ref.type"
    want = str(ctx.ref.get("ref.type") or "").strip().lower()
    if f in ctx.ref.issues:
        return abstain(f, "reference_invalid", ctx.ref.issues[f])
    if want not in ("threshold", "computed", "absent"):
        return abstain(f, "reference_invalid", f"ref.type {ctx.ref.get('ref.type')!r} not in the vocabulary")
    els = _referent_elements(ctx)
    if ctx.root is None or ctx.root.outcome not in ("realized_asserted", "realized_recoverable"):
        # the quantity's plotted values are unknown: a computed rule may mark the estimate itself
        held = [e for e in els if e["lineage"] != "literal"]
        els = [e for e in els if e["lineage"] == "literal"]
        if held and not els:
            return abstain(f, "root_not_realized", f"computed referent candidates {sorted({e['element'] for e in held})[:3]} "
                                                   "may mark the quantity (qty.root not realized)")
    context = []
    at = _at_ref_value(ctx, els)
    if at:
        # the elements at the reference value (either operand order) are the referent; other
        # rules / claims are context
        context = sorted({e["element"] for e in els if e["element"] not in at})
        els = [e for e in els if e["element"] in at]
    ids = sorted({e["element"] for e in els})

    def w(kind: str, explanation: str, **extra) -> Witness:
        return Witness(kind, {"reference": want, "explanation": explanation, "referents": els[:8],
                              "elements": ids, **({"context": context} if context else {}), **extra})

    if want == "absent":
        if not els:
            return FieldVerdict(f, "realized_asserted", w("search", "the reference has no referent and the chart "
                                                                    "draws or states none"), detail="confirmed absent")
        return FieldVerdict(f, "added", w("search", "the reference has no referent; the chart draws or states one",
                                          where="chart", what=ids), detail=", ".join(ids[:3]))
    fixed = [e for e in els if e["lineage"] == "literal"]
    computed = [e for e in els if e["lineage"] == "computed"]
    match, other = (fixed, computed) if want == "threshold" else (computed, fixed)
    if match:
        return FieldVerdict(f, "realized_asserted", w("lineage", f"a {'fixed' if want == 'threshold' else 'computed'}"
                                                                 " referent is drawn or stated",
                                                     elements=sorted({e["element"] for e in match})))
    if other:
        return FieldVerdict(f, "contradicted", w("lineage", f"the chart's referent is {'computed' if want == 'threshold' else 'a fixed literal'}, "
                                                            f"the reference's is {want}",
                                                elements=sorted({e["element"] for e in other})),
                            detail=f"{'computed' if want == 'threshold' else 'threshold'} shown, {want} expected")
    if els:
        return abstain(f, "lineage_unknown", f"referent elements {ids[:3]} have no traced lineage")
    if ref_value is not None and ref_value.outcome == "realized_recoverable" and "neutral" in (ref_value.detail or ""):
        return FieldVerdict(f, "realized_recoverable", Witness("recompute", {
            "reference": want, "explanation": "the neutral threshold is the point at which the plotted cells are "
                                              "compared (see ref.value)", "ref_value_witness": ref_value.witness.id,
            "elements": list(ref_value.witness.data.get("elements") or [])}), detail=ref_value.detail)
    return FieldVerdict(f, "unencoded", w("search", "no referent is drawn or stated"))


def check_event_partition(ctx: Context, cond: Optional[FieldVerdict]) -> FieldVerdict:
    f = "event.partition"
    want = str(ctx.ref.get("event.partition") or "").strip().lower()
    if f in ctx.ref.issues:
        return abstain(f, "reference_invalid", ctx.ref.issues[f])
    if want not in PARTITIONS:
        return abstain(f, "reference_invalid", f"event.partition {ctx.ref.get('event.partition')!r} not in the vocabulary")
    root, m = ctx.root, ctx.root_match
    if root is not None and root.witness is not None and root.witness.kind == "lineage":
        return abstain(f, "depicted_root", "depicted root: no cells to count")
    if root is None or root.outcome not in ("realized_asserted", "realized_recoverable") or m is None:
        return _root_not_realized(f, ctx)
    config = m.get("config")
    relaxed = cond.witness.data.get("relaxation") if cond is not None and cond.witness is not None and \
        cond.witness.kind == "relaxation" else None
    elements = _root_elements(ctx)
    groups = [g.describe() for g in (ctx.root_query.groups if ctx.root_query else [])]

    def v(outcome: str, explanation: str, detail: str = "", **extra) -> FieldVerdict:
        return FieldVerdict(f, outcome, Witness("type", {"reference": want, "explanation": explanation,
                                                          "config": config, "coverage": m.get("coverage"),
                                                          "groups": groups, "root_witness": root.witness.id,
                                                          "elements": elements, **extra}), detail=detail)

    if config == FINER:
        return v("added", "the chart splits the reference cells further", detail="finer partition", where="chart",
                 what=["finer partition"])
    if want == "single":
        return v("realized_asserted", "the chart shows the single comparison")
    # omnibus / pairwise / stratified: a claim over every partition cell (across, every pair, each stratum)
    if config == "pool groups" or relaxed == "pool groups":
        return v("contradicted", "the chart pools the partition cells into one", detail="groups pooled")
    complete = (ctx.root_cells or {}).get("complete") if config == "reference" else m.get("coverage") == 1.0
    if complete:
        return v("realized_asserted", "every partition cell is plotted")
    return v("unencoded", "not every partition cell is plotted", detail=f"coverage {m.get('coverage')}")


# ── open slots composed into their field (v6) ─────────────────────────────────

_SLOT_PARENT = re.compile(r"slot:([\w.]+?)(?:\[|\.underspecified|$)")


def slot_parent(slot_id: str) -> str:
    return _SLOT_PARENT.match(slot_id).group(1)


def compose_slots(verdicts: list[FieldVerdict]) -> list[FieldVerdict]:
    """One verdict per field: an open slot is part of its field's invariant (v6).

    Whole-field slot (the field row defers with ``abstain(open_slot)``): kept open →
    ``realized_asserted``, specialized → ``added`` (same ``where``), undecided → the slot's
    abstention. Partial slot (``!=`` direction, ᚦ breakpoint, model param, ``modeled,
    underspecified``): the field's own verdict, raised to ``added`` when a slot was specialized
    unless it is contradicted / asserted_unsupported / abstained. Slot rows stay as evidence."""
    slots: dict[str, list[FieldVerdict]] = {}
    for v in verdicts:
        if v.field_id.startswith("slot:"):
            slots.setdefault(slot_parent(v.field_id), []).append(v)
    out = []
    for v in verdicts:
        mine = slots.get(v.field_id) if not v.field_id.startswith(("slot:", "verifier:")) else None
        out.append(_compose(v, mine) if mine else v)
    return out


def _fmt(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(map(_fmt, value))
    return f"{value:g}" if isinstance(value, float) else str(value)


def _compose(v: FieldVerdict, slots: list[FieldVerdict]) -> FieldVerdict:
    f = v.field_id
    if v.outcome == "abstain" and v.reason == "open_slot":
        s = slots[0]
        data = {**(s.witness.data if s.witness else {}), "slot": s.field_id}
        if s.outcome == "specialized":
            value = data.get("value")
            where = data.get("where")
            return FieldVerdict(f, "added", Witness("commitment", {
                **data, "explanation": f"the reference leaves {f} open; the "
                + ("chart" if where == "chart" else "script") + f" commits to {_fmt(value)}"}),
                detail=_fmt(value))
        if s.outcome == "left_open":
            return FieldVerdict(f, "realized_asserted", Witness("search", {
                **data, "elements": data.get("elements") or [],
                "explanation": f"kept open: the reference leaves {f} open and the artifact commits to no value"}),
                detail="kept open")
        return abstain(f, s.reason, s.detail)
    if v.outcome in ("contradicted", "asserted_unsupported", "abstain"):
        return v
    spec = [s for s in slots if s.outcome == "specialized"]
    if not spec:
        return v
    where = "chart" if any(s.witness.data.get("where") == "chart" for s in spec) else "code_only"
    elements = set((v.witness.data.get("elements") or []) if v.witness else [])
    for s in spec:
        elements |= set(s.witness.data.get("elements") or [])
    values = [s.witness.data.get("value") for s in spec]
    return FieldVerdict(f, "added", Witness("commitment", {
        "explanation": f"the reference leaves part of {f} open; the "
        + ("chart" if where == "chart" else "script") + " commits to " + ", ".join(map(_fmt, values)),
        "where": where, "concrete": {"outcome": v.outcome, "witness_id": v.witness.id if v.witness else None,
                                     "detail": v.detail or None},
        "slots": [{"slot": s.field_id, **s.witness.data} for s in spec],
        "elements": sorted(elements)}), detail=", ".join(map(_fmt, values)))
