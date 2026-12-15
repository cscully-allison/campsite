"""VisFacts: the persisted evidence layer for verification (verification plan, phase 3).

One record per artifact under ``results/<run>/verification/facts/<cond>/<hyp>.json``:

  - ``schema_version``, ``run_id``, ``hyp_id``, ``condition``;
  - ``hashes``: sha256 of ``visualization.py`` and of the on-disk spec file, and a
    dataset fingerprint (sha256 of the parquet footer + row count). Verification
    reads only this store; a record is rebuilt only when a hash changes;
  - ``legacy``: the tracer / spec-reader facts (``vis_facts.build_vis_facts``: views,
    dataset lineage, plotted fields, events, traced tests, static facts), unchanged so
    the legacy extractors can still read them;
  - ``calls``: traced tests and models with their family (``families.call_family``);
  - ``text_numbers``: numbers in titles / subtitles / text marks, with the displayed
    precision taken from the string;
  - ``tables``: the spec's data tables (rows, columns, numeric columns) and
    ``pools_index``: one value pool per table field / constant / text source;
  - ``computed``: the computed pool (rev. 2, A3): every number the traced script
    computed, by lineage family (metadata here; values in ``<hyp>.computed.npz`` next to
    the record, which is evidence, not cache). Printed / logged values are in it; they
    never enter a shown pool (D1: only the chart counts as shown);
  - ``code_literals``: the script's numeric constants;
  - ``shown``: the stored chart's views / units / texts (``vis_views`` over the on-disk
    spec). Everything the reader sees is judged from this (D1); the legacy ``views`` are
    built from the executed spec and only explain how values arose;
  - ``pool_lineage``: per shown pool, ``computed | literal | unknown`` (A2), with
    per-value statuses for text / constant pools;
  - ``reproducibility``: does the current data reproduce the stored spec?
    ``reproducible`` | ``irreproducible`` (with a constant-factor detail) | ``sampled``
    (traced on a row sample, not comparable) | ``unknown`` (not traced / render failed).

The spec itself is the evidence for plotted values (stored specs embed up to ~300 MB of
rows), so value pools and plotted tables are *derived* from the hashed on-disk spec by
``SpecEvidence`` and cached as ``verification/cache/pools/<spec_sha>.npz`` (regenerable).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..vis_facts import DEFAULT_SAMPLE
from .families import INTERVAL_CALLS, call_family

SCHEMA_VERSION = 3
# unit scalings allowed when matching values (the executor reports durations in seconds;
# pandas' to_numeric on a timedelta gives ns)
SCALES = (1.0, 100.0, 0.01, 60.0, 1 / 60, 3600.0, 1 / 3600, 86400.0, 1 / 86400, 1000.0, 1e-3,
          1e6, 1e9, 1e9 / 60, 1e9 / 3600, 1e9 / 86400)
LINEAGE_STATUSES = ("computed", "literal", "unknown")
LINEAGE_SAMPLE = 2000                 # values checked per text / constant pool
SPEC_FILES = ("vega_lite.json", "vega_lite_baked.json")
_NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")
COND_BASE = {"vis_c1": "ir", "vis_c2": "no_ir"}


# ── hashing ───────────────────────────────────────────────────────────────────


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_fingerprint(name: str) -> dict:
    """Cheap content fingerprint of the dataset's parquet file: its footer + row count."""
    import polars as pl

    from .executor import dataset_path
    path = Path(dataset_path(name))
    with open(path, "rb") as f:
        f.seek(-8, 2)
        tail = f.read(8)
        footer_len = int.from_bytes(tail[:4], "little")
        f.seek(-(8 + footer_len), 2)
        footer = f.read(footer_len)
    n_rows = pl.scan_parquet(path).select(pl.len()).collect().item()
    return {"name": name, "sha256": hashlib.sha256(footer).hexdigest(), "n_rows": int(n_rows)}


def spec_file(art: Path) -> Optional[Path]:
    """The on-disk spec the artifact was rendered as (the first non-empty one with data)."""
    best = None
    for n in SPEC_FILES:
        p = art / n
        if not p.exists():
            continue
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(s, dict) and spec_tables(s):
            return p
        best = best or (p if s else None)
    return best


# ── spec tables, pools, text numbers ──────────────────────────────────────────


def _walk(x, fn, key=None):
    fn(x, key)
    if isinstance(x, dict):
        for k, v in x.items():
            _walk(v, fn, k)
    elif isinstance(x, list):
        for v in x:
            _walk(v, fn, key)


def spec_tables(spec: dict) -> dict[str, list]:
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


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) and v != 0 else None          # zero identifies nothing


def _rounded(text: str) -> Optional[tuple[float, float]]:
    """(value, half-width) of a displayed number; at least two significant digits."""
    v = float(text)
    d = len(text.split(".")[1]) if "." in text and "e" not in text.lower() else 0
    if v == 0 or d > 3 or abs(v) * 10 ** d < 10:
        return None
    return v, 0.5 * 10 ** -d


def build_pools(spec: dict) -> dict[str, dict]:
    """Value pools, one per source: ``data:<table>:<field>`` (exact), ``text:<table>:<field>``
    (rounded numbers in string cells), ``const:datum`` (reference rules), ``text:spec``
    (titles / text) and ``agg:<table>:<agg>(<field>)[|<key>]`` (aggregates the chart
    computes from raw rows). Each pool: ``{"kind", "values", "halfwidth"}``."""
    pools: dict[str, dict] = {}

    def exact(pid, vals):
        vals = [x for x in (_num(v) for v in vals) if x is not None]
        if vals:
            p = pools.setdefault(pid, {"kind": "exact", "values": [], "halfwidth": []})
            p["values"].extend(vals)

    def rounded(pid, texts):
        p = None
        for t in texts:
            r = _rounded(t)
            if r:
                p = p or pools.setdefault(pid, {"kind": "rounded", "values": [], "halfwidth": []})
                p["values"].append(r[0])
                p["halfwidth"].append(r[1])

    tables = spec_tables(spec)
    for name, rows in tables.items():
        cols: dict[str, list] = {}
        texts: dict[str, list] = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            for k, v in r.items():
                if isinstance(v, str):
                    texts.setdefault(k, []).extend(_NUM_RE.findall(v))
                else:
                    cols.setdefault(k, []).append(v)
        for k, vals in cols.items():
            exact(f"data:{name}:{k}", vals)
        for k, ts in texts.items():
            rounded(f"text:{name}:{k}", ts)

    consts, spec_texts = [], []

    def constants(x, key):
        if key in ("datum", "value") and isinstance(x, (int, float)):
            consts.append(x)
        if key in ("title", "text", "subtitle"):
            for s in (x if isinstance(x, list) else [x]):
                if isinstance(s, str):
                    spec_texts.extend(_NUM_RE.findall(s))
    _walk({k: v for k, v in spec.items() if k != "datasets"}, constants)
    exact("const:datum", consts)
    rounded("text:spec", spec_texts)

    if _has_spec_aggregate(spec):
        import pandas as pd
        for name, rows in tables.items():
            if not rows or not isinstance(rows[0], dict):
                continue
            df = pd.DataFrame(rows)
            num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
            nom = [c for c in df.columns if c not in num and df[c].nunique() <= 100]
            exact(f"agg:{name}:count()", [len(df)])
            for key in nom:
                exact(f"agg:{name}:count()|{key}", df.groupby(key).size().tolist())
            for c in num:
                for agg in ("median", "mean", "sum", "min", "max"):
                    exact(f"agg:{name}:{agg}({c})", [getattr(df[c], agg)()])
                    for key in nom:
                        exact(f"agg:{name}:{agg}({c})|{key}", getattr(df.groupby(key)[c], agg)().tolist())
    for p in pools.values():
        order = np.argsort(p["values"])
        p["values"] = np.asarray(p["values"], dtype=float)[order]
        p["halfwidth"] = np.asarray(p["halfwidth"], dtype=float)[order] if p["halfwidth"] else np.zeros(0)
    return pools


def text_numbers(spec: dict, legacy: Optional[dict] = None) -> list[dict]:
    out = []
    texts = [(t.get("source", ""), t.get("text", "")) for t in ((legacy or {}).get("views") or {}).get("texts") or []]

    def collect(x, key):
        if key in ("title", "subtitle"):
            for s in (x if isinstance(x, list) else [x]):
                if isinstance(s, str):
                    texts.append((key, s))
    _walk({k: v for k, v in spec.items() if k != "datasets"}, collect)
    seen = set()
    for src, text in texts:
        for m in _NUM_RE.findall(str(text)):
            key = (src, text, m)
            if key in seen:
                continue
            seen.add(key)
            d = len(m.split(".")[1]) if "." in m and "e" not in m.lower() else 0
            out.append({"source": src, "text": str(text)[:200], "value": float(m), "decimals": d})
    return out


def table_index(spec: dict) -> dict:
    out = {}
    for name, rows in spec_tables(spec).items():
        cols: dict[str, str] = {}
        for r in rows[:200]:
            if isinstance(r, dict):
                for k, v in r.items():
                    if v is None:
                        continue
                    t = "number" if isinstance(v, (int, float)) and not isinstance(v, bool) else type(v).__name__
                    cols.setdefault(k, t)
        out[name] = {"n_rows": len(rows), "columns": cols}
    return out


def calls(legacy: dict) -> list[dict]:
    out = []
    for e in legacy.get("tests") or []:
        name = str(e.get("name") or "")
        out.append({"kind": e.get("kind"), "name": name, "module": e.get("module"), "line": e.get("line"),
                    "family": call_family(name, e.get("module")),
                    "interval": name in INTERVAL_CALLS or name.split(".")[-1] in INTERVAL_CALLS,
                    "args": e.get("args"), "kwargs": e.get("kwargs"), "columns": e.get("columns"),
                    "groups": e.get("groups"), "formula": e.get("formula"), "outputs": e.get("outputs")})
    return out


# ── reproducibility ───────────────────────────────────────────────────────────


def reproducibility(executed: Optional[dict], disk: dict, sampled: bool, render_failed: bool) -> dict:
    if render_failed:
        return {"status": "unknown", "detail": "render failed"}
    if executed is None:
        return {"status": "unknown", "detail": "not traced"}
    if sampled:
        return {"status": "sampled", "detail": "traced on a row sample; not comparable to the stored spec"}
    a, b = build_pools(disk), build_pools(executed)
    shared = [pid for pid in a if pid in b and pid.startswith("data:") and a[pid]["kind"] == "exact"]
    if not shared:
        return {"status": "unknown", "detail": "no shared data fields"}
    hits = total = 0
    ratios = []
    for pid in shared:
        x, y = a[pid]["values"], b[pid]["values"]
        sample = x[:: max(1, len(x) // 200)]
        for v in sample:
            i = np.searchsorted(y, v - 1e-6 * abs(v))
            total += 1
            hits += i < len(y) and abs(y[i] - v) <= 1e-6 * abs(v)
        if len(x) and len(y) and np.median(y):
            ratios.append(float(np.median(x) / np.median(y)))
    frac = hits / total if total else 0.0
    if frac >= 0.9:
        return {"status": "reproducible", "detail": f"{frac:.0%} of sampled stored values reproduced"}
    if ratios and all(abs(r - ratios[0]) <= 1e-3 * abs(ratios[0]) for r in ratios) and abs(ratios[0] - 1) > 1e-3:
        return {"status": "irreproducible", "detail": f"constant factor {ratios[0]:.6g}", "factor": ratios[0]}
    return {"status": "irreproducible", "detail": f"{frac:.0%} of sampled stored values reproduced"}


# ── store ─────────────────────────────────────────────────────────────────────


def store_path(run_dir: Path, hyp: str, cond: str) -> Path:
    return Path(run_dir) / "verification" / "facts" / cond / f"{hyp}.json"


def current_hashes(art: Path, dataset: str, fp_cache: Optional[dict] = None) -> dict:
    sf = spec_file(art)
    fp = (fp_cache or {}).get(dataset) or dataset_fingerprint(dataset)
    if fp_cache is not None:
        fp_cache[dataset] = fp
    return {"script": sha256_file(art / "visualization.py"),
            "spec": sha256_file(sf) if sf else None, "spec_file": sf.name if sf else None,
            "dataset": fp["sha256"], "dataset_rows": fp["n_rows"]}


def build_facts(run_dir: Path, hyp: str, cond: str, dataset: str, *, retrace: bool = False,
                sample: Optional[dict] = None, fp_cache: Optional[dict] = None, df_cache: Optional[dict] = None,
                spec_from_trace: bool = False) -> dict:
    """Build (and persist) the VisFacts record for one artifact.

    ``spec_from_trace``: the artifact has no stored chart yet (a constructed variant, phase 7);
    the executed spec is written as its ``vega_lite.json`` and then serves as the stored chart."""
    run_dir = Path(run_dir)
    art = run_dir / COND_BASE[cond] / hyp
    sample = DEFAULT_SAMPLE if sample is None else sample
    rec: dict = {"schema_version": SCHEMA_VERSION, "run_id": run_dir.name, "hyp_id": hyp, "condition": cond,
                 "dataset": {"name": dataset, "sample": sample.get(dataset)}}
    if not (art / "visualization.py").exists():
        rec["error"] = "no visualization.py"
        return rec
    if spec_from_trace:
        for name in SPEC_FILES:
            (art / name).unlink(missing_ok=True)
    else:
        rec["hashes"] = current_hashes(art, dataset, fp_cache)
    sf = spec_file(art)
    disk = json.loads(sf.read_text(encoding="utf-8")) if sf else {}
    # v3 needs the computed pool, which only a fresh trace gives: always trace (``retrace`` is
    # kept for callers; the legacy vis_facts.json is never read here)
    from ..datasets import load_dataset
    key = (dataset, sample.get(dataset))
    if df_cache is not None and key in df_cache:
        df = df_cache[key]
    else:
        df = load_dataset(dataset, sample.get(dataset))
        if df_cache is not None:
            df_cache.clear()
            df_cache[key] = df
    ir_path = run_dir / "ir" / hyp / "ir.txt"
    ir_text = ir_path.read_text(encoding="utf-8") if cond == "vis_c1" and ir_path.exists() else ""
    code = (art / "visualization.py").read_text(encoding="utf-8")

    def on_executed(executed: Optional[dict]) -> dict:
        if spec_from_trace:
            if executed:
                (art / SPEC_FILES[0]).write_text(json.dumps(executed, sort_keys=True, ensure_ascii=False),
                                                 encoding="utf-8")
            rec["hashes"] = current_hashes(art, dataset, fp_cache)
            return executed or {}
        return disk

    pools, cpools = assemble(rec, code, df, ir_text, disk, sample.get(dataset) is not None, on_executed)
    _save_pools(run_dir, rec["hashes"]["spec"], pools)
    _save_computed(run_dir, hyp, cond, cpools)
    path = store_path(run_dir, hyp, cond)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str, sort_keys=True), encoding="utf-8")
    return rec


def assemble(rec: dict, code: str, df, ir_text: str, disk: dict, sampled: bool, on_executed=None) -> tuple[dict, dict]:
    """Trace ``code`` on ``df`` and fill ``rec`` with the facts (in place). ``disk`` is the
    stored chart; ``on_executed(executed_spec)`` may replace it (constructed variants, the
    in-memory path). Returns ``(shown pools, computed pools)``."""
    from ..vis_facts import build_vis_facts
    from ..vis_views import build_view_tree
    legacy = build_vis_facts(code, df, ir_text=ir_text, disk_spec=disk, keep_spec=True, keep_values=True)
    executed = legacy.pop("executed_spec", None)
    if on_executed is not None:
        disk = on_executed(executed)
    computed = legacy.pop("computed_values", {"families": [], "truncated": False})
    literals = legacy.pop("code_literals", [])
    rec["traced"] = True
    rec["legacy"] = legacy
    rec["calls"] = calls(legacy)
    rec["text_numbers"] = text_numbers(disk, legacy)
    rec["tables"] = table_index(disk)
    pools = build_pools(disk)
    rec["pools_index"] = {pid: {"kind": p["kind"], "n": int(len(p["values"]))} for pid, p in sorted(pools.items())}
    rec["reproducibility"] = reproducibility(executed, disk, sampled, bool(legacy.get("render_failed")))
    cpools = _computed_pools(computed["families"])
    rec["computed"] = {"truncated": computed["truncated"], "sampled": sampled,
                       "families": {pid: {k: v for k, v in f.items() if k != "values"} | {"n": len(f["values"])}
                                    for pid, f in zip(cpools, computed["families"])}}
    rec["code_literals"] = literals
    rec["shown"] = build_view_tree(disk).to_dict() if disk else {"views": [], "texts": []}
    rec["table_alias"] = table_alias(executed, disk)
    rec["pool_lineage"] = pool_lineage(pools, legacy, cpools, literals, rec["table_alias"])
    return pools, cpools


class MemoryEvidence:
    """``SpecEvidence`` for an artifact that exists only in memory (the widget path)."""

    def __init__(self, facts: dict, spec: dict, pools: dict, cpools: dict):
        self.facts, self.spec, self._pools, self._computed = facts, spec, pools, cpools

    def pools(self) -> dict:
        return self._pools

    def tables(self) -> dict[str, list]:
        return spec_tables(self.spec)

    def computed_pools(self) -> dict:
        return self._computed

    def lineage(self, pool_id: str) -> str:
        return ((self.facts.get("pool_lineage") or {}).get(pool_id) or {}).get("status", "unknown")


def facts_in_memory(code: str, df, *, ir_text: str = "", disk_spec: Optional[dict] = None,
                    hyp: str = "", cond: str = "vis_c1", dataset: str = "") -> tuple[dict, MemoryEvidence]:
    """Facts for code + DataFrame without a run directory; the stored chart is ``disk_spec``
    if given, else the executed spec. Nothing is written."""
    rec: dict = {"schema_version": SCHEMA_VERSION, "run_id": None, "hyp_id": hyp, "condition": cond,
                 "dataset": {"name": dataset, "sample": None}, "hashes": {}}
    shown: dict = {}

    def on_executed(executed):
        shown["spec"] = disk_spec if disk_spec else (executed or {})
        return shown["spec"]

    pools, cpools = assemble(rec, code, df, ir_text, disk_spec or {}, False, on_executed)
    return rec, MemoryEvidence(rec, shown.get("spec") or {}, pools, cpools)


# ── computed pool and lineage status (rev. 2, A2 / A3) ─────────────────────────


def _computed_pools(families: list) -> dict:
    out = {}
    for i, f in enumerate(families):
        pid = f"computed:{i}:{f['kind']}:{str(f['describe'])[:80]}@L{f['line']}"
        out[pid] = {"kind": "exact", "values": np.asarray(sorted(f["values"]), dtype=float), "halfwidth": np.zeros(0)}
    return out


def computed_path(run_dir: Path, hyp: str, cond: str) -> Path:
    return store_path(run_dir, hyp, cond).with_suffix(".computed.npz")


def _save_computed(run_dir: Path, hyp: str, cond: str, cpools: dict) -> None:
    path = computed_path(run_dir, hyp, cond)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"v{i}": p["values"] for i, p in enumerate(cpools.values())}
    np.savez_compressed(path, __index__=np.asarray(json.dumps(list(cpools))), **arrays)


def load_computed(run_dir: Path, hyp: str, cond: str) -> dict:
    path = computed_path(run_dir, hyp, cond)
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=False)
    ids = json.loads(str(z["__index__"]))
    return {pid: {"kind": "exact", "values": z[f"v{i}"], "halfwidth": np.zeros(0)} for i, pid in enumerate(ids)}


def _contains(values: np.ndarray, v: float, halfwidth: float = 0.0, scales=SCALES) -> bool:
    """Is ``v`` (displayed with ``halfwidth`` rounding) in the sorted array, up to ``scales``?"""
    if not len(values) or not math.isfinite(v) or v == 0:
        return False
    for s in scales:
        t = v / s
        tol = max(1e-6 * abs(t), halfwidth / s)
        i = int(np.searchsorted(values, t - tol))
        if i < len(values) and abs(values[i] - t) <= tol:
            return True
    return False


def value_status(v: float, computed: np.ndarray, literals: np.ndarray, halfwidth: float = 0.0) -> str:
    """computed (a traced computation produced it, up to unit scaling) > literal (a constant
    in the script, unscaled) > unknown. ``computed``: all computed values, merged and sorted."""
    if _contains(computed, v, halfwidth):
        return "computed"
    if _contains(literals, v, halfwidth, scales=(1.0,)):
        return "literal"
    return "unknown"


_COMPUTED_KINDS = {"aggregate", "model", "test", "data", "expr", "groupby"}


def column_status(rec: Optional[dict]) -> str:
    """Lineage status of a plotted spec column from its ``vis_facts`` lineage record."""
    if not rec:
        return "unknown"
    lin = rec.get("lineage") or {}
    method, kind = rec.get("method"), lin.get("kind")
    if method == "literal" or kind == "literal":
        return "literal"
    if kind == "derived" or method == "derived":
        return "unknown"
    if kind in _COMPUTED_KINDS and (lin.get("columns") or lin.get("agg") or kind in ("model", "test")):
        return "computed"
    if method in ("carried", "value-match", "value-match-derived", "carried-expr"):
        return "computed"
    return "unknown"


def table_alias(executed: Optional[dict], disk: dict) -> dict:
    """``{executed table name: disk table name}``, matched by view-unit path. Table names
    are content hashes, so they differ when the trace ran on a row sample."""
    if not executed:
        return {}
    from ..vis_views import build_view_tree

    def by_path(spec):
        out = {}
        for v in build_view_tree(spec).views:
            for u in v.units:
                if u.data:
                    out[u.path] = u.data
        return out
    ex, dk = by_path(executed), by_path(disk)
    alias = {}
    for path, name in ex.items():
        if path in dk:
            alias.setdefault(name, dk[path])
    return alias


def pool_lineage(pools: dict, legacy: dict, cpools: dict, literals: list, alias: Optional[dict] = None) -> dict:
    """``{pool_id: {"status", "values"?}}``: exactly one status per shown pool."""
    lits = np.asarray(sorted(literals), dtype=float)
    merged = np.unique(np.concatenate([p["values"] for p in cpools.values()])) if cpools else np.zeros(0)
    alias = alias or {}
    cols = {alias.get(name, name): (d or {}).get("columns") or {} for name, d in (legacy.get("datasets") or {}).items()}
    out = {}
    for pid, p in sorted(pools.items()):
        parts = pid.split(":")
        if parts[0] == "data":
            out[pid] = {"status": column_status(cols.get(parts[1], {}).get(":".join(parts[2:])))}
            continue
        if parts[0] == "agg":
            m = re.match(r"\w+\((.*)\)", ":".join(parts[2:]).split("|")[0])
            src = m.group(1) if m else ""
            out[pid] = {"status": "computed" if not src else column_status(cols.get(parts[1], {}).get(src))}
            continue
        hw = p["halfwidth"] if len(p["halfwidth"]) else np.zeros(len(p["values"]))
        step = max(1, len(p["values"]) // LINEAGE_SAMPLE)         # deterministic sample of large pools
        per = [value_status(float(v), merged, lits, float(h)) for v, h in zip(p["values"][::step], hw[::step])]
        counts = {s: per.count(s) for s in LINEAGE_STATUSES}
        status = max(LINEAGE_STATUSES, key=lambda s: (counts[s], -LINEAGE_STATUSES.index(s)))
        out[pid] = {"status": status, "values": [[float(v), st] for v, st in zip(p["values"][::step], per)][:200],
                    **({"sampled_every": step} if step > 1 else {})}
    return out


def load_facts(run_dir: Path, hyp: str, cond: str, dataset: str, *, check: bool = True,
               fp_cache: Optional[dict] = None) -> Optional[dict]:
    """The stored record, or None if missing or stale (a hash changed)."""
    path = store_path(run_dir, hyp, cond)
    if not path.exists():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("schema_version") != SCHEMA_VERSION:
        return None
    if check and "hashes" in rec:
        art = Path(run_dir) / COND_BASE[cond] / hyp
        if current_hashes(art, dataset, fp_cache) != rec["hashes"]:
            return None
    return rec


def ensure_facts(run_dir: Path, hyp: str, cond: str, dataset: str, **kw) -> dict:
    fp_cache = kw.get("fp_cache")
    rec = None if kw.get("retrace") else load_facts(run_dir, hyp, cond, dataset, fp_cache=fp_cache)
    return rec or build_facts(run_dir, hyp, cond, dataset, **kw)


# ── spec evidence (derived, cached) ───────────────────────────────────────────


def _pool_cache(run_dir: Path, spec_sha: str) -> Path:
    return Path(run_dir) / "verification" / "cache" / "pools" / f"{spec_sha[:24]}.npz"


def _save_pools(run_dir: Path, spec_sha: Optional[str], pools: dict) -> None:
    if not spec_sha:
        return
    path = _pool_cache(run_dir, spec_sha)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays, index = {}, {}
    for i, (pid, p) in enumerate(sorted(pools.items())):
        arrays[f"v{i}"], arrays[f"h{i}"] = p["values"], p["halfwidth"]
        index[pid] = {"i": i, "kind": p["kind"]}
    np.savez_compressed(path, __index__=np.array(json.dumps(index)), **arrays)


class SpecEvidence:
    """Plotted values and tables of one artifact, read from its hashed on-disk spec."""

    def __init__(self, run_dir: Path, facts: dict):
        self.run_dir = Path(run_dir)
        self.facts = facts
        self.art = self.run_dir / COND_BASE[facts["condition"]] / facts["hyp_id"]
        self._spec = None
        self._pools = None
        self._computed = None

    @property
    def spec(self) -> dict:
        if self._spec is None:
            name = (self.facts.get("hashes") or {}).get("spec_file")
            self._spec = json.loads((self.art / name).read_text(encoding="utf-8")) if name else {}
        return self._spec

    def pools(self) -> dict:
        if self._pools is None:
            sha = (self.facts.get("hashes") or {}).get("spec")
            path = _pool_cache(self.run_dir, sha) if sha else None
            if path is not None and path.exists():
                z = np.load(path, allow_pickle=False)
                index = json.loads(str(z["__index__"]))
                self._pools = {pid: {"kind": m["kind"], "values": z[f"v{m['i']}"], "halfwidth": z[f"h{m['i']}"]}
                               for pid, m in index.items()}
            else:
                self._pools = build_pools(self.spec)
                _save_pools(self.run_dir, sha, self._pools)
        return self._pools

    def tables(self) -> dict[str, list]:
        return spec_tables(self.spec)

    def computed_pools(self) -> dict:
        if self._computed is None:
            self._computed = load_computed(self.run_dir, self.facts["hyp_id"], self.facts["condition"])
        return self._computed

    def lineage(self, pool_id: str) -> str:
        return ((self.facts.get("pool_lineage") or {}).get(pool_id) or {}).get("status", "unknown")
