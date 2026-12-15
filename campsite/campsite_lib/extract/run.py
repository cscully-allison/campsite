"""Post-hoc extraction over a finished pipeline run (Stage 7).

    python -m campsite.campsite_lib.extract.run results/run_20261016_combined \\
        [--out DIR] [--comments] [--offline] [--hyp H01 H02 ...] [--split dev|test|all]
        [--llm-compat-tier] [--legacy-vis-extraction [--coder] [--retrace]]

For every hypothesis this extracts the IR semantic invariants and compares them with the
NL ground truth (``extract.compare``), and checks each visualization against its
references with the verifier (``extract.verify``; verification plan, phase 5):

  IR   formal extractor (``ir_extractor``); ``--comments`` adds the comment channel
  VIS  verification against the NL reference (c1, c2) and the IR reference (c1) →
       ``vis_verdicts.json`` per artifact; the comparison rows show the verdict as the VIS
       value and ``contradicted`` verdicts as violations. Only hypotheses the split guard
       allows are verified (``--split``, default dev; test / all need a clean tree and a
       ``verify-test-*`` tag); the others are marked "not verified (test split locked)".
       ``--llm-compat-tier`` adds closed compatibility answers on abstained fields
       (``verify.compat``; stored separately in ``vis_verdicts.json``).

``--legacy-vis-extraction`` restores the SI-inversion path instead: runtime facts
(``vis_facts.json``; ``--retrace``), deterministic rules (``vis_fields``), ``--coder`` for
the LLM coder, ``si_vis.json`` and the structural NL→IR→VIS comparison.

``--offline`` uses cached LLM results only. The source run is never modified (LLM caches,
traced facts and verification facts are stored next to its artifacts); output goes to a new
run directory with the usual layout (si_*.json, comparisons/, violations.json,
summary.json, campsite.db), so the review frontend can open it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..ir_parser import parse_hypothesis
from ..pipeline.disk_io import (
    _comparison_to_dict,
    _write_json,
    write_sqlite,
    write_summary,
    write_violations_log,
)
from ..pipeline.records import RunSummary
from .compare import StructuralComparator
from .orientation import orders_for
from .ground_truth import FIELDS, dataset_columns
from .ir_extractor import extract_ir

_ARTIFACTS = {"ir": ("ir.txt", "ir_ast.json", "visualization.py", "vega_lite.json", "vega_lite_baked.json",
                     "vega_lite_baked.png", "warnings.json"),
              "no_ir": ("visualization.py", "vega_lite.json", "vega_lite_baked.json", "vega_lite_baked.png",
                        "warnings.json")}


class _Bundle:
    def __init__(self, representation: str, fields: dict, source_locations=None, provenance=None, warnings=None):
        self.representation = representation
        self.fields = fields
        self.source_locations = source_locations or {}
        self.provenance = provenance or {}
        self.warnings = warnings or []

    def to_dict(self) -> dict:
        return {"representation": self.representation, "fields": self.fields,
                "source_locations": self.source_locations, "provenance": self.provenance,
                "warnings": self.warnings}


def _ir_bundle(ir_text: str, art: Path, comments: bool, offline: bool) -> _Bundle:
    pr = parse_hypothesis(ir_text)
    x = extract_ir(pr)
    fields, prov = dict(x.fields), {k: dict(v) for k, v in x.provenance.items()}
    if comments:
        from .ir_comments import extract_ir_with_comments
        xc = extract_ir_with_comments(ir_text, cache_dir=art, offline=offline)
        fields, prov = xc.fields, xc.provenance
    # IR spans: the event clause, the bindings it uses, and scopes for partition / conditions
    event = [c for c in pr.clauses if c.kind == "event"]
    binds = [c for c in pr.clauses if c.kind == "binding" and c.name in set(x.bindings_used)]
    scopes = [c for c in pr.clauses if c.kind in ("across", "within")]

    def spans(cls):
        return [{"start": c.start, "end": c.end, "text": c.text[:200]} for c in cls]

    locs = {f: spans(event + binds) for f in FIELDS}
    for f in ("event.partition", "conditions"):
        locs[f] = spans(event + binds + scopes)
    for f, p in prov.items():
        for cid in p.get("comment_ids", []):
            c = pr.comments[cid]
            locs.setdefault(f, []).append({"start": c.start, "end": c.end, "text": c.text[:200]})
    warnings = [{"field_id": "all", "representation": "ir", "message": e} for e in x.errors]
    return _Bundle("ir", fields, locs, prov, warnings)


def _vis_lines(facts: dict, prov: dict) -> dict:
    """Script lines per field: lineage lines, test lines, coder evidence."""
    import re
    lines: dict = {f: set() for f in FIELDS}
    for p in facts["plotted"]:
        rec = p.get("lineage") or {}
        if rec.get("line"):
            role = p["role"]
            targets = {"estimate": ("qty.root", "qty.type", "conditions"),
                       "interval": ("qty.uncertainty.type", "qty.uncertainty.form", "qty.uncertainty.propagation"),
                       "distribution": ("qty.uncertainty.form", "qty.root"),
                       "reference": ("ref.type", "ref.value", "comparator")}.get(role, ())
            for f in targets:
                lines[f].add(rec["line"])
    for t in facts["tests"]:
        if t.get("line"):
            lines["qty.model"].add(t["line"])
            lines["qty.uncertainty.form"].add(t["line"])
    for e in facts["events"]:
        if e["kind"] == "filter" and e.get("line"):
            lines["conditions"].add(e["line"])
        if e["kind"] == "random" and e.get("line"):
            lines["qty.uncertainty.type"].add(e["line"])
    for f, p in prov.items():
        for ev in p.get("evidence") or []:
            m = re.match(r"line\s+(\d+)", str(ev))
            if m:
                lines.setdefault(f, set()).add(int(m.group(1)))
    return {f: sorted(v) for f, v in lines.items() if v}


def _vis_bundle(art: Path, df_loader, ir_text: str, coder: bool, offline: bool, retrace: bool,
                examples: str) -> Optional[_Bundle]:
    code_path = art / "visualization.py"
    if not code_path.exists():
        return None
    facts_path = art / "vis_facts.json"
    if retrace or not facts_path.exists():
        from .vis_facts import _read_spec, build_vis_facts
        facts = build_vis_facts(code_path.read_text(encoding="utf-8"), df_loader(), ir_text=ir_text,
                                disk_spec=_read_spec(art))
        facts_path.write_text(json.dumps(facts, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    if coder:
        from .vis_coder import code_vis
        fields, prov, dropped = code_vis(facts, code_path.read_text(encoding="utf-8"), cache_dir=art,
                                         examples=examples, offline=offline)
    else:
        from .vis_fields import extract_vis
        fields, prov = extract_vis(facts)
        dropped = []
    warnings = [{"field_id": "all", "representation": "vis", "message": f"render failed: {facts['error']}"}] \
        if facts.get("render_failed") else []
    warnings += [{"field_id": d.split(":")[0], "representation": "vis", "message": d} for d in dropped]
    return _Bundle("vis", fields, _vis_lines(facts, prov), prov, warnings)


def _nl_bundle(run_dir: Path, h: str) -> Optional[_Bundle]:
    for base in ("ir", "no_ir"):
        p = run_dir / base / h / "si_nl.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return _Bundle("nl", d.get("fields", {}), d.get("source_locations"), {}, d.get("warnings"))
    return None


def _verify_bundle(session, h: str, cond: int, ds: str, art: Path, compat: bool, offline: bool):
    """``(vis_verdicts record, results)`` for one artifact on the default path."""
    from .verify.pipeline import vis_record
    sources = ("nl", "ir") if cond == 1 else ("nl",)
    facts, results = session.verify_artifact(h, "vis_c1" if cond == 1 else "vis_c2", ds, sources)
    answers = None
    if compat:
        from .verify.compat import ask
        answers = {src: ask(facts, ref, verdicts, cache_dir=art, offline=offline)
                   for src, (ref, verdicts) in results.items()}
    return vis_record(results, facts, answers), results


def run(run_dir: Path, out: Optional[Path] = None, comments: bool = False, coder: bool = False,
        offline: bool = False, retrace: bool = False, hyp_ids: Optional[list] = None,
        legacy_vis: bool = False, compat: bool = False, verify_hyps: Optional[set] = None) -> Path:
    """``verify_hyps``: hypotheses the verifier may run on (None = all; the CLI passes the
    split guard's set)."""
    from .datasets import load_dataset
    from .vis_facts import DEFAULT_SAMPLE

    run_dir = Path(run_dir)
    meta = {r["hypothesis_id"]: r for r in json.loads((run_dir / "hypotheses.json").read_text())}
    hyp_ids = hyp_ids or sorted(meta)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out) if out else run_dir.parent / f"{run_dir.name}_v2_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    for fname in ("hypotheses.json", "cost_summary.json"):
        if (run_dir / fname).exists():
            shutil.copy2(run_dir / fname, out / fname)
    columns = dataset_columns(run_dir)
    examples = ""
    if coder:
        from .ground_truth import load_split
        from .vis_coder import build_examples
        gt_run = Path(__file__).resolve().parents[3] / "results" / "run_20260825_combined"
        if gt_run.exists():                      # worked examples from the human-coded dev split
            examples = build_examples(gt_run, load_split()["dev"])

    if coder and not legacy_vis:
        raise ValueError("--coder belongs to the legacy VIS extraction (--legacy-vis-extraction)")
    session = None
    if not legacy_vis:
        from .verify.run import Session
        session = Session(run_dir)
    all_comparisons: dict = {}
    errors: list = []
    ok = {1: 0, 2: 0}
    for h in hyp_ids:
        ds = meta[h]["data"]

        def loader(ds=ds):
            return load_dataset(ds, DEFAULT_SAMPLE.get(ds))

        cmp = StructuralComparator(columns.get(h))
        nl = _nl_bundle(run_dir, h)
        if nl is None:
            errors.append({"hypothesis_id": h, "condition": "both", "message": "no si_nl.json"})
            continue
        ir_art, noir_art = run_dir / "ir" / h, run_dir / "no_ir" / h
        ir_text = (ir_art / "ir.txt").read_text(encoding="utf-8") if (ir_art / "ir.txt").exists() else ""
        for cond, base, art in ((1, "ir", ir_art), (2, "no_ir", noir_art)):
            dest = out / base / h
            dest.mkdir(parents=True, exist_ok=True)
            for fname in _ARTIFACTS[base]:
                if (art / fname).exists():
                    shutil.copy2(art / fname, dest / fname)
            try:
                if not (art / "visualization.py").exists():
                    errors.append({"hypothesis_id": h, "condition": cond, "message": "no visualization.py"})
                    continue
                _write_json(dest / "si_nl.json", nl.to_dict())
                ir = None
                if cond == 1:
                    ir = _ir_bundle(ir_text, art, comments, offline)
                    _write_json(dest / "si_ir.json", ir.to_dict())
                if legacy_vis:
                    vis = _vis_bundle(art, loader, ir_text if cond == 1 else "", coder, offline, retrace, examples)
                    shutil.copy2(art / "vis_facts.json", dest / "vis_facts.json")
                    _write_json(dest / "si_vis.json", vis.to_dict())
                    if cond == 1:
                        comps = cmp.compare_ir(nl, ir, vis, orders_for(nl.fields, art, vis.fields))
                    else:
                        comps = cmp.compare_no_ir(nl, vis, orders_for(nl.fields, art, vis.fields, with_ir=False))
                else:
                    from .verify.pipeline import nl_ir_only, vis_comparisons, vis_record
                    if verify_hyps is None or h in verify_hyps:
                        record, results = _verify_bundle(session, h, cond, ds, art, compat, offline)
                        reason = ""
                    else:
                        results, reason = None, "not verified (test split locked)"
                        record = vis_record(None, reason=reason)
                    _write_json(dest / "vis_verdicts.json", record)
                    nl_ir = nl_ir_only(cmp.compare_ir(nl, ir, _Bundle("vis", {}), orders_for(nl.fields, art))) \
                        if cond == 1 else None
                    comps = vis_comparisons(nl.fields, ir.fields if ir else None, nl_ir, results,
                                            reason or "not verified")
                (out / "comparisons").mkdir(exist_ok=True)
                _write_json(out / "comparisons" / f"{h}_c{cond}.json", [_comparison_to_dict(c) for c in comps])
                all_comparisons.setdefault(h, {})[cond] = comps
                ok[cond] += 1
            except Exception as e:  # keep going; record the failure
                errors.append({"hypothesis_id": h, "condition": cond, "message": f"{type(e).__name__}: {e}"})
    total = sum(len(c.violations) for m in all_comparisons.values() for cs in m.values() for c in cs)
    by_field: dict = {}
    for m in all_comparisons.values():
        for cs in m.values():
            for c in cs:
                if c.violations:
                    by_field[c.field_id] = by_field.get(c.field_id, 0) + len(c.violations)
    summary = RunSummary(run_id=out.name, total=len(hyp_ids), ir_success=ok[1], no_ir_success=ok[2],
                         total_violations=total, violations_by_field=by_field, errors=errors)
    write_violations_log(out, all_comparisons)
    write_summary(out, summary)
    write_sqlite(out, summary, all_comparisons)
    extraction = {"source_run": str(run_dir), "comments": comments, "offline": offline, "created": stamp,
                  "vis": "legacy-si-extraction" if legacy_vis else "verification"}
    if legacy_vis:
        extraction.update({"coder": coder, "retrace": retrace})
    else:
        from .verify.verifier import VERIFIER_VERSION
        extraction.update({"verifier_version": VERIFIER_VERSION, "llm_compat_tier": compat,
                           "verified_hypotheses": sorted(h for h in hyp_ids if verify_hyps is None or h in verify_hyps)})
    _write_json(out / "extraction.json", extraction)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--comments", action="store_true", help="IR comment channel (LLM)")
    ap.add_argument("--legacy-vis-extraction", action="store_true",
                    help="VIS SI inversion (vis_fields rules, si_vis.json) instead of verification")
    ap.add_argument("--coder", action="store_true", help="legacy only: LLM VIS coder for the residue")
    ap.add_argument("--retrace", action="store_true", help="legacy only: re-trace even if vis_facts.json exists")
    ap.add_argument("--llm-compat-tier", action="store_true",
                    help="closed LLM compatibility answers on abstained fields (stored separately)")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev",
                    help="hypotheses the verifier runs on (test / all need a clean tree and a verify-test-* tag)")
    ap.add_argument("--offline", action="store_true", help="use cached LLM results only")
    ap.add_argument("--hyp", nargs="*")
    a = ap.parse_args(argv)
    if a.coder and not a.legacy_vis_extraction:
        ap.error("--coder needs --legacy-vis-extraction")
    verify_hyps = None
    if not a.legacy_vis_extraction:
        from .verify.run import _guard_test_split, _split
        split = _split(a.split)
        if split is None or a.split == "test":
            _guard_test_split()
        verify_hyps = None if split is None else set(split)
    out = run(a.run_dir, a.out, a.comments, a.coder, a.offline, a.retrace, a.hyp,
              legacy_vis=a.legacy_vis_extraction, compat=a.llm_compat_tier, verify_hyps=verify_hyps)
    s = json.loads((out / "summary.json").read_text())
    print(f"wrote {out}\n  ir ok {s['ir_success']}, no_ir ok {s['no_ir_success']}, violations {s['total_violations']}, "
          f"errors {len(s['errors'])}")
    for e in s["errors"][:10]:
        print("  error:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
