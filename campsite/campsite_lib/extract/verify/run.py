"""Run the verifier over a finished pipeline run.

    python -m campsite.campsite_lib.extract.verify.run results/<run> \
        [--split dev|test|all] [--hyp H05 ...] [--reference nl|ir|both] [--retrace]

Writes ``results/<run>/verification/``:
  verdicts.jsonl   one row per (hyp, cond, ref_source, field)
  witnesses.jsonl  one row per distinct witness (content-hashed id)
  additions.jsonl  per (hyp, cond, ref_source): chart elements no witness accounts for (phase 4b)
  coverage.json    outcome counts per (cond, ref_source, field), slot rows by where
                   (chart / code_only), abstain reasons, additions summary, and the phase-7
                   mutation summary if ``verify.mutate`` has been run

Pairs: (artifact, NL) for vis_c1 and vis_c2; (artifact, IR) for vis_c1. The output is
deterministic (sorted rows, cached polars executions, seeded subsamples). ``--split test``
(and any run touching a test hypothesis) needs a clean working tree and a
``verify-test-*`` tag on HEAD.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .executor import scan
from .facts import SpecEvidence, dataset_fingerprint, ensure_facts
from .reference import ir_reference, load_nl_references
from .additions import additions as account, summarize
from .verifier import VERIFIER_VERSION, verify
from .witness import abstain

SPLIT_PATH = Path(__file__).resolve().parent.parent / "gt_split.json"
PAIRS = (("vis_c1", "nl"), ("vis_c2", "nl"), ("vis_c1", "ir"))


def _split(name: str) -> list[str] | None:
    if name == "all":
        return None
    return json.loads(SPLIT_PATH.read_text())[name]


def _guard_test_split() -> None:
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                           text=True).stdout.strip()
    tags = subprocess.run(["git", "tag", "--points-at", "HEAD"], capture_output=True, text=True).stdout.split()
    if dirty or not any(t.startswith("verify-test-") for t in tags):
        sys.exit("--split test needs a clean working tree and a verify-test-* tag on HEAD")


def run(run_dir: Path, hyps: list[str] | None = None, reference: str = "both", retrace: bool = False,
        log=print) -> dict:
    run_dir = Path(run_dir)
    meta = {r["hypothesis_id"]: r for r in json.loads((run_dir / "hypotheses.json").read_text())}
    nl = load_nl_references()
    pairs = [(c, s) for c, s in PAIRS if reference == "both" or s == reference]
    out_dir = run_dir / "verification"
    exec_cache = out_dir / "cache" / "exec"
    rows, witnesses, add_rows = [], {}, []
    fp_cache: dict = {}
    lfs: dict = {}
    for hyp in sorted(h for h in meta if hyps is None or h in hyps):
        dataset = meta[hyp]["data"]
        if dataset not in lfs:
            lf = scan(dataset)
            lfs[dataset] = (lf, dict(lf.collect_schema()), dataset_fingerprint(dataset))
        lf, schema, fp = lfs[dataset]
        fp_s = json.dumps(fp, sort_keys=True)
        for cond, source in pairs:
            facts = ensure_facts(run_dir, hyp, cond, dataset, retrace=retrace, fp_cache=fp_cache)
            art = run_dir / ("ir" if cond == "vis_c1" else "no_ir") / hyp
            code_path = art / "visualization.py"
            code = code_path.read_text(encoding="utf-8") if code_path.exists() else None
            if source == "nl":
                ref = nl.get(hyp)
            else:
                ir_path = art / "ir.txt"
                ref = ir_reference(hyp, ir_path.read_text(encoding="utf-8"), list(schema)) if ir_path.exists() else None
            if ref is None:
                verdicts = [abstain("qty.root", "no_reference")]
            else:
                evidence = SpecEvidence(run_dir, facts) if not facts.get("error") else None
                verdicts = verify(facts, evidence, ref, lf, schema, code=code, exec_cache=exec_cache, dataset_fp=fp_s)
            for v in verdicts:
                row = {"run": run_dir.name, "hyp": hyp, "cond": cond, "ref_source": source, **v.row(),
                       "verifier_version": VERIFIER_VERSION}
                if v.field_id.startswith("slot:") and v.witness is not None:
                    row["where"] = v.witness.data.get("where")
                rows.append(row)
                if v.witness is not None:
                    witnesses[v.witness.id] = v.witness.to_dict()
            if ref is not None and not facts.get("error"):
                acc = account(facts, verdicts)
                add_rows.append({"run": run_dir.name, "hyp": hyp, "cond": cond, "ref_source": source, **acc})
            log(f"{hyp} {cond} {source}: " + ", ".join(f"{v.field_id}={v.outcome}"
                                                      + (f"({v.reason})" if v.reason else "") for v in verdicts))
    rows.sort(key=lambda r: (r["hyp"], r["cond"], r["ref_source"], r["field"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verdicts.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n"
                                                    for r in rows), encoding="utf-8")
    (out_dir / "witnesses.jsonl").write_text("".join(json.dumps(witnesses[k], sort_keys=True, ensure_ascii=False)
                                                     + "\n" for k in sorted(witnesses)), encoding="utf-8")
    add_rows.sort(key=lambda r: (r["hyp"], r["cond"], r["ref_source"]))
    (out_dir / "additions.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n"
                                                     for r in add_rows), encoding="utf-8")
    coverage = _coverage(rows)
    coverage["additions"] = summarize(add_rows)
    mut = out_dir / "mutations.json"            # phase 7 summary (verify.mutate), kept across reruns
    if mut.exists():
        m = json.loads(mut.read_text(encoding="utf-8"))
        coverage["mutation"] = {k: m.get(k) for k in ("suite_version", "verifier_version", "totals", "scope")}
        coverage["mutation"]["stale"] = m.get("verifier_version") != VERIFIER_VERSION
    (out_dir / "coverage.json").write_text(json.dumps(coverage, indent=2, sort_keys=True), encoding="utf-8")
    return coverage


def _coverage(rows: list[dict]) -> dict:
    by = defaultdict(Counter)
    reasons = defaultdict(Counter)
    for r in rows:
        f = r["field"]
        key = f"{r['cond']}/{r['ref_source']}/{f}"
        by[key][r["outcome"] + (f":{r['where']}" if r.get("where") else "")] += 1
        if r["reason"]:
            reasons[f"{r['cond']}/{r['ref_source']}"][r["reason"]] += 1
    total = Counter(r["outcome"] for r in rows)
    return {"verifier_version": VERIFIER_VERSION, "rows": len(rows), "outcomes": dict(total),
            "by_field": {k: dict(v) for k, v in sorted(by.items())},
            "abstain_reasons": {k: dict(v.most_common()) for k, v in sorted(reasons.items())}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--hyp", nargs="*")
    ap.add_argument("--reference", choices=("nl", "ir", "both"), default="both")
    ap.add_argument("--retrace", action="store_true")
    a = ap.parse_args(argv)
    split = _split(a.split)
    hyps = [h for h in a.hyp if split is None or h in split] if a.hyp else split
    test = set(_split("test"))
    if hyps is None or test & set(hyps):          # any run that touches a test hypothesis
        _guard_test_split()
    cov = run(a.run_dir, hyps, a.reference, a.retrace)
    print(json.dumps({k: cov[k] for k in ("rows", "outcomes")}, indent=1))


if __name__ == "__main__":
    main()
