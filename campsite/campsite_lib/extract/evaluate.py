"""Score an extractor against human ground truth.

Usage::

    python -m campsite.campsite_lib.extract.evaluate results/run_20260825_combined \\
        --extractor v2 --split test

Extractors:
  displayed  the values the reviewer saw at review time (the legacy in-run extractors' output)
  v2         the deterministic IR + VIS rules (over vis_facts.json)
  v2llm      v2 plus the IR comment channel / VIS coder from cache (CAMPSITE_OFFLINE=1)

Reports are written to ``<run_dir>/eval/<extractor>_<scorer>_<split>.json`` so they
can be diffed between stages.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from .codebook import normalize
from .ground_truth import (
    FIELDS,
    REPRESENTATIONS,
    GTEntry,
    dataset_columns,
    hypothesis_ids,
    load_ground_truth,
    load_split,
)

SCORED_REPS = ("ir", "vis_c1", "vis_c2")

# ── Scorers ───────────────────────────────────────────────────────────────────


def _canonical_json(value: Any) -> str:
    def clean(v):
        if isinstance(v, str):
            return v.strip()
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v

    return json.dumps(clean(value), sort_keys=True, default=str)


def exact_equal(field_id: str, pred: Any, gt: Any, columns: list[str]) -> bool:
    """Equality after JSON canonicalisation and whitespace stripping."""
    return _canonical_json(pred) == _canonical_json(gt)


def codebook_equal(field_id: str, pred: Any, gt: Any, columns: list[str]) -> bool:
    """Equality of codebook-normalised values (vocabulary, structure, column snapping)."""
    p = normalize(field_id, pred, columns)
    return p is not None and p == normalize(field_id, gt, columns)


Scorer = Callable[[str, Any, Any, list[str]], bool]
SCORERS: dict[str, Scorer] = {"exact": exact_equal, "codebook": codebook_equal}

# ── Extractors ────────────────────────────────────────────────────────────────
# An extractor maps (run_dir, hyp_id, representation, gt) → {field_id: value}.

Extractor = Callable[[Path, str, str, dict[str, GTEntry]], dict[str, Any]]


def displayed_extractor(run_dir, hyp_id, rep, gt_rep):
    return {f: e.displayed for f, e in gt_rep.items()}


def v2_extractor(run_dir, hyp_id, rep, gt_rep):
    """New extractors: IR rules (Stage 3); VIS rules over vis_facts.json (Stage 6a)."""
    if rep != "ir":
        from .vis_fields import extract_vis

        p = run_dir / REPRESENTATIONS[rep][3] / hyp_id / "vis_facts.json"
        if not p.exists():
            return {}
        return extract_vis(json.loads(p.read_text(encoding="utf-8")))[0]
    from .ir_extractor import extract_ir_text

    art_dir = run_dir / REPRESENTATIONS[rep][3] / hyp_id
    return extract_ir_text((art_dir / "ir.txt").read_text(encoding="utf-8")).fields


_EXAMPLES: dict = {}


def v2llm_extractor(run_dir, hyp_id, rep, gt_rep):
    """Rules + LLM coder for the VIS residue (Stage 6b). CAMPSITE_OFFLINE=1 → cache only."""
    import os
    if rep == "ir":
        return v2_extractor(run_dir, hyp_id, rep, gt_rep)
    from .vis_coder import build_examples, code_vis

    art = run_dir / REPRESENTATIONS[rep][3] / hyp_id
    p = art / "vis_facts.json"
    if not p.exists():
        return {}
    key = str(run_dir)
    if key not in _EXAMPLES:                       # worked examples from the dev split only
        _EXAMPLES[key] = build_examples(run_dir, load_split()["dev"])
    facts = json.loads(p.read_text(encoding="utf-8"))
    code = (art / "visualization.py").read_text(encoding="utf-8")
    fields, _, _ = code_vis(facts, code, cache_dir=art, examples=_EXAMPLES[key],
                            offline=os.environ.get("CAMPSITE_OFFLINE") == "1")
    return fields


EXTRACTORS: dict[str, Extractor] = {
    "displayed": displayed_extractor,
    "v2": v2_extractor,
    "v2llm": v2llm_extractor,
}

# ── Evaluation ────────────────────────────────────────────────────────────────


def evaluate(
    run_dir: Path,
    extractor: Extractor,
    scorer: Scorer,
    hyp_ids: list[str],
    include_unverified: bool = False,
) -> dict:
    gt = load_ground_truth(run_dir)
    columns = dataset_columns(run_dir)
    counts = defaultdict(lambda: [0, 0])  # (rep, field) → [correct, total]
    mismatches, errors, skipped = [], [], 0

    for hyp_id in hyp_ids:
        for rep in SCORED_REPS:
            gt_rep = gt[hyp_id][rep]
            try:
                pred = extractor(run_dir, hyp_id, rep, gt_rep)
            except Exception as e:  # report and score every field as wrong
                errors.append({"hypothesis_id": hyp_id, "rep": rep, "error": repr(e)})
                pred = {}
            for field_id in FIELDS:
                entry = gt_rep[field_id]
                if not entry.verified and not include_unverified:
                    skipped += 1
                    continue
                ok = scorer(field_id, pred.get(field_id), entry.value, columns[hyp_id])
                c = counts[(rep, field_id)]
                c[0] += ok
                c[1] += 1
                if not ok:
                    mismatches.append({
                        "hypothesis_id": hyp_id,
                        "rep": rep,
                        "field_id": field_id,
                        "predicted": pred.get(field_id),
                        "ground_truth": entry.value,
                    })

    table = {
        rep: {
            f: {"correct": counts[(rep, f)][0], "total": counts[(rep, f)][1]}
            for f in FIELDS
        }
        for rep in SCORED_REPS
    }
    for rep in SCORED_REPS:
        correct = sum(v["correct"] for v in table[rep].values())
        total = sum(v["total"] for v in table[rep].values())
        table[rep]["_overall"] = {"correct": correct, "total": total}

    return {
        "hypotheses": hyp_ids,
        "skipped_unverified": skipped,
        "table": table,
        "errors": errors,
        "mismatches": mismatches,
    }


def format_table(report: dict) -> str:
    def pct(cell):
        return f"{100 * cell['correct'] / cell['total']:5.1f}% ({cell['correct']}/{cell['total']})" if cell["total"] else "    n/a"

    width = max(len(f) for f in FIELDS) + 2
    lines = ["field".ljust(width) + "".join(r.ljust(20) for r in SCORED_REPS)]
    for f in (*FIELDS, "_overall"):
        lines.append(f.ljust(width) + "".join(pct(report["table"][r][f]).ljust(20) for r in SCORED_REPS))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--extractor", choices=sorted(EXTRACTORS), default="v2")
    ap.add_argument("--scorer", choices=sorted(SCORERS), default="codebook")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="test")
    ap.add_argument("--include-unverified", action="store_true")
    ap.add_argument("--mismatches", metavar="FIELD", help="print mismatches for FIELD ('all' for every field)")
    args = ap.parse_args(argv)

    run_dir = args.run_dir
    hyp_ids = hypothesis_ids(run_dir) if args.split == "all" else load_split()[args.split]
    report = evaluate(run_dir, EXTRACTORS[args.extractor], SCORERS[args.scorer], hyp_ids, args.include_unverified)
    report.update(extractor=args.extractor, scorer=args.scorer, split=args.split)

    out = run_dir / "eval" / f"{args.extractor}_{args.scorer}_{args.split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str, ensure_ascii=False), encoding="utf-8")

    print(f"{args.extractor} / {args.scorer} / {args.split}: {len(hyp_ids)} hypotheses, "
          f"{report['skipped_unverified']} unverified fields skipped, {len(report['errors'])} extractor errors")
    print(format_table(report))
    if args.mismatches:
        for m in report["mismatches"]:
            if args.mismatches in ("all", m["field_id"]):
                print(f"{m['hypothesis_id']} {m['rep']:7} {m['field_id']}: "
                      f"{json.dumps(m['predicted'], ensure_ascii=False, default=str)}  →  "
                      f"{json.dumps(m['ground_truth'], ensure_ascii=False, default=str)}")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
