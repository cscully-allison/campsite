"""Ground truth for the IR comment channel (Stage 4 gate).

The Aug 25 human-coded run has no IR comments, so comment-derived values are
scored against a separate coding of a newer run:

    python -m campsite.campsite_lib.extract.comment_gt sheet results/run_20261016_combined
    # ...human edits <run>/comment_gt.json...
    python -m campsite.campsite_lib.extract.comment_gt score results/run_20261016_combined [--offline]

``comment_gt.json`` is prefilled with the *formal-only* extraction (never the LLM
output, so the coder is not anchored on it). The coder changes any field whose
meaning the IR — formal part *and* comments — states differently, and sets
``"_reviewed": true`` for each hypothesis when done.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..ir_parser import parse_hypothesis
from .codebook import normalize
from .ground_truth import FIELDS, _decode, dataset_columns
from .ir_comments import extract_ir_with_comments
from .ir_extractor import extract_ir

# dev: used to write the comment prompt (v2); test: coded after the prompt was frozen
TEST_HYPOTHESES = ["H03", "H07", "H24", "H26", "H32", "H35"]
SHEET_HYPOTHESES = ["H01", "H02", "H04", "H08", "H09", "H10", "H12", "H14", "H16", "H20", "H22", "H28", "H36"]
GT_NAME = "comment_gt.json"
SHEET_NAME = "comment_coding_sheet.md"


def build_sheet(run_dir: Path, hyp_ids: list[str] = SHEET_HYPOTHESES, split: str = "dev") -> None:
    """Write (or extend) the coding sheet. Existing codes are never overwritten."""
    run_dir = Path(run_dir)
    gt_path = run_dir / GT_NAME
    gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {}
    hyp_ids = [h for h in hyp_ids if h not in gt]
    if not hyp_ids:
        print("nothing to add")
        return
    meta = {r["hypothesis_id"]: r for r in json.loads((run_dir / "hypotheses.json").read_text())}
    md = [
        "# IR comment coding sheet\n",
        f"Run: `{run_dir.name}`. Code each hypothesis in `{GT_NAME}`. Read the IR below, including its",
        "comments, and set every field to what the IR states. The values are prefilled from the",
        "formal-only extraction; change only what the comments (or anything else in the IR) say",
        "differently. Then set `\"_reviewed\": true` for that hypothesis.\n",
        "Fields marked ⚠ were flagged low-confidence by the formal extractor.\n",
    ]
    for h in hyp_ids:
        ir_text = (run_dir / "ir" / h / "ir.txt").read_text(encoding="utf-8")
        x = extract_ir(parse_hypothesis(ir_text))
        prefill = {f: x.fields.get(f) for f in FIELDS}
        corr_path = run_dir / h / "corrections.json"            # codes already entered in the frontend
        if corr_path.exists():
            entered = json.loads(corr_path.read_text()).get("ir", {})
            prefill.update({k: _decode(v) for k, v in entered.items() if not k.startswith("_")})
        else:
            entered = {}
        gt[h] = {"_reviewed": False, "_split": split, **prefill}
        md += [f"\n---\n\n## {h} · {meta.get(h, {}).get('data', '')}\n",
               "```", ir_text.rstrip(), "```\n",
               "| field | formal-only value |", "|---|---|"]
        for f in FIELDS:
            flag = " ⚠" if x.provenance.get(f, {}).get("confidence") == "low" else ""
            flag += " ✎ (your frontend code)" if f in entered else ""
            v = json.dumps(prefill[f], ensure_ascii=False).replace("|", "\\|")
            md.append(f"| {f}{flag} | `{v}` |")
    gt_path.write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    sheet = run_dir / SHEET_NAME
    if sheet.exists():                     # append the new hypotheses' sections
        md = ["\n---\n", f"# Added ({split} split)\n"] + [l for l in md if not l.startswith(("# IR comment", "Run:"))][4:]
        sheet.write_text(sheet.read_text(encoding="utf-8") + "\n".join(md) + "\n", encoding="utf-8")
    else:
        sheet.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {gt_path} and {run_dir / SHEET_NAME} ({len(hyp_ids)} hypotheses)")


def score(run_dir: Path, offline: bool = False, split: str = None) -> dict:
    run_dir = Path(run_dir)
    gt = json.loads((run_dir / GT_NAME).read_text(encoding="utf-8"))
    cols = dataset_columns(run_dir)
    reviewed = [h for h, v in gt.items() if v.get("_reviewed") and (split is None or v.get("_split", "dev") == split)]
    table = {f: {"formal": 0, "with_comments": 0, "total": 0} for f in FIELDS}
    rows = []
    for h in reviewed:
        art = run_dir / "ir" / h
        x = extract_ir_with_comments((art / "ir.txt").read_text(encoding="utf-8"), cache_dir=art, offline=offline)
        for f in FIELDS:
            g = normalize(f, gt[h][f], cols[h])
            a = normalize(f, x.formal.get(f), cols[h]) == g
            b = normalize(f, x.fields.get(f), cols[h]) == g
            t = table[f]
            t["formal"] += a
            t["with_comments"] += b
            t["total"] += 1
            if a != b or not b:
                rows.append({"hypothesis_id": h, "field_id": f, "formal_ok": a, "with_comments_ok": b,
                             "formal": x.formal.get(f), "with_comments": x.fields.get(f), "ground_truth": gt[h][f],
                             "evidence": x.provenance.get(f, {}).get("comments")})
    return {"reviewed": reviewed, "table": table, "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("sheet", "add-test", "score"))
    ap.add_argument("--split", choices=("dev", "test"), help="score one split only")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--offline", action="store_true", help="use cached LLM codings only")
    args = ap.parse_args(argv)
    if args.command == "sheet":
        build_sheet(args.run_dir)
        return 0
    if args.command == "add-test":
        build_sheet(args.run_dir, TEST_HYPOTHESES, split="test")
        return 0
    rep = score(args.run_dir, args.offline, args.split)
    print(f"{len(rep['reviewed'])} reviewed hypotheses")
    print(f"{'field':30}{'formal-only':>16}{'formal+comment':>18}")
    tf = tc = tt = 0
    for f, t in rep["table"].items():
        tf, tc, tt = tf + t["formal"], tc + t["with_comments"], tt + t["total"]
        print(f"{f:30}{t['formal']:>9}/{t['total']:<6}{t['with_comments']:>11}/{t['total']:<6}")
    print(f"{'_overall':30}{tf:>9}/{tt:<6}{tc:>11}/{tt:<6}")
    for r in rep["rows"]:
        tag = "GAIN" if r["with_comments_ok"] and not r["formal_ok"] else \
              "LOSS" if r["formal_ok"] and not r["with_comments_ok"] else "MISS"
        print(f"{tag} {r['hypothesis_id']} {r['field_id']}: formal={json.dumps(r['formal'], ensure_ascii=False)[:80]} "
              f"| +comments={json.dumps(r['with_comments'], ensure_ascii=False)[:80]} "
              f"| gt={json.dumps(r['ground_truth'], ensure_ascii=False)[:80]}")
    out = Path(args.run_dir) / "eval" / f"comment_channel_{args.split or 'all'}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
