"""Build the canonical NL ground truth from the standardized coding workbook.

    python -m campsite.campsite_lib.extract.build_nl_gt \\
        [normalized_ground_truth_docs/NL_ground_truth_standardized.xlsx]

The workbook's ``Normalized`` sheet is the output of
``normalized_ground_truth_docs/apply_review.py`` (the reviewed vocabulary changes
applied to sheet 'NL Input Coding 4 - 072726'). It is the single source of the NL
semantic-invariant codes. This script writes it out in two forms:

  - ``extract/nl_ground_truth.json``: ``{hyp_id: {"hypothesis_text", "fields"}}``, with
    JSON fields (``conditions``, ``qty.model``) decoded. ``ground_truth.load_ground_truth``
    reads the NL representation from it.
  - ``normalized_ground_truth_docs/NL_ground_truth_standardized.csv``: the pipeline
    input CSV (same columns as the earlier 'NL Input Coding 4' export), for
    ``PipelineRunner.run`` and ``recompare_with_corrections``.

Deterministic; rerun after every change to the workbook.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_XLSX = ROOT / "normalized_ground_truth_docs" / "NL_ground_truth_standardized.xlsx"
JSON_OUT = Path(__file__).with_name("nl_ground_truth.json")
CSV_OUT = ROOT / "normalized_ground_truth_docs" / "NL_ground_truth_standardized.csv"

SI_FIELDS = (
    "comparator", "ref.type", "ref.value", "qty.type", "qty.root",
    "qty.uncertainty.type", "qty.uncertainty.value", "qty.uncertainty.form",
    "qty.uncertainty.propagation", "qty.model", "event.partition", "conditions",
)
JSON_FIELDS = ("conditions", "qty.model")


def _number(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return int(v) if float(v).is_integer() else v
    try:
        f = float(str(v))
    except ValueError:
        return v
    return int(f) if f.is_integer() else f


def _csv_cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    return str(v)


def read_sheet(path: Path) -> tuple[list[str], list[dict]]:
    ws = load_workbook(path, read_only=True)["Normalized"]
    rows = ws.iter_rows(values_only=True)
    header = [str(h) for h in next(rows)]
    out = [dict(zip(header, r)) for r in rows if r and r[1]]
    return header, out


def build(path: Path = DEFAULT_XLSX) -> dict:
    header, rows = read_sheet(path)
    gt: dict = {"_source": f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} (sheet 'Normalized')"}
    for r in rows:
        fields = {}
        for f in SI_FIELDS:
            v = r.get(f)
            if f in JSON_FIELDS:
                v = json.loads(v) if isinstance(v, str) and v.strip() else []
            elif f == "ref.value":
                v = _number(v)
            fields[f] = v
        gt[r["hypothesis_id"]] = {"hypothesis_text": r["hypothesis_text"], "fields": fields}

    JSON_OUT.write_text(json.dumps(gt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with CSV_OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([_csv_cell(r.get(h)) for h in header])
    return gt


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]).resolve() if argv else DEFAULT_XLSX
    gt = build(path)
    print(f"{len(gt) - 1} hypotheses → {JSON_OUT.relative_to(ROOT)}, {CSV_OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
