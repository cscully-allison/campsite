"""Apply reviewed vocabulary changes to the NL ground truth, deterministically.

Usage:
    python apply_review.py NL_Extractions_Vocabulary_Review.xlsx [output.xlsx]

Reads the 'Original' and 'Changes' sheets. Applies only rows whose decision is
Accept (proposed_value) or Edit (edited_value), in change_id order. Each row is
compare-and-swap: it is applied only if the field currently holds original_value;
otherwise it is logged as a conflict and skipped. No row is ever applied blindly.

Writes: Normalized (the coded sheet), Applied log, Lint.
"""
import json
import re
import sys
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font

# Closed lists and lint live in the package so the reference loader runs the same checks.
from campsite.campsite_lib.extract.verify.lint import (  # noqa: E402
    CODED, FAMILIES, GROUP_TESTS, JSON_FIELDS, MODEL_KEYS, NL_ENUMS as ENUMS, NL_ROLES as ROLES, TEST_FAMILIES,
    THORN, lint,
)


def same(a, b):
    a = "" if a is None else a
    b = "" if b is None else b
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def typed(field, v):
    if field == "ref.value":
        try:
            f = float(v)
            return int(f) if f.is_integer() else f
        except (TypeError, ValueError):
            pass
    return v


def main(path, out_path):
    wb = load_workbook(path)
    og = wb["Original"]
    header = [c.value for c in og[1]]
    rows, order = {}, []
    for r in og.iter_rows(min_row=2, values_only=True):
        if r[1] is None:
            continue
        rec = dict(zip(header, r))
        rows[rec["hypothesis_id"]] = rec
        order.append(rec["hypothesis_id"])

    cs = wb["Changes"]
    ch_hdr = [c.value for c in cs[1]]
    changes = [dict(zip(ch_hdr, r)) for r in cs.iter_rows(min_row=2, values_only=True) if r[0]]
    changes.sort(key=lambda c: c["change_id"])

    log = []
    for c in changes:
        d = (c["decision"] or "").strip()
        if d not in ("Accept", "Edit"):
            log.append((c["change_id"], c["hypothesis_id"], c["field"], d or "undecided", "not applied", "", ""))
            continue
        new = c["proposed_value"] if d == "Accept" else c["edited_value"]
        if d == "Edit" and (new is None or str(new) == ""):
            log.append((c["change_id"], c["hypothesis_id"], c["field"], d, "SKIPPED: Edit with empty edited_value", "", ""))
            continue
        rec = rows[c["hypothesis_id"]]
        cur = rec[c["field"]]
        if not same(cur, c["original_value"]):
            log.append((c["change_id"], c["hypothesis_id"], c["field"], d,
                        "CONFLICT: field does not hold original_value (earlier row rejected or edited?)", str(cur), str(new)))
            continue
        rec[c["field"]] = typed(c["field"], new)
        log.append((c["change_id"], c["hypothesis_id"], c["field"], d, "applied", str(cur), str(new)))

    issues = [i for hid in order for i in lint(hid, rows[hid])]

    ob = Workbook()
    ws = ob.active; ws.title = "Normalized"
    ws.append(header)
    for hid in order:
        ws.append([rows[hid][h] for h in header])
    lg = ob.create_sheet("Applied log")
    lg.append(["change_id", "hypothesis_id", "field", "decision", "status", "before", "after"])
    for r in log:
        lg.append(list(r))
    li = ob.create_sheet("Lint")
    li.append(["hypothesis_id", "field", "issue"])
    for r in issues:
        li.append(list(r))
    for s in ob.worksheets:
        for row in s.iter_rows():
            for cell in row:
                cell.font = Font(name="Arial", bold=cell.row == 1)
    ob.save(out_path)

    n = lambda s: sum(1 for r in log if r[4].startswith(s))
    print(f"applied {n('applied')}, conflicts {n('CONFLICT')}, skipped {n('SKIPPED')}, not applied {n('not applied')}")
    print(f"lint issues remaining: {len(issues)}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src.replace(".xlsx", "_normalized.xlsx")
    main(src, dst)
