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

THORN = "\u16A6"  # unspecified marker
ENUMS = {
    "comparator": {"=", "!=", "<", "<=", ">", ">=", "BETWEEN", "NOT BETWEEN", THORN},
    "ref.type": {"threshold", "computed", "absent"},
    "qty.type": {"level", "diff-contrast", "ratio-contrast", "diff-of-ratio-contrast",
                 "diff-of-diff-contrast", "association", "distribution"},
    "qty.uncertainty.type": {"modeled", "derived", "underspecified", "none"},
    "qty.uncertainty.form": {"p-value", "interval", "information criterion", "probability", "variance", "NA"},
    "qty.uncertainty.propagation": {"captured", "collapsed", "NA"},
    "event.partition": {"single", "omnibus", "pairwise", "stratified", "none"},
}
ROLES = {"filter", "partition-key", "contrast-arm", "contrast-arm-inner", "contrast-arm-outer", "unit-change"}
FAMILIES = {"kruskal_wallis", "mann_whitney_u", "wilcoxon_signed_rank", "spearman_rank", "chi_square_gof",
            "hartigan_dip", "logistic_regression", "bayesian_binomial", "robust_regression",
            "segmented_regression", "linear_model", "gam", "likelihood_ratio_test", "hill_estimator",
            "mixture", "hidden_markov_model"}
MODEL_KEYS = {"family", "params", "outcome", "predictors", "spec"}
TEST_FAMILIES = {"kruskal_wallis", "mann_whitney_u", "chi_square_gof", "spearman_rank", "wilcoxon_signed_rank",
                 "hartigan_dip", "hill_estimator", "likelihood_ratio_test"}
GROUP_TESTS = {"kruskal_wallis", "mann_whitney_u", "chi_square_gof"}
JSON_FIELDS = ("conditions", "qty.model")
CODED = ["comparator", "ref.type", "ref.value", "qty.type", "qty.root", "qty.uncertainty.type",
         "qty.uncertainty.value", "qty.uncertainty.form", "qty.uncertainty.propagation", "qty.model",
         "event.partition", "conditions"]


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


def lint(hid, rec):
    out = []
    for f in CODED:
        v = rec.get(f)
        s = "" if v is None else str(v)
        if "\u00DE" in s or "\u00E1\u0161" in s:
            out.append((hid, f, "non-canonical unspecified marker"))
        if "\u2265" in s or "\u2264" in s:
            out.append((hid, f, "unicode comparison operator"))
        if s == "":
            out.append((hid, f, "empty value (use [] for JSON fields, NA otherwise)"))
        if f in ("qty.model",) and s == "NA":
            out.append((hid, f, "NA in a JSON field (use [])"))
        if s != s.strip():
            out.append((hid, f, "leading/trailing whitespace"))
        if f in ENUMS and s and s not in ENUMS[f]:
            out.append((hid, f, f"value '{s}' not in closed list"))
    for f in ("conditions", "qty.model"):
        s = rec.get(f)
        if s in (None, "", "NA"):
            continue
        try:
            obj = json.loads(s)
        except Exception as e:
            out.append((hid, f, f"invalid JSON: {e}"))
            continue
        if f == "conditions":
            items = []
            for el in obj:
                items.extend(el["cross"] if isinstance(el, dict) and "cross" in el else [el])
            for el in items:
                if el.get("role") not in ROLES:
                    out.append((hid, f, f"role '{el.get('role')}' not in closed list"))
                if re.search(r"\b(all|any|all_other_\w+)\b", str(el.get("values", ""))):
                    out.append((hid, f, "lower-case arm token; use ALL / COMPLEMENT"))
        else:
            roles = set()
            try:
                for el in json.loads(rec.get("conditions") or "[]"):
                    for e in (el["cross"] if "cross" in el else [el]):
                        roles.add(e.get("role"))
            except Exception:
                pass
            for m in obj:
                if set(m) != MODEL_KEYS:
                    out.append((hid, f, f"model keys {sorted(m)} differ from {sorted(MODEL_KEYS)}"))
                    continue
                fam = m["family"]
                if fam not in FAMILIES:
                    out.append((hid, f, f"family '{fam}' not in closed list"))
                if fam in TEST_FAMILIES and m["predictors"]:
                    out.append((hid, f, f"{fam}: predictors must be [] (tests: tested variables go in outcome)"))
                if fam in TEST_FAMILIES and not m["outcome"]:
                    out.append((hid, f, f"{fam}: tested variables missing from outcome"))
                if fam in GROUP_TESTS and not roles & {"partition-key", "contrast-arm", "contrast-arm-outer"}:
                    out.append((hid, f, f"{fam}: group-comparison test but no partition-key or contrast-arm in conditions"))
    root = str(rec.get("qty.root") or "")
    if re.search(r"\bn\(\)|COUNT\((?!\*\))|\bSPEARMAN\(|\bJOINT\(|\bz\(", root):
        out.append((hid, "qty.root", "non-canonical count/proportion notation"))
    if " " in root and not re.search(r"[A-Z_]+\(", root):
        out.append((hid, "qty.root", "prose root (not an executable expression)"))
    return out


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
