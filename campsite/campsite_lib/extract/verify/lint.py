"""Lint for NL reference SIs (the standardized coding sheet).

Moved from ``normalized_ground_truth_docs/apply_review.py`` so that the sheet builder
and the reference loader run the same checks. The closed lists are the NL coding
vocabulary (narrower than ``codebook``'s, which also accepts IR / VIS working forms);
the model families come from ``codebook.CLOSED_FAMILIES`` / ``MODEL_FAMILIES``.

``lint(hid, rec)`` takes a record of *raw sheet strings* (JSON fields as JSON text)
and returns ``[(hid, field, issue)]``.
"""

from __future__ import annotations

import json
import re

from ..codebook import CLOSED_FAMILIES, MODEL_FAMILIES

THORN = "ᚦ"
NL_ENUMS = {
    "comparator": {"=", "!=", "<", "<=", ">", ">=", "BETWEEN", "NOT BETWEEN", THORN},
    "ref.type": {"threshold", "computed", "absent"},
    "qty.type": {"level", "diff-contrast", "ratio-contrast", "diff-of-ratio-contrast",
                 "diff-of-diff-contrast", "association", "distribution"},
    "qty.uncertainty.type": {"modeled", "derived", "underspecified", "none"},
    "qty.uncertainty.form": {"p-value", "interval", "information criterion", "probability", "variance", "NA"},
    "qty.uncertainty.propagation": {"captured", "collapsed", "NA"},
    "event.partition": {"single", "omnibus", "pairwise", "stratified", "none"},
}
NL_ROLES = {"filter", "partition-key", "contrast-arm", "contrast-arm-inner", "contrast-arm-outer", "unit-change"}
FAMILIES = set(CLOSED_FAMILIES)
MODEL_KEYS = {"family", "params", "outcome", "predictors", "spec"}
TEST_KINDS = {"group", "symmetric", "one-sample", "comparison"}
TEST_FAMILIES = {f for f in CLOSED_FAMILIES if MODEL_FAMILIES[f] in TEST_KINDS}
GROUP_TESTS = {f for f in CLOSED_FAMILIES if MODEL_FAMILIES[f] == "group"}
# CB-12: families where direction can apply must state params.alternative; elsewhere it's
# optional (absent = NA). Includes families outside the closed list that the decision names.
DIRECTIONAL = {"mann_whitney_u", "wilcoxon_signed_rank", "spearman_rank", "welch_t_test", "permutation_test",
               "mann_kendall", THORN}
ALTERNATIVES = {"two-sided", "greater", "less", THORN}
JSON_FIELDS = ("conditions", "qty.model")
CODED = ["comparator", "ref.type", "ref.value", "qty.type", "qty.root", "qty.uncertainty.type",
         "qty.uncertainty.value", "qty.uncertainty.form", "qty.uncertainty.propagation", "qty.model",
         "event.partition", "conditions"]


def lint(hid, rec) -> list[tuple]:
    out = []
    for f in CODED:
        v = rec.get(f)
        s = "" if v is None else str(v)
        if "Þ" in s or "áš" in s:
            out.append((hid, f, "non-canonical unspecified marker"))
        if "≥" in s or "≤" in s:
            out.append((hid, f, "unicode comparison operator"))
        if s == "":
            out.append((hid, f, "empty value (use [] for JSON fields, NA otherwise)"))
        if f in ("qty.model",) and s == "NA":
            out.append((hid, f, "NA in a JSON field (use [])"))
        if s != s.strip():
            out.append((hid, f, "leading/trailing whitespace"))
        if f in NL_ENUMS and s and s not in NL_ENUMS[f]:
            out.append((hid, f, f"value '{s}' not in closed list"))
    for f in JSON_FIELDS:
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
                if el.get("role") not in NL_ROLES:
                    out.append((hid, f, f"role '{el.get('role')}' not in closed list"))
                if re.search(r"\b(all|any|all_other_\w+)\b", str(el.get("values", ""))):
                    out.append((hid, f, "lower-case arm token; use ALL / COMPLEMENT"))
                # CB-11: grammar predicate syntax for condition values
                role, v = el.get("role"), el.get("values")
                if role == "partition-key" and not (isinstance(v, str) and v.startswith("EACH(")):
                    out.append((hid, f, f"partition-key values '{v}' should be EACH(attr) (CB-11)"))
                elif role and role.startswith("contrast-arm") and not (isinstance(v, list) and len(v) == 2):
                    out.append((hid, f, "contrast-arm values should be a JSON list of two predicates/expressions (CB-11)"))
                elif role == "filter" and (not isinstance(v, str) or v.startswith(("<", ">", "=", "!", "{"))
                                           or v in ("nonmissing",) or "_by_" in v):
                    out.append((hid, f, f"filter values '{v}' should be a full predicate, e.g. 'attr = value' (CB-11)"))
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
                alt = (m.get("params") or {}).get("alternative")
                if fam in DIRECTIONAL and alt is None:
                    out.append((hid, f, f"{fam}: params.alternative required (two-sided | greater | less | {THORN}; CB-12)"))
                elif fam in DIRECTIONAL and alt not in ALTERNATIVES:
                    out.append((hid, f, f"{fam}: alternative '{alt}' not in {sorted(ALTERNATIVES)}"))
                elif fam not in DIRECTIONAL and alt not in (None, "NA"):
                    out.append((hid, f, f"{fam}: direction doesn't apply to this family; omit alternative (CB-12)"))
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
