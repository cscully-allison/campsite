"""Accounting pass and additions inventory (rev. 2, phase 4b).

Phase 4 starts from the reference; this pass starts from the chart. Every chart element
is either *linked* (some verdict's witness for this (artifact, reference) lists it in
``elements``) or an *addition*. Additions are an inventory of their own and never change
a field verdict.

Elements (from the stored chart, D1, plus the trace's calls):

  - ``unit:<path>``: every mark unit;
  - ``field:<table>:<field>``: every quantitative plotted field;
  - ``text:<source>``: titles / subtitles and text marks (axis, legend and tooltip titles
    label other elements and are not inventoried);
  - ``call:<name>@L<line>``: every traced test / model call.

Links propagate between a text mark and its unit, and from a field to the units that
encode it. The accounting is *complete* only when ``qty.root`` was decided (a non-abstain
verdict): when it abstained, the root's own elements are unlinked for lack of a witness,
not because they are additions. Incomplete pairs are stored but left out of the summary.
Elements an ``added`` field verdict lists (verify-v4: uncertainty or a test the reference marks
absent) are linked like any other witness's, so that information is tracked as a field verdict
and this inventory keeps what no field accounts for. Each addition gets one class from a closed list; anything else is
``added_other`` (listed for review, the list is not extended in code).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Iterable

ADDITION_CLASSES = ("added_uncertainty", "added_test_or_model", "added_context", "added_referent",
                    "added_claim_text", "added_other")
UNCERTAINTY_MARKS = ("errorbar", "errorband", "boxplot")
CLAIM_WORDS = re.compile(r"support|differ|higher|lower|greater|less than|more than|significant|reject|"
                         r"\bp\s*[<=>]|confirm|exceed|hypothesis", re.I)


def inventory(facts: dict) -> list[dict]:
    shown = facts.get("shown") or {}
    out, seen = [], set()

    def add(e):
        if e["id"] not in seen:
            seen.add(e["id"])
            out.append(e)
    for v in shown.get("views") or []:
        for u in v.get("units") or []:
            add({"id": f"unit:{u['path']}", "type": "unit", "role": u.get("role"), "mark": u.get("mark"),
                 "view": v.get("index")})
            for ch, e in (u.get("encoding") or {}).items():
                if isinstance(e, dict) and e.get("field") and u.get("data") and e.get("type") == "quantitative":
                    add({"id": f"field:{u['data']}:{e['field']}", "type": "field", "view": v.get("index")})
    for t in shown.get("texts") or []:
        src = str(t.get("source", ""))
        if (src.startswith("title@") or src.startswith("subtitle@") or src.startswith("text-mark@")) \
                and ".encoding" not in src:                # tooltip / channel titles label other elements
            add({"id": f"text:{src}", "type": "text", "text": str(t.get("text", ""))[:200]})
    for c in facts.get("calls") or []:
        add({"id": f"call:{c.get('name')}@L{c.get('line')}", "type": "call", "family": c.get("family"),
             "interval": c.get("interval")})
    return out


def _field_units(facts: dict) -> dict:
    out = defaultdict(list)
    for v in (facts.get("shown") or {}).get("views") or []:
        for u in v.get("units") or []:
            for e in (u.get("encoding") or {}).values():
                if isinstance(e, dict) and e.get("field") and u.get("data"):
                    out[f"field:{u['data']}:{e['field']}"].append(u)
    return out


def linked_elements(facts: dict, witnesses: Iterable) -> set:
    linked = set()
    for w in witnesses:
        if w is not None:
            linked |= set(w.data.get("elements") or [])
    fu = _field_units(facts)
    for el in list(linked):
        if el.startswith("field:"):
            linked |= {f"unit:{u['path']}" for u in fu.get(el, [])}
        if el.startswith("text:text-mark@"):
            linked.add("unit:" + el[len("text:text-mark@"):])
        if el.startswith("unit:"):
            linked.add("text:text-mark@" + el[len("unit:"):])
    return linked


def classify(e: dict, facts: dict, linked_views: set) -> str:
    fu = _field_units(facts)
    if e["type"] == "call":
        return "added_test_or_model"
    if e["type"] == "text":
        return "added_claim_text" if CLAIM_WORDS.search(e.get("text", "")) else "added_other"
    roles = [e.get("role")] if e["type"] == "unit" else [u.get("role") for u in fu.get(e["id"], [])]
    marks = [e.get("mark")] if e["type"] == "unit" else [u.get("mark") for u in fu.get(e["id"], [])]
    if roles and all(r in ("interval", "distribution") for r in roles) or any(m in UNCERTAINTY_MARKS for m in marks):
        return "added_uncertainty"
    if roles and all(r in ("reference", "reference-series") for r in roles):
        return "added_referent"
    if e.get("view") is not None and linked_views and e["view"] not in linked_views:
        return "added_context"
    return "added_other"


def additions(facts: dict, verdicts: list) -> dict:
    """``{"total", "linked", "added": [{"element", "type", "class", ...}]}`` for one
    (artifact, reference) pair; ``linked + len(added) == total``."""
    inv = inventory(facts)
    linked = linked_elements(facts, [v.witness for v in verdicts])
    ids = {e["id"] for e in inv}
    linked_views = {e.get("view") for e in inv if e["id"] in linked and e.get("view") is not None}
    added = [{"element": e["id"], "type": e["type"], "class": classify(e, facts, linked_views),
              **({"text": e["text"]} if e["type"] == "text" else {}),
              **({"role": e.get("role"), "mark": e.get("mark")} if e["type"] == "unit" else {})}
             for e in inv if e["id"] not in linked]
    n_linked = len(ids & linked)
    assert n_linked + len(added) == len(inv), "additions do not reconcile"
    root = next((v for v in verdicts if v.field_id == "qty.root"), None)
    complete = root is not None and root.outcome != "abstain"
    return {"total": len(inv), "linked": n_linked, "added": added, "complete": complete,
            **({} if complete else {"incomplete_reason": f"qty.root abstained ({root.reason})" if root else "no root"})}


def summarize(rows: list[dict]) -> dict:
    """Per (cond, ref_source): counts per class and the share of artifacts with ≥ 1 addition."""
    by = defaultdict(Counter)
    arts = defaultdict(set)
    with_add = defaultdict(set)
    incomplete = Counter()
    for r in rows:
        key = f"{r['cond']}/{r['ref_source']}"
        if not r.get("complete", True):
            incomplete[key] += 1
            continue
        arts[key].add(r["hyp"])
        for a in r["added"]:
            by[key][a["class"]] += 1
            with_add[key].add(r["hyp"])
    return {k: {"classes": dict(sorted(by[k].items())), "artifacts": len(arts[k]),
                "incomplete_pairs": incomplete[k],
                "with_addition": len(with_add[k]),
                "share_with_addition": round(len(with_add[k]) / len(arts[k]), 3) if arts[k] else 0.0}
            for k in sorted(set(arts) | set(incomplete))}
