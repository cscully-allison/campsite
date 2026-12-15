"""Specialization detectors (rev. 2, A5; phase 4 check 6).

One detector per open-slot type that occurs in the references (``Reference.open_slots``).
Each slot gets one row ``slot:<field><path>`` with outcome:

  - ``specialized``: the artifact commits to a value; the witness records ``value`` and
    ``where``: ``chart`` (visible to the reader, D1) or ``code_only`` (e.g. a library
    default or a kwarg nobody sees);
  - ``left_open``: the search was complete and found no commitment (the witness lists
    what was searched);
  - ``abstain(reason)``: the detector cannot decide (direction-from-text with no closed
    pattern, no traced call, ...).

Slot types: direction (comparator ``!=`` / ᚦ), extent (ref.value ᚦ), breakpoint (ᚦ in a
condition), predictors, component (model params), uncertainty_form (``underspecified``).
"""

from __future__ import annotations

import re
from typing import Optional

from ..values import cb11_arm_items, cb11_arm_label
from .reference import Cross, THORN
from .witness import FieldVerdict, Witness, abstain

ONE_SIDED = {"greater", "less", "larger", "smaller"}
NULL_KWARGS = ("value", "popmean", "mu", "null", "value1", "null_value")
COMPARATIVES = ("higher", "greater", "more", "longer", "larger", "lower", "less", "shorter", "fewer", "smaller")
COMPONENT_CLASS = {"GaussianMixture": "gaussian", "BayesianGaussianMixture": "gaussian"}


def _row(slot: str, value, where: str, **data) -> FieldVerdict:
    return FieldVerdict(slot, "specialized", Witness("commitment", {"value": value, "where": where, **data}))


def _open(slot: str, **searched) -> FieldVerdict:
    return FieldVerdict(slot, "left_open", Witness("search", {"explanation": "no commitment found", **searched}))


def _calls(ctx) -> list[dict]:
    return ctx.facts.get("calls") or []


def _kwargs(c: dict) -> dict:
    kw = c.get("kwargs")
    return kw if isinstance(kw, dict) else {}


# ── direction ─────────────────────────────────────────────────────────────────


def _arm_labels(ctx) -> list[str]:
    labels = []
    conds = ctx.ref.get("conditions")
    for c in conds if isinstance(conds, list) else []:
        for m in (c.members if isinstance(c, Cross) else [c]):
            if m.role == "contrast-arm":
                items = cb11_arm_items(m.values, m.attr) or []
                labels += [cb11_arm_label(i, m.attr) for i in items
                           if isinstance(i, str) and i and i not in ("ALL", "COMPLEMENT")]
    for p in ctx.legacy.get("plotted") or []:
        labels += [str(v) for v in (p.get("lineage") or {}).get("group_values") or []]
    return sorted({l for l in labels if len(l) >= 2}, key=lambda s: (-len(s), s))


def _eq(a, b) -> bool:
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1.0)


def _claim_commitment(ctx, slot: str, directional: bool) -> Optional[FieldVerdict]:
    """A stated claim ``<op> <number>`` in the chart: the evidence that realizes a concrete
    comparator / ref.value also commits the open one (read in the reference's operand order)."""
    from .verifier import _MIRROR, _reflect, orientation_state, value_claims
    k = ctx.ref.get("ref.value")
    num = float(k) if isinstance(k, (int, float)) and not isinstance(k, bool) else None
    # thresholds are inequalities: "F = 9,515.7" / "df = 3" report a statistic, not an extent
    claims = [c for c in value_claims(ctx) if (num is None or _eq(c["value"], num))
              and c["op"] in ("<", "<=", ">", ">=")]
    if not claims:
        return None
    c = claims[0]
    st = orientation_state(ctx, getattr(ctx, "code", None))
    if st["ordered"] and st["rev"] is None and (directional or c["value"] != 0):
        return abstain(slot, "orientation_unknown",
                       f"the chart states '{c['op']} {c['value']:g}' but its operand order for {st['arms']} is unknown")
    rev, kind = bool(st["rev"]), st["kind"] or "difference"
    if directional:
        value = _MIRROR[c["op"]] if rev else c["op"]
    else:
        value = _reflect(c["value"], kind) if rev and c["value"] != 0 else c["value"]
    return _row(slot, value, "chart", claim=c, reflected=rev, elements=[c["element"]])


def direction(ctx, slot: str) -> FieldVerdict:
    claimed = _claim_commitment(ctx, slot, directional=True)
    if claimed is not None:
        return claimed
    for c in _calls(ctx):
        alt = str(_kwargs(c).get("alternative", "")).strip("'\"").lower()
        if alt in ONE_SIDED:
            return _row(slot, alt, "code_only", call=c.get("name"), line=c.get("line"),
                        elements=[f"call:{c.get('name')}@L{c.get('line')}"])
    labels = _arm_labels(ctx)
    words = "|".join(COMPARATIVES)
    for t in ctx.texts():
        text = str(t.get("text", ""))
        for a in labels:
            for b in labels:
                if a == b or a not in text or b not in text:
                    continue
                pa, pb = re.escape(a), re.escape(b)
                m = re.search(rf"(?<!\w){pa}(?!\w)[^.;\n]{{0,40}}?\b({words})\b\s+than\b[^.;\n]{{0,20}}?(?<!\w){pb}(?!\w)",
                              text, re.I) or re.search(rf"(?<!\w){pa}(?!\w)\s*(>|<|≥|≤)\s*(?<!\w){pb}(?!\w)", text)
                if m:
                    return _row(slot, f"{a} {m.group(1)} {b}", "chart", text=text[:200],
                                elements=[f"text:{t.get('source', '')}"])
    for u in ctx.units():
        if u.get("mark") in ("rect", "area") and u.get("role") in ("reference", "interval"):
            d = u.get("datum") or {}
            for a, b in (("x", "x2"), ("y", "y2")):
                if (a in d) != (b in d) and (a in d or b in d):
                    return _row(slot, f"one-sided band at {d.get(a, d.get(b))}", "chart",
                                unit=u["path"], elements=[f"unit:{u['path']}"])
    return abstain(slot, "no_closed_pattern", "no one-sided test, comparative claim naming the arms, or one-sided band")


# ── extent ────────────────────────────────────────────────────────────────────


def extent(ctx, slot: str) -> FieldVerdict:
    from .verifier import reference_rules
    rules = [r for r in reference_rules(ctx) if r["value"] != 0]
    if rules:
        r = rules[0]
        return _row(slot, r["value"], "chart", rule=r, elements=[f"unit:{r['unit']}"])
    claimed = _claim_commitment(ctx, slot, directional=False)
    if claimed is not None:
        return claimed
    for c in _calls(ctx):
        for k in NULL_KWARGS:
            v = _kwargs(c).get(k)
            try:
                fv = float(str(v))
            except (TypeError, ValueError):
                continue
            if fv != 0:
                return _row(slot, fv, "code_only", call=c.get("name"), kwarg=k, line=c.get("line"),
                            elements=[f"call:{c.get('name')}@L{c.get('line')}"])
    return _open(slot, rules=[r for r in reference_rules(ctx)][:6],
                 calls=[c.get("name") for c in _calls(ctx)])


# ── breakpoint ────────────────────────────────────────────────────────────────


def _cond_at(ctx, path: str):
    m = re.match(r"\[(\d+)\](?:\.cross\[(\d+)\])?", path)
    c = ctx.ref.get("conditions")[int(m.group(1))]
    return c.members[int(m.group(2))] if m.group(2) is not None and isinstance(c, Cross) else c


def breakpoint_(ctx, slot: str, path: str) -> FieldVerdict:
    cond = _cond_at(ctx, path)
    attr = str(cond.attr).lower()
    preds = [str(e.get("pred")) for e in ctx.legacy.get("events") or [] if e.get("kind") in ("filter", "label")
             and e.get("pred")]
    for p in ctx.legacy.get("plotted") or []:
        preds += [str(t) for t in (((p.get("lineage") or {}).get("lineage") or {}).get("filters") or [])]
    lits = ctx.facts.get("code_literals") or []
    texts = " ".join(str(t.get("text", "")) for t in ctx.texts())
    on_attr = [p for p in dict.fromkeys(preds) if attr and attr in p.lower()]
    for p in on_attr:
        for num in re.findall(r"[<>=]=?\s*(-?\d+(?:\.\d+)?)", p):
            v = float(num)
            if any(abs(v - x) <= 1e-9 * max(abs(v), 1.0) for x in lits):
                where = "chart" if re.search(rf"(?<![\d.]){re.escape(num)}(?![\d])", texts) else "code_only"
                return _row(slot, p, where, attr=attr, constant=v)
    if on_attr:
        return _open(slot, attr=attr, predicates=on_attr[:6], explanation="breakpoint estimated from the data")
    return abstain(slot, "no_commitment_found", f"no traced predicate on {attr}")


# ── model slots ───────────────────────────────────────────────────────────────


def _model_calls(ctx, path: str):
    i = int(re.match(r"\[(\d+)\]", path).group(1))
    m = ctx.ref.get("qty.model")[i]
    return m, [c for c in _calls(ctx) if c.get("family") == m.family]


def predictors(ctx, slot: str, path: str) -> FieldVerdict:
    from .verifier import _call_columns, _model_vars
    m, fam = _model_calls(ctx, path)
    if not fam:
        return abstain(slot, "no_traced_model_call", m.family)
    extra = sorted(_call_columns(fam[0], ctx.legacy) - _model_vars(m) - {THORN.text})
    elements = [f"call:{fam[0].get('name')}@L{fam[0].get('line')}"]
    if extra:
        return _row(slot, extra[:8], "code_only", call=fam[0]["name"], elements=elements)
    return _open(slot, call=fam[0]["name"], variables=sorted(_call_columns(fam[0], ctx.legacy))[:12], elements=elements)


def component(ctx, slot: str, path: str) -> FieldVerdict:
    m, fam = _model_calls(ctx, path)
    if not fam:
        return abstain(slot, "no_traced_model_call", m.family)
    c = fam[0]
    name = str(c.get("name", "")).split(".")[-1]
    value = {"class": COMPONENT_CLASS.get(name, name)}
    for k in ("covariance_type", "n_components", "k_regimes"):
        if k in _kwargs(c):
            value[k] = _kwargs(c)[k]
    return _row(slot, value, "code_only", call=c.get("name"), line=c.get("line"),
                elements=[f"call:{c.get('name')}@L{c.get('line')}"])


# ── uncertainty form ──────────────────────────────────────────────────────────


def uncertainty_form(ctx, slot: str) -> FieldVerdict:
    from .verifier import uncertainty_evidence
    ev = uncertainty_evidence(ctx)
    if ev["forms_shown"]:
        return _row(slot, ev["forms_shown"], "chart", elements=ev["elements"], lineage=ev["lineage"])
    if ev["forms_computed"]:
        return _row(slot, ev["forms_computed"], "code_only", computed=ev["computed"])
    return _open(slot, **ev["shown"], **ev["computed"])


# ── dispatch ──────────────────────────────────────────────────────────────────


def detect_slots(ctx) -> list[FieldVerdict]:
    out = []
    for field_id, path, kind in ctx.ref.open_slots():
        slot = f"slot:{field_id}{path}"
        if kind == "direction":
            out.append(direction(ctx, slot))
        elif kind == "extent":
            out.append(extent(ctx, slot))
        elif kind == "breakpoint":
            out.append(breakpoint_(ctx, slot, path))
        elif kind == "predictors":
            out.append(predictors(ctx, slot, path))
        elif kind == "component":
            out.append(component(ctx, slot, path))
        elif kind == "uncertainty_form":
            out.append(uncertainty_form(ctx, slot))
        else:
            out.append(abstain(slot, "no_detector", kind))
    return out
