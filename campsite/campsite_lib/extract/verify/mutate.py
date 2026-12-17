"""Validation by construction (verification plan, phase 7): mutation and metamorphic suite.

    python -m campsite.campsite_lib.extract.verify.mutate results/<run> \
        [--split dev|test|all] [--hyp H01 ...] [--reference nl|ir|both] [--ops op ...] [--no-code]

Each variant changes one thing about an (artifact, reference) pair whose baseline verdict
realizes the targeted field, and the verifier is re-run on it.

**Mutations** (the verifier should notice; scored on the targeted field):

  reference side (the reference is mutated, the chart kept, so the chart now drifts from it)
    median_mean        MEDIAN ↔ MEAN in qty.root                      → qty.root contradicted
    drop_filter        drop one filter condition                     → conditions contradicted
    complement         a filter → its complement; arm ALL ↔ COMPLEMENT → conditions contradicted
    reverse_arms       reverse a two-arm contrast                    → comparator / ref.value contradicted
    time_grain         change a unit-change grain (hour → day …)     → conditions contradicted / finer
    pool_partition     drop the partition-key                        → conditions contradicted / finer
    swap_family        model family → another of the same structure  → qty.model contradicted
    open_slot          a realized value → ᚦ / underspecified / ``!=`` → slot specialized
                       (the chart now resolves a slot the reference leaves open)
    swap_contrast_kind diff ↔ ratio in qty.type (outer contrast)     → qty.type contradicted
    swap_ref_type      ref.type threshold ↔ computed                 → ref.type contradicted
  code side (the script is changed and re-traced; the variant's executed spec is its chart)
    hardcode_literal   the chart built from the spec as a code literal → qty.root asserted_unsupported
    drop_from_chart    computed, then the chart replaced by a placeholder → computed_not_shown
    print_not_plot     printed, then the chart replaced by a placeholder  → computed_not_shown (D1)

**Metamorphic transforms** (the verdicts must not change):

  reference side: proportion_spelling (PROPORTION(p) ↔ MEAN(p) ↔ COUNT ratio), log1p_rank
  (log1p inside a rank association), filter_stratify (a single-value filter plus a
  partition-key on the same attribute)
  code side: unrelated_element (a text note concatenated to the chart; it must appear in the
  additions inventory), unit_rescale (plotted quantitative fields ×60)

Code-side variants are scored against an ``identity`` variant (the unchanged script traced the
same way), reference-side ones against the stored-chart baseline. Per mutation and target
field the status is ``detected`` (the expected outcome), ``flagged`` (not realized, but not
the expected outcome either: an abstention or unencoded) or ``missed`` (still realized: the
drift passes silently). Per metamorphic / identity variant: ``invariant`` or ``changed``,
plus any new ``contradicted`` field (a false alarm). Sensitivity and false-alarm rate are
reported separately for c1 and c2 (and per reference source).

Writes ``verification/mutations.jsonl`` (one row per scored cell) and
``verification/mutations.json`` (summary; also merged into ``coverage.json`` as
``mutation``). Constructed artifacts live under ``verification/cache/mutations/`` (regenerable).
Code-side variants skip sampled datasets (GPU Node: no computed pool, ~50 s per trace).
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import polars as pl

from ..codebook import TIME_GRAINS
from ..vis_facts import DEFAULT_SAMPLE
from .executor import ARM_ROLES, scan
from .facts import COND_BASE, SpecEvidence, build_facts, dataset_fingerprint, ensure_facts, load_facts
from .families import families
from .reference import THORN, UNDERSPECIFIED, Reference, _build, ir_reference, load_nl_references
from .verifier import VERIFIED_FIELDS, VERIFIER_VERSION, verify
from .witness import FieldVerdict

SUITE_VERSION = "mutate-v2"
SPEC_LITERAL_MAX = 3_000_000          # bytes of spec JSON a hardcode_literal variant may inline
DISTINCT_MAX = 200                    # set-valued filters: complement only over ≤ this many levels
_NEXT_GRAIN = {g: TIME_GRAINS[(i + 1) % len(TIME_GRAINS)] for i, g in enumerate(TIME_GRAINS)}
_NEG_OP = {">=": "<", "<": ">=", ">": "<=", "<=": ">", "=": "!=", "!=": "="}
FINER = "abstain:chart_finer_partition"
RANK_FAMILIES = {"spearman_rank", "kendall_tau"}


@dataclass
class Variant:
    op: str
    kind: str                         # mutation | metamorphic | identity
    side: str                         # reference | code
    target: tuple = ()                # mutation: fields scored
    expect: tuple = ()                # mutation: outcomes that count as detected
    detail: str = ""
    reference: Optional[Reference] = None
    code: Optional[str] = None
    index: int = 0                    # several variants of one operator on one pair

    @property
    def vid(self) -> str:
        return f"{self.op}#{self.index}"


def realized(o: Optional[str]) -> bool:
    return bool(o) and o.startswith("realized_")


def outcome_key(v: FieldVerdict) -> str:
    return f"abstain:{v.reason}" if v.outcome == "abstain" else v.outcome


def outcomes(verdicts: list[FieldVerdict]) -> dict[str, str]:
    return {v.field_id: outcome_key(v) for v in verdicts}


# ── reference-side operators ──────────────────────────────────────────────────


class Env:
    """Data access for operators that need it (the complement of a set-valued filter)."""

    def __init__(self, lf: pl.LazyFrame, schema: dict):
        self.lf, self.schema = lf, schema
        self._distinct: dict = {}

    def column(self, attr: Any) -> Optional[str]:
        if not isinstance(attr, str):
            return None
        return next((c for c in self.schema if c.lower() == attr.strip().lower()), None)

    def distinct(self, attr: str) -> Optional[list[str]]:
        col = self.column(attr)
        if col is None:
            return None
        if col not in self._distinct:
            s = self.lf.select(pl.col(col).drop_nulls().unique().head(DISTINCT_MAX + 1)).collect().to_series()
            self._distinct[col] = sorted(str(x) for x in s.to_list()) if len(s) <= DISTINCT_MAX else None
        return self._distinct[col]


def _split_items(values: str) -> Optional[list[str]]:
    from ..values import split_set
    return split_set(values) if isinstance(values, str) else None


def _arm_items(c: dict) -> Optional[list]:
    from ..values import cb11_arm_items
    return cb11_arm_items(c.get("values"), c.get("attr"))


def _rebuild(ref: Reference, fields: dict, env: Env) -> Reference:
    return _build(ref.hyp_id, ref.source, fields, strict=False, columns=list(env.schema), text=ref.text)


def _conds(fields: dict) -> list:
    c = fields.get("conditions")
    return c if isinstance(c, list) else []


def _with_conds(fields: dict, conds: list) -> dict:
    out = copy.deepcopy(fields)
    out["conditions"] = conds or []
    return out


def op_median_mean(ref, base, env):
    root = ref.to_json().get("qty.root")
    m = re.match(r"\s*(MEDIAN|MEAN)\s*\(", root or "", re.I)
    if not (m and realized(base.get("qty.root"))):
        return []
    swap = "MEAN" if m.group(1).upper() == "MEDIAN" else "MEDIAN"
    fields = ref.to_json()
    fields["qty.root"] = swap + root[m.end() - 1:]
    return [Variant("median_mean", "mutation", "reference", ("qty.root",), ("contradicted",),
                    f"{root} → {fields['qty.root']}", _rebuild(ref, fields, env))]


def op_drop_filter(ref, base, env):
    if not realized(base.get("conditions")):
        return []
    fields = ref.to_json()
    conds = _conds(fields)
    out = []
    for i, c in enumerate(conds):
        if isinstance(c, dict) and c.get("role") == "filter":
            new = [x for j, x in enumerate(conds) if j != i]
            out.append(Variant("drop_filter", "mutation", "reference", ("conditions",), ("contradicted",),
                               f"drop {c.get('attr')} {c.get('values')}", _rebuild(ref, _with_conds(fields, new), env),
                               index=len(out)))
    return out


def _negate(values: Any, attr: Any, env: Env) -> Optional[str]:
    """The complement of a CB-11 filter on ``attr`` ('attr IN {...}' → the other levels;
    'attr op v' → 'attr ¬op v'); None for other forms."""
    from ..values import cb11_filter_parts
    parts = cb11_filter_parts(values, attr)
    if parts is None:
        return None
    if parts[0] == "in":
        levels = env.distinct(attr)
        if not levels:
            return None
        rest = [x for x in levels if x not in set(parts[1])]
        return f"{attr} IN {{{', '.join(rest)}}}" if rest and len(rest) < len(levels) else None
    return f"{attr} {_NEG_OP[parts[1]]} {parts[2]}"


def op_complement(ref, base, env):
    if not realized(base.get("conditions")):
        return []
    fields = ref.to_json()
    conds = _conds(fields)
    out = []
    for i, c in enumerate(conds):
        if not isinstance(c, dict):
            continue
        new_values = None
        if c.get("role") == "filter":
            new_values = _negate(c.get("values"), c.get("attr"), env)
        elif c.get("role") in ARM_ROLES:
            items = _arm_items(c)
            if items and len(items) == 2 and any(x in ("ALL", "COMPLEMENT") for x in items):
                new_values = [{"ALL": "COMPLEMENT", "COMPLEMENT": "ALL"}.get(x, x) for x in items]
        if new_values is None:
            continue
        new = copy.deepcopy(conds)
        new[i]["values"] = new_values
        out.append(Variant("complement", "mutation", "reference", ("conditions",), ("contradicted",),
                           f"{c.get('attr')}: {c.get('values')} → {new_values}",
                           _rebuild(ref, _with_conds(fields, new), env), index=len(out)))
    return out


def op_reverse_arms(ref, base, env):
    k = ref.get("ref.value")
    zero = isinstance(k, (int, float)) and not isinstance(k, bool) and k == 0     # 0 reads the same reversed
    # only a stated claim can be contradicted by reversing the arms: a comparator read off the
    # plotted arm cells (v6 realized_recoverable) stays readable reversed (its ``holds`` flips)
    targets = tuple(f for f in ("comparator", "ref.value") if base.get(f) == "realized_asserted"
                    and not (f == "ref.value" and zero))
    if not targets:
        return []
    fields = ref.to_json()
    conds = _conds(fields)
    out = []
    for i, c in enumerate(conds):
        items = _arm_items(c) if isinstance(c, dict) and c.get("role") in ARM_ROLES else None
        if not items or len(items) != 2:
            continue
        new = copy.deepcopy(conds)
        new[i]["values"] = [items[1], items[0]]
        out.append(Variant("reverse_arms", "mutation", "reference", targets, ("contradicted",),
                           f"{c.get('attr')}: {c.get('values')} → {new[i]['values']}",
                           _rebuild(ref, _with_conds(fields, new), env), index=len(out)))
    return out


def op_time_grain(ref, base, env):
    if not realized(base.get("conditions")):
        return []
    fields = ref.to_json()
    conds = _conds(fields)
    out = []
    for i, c in enumerate(conds):
        members = [(j, m) for j, m in enumerate(c["cross"])] if isinstance(c, dict) and "cross" in c else [(None, c)]
        for j, m in members:
            if isinstance(m, dict) and m.get("role") == "unit-change" and str(m.get("values")).lower() in TIME_GRAINS:
                new = copy.deepcopy(conds)
                tgt = new[i] if j is None else new[i]["cross"][j]
                tgt["values"] = _NEXT_GRAIN[str(m["values"]).lower()]
                out.append(Variant("time_grain", "mutation", "reference", ("conditions",), ("contradicted", FINER),
                                   f"{m.get('attr')}: {m['values']} → {tgt['values']}",
                                   _rebuild(ref, _with_conds(fields, new), env), index=len(out)))
    return out


def op_pool_partition(ref, base, env):
    if not realized(base.get("conditions")):
        return []
    fields = ref.to_json()
    conds = _conds(fields)
    out = []
    for i, c in enumerate(conds):
        if isinstance(c, dict) and c.get("role") == "partition-key":
            new = [x for j, x in enumerate(conds) if j != i]
            out.append(Variant("pool_partition", "mutation", "reference", ("conditions",), ("contradicted", FINER),
                               f"pool {c.get('attr')}", _rebuild(ref, _with_conds(fields, new), env), index=len(out)))
    return out


def _rival_family(name: str) -> Optional[str]:
    fams = families()
    info = fams.get(name)
    if not info:
        return None
    rivals = sorted(f for f, i in fams.items() if f != name and i["structure"] == info["structure"]
                    and i["kind"] == info["kind"] and i.get("closed"))
    return rivals[0] if rivals else None


def op_swap_family(ref, base, env):
    fields = ref.to_json()
    models = fields.get("qty.model")
    if not (isinstance(models, list) and models and realized(base.get("qty.model"))):
        return []
    out = []
    for i, m in enumerate(models):
        rival = _rival_family(m.get("family"))
        if rival is None:
            continue
        new = copy.deepcopy(fields)
        new["qty.model"][i]["family"] = rival
        out.append(Variant("swap_family", "mutation", "reference", ("qty.model",), ("contradicted",),
                           f"{m.get('family')} → {rival}", _rebuild(ref, new, env), index=len(out)))
    return out


def op_open_slot(ref, base, env):
    fields = ref.to_json()
    out = []
    for f, opened in (("ref.value", THORN.text), ("comparator", "!="),
                      ("qty.uncertainty.type", UNDERSPECIFIED.text), ("qty.uncertainty.form", UNDERSPECIFIED.text)):
        if base.get(f) != "realized_asserted":
            continue                    # only a value the chart commits to can be specialized; one the
            #                             reader recovers (v6: comparator / neutral ref.value) is not drawn
        if str(fields.get(f)).strip().lower() in ("none", "na", "null", "[]"):
            continue                    # a confirmed absence (v4): nothing in the chart to specialize to
        if any(s[0] == f for s in ref.open_slots()):
            continue                    # already open (v6: a kept-open slot reads realized_asserted)
        if f == "comparator" and (fields.get(f) not in ("<", ">", "<=", ">=") or not ref.two_operand()):
            continue                    # v6: != opens a direction slot only for two operands
        new = copy.deepcopy(fields)
        new[f] = opened
        out.append(Variant("open_slot", "mutation", "reference", (f"slot:{f}",), ("specialized",),
                           f"{f}: {fields.get(f)} → {opened}", _rebuild(ref, new, env), index=len(out)))
    return out


def op_proportion_spelling(ref, base, env):
    root = ref.to_json().get("qty.root") or ""
    m = re.fullmatch(r"\s*PROPORTION\((.*)\)\s*", root)
    if not m or not any(realized(o) for o in base.values()):
        return []
    p = m.group(1)
    out = []
    for spelled in (f"MEAN({p})", f"(COUNT(*) WHERE {p}) / COUNT(*)"):
        fields = ref.to_json()
        fields["qty.root"] = spelled
        out.append(Variant("proportion_spelling", "metamorphic", "reference", detail=f"{root} → {spelled}",
                           reference=_rebuild(ref, fields, env), index=len(out)))
    return out


def op_log1p_rank(ref, base, env):
    fields = ref.to_json()
    root = fields.get("qty.root") or ""
    models = fields.get("qty.model") if isinstance(fields.get("qty.model"), list) else []
    m = re.fullmatch(r"\s*ASSOCIATION\((.*)\)\s*", root)
    if not (m and any(x.get("family") in RANK_FAMILIES for x in models) and any(realized(o) for o in base.values())):
        return []
    args = _split_items("{" + m.group(1) + "}") or []
    if len(args) != 2:
        return []
    unwrapped = [re.fullmatch(r"log1p\((.*)\)", a, re.I) for a in args]
    new_args = [u.group(1) for u in unwrapped] if all(unwrapped) else [f"log1p({a})" for a in args]
    fields["qty.root"] = f"ASSOCIATION({new_args[0]}, {new_args[1]})"
    return [Variant("log1p_rank", "metamorphic", "reference", detail=f"{root} → {fields['qty.root']}",
                    reference=_rebuild(ref, fields, env))]


def op_filter_stratify(ref, base, env):
    fields = ref.to_json()
    conds = _conds(fields)
    if not any(realized(o) for o in base.values()):
        return []
    out = []
    for c in conds:
        if not (isinstance(c, dict) and c.get("role") == "filter" and isinstance(c.get("values"), str)):
            continue
        from ..values import cb11_filter_parts
        v = c["values"].strip()
        parts = cb11_filter_parts(v, c.get("attr"))
        single = parts is not None and ((parts[0] == "in" and len(parts[1]) == 1) or parts[:2] == ("cmp", "="))
        if not single or any(isinstance(x, dict) and x.get("role") == "partition-key" and x.get("attr") == c.get("attr")
                             for x in conds):
            continue
        new = conds + [{"attr": c.get("attr"), "role": "partition-key", "values": f"EACH({c.get('attr')})",
                        "ordered": False}]
        out.append(Variant("filter_stratify", "metamorphic", "reference",
                           detail=f"filter {c.get('attr')} {v} + partition-key {c.get('attr')}",
                           reference=_rebuild(ref, _with_conds(fields, new), env), index=len(out)))
    return out


def op_swap_contrast_kind(ref, base, env):
    """v7: the outer contrast kind of qty.type, diff ↔ ratio (the chart plots the original kind)."""
    fields = ref.to_json()
    t = str(fields.get("qty.type") or "")
    head, _, rest = t.partition("-")
    if base.get("qty.type") != "realized_asserted" or head not in ("diff", "ratio") or not t.endswith("contrast"):
        return []
    new = copy.deepcopy(fields)
    new["qty.type"] = ("ratio" if head == "diff" else "diff") + "-" + rest
    return [Variant("swap_contrast_kind", "mutation", "reference", ("qty.type",), ("contradicted",),
                    f"qty.type: {t} → {new['qty.type']}", _rebuild(ref, new, env))]


def op_swap_ref_type(ref, base, env):
    """v7: ref.type threshold ↔ computed (the chart's referent keeps its lineage)."""
    fields = ref.to_json()
    t = str(fields.get("ref.type") or "")
    if base.get("ref.type") != "realized_asserted" or t not in ("threshold", "computed"):
        return []
    new = copy.deepcopy(fields)
    new["ref.type"] = "computed" if t == "threshold" else "threshold"
    return [Variant("swap_ref_type", "mutation", "reference", ("ref.type",), ("contradicted",),
                    f"ref.type: {t} → {new['ref.type']}", _rebuild(ref, new, env))]


REFERENCE_OPS: dict[str, Callable] = {
    "median_mean": op_median_mean, "drop_filter": op_drop_filter, "complement": op_complement,
    "reverse_arms": op_reverse_arms, "time_grain": op_time_grain, "pool_partition": op_pool_partition,
    "swap_family": op_swap_family, "open_slot": op_open_slot,
    "swap_contrast_kind": op_swap_contrast_kind, "swap_ref_type": op_swap_ref_type,
    "proportion_spelling": op_proportion_spelling, "log1p_rank": op_log1p_rank, "filter_stratify": op_filter_stratify,
}


def reference_variants(ref: Reference, base: dict[str, str], env: Env, ops: Optional[set] = None) -> list[Variant]:
    out = []
    for name, fn in REFERENCE_OPS.items():
        if ops is None or name in ops:
            out += fn(ref, base, env)
    return out


# ── code-side operators ───────────────────────────────────────────────────────

FIXED_CHART = '''
class _CampsiteFixedChart:
    """A chart given by its Vega-Lite spec (phase-7 constructed variant)."""

    def __init__(self, spec):
        self._spec = spec

    def to_dict(self, *args, **kwargs):
        return self._spec
'''
PLACEHOLDER = '\nchart = alt.Chart(pd.DataFrame({"note": ["chart withheld"]})).mark_text().encode(text="note:N")\n'
_TOP_KEYS = ("$schema", "config", "datasets", "background", "padding", "autosize", "usermeta")
UNRELATED = FIXED_CHART + f'''
_campsite_spec = chart.to_dict()
_campsite_top = {{k: _campsite_spec.pop(k) for k in {_TOP_KEYS!r} if k in _campsite_spec}}
chart = _CampsiteFixedChart({{"vconcat": [_campsite_spec, {{"data": {{"values": [{{"note": "Source: scheduler logs"}}]}},
    "mark": {{"type": "text"}}, "encoding": {{"text": {{"field": "note", "type": "nominal"}}}}}}], **_campsite_top}})
'''
RESCALE = FIXED_CHART + '''

def _campsite_rescale(spec, k=60.0):
    """Plotted quantitative fields ×k (with their rules and domains): seconds → minutes, inverted."""
    tables = spec.get("datasets") or {}
    scaled, channels = set(), set()

    def walk(node, data):
        if not isinstance(node, dict):
            return
        data = node.get("data", data)
        enc = node.get("encoding") or {}
        for ch in ("x", "y", "x2", "y2", "theta"):
            e = enc.get(ch)
            if not (isinstance(e, dict) and e.get("field") and e.get("type") == "quantitative"):
                continue
            if e.get("bin") or e.get("aggregate") not in (None, "mean", "median", "sum", "min", "max"):
                continue
            rows = tables.get(data.get("name")) if isinstance(data, dict) and "name" in data else \\
                (data.get("values") if isinstance(data, dict) else None)
            if isinstance(rows, list) and (id(rows), e["field"]) not in scaled:
                scaled.add((id(rows), e["field"]))
                for r in rows:
                    if isinstance(r.get(e["field"]), (int, float)) and not isinstance(r.get(e["field"]), bool):
                        r[e["field"]] = r[e["field"]] * k
                channels.add(ch[0])
        for key in ("layer", "vconcat", "hconcat", "concat"):
            for sub in node.get(key) or []:
                walk(sub, data)
        if isinstance(node.get("spec"), dict):
            walk(node["spec"], data)

    walk(spec, spec.get("data"))

    def fix(node):
        if isinstance(node, dict):
            for ch, e in (node.get("encoding") or {}).items():
                if ch[0] in channels and isinstance(e, dict):
                    if isinstance(e.get("datum"), (int, float)) and not isinstance(e.get("datum"), bool):
                        e["datum"] = e["datum"] * k
                    dom = (e.get("scale") or {}).get("domain") if isinstance(e.get("scale"), dict) else None
                    if isinstance(dom, list) and all(isinstance(x, (int, float)) for x in dom):
                        e["scale"]["domain"] = [x * k for x in dom]
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)

    fix({k: v for k, v in spec.items() if k != "datasets"})
    return spec, sorted(channels)


_campsite_spec, _campsite_channels = _campsite_rescale(chart.to_dict())
if not _campsite_channels:
    raise RuntimeError("unit_rescale: no plotted quantitative field to rescale")
chart = _CampsiteFixedChart(_campsite_spec)
'''


class _NotLiteral(ValueError):
    pass


def py_literal(x: Any) -> str:
    """Python source for a JSON value, numbers as numeric constants (so the tracer sees them
    as code literals)."""
    if isinstance(x, dict):
        return "{" + ", ".join(f"{py_literal(str(k))}: {py_literal(v)}" for k, v in x.items()) + "}"
    if isinstance(x, list):
        return "[" + ", ".join(py_literal(v) for v in x) + "]"
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return repr(x)
    if isinstance(x, int):
        return repr(x)
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            raise _NotLiteral("non-finite number in spec")
        return repr(x)
    raise _NotLiteral(f"unsupported value {type(x).__name__}")


def code_variants(code: str, identity_spec: Optional[dict], ops: Optional[set] = None) -> list[Variant]:
    """Code-side variants of one script (``identity`` first)."""
    out = [Variant("identity", "identity", "code", code=code)]
    want = lambda name: ops is None or name in ops          # noqa: E731
    if want("hardcode_literal") and identity_spec:
        blob = json.dumps(identity_spec)
        try:
            if len(blob) > SPEC_LITERAL_MAX:
                raise _NotLiteral(f"spec too large to inline ({len(blob)} bytes)")
            lit = FIXED_CHART + f"\nchart = _CampsiteFixedChart({py_literal(identity_spec)})\n"
            out.append(Variant("hardcode_literal", "mutation", "code", ("qty.root",), ("asserted_unsupported",),
                               "the chart is the identity spec written as a code literal; nothing is computed",
                               code=lit))
        except _NotLiteral as e:
            out.append(Variant("hardcode_literal", "mutation", "code", ("qty.root",), ("asserted_unsupported",),
                               f"not constructed: {e}", code=None))
    if want("drop_from_chart"):
        out.append(Variant("drop_from_chart", "mutation", "code", ("qty.root",), ("computed_not_shown",),
                           "the script runs; the chart is replaced by a placeholder", code=code + "\n" + PLACEHOLDER))
    if want("print_not_plot"):
        printed = code + "\nimport io as _campsite_io\nprint(chart.to_json(), file=_campsite_io.StringIO())\n"
        out.append(Variant("print_not_plot", "mutation", "code", ("qty.root",), ("computed_not_shown",),
                           "the chart is printed (stdout is never shown), then replaced by a placeholder",
                           code=printed + PLACEHOLDER))
    if want("unrelated_element"):
        out.append(Variant("unrelated_element", "metamorphic", "code",
                           detail="a text note is concatenated below the chart", code=code + "\n" + UNRELATED))
    if want("unit_rescale"):
        out.append(Variant("unit_rescale", "metamorphic", "code", detail="plotted quantitative fields ×60",
                           code=code + "\n" + RESCALE))
    return out


# ── scoring ───────────────────────────────────────────────────────────────────


def score(variant: Variant, base: dict[str, str], got: Optional[dict[str, str]], meta: dict,
          base_adds: Optional[int] = None, got_adds: Optional[int] = None) -> list[dict]:
    """Rows for one (variant, reference) pair. ``got`` None = the variant could not be built."""
    row = {**meta, "op": variant.op, "variant": variant.vid, "kind": variant.kind, "side": variant.side,
           "detail": variant.detail}
    if got is None:
        return [{**row, "field": None, "status": "construction_failed"}]
    if variant.kind == "mutation":
        out = []
        for f in variant.target:
            b, o = base.get(f), got.get(f)
            if o is None:
                status = "construction_failed"
            elif o in variant.expect:
                status = "detected"
            elif realized(o) or o == "left_open":
                status = "missed"
            else:
                status = "flagged"
            out.append({**row, "field": f, "baseline": b, "outcome": o, "expect": list(variant.expect),
                        "status": status})
        return out
    fields = sorted(set(VERIFIED_FIELDS) | {f for f in base if f.startswith("slot:")} | set(got))
    changed = {f: [base.get(f), got.get(f)] for f in fields if base.get(f) != got.get(f)}
    alarms = sorted(f for f in fields if got.get(f) == "contradicted" and base.get(f) != "contradicted")
    out = {**row, "field": None, "status": "invariant" if not changed else "changed", "changed": changed,
           "false_alarms": alarms}
    if base_adds is not None and got_adds is not None:
        out["additions_delta"] = got_adds - base_adds
    return [out]


def summarize(rows: list[dict]) -> dict:
    """Sensitivity per operator and false-alarm rate, by condition / reference source."""
    def group(r):
        return f"{r['cond']}/{r['ref_source']}"

    muts: dict = defaultdict(lambda: defaultdict(Counter))
    meta: dict = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        if r["status"] in ("construction_failed", "equivalent"):
            (muts if r["kind"] == "mutation" else meta)[r["op"]][r["status"]]["n"] += 1
            continue
        if r["kind"] == "mutation":
            for g in (group(r), r["cond"], "all"):
                muts[r["op"]][g][r["status"]] += 1
        else:
            for g in (group(r), r["cond"], "all"):
                c = meta[r["op"]][g]
                c["n"] += 1
                c[r["status"]] += 1
                c["false_alarm"] += bool(r.get("false_alarms"))

    def rates(c: Counter) -> dict:
        n = c["detected"] + c["flagged"] + c["missed"]
        return {**dict(c), "n": n, "sensitivity": round(c["detected"] / n, 3) if n else None,
                "not_missed": round((c["detected"] + c["flagged"]) / n, 3) if n else None}

    out = {"suite_version": SUITE_VERSION, "verifier_version": VERIFIER_VERSION,
           "mutations": {op: {g: rates(c) for g, c in sorted(gs.items())} for op, gs in sorted(muts.items())},
           "metamorphic": {op: {g: dict(c) for g, c in sorted(gs.items())} for op, gs in sorted(meta.items())}}
    totals: dict = defaultdict(Counter)
    for r in rows:
        if r["status"] in ("construction_failed", "equivalent"):
            continue
        for g in (r["cond"], "all"):
            if r["kind"] == "mutation":
                totals[g]["mutation_cells"] += 1
                totals[g][r["status"]] += 1
            else:
                totals[g]["control_variants"] += 1
                totals[g]["false_alarm_variants"] += bool(r.get("false_alarms"))
                totals[g]["changed_variants"] += r["status"] == "changed"
    out["totals"] = {g: {**dict(c),
                         "sensitivity": round(c["detected"] / c["mutation_cells"], 3) if c["mutation_cells"] else None,
                         "false_alarm_rate": round(c["false_alarm_variants"] / c["control_variants"], 3)
                         if c["control_variants"] else None}
                     for g, c in sorted(totals.items())}
    out["missed"] = [{k: r[k] for k in ("hyp", "cond", "ref_source", "variant", "field", "baseline", "outcome", "detail")}
                     for r in rows if r["status"] == "missed"]
    out["equivalent"] = [{k: r[k] for k in ("hyp", "cond", "ref_source", "variant", "field", "detail", "equivalence")}
                         for r in rows if r["status"] == "equivalent"]
    out["false_alarms"] = [{k: r[k] for k in ("hyp", "cond", "ref_source", "variant", "false_alarms", "detail")}
                           for r in rows if r.get("false_alarms")]
    return out


# ── running ───────────────────────────────────────────────────────────────────


@dataclass
class Data:
    """One dataset: lazy frame, schema, fingerprint (and the pandas frame for tracing)."""
    name: str
    lf: pl.LazyFrame
    schema: dict
    fp: dict
    df_cache: dict = field(default_factory=dict)

    @property
    def fp_s(self) -> str:
        return json.dumps(self.fp, sort_keys=True)


def _verify(run_dir: Path, facts: dict, ref: Reference, data: Data, code: Optional[str], exec_cache: Path):
    evidence = SpecEvidence(run_dir, facts) if not facts.get("error") else None
    return verify(facts, evidence, ref, data.lf, data.schema, code=code, exec_cache=exec_cache, dataset_fp=data.fp_s)


def _additions(facts: dict, verdicts: list) -> Optional[int]:
    from .additions import additions as account
    if facts.get("error"):
        return None
    acc = account(facts, verdicts)
    return acc.get("added") if isinstance(acc.get("added"), int) else len(acc.get("added") or [])


def variant_facts(run_dir: Path, hyp: str, cond: str, variant: Variant, data: Data) -> Optional[dict]:
    """Trace a code-side variant into its own pseudo run dir (cached by script hash)."""
    root = Path(run_dir) / "verification" / "cache" / "mutations" / variant.op
    art = root / COND_BASE[cond] / hyp
    art.mkdir(parents=True, exist_ok=True)
    script = art / "visualization.py"
    if not script.exists() or script.read_text(encoding="utf-8") != variant.code:
        script.write_text(variant.code, encoding="utf-8")
    ir_src = Path(run_dir) / "ir" / hyp / "ir.txt"
    if cond == "vis_c1" and ir_src.exists():
        (root / "ir" / hyp).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ir_src, root / "ir" / hyp / "ir.txt")
    fp_cache = {data.name: data.fp}
    rec = load_facts(root, hyp, cond, data.name, fp_cache=fp_cache)
    if rec is None:
        rec = build_facts(root, hyp, cond, data.name, fp_cache=fp_cache, df_cache=data.df_cache, spec_from_trace=True)
    return rec


ROOT_FIELDS = {"qty.root", "conditions"}


def _cells(ref: Reference, data: Data, exec_cache: Path) -> Optional[list]:
    """The reference's executed cells (sorted), or None if it does not execute."""
    from .executor import Unsupported, build_query, execute_cached
    try:
        q = build_query(ref.get("qty.root"), ref.get("conditions") if isinstance(ref.get("conditions"), list) else [],
                        data.schema, ref.get("qty.model"))
    except Unsupported:
        return None
    if q.depicted is not None or q.unsupported:
        return None
    res = execute_cached(q, data.lf, exec_cache, data.fp_s)
    if res.status != "ok":
        return None
    return sorted((repr(c.key), c.agg, c.derived, c.kind, c.orientation, round(c.value, 9)) for c in res.cells)


def equivalent(var: Variant, ref: Reference, data: Data, exec_cache: Path) -> Optional[str]:
    """An equivalent mutant: the mutated reference executes to exactly the original cells
    (a redundant filter, a complement that selects the same rows). Root / conditions only."""
    if var.kind != "mutation" or var.side != "reference" or not set(var.target) <= ROOT_FIELDS:
        return None
    a, b = _cells(ref, data, exec_cache), _cells(var.reference, data, exec_cache)
    if a is not None and a == b:
        return "the mutated reference executes to the same cells"
    return None


def _root_match(verdicts: list[FieldVerdict]) -> Optional[dict]:
    v = next((v for v in verdicts if v.field_id == "qty.root"), None)
    if v is None or v.witness is None or v.witness.kind != "value_match" or not realized(v.outcome):
        return None
    return v.witness.data


def survivor(var: Variant, base_v: list[FieldVerdict], got_v: list[FieldVerdict], pools: dict) -> Optional[str]:
    """Why a root / conditions mutant that stays realized is not a verifier miss, if it is not:
    the mutant is realized under its own analysis set with full coverage, and either matches
    the very plotted values the reference matched (indistinguishable at the chart's
    precision) or other plotted values (the chart shows the mutated quantity too)."""
    if var.kind != "mutation" or var.side != "reference" or not set(var.target) <= ROOT_FIELDS:
        return None
    b, m = _root_match(base_v), _root_match(got_v)
    if b is None or m is None or m.get("config") != "reference" or m.get("coverage") != 1.0:
        return None
    from .verifier import REL_TOL, locate
    base_cells = {x["cell"]: x["value"] for x in b.get("matched") or []}
    mut = m.get("matched") or []
    pool = pools.get(m["pool"])
    if not mut or pool is None:
        return None

    def same_plotted(x):                 # the reference's own cell lands on the same plotted value
        bv = base_cells.get(x["cell"])
        hit = locate(pool, bv) if bv is not None else None
        return hit is not None and abs(hit[1] - x["plotted"]) <= REL_TOL * max(abs(x["plotted"]), 1e-12)

    if all(same_plotted(x) for x in mut):
        return "indistinguishable at the chart's precision (the reference's cells show as the same plotted values)"
    shown_b = [float(x["plotted"]) for x in b.get("matched") or []] + list(base_cells.values())
    if not any(abs(x["plotted"] - v) <= REL_TOL * max(abs(v), 1e-12) for x in mut for v in shown_b):
        return f"the chart also shows the mutated quantity ({m['pool']})"
    return None


def run_pair_reference(run_dir, hyp, cond, ref, facts, code, data, exec_cache, ops, meta) -> tuple[list, dict]:
    base_v = _verify(run_dir, facts, ref, data, code, exec_cache)
    base = outcomes(base_v)
    rows = []
    for var in reference_variants(ref, base, Env(data.lf, data.schema), ops):
        bad = [f for f in var.target if f.split(":", 1)[-1] in var.reference.issues]
        if bad or "_parse" in var.reference.issues:
            rows += score(var, base, None, meta)
            continue
        got_v = _verify(run_dir, facts, var.reference, data, code, exec_cache)
        scored = score(var, base, outcomes(got_v), meta)
        if any(r["status"] == "missed" for r in scored):
            why = equivalent(var, ref, data, exec_cache) or survivor(var, base_v, got_v, SpecEvidence(run_dir, facts).pools())
            if why:
                scored = [{**r, "status": "equivalent", "equivalence": why} if r["status"] == "missed" else r
                          for r in scored]
        rows += scored
    return rows, base


def run_artifact_code(run_dir, hyp, cond, refs: dict, data: Data, exec_cache, ops, meta_for, stored_base: dict,
                      log=print) -> list[dict]:
    """Code-side variants of one artifact against each of its references."""
    art = Path(run_dir) / COND_BASE[cond] / hyp
    code = (art / "visualization.py").read_text(encoding="utf-8")
    ident = Variant("identity", "identity", "code", code=code)
    id_facts = variant_facts(run_dir, hyp, cond, ident, data)
    id_root = Path(run_dir) / "verification" / "cache" / "mutations" / "identity"
    id_base, id_adds = {}, {}
    for src, ref in refs.items():
        v = _verify(id_root, id_facts, ref, data, code, exec_cache)
        id_base[src], id_adds[src] = outcomes(v), _additions(id_facts, v)
    rows = []
    for src in refs:                               # identity against the stored-chart baseline
        rows += score(ident, stored_base[src], id_base[src], meta_for(src))
    applicable_mut = {s for s in refs if id_base[s].get("qty.root") == "realized_asserted"}
    applicable_meta = {s for s in refs if any(realized(o) for o in id_base[s].values())}
    if not (applicable_mut or applicable_meta) or id_facts.get("error") or (id_facts.get("legacy") or {}).get("render_failed"):
        return rows
    spec_path = id_root / COND_BASE[cond] / hyp / "vega_lite.json"
    id_spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else None
    for var in code_variants(code, id_spec, ops)[1:]:
        srcs = applicable_mut if var.kind == "mutation" else applicable_meta
        if not srcs:
            continue
        facts = variant_facts(run_dir, hyp, cond, var, data) if var.code is not None else None
        broken = facts is None or facts.get("error") or (facts.get("legacy") or {}).get("render_failed")
        vroot = Path(run_dir) / "verification" / "cache" / "mutations" / var.op
        for src in sorted(srcs):
            if broken:
                rows += score(var, id_base[src], None, {**meta_for(src),
                              "error": (facts or {}).get("error") or ((facts or {}).get("legacy") or {}).get("error")
                              or var.detail})
                continue
            v = _verify(vroot, facts, refs[src], data, var.code, exec_cache)
            rows += score(var, id_base[src], outcomes(v), meta_for(src), id_adds[src], _additions(facts, v))
        log(f"  {hyp} {cond} {var.op}: {'construction failed' if broken else 'ok'}")
    return rows


def run(run_dir: Path, hyps: Optional[list[str]] = None, reference: str = "both", ops: Optional[set] = None,
        code_side: bool = True, log=print) -> dict:
    from .run import PAIRS
    run_dir = Path(run_dir)
    meta = {r["hypothesis_id"]: r for r in json.loads((run_dir / "hypotheses.json").read_text())}
    nl = load_nl_references()
    pairs = [(c, s) for c, s in PAIRS if reference == "both" or s == reference]
    exec_cache = run_dir / "verification" / "cache" / "exec"
    datasets: dict[str, Data] = {}
    rows: list[dict] = []
    for hyp in sorted(h for h in meta if hyps is None or h in hyps):
        name = meta[hyp]["data"]
        if name not in datasets:
            lf = scan(name)
            datasets.clear()                       # one dataset (and pandas frame) in memory at a time
            datasets[name] = Data(name, lf, dict(lf.collect_schema()), dataset_fingerprint(name))
        data = datasets[name]
        for cond in ("vis_c1", "vis_c2"):
            srcs = [s for c, s in pairs if c == cond]
            if not srcs:
                continue
            facts = ensure_facts(run_dir, hyp, cond, name, fp_cache={name: data.fp})
            art = run_dir / COND_BASE[cond] / hyp
            code = (art / "visualization.py").read_text(encoding="utf-8") if (art / "visualization.py").exists() else None
            refs = {}
            for s in srcs:
                if s == "nl":
                    ref = nl.get(hyp)
                else:
                    ir_path = art / "ir.txt"
                    ref = ir_reference(hyp, ir_path.read_text(encoding="utf-8"), list(data.schema)) \
                        if ir_path.exists() else None
                if ref is not None:
                    refs[s] = ref
            if facts.get("error") or not refs:
                continue
            stored_base = {}
            for s, ref in refs.items():
                r, stored_base[s] = run_pair_reference(run_dir, hyp, cond, ref, facts, code, data, exec_cache, ops,
                                                       {"run": run_dir.name, "hyp": hyp, "cond": cond, "ref_source": s})
                rows += r
            log(f"{hyp} {cond}: {sum(1 for x in rows if x['hyp'] == hyp and x['cond'] == cond)} reference-side rows")
            if code_side and code and DEFAULT_SAMPLE.get(name) is None:
                rows += run_artifact_code(run_dir, hyp, cond, refs, data, exec_cache, ops,
                                          lambda s: {"run": run_dir.name, "hyp": hyp, "cond": cond, "ref_source": s},
                                          stored_base, log=log)
    rows.sort(key=lambda r: (r["hyp"], r["cond"], r["ref_source"], r["side"], r["variant"], r["field"] or ""))
    out_dir = run_dir / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mutations.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False, default=str)
                                                     + "\n" for r in rows), encoding="utf-8")
    summary = summarize(rows)
    summary["scope"] = {"hyps": sorted({r["hyp"] for r in rows}), "reference": reference,
                        "ops": sorted(ops) if ops else "all", "code_side": code_side,
                        "code_side_skipped_datasets": sorted(k for k in DEFAULT_SAMPLE)}
    (out_dir / "mutations.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    cov_path = out_dir / "coverage.json"
    if cov_path.exists():
        cov = json.loads(cov_path.read_text(encoding="utf-8"))
        cov["mutation"] = {k: summary[k] for k in ("suite_version", "verifier_version", "totals", "scope")}
        cov_path.write_text(json.dumps(cov, indent=2, sort_keys=True), encoding="utf-8")
    if (out_dir / "verdicts.jsonl").exists() and (out_dir / "nl_ir.jsonl").exists():
        from .report import build as build_report          # phase 6 report picks up the new summary
        build_report(run_dir, with_nl_ir=False, log=lambda *_: None)
    return summary


def main(argv=None) -> None:
    from .run import _guard_test_split, _split
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--hyp", nargs="*")
    ap.add_argument("--reference", choices=("nl", "ir", "both"), default="both")
    ap.add_argument("--ops", nargs="*", help="operators to run (default: all)")
    ap.add_argument("--no-code", action="store_true", help="skip code-side variants (no tracing)")
    a = ap.parse_args(argv)
    split = _split(a.split)
    hyps = [h for h in a.hyp if split is None or h in split] if a.hyp else split
    if hyps is None or set(_split("test")) & set(hyps):
        _guard_test_split()
    s = run(a.run_dir, hyps, a.reference, set(a.ops) if a.ops else None, not a.no_code)
    print(json.dumps(s["totals"], indent=1))


if __name__ == "__main__":
    main()
