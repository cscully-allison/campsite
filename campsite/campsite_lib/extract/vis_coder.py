"""LLM coder for the VIS residue (Stage 6b).

The deterministic rules (``vis_fields``) code every field they can. The coder is
invoked only for fields the rules leave empty, render with unknown parts ("?"), or
flag low-confidence — typically hand-rolled statistics (array arithmetic the tracer
cannot follow), tests implemented by hand, and NL-style roots.

Constraints:
  - input: a compact summary of the facts (views, layer roles, lineages, tests,
    visible text), excerpts of the script around unresolved columns and test names,
    the rule values with their confidence, the codebook, and worked examples from
    the **dev split only**;
  - never shown: the NL hypothesis or the IR (text flagged as leaked IR is dropped);
  - output: typed values for exactly the requested fields, each citing evidence;
    validated against the codebook, one re-prompt, invalid values dropped;
  - cached next to the facts (``vis_coder.json``) by hash of prompt version and inputs.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from . import codebook as C
from .ground_truth import FIELDS
from .vis_fields import extract_vis

PROMPT_VERSION = "vis-coder-v2"   # v2: standardized vocabulary (CB-04..CB-19)

# Gate 6b (test split, re-checked 2026-10-20 after the VIS adjudication): the coder
# improves these fields over the rules and is disabled for the rest (qty.uncertainty.type
# got worse; qty.type is now covered by the V2–V4 rules; the others never changed).
# Applied at merge time so cached codings stay valid.
CODER_FIELDS = frozenset({"comparator", "ref.type", "ref.value", "qty.root", "qty.model"})
CACHE_NAME = "vis_coder.json"
LIST_FIELDS = ("conditions", "qty.model")
_LEAK = re.compile(r"ᚦ|\bACROSS\b|\bWITHIN\b|\bEACH\(|@[spe]\.\w+")


class CodedValue(BaseModel):
    field_id: Literal[FIELDS] = Field(description="One of the requested fields.")  # type: ignore[valid-type]
    value: str = Field(description="Value in the codebook syntax; conditions and qty.model as a JSON list.")
    evidence: list[str] = Field(description="Where this comes from, e.g. 'line 42', 'view 1', 'text: ...'.")


class Coding(BaseModel):
    values: list[CodedValue] = Field(default_factory=list)


_GUIDE = """\
comparator: =, !=, >, <, >=, <=, BETWEEN, NOT BETWEEN, IN, NA (no criterion shown)
ref.type: threshold | computed | absent        ref.value: number, expression (e.g. MEDIAN(*)), ᚦ or NA
qty.type: level | distribution | association | diff-contrast | ratio-contrast | diff-of-diff-contrast |
          diff-of-ratio-contrast | ratio-of-diff-contrast | ratio-of-ratio-contrast
qty.root: the measured quantity in dataset columns: MEDIAN(col), MEAN, SUM, MAX, MIN, COUNT(*),
          PROPORTION(p) (observed share of rows), P(p) (model probability), QUANTILE(x, q) with q in [0, 1],
          ASSOCIATION(a, b) (existence / direction), SLOPE(y ~ x) (magnitude), LOGIT(p), FUNCTION(y ~ x),
          DISTRIBUTION(x, ...), STANDARDIZE(x), log1p(x), or a bare column for distribution / shape claims
qty.uncertainty.type: comma set of derived, modeled (or none)
qty.uncertainty.form: comma set of variance, interval, probability, distribution, p-value,
          information criterion (or NA)
qty.uncertainty.propagation: captured | collapsed | NA
qty.model: JSON list of {"family", "params", "outcome": [cols], "predictors": [cols], "spec": [...]}; family one of
          kruskal_wallis, mann_whitney_u, chi_square_gof, spearman_rank, wilcoxon_signed_rank, hartigan_dip,
          hill_estimator, likelihood_ratio_test, logistic_regression, bayesian_binomial, robust_regression,
          segmented_regression, linear_model, gam, mixture, hidden_markov_model (else a snake_case name, e.g.
          t_test); params {"k": n} mixture components, {"states": n} HMM regimes; tests: tested columns in
          outcome, predictors [] (groupings are conditions); spec: other structure
event.partition: single | omnibus | pairwise | stratified
conditions: JSON list of {"attr", "role", "values", "ordered"}; roles: filter, partition-key,
  stratification-key, pairwise-key, contrast-arm, contrast-arm-inner, contrast-arm-outer, unit-change.
  Arm values: first arm first; ALL = whole analysis set, COMPLEMENT = the rest. unit-change on time:
  attr = time column, values hour | day | week | month. Crossed units: one item {"cross": [cond, cond]}"""

_INSTRUCTIONS = """\
You code the semantic invariants of a data visualization produced by generated Python
(Altair) code. Deterministic rules have already coded most fields from a runtime trace
of the code (RULE VALUES). Code ONLY the REQUESTED FIELDS, using the facts and code
below. Coding conventions:
  - Code what the code computes and what the chart and its text show, across all views
    (context views, answer view, text panels).
  - qty.root is the measured quantity in dataset column names, not plot column names;
    a difference / ratio of one statistic across groups peels to that statistic.
  - Uncertainty: every drawn interval or band counts as interval; histograms, densities
    and scatters of observations count as distribution; any rendered p-value counts as
    p-value; resampling → derived; tests and models → modeled.
  - A test or model implemented by hand (formulas, loops) still counts as that test
    in qty.model, named as the code or its comments name it.
  - Use NA / absent / ᚦ when the chart states no criterion.
Every value must cite evidence (code lines, views or text). Do not guess beyond the
facts and code.

Field vocabulary:
{guide}
"""


def summarize_facts(facts: dict, rule_values: dict, provenance: dict) -> str:
    lines = ["VIEWS:"]
    plotted = {}
    for p in facts["plotted"]:
        plotted.setdefault((p["view"], p["field"]), p)
    for v in facts["views"]["views"]:
        lines.append(f"  view {v['index']} role={v['role']} title={v['title'][:120]!r}")
        for u in v["units"]:
            fields = []
            for ch, e in u["encoding"].items():
                if isinstance(e, dict) and e.get("field"):
                    lin = (plotted.get((v["index"], e["field"])) or {}).get("lineage") or {}
                    desc = (lin.get("lineage") or {}).get("describe")
                    arith = (lin.get("lineage") or {}).get("arithmetic")
                    fields.append(f"{ch}={e['field']}" + (f" [{desc}{' ' + arith if arith else ''}]" if desc else " [unresolved]"))
            lines.append(f"    {u['mark']} ({u['role']}): " + ", ".join(fields))
    lines.append("TESTS AND MODELS (traced):")
    for t in facts["tests"]:
        if t["kind"] in ("test", "model_fit"):
            lines.append(f"  {t['kind']} {t.get('name')} line {t.get('line')} columns={t.get('columns') or t.get('endog')} "
                         f"groups={t.get('groups') or t.get('exog')} outputs={list((t.get('outputs') or {}))[:4]}")
    lines.append(f"RESAMPLING: {facts.get('resampling')}")
    lines.append("VISIBLE TEXT:")
    for t in facts["views"]["texts"][:25]:
        if not _LEAK.search(t["text"]):
            lines.append(f"  - {t['text'][:160]}")
    lines.append("RULE VALUES:")
    for k in FIELDS:
        conf = provenance.get(k, {}).get("confidence", "high")
        lines.append(f"  {k} (confidence={conf}): {json.dumps(rule_values.get(k), ensure_ascii=False)}")
    return "\n".join(lines)


def code_excerpt(code: str, facts: dict, max_lines: int = 120) -> str:
    """Lines around unresolved plotted columns and named tests (with line numbers)."""
    src = code.splitlines()
    leaked = set(facts["static"].get("leaked_lines", []))
    wanted = set()
    unresolved = {p["field"] for p in facts["plotted"] if not p.get("lineage")}
    for i, line in enumerate(src, 1):
        if any(re.search(rf"['\"]{re.escape(f)}['\"]", line) for f in unresolved):
            wanted.update(range(max(1, i - 6), i + 2))
    for m in facts["static"]["test_mentions"]:
        wanted.update(range(max(1, m["line"] - 2), m["line"] + 3))
    picked = sorted(i for i in wanted if i <= len(src) and i not in leaked)[:max_lines]
    out, last = [], 0
    for i in picked:
        if i != last + 1:
            out.append("   ...")
        out.append(f"{i:4d}  {src[i - 1]}")
        last = i
    return "\n".join(out)


def requested_fields(values: dict, provenance: dict) -> list[str]:
    req = []
    for k in FIELDS:
        v = values.get(k)
        low = provenance.get(k, {}).get("confidence") == "low"
        empty = v in (None, "", []) and k in ("qty.root",)
        unknown = isinstance(v, str) and "?" in v
        if low or empty or unknown or (k == "qty.model" and v == [] and provenance.get(k, {}).get("confidence") == "low"):
            req.append(k)
    return req


def _validate(cv: CodedValue, requested: list[str]) -> tuple[Any, Optional[str]]:
    if cv.field_id not in requested:
        return None, f"{cv.field_id} was not requested"
    if not cv.evidence:
        return None, f"{cv.field_id}: no evidence cited"
    if cv.field_id in LIST_FIELDS:
        try:
            val = json.loads(cv.value)
        except json.JSONDecodeError:
            return None, f"{cv.field_id}: not valid JSON"
        if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
            return None, f"{cv.field_id}: must be a JSON list of objects"
        return val, None
    norm = C.normalize(cv.field_id, cv.value)
    vocab = {"comparator": C.COMPARATORS, "ref.type": C.REF_TYPES, "qty.type": C.QTY_TYPES,
             "qty.uncertainty.propagation": C.PROPAGATIONS, "event.partition": C.PARTITIONS,
             "qty.uncertainty.type": C.UNCERTAINTY_TYPES, "qty.uncertainty.form": C.UNCERTAINTY_FORMS}
    if cv.field_id in C.SCALAR_FIELDS and norm not in vocab[cv.field_id]:
        return None, f"{cv.field_id}: {cv.value!r} not in vocabulary"
    if cv.field_id in C.SET_FIELDS and any(x not in vocab[cv.field_id] for x in norm):
        return None, f"{cv.field_id}: {cv.value!r} not in vocabulary"
    return cv.value, None


def _prompt(summary: str, excerpt: str, requested: list[str], examples: str, errors=None) -> str:
    parts = [_INSTRUCTIONS.format(guide=_GUIDE)]
    if examples:
        parts.append("WORKED EXAMPLES (other charts, with the human codes for the fields shown):\n" + examples)
    parts += [f"FACTS:\n{summary}", f"CODE EXCERPTS:\n{excerpt or '  (none)'}",
              "REQUESTED FIELDS: " + ", ".join(requested)]
    if errors:
        parts.append("Your previous answer had invalid values; fix or drop them:\n" + "\n".join(f"  - {e}" for e in errors))
    return "\n\n".join(parts)


def build_examples(run_dir: Path, dev_ids: list[str], max_examples: int = 3) -> str:
    """Worked examples from dev hypotheses: facts summary → human codes."""
    from .ground_truth import load_ground_truth
    gt = load_ground_truth(run_dir)
    out = []
    for h in dev_ids:
        for rep, base in (("vis_c1", "ir"), ("vis_c2", "no_ir")):
            p = Path(run_dir) / base / h / "vis_facts.json"
            if not p.exists() or len(out) >= max_examples:
                continue
            facts = json.loads(p.read_text(encoding="utf-8"))
            values, prov = extract_vis(facts)
            if not values:
                continue
            codes = C.canonical_fields({k: gt[h][rep][k].value for k in FIELDS if gt[h][rep][k].verified})
            out.append(f"--- example ({h} {rep})\n{summarize_facts(facts, values, prov)}\nHUMAN CODES: "
                       + json.dumps(codes, ensure_ascii=False))
    return "\n".join(out)


LLMCall = Callable[[str], Coding]


def _default_llm() -> LLMCall:
    from ..utils import get_llm_instance
    structured = get_llm_instance().with_structured_output(Coding, include_raw=True)

    def call(prompt: str) -> Coding:
        out = structured.invoke(prompt)
        parsed = out.get("parsed") if isinstance(out, dict) else out
        return parsed or Coding()
    return call


def code_vis(facts: dict, code: str, cache_dir: Optional[Path] = None, examples: str = "",
             llm: Optional[LLMCall] = None, offline: bool = False) -> tuple[dict, dict, list[str]]:
    """Rules + coder. Returns (fields, provenance, dropped)."""
    values, prov = extract_vis(facts)
    if not values:
        return values, prov, []
    requested = requested_fields(values, prov)
    if not requested:
        return values, prov, []
    summary, excerpt = summarize_facts(facts, values, prov), code_excerpt(code, facts)
    key = hashlib.sha256(json.dumps([PROMPT_VERSION, summary, excerpt, requested, examples],
                                    ensure_ascii=False).encode()).hexdigest()
    cache = Path(cache_dir) / CACHE_NAME if cache_dir else None
    coding = None
    if cache and cache.exists():
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c.get("key") == key:
            coding = Coding.model_validate(c["coding"])
    if coding is None:
        if offline:
            return values, prov, []
        call = llm or _default_llm()
        coding = call(_prompt(summary, excerpt, requested, examples))
        errs = [e for cv in coding.values for _, e in [_validate(cv, requested)] if e]
        if errs:
            retry = call(_prompt(summary, excerpt, requested, examples, errs))
            if retry.values or not coding.values:
                coding = retry
        if cache:
            cache.write_text(json.dumps({"key": key, "prompt_version": PROMPT_VERSION,
                                         "requested": requested, "coding": coding.model_dump()},
                                        indent=2, ensure_ascii=False), encoding="utf-8")
    dropped = []
    for cv in coding.values:
        val, err = _validate(cv, requested)
        if err:
            dropped.append(err)
            continue
        if cv.field_id not in CODER_FIELDS:
            dropped.append(f"{cv.field_id}: coder disabled for this field (Gate 6b)")
            continue
        values[cv.field_id] = C.to_canonical(cv.field_id, val)    # LLM may use legacy spellings
        prov[cv.field_id] = {"confidence": "medium", "method": "llm", "source": "code+rendered",
                             "evidence": cv.evidence}
    return values, prov, dropped
