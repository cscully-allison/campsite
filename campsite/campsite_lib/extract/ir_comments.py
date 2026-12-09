"""IR comment channel: semantic content stated only in IR comments.

Comments (``# ...`` and ``/* Translator's notes */``) count as part of the IR. Their
content is natural language, so this is the one IR step that uses the LLM. It is
constrained:

  - input: the formal clauses, each comment with the clause it is anchored to,
    and the deterministic formal extraction (with its low-confidence flags).
    The NL hypothesis is never shown, so the coder cannot drift toward it.
  - task: report only what the comments add or change, as typed updates
    (replace / add / remove) that each cite comment ids.
  - output: validated against the codebook; one re-prompt on invalid updates,
    after which invalid updates are dropped.

Results are cached next to the IR (``ir_comment_si.json``) keyed by a hash of the
prompt version and inputs, so reruns are reproducible and free.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from .. import ir_ast as A
from ..ir_parser import parse_hypothesis
from . import codebook as C
from .ground_truth import FIELDS
from .ir_extractor import IRExtraction, extract_ir

PROMPT_VERSION = "ir-comments-v3"   # v3: standardized vocabulary (CB-04..CB-19)
CACHE_NAME = "ir_comment_si.json"

LIST_FIELDS = ("conditions", "qty.model")


class CommentUpdate(BaseModel):
    field_id: Literal[FIELDS] = Field(description="Canonical field the comment informs.")  # type: ignore[valid-type]
    op: Literal["replace", "add", "remove"] = Field(
        description="replace: new field value. add/remove: one item of conditions, qty.model, "
                    "qty.uncertainty.type or qty.uncertainty.form.")
    value: str = Field(description="The value or item, in the same syntax as the formal values. "
                                   "Condition and model items are JSON objects.")
    comment_ids: list[int] = Field(description="Ids of the comments that state this.")
    rationale: str = Field(description="One sentence quoting or paraphrasing the comment.")


class CommentCoding(BaseModel):
    updates: list[CommentUpdate] = Field(default_factory=list)


_FIELD_GUIDE = """\
comparator: =, !=, >, <, >=, <=, BETWEEN, NOT BETWEEN, IN, ᚦ, NA
ref.type: threshold | computed | absent          ref.value: number, expression, ᚦ or NA
qty.type: level | distribution | association | diff-contrast | ratio-contrast |
          diff-of-diff-contrast | diff-of-ratio-contrast | ratio-of-diff-contrast | ratio-of-ratio-contrast
qty.root: the measured quantity. Functions: MEDIAN, MEAN, SUM, MAX, MIN, COUNT(*), PROPORTION(p) (observed share of
          rows), P(p) (model probability), QUANTILE(x, q) with q in [0, 1], ASSOCIATION(a, b) (existence / direction
          of an association), SLOPE(y ~ x) (its magnitude), LOGIT(p), FUNCTION(y ~ x), DISTRIBUTION(x, ...),
          STANDARDIZE(x), log1p(x)
qty.uncertainty.type: comma set of underspecified, derived, modeled (or none)
qty.uncertainty.form: comma set of variance, interval, probability, distribution, p-value, information criterion (or NA)
qty.uncertainty.propagation: captured | collapsed | NA
qty.model: list of {"family", "params", "outcome": [...], "predictors": [...], "spec": [...]}. family is one of
          kruskal_wallis, mann_whitney_u, chi_square_gof, spearman_rank, wilcoxon_signed_rank, hartigan_dip,
          hill_estimator, likelihood_ratio_test, logistic_regression, bayesian_binomial, robust_regression,
          segmented_regression, linear_model, gam, mixture, hidden_markov_model (else a snake_case name).
          params: {"k": n} mixture components, {"states": n} HMM regimes. Tests: tested variables in outcome,
          predictors [] (groupings are conditions). Models: predictors [] if ruled out, ["ᚦ"] if left open.
          spec: other structure (e.g. "random intercept: HOST")
event.partition: single | omnibus | pairwise | stratified
conditions: list of {"attr", "role", "values", "ordered"}; roles: filter, partition-key,
  stratification-key, pairwise-key, contrast-arm, contrast-arm-inner, contrast-arm-outer, unit-change.
  Arm values: first arm first; ALL = whole analysis set, COMPLEMENT = analysis set minus the other arm.
  unit-change on time: attr = time column, values in hour | day | week | month. Crossed units are one
  item {"cross": [condition, condition]}"""

_INSTRUCTIONS = """\
You are coding the semantic invariants of a formal hypothesis written in an
intermediate representation (IR). The formal part has already been coded
deterministically (FORMAL VALUES). The IR's comments are part of the IR: they can
state things the formal syntax could not express.

Report ONLY what the comments add to or change about the formal values. Apply these
coding conventions:

  1. What ᚦ stands for. The formal values drop ᚦ(...) wrappers (ᚦ(x) appears as x)
     and keep a bare ᚦ where a value is missing. When a comment says what ᚦ stands
     for, put it back as a function or value EVERYWHERE that ᚦ occurred: qty.root,
     qty.model variables and condition attributes (e.g. "ᚦ is log1p" → LOG1P(x),
     "standardized" → STANDARDIZE(x), "absolute value" → ABS(x), "ᚦ is the null value
     38.5" → the value 38.5 in the model's predictors).
  2. qty.root keeps its formal structure. Only substitute what ᚦ stands for or fill a
     missing piece; never replace the root with the event, the test, the criterion or
     an information-criterion expression. The root is the measured quantity: rank
     tests → MEDIAN(outcome); regressions → SLOPE(y ~ x); correlations → ASSOCIATION(a, b);
     model comparisons (BIC/AIC/WAIC differences) → the modelled variable(s).
  3. Model details stated only in comments go into qty.model (send the full list
     with op=replace): an outcome level or event definition → the outcome written as
     "col = LEVEL" or "col >= value"; a random effect or other model structure the
     grammar could not express → an entry in "spec" (component / regime counts in
     "params"); a descriptive model name the comment gives for an identifier → the
     matching "family".
  4. Conditions. Remove a condition only when a comment says its predicate is
     vacuous (e.g. the natural domain of an attribute, always true). A WHERE that a
     comment calls a second, conjoined claim (e.g. the direction of an effect) is
     still coded as a filter: keep it. When a field is confidence=low because a
     contrast arm or counted unit has no name, and a comment names the groups, code
     a contrast-arm whose values are those names.
  5. A comment saying a threshold or level is conventional or assumed does not change
     the referent: keep it.

Do not restate formal values that the comments merely agree with. Do not use outside
knowledge or guess intent beyond what a comment says. Comments that only explain a
translation choice already reflected in the formal values add nothing. Every update
must cite the comment ids it comes from. If nothing applies, return no updates.

Field vocabulary:
{guide}
"""


def _render_prompt(parse_result: A.ParseResult, formal: IRExtraction, errors: Optional[list[str]] = None) -> str:
    clauses = "\n".join(f"  [{i}] {c.kind}{' ' + c.name if c.name else ''}: {_strip_comments(c.text, parse_result)}"
                        for i, c in enumerate(parse_result.clauses))
    comments = "\n".join(
        f"  ({i}) on {'hypothesis' if c.scope == 'hypothesis' else f'clause [{c.anchor}]'}: {c.text}"
        for i, c in enumerate(parse_result.comments))
    values = "\n".join(
        f"  {k} (confidence={formal.provenance.get(k, {}).get('confidence', 'high')}"
        f"{'; ' + formal.provenance[k]['notes'] if formal.provenance.get(k, {}).get('notes') else ''}): "
        f"{json.dumps(formal.fields.get(k), ensure_ascii=False)}"
        for k in FIELDS)
    parts = [_INSTRUCTIONS.format(guide=_FIELD_GUIDE),
             f"IR CLAUSES (comments removed):\n{clauses}",
             f"IR COMMENTS:\n{comments or '  (none)'}",
             f"FORMAL VALUES:\n{values}"]
    if errors:
        parts.append("Your previous answer had invalid updates; fix or drop them:\n" +
                     "\n".join(f"  - {e}" for e in errors))
    return "\n\n".join(parts)


def _strip_comments(text: str, pr: A.ParseResult) -> str:
    import re
    return " ".join(re.sub(r"#[^\n]*|/\*.*?\*/", " ", text, flags=re.S).split())


# ── Validation and merge ──────────────────────────────────────────────────────


def _validate(u: CommentUpdate, n_comments: int) -> tuple[Optional[Any], Optional[str]]:
    """Return (decoded value, error)."""
    if not u.comment_ids or any(i < 0 or i >= n_comments for i in u.comment_ids):
        return None, f"{u.field_id}: comment_ids {u.comment_ids} do not exist"
    if u.field_id in LIST_FIELDS:
        try:
            item = json.loads(u.value)
        except json.JSONDecodeError:
            return None, f"{u.field_id}: value must be a JSON object, got {u.value!r}"
        items = item if (u.op == "replace" and isinstance(item, list)) else [item]
        if not all(isinstance(i, dict) for i in items):
            return None, f"{u.field_id}: items must be JSON objects"
        if u.field_id == "conditions":
            flat = [m for i in items for m in (i["cross"] if isinstance(i.get("cross"), list) else [i])]
            bad = [i.get("role") for i in flat if not isinstance(i, dict) or i.get("role") not in C.CONDITION_ROLES]
            if bad:
                return None, f"conditions: unknown role(s) {bad}"
        return item, None
    if u.op != "replace" and u.field_id not in C.SET_FIELDS:
        return None, f"{u.field_id}: only 'replace' is allowed for this field"
    norm = C.normalize(u.field_id, u.value)
    vocab = {"comparator": C.COMPARATORS, "ref.type": C.REF_TYPES, "qty.type": C.QTY_TYPES,
             "qty.uncertainty.propagation": C.PROPAGATIONS, "event.partition": C.PARTITIONS,
             "qty.uncertainty.type": C.UNCERTAINTY_TYPES, "qty.uncertainty.form": C.UNCERTAINTY_FORMS}
    if u.field_id in C.SCALAR_FIELDS and norm not in vocab[u.field_id]:
        return None, f"{u.field_id}: {u.value!r} is not in the vocabulary"
    if u.field_id in C.SET_FIELDS and any(x not in vocab[u.field_id] for x in norm):
        return None, f"{u.field_id}: {u.value!r} is not in the vocabulary"
    return u.value, None


def _set_items(v: Any) -> list[str]:
    if v in (None, "", "NA", "none"):
        return []
    return [x.strip() for x in str(v).split(",") if x.strip()]


_EMPTY = (None, "", "NA", "none", "absent", [])


def guard(u: CommentUpdate, formal: dict, provenance: dict) -> Optional[str]:
    """The comment channel fills gaps; it may not overwrite a confident formal value.

    A replace of a single-valued field is allowed when the formal value is
    low-confidence, contains ᚦ, or is empty (NA / none / absent). List and set
    fields accept add/remove. Returns a reason when the update is rejected.
    """
    if u.op != "replace" or u.field_id in LIST_FIELDS:
        return None
    cur = formal.get(u.field_id)
    if (provenance.get(u.field_id, {}).get("confidence") == "low" or C.THORN in str(cur)
            or cur in _EMPTY):
        return None
    return f"{u.field_id}: formal value {cur!r} is high-confidence; comment may not overwrite it"


def apply_updates(formal: dict, updates: list[tuple[CommentUpdate, Any]]) -> tuple[dict, dict]:
    """Merge comment updates into the formal values; return (fields, per-field comment evidence)."""
    fields = copy.deepcopy(formal)
    evidence: dict[str, list[int]] = {}
    for u, value in updates:
        fid = u.field_id
        if fid in LIST_FIELDS:
            items = list(fields.get(fid) or [])
            if u.op == "replace":
                items = value if isinstance(value, list) else [value]
            elif u.op == "add":
                if C.normalize(fid, [value])[0] in C.normalize(fid, items):
                    continue                                   # equivalent item already present
                items.append(value)
            else:
                target = C.normalize(fid, [value])
                items = [i for i in items if C.normalize(fid, [i]) != target]
            fields[fid] = items
        elif fid in C.SET_FIELDS and u.op != "replace":
            cur = _set_items(fields.get(fid))
            if u.op == "add":
                cur += [x for x in _set_items(value) if x not in cur]
            else:
                cur = [x for x in cur if x not in _set_items(value)]
            empty = "none" if fid == "qty.uncertainty.type" else "NA"
            fields[fid] = ", ".join(cur) if cur else empty
        else:
            fields[fid] = value
        evidence.setdefault(fid, []).extend(u.comment_ids)
    return fields, evidence


# ── Entry point ───────────────────────────────────────────────────────────────


@dataclass
class CommentExtraction:
    fields: dict[str, Any]                       # formal + comment
    formal: dict[str, Any]                       # formal only
    provenance: dict[str, dict] = field(default_factory=dict)
    updates: list[dict] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    cached: bool = False
    called_llm: bool = False


LLMCall = Callable[[str], CommentCoding]


def _default_llm() -> LLMCall:
    from ..utils import get_llm_instance

    structured = get_llm_instance().with_structured_output(CommentCoding, include_raw=True)

    def call(prompt: str) -> CommentCoding:
        out = structured.invoke(prompt)
        parsed = out.get("parsed") if isinstance(out, dict) else out
        return parsed or CommentCoding()

    return call


def _cache_key(ir_text: str, formal: dict) -> str:
    blob = json.dumps([PROMPT_VERSION, ir_text, formal], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def extract_ir_with_comments(
    ir_text: str,
    cache_dir: Optional[Path] = None,
    llm: Optional[LLMCall] = None,
    offline: bool = False,
) -> CommentExtraction:
    """Formal extraction plus comment-derived updates.

    ``offline=True`` never calls the LLM: it uses the cache if present, otherwise
    returns the formal values unchanged.
    """
    pr = parse_hypothesis(ir_text)
    formal = extract_ir(pr)
    result = CommentExtraction(fields=copy.deepcopy(formal.fields), formal=formal.fields,
                               provenance=copy.deepcopy(formal.provenance))
    if not pr.comments:
        return result

    key = _cache_key(ir_text, formal.fields)
    cache_path = Path(cache_dir) / CACHE_NAME if cache_dir else None
    coding: Optional[CommentCoding] = None
    if cache_path and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            coding = CommentCoding.model_validate(cached["coding"])
            result.cached = True
    if coding is None:
        if offline:
            return result
        call = llm or _default_llm()
        coding = call(_render_prompt(pr, formal))
        result.called_llm = True
        errors = [e for u in coding.updates for _, e in [_validate(u, len(pr.comments))] if e]
        if errors:
            retry = call(_render_prompt(pr, formal, errors))
            if retry.updates or not coding.updates:
                coding = retry
        if cache_path:
            cache_path.write_text(json.dumps({"key": key, "prompt_version": PROMPT_VERSION,
                                              "coding": coding.model_dump()}, indent=2, ensure_ascii=False),
                                  encoding="utf-8")

    valid = []
    for u in coding.updates:
        value, err = _validate(u, len(pr.comments))
        err = err or guard(u, formal.fields, formal.provenance)
        if err:
            result.dropped.append(err)
        else:
            valid.append((u, value))
    result.fields, evidence = apply_updates(formal.fields, valid)
    result.fields = C.canonical_fields(result.fields)      # LLM items may use legacy spellings
    result.updates = [u.model_dump() for u, _ in valid]
    for fid, ids in evidence.items():
        result.provenance[fid] = {
            "confidence": "high", "method": "rule+llm", "source": "formal+comment",
            "comment_ids": sorted(set(ids)),
            "comments": [pr.comments[i].text[:200] for i in sorted(set(ids))],
        }
    return result
