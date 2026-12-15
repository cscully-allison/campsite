"""Opt-in LLM compatibility tier (verification plan, phase 5; ``--llm-compat-tier``).

Replaces the LLM VIS coder on the default path. It never codes an SI and never changes a
verdict. For fields where the verifier abstained (for a reason a reader could judge) it
asks one closed question per field: is the stored chart *compatible* with the reference's
value? Answers are ``compatible | incompatible | cannot_tell`` with a short quote from the
chart as evidence, and are stored in their own section (``vis_verdicts.json`` →
``compat``), never mixed with the deterministic verdicts.

The model sees only the stored chart (D1: marks, encodings, titles / text, table columns),
not the script. Results are cached next to the artifact (``vis_compat.json``, keyed by a
hash of the prompt); ``offline`` uses the cache only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Literal, Optional

from pydantic import BaseModel, Field

PROMPT_VERSION = "vis-compat-v1"
CACHE_NAME = "vis_compat.json"
ANSWERS = ("compatible", "incompatible", "cannot_tell")
# abstentions a reader cannot resolve from the chart (no reference value to judge, no chart)
SKIP_REASONS = {"open_slot", "reference_not_applicable", "reference_none", "no_reference", "reference_invalid",
                "no_artifact", "render_failed", "verifier_error", "non_numeric_reference"}
QUESTIONS = {
    "qty.root": "Could the main plotted quantity be {value}?",
    "conditions": "Does the chart restrict / group the data as these conditions say: {value}?",
    "qty.model": "Does the chart show the result of this model or test: {value}?",
    "qty.uncertainty.type": "Does the chart show uncertainty of this type: {value}?",
    "qty.uncertainty.form": "Does the chart express uncertainty in this form: {value}?",
    "qty.uncertainty.value": "Does the chart show this uncertainty level: {value}?",
    "qty.uncertainty.propagation": "Is the uncertainty shown {value} (captured / collapsed)?",
    "ref.value": "Does the chart state or draw the reference value {value}?",
    "comparator": "Does the chart claim the relation '{value}' between the quantity and its reference?",
}

LLMCall = Callable[[str], "Answers"]


class Answer(BaseModel):
    field_id: str
    answer: Literal["compatible", "incompatible", "cannot_tell"]
    evidence: str = Field(default="", description="a short quote of chart text or an encoding, <= 200 chars")


class Answers(BaseModel):
    answers: list[Answer] = Field(default_factory=list)


def questions(reference, verdicts) -> list[dict]:
    """One closed question per abstained field a reader could judge."""
    from .reference import is_marker
    out = []
    for v in verdicts:
        f = v.field_id
        if v.outcome != "abstain" or f not in QUESTIONS or v.reason in SKIP_REASONS \
                or v.reason.startswith("pending_codebook"):
            continue
        value = reference.to_json().get(f) if reference is not None else None
        if value is None or is_marker(reference.get(f)) or value in ([], "NA"):
            continue
        text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
        out.append({"field_id": f, "reference_value": value, "abstain_reason": v.reason,
                    "question": QUESTIONS[f].format(value=text)})
    return out


def chart_summary(facts: dict) -> dict:
    """What a reader of the stored chart sees (D1)."""
    shown = facts.get("shown") or {}
    units = []
    for view in shown.get("views") or []:
        for u in view.get("units") or []:
            enc = {ch: {k: e.get(k) for k in ("field", "type", "aggregate", "title") if e.get(k) is not None}
                   for ch, e in (u.get("encoding") or {}).items() if isinstance(e, dict)}
            units.append({"mark": u.get("mark"), "role": u.get("role"), "encoding": enc,
                          **({"datum": u["datum"]} if u.get("datum") else {})})
    tables = {name: t.get("columns") for name, t in (facts.get("tables") or {}).items() if isinstance(t, dict)}
    return {"units": units[:40], "texts": [str(t.get("text", ""))[:300] for t in shown.get("texts") or []][:30],
            "tables": tables}


def _prompt(summary: dict, qs: list[dict]) -> str:
    lines = [
        "You are checking whether a chart is compatible with parts of a hypothesis specification.",
        "Judge ONLY from the chart description below (what a reader of the chart sees).",
        "For each question answer exactly one of: compatible, incompatible, cannot_tell.",
        "- compatible: the chart could be showing / is consistent with the stated value;",
        "- incompatible: something in the chart rules the value out (quote it);",
        "- cannot_tell: the chart does not carry enough to decide.",
        "Give evidence as a short quote of chart text or an encoding (<= 200 characters).",
        "Answer every question and only these questions, using their field_id.",
        "", "CHART:", json.dumps(summary, ensure_ascii=False, indent=1), "", "QUESTIONS:",
    ]
    lines += [f"- field_id={q['field_id']}: {q['question']}" for q in qs]
    return "\n".join(lines)


def _default_llm() -> LLMCall:
    from ...utils import get_llm_instance
    structured = get_llm_instance().with_structured_output(Answers, include_raw=True)

    def call(prompt: str) -> Answers:
        out = structured.invoke(prompt)
        parsed = out.get("parsed") if isinstance(out, dict) else out
        return parsed or Answers()
    return call


def ask(facts: dict, reference, verdicts, cache_dir: Optional[Path] = None, llm: Optional[LLMCall] = None,
        offline: bool = False) -> dict:
    """``{"prompt_version", "status", "answers": {field: {answer, evidence, question}}}``.
    status: ``no_questions | cached | answered | offline_missing``."""
    qs = questions(reference, verdicts)
    base = {"prompt_version": PROMPT_VERSION, "answers": {}}
    if not qs or facts.get("error"):
        return {**base, "status": "no_questions"}
    summary = chart_summary(facts)
    prompt = _prompt(summary, qs)
    key = hashlib.sha256(json.dumps([PROMPT_VERSION, prompt], ensure_ascii=False).encode()).hexdigest()
    cache = Path(cache_dir) / CACHE_NAME if cache_dir else None
    stored = json.loads(cache.read_text(encoding="utf-8")) if cache and cache.exists() else {}
    entry = stored.get(key)
    status = "cached"
    if entry is None:
        if offline:
            return {**base, "status": "offline_missing", "questions": qs}
        answers = (llm or _default_llm())(prompt)
        entry = {"answers": answers.model_dump()["answers"]}
        status = "answered"
        if cache:
            stored[key] = entry
            cache.write_text(json.dumps(stored, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    asked = {q["field_id"]: q for q in qs}
    out = {}
    for a in entry["answers"]:
        f = a.get("field_id")
        if f in asked and a.get("answer") in ANSWERS and f not in out:      # only what was asked
            out[f] = {"answer": a["answer"], "evidence": str(a.get("evidence", ""))[:200],
                      "question": asked[f]["question"], "abstain_reason": asked[f]["abstain_reason"]}
    return {**base, "status": status, "answers": out,
            "unanswered": sorted(set(asked) - set(out))}
