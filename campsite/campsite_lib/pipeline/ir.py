"""IR: grammar-guided NL → IR → VIS pipeline step.

Sequence:
  1. NL → IR  (LLM with grammar conventions in prompt)
  2. IR → AST (ir_parser.parse_hypothesis)
  3. IR → VIS (artifact_gen_ir: grammar-guided prompt)

SI extraction and comparison are post-hoc (``python -m campsite.campsite_lib.extract.run``).
"""

import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ..artifact_gen import generate_artifact_ir
from ..ir_ast import ParseResult
from ..ir_parser import parse_hypothesis, parse_result_to_dict
from ..utils import get_llm_instance, log, extract_text_content, prompt_logger
from .records import IRResult, SIBundle

_GRAMMAR = ""

with open(Path(__file__).resolve().parent / ".." / "grammar_specs" / "grammar.peg", 'r') as f:
    _GRAMMAR = f.read()

# Comment guidance shared by the generation and retry prompts. Avoid asking the
# model to write out its "thinking": Opus 5 refuses that (stop_reason=refusal).
_COMMENT_GUIDANCE = """\
    1. Decompose discrete semantic parts of the hypothesis into their own lines in the IR e.g. (a variable assignment should be on one line)
    2. Place the portion of a natural language hypothesis that is encoded in a specific line in the IR as a comment above that line
        a. Lines that draw from multiple portions of the natural language can be separated with ". . ."
        b. This should be similar to how compilers place source code annotations in compiled IR
    3. Use one block comment (/* ... */) for translator's notes (e.g. flag ambiguities and justify why you chose a particular encoding). 
"""

# 4. Add one block comment which states your understanding of why a person would posit this hypothesis in natural language.

# Prompt to generate the IR string from NL
_IR_GEN_PROMPT = """\
You are a formal hypothesis translator. Convert the following natural language hypothesis \
into a structured formal hypothesis using the grammar provided:

{grammar}

Be very careful to translate this using only production rules allowable by the grammar. The result
should be deterministically parsable.

When generating remember to perform the following:
""" + _COMMENT_GUIDANCE + """

Return ONLY the formal hypothesis string — no explanation, no markdown, no code fences.

Natural language hypothesis: {hypothesis}

Dataset columns available: {columns}
"""

_IR_RETRY_PROMPT = """\
You are a formal hypothesis translator. A previous attempt to translate the natural language \
hypothesis below produced an IR string that could not be parsed.

Grammar:
{grammar}

Natural language hypothesis: {hypothesis}
Dataset columns available: {columns}

Previous (invalid) IR output:
{previous_ir}

Parse errors encountered:
{errors}

Correct the IR so it is valid according to the grammar above. \

When fixing remember the following generation guidance was provided for the original generation:
""" + _COMMENT_GUIDANCE + """

Adhere exactly to the grammar — only use production rules the grammar allows. \
Return ONLY the corrected formal hypothesis string — no explanation, no markdown, no code fences.
"""

_MAX_IR_RETRIES = 2


def _columns_to_str(data_summary: dict) -> str:
    """Flatten columns into a string.

    Handles three formats:
      - dict[str, dict]: {col_name: metadata_dict, ...} (e.g. aurora_data_summary.json)
      - list[dict]: [{"name": col, "type": ...}, ...]
      - list[str]: ["col1", "col2", ...]
    """
    cols = data_summary.get("columns", [])
    if not cols:
        return "(unknown)"
    if isinstance(cols, dict):
        parts = []
        for name, meta in cols.items():
            dtype = meta.get("dtype") or meta.get("type") or "" if isinstance(meta, dict) else ""
            parts.append(f"{name} ({dtype})" if dtype else name)
        return ", ".join(parts)
    if isinstance(cols[0], dict):
        return ", ".join(
            f"{c['name']} ({c.get('type', '')})" if c.get('type') else c['name']
            for c in cols
        )
    return ", ".join(cols)


async def _generate_ir(
    hypothesis_text: str,
    data_summary: dict,
    usage_records: Optional[list] = None,
) -> str:
    """Call LLM to translate NL → formal IR string."""
    columns = _columns_to_str(data_summary)
    prompt = _IR_GEN_PROMPT.format(
        hypothesis=hypothesis_text,
        columns=columns,
        grammar=_GRAMMAR
    )
    prompt_logger.log_prompt("IR generation", prompt)
    response = await get_llm_instance().ainvoke(prompt)
    if usage_records is not None:
        meta = getattr(response, "usage_metadata", None) or {}
        usage_records.append({
            "stage": "ir_gen",
            "input_tokens": meta.get("input_tokens", 0),
            "output_tokens": meta.get("output_tokens", 0),
        })
    return _response_text(response, "ir_gen")


# A Markdown code fence wrapping the whole response, e.g. ```ir\n...\n```
_WRAPPING_FENCE_RE = re.compile(r"\A```[^\n]*\n(.*?)\n?```\Z", re.DOTALL)


def _response_text(response, stage: str) -> str:
    """Extract IR text from an LLM response, logging why when it comes back empty.

    Some models (notably Sonnet) wrap the IR in a code fence despite being told
    not to; strip it here so it doesn't cost a parse-failure retry.
    """
    text = extract_text_content(response)
    m = _WRAPPING_FENCE_RE.match(text)
    if m:
        log(f"[{stage}] Stripped wrapping code fence from LLM output\n")
        text = m.group(1).strip()
    if not text:
        content = getattr(response, "content", None)
        blocks = (
            [b.get("type") if isinstance(b, dict) else getattr(b, "type", type(b).__name__)
             for b in content]
            if isinstance(content, list) else [type(content).__name__]
        )
        stop_reason = (getattr(response, "response_metadata", None) or {}).get("stop_reason")
        out_tokens = (getattr(response, "usage_metadata", None) or {}).get("output_tokens")
        log(f"[{stage}] EMPTY text — stop_reason={stop_reason}, blocks={blocks}, "
            f"output_tokens={out_tokens}\n")
    return text


def _format_parse_errors(parse_result: "ParseResult") -> str:
    """Format ErrorNode list into a human-readable string for the retry prompt."""
    lines = []
    for err in parse_result.errors:
        loc = f" (chars {err.start}–{err.end})" if err.end > err.start else ""
        lines.append(f"- [{err.boundary}]{loc}: {err.message}")
        if err.text:
            lines.append(f"  near: {err.text!r}")
    return "\n".join(lines) if lines else "(no detail available)"


async def _generate_ir_with_retry(
    hypothesis_text: str,
    data_summary: dict,
    usage_records: Optional[list] = None,
) -> "tuple[str, ParseResult]":
    """Generate IR and retry up to _MAX_IR_RETRIES times if the parse fails."""
    columns = _columns_to_str(data_summary)
    ir_text = await _generate_ir(hypothesis_text, data_summary, usage_records)
    parse_result = parse_hypothesis(ir_text)

    for attempt in range(_MAX_IR_RETRIES):
        if not parse_result.is_partial:
            break
        if not ir_text.strip():
            # Nothing to repair — ask for a fresh translation instead
            log(f"[IR retry {attempt + 1}/{_MAX_IR_RETRIES}] Empty IR — regenerating\n")
            ir_text = await _generate_ir(hypothesis_text, data_summary, usage_records)
            parse_result = parse_hypothesis(ir_text)
            continue
        error_detail = _format_parse_errors(parse_result)
        log(f"[IR retry {attempt + 1}/{_MAX_IR_RETRIES}] Parse failed — re-prompting with errors:\n{error_detail}\n")
        prompt = _IR_RETRY_PROMPT.format(
            grammar=_GRAMMAR,
            hypothesis=hypothesis_text,
            columns=columns,
            previous_ir=ir_text,
            errors=error_detail,
        )
        prompt_logger.log_prompt(f"IR retry (attempt {attempt + 1})", prompt)
        response = await get_llm_instance().ainvoke(prompt)
        if usage_records is not None:
            meta = getattr(response, "usage_metadata", None) or {}
            usage_records.append({
                "stage": "ir_gen_retry",
                "input_tokens": meta.get("input_tokens", 0),
                "output_tokens": meta.get("output_tokens", 0),
            })
        ir_text = _response_text(response, "ir_gen_retry")
        parse_result = parse_hypothesis(ir_text)

    return ir_text, parse_result


async def run_ir(
    hypothesis_id: str,
    hypothesis_text: str,
    data_summary: dict,
    df: Optional[pd.DataFrame] = None,
    usage_records: Optional[list] = None,
) -> IRResult:
    """Run the full IR pipeline for one hypothesis."""
    log(f"[IR:{hypothesis_id}] Starting grammar-guided pipeline\n")

    # ── Stage 1: NL → IR (with parse-failure retry) ───────────────────────────
    parse_result: Optional[ParseResult] = None
    try:
        ir_text, parse_result = await _generate_ir_with_retry(
            hypothesis_text, data_summary, usage_records
        )
        if not ir_text.strip():
            raise RuntimeError("LLM returned empty output on every attempt")
        log(f"[IR:{hypothesis_id}] IR generated ({len(ir_text)} chars)"
            + (" — partial parse after retries" if parse_result.is_partial else "") + "\n")
    except Exception as exc:
        log(f"[IR:{hypothesis_id}] IR generation failed: {exc}\n")
        return IRResult(
            hypothesis_id=hypothesis_id,
            ir_text="",
            ir_ast=None,
            vega_lite_spec={},
            python_code="",
            nl_bundle=SIBundle(representation="nl", fields={}, warnings=[]),
            error=f"IR generation failed: {exc}",
        )

    # ── Stage 2: IR → AST (parse_result already computed in Stage 1) ──────────
    ir_ast_dict: Optional[dict] = None
    try:
        ir_ast_dict = parse_result_to_dict(parse_result)
        if parse_result.is_partial:
            ir_ast_dict["_partial"] = True
            ir_ast_dict["_parse_errors"] = [
                {
                    "boundary": e.boundary,
                    "message": e.message,
                    "text": e.text,
                    "start": e.start,
                    "end": e.end,
                }
                for e in parse_result.errors
            ]
    except Exception as exc:
        log(f"[IR:{hypothesis_id}] IR AST dict conversion warning: {exc}\n")

    # ── Stage 3: IR → VIS ─────────────────────────────────────────────────────
    try:
        artifact_result = await generate_artifact_ir(ir_text, data_summary, df, usage_records)
        python_code = artifact_result.python_code
        vega_lite_spec = artifact_result.parsed_vega_lite_spec
        log(f"[IR:{hypothesis_id}] Visualization generated\n")
    except Exception as exc:
        log(f"[IR:{hypothesis_id}] VIS generation failed: {exc}\n")
        return IRResult(
            hypothesis_id=hypothesis_id,
            ir_text=ir_text,
            ir_ast=ir_ast_dict,
            vega_lite_spec={},
            python_code="",
            nl_bundle=SIBundle(representation="nl", fields={}, warnings=[]),
            error=f"VIS generation failed: {exc}",
        )

    # SI extraction and comparison are post-hoc: python -m campsite.campsite_lib.extract.run
    return IRResult(
        hypothesis_id=hypothesis_id,
        ir_text=ir_text,
        ir_ast=ir_ast_dict,
        vega_lite_spec=vega_lite_spec,
        python_code=python_code,
        nl_bundle=SIBundle(representation="nl", fields={}, warnings=[]),
    )
