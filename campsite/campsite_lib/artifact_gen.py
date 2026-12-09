"""Artifact generation: LLM produces Altair code; Vega-Lite spec extracted by execution.

Two condition variants:
- IR (grammar-guided): receives the formal IR hypothesis with grammar context
- No IR (flat): receives only the NL question, no grammar context
"""

import ast
import importlib
import itertools
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .contracts import ALLOWED_CHANNELS as _CONTRACT_CHANNELS
from .utils import get_llm_instance, log, prompt_logger

ALLOWED_MARKS: set[str] = {"area", "point", "line", "text", "rule", "rect", "bar"}
ALLOWED_CHANNELS: set[str] = set(_CONTRACT_CHANNELS)

MAX_RETRIES: int = 3

_N_STUB_ROWS = 30


# ── Result models ─────────────────────────────────────────────────────────────


class _CodeResult(BaseModel):
    """Internal: structured output from the code-generation LLM call."""

    python_code: str = Field(
        description=(
            "Top-level Python code (not wrapped in a function) using altair "
            "and, if modeling is needed, use statsmodels. Must assign the final "
            "Altair chart to a variable named `chart`."
        )
    )
    explanation: str = Field(
        description="A concise explanation of how this visualization evaluates the hypothesis."
    )


class ArtifactResult(BaseModel):
    """Public return type: Altair code is primary; Vega-Lite spec extracted from it."""

    python_code: str
    vega_lite_spec: str  # JSON string extracted from python_code via execution
    explanation: str
    constraint_violations: list[str] = []  # non-empty when marks/channels violated after MAX_RETRIES

    @property
    def parsed_vega_lite_spec(self) -> dict:
        return json.loads(self.vega_lite_spec)


# ── Validation helpers ────────────────────────────────────────────────────────


def _extract_marks(spec: dict) -> list[str]:
    marks: list[str] = []
    mark = spec.get("mark")
    if isinstance(mark, str):
        marks.append(mark)
    elif isinstance(mark, dict) and isinstance(mark.get("type"), str):
        marks.append(mark["type"])
    for key in ("layer", "hconcat", "vconcat", "concat"):
        for child in spec.get(key, []):
            if isinstance(child, dict):
                marks.extend(_extract_marks(child))
    return marks


def validate_marks(spec: dict) -> list[str]:
    return [m for m in _extract_marks(spec) if m not in ALLOWED_MARKS]


def _extract_encoding_channels(spec: dict) -> list[str]:
    channels: list[str] = []
    encoding = spec.get("encoding")
    if isinstance(encoding, dict):
        channels.extend(encoding.keys())
    for key in ("layer", "hconcat", "vconcat", "concat"):
        for child in spec.get(key, []):
            if isinstance(child, dict):
                channels.extend(_extract_encoding_channels(child))
    return channels


def validate_encodings(spec: dict) -> list[str]:
    return [ch for ch in _extract_encoding_channels(spec) if ch not in ALLOWED_CHANNELS]


# ── Stub DataFrame construction ───────────────────────────────────────────────


def _build_stub_df(data_summary: dict) -> pd.DataFrame:
    """Build a small synthetic DataFrame from data_summary statistics.

    Used to execute generated Altair code for spec extraction without needing
    the real dataset. 30 rows is enough to fit simple statsmodels models.
    """
    # Support both flat {col: meta} and nested {"columns": {col: meta}, ...} formats.
    col_meta = data_summary.get("columns", data_summary)
    if not isinstance(col_meta, dict):
        col_meta = data_summary
    columns: dict[str, list] = {}
    for col_name, col_info in col_meta.items():
        if not isinstance(col_info, dict):
            continue
        sem_type = col_info.get("semantic_type", "continuous")
        if sem_type == "continuous":
            low = col_info.get("min") or 0.0
            high = col_info.get("max") or 1.0
            if low == high:
                high = low + 1.0
            columns[col_name] = list(np.linspace(low, high, _N_STUB_ROWS))
        else:
            top_values = [entry["value"] for entry in col_info.get("top_values", [])]
            if not top_values:
                top_values = ["value"]
            columns[col_name] = list(
                itertools.islice(itertools.cycle(top_values), _N_STUB_ROWS)
            )
    if not columns:
        return pd.DataFrame()
    return pd.DataFrame(columns)


# ── Spec extraction via exec ──────────────────────────────────────────────────


def _imports_from_code(code: str) -> dict:
    """Parse import statements in generated code and return a pre-loaded namespace dict."""
    extras: dict = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return extras
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                key = alias.asname or alias.name.split(".")[0]
                try:
                    extras[key] = importlib.import_module(alias.name)
                except ImportError:
                    pass  # let exec surface the real error
        elif isinstance(node, ast.ImportFrom) and node.module:
            try:
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    key = alias.asname or alias.name
                    extras[key] = getattr(mod, alias.name, mod)
            except (ImportError, AttributeError):
                pass
    return extras


def _extract_spec_from_code(
    python_code: str,
    data_summary: dict,
    df: Optional[pd.DataFrame] = None,
) -> dict:
    """Execute generated Altair code; return chart.to_dict().

    Uses the provided real DataFrame when available, falling back to a
    synthetic stub built from data_summary statistics.
    """
    import altair as alt  # lazy import to avoid traitlets compatibility issues at module load

    exec_df = df if df is not None else _build_stub_df(data_summary)
    namespace: dict = {
        "df": exec_df,
        "pd": pd,
        "np": np,
        "alt": alt,
    }

    # Pre-load statsmodels under conventional aliases so generated code can use
    # sm.OLS / smf.ols without a fragile top-level import in the exec context.
    try:
        import statsmodels.api as _sm
        import statsmodels.formula.api as _smf
        namespace["sm"] = _sm
        namespace["smf"] = _smf
    except ImportError:
        pass

    namespace.update(_imports_from_code(python_code))
    exec(python_code, namespace)  # noqa: S102
    chart = namespace.get("chart")
    if chart is None:
        raise RuntimeError(
            "Generated code did not assign a variable named 'chart'. "
            "Ensure the code ends with `chart = alt.Chart(...).mark_*().encode(...)`."
        )
    return chart.to_dict()


# ── Grammar definition ────────────────────────────────────────────────────────

_GRAMMAR = ""
with open(Path(__file__).resolve().parent / "grammar_specs" / "grammar.peg", "r") as f:
    _GRAMMAR = f.read()


# ── Prompt templates ──────────────────────────────────────────────────────────

_CODE_GEN_RULES = """\
Visualization and modeling requirements:
- Construct **one visualization only**. \
- Use altair for any visualization. \ 
- For statistical tests and distribution functions (e.g. kruskal, mannwhitneyu, \
chi2.sf, t.ppf), use scipy.stats. For fitted models (regression, GLM, ANOVA \
tables, confidence intervals), use statsmodels.
- Never implement a statistical test or distribution function yourself.
- Only import pandas, numpy, altair, statsmodels, and scipy.stats, and only \
import what you use. Do not add placeholder imports.
- Write top-level code (not wrapped in a function) that assumes `df` is already \
defined as a pandas DataFrame.
- Store the final Altair chart in a variable named `chart`.
- Use only these marks: area, point, line, text, rule, rect, bar.
- Use only these encodings: x, y, x2, y2, xOffset, yOffset, color, size, shape, \
opacity, row, column, facet, tooltip, text, detail, order.
- Reference only column names that appear in the provided dataset summary.
- Any column used in an Altair encoding must have a name containing only \
alphanumeric characters, underscores, and spaces. If you create a derived \
column (e.g. a significance flag), rename it to a safe name before encoding. 
Vega-Lite silently misinterprets field names containing >, <, (, ), [, ], or . as path \
expressions, causing the mark to not render.

You must provide:
1. **python_code**: Complete top-level Python code using altair (and statsmodels or scipy.stats if needed).
2. **explanation**: A concise explanation of how this visualization evaluates the hypothesis.
"""

_IR_CODE_PROMPT = """\
I will pass you a formal hypothesis written in a structured grammar with comments clarifying certian details.
Write Python code using altair that visualizes this hypothesis, allowing a user to evaluate it.

The hypothesis is expressed using the following grammar definition:

{grammar}

{code_gen_rules}

Formal Hypothesis: {hypothesis}

Dataset Summary:
{data_summary}
"""

_NO_IR_CODE_PROMPT = """\
I will pass you a hypothesis about a dataset.
Write Python code using altair that visualizes this hypothesis, allowing a user to evaluate it.

{code_gen_rules}

Hypothesis: {question}

Dataset Summary:
{data_summary}
"""


# ── Core generation logic ─────────────────────────────────────────────────────


async def _generate_with_validation(
    code_prompt: str,
    base_code_parts: list[str],
    data_summary: dict,
    df: Optional[pd.DataFrame] = None,
    usage_records: Optional[list] = None,
) -> ArtifactResult:
    """Generate Altair code, exec it to extract Vega-Lite spec, validate marks/channels."""
    code_llm = get_llm_instance().with_structured_output(_CodeResult, include_raw=True)

    last_code_result: Optional[_CodeResult] = None
    last_spec_dict: Optional[dict] = None
    accepted = False

    for attempt in range(1, MAX_RETRIES + 1):
        prompt_logger.log_prompt(f"VIS artifact generation (attempt {attempt})", code_prompt)
        raw_result = await code_llm.ainvoke(code_prompt)
        code_result = raw_result.get("parsed") if isinstance(raw_result, dict) else raw_result
        if code_result is None:
            log(f"Artifact Gen - Structured output parsing failed (attempt {attempt}), retrying\n")
            continue
        if usage_records is not None:
            raw_msg = raw_result.get("raw") if isinstance(raw_result, dict) else None
            meta = getattr(raw_msg, "usage_metadata", None) or {}
            usage_records.append({
                "stage": "artifact_gen",
                "input_tokens": meta.get("input_tokens", 0),
                "output_tokens": meta.get("output_tokens", 0),
            })
        last_code_result = code_result
        log(f"Artifact Gen - Code generated (attempt {attempt}, {len(code_result.python_code)} chars)\n")

        try:
            spec_dict = _extract_spec_from_code(code_result.python_code, data_summary, df)
            last_spec_dict = spec_dict
        except Exception as exc:
            log(f"Artifact Gen - Exec failed (attempt {attempt}): {exc}\n")
            code_prompt = "\n".join([
                *base_code_parts,
                f"\n**ERROR**: Executing your code raised the following error:\n{exc}\n"
                "Please fix the issue and rewrite the code.",
            ])
            continue

        bad_marks = validate_marks(spec_dict)
        bad_channels = validate_encodings(spec_dict)
        if not bad_marks and not bad_channels:
            accepted = True
            break

        feedback_parts = list(base_code_parts)
        if bad_marks:
            log(f"Artifact Gen - Disallowed marks {bad_marks} found, retrying\n")
            feedback_parts.append(
                f"\n**CONSTRAINT – MARKS**: Your code used disallowed marks: "
                f"{', '.join(bad_marks)}. "
                f"Use only: {', '.join(sorted(ALLOWED_MARKS))}."
            )
        if bad_channels:
            log(f"Artifact Gen - Disallowed channels {bad_channels} found, retrying\n")
            feedback_parts.append(
                f"\n**CONSTRAINT – ENCODINGS**: Your code used disallowed channels: "
                f"{', '.join(bad_channels)}. "
                f"Use only: {', '.join(sorted(ALLOWED_CHANNELS))}."
            )
        code_prompt = "\n".join(feedback_parts)

    if accepted and attempt > 1:
        log(f"Artifact Gen - Code accepted after {attempt} attempt(s)\n")

    # If MAX_RETRIES exhausted: output whatever we have, flagging any violations
    violations: list[str] = []
    if last_spec_dict is not None:
        bad_marks = validate_marks(last_spec_dict)
        bad_channels = validate_encodings(last_spec_dict)
        if bad_marks:
            violations.append(f"disallowed mark(s): {', '.join(bad_marks)}")
        if bad_channels:
            violations.append(f"disallowed encoding(s): {', '.join(bad_channels)}")
        if violations:
            log(
                f"Artifact Gen - Constraint violations not resolved after "
                f"{MAX_RETRIES} attempts: {violations}\n"
            )

    if last_spec_dict is None:
        log(
            f"Artifact Gen - WARNING: all {MAX_RETRIES} exec attempt(s) failed; "
            "Vega-Lite spec is empty {{}}. Code-based VIS SI extraction will be used.\n"
        )

    return ArtifactResult(
        python_code=last_code_result.python_code,
        vega_lite_spec=json.dumps(last_spec_dict) if last_spec_dict else "{}",
        explanation=last_code_result.explanation,
        constraint_violations=violations,
    )


# ── IR: grammar-guided IR → VIS ──────────────────────────────────────────────


async def generate_artifact_ir(
    hypothesis: str,
    data_summary: dict,
    df: Optional[pd.DataFrame] = None,
    usage_records: Optional[list] = None,
) -> ArtifactResult:
    """IR: generate Altair code from a formal IR hypothesis (grammar-guided).

    The prompt includes the grammar definition so the LLM understands structured notation.
    The Vega-Lite spec is extracted by executing the generated code with df (real dataset)
    when provided, or a synthetic stub otherwise.
    """
    log("Artifact Gen [IR] - Generating from formal IR hypothesis\n")
    prompt = _IR_CODE_PROMPT.format(
        grammar=_GRAMMAR,
        code_gen_rules=_CODE_GEN_RULES,
        hypothesis=hypothesis,
        data_summary=json.dumps(data_summary, indent=2),
    )
    return await _generate_with_validation(prompt, [prompt], data_summary, df, usage_records)


# ── No IR: flat NL → VIS ─────────────────────────────────────────────────────


async def generate_artifact_no_ir(
    question: str,
    data_summary: dict,
    df: Optional[pd.DataFrame] = None,
    usage_records: Optional[list] = None,
) -> ArtifactResult:
    """No IR: generate Altair code directly from a NL research question.

    No grammar context is provided. The Vega-Lite spec is extracted by executing the
    generated code with df (real dataset) when provided, or a synthetic stub otherwise.
    """
    log("Artifact Gen [NoIR] - Generating from NL question (no grammar context)\n")
    prompt = _NO_IR_CODE_PROMPT.format(
        code_gen_rules=_CODE_GEN_RULES,
        question=question,
        data_summary=json.dumps(data_summary, indent=2),
    )
    return await _generate_with_validation(prompt, [prompt], data_summary, df, usage_records)


# ── Legacy: generate_artifact (backward-compatible) ───────────────────────────


async def generate_artifact(
    hypothesis: str,
    data_summary: dict,
    contextual_information: Optional[str] = None,
    df: Optional[pd.DataFrame] = None,
    usage_records: Optional[list] = None,
) -> ArtifactResult:
    """Generate an Altair visualization from a hypothesis string.

    Uses IR style (grammar context) when contextual_information is provided,
    otherwise No IR style (flat NL).
    """
    if contextual_information:
        log("Artifact Gen - Generating with grammar context (IR style)\n")
        prompt = _IR_CODE_PROMPT.format(
            grammar=_GRAMMAR,
            code_gen_rules=_CODE_GEN_RULES,
            hypothesis=hypothesis,
            data_summary=json.dumps(data_summary, indent=2),
        ) + f"\n\nAdditional context:\n{contextual_information}"
    else:
        log("Artifact Gen - Generating from hypothesis (No IR style)\n")
        prompt = _NO_IR_CODE_PROMPT.format(
            code_gen_rules=_CODE_GEN_RULES,
            question=hypothesis,
            data_summary=json.dumps(data_summary, indent=2),
        )
    return await _generate_with_validation(prompt, [prompt], data_summary, df, usage_records)
