"""Artifact generation and direct analysis helpers."""

from .utils import log
from .artifact_gen import generate_artifact


async def run_artifact_gen(
    hypothesis: str,
    data_summary: dict,
    contextual_information: str | None = None,
) -> dict:
    """Generate a visualization artifact from a formal hypothesis.

    Returns dict with keys: vega_lite_spec, code, explanation.
    """
    log("Artifact Gen Start\n")
    result = await generate_artifact(
        hypothesis=hypothesis,
        data_summary=data_summary,
        contextual_information=contextual_information,
    )
    log(f"Artifact Gen End — code length: {len(result.python_code)}\n---\n")
    return {
        "vega_lite_spec": result.vega_lite_spec,
        "code": result.python_code,
        "explanation": result.explanation,
    }


async def direct_analysis(
    question: str,
    data_summary: dict,
    hypothesis_only: bool = False,
    contextual_information: str | None = None,
) -> dict:
    """Translate a research question to a formal hypothesis and optionally generate a visualization.

    Args:
        question: The formal or NL hypothesis to process.
        data_summary: Dataset column summary.
        hypothesis_only: If True, skip artifact generation.
        contextual_information: Grammar context for the artifact generator.

    Returns:
        dict with keys: hypothesis, vega_lite_spec, code, explanation.
    """
    result: dict = {"hypothesis": question, "vega_lite_spec": None, "code": None, "explanation": None}

    if not hypothesis_only:
        artifact = await run_artifact_gen(question, data_summary, contextual_information)
        result.update(artifact)

    return result
