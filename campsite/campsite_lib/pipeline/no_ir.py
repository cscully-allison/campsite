"""No IR: flat NL → VIS pipeline step (no grammar context).

Sequence:
  1. NL → VIS  (flat prompt, no IR step)

SI extraction and comparison are post-hoc (``python -m campsite.campsite_lib.extract.run``).
  NL SI bundle is populated by pipeline_runner from the CSV ground truth.
"""

from typing import Any, Optional

import pandas as pd

from ..artifact_gen import generate_artifact_no_ir
from ..utils import log
from .records import NoIRResult, SIBundle


async def run_no_ir(
    hypothesis_id: str,
    hypothesis_text: str,
    data_summary: dict,
    df: Optional[pd.DataFrame] = None,
    usage_records: Optional[list] = None,
) -> NoIRResult:
    """Run the full No IR pipeline for one hypothesis.

    Returns a NoIRResult with the generated artifacts.
    Sets result.error if any stage fails fatally.
    """
    log(f"[NoIR:{hypothesis_id}] Starting flat NL→VIS pipeline\n")

    # ── Stage 1: NL → VIS ─────────────────────────────────────────────────────
    try:
        artifact_result = await generate_artifact_no_ir(
            hypothesis_text, data_summary, df, usage_records
        )
        python_code = artifact_result.python_code
        vega_lite_spec = artifact_result.parsed_vega_lite_spec
        log(f"[NoIR:{hypothesis_id}] Visualization generated\n")
    except Exception as exc:
        log(f"[NoIR:{hypothesis_id}] VIS generation failed: {exc}\n")
        return NoIRResult(
            hypothesis_id=hypothesis_id,
            vega_lite_spec={},
            python_code="",
            nl_bundle=SIBundle(representation="nl", fields={}, warnings=[]),
            error=f"VIS generation failed: {exc}",
        )

    # nl_bundle is filled by pipeline_runner from the CSV ground truth; SI extraction and
    # comparison are post-hoc: python -m campsite.campsite_lib.extract.run
    return NoIRResult(
        hypothesis_id=hypothesis_id,
        vega_lite_spec=vega_lite_spec,
        python_code=python_code,
        nl_bundle=SIBundle(representation="nl", fields={}, warnings=[]),
    )
