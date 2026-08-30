"""No IR: flat NL → VIS pipeline step (no grammar context).

Sequence:
  1. NL → VIS  (flat prompt, no IR step)
  2. Extract VIS SI bundle (vega_utils + code_analysis)
  NL SI bundle is populated by pipeline_runner from the CSV ground truth.
"""

from typing import Any, Optional

import pandas as pd

from ..artifact_gen import generate_artifact_no_ir
from ..utils import log
from ..vega_utils import (
    extract_conditions_from_spec,
    extract_qty_root_fields,
    extract_ref_value,
)
from ..code_analysis import (
    extract_model_from_code,
    extract_qty_root_from_code,
    extract_conditions_from_code,
    detect_event_partition_from_code,
    find_vis_source_locations,
)
from .records import NoIRResult, SIBundle


def _extract_vis_si_bundle(spec: dict, code: str) -> SIBundle:
    """Extract SI fields from a Vega-Lite spec + Python code."""
    fields: dict[str, Any] = {}
    warnings: list[dict] = []

    fields["ref.value"] = extract_ref_value(spec)

    # qty.type, qty.uncertainty.form, event.partition: deferred to Stage 3
    fields["qty.type"] = None
    fields["qty.uncertainty.form"] = None

    qty_root_fields = extract_qty_root_fields(spec, code=code)
    if not qty_root_fields:
        qty_root_fields = extract_qty_root_from_code(code)
    fields["qty.root"] = " ".join(qty_root_fields) if qty_root_fields else None

    partition = detect_event_partition_from_code(code)
    fields["event.partition"] = partition

    conditions = extract_conditions_from_spec(spec)
    if not conditions:
        conditions = extract_conditions_from_code(code)
    fields["conditions"] = conditions

    models = extract_model_from_code(code)
    fields["qty.model"] = models if models else []

    # Fields not extractable from VIS alone
    fields.setdefault("comparator", None)
    fields.setdefault("ref.type", None)
    fields.setdefault("qty.uncertainty.type", None)
    fields.setdefault("qty.uncertainty.propagation", None)

    return SIBundle(
        representation="vis", fields=fields, warnings=warnings,
        source_locations=find_vis_source_locations(code, fields),
    )


async def run_no_ir(
    hypothesis_id: str,
    hypothesis_text: str,
    data_summary: dict,
    df: Optional[pd.DataFrame] = None,
    usage_records: Optional[list] = None,
) -> NoIRResult:
    """Run the full No IR pipeline for one hypothesis.

    Returns a NoIRResult with all artifacts and SI bundles populated.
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
            vis_bundle=SIBundle(representation="vis", fields={}, warnings=[]),
            error=f"VIS generation failed: {exc}",
        )

    # ── Stages 2–3: Extract SI bundles ────────────────────────────────────────
    # nl_bundle is left empty here; pipeline_runner fills it from the CSV ground truth.
    nl_bundle = SIBundle(representation="nl", fields={}, warnings=[])
    vis_bundle = _extract_vis_si_bundle(vega_lite_spec, python_code)

    log(f"[NoIR:{hypothesis_id}] SI extraction complete\n")
    return NoIRResult(
        hypothesis_id=hypothesis_id,
        vega_lite_spec=vega_lite_spec,
        python_code=python_code,
        nl_bundle=nl_bundle,
        vis_bundle=vis_bundle,
    )
