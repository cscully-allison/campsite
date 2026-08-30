"""Manual testing interface for running and inspecting individual hypotheses.

Designed for use in Jupyter notebooks:

    from campsite.campsite_lib.pipeline.debugger import PipelineDebugger
    db = PipelineDebugger(data_summary={...})
    result = await db.run_one_verbose("Is MEDIAN(QUEUED_WAIT_SECONDS) != 0 ...", condition=1)
"""

import asyncio
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ..ir_parser import parse_hypothesis
from ..utils import log, prompt_logger
from .ir import run_ir
from .no_ir import run_no_ir
from .records import IRResult, NoIRResult, SIBundle
from .si_comparators import SIComparatorRunner


class PipelineDebugger:
    """Step-by-step pipeline runner for development and inspection in Jupyter."""

    def __init__(self, data_summary: Optional[dict] = None, df: Optional[pd.DataFrame] = None):
        self.data_summary = data_summary or {}
        self.df = df
        self._comparator = SIComparatorRunner()

    async def run_one_verbose(
        self,
        hypothesis_text: str,
        condition: int = 1,
        hypothesis_id: str = "debug_hyp",
        nl_ground_truth: Optional[dict] = None,
        log_path: Optional[Path] = None,
    ) -> dict:
        """Run one hypothesis through a single condition with step-by-step logging.

        Returns a dict with all artifacts and SI bundles for notebook inspection.
        """
        prompt_logger.start()
        lines: list[str] = []

        def _log(msg: str) -> None:
            lines.append(msg)
            print(msg, end="")

        _log(f"=== PipelineDebugger: condition={condition}, id={hypothesis_id} ===\n")
        _log(f"Hypothesis: {hypothesis_text}\n\n")

        result_dict: dict[str, Any] = {
            "hypothesis_id": hypothesis_id,
            "hypothesis_text": hypothesis_text,
            "condition": condition,
        }

        if condition == 1:
            _log("--- Stage 1–3: NL → IR → VIS ---\n")
            c1: IRResult = await run_ir(
                hypothesis_id, hypothesis_text, self.data_summary, df=self.df
            )
            result_dict["ir_text"] = c1.ir_text
            result_dict["ir_ast"] = c1.ir_ast
            result_dict["vega_lite_spec"] = c1.vega_lite_spec
            result_dict["python_code"] = c1.python_code
            result_dict["error"] = c1.error

            if c1.error:
                _log(f"ERROR: {c1.error}\n")
                return result_dict

            _log(f"IR:\n{c1.ir_text}\n\n")

            # Report parser failures immediately after the IR text.
            _pr = parse_hypothesis(c1.ir_text)
            if _pr.is_partial:
                _log("--- IR parse errors ---\n")
                for _err in _pr.errors:
                    span = (
                        f" (chars {_err.start}–{_err.end})" if _err.end > _err.start else ""
                    )
                    _log(f"  [{_err.boundary}]{span} {_err.message}\n")
                    if _err.text and _err.text != c1.ir_text:
                        _log(f"    near: {_err.text!r}\n")
                _log("\n")

            _log(f"VIS (Vega-Lite, {len(json.dumps(c1.vega_lite_spec))} chars)\n")
            _log(f"Python code ({len(c1.python_code)} chars)\n\n")

            _log("--- Stage 4: NL SI bundle ---\n")
            nl_display = nl_ground_truth or c1.nl_bundle.fields
            if nl_display:
                for fid, val in nl_display.items():
                    src = "(ground truth)" if nl_ground_truth else ""
                    _log(f"  {fid}: {val!r}  {src}\n")
            else:
                _log("  (empty)\n")
            if c1.nl_bundle.warnings:
                for w in c1.nl_bundle.warnings:
                    _log(f"  [NL warning] {w.get('message', w)}\n")

            _log("\n--- Stage 5: IR SI bundle ---\n")
            for fid, val in c1.ir_bundle.fields.items():
                _log(f"  {fid}: {val!r}\n")
            if c1.ir_bundle.warnings:
                for w in c1.ir_bundle.warnings:
                    _log(f"  [IR warning] {w.get('message', w)}\n")

            _log("\n--- Stage 6: VIS SI bundle ---\n")
            for fid, val in c1.vis_bundle.fields.items():
                _log(f"  {fid}: {val!r}\n")
            if c1.vis_bundle.warnings:
                _log("\nVIS warnings:\n")
                for w in c1.vis_bundle.warnings:
                    _log(f"  [{w['field_id']}] {w['message']}\n")

            result_dict["nl_bundle"] = c1.nl_bundle.fields
            result_dict["ir_bundle"] = c1.ir_bundle.fields
            result_dict["vis_bundle"] = c1.vis_bundle.fields

            # Comparison
            nl_b = SIBundle("nl", nl_ground_truth or c1.nl_bundle.fields)
            comparisons = self._comparator.compare_ir(
                nl_b, c1.ir_bundle, c1.vis_bundle
            )
            _log("\n--- SI Comparisons (NL→IR→VIS) ---\n")
            for comp in comparisons:
                status_ni = "PASS" if comp.nl_ir_pass else ("FAIL" if comp.nl_ir_pass is False else "N/A")
                status_iv = "PASS" if comp.ir_vis_pass else ("FAIL" if comp.ir_vis_pass is False else "N/A")
                _log(
                    f"  {comp.field_id:<35} "
                    f"NL→IR:{status_ni}({comp.nl_ir_similarity or 0:.2f})  "
                    f"IR→VIS:{status_iv}({comp.ir_vis_similarity or 0:.2f})\n"
                )
                for v in comp.violations:
                    _log(f"    VIOLATION: {v.message}\n")
            result_dict["comparisons"] = [
                {
                    "field_id": c.field_id,
                    "nl_ir_pass": c.nl_ir_pass,
                    "ir_vis_pass": c.ir_vis_pass,
                    "violations": len(c.violations),
                }
                for c in comparisons
            ]

        elif condition == 2:
            _log("--- Stage 1: NL → VIS ---\n")
            c2: NoIRResult = await run_no_ir(
                hypothesis_id, hypothesis_text, self.data_summary, df=self.df
            )
            result_dict["vega_lite_spec"] = c2.vega_lite_spec
            result_dict["python_code"] = c2.python_code
            result_dict["error"] = c2.error

            if c2.error:
                _log(f"ERROR: {c2.error}\n")
                return result_dict

            _log(f"VIS (Vega-Lite, {len(json.dumps(c2.vega_lite_spec))} chars)\n")

            _log("\n--- Stage 2: NL SI bundle ---\n")
            for fid, val in c2.nl_bundle.fields.items():
                _log(f"  {fid}: {val!r}\n")

            _log("\n--- Stage 3: VIS SI bundle ---\n")
            for fid, val in c2.vis_bundle.fields.items():
                _log(f"  {fid}: {val!r}\n")
            if c2.vis_bundle.warnings:
                _log("\nVIS warnings:\n")
                for w in c2.vis_bundle.warnings:
                    _log(f"  [{w['field_id']}] {w['message']}\n")

            result_dict["nl_bundle"] = c2.nl_bundle.fields
            result_dict["vis_bundle"] = c2.vis_bundle.fields

            nl_b = SIBundle("nl", nl_ground_truth or c2.nl_bundle.fields)
            comparisons = self._comparator.compare_no_ir(nl_b, c2.vis_bundle)
            _log("\n--- SI Comparisons (NL→VIS) ---\n")
            for comp in comparisons:
                status = "PASS" if comp.nl_vis_pass else ("FAIL" if comp.nl_vis_pass is False else "N/A")
                _log(
                    f"  {comp.field_id:<35} "
                    f"NL→VIS:{status}({comp.nl_vis_similarity or 0:.2f})\n"
                )
                for v in comp.violations:
                    _log(f"    VIOLATION: {v.message}\n")
            result_dict["comparisons"] = [
                {
                    "field_id": c.field_id,
                    "nl_vis_pass": c.nl_vis_pass,
                    "violations": len(c.violations),
                }
                for c in comparisons
            ]

        _log("\n=== Done ===\n")
        if log_path:
            log_path.write_text("".join(lines), encoding="utf-8")
        return result_dict
