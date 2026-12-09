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
from .records import IRResult, NoIRResult


class PipelineDebugger:
    """Step-by-step pipeline runner for development and inspection in Jupyter."""

    def __init__(self, data_summary: Optional[dict] = None, df: Optional[pd.DataFrame] = None):
        self.data_summary = data_summary or {}
        self.df = df

    async def run_one_verbose(
        self,
        hypothesis_text: str,
        condition: int = 1,
        hypothesis_id: str = "debug_hyp",
        nl_ground_truth: Optional[dict] = None,
        log_path: Optional[Path] = None,
    ) -> dict:
        """Run one hypothesis through a single condition with step-by-step logging.

        Returns a dict with all artifacts, SI bundles (post-hoc extractors) and comparisons.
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

            self._report_si(_log, result_dict, nl_ground_truth or c1.nl_bundle.fields,
                            c1.ir_text, c1.python_code, c1.vega_lite_spec)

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

            self._report_si(_log, result_dict, nl_ground_truth or c2.nl_bundle.fields,
                            None, c2.python_code, c2.vega_lite_spec)

        _log("\n=== Done ===\n")
        if log_path:
            log_path.write_text("".join(lines), encoding="utf-8")
        return result_dict

    def _report_si(self, _log, result_dict: dict, nl_fields: dict, ir_text: Optional[str],
                   code: str, spec: dict) -> None:
        """Extract SI with the post-hoc extractors (``extract.check``) and log the comparison."""
        from ..extract.check import check_artifacts

        _log("--- NL SI bundle ---\n")
        for fid, val in (nl_fields or {}).items():
            _log(f"  {fid}: {val!r}\n")
        if not nl_fields:
            _log("  (empty)\n")
        res = check_artifacts(nl_fields, ir_text, code if self.df is not None else None, self.df,
                              disk_spec=spec)
        for key, label in (("ir", "IR"), ("vis", "VIS")):
            part = res[key]
            if part is None:
                if key == "vis" and self.df is None:
                    _log("\n--- VIS SI bundle: skipped (no DataFrame to execute the code on) ---\n")
                continue
            _log(f"\n--- {label} SI bundle ---\n")
            for fid, val in part["fields"].items():
                conf = part["provenance"].get(fid, {}).get("confidence", "")
                _log(f"  {fid}: {val!r}{'  [low confidence]' if conf == 'low' else ''}\n")
            if part.get("render_failed"):
                _log(f"  [render failed] {part.get('error')}\n")
            result_dict[f"{key}_bundle"] = part["fields"]
        result_dict["nl_bundle"] = nl_fields
        _log("\n--- SI comparisons ---\n")
        for comp in res["comparisons"]:
            pairs = [("NL→IR", comp.nl_ir_pass), ("IR→VIS", comp.ir_vis_pass), ("NL→VIS", comp.nl_vis_pass)]
            status = "  ".join(f"{n}:{'PASS' if p else 'FAIL'}" for n, p in pairs if p is not None)
            _log(f"  {comp.field_id:<30} {status}\n")
            for v in comp.violations:
                _log(f"    VIOLATION: {v.message}\n")
        result_dict["comparisons"] = [{"field_id": c.field_id, "nl_ir_pass": c.nl_ir_pass,
                                       "ir_vis_pass": c.ir_vis_pass, "nl_vis_pass": c.nl_vis_pass,
                                       "violations": len(c.violations)} for c in res["comparisons"]]
        result_dict["failures"] = res["failures"]

