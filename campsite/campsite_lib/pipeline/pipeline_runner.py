"""Main pipeline orchestrator.

Reads a hypotheses CSV, runs selected conditions for each row, writes
structured output to disk, and returns a RunSummary.
"""

import asyncio
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

# ── Dataset registry ──────────────────────────────────────────────────────────

# Maps the value of the "data" column in the input CSV to the corresponding
# summary file name and dataset metadata (label + description).  Add a new
# entry here whenever a new dataset is introduced.
DATASET_REGISTRY: dict[str, dict[str, str]] = {
    "Aurora": {
        "file": "aurora_data_summary.json",
        "datafile": "aurora_hpc.csv",
        "label": "Aurora HPC job queue records",
        "description": (
            "Job scheduling and resource usage records from the Aurora HPC system "
            "at Argonne National Laboratory. Each row represents one submitted job, "
            "including queue timing, resource allocation, and execution outcome."
        ),
    },
    "Kestrel": {
        "file": "kestrel_data_summary.json",
        "datafile": "kestrel.parquet",
        "label": "Kestrel HPC job queue records",
        "description": (
            "Job scheduling and resource usage records from the Kestrel HPC system "
            "at the National Laboratory of the Rockies. Each row represents one "
            "submitted job, including queue wait times, resource allocation, and "
            "execution state."
        ),
    },
    "GPU Node": {
        "file": "gpu_node_data_summary.json",
        "datafile": "gpu_node.csv.gz",
        "label": "GPU node telemetry from ANL's Polaris",
        "description": (
            "Sampled time series metrics from GPU nodes on ANL's Polaris "
            "supercomputer. Each row is one timestamped sample describing GPU "
            "utilization, memory, power usage, and temperature across various hosts."
        ),
    },
}

from ..utils import log, compute_cost
from .ir import run_ir
from .no_ir import run_no_ir
from .disk_io import (
    _make_run_dir,
    write_ir,
    write_no_ir,
    write_hypothesis_metadata,
    write_violations_log,
    write_summary,
    write_sqlite,
    write_cost_summary,
)
from .records import HypothesisRecord, HypothesisResult, RunSummary, SIBundle
from .si_comparators import SIComparatorRunner


# ── CSV parsing ───────────────────────────────────────────────────────────────

# Columns expected in the input CSV that are parsed as JSON (list/dict fields)
_JSON_COLUMNS = frozenset([
    "comparator", "ref.type", "ref.value",
    "qty.type", "qty.root",
    "qty.uncertainty.type", "qty.uncertainty.form", "qty.uncertainty.propagation",
    "qty.model", "event.partition", "conditions",
])


def load_hypotheses_csv(path: Path) -> list[HypothesisRecord]:
    """Parse input CSV into HypothesisRecord list.

    Expected columns: hypothesis_id, hypothesis_text, plus one column per
    SI field for ground-truth NL values. The "data" column is extracted as
    dataset_name for automatic summary routing. All other columns go into metadata.
    """
    records: list[HypothesisRecord] = []
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            hyp_id = row.get("hypothesis_id") or row.get("id") or str(len(records) + 1)
            hyp_text = row.get("hypothesis_text") or row.get("hypothesis") or ""
            dataset_name = (row.get("data") or "").strip()
            nl_bundle: dict[str, Any] = {}
            metadata: dict[str, Any] = {}
            for col, val in row.items():
                if col in ("hypothesis_id", "id", "hypothesis_text", "hypothesis", "data"):
                    continue
                if col in _JSON_COLUMNS:
                    try:
                        nl_bundle[col] = json.loads(val) if val.strip() else None
                    except (json.JSONDecodeError, ValueError):
                        nl_bundle[col] = val or None
                else:
                    metadata[col] = val
            records.append(HypothesisRecord(
                hypothesis_id=hyp_id,
                hypothesis_text=hyp_text,
                nl_si_bundle=nl_bundle,
                metadata=metadata,
                dataset_name=dataset_name,
            ))
    return records


# ── Runner ────────────────────────────────────────────────────────────────────

class PipelineRunner:
    """Orchestrates the full semantic drift analysis pipeline."""

    def __init__(
        self,
        summaries_dir: Optional[Path | str] = None,
        data_summary: Optional[dict] = None,
        datafiles_dir: Optional[Path | str] = None,
    ):
        """
        summaries_dir: path to the directory containing per-dataset summary JSON
                       files (e.g. Path("data/summaries")).  When provided, the
                       runner automatically selects the correct summary for each
                       hypothesis based on its "data" CSV column value using
                       DATASET_REGISTRY.

        data_summary: legacy fallback — a single pre-built summary dict applied
                      to every hypothesis regardless of dataset.  Used when
                      summaries_dir is None.  Exactly one of summaries_dir or
                      data_summary must be provided.

        datafiles_dir: path to the directory containing the real dataset files
                       (e.g. Path("data")).  When provided, the runner loads the
                       real DataFrame for each dataset (keyed by DATASET_REGISTRY
                       "datafile") and passes it to the exec step so generated
                       Altair code runs against actual data instead of a stub.
        """
        if summaries_dir is None and data_summary is None:
            raise ValueError("Provide either summaries_dir or data_summary.")
        self.summaries_dir: Optional[Path] = Path(summaries_dir) if summaries_dir else None
        self.data_summary: Optional[dict] = data_summary
        self.datafiles_dir: Optional[Path] = Path(datafiles_dir) if datafiles_dir else None
        self._summary_cache: dict[str, dict] = {}
        self._df_cache: dict[str, pd.DataFrame] = {}
        self._comparator = SIComparatorRunner()

    def _load_summary(self, dataset_name: str) -> dict:
        """Load and cache the data summary for dataset_name from DATASET_REGISTRY."""
        if dataset_name in self._summary_cache:
            return self._summary_cache[dataset_name]

        entry = DATASET_REGISTRY.get(dataset_name)
        if entry is None:
            known = ", ".join(f'"{k}"' for k in DATASET_REGISTRY)
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. "
                f"Known datasets: {known}. "
                f"Add an entry to DATASET_REGISTRY in pipeline_runner.py to support it."
            )

        summary_path = self.summaries_dir / entry["file"]  # type: ignore[operator]
        if not summary_path.exists():
            raise FileNotFoundError(
                f"Summary file not found for dataset '{dataset_name}': {summary_path}"
            )

        with summary_path.open(encoding="utf-8") as f:
            columns = json.load(f)

        summary = {
            "dataset": entry["label"],
            "description": entry["description"],
            "columns": columns,
        }
        self._summary_cache[dataset_name] = summary
        return summary

    def _get_summary(self, record: HypothesisRecord) -> dict:
        """Return the data summary for a hypothesis, routing by dataset if available."""
        if self.summaries_dir is not None:
            return self._load_summary(record.dataset_name)
        return self.data_summary  # type: ignore[return-value]

    def _load_df(self, dataset_name: str) -> pd.DataFrame:
        """Load and cache the real DataFrame for dataset_name from DATASET_REGISTRY."""
        if dataset_name in self._df_cache:
            return self._df_cache[dataset_name]

        entry = DATASET_REGISTRY.get(dataset_name)
        if entry is None or not entry.get("datafile"):
            raise ValueError(f"No datafile registered for dataset '{dataset_name}'.")

        data_path = self.datafiles_dir / entry["datafile"]  # type: ignore[operator]
        if not data_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found for '{dataset_name}': {data_path}"
            )

        suffix = data_path.name
        if suffix.endswith(".parquet"):
            df = pd.read_parquet(data_path)
        elif suffix.endswith(".csv.gz"):
            import polars as pl
            df = pl.read_csv(data_path).to_pandas()
        else:
            df = pd.read_csv(data_path)

        log(f"Loaded dataset '{dataset_name}' ({len(df)} rows, {len(df.columns)} cols)\n")
        self._df_cache[dataset_name] = df
        return df

    def _get_df(self, record: HypothesisRecord) -> Optional[pd.DataFrame]:
        """Return the real DataFrame for a hypothesis, or None if datafiles_dir unset."""
        if self.datafiles_dir is None:
            return None
        try:
            return self._load_df(record.dataset_name)
        except Exception as exc:
            log(f"Warning: could not load real dataset for '{record.dataset_name}': {exc}\n")
            return None

    def run(
        self,
        input_csv: Path,
        output_dir: Path,
        conditions: list[int] = [1, 2],
        hypothesis_ids: Optional[list[str]] = None,
    ) -> RunSummary:
        """Synchronous entry point. Uses a thread when a loop is already running (e.g. Jupyter)."""
        coro = self.run_async(input_csv, output_dir, conditions, hypothesis_ids)
        try:
            asyncio.get_running_loop()
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()
        except RuntimeError:
            return asyncio.run(coro)

    async def run_async(
        self,
        input_csv: Path,
        output_dir: Path,
        conditions: list[int] = [1, 2],
        hypothesis_ids: Optional[list[str]] = None,
    ) -> RunSummary:
        records = load_hypotheses_csv(input_csv)
        if hypothesis_ids is not None:
            records = [r for r in records if r.hypothesis_id in hypothesis_ids]

        run_dir = _make_run_dir(output_dir)
        run_id = run_dir.name
        log(f"Pipeline run {run_id}: {len(records)} hypotheses, conditions {conditions}\n")
        write_hypothesis_metadata(run_dir, records)

        c1_success = 0
        c2_success = 0
        all_comparisons: dict[str, dict[int, list]] = {}
        errors: list[dict] = []
        violations_by_field: dict[str, int] = {}
        all_hyp_costs: list[dict] = []

        for record in records:
            hyp_id = record.hypothesis_id
            all_comparisons[hyp_id] = {}
            data_summary = self._get_summary(record)
            real_df = self._get_df(record)
            usage_records: list[dict] = []

            # ── IR ────────────────────────────────────────────────────────────
            if 1 in conditions:
                try:
                    c1_result = await run_ir(
                        hyp_id, record.hypothesis_text, data_summary,
                        df=real_df, usage_records=usage_records,
                    )
                    if c1_result.error:
                        errors.append({"hypothesis_id": hyp_id, "condition": 1,
                                       "message": c1_result.error})
                    else:
                        c1_success += 1
                    nl_b = SIBundle("nl", record.nl_si_bundle)
                    c1_result.nl_bundle = nl_b
                    comps = self._comparator.compare_ir(
                        nl_b, c1_result.ir_bundle, c1_result.vis_bundle
                    )
                    all_comparisons[hyp_id][1] = comps
                    write_ir(run_dir, c1_result, comps)
                    for comp in comps:
                        violations_by_field.setdefault(comp.field_id, 0)
                        violations_by_field[comp.field_id] += len(comp.violations)
                except Exception as exc:
                    log(f"[IR:{hyp_id}] Unhandled error: {exc}\n")
                    errors.append({"hypothesis_id": hyp_id, "condition": 1,
                                   "message": str(exc)})

            # ── No IR ─────────────────────────────────────────────────────────
            if 2 in conditions:
                try:
                    c2_result = await run_no_ir(
                        hyp_id, record.hypothesis_text, data_summary,
                        df=real_df, usage_records=usage_records,
                    )
                    if c2_result.error:
                        errors.append({"hypothesis_id": hyp_id, "condition": 2,
                                       "message": c2_result.error})
                    else:
                        c2_success += 1
                    nl_b = SIBundle("nl", record.nl_si_bundle)
                    comps = self._comparator.compare_no_ir(nl_b, c2_result.vis_bundle)
                    all_comparisons[hyp_id][2] = comps
                    write_no_ir(run_dir, c2_result, comps)
                    for comp in comps:
                        violations_by_field.setdefault(comp.field_id, 0)
                        violations_by_field[comp.field_id] += len(comp.violations)
                except Exception as exc:
                    log(f"[NoIR:{hyp_id}] Unhandled error: {exc}\n")
                    errors.append({"hypothesis_id": hyp_id, "condition": 2,
                                   "message": str(exc)})

            total_in = sum(r["input_tokens"] for r in usage_records)
            total_out = sum(r["output_tokens"] for r in usage_records)
            all_hyp_costs.append({
                "hypothesis_id": hyp_id,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "cost_usd": compute_cost(total_in, total_out),
                "calls": usage_records,
            })

        total_violations = sum(violations_by_field.values())
        summary = RunSummary(
            run_id=run_id,
            total=len(records),
            ir_success=c1_success,
            no_ir_success=c2_success,
            total_violations=total_violations,
            violations_by_field=violations_by_field,
            errors=errors,
        )
        write_violations_log(run_dir, all_comparisons)
        write_summary(run_dir, summary)
        write_sqlite(run_dir, summary, all_comparisons)
        write_cost_summary(run_dir, all_hyp_costs)

        log(f"Run {run_id} complete. "
            f"IR={c1_success}/{len(records)}, NoIR={c2_success}/{len(records)}, "
            f"violations={total_violations}\n")
        return summary

    async def run_one(
        self,
        record: HypothesisRecord,
        output_dir: Path,
        conditions: list[int] = [1, 2],
    ) -> HypothesisResult:
        """Run a single hypothesis through the selected conditions."""
        run_dir = _make_run_dir(output_dir)
        result = HypothesisResult(hypothesis_id=record.hypothesis_id)
        data_summary = self._get_summary(record)
        real_df = self._get_df(record)

        if 1 in conditions:
            c1 = await run_ir(
                record.hypothesis_id, record.hypothesis_text, data_summary, df=real_df
            )
            nl_b = SIBundle("nl", record.nl_si_bundle)
            c1.nl_bundle = nl_b
            comps = self._comparator.compare_ir(nl_b, c1.ir_bundle, c1.vis_bundle)
            write_ir(run_dir, c1, comps)
            result.ir = c1

        if 2 in conditions:
            c2 = await run_no_ir(
                record.hypothesis_id, record.hypothesis_text, data_summary, df=real_df
            )
            nl_b = SIBundle("nl", record.nl_si_bundle)
            comps = self._comparator.compare_no_ir(nl_b, c2.vis_bundle)
            write_no_ir(run_dir, c2, comps)
            result.no_ir = c2

        return result
