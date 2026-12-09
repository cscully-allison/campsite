"""Re-run SI comparisons over an existing pipeline run, applying corrections.

Usage::

    from campsite.campsite_lib.pipeline import recompare_with_corrections
    from pathlib import Path

    out = recompare_with_corrections(
        run_dir=Path("results/run_20260825_combined"),
        csv_path=Path("normalized_ground_truth_docs/NL_ground_truth_standardized.csv"),
    )
    print(f"Written to: {out}")

The function is entirely deterministic — no LLM calls are made.  For each
hypothesis it:

  1. Reads the NL ground-truth from the updated CSV (the standardized NL codes, built
     by ``extract.build_nl_gt``).
  2. Applies ``corrections.json`` ``nl`` overrides on top only if
     ``apply_nl_corrections=True``: the standardized CSV already folds in (or
     supersedes) the review-time NL corrections.
  3. Reads the on-disk IR and VIS bundles, applies ``ir`` / ``vis_c1`` /
     ``vis_c2`` overrides from ``corrections.json``.
  4. Re-runs the structural comparison (``extract.compare``) for both conditions.
  5. Writes a new run directory with updated comparisons, si_*.json files,
     violations.json, summary.json, and campsite.db.
"""

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .disk_io import (
    _bundle_to_dict,
    _comparison_to_dict,
    _make_run_dir,
    _write_json,
    write_violations_log,
    write_summary,
    write_sqlite,
)
from .pipeline_runner import load_hypotheses_csv
from .records import HypothesisRecord, RunSummary, SIBundle
from .si_comparators import SIComparison


# ── Bundle helpers ─────────────────────────────────────────────────────────────

def _load_bundle(path: Path, representation: str) -> Optional[SIBundle]:
    """Load a si_*.json file from disk into an SIBundle.  Returns None if missing."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return SIBundle(
        representation=data.get("representation", representation),
        fields=data.get("fields", {}),
        source_locations=data.get("source_locations", {}),
        warnings=data.get("warnings", []),
    )


def _parse_value(val: Any) -> Any:
    """Attempt JSON parse of string values (mirrors _JSON_COLUMNS handling in pipeline_runner)."""
    if not isinstance(val, str):
        return val
    stripped = val.strip()
    if not stripped:
        return val
    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return val


def _apply_overrides(bundle: SIBundle, overrides: dict) -> SIBundle:
    """Return a new SIBundle with corrections merged in (overrides win).

    Keys starting with ``_`` are skipped (metadata like ``_code_lines``).
    String values are attempted JSON-parsed to match pipeline_runner behaviour.
    """
    merged = dict(bundle.fields)
    for k, v in overrides.items():
        if k.startswith("_"):
            continue
        merged[k] = _parse_value(v)
    return SIBundle(
        representation=bundle.representation,
        fields=merged,
        source_locations=bundle.source_locations,
        warnings=bundle.warnings,
    )


def _nl_bundle_from_record(record: HypothesisRecord) -> SIBundle:
    """Wrap the CSV ground-truth into an SIBundle."""
    return SIBundle(
        representation="nl",
        fields=dict(record.nl_si_bundle),
    )


# ── Main entry point ──────────────────────────────────────────────────────────

def recompare_with_corrections(
    run_dir: Path | str,
    csv_path: Path | str,
    output_dir: Optional[Path | str] = None,
    hypothesis_ids: Optional[list[str]] = None,
    apply_nl_corrections: bool = False,
) -> Path:
    """Re-run SI comparisons using corrected bundles; write to a new directory.

    Args:
        run_dir:        Path to an existing pipeline run
                        (e.g. ``results/run_20260825_combined``).
        csv_path:       Path to the (updated) hypotheses input CSV.
        output_dir:     Destination directory.  Auto-generated under
                        ``results/`` if ``None``.
        hypothesis_ids: Restrict to a subset.  ``None`` processes all
                        hypotheses found in ``run_dir/hypotheses.json``.
        apply_nl_corrections: Layer ``corrections.json`` ``nl`` entries over the
                        CSV (only for pre-standardization CSVs).


    Returns:
        The path to the newly written run directory.
    """
    run_dir = Path(run_dir)
    csv_path = Path(csv_path)

    # ── Discover hypothesis IDs ──────────────────────────────────────────────

    hyp_meta_path = run_dir / "hypotheses.json"
    if hyp_meta_path.exists():
        with hyp_meta_path.open(encoding="utf-8") as f:
            all_ids = [row["hypothesis_id"] for row in json.load(f)]
    else:
        # Fallback: scan ir/ subdirectories
        all_ids = sorted(p.name for p in (run_dir / "ir").iterdir() if p.is_dir())

    target_ids = hypothesis_ids if hypothesis_ids is not None else all_ids

    # ── Load updated NL ground truth from CSV ────────────────────────────────

    csv_records: dict[str, HypothesisRecord] = {
        rec.hypothesis_id: rec
        for rec in load_hypotheses_csv(csv_path)
    }

    # ── Create output directory ───────────────────────────────────────────────

    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_root = run_dir.parent
        out_path = results_root / f"run_{stamp}_corrected"
    else:
        out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Copy static top-level files that don't change
    for fname in ("hypotheses.json", "cost_summary.json"):
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, out_path / fname)

    # ── Per-hypothesis recompare ──────────────────────────────────────────────

    from ..extract.compare import StructuralComparator
    from ..extract.orientation import orders_for
    from ..extract.ground_truth import dataset_columns
    cols = dataset_columns(run_dir)
    all_comparisons: dict[str, dict[int, list[SIComparison]]] = {}
    ir_success = 0
    no_ir_success = 0
    errors: list[dict] = []

    for hyp_id in target_ids:
        comparator = StructuralComparator(cols.get(hyp_id))
        corrections_path = run_dir / hyp_id / "corrections.json"
        corrections: dict = {}
        if corrections_path.exists():
            with corrections_path.open(encoding="utf-8") as f:
                corrections = json.load(f)

        # ── Build NL bundle: CSV values → corrections["nl"] overrides ──────

        csv_rec = csv_records.get(hyp_id)
        if csv_rec is None:
            errors.append({"hypothesis_id": hyp_id, "condition": "both", "message": "Not found in CSV; skipping"})
            continue

        nl_bundle_base = _nl_bundle_from_record(csv_rec)
        nl_overrides = {k: v for k, v in corrections.get("nl", {}).items()
                        if not k.startswith("_")} if apply_nl_corrections else {}
        nl_bundle = _apply_overrides(nl_bundle_base, nl_overrides) if nl_overrides else nl_bundle_base

        # ── Condition 1 (IR) ─────────────────────────────────────────────────

        ir_dir = run_dir / "ir" / hyp_id
        ir_bundle_raw = _load_bundle(ir_dir / "si_ir.json", "ir")
        vis_c1_bundle_raw = _load_bundle(ir_dir / "si_vis.json", "vis")

        if ir_bundle_raw is not None and vis_c1_bundle_raw is not None:
            ir_bundle = _apply_overrides(ir_bundle_raw, {
                k: v for k, v in corrections.get("ir", {}).items() if not k.startswith("_")
            })
            vis_c1_bundle = _apply_overrides(vis_c1_bundle_raw, {
                k: v for k, v in corrections.get("vis_c1", {}).items() if not k.startswith("_")
            })

            c1_comps = comparator.compare_ir(nl_bundle, ir_bundle, vis_c1_bundle,
                                             orders_for(nl_bundle.fields, ir_dir, vis_c1_bundle.fields))

            # Write corrected bundles
            c1_out = out_path / "ir" / hyp_id
            c1_out.mkdir(parents=True, exist_ok=True)
            _write_json(c1_out / "si_nl.json", _bundle_to_dict(nl_bundle))
            _write_json(c1_out / "si_ir.json", _bundle_to_dict(ir_bundle))
            _write_json(c1_out / "si_vis.json", _bundle_to_dict(vis_c1_bundle))

            # Copy artifact files that aren't re-generated
            for fname in ("ir.txt", "ir_ast.json", "visualization.py", "vega_lite.json", "warnings.json"):
                src = ir_dir / fname
                if src.exists():
                    shutil.copy2(src, c1_out / fname)

            # Write comparison
            comp_dir = out_path / "comparisons"
            comp_dir.mkdir(exist_ok=True)
            _write_json(comp_dir / f"{hyp_id}_c1.json", [_comparison_to_dict(c) for c in c1_comps])

            all_comparisons.setdefault(hyp_id, {})[1] = c1_comps
            ir_success += 1
        else:
            errors.append({"hypothesis_id": hyp_id, "condition": 1, "message": "Missing ir or vis bundle on disk"})

        # ── Condition 2 (No IR) ───────────────────────────────────────────────

        no_ir_dir = run_dir / "no_ir" / hyp_id
        vis_c2_bundle_raw = _load_bundle(no_ir_dir / "si_vis.json", "vis")

        if vis_c2_bundle_raw is not None:
            vis_c2_bundle = _apply_overrides(vis_c2_bundle_raw, {
                k: v for k, v in corrections.get("vis_c2", {}).items() if not k.startswith("_")
            })

            c2_comps = comparator.compare_no_ir(nl_bundle, vis_c2_bundle,
                                                orders_for(nl_bundle.fields, no_ir_dir, vis_c2_bundle.fields,
                                                           with_ir=False))

            # Write corrected bundles
            c2_out = out_path / "no_ir" / hyp_id
            c2_out.mkdir(parents=True, exist_ok=True)
            _write_json(c2_out / "si_nl.json", _bundle_to_dict(nl_bundle))
            _write_json(c2_out / "si_vis.json", _bundle_to_dict(vis_c2_bundle))

            for fname in ("visualization.py", "vega_lite.json", "warnings.json"):
                src = no_ir_dir / fname
                if src.exists():
                    shutil.copy2(src, c2_out / fname)

            comp_dir = out_path / "comparisons"
            comp_dir.mkdir(exist_ok=True)
            _write_json(comp_dir / f"{hyp_id}_c2.json", [_comparison_to_dict(c) for c in c2_comps])

            all_comparisons.setdefault(hyp_id, {})[2] = c2_comps
            no_ir_success += 1
        else:
            errors.append({"hypothesis_id": hyp_id, "condition": 2, "message": "Missing no_ir vis bundle on disk"})

    # ── Aggregate + write summary files ──────────────────────────────────────

    total_violations = sum(
        len(comp.violations)
        for cond_map in all_comparisons.values()
        for comps in cond_map.values()
        for comp in comps
    )

    violations_by_field: dict[str, int] = {}
    for cond_map in all_comparisons.values():
        for comps in cond_map.values():
            for comp in comps:
                if comp.violations:
                    violations_by_field[comp.field_id] = (
                        violations_by_field.get(comp.field_id, 0) + len(comp.violations)
                    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"run_{stamp}_corrected"
    summary = RunSummary(
        run_id=run_id,
        total=len(target_ids),
        ir_success=ir_success,
        no_ir_success=no_ir_success,
        total_violations=total_violations,
        violations_by_field=violations_by_field,
        errors=errors,
    )

    write_violations_log(out_path, all_comparisons)
    write_summary(out_path, summary)
    write_sqlite(out_path, summary, all_comparisons)

    return out_path
