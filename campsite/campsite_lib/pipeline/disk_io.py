"""Structured disk writes for pipeline run artifacts.

Directory layout:
  results/
    run_{YYYYMMDD_HHMMSS}/
      ir/{hypothesis_id}/
        ir.txt, ir_ast.json, visualization.py, vega_lite.json,
        si_nl.json, si_ir.json, si_vis.json, warnings.json
      no_ir/{hypothesis_id}/
        visualization.py, vega_lite.json, si_nl.json, si_vis.json,
        warnings.json
      comparisons/
        {hypothesis_id}_c1.json
        {hypothesis_id}_c2.json
      hypotheses.json
      violations.json
      summary.json
"""

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .records import (
    IRResult,
    NoIRResult,
    HypothesisRecord,
    HypothesisResult,
    RunSummary,
    SIBundle,
)
from .si_comparators import DriftViolation, SIComparison


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_run_dir(output_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def _bundle_to_dict(bundle: SIBundle) -> dict:
    return {
        "representation": bundle.representation,
        "fields": bundle.fields,
        "source_locations": bundle.source_locations,
        "warnings": bundle.warnings,
    }


def _comparison_to_dict(comp: SIComparison) -> dict:
    d = {
        "field_id": comp.field_id,
        "nl_value": comp.nl_value,
        "ir_value": comp.ir_value,
        "vis_value": comp.vis_value,
        "nl_ir_pass": comp.nl_ir_pass,
        "ir_vis_pass": comp.ir_vis_pass,
        "nl_vis_pass": comp.nl_vis_pass,
        "nl_ir_similarity": comp.nl_ir_similarity,
        "ir_vis_similarity": comp.ir_vis_similarity,
        "nl_vis_similarity": comp.nl_vis_similarity,
        "violations": [],
        "scores": comp.scores,
    }
    for v in comp.violations:
        d["violations"].append({
            "field_id": v.field_id,
            "type": v.violation_type.value if hasattr(v.violation_type, "value") else str(v.violation_type),
            "criticality": v.criticality.value if hasattr(v.criticality, "value") else str(v.criticality),
            "expected": str(v.expected) if v.expected is not None else None,
            "observed": str(v.observed) if v.observed is not None else None,
            "message": v.message,
        })
    return d


# ── Run-level setup ──────────────────────────────────────────────────────────

def write_hypothesis_metadata(run_dir: Path, records: list[HypothesisRecord]) -> None:
    """Write per-hypothesis metadata (persona, data, vagueness, type, etc.) to hypotheses.json."""
    rows = []
    for rec in records:
        row: dict[str, Any] = {
            "hypothesis_id": rec.hypothesis_id,
            "hypothesis_text": rec.hypothesis_text,
            "data": rec.dataset_name,
        }
        row.update(rec.metadata)
        rows.append(row)
    _write_json(run_dir / "hypotheses.json", rows)


# ── Per-condition writers ─────────────────────────────────────────────────────

def write_ir(
    run_dir: Path,
    result: IRResult,
    comparisons: Optional[list[SIComparison]] = None,
) -> None:
    base = run_dir / "ir" / result.hypothesis_id
    base.mkdir(parents=True, exist_ok=True)

    (base / "ir.txt").write_text(result.ir_text, encoding="utf-8")
    _write_json(base / "ir_ast.json", result.ir_ast or {})
    (base / "visualization.py").write_text(result.python_code, encoding="utf-8")
    _write_json(base / "vega_lite.json", result.vega_lite_spec)
    _write_json(base / "si_nl.json", _bundle_to_dict(result.nl_bundle))
    _write_json(base / "si_ir.json", _bundle_to_dict(result.ir_bundle))
    _write_json(base / "si_vis.json", _bundle_to_dict(result.vis_bundle))

    # Provenance: combine warnings from all bundles
    all_warnings = (
        result.nl_bundle.warnings
        + result.ir_bundle.warnings
        + result.vis_bundle.warnings
    )
    _write_json(base / "warnings.json", all_warnings)

    if comparisons:
        comp_dir = run_dir / "comparisons"
        comp_dir.mkdir(exist_ok=True)
        _write_json(
            comp_dir / f"{result.hypothesis_id}_c1.json",
            [_comparison_to_dict(c) for c in comparisons],
        )


def write_no_ir(
    run_dir: Path,
    result: NoIRResult,
    comparisons: Optional[list[SIComparison]] = None,
) -> None:
    base = run_dir / "no_ir" / result.hypothesis_id
    base.mkdir(parents=True, exist_ok=True)

    (base / "visualization.py").write_text(result.python_code, encoding="utf-8")
    _write_json(base / "vega_lite.json", result.vega_lite_spec)
    _write_json(base / "si_nl.json", _bundle_to_dict(result.nl_bundle))
    _write_json(base / "si_vis.json", _bundle_to_dict(result.vis_bundle))

    all_warnings = result.nl_bundle.warnings + result.vis_bundle.warnings
    _write_json(base / "warnings.json", all_warnings)

    if comparisons:
        comp_dir = run_dir / "comparisons"
        comp_dir.mkdir(exist_ok=True)
        _write_json(
            comp_dir / f"{result.hypothesis_id}_c2.json",
            [_comparison_to_dict(c) for c in comparisons],
        )


# ── Run-level aggregates ──────────────────────────────────────────────────────

def write_violations_log(
    run_dir: Path,
    all_comparisons: dict[str, dict[int, list[SIComparison]]],
) -> None:
    """Collect all violations across hypotheses and conditions into one file."""
    violations = []
    for hyp_id, cond_map in all_comparisons.items():
        for condition, comps in cond_map.items():
            for comp in comps:
                for v in comp.violations:
                    violations.append({
                        "hypothesis_id": hyp_id,
                        "condition": condition,
                        "field_id": comp.field_id,
                        "type": v.violation_type.value if hasattr(v.violation_type, "value") else str(v.violation_type),
                        "criticality": v.criticality.value if hasattr(v.criticality, "value") else str(v.criticality),
                        "expected": str(v.expected) if v.expected is not None else None,
                        "observed": str(v.observed) if v.observed is not None else None,
                        "message": v.message,
                    })
    _write_json(run_dir / "violations.json", violations)


def write_cost_summary(run_dir: Path, hyp_costs: list[dict]) -> None:
    """Write per-hypothesis token usage and run-level cost statistics to cost_summary.json."""
    import os
    provider = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()
    model = "claude-opus-5" if provider == "anthropic" else "gpt-5-nano"

    def _stats(values: list) -> dict:
        if not values:
            return {"min": 0, "max": 0, "avg": 0}
        return {"min": min(values), "max": max(values), "avg": sum(values) / len(values)}

    total_in = sum(h["input_tokens"] for h in hyp_costs)
    total_out = sum(h["output_tokens"] for h in hyp_costs)
    total_cost = sum(h["cost_usd"] for h in hyp_costs)

    _write_json(run_dir / "cost_summary.json", {
        "model": model,
        "hypotheses": hyp_costs,
        "run_totals": {
            "input_tokens": total_in,
            "output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "cost_usd": round(total_cost, 6),
        },
        "statistics": {
            "cost_usd": {k: round(v, 6) for k, v in _stats([h["cost_usd"] for h in hyp_costs]).items()},
            "input_tokens": _stats([h["input_tokens"] for h in hyp_costs]),
            "output_tokens": _stats([h["output_tokens"] for h in hyp_costs]),
            "total_tokens": _stats([h["total_tokens"] for h in hyp_costs]),
        },
    })


def write_summary(run_dir: Path, summary: RunSummary) -> None:
    _write_json(run_dir / "summary.json", {
        "run_id": summary.run_id,
        "total": summary.total,
        "ir_success": summary.ir_success,
        "no_ir_success": summary.no_ir_success,
        "total_violations": summary.total_violations,
        "violations_by_field": summary.violations_by_field,
        "errors": summary.errors,
    })


# ── SQLite sidecar ────────────────────────────────────────────────────────────

def _init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            total INTEGER,
            c1_success INTEGER,
            c2_success INTEGER,
            total_violations INTEGER
        );
        CREATE TABLE IF NOT EXISTS hypothesis_results (
            run_id TEXT,
            hypothesis_id TEXT,
            condition INTEGER,
            field_id TEXT,
            nl_value TEXT,
            ir_value TEXT,
            vis_value TEXT,
            nl_ir_pass INTEGER,
            ir_vis_pass INTEGER,
            nl_vis_pass INTEGER,
            nl_ir_similarity REAL,
            ir_vis_similarity REAL,
            nl_vis_similarity REAL,
            PRIMARY KEY (run_id, hypothesis_id, condition, field_id)
        );
        CREATE TABLE IF NOT EXISTS violations (
            run_id TEXT,
            hypothesis_id TEXT,
            condition INTEGER,
            field_id TEXT,
            violation_type TEXT,
            criticality TEXT,
            nl_value TEXT,
            extracted_value TEXT,
            message TEXT
        );
    """)
    conn.commit()
    return conn


def write_sqlite(
    run_dir: Path,
    summary: RunSummary,
    all_comparisons: dict[str, dict[int, list[SIComparison]]],
) -> None:
    """Write all run data to a SQLite sidecar in the run directory."""
    db_path = run_dir / "campsite.db"
    conn = _init_db(db_path)

    conn.execute(
        "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?)",
        (summary.run_id, summary.total, summary.ir_success,
         summary.no_ir_success, summary.total_violations),
    )

    for hyp_id, cond_map in all_comparisons.items():
        for condition, comps in cond_map.items():
            for comp in comps:
                conn.execute(
                    "INSERT OR REPLACE INTO hypothesis_results VALUES "
                    "(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        summary.run_id, hyp_id, condition, comp.field_id,
                        json.dumps(comp.nl_value, default=str),
                        json.dumps(comp.ir_value, default=str),
                        json.dumps(comp.vis_value, default=str),
                        int(comp.nl_ir_pass) if comp.nl_ir_pass is not None else None,
                        int(comp.ir_vis_pass) if comp.ir_vis_pass is not None else None,
                        int(comp.nl_vis_pass) if comp.nl_vis_pass is not None else None,
                        comp.nl_ir_similarity, comp.ir_vis_similarity, comp.nl_vis_similarity,
                    ),
                )
                for v in comp.violations:
                    conn.execute(
                        "INSERT INTO violations VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            summary.run_id, hyp_id, condition, comp.field_id,
                            v.violation_type.value if hasattr(v.violation_type, "value") else str(v.violation_type),
                            v.criticality.value if hasattr(v.criticality, "value") else str(v.criticality),
                            str(v.expected) if v.expected is not None else None,
                            str(v.observed) if v.observed is not None else None,
                            v.message,
                        ),
                    )

    conn.commit()
    conn.close()
