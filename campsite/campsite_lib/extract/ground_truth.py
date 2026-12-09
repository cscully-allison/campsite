"""Human ground truth for semantic-invariant fields.

The value the reviewer saw at review time comes from ``comparisons/Hxx_c{1,2}.json``
(the review frontend renders those, not ``si_*.json``). ``Hxx/corrections.json`` holds
only the fields the reviewer changed, so:

    ground truth = displayed value, overridden by the correction if one exists.

Uncorrected fields are only trustworthy when the artifact the reviewer looked at is
the one that produced the displayed value. For a few hypotheses the IR / VIS was
regenerated after the comparisons were written (see ``STALE``); their uncorrected
fields are marked ``verified=False`` and excluded from scoring by default.

Adjudicated resolutions of inconsistent human codes live in ``<run_dir>/gt_overrides.json`` and win over both.

NL is the exception: its ground truth is the standardized coding sheet
(``nl_ground_truth.json``, built from
``normalized_ground_truth_docs/NL_ground_truth_standardized.xlsx`` by ``build_nl_gt``).
The ``nl`` entries in ``corrections.json`` predate the standardization; they were folded
into the reviewed sheet or superseded by it, so they are not applied. ``displayed`` still
holds the review-time NL value, and an ``nl`` override in ``gt_overrides.json`` still wins.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

FIELDS = (
    "comparator",
    "ref.type",
    "ref.value",
    "qty.type",
    "qty.root",
    "qty.uncertainty.type",
    "qty.uncertainty.form",
    "qty.uncertainty.propagation",
    "qty.model",
    "event.partition",
    "conditions",
)

# representation → (comparisons suffix, value key in comparisons, corrections key, artifact dir)
REPRESENTATIONS = {
    "nl": ("c1", "nl_value", "nl", None),
    "ir": ("c1", "ir_value", "ir", "ir"),
    "vis_c1": ("c1", "vis_value", "vis_c1", "ir"),
    "vis_c2": ("c2", "vis_value", "vis_c2", "no_ir"),
}

# Artifacts regenerated after their comparisons file was written (found by comparing
# mtimes of ir.txt / vega_lite.json against comparisons/Hxx_c*.json in
# run_20260825_combined). Hand edits to visualization.py alone (render fixes made in
# the review frontend) are not listed: the auto VIS values were not re-extracted from
# them, but the reviewer coded the edited script.
STALE = {
    "ir": {"H14", "H16", "H20", "H29", "H32"},
    "vis_c1": {"H14", "H16", "H20", "H29", "H32"},
    "vis_c2": {"H29", "H32"},
}

SPLIT_PATH = Path(__file__).with_name("gt_split.json")
NL_GT_PATH = Path(__file__).with_name("nl_ground_truth.json")


@dataclass
class GTEntry:
    value: Any               # ground-truth value (JSON-decoded where possible)
    displayed: Any           # what the reviewer saw (auto-extracted at review time)
    corrected: bool          # reviewer changed this field
    adjudicated: bool        # value comes from gt_overrides.json
    verified: bool           # value is trustworthy for scoring


def _decode(val: Any) -> Any:
    """JSON-decode string values the review frontend stored as JSON text."""
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s or s[0] not in "[{\"":
        return val
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return val


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_nl_ground_truth(path: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Return ``{hyp_id: {field_id: value}}`` from the standardized NL coding sheet."""
    data = _load_json(Path(path or NL_GT_PATH))
    return {h: v["fields"] for h, v in data.items() if not h.startswith("_")}


def hypothesis_ids(run_dir: Path) -> list[str]:
    return sorted(p.name for p in (run_dir / "ir").iterdir() if p.is_dir())


def load_ground_truth(
    run_dir: Path,
    overrides_path: Optional[Path] = None,
    nl_path: Optional[Path] = None,
) -> dict[str, dict[str, dict[str, GTEntry]]]:
    """Return ``{hyp_id: {representation: {field_id: GTEntry}}}``."""
    run_dir = Path(run_dir)
    overrides_path = overrides_path or run_dir / "gt_overrides.json"
    overrides = _load_json(overrides_path) if overrides_path.exists() else {}
    nl_gt = load_nl_ground_truth(nl_path)

    gt: dict[str, dict[str, dict[str, GTEntry]]] = {}
    for hyp_id in hypothesis_ids(run_dir):
        corr_path = run_dir / hyp_id / "corrections.json"
        corrections = _load_json(corr_path) if corr_path.exists() else {}
        comps = {}
        for suffix in ("c1", "c2"):
            p = run_dir / "comparisons" / f"{hyp_id}_{suffix}.json"
            comps[suffix] = {c["field_id"]: c for c in _load_json(p)} if p.exists() else {}

        gt[hyp_id] = {}
        for rep, (suffix, value_key, corr_key, _) in REPRESENTATIONS.items():
            std = nl_gt.get(hyp_id) if rep == "nl" else None
            rep_corr = {} if std is not None else corrections.get(corr_key, {})
            rep_over = overrides.get(hyp_id, {}).get(rep, {})
            stale = hyp_id in STALE.get(rep, set())
            entries = {}
            for field_id in FIELDS:
                displayed = _decode(comps[suffix].get(field_id, {}).get(value_key))
                corrected = field_id in rep_corr
                adjudicated = field_id in rep_over
                if adjudicated:
                    value = _decode(rep_over[field_id])
                elif corrected:
                    value = _decode(rep_corr[field_id])
                elif std is not None:
                    value = std.get(field_id)
                else:
                    value = displayed
                entries[field_id] = GTEntry(
                    value=value,
                    displayed=displayed,
                    corrected=corrected,
                    adjudicated=adjudicated,
                    verified=corrected or adjudicated or std is not None or not stale,
                )
            gt[hyp_id][rep] = entries
    return gt


_SUMMARIES_DIR = Path(__file__).resolve().parents[3] / "data" / "summaries"


def dataset_columns(run_dir: Path) -> dict[str, list[str]]:
    """Return ``{hyp_id: [column names]}`` from each hypothesis's dataset summary."""
    from ..pipeline.pipeline_runner import DATASET_REGISTRY

    meta = _load_json(Path(run_dir) / "hypotheses.json")
    cache: dict[str, list[str]] = {}
    out = {}
    for row in meta:
        name = row.get("data", "")
        if name not in cache:
            entry = DATASET_REGISTRY.get(name)
            path = _SUMMARIES_DIR / entry["file"] if entry else None
            cache[name] = list(_load_json(path)) if path and path.exists() else []
        out[row["hypothesis_id"]] = cache[name]
    return out


def load_split() -> dict[str, list[str]]:
    """Return ``{"dev": [...], "test": [...]}`` hypothesis ids."""
    return _load_json(SPLIT_PATH)
