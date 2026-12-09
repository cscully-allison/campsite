"""Load the experiment datasets for re-executing generated visualization code.

Reuses the pipeline's ``DATASET_REGISTRY``. Text files are converted once to parquet
under ``data/cache/`` (the 4.6 GB gzipped GPU telemetry CSV takes minutes to parse;
the parquet copy loads in seconds). Loaded frames are cached in-process.

``sample`` (rows) takes a deterministic random sample, for fast iteration; the
generated code originally ran on the full data, so full data reproduces it exactly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
CACHE_DIR = DATA_DIR / "cache"
_frames: dict[tuple[str, Optional[int]], pd.DataFrame] = {}


def _parquet_path(datafile: str) -> Path:
    return CACHE_DIR / (datafile.split(".")[0] + ".parquet")


def load_dataset(name: str, sample: Optional[int] = None) -> pd.DataFrame:
    from ..pipeline.pipeline_runner import DATASET_REGISTRY

    key = (name, sample)
    if key in _frames:
        return _frames[key]
    entry = DATASET_REGISTRY[name]
    src = DATA_DIR / entry["datafile"]
    if src.suffix == ".parquet":
        path = src
    else:
        path = _parquet_path(entry["datafile"])
        if not path.exists():
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            import polars as pl
            pl.read_csv(src, infer_schema_length=100_000).write_parquet(path)
    df = pd.read_parquet(path)
    if sample is not None and sample < len(df):
        df = df.sample(n=sample, random_state=0).reset_index(drop=True)
    _frames[key] = df
    return df
