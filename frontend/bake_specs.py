"""Pre-generate Vega-Lite specs for Heroku deployment.

Run from the project root:
    python frontend/bake_specs.py results/run_20260825_combined

Creates vega_lite_baked.json in each ir/<hypId>/ and no_ir/<hypId>/
directory. The render endpoint serves these directly, skipping the
dataset download that hits Heroku's 30-second request timeout.

Datasets larger than MAX_ROWS are randomly sampled before being passed
to visualization.py so the baked specs stay a reasonable size.
Pass --force to overwrite already-baked specs.
"""

import json
import sys
from pathlib import Path

MAX_ROWS = 50_000

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_MAP = {
    "Aurora":   BASE_DIR / "data" / "aurora_hpc.csv",
    "Kestrel":  BASE_DIR / "data" / "kestrel.parquet",
    "GPU NODE": BASE_DIR / "data" / "gpu_node.csv.gz",
}

import altair as alt
import numpy as np
import pandas as pd

_dataset_cache: dict[str, pd.DataFrame] = {}


def _load_dataset(name: str) -> pd.DataFrame:
    if name in _dataset_cache:
        return _dataset_cache[name]
    path = next((v for k, v in DATASET_MAP.items() if k.lower() == name.lower()), None)
    if path is None:
        raise ValueError(f"Unknown dataset: {name!r}")
    print(f"  Loading {path.name} …", flush=True)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.name.endswith(".csv.gz"):
        import polars as pl
        df = pl.read_csv(path).to_pandas()
    else:
        df = pd.read_csv(path)
    for col in df.columns:
        if pd.api.types.is_timedelta64_dtype(df[col]):
            df[col] = df[col].dt.total_seconds()
    _dataset_cache[name] = df
    return df


def _sample(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    if len(df) > MAX_ROWS:
        return df.sample(MAX_ROWS, random_state=seed).reset_index(drop=True)
    return df


def bake(run_dir: Path, force: bool = False) -> None:
    hyps = json.loads((run_dir / "hypotheses.json").read_text())
    for hyp in hyps:
        hyp_id = hyp["hypothesis_id"]
        dataset_name = hyp.get("data", "")
        try:
            df = _load_dataset(dataset_name)
        except Exception as exc:
            print(f"  SKIP {hyp_id}: dataset error — {exc}", flush=True)
            continue

        for cond_dir in ("ir", "no_ir"):
            code_path = run_dir / cond_dir / hyp_id / "visualization.py"
            out_path  = run_dir / cond_dir / hyp_id / "vega_lite_baked.json"
            if not code_path.exists():
                continue
            if out_path.exists() and not force:
                print(f"  {cond_dir}/{hyp_id}: already baked (pass --force to redo)", flush=True)
                continue

            code = code_path.read_text()

            # Try up to 5 random seeds — statistical models can fail on a
            # particular sample if the subset is degenerate (empty groups,
            # ill-conditioned matrix, etc.)
            seeds = [42, 7, 123, 999, 2024]
            chart = None
            last_err = None
            for seed in seeds:
                df_sample = _sample(df, seed)
                g: dict = {"df": df_sample, "alt": alt, "pd": pd, "np": np, "__builtins__": __builtins__}
                try:
                    exec(code, g)  # noqa: S102
                    chart = g.get("chart")
                    if chart is not None:
                        if seed != seeds[0]:
                            print(f"  {cond_dir}/{hyp_id}: succeeded on seed={seed}", flush=True)
                        break
                except Exception as exc:
                    last_err = exc

            if chart is None:
                # Fall back to PNG from the pre-existing full-data vega_lite.json
                vl_path = run_dir / cond_dir / hyp_id / "vega_lite.json"
                png_path = run_dir / cond_dir / hyp_id / "vega_lite_baked.png"
                if vl_path.exists():
                    try:
                        import vl_convert as vlc
                        png_bytes = vlc.vegalite_to_png(vl_spec=vl_path.read_text(), scale=2)
                        png_path.write_bytes(png_bytes)
                        print(f"  {cond_dir}/{hyp_id}: PNG from full-data spec ({len(png_bytes)//1024} KB)", flush=True)
                    except ImportError:
                        print(f"  {cond_dir}/{hyp_id}: all seeds failed; install vl-convert-python for PNG fallback — {last_err}", flush=True)
                    except Exception as exc:
                        print(f"  {cond_dir}/{hyp_id}: PNG generation failed — {exc}", flush=True)
                else:
                    print(f"  {cond_dir}/{hyp_id}: all seeds failed and no vega_lite.json — {last_err}", flush=True)
                continue

            try:
                alt.data_transformers.disable_max_rows()
                spec = json.loads(chart.to_json())
                out_path.write_text(json.dumps(spec))
                size_kb = out_path.stat().st_size // 1024
                print(f"  {cond_dir}/{hyp_id}: {size_kb} KB", flush=True)
            except Exception as exc:
                print(f"  {cond_dir}/{hyp_id}: serialization failed — {exc}", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv

    if not args:
        print("Usage: python frontend/bake_specs.py <run_dir> [--force]")
        sys.exit(1)

    run_dir = Path(args[0])
    if not run_dir.exists():
        print(f"Run directory not found: {run_dir}")
        sys.exit(1)

    print(f"Baking specs for {run_dir.name} (MAX_ROWS={MAX_ROWS:,}) …")
    bake(run_dir, force=force)
    print("Done.")
