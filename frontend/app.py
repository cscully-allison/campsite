"""Standalone Flask server for the semantic drift review interface.

Run from the project root:
    python frontend/app.py

Serves the analysis UI at http://localhost:5001 and provides JSON APIs
for navigating pipeline run results and rendering visualizations with
real datasets.

Environment variables
---------------------
PORT            Listening port (default 5001)
S3_BUCKET       S3 bucket name for dataset storage and corrections persistence.
                When set, datasets are downloaded from S3 if not found locally,
                and corrections are read/written to S3 instead of local disk.
AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_DEFAULT_REGION
                Standard boto3 credential env vars (required when S3_BUCKET is set).
"""

import importlib
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

# ── Dependency bootstrap ───────────────────────────────────────────────────────
# (import_name, pip_install_name)
_REQUIRED = [
    ("flask",   "flask"),
    ("altair",  "altair"),
    ("numpy",   "numpy"),
    ("pandas",  "pandas"),
    ("scipy",   "scipy"),
    ("pyarrow", "pyarrow"),
    ("polars",  "polars"),
    ("boto3",   "boto3"),
]

def _ensure_deps() -> None:
    missing = []
    for import_name, pip_name in _REQUIRED:
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing.append(pip_name)
    if missing:
        print(f"Installing missing packages: {', '.join(missing)}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", *missing]
        )
        print("Installation complete.", flush=True)

_ensure_deps()

import altair as alt
import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError
from flask import Flask, jsonify, request, send_file
from flask.wrappers import Response

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FRONTEND_DIR = Path(__file__).resolve().parent

S3_BUCKET = os.environ.get("S3_BUCKET")
# For Cloudflare R2 or other S3-compatible stores, set this to the provider's
# endpoint URL (e.g. https://<account-id>.r2.cloudflarestorage.com).
# Leave unset to use AWS S3.
S3_ENDPOINT_URL = os.environ.get("S3_ENDPOINT_URL")
READ_ONLY = os.environ.get("READ_ONLY", "false").lower() == "true"

DATASET_MAP: dict[str, Path] = {
    "Aurora": BASE_DIR / "data" / "aurora_hpc.csv",
    "Kestrel": BASE_DIR / "data" / "kestrel.parquet",
    "GPU NODE": BASE_DIR / "data" / "gpu_node.csv.gz",
}

# S3 key for each dataset (relative to bucket root)
S3_DATASET_KEYS: dict[str, str] = {
    "Aurora": "data/aurora_hpc.csv",
    "Kestrel": "data/kestrel.parquet",
    "GPU NODE": "data/gpu_node.csv.gz",
}

app = Flask(__name__)

# ── S3 helpers ─────────────────────────────────────────────────────────────────

def _s3_client():
    kwargs = {"endpoint_url": S3_ENDPOINT_URL} if S3_ENDPOINT_URL else {}
    return boto3.client("s3", **kwargs)


def _s3_download_to_temp(key: str, original_filename: str) -> Path:
    """Download an S3 object to a temp file, preserving the original suffix."""
    # Preserve double extensions like .csv.gz
    name = Path(original_filename)
    suffixes = "".join(name.suffixes)
    s3 = _s3_client()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffixes)
    try:
        s3.download_fileobj(S3_BUCKET, key, tmp)
    finally:
        tmp.close()
    return Path(tmp.name)


def _s3_read_json(key: str) -> dict | None:
    """Read a JSON object from S3; returns None if the key does not exist."""
    s3 = _s3_client()
    try:
        response = s3.get_object(Bucket=S3_BUCKET, Key=key)
        return json.loads(response["Body"].read())
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return None
        raise


def _s3_write_json(key: str, data: dict) -> None:
    """Write a dict as JSON to an S3 object."""
    s3 = _s3_client()
    s3.put_object(
        Bucket=S3_BUCKET,
        Key=key,
        Body=json.dumps(data, indent=2).encode(),
        ContentType="application/json",
    )


# ── Dataset cache ──────────────────────────────────────────────────────────────

_dataset_cache: dict[str, pd.DataFrame] = {}


def _read_df(path: Path, original_name: str = "") -> pd.DataFrame:
    """Load a DataFrame from a local path, detecting format from the filename."""
    name = original_name or path.name
    if name.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif name.endswith(".csv.gz"):
        import polars as pl
        df = pl.read_csv(path).to_pandas()
    else:
        df = pd.read_csv(path)
    for col in df.columns:
        if pd.api.types.is_timedelta64_dtype(df[col]):
            df[col] = df[col].dt.total_seconds()
    return df


def _load_dataset(name: str) -> pd.DataFrame:
    if name in _dataset_cache:
        return _dataset_cache[name]

    # Normalize to canonical name
    name_lower = name.lower()
    canonical = next((k for k in DATASET_MAP if k.lower() == name_lower), None)
    if canonical is None:
        raise ValueError(f"Unknown dataset: {name!r}")
    name = canonical

    if name in _dataset_cache:
        return _dataset_cache[name]

    local_path = DATASET_MAP[name]

    if local_path.exists():
        df = _read_df(local_path)
    elif S3_BUCKET:
        s3_key = S3_DATASET_KEYS[name]
        print(f"Downloading dataset '{name}' from s3://{S3_BUCKET}/{s3_key} …", flush=True)
        tmp_path = _s3_download_to_temp(s3_key, Path(s3_key).name)
        try:
            df = _read_df(tmp_path, original_name=Path(s3_key).name)
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        raise FileNotFoundError(
            f"Dataset '{name}' not found locally and S3_BUCKET is not configured."
        )

    _dataset_cache[name] = df
    return df


# ── Helper: safe local JSON / text read ───────────────────────────────────────

def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _read_text(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text()


def _corrections_key(run_id: str, hyp_id: str) -> str:
    return f"results/{run_id}/{hyp_id}/corrections.json"


def _load_corrections(run_id: str, hyp_id: str) -> dict:
    # Prefer the local file (committed to slug) over S3 so that corrections
    # baked into the deployment are always visible, even when S3 is configured.
    local = RESULTS_DIR / run_id / hyp_id / "corrections.json"
    if local.exists():
        return _read_json(local) or {}
    if S3_BUCKET:
        return _s3_read_json(_corrections_key(run_id, hyp_id)) or {}
    return {}


def _save_corrections(run_id: str, hyp_id: str, data: dict) -> None:
    if S3_BUCKET:
        _s3_write_json(_corrections_key(run_id, hyp_id), data)
        return
    dest_dir = RESULTS_DIR / run_id / hyp_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    with open(dest_dir / "corrections.json", "w") as f:
        json.dump(data, f, indent=2)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/vis-png/<run_id>/<cond_dir>/<hyp_id>")
def serve_vis_png(run_id: str, cond_dir: str, hyp_id: str):
    path = RESULTS_DIR / run_id / cond_dir / hyp_id / "vega_lite_baked.png"
    if not path.exists():
        return jsonify({"error": "PNG not found"}), 404
    return send_file(path, mimetype="image/png")


@app.route("/api/config")
def get_config():
    return jsonify({"read_only": READ_ONLY})


@app.route("/")
def index():
    return send_file(FRONTEND_DIR / "index.html")


@app.route("/api/runs")
def list_runs():
    if not RESULTS_DIR.exists():
        return jsonify([])
    runs = sorted(
        [d.name for d in RESULTS_DIR.iterdir() if d.is_dir() and d.name.startswith("run_")],
        reverse=True,
    )
    return jsonify(runs)


@app.route("/api/runs/<run_id>/hypotheses")
def list_hypotheses(run_id: str):
    path = RESULTS_DIR / run_id / "hypotheses.json"
    data = _read_json(path)
    if data is None:
        return jsonify({"error": "hypotheses.json not found"}), 404
    return jsonify(data)


@app.route("/api/runs/<run_id>/hypotheses/<hyp_id>")
def get_hypothesis(run_id: str, hyp_id: str):
    run_dir = RESULTS_DIR / run_id
    hyp_list = _read_json(run_dir / "hypotheses.json") or []
    hyp_meta = next((h for h in hyp_list if h.get("hypothesis_id") == hyp_id), {})

    c1_dir = run_dir / "ir" / hyp_id
    c2_dir = run_dir / "no_ir" / hyp_id
    cmp_dir = run_dir / "comparisons"

    result = {
        "hyp_id": hyp_id,
        "hypothesis_text": hyp_meta.get("hypothesis_text", ""),
        "metadata": hyp_meta,
        "ir": {
            "ir_text": _read_text(c1_dir / "ir.txt"),
            "ir_ast": _read_json(c1_dir / "ir_ast.json"),
            "si_nl": _read_json(c1_dir / "si_nl.json"),
            "si_ir": _read_json(c1_dir / "si_ir.json"),
            "si_vis": _read_json(c1_dir / "si_vis.json"),
            "vis_verdicts": _read_json(c1_dir / "vis_verdicts.json"),
            "python_code": _read_text(c1_dir / "visualization.py"),
            "comparison": _read_json(cmp_dir / f"{hyp_id}_c1.json"),
        },
        "no_ir": {
            "si_nl": _read_json(c2_dir / "si_nl.json"),
            "si_vis": _read_json(c2_dir / "si_vis.json"),
            "vis_verdicts": _read_json(c2_dir / "vis_verdicts.json"),
            "python_code": _read_text(c2_dir / "visualization.py"),
            "comparison": _read_json(cmp_dir / f"{hyp_id}_c2.json"),
        },
        "corrections": _load_corrections(run_id, hyp_id),
    }
    return jsonify(result)


@app.route("/api/runs/<run_id>/hypotheses/<hyp_id>/render/<int:condition>", methods=["POST"])
def render_visualization(run_id: str, hyp_id: str, condition: int):
    if condition not in (1, 2):
        return jsonify({"error": "condition must be 1 or 2"}), 400

    run_dir = RESULTS_DIR / run_id
    cond_dir = "ir" if condition == 1 else "no_ir"

    # Serve pre-baked spec if available — avoids dataset download on Heroku
    baked_path = run_dir / cond_dir / hyp_id / "vega_lite_baked.json"
    if baked_path.exists():
        return jsonify({"spec": _read_json(baked_path), "baked": True})

    # PNG fallback for visualizations that couldn't be sampled successfully
    png_path = run_dir / cond_dir / hyp_id / "vega_lite_baked.png"
    if png_path.exists():
        png_url = f"/vis-png/{run_id}/{cond_dir}/{hyp_id}"
        return jsonify({"png_url": png_url, "baked": True})

    code_path = run_dir / cond_dir / hyp_id / "visualization.py"
    if not code_path.exists():
        return jsonify({"error": f"visualization.py not found in {cond_dir}/"}), 404

    code = code_path.read_text()

    # Determine dataset from hypotheses.json
    hyp_list = _read_json(run_dir / "hypotheses.json") or []
    hyp_meta = next((h for h in hyp_list if h.get("hypothesis_id") == hyp_id), {})
    dataset_name = hyp_meta.get("data", "")

    try:
        df = _load_dataset(dataset_name)
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"dataset load failed ({type(exc).__name__}): {exc}"}), 422

    exec_globals: dict = {"df": df, "alt": alt, "pd": pd, "np": np, "__builtins__": __builtins__}
    for _attempt in range(2):
        try:
            exec(code, exec_globals)  # noqa: S102
            break
        except ModuleNotFoundError as exc:
            if _attempt == 0 and exc.name:
                print(f"Auto-installing missing module: {exc.name}", flush=True)
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "--quiet", exc.name]
                )
            else:
                traceback.print_exc()
                return jsonify({"error": f"exec failed (ModuleNotFoundError): {exc}"}), 500
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"error": f"exec failed ({type(exc).__name__}): {exc}"}), 500

    chart = exec_globals.get("chart")
    if chart is None:
        return jsonify({"error": "No 'chart' variable produced by visualization.py"}), 500

    try:
        alt.data_transformers.disable_max_rows()
        spec = json.loads(chart.to_json())
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"chart serialization failed ({type(exc).__name__}): {exc}"}), 500

    return jsonify({"spec": spec})


@app.route("/api/runs/<run_id>/hypotheses/<hyp_id>/corrections", methods=["GET"])
def get_corrections(run_id: str, hyp_id: str):
    return jsonify(_load_corrections(run_id, hyp_id))


@app.route("/api/runs/<run_id>/hypotheses/<hyp_id>/corrections", methods=["POST"])
def save_corrections(run_id: str, hyp_id: str):
    if READ_ONLY:
        return jsonify({"error": "read-only mode"}), 403
    data = request.get_json(force=True)
    _save_corrections(run_id, hyp_id, data)
    return jsonify({"ok": True})


@app.route("/api/runs/<run_id>/hypotheses/<hyp_id>/code/<int:condition>", methods=["POST"])
def save_code(run_id: str, hyp_id: str, condition: int):
    data = request.get_json(force=True)
    code = data.get("code", "")
    cond_dir = "ir" if condition == 1 else "no_ir"
    code_path = RESULTS_DIR / run_id / cond_dir / hyp_id / "visualization.py"
    code_path.write_text(code, encoding="utf-8")
    return jsonify({"ok": True})


# ── VIS verdict viewer (/verify) ───────────────────────────────────────────────
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))
from verify_api import make_blueprint  # noqa: E402

app.register_blueprint(make_blueprint(
    RESULTS_DIR, BASE_DIR, FRONTEND_DIR, read_only=READ_ONLY,
    s3_read=_s3_read_json if S3_BUCKET else None,
    s3_write=_s3_write_json if S3_BUCKET else None,
))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"Starting campsite review server at http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)