"""VIS verdict viewer: JSON API behind /verify (registered by app.py).

Reads only stored outputs: the per-artifact ``vis_verdicts.json`` written by
``extract.run`` (or by ``verify.run`` via the source run's ``verification/``), the
references (``si_nl.json``, ``si_ir.json``), the script, the chart specs and the
``additions.jsonl`` of the verification run that produced the verdicts. Nothing is
re-run.

Reviewer rulings go to ``<run>/<ir|no_ir>/<hyp>/vis_verdict_review.json`` (or the
same key on S3 when configured). The verifier's output is never modified. Each ruling
stores the machine verdict it was made against, so it is shown as stale when a later
verification run changes that cell.

Kept free of the campsite package and of the heavy imports in app.py (pandas, altair,
boto3) so it can be tested on its own.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from flask import Blueprint, jsonify, request, send_file

# verdict vocabulary (extract/verify/witness.py)
OUTCOMES = ("realized_asserted", "realized_recoverable", "computed_not_shown",
            "asserted_unsupported", "contradicted", "added", "unencoded", "abstain")
SLOT_OUTCOMES = ("specialized", "left_open", "abstain")
ACTIONS = ("confirm", "override", "clear")
COND_DIR = {1: "ir", 2: "no_ir"}
COND_NAME = {1: "vis_c1", 2: "vis_c2"}
REVIEW_FILE = "vis_verdict_review.json"
REVIEW_SCHEMA = 1
MAX_SPEC_BYTES = 25_000_000           # larger judged specs are not sent to the browser
_SAFE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_SNAPSHOT_KEYS = ("outcome", "reason", "witness_id", "where")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _safe(name: str) -> str:
    if not name or not _SAFE.match(name) or name.startswith("."):
        raise ApiError(400, f"invalid name: {name!r}")
    return name


def _read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RulingStore:
    """Local files, or S3 through the two callables app.py already has."""

    def __init__(self, results_dir: Path, s3_read: Optional[Callable] = None,
                 s3_write: Optional[Callable] = None):
        self.results_dir = results_dir
        self.s3_read, self.s3_write = s3_read, s3_write

    def _key(self, run: str, cond: int, hyp: str) -> str:
        return f"results/{run}/{COND_DIR[cond]}/{hyp}/{REVIEW_FILE}"

    def _path(self, run: str, cond: int, hyp: str) -> Path:
        return self.results_dir / run / COND_DIR[cond] / hyp / REVIEW_FILE

    def load(self, run: str, cond: int, hyp: str) -> dict:
        if self.s3_read is not None:
            data = self.s3_read(self._key(run, cond, hyp))
        else:
            data = _read_json(self._path(run, cond, hyp))
        return data or {"schema_version": REVIEW_SCHEMA, "rulings": {}}

    def save(self, run: str, cond: int, hyp: str, data: dict) -> None:
        if self.s3_write is not None:
            self.s3_write(self._key(run, cond, hyp), data)
            return
        p = self._path(run, cond, hyp)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class Viewer:
    def __init__(self, results_dir: Path, base_dir: Path, store: RulingStore):
        self.results_dir = Path(results_dir)
        self.base_dir = Path(base_dir)
        self.store = store
        self._jsonl_cache: dict = {}

    # ── locating things ────────────────────────────────────────────────────

    def run_dir(self, run: str) -> Path:
        d = self.results_dir / _safe(run)
        if not d.is_dir():
            raise ApiError(404, f"run not found: {run}")
        return d

    def art_dir(self, run: str, cond: int, hyp: str) -> Path:
        if cond not in COND_DIR:
            raise ApiError(400, "condition must be 1 or 2")
        return self.run_dir(run) / COND_DIR[cond] / _safe(hyp)

    def hypotheses(self, run: str) -> list:
        return _read_json(self.run_dir(run) / "hypotheses.json") or []

    def split_of(self) -> dict:
        p = self.base_dir / "campsite" / "campsite_lib" / "extract" / "gt_split.json"
        d = _read_json(p) or {}
        return {h: s for s in ("dev", "test") for h in d.get(s, [])}

    def verification_dirs(self, run: str) -> list[Path]:
        """``verification/`` folders whose outputs may belong to this run's verdicts: the
        run's own, then the source run's (derived runs written by extract.run)."""
        rd = self.run_dir(run)
        roots = [rd]
        src = (_read_json(rd / "extraction.json") or {}).get("source_run")
        if src:
            sp = (self.base_dir / src).resolve()
            if sp.is_dir() and sp != rd.resolve():
                roots.append(sp)
        out = []
        for root in roots:
            v = root / "verification"
            if v.is_dir():
                out.append(v)
                out.extend(sorted(p for p in v.iterdir() if p.is_dir() and p.name.startswith("test_")))
        return out

    def _jsonl(self, path: Path) -> list:
        key = (str(path), path.stat().st_mtime if path.exists() else None)
        if key not in self._jsonl_cache:
            self._jsonl_cache = {k: v for k, v in self._jsonl_cache.items() if k[0] != str(path)}
            self._jsonl_cache[key] = _read_jsonl(path)
        return self._jsonl_cache[key]

    def additions(self, run: str, cond: int, hyp: str, record: Optional[dict]) -> dict:
        """Per reference source: the additions row, where it came from, and whether that
        verification run produced exactly the verdicts shown (else the row may describe a
        different run and is flagged)."""
        cname = COND_NAME[cond]
        sources = list(((record or {}).get("references") or {}).keys())
        out = {}
        for src in sources:
            shown = (record["references"][src].get("fields") or {})
            want = {f: tuple(r.get(k) for k in ("outcome", "reason", "witness_id")) for f, r in shown.items()}
            for vdir in self.verification_dirs(run):
                rows = [a for a in self._jsonl(vdir / "additions.jsonl")
                        if a.get("hyp") == hyp and a.get("cond") == cname and a.get("ref_source") == src]
                if not rows:
                    continue
                have = {r["field"]: (r.get("outcome"), r.get("reason"), r.get("witness_id"))
                        for r in self._jsonl(vdir / "verdicts.jsonl")
                        if r.get("hyp") == hyp and r.get("cond") == cname and r.get("ref_source") == src}
                out[src] = {**rows[0], "from": str(vdir.relative_to(self.base_dir)),
                            "matches_verdicts": have == want}
                break
        return out

    # ── chart ──────────────────────────────────────────────────────────────

    def chart_info(self, art: Path, record: Optional[dict]) -> dict:
        hashes = ((record or {}).get("facts") or {}).get("hashes") or {}
        judged = hashes.get("spec_file")
        files = {}
        for n in ("vega_lite.json", "vega_lite_baked.json"):
            p = art / n
            if p.exists():
                files[n] = p.stat().st_size
        return {"judged_file": judged, "judged_sha": hashes.get("spec"), "files": files,
                "judged_displayable": bool(judged and judged in files and files[judged] <= MAX_SPEC_BYTES),
                "max_bytes": MAX_SPEC_BYTES}

    def spec(self, run: str, cond: int, hyp: str, which: str) -> dict:
        art = self.art_dir(run, cond, hyp)
        record = _read_json(art / "vis_verdicts.json")
        info = self.chart_info(art, record)
        if which == "judged":
            name = info["judged_file"]
            if not name or name not in info["files"]:
                raise ApiError(404, "the judged spec is not in this run")
            if info["files"][name] > MAX_SPEC_BYTES:
                raise ApiError(413, f"{name} is {info['files'][name] / 1e6:.0f} MB, too large to display")
        elif which == "baked":
            name = "vega_lite_baked.json"
            if name not in info["files"]:
                raise ApiError(404, "no baked spec")
        else:
            raise ApiError(400, "which must be judged or baked")
        path = art / name
        sha = _sha256(path)
        return {"file": name, "spec": _read_json(path), "sha256": sha,
                "is_judged": bool(info["judged_sha"]) and sha == info["judged_sha"]}

    # ── rulings ────────────────────────────────────────────────────────────

    @staticmethod
    def _snapshot(record: Optional[dict], src: str, field: str) -> Optional[dict]:
        refs = (record or {}).get("references") or {}
        row = ((refs.get(src) or {}).get("fields") or {}).get(field)
        if row is None:
            return None
        snap = {k: row.get(k) for k in _SNAPSHOT_KEYS}
        snap["verifier_version"] = (record or {}).get("verifier_version")
        return snap

    def annotated_rulings(self, run: str, cond: int, hyp: str, record: Optional[dict]) -> dict:
        data = self.store.load(run, cond, hyp)
        out = {}
        for key, r in (data.get("rulings") or {}).items():
            cur = self._snapshot(record, r.get("ref_source"), r.get("field"))
            out[key] = {**r, "stale": cur != r.get("machine"), "current_machine": cur}
        return out

    def set_ruling(self, run: str, cond: int, hyp: str, body: dict) -> dict:
        art = self.art_dir(run, cond, hyp)
        record = _read_json(art / "vis_verdicts.json")
        src, field = body.get("ref_source"), body.get("field")
        action = body.get("action")
        if action not in ACTIONS:
            raise ApiError(400, f"action must be one of {ACTIONS}")
        snap = self._snapshot(record, src, field)
        if snap is None:
            raise ApiError(404, f"no verdict for {src} / {field}")
        key = f"{src}|{field}"
        data = self.store.load(run, cond, hyp)
        rulings = data.setdefault("rulings", {})
        if action == "clear":
            rulings.pop(key, None)
        else:
            note = (body.get("note") or "").strip()
            outcome, reason = snap["outcome"], snap["reason"]
            if action == "override":
                reason = (body.get("reason") or "").strip() or None
                outcome = body.get("outcome")
                allowed = SLOT_OUTCOMES if field.startswith("slot:") else OUTCOMES
                if outcome not in allowed:
                    raise ApiError(400, f"outcome must be one of {allowed}")
                if not note:
                    raise ApiError(400, "an override needs a note")
            rulings[key] = {"ref_source": src, "field": field, "action": action, "outcome": outcome,
                            "reason": reason, "note": note, "machine": snap,
                            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        data["schema_version"] = REVIEW_SCHEMA
        self.store.save(run, cond, hyp, data)
        return self.annotated_rulings(run, cond, hyp, record)

    # ── views ──────────────────────────────────────────────────────────────

    def runs(self) -> list:
        """Runs with at least one stored verdict record, newest name first."""
        if not self.results_dir.is_dir():
            return []
        return sorted((d.name for d in self.results_dir.iterdir()
                       if d.is_dir() and d.name.startswith("run_")
                       and next(d.glob("*/H*/vis_verdicts.json"), None) is not None), reverse=True)

    def index(self, run: str) -> list:
        split = self.split_of()
        out = []
        for h in self.hypotheses(run):
            hyp = h.get("hypothesis_id")
            conds = {}
            for cond in (1, 2):
                art = self.art_dir(run, cond, hyp)
                record = _read_json(art / "vis_verdicts.json")
                if record is None:
                    continue
                rulings = self.annotated_rulings(run, cond, hyp, record)
                # effective outcome: a current (non-stale) override replaces the machine verdict
                counts, human, machine = {}, {}, {}
                for src, ref in (record.get("references") or {}).items():
                    for fid, row in (ref.get("fields") or {}).items():
                        o = row["outcome"]
                        machine[o] = machine.get(o, 0) + 1
                        r = rulings.get(f"{src}|{fid}")
                        if r and r["action"] == "override" and not r["stale"]:
                            o = r["outcome"]
                            human[o] = human.get(o, 0) + 1
                        counts[o] = counts.get(o, 0) + 1
                conds[COND_NAME[cond]] = {
                    "status": record.get("status"), "counts": counts, "human": human, "machine_counts": machine,
                    "rulings": len(rulings),
                    "overrides": sum(r["action"] == "override" for r in rulings.values()),
                    "stale": sum(r["stale"] for r in rulings.values())}
            out.append({"hyp": hyp, "text": h.get("hypothesis_text", ""), "dataset": h.get("data"),
                        "split": split.get(hyp), "conds": conds})
        return out

    def artifact(self, run: str, cond: int, hyp: str) -> dict:
        art = self.art_dir(run, cond, hyp)
        meta = next((h for h in self.hypotheses(run) if h.get("hypothesis_id") == hyp), None)
        if meta is None:
            raise ApiError(404, f"hypothesis not found: {hyp}")
        record = _read_json(art / "vis_verdicts.json")
        refs = {"nl": (_read_json(art / "si_nl.json") or {}).get("fields")}
        if cond == 1:
            refs["ir"] = (_read_json(art / "si_ir.json") or {}).get("fields")
        code = art / "visualization.py"
        ir = self.art_dir(run, 1, hyp) / "ir.txt"
        return {"run": run, "hyp": hyp, "cond": cond, "cond_name": COND_NAME[cond],
                "text": meta.get("hypothesis_text", ""), "dataset": meta.get("data"),
                "split": self.split_of().get(hyp),
                "record": record, "references": refs,
                "ir_text": ir.read_text(encoding="utf-8") if ir.exists() else None,
                "code": code.read_text(encoding="utf-8") if code.exists() else None,
                "additions": self.additions(run, cond, hyp, record),
                "rulings": self.annotated_rulings(run, cond, hyp, record),
                "chart": self.chart_info(art, record),
                "outcomes": {"field": OUTCOMES, "slot": SLOT_OUTCOMES}}


def make_blueprint(results_dir: Path, base_dir: Path, frontend_dir: Path, read_only: bool = False,
                   s3_read: Optional[Callable] = None, s3_write: Optional[Callable] = None) -> Blueprint:
    viewer = Viewer(results_dir, base_dir, RulingStore(results_dir, s3_read, s3_write))
    bp = Blueprint("verify", __name__)

    @bp.errorhandler(ApiError)
    def _api_error(e: ApiError):
        return jsonify({"error": str(e)}), e.status

    @bp.route("/verify")
    def page():
        return send_file(Path(frontend_dir) / "verify.html")

    @bp.route("/api/verify/runs")
    def runs():
        return jsonify(viewer.runs())

    @bp.route("/api/verify/<run>/index")
    def index(run):
        return jsonify(viewer.index(run))

    @bp.route("/api/verify/<run>/<hyp>/<int:cond>")
    def artifact(run, hyp, cond):
        return jsonify(viewer.artifact(run, cond, hyp))

    @bp.route("/api/verify/<run>/<hyp>/<int:cond>/spec")
    def spec(run, hyp, cond):
        return jsonify(viewer.spec(run, cond, hyp, request.args.get("which", "judged")))

    @bp.route("/api/verify/<run>/<hyp>/<int:cond>/rulings", methods=["POST"])
    def rulings(run, hyp, cond):
        if read_only:
            raise ApiError(403, "read-only mode")
        return jsonify(viewer.set_ruling(run, cond, hyp, request.get_json(force=True) or {}))

    bp.viewer = viewer
    return bp
