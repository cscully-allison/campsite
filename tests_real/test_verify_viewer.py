"""VIS verdict viewer API (frontend/verify_api.py) on a synthetic run."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
flask = pytest.importorskip("flask")
import verify_api  # noqa: E402

RUN, SRC = "run_x_v2_verified", "run_x"


def _w(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return path


def _record(spec_sha: str, outcome="realized_asserted", witness="w1"):
    return {
        "verifier_version": "verify-v3", "status": "verified", "source_locations": {},
        "references": {"nl": {
            "reference_available": True,
            "fields": {
                "qty.root": {"field": "qty.root", "outcome": outcome, "reason": None, "witness_id": witness, "detail": "MEDIAN"},
                "comparator": {"field": "comparator", "outcome": "abstain", "reason": "orientation_unknown", "witness_id": None, "detail": None},
                "slot:qty.model[0].params.alternative": {"field": "slot:qty.model[0].params.alternative", "outcome": "left_open",
                                                         "reason": None, "witness_id": None, "detail": None},
            },
            "display": {},
            "witnesses": {witness: {"witness_id": witness, "kind": "value_match", "data": {"elements": ["unit:$.layer[0]"]}}},
        }},
        "facts": {"reproducibility": "reproducible", "render_failed": False,
                  "hashes": {"spec": spec_sha, "spec_file": "vega_lite.json", "script": "s", "dataset": "d", "dataset_rows": 3}},
    }


@pytest.fixture
def env(tmp_path):
    base = tmp_path
    results = base / "results"
    run = results / RUN
    _w(run / "hypotheses.json", [{"hypothesis_id": "H01", "hypothesis_text": "median x differs", "data": "Aurora"}])
    _w(run / "extraction.json", {"source_run": f"results/{SRC}"})
    art = run / "ir" / "H01"
    spec = _w(art / "vega_lite.json", {"layer": [{"mark": "bar"}]})
    _w(art / "vega_lite_baked.json", {"layer": [{"mark": "bar"}], "title": "sampled"})
    sha = hashlib.sha256(spec.read_bytes()).hexdigest()
    _w(art / "vis_verdicts.json", _record(sha))
    _w(art / "si_nl.json", {"fields": {"qty.root": "MEDIAN(x)", "qty.model": [{"family": "t", "params": {"alternative": "ᚦ"}}]}})
    _w(art / "si_ir.json", {"fields": {"qty.root": "MEDIAN(x)"}})
    _w(art / "visualization.py", "chart = 1\n")
    _w(art / "ir.txt", "MEDIAN(x)")
    # the source run's verification outputs (dev folder), consistent with the record
    ver = results / SRC / "verification"
    rows = [{"hyp": "H01", "cond": "vis_c1", "ref_source": "nl", "field": f, "outcome": r["outcome"],
             "reason": r["reason"], "witness_id": r["witness_id"]}
            for f, r in _record(sha)["references"]["nl"]["fields"].items()]
    _w(ver / "verdicts.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
    _w(ver / "additions.jsonl", json.dumps({"hyp": "H01", "cond": "vis_c1", "ref_source": "nl", "added": [
        {"class": "added_uncertainty", "element": "unit:$.layer[1]", "type": "unit"}], "linked": 1, "total": 2,
        "complete": True}) + "\n")
    app = flask.Flask(__name__)
    app.register_blueprint(verify_api.make_blueprint(results, base, base))
    return {"client": app.test_client(), "run": run, "art": art, "sha": sha, "base": base, "results": results}


def test_runs_and_index(env):
    c = env["client"]
    assert c.get("/api/verify/runs").get_json() == [RUN]
    idx = c.get(f"/api/verify/{RUN}/index").get_json()
    assert idx[0]["hyp"] == "H01"
    assert idx[0]["conds"]["vis_c1"]["counts"] == {"realized_asserted": 1, "abstain": 1, "left_open": 1}
    assert "vis_c2" not in idx[0]["conds"]                     # no record for c2


def test_artifact_payload(env):
    d = env["client"].get(f"/api/verify/{RUN}/H01/1").get_json()
    assert d["references"]["nl"]["qty.root"] == "MEDIAN(x)" and d["references"]["ir"]["qty.root"] == "MEDIAN(x)"
    assert d["code"] == "chart = 1\n" and d["ir_text"] == "MEDIAN(x)"
    assert d["chart"]["judged_file"] == "vega_lite.json" and d["chart"]["judged_displayable"]
    add = d["additions"]["nl"]
    assert add["matches_verdicts"] and add["from"] == f"results/{SRC}/verification"
    assert add["added"][0]["class"] == "added_uncertainty"


def test_additions_flagged_when_verdicts_differ(env):
    rec = json.loads((env["art"] / "vis_verdicts.json").read_text())
    rec["references"]["nl"]["fields"]["qty.root"]["outcome"] = "contradicted"
    _w(env["art"] / "vis_verdicts.json", rec)
    d = env["client"].get(f"/api/verify/{RUN}/H01/1").get_json()
    assert d["additions"]["nl"]["matches_verdicts"] is False


def test_spec_judged_and_baked(env, monkeypatch):
    c = env["client"]
    j = c.get(f"/api/verify/{RUN}/H01/1/spec?which=judged").get_json()
    assert j["file"] == "vega_lite.json" and j["is_judged"] and j["sha256"] == env["sha"]
    b = c.get(f"/api/verify/{RUN}/H01/1/spec?which=baked").get_json()
    assert b["file"] == "vega_lite_baked.json" and not b["is_judged"]
    monkeypatch.setattr(verify_api, "MAX_SPEC_BYTES", 5)
    r = c.get(f"/api/verify/{RUN}/H01/1/spec?which=judged")
    assert r.status_code == 413
    # a judged file edited after verification no longer matches its hash
    monkeypatch.setattr(verify_api, "MAX_SPEC_BYTES", 25_000_000)
    _w(env["art"] / "vega_lite.json", {"layer": []})
    assert c.get(f"/api/verify/{RUN}/H01/1/spec?which=judged").get_json()["is_judged"] is False


def test_rulings_roundtrip_and_validation(env):
    c, url = env["client"], f"/api/verify/{RUN}/H01/1/rulings"
    r = c.post(url, json={"ref_source": "nl", "field": "qty.root", "action": "confirm"}).get_json()
    assert r["nl|qty.root"]["action"] == "confirm" and r["nl|qty.root"]["outcome"] == "realized_asserted"
    assert r["nl|qty.root"]["machine"]["witness_id"] == "w1" and not r["nl|qty.root"]["stale"]
    # override needs a note and an outcome from the right vocabulary
    assert c.post(url, json={"ref_source": "nl", "field": "qty.root", "action": "override",
                             "outcome": "contradicted"}).status_code == 400
    assert c.post(url, json={"ref_source": "nl", "field": "qty.root", "action": "override",
                             "outcome": "left_open", "note": "x"}).status_code == 400
    assert c.post(url, json={"ref_source": "nl", "field": "slot:qty.model[0].params.alternative", "action": "override",
                             "outcome": "contradicted", "note": "x"}).status_code == 400
    r = c.post(url, json={"ref_source": "nl", "field": "comparator", "action": "override",
                          "outcome": "contradicted", "reason": "", "note": "title says p<0.01"}).get_json()
    assert r["nl|comparator"]["outcome"] == "contradicted" and r["nl|comparator"]["machine"]["outcome"] == "abstain"
    r = c.post(url, json={"ref_source": "nl", "field": "qty.root", "action": "override", "outcome": "added",
                          "note": "the chart adds a CI the reference marks absent"}).get_json()
    assert r["nl|qty.root"]["outcome"] == "added"
    c.post(url, json={"ref_source": "nl", "field": "qty.root", "action": "confirm"})
    assert c.post(url, json={"ref_source": "nl", "field": "nope", "action": "confirm"}).status_code == 404
    assert c.post(url, json={"ref_source": "nl", "field": "qty.root", "action": "bless"}).status_code == 400
    # stored next to the artifact; the verifier's record is untouched
    stored = json.loads((env["art"] / verify_api.REVIEW_FILE).read_text())
    assert set(stored["rulings"]) == {"nl|qty.root", "nl|comparator"}
    assert "rulings" not in json.loads((env["art"] / "vis_verdicts.json").read_text())
    r = c.post(url, json={"ref_source": "nl", "field": "comparator", "action": "clear"}).get_json()
    assert set(r) == {"nl|qty.root"}
    idx = c.get(f"/api/verify/{RUN}/index").get_json()
    assert idx[0]["conds"]["vis_c1"]["rulings"] == 1


def test_ruling_goes_stale_when_verdict_changes(env):
    c = env["client"]
    c.post(f"/api/verify/{RUN}/H01/1/rulings", json={"ref_source": "nl", "field": "qty.root", "action": "confirm"})
    _w(env["art"] / "vis_verdicts.json", _record(env["sha"], witness="w2"))
    d = c.get(f"/api/verify/{RUN}/H01/1").get_json()
    r = d["rulings"]["nl|qty.root"]
    assert r["stale"] and r["current_machine"]["witness_id"] == "w2" and r["machine"]["witness_id"] == "w1"
    assert c.get(f"/api/verify/{RUN}/index").get_json()[0]["conds"]["vis_c1"]["stale"] == 1


def test_read_only_and_bad_names(env):
    app = flask.Flask(__name__)
    app.register_blueprint(verify_api.make_blueprint(env["results"], env["base"], env["base"], read_only=True))
    c = app.test_client()
    assert c.post(f"/api/verify/{RUN}/H01/1/rulings", json={"ref_source": "nl", "field": "qty.root",
                                                            "action": "confirm"}).status_code == 403
    assert c.get("/api/verify/.hidden/index").status_code == 400
    assert c.get(f"/api/verify/{RUN}/H01/3").status_code == 400
    assert c.get("/api/verify/run_missing/index").status_code == 404


def test_s3_store_used_when_configured(env):
    store = {}
    app = flask.Flask(__name__)
    app.register_blueprint(verify_api.make_blueprint(env["results"], env["base"], env["base"],
                                                     s3_read=store.get, s3_write=store.__setitem__))
    c = app.test_client()
    c.post(f"/api/verify/{RUN}/H01/1/rulings", json={"ref_source": "nl", "field": "qty.root", "action": "confirm"})
    assert list(store) == [f"results/{RUN}/ir/H01/{verify_api.REVIEW_FILE}"]
    assert not (env["art"] / verify_api.REVIEW_FILE).exists()


def test_index_counts_human_overrides(env):
    c, url = env["client"], f"/api/verify/{RUN}/H01/1/rulings"
    c.post(url, json={"ref_source": "nl", "field": "comparator", "action": "override", "outcome": "contradicted",
                      "note": "title states the opposite direction"})
    c.post(url, json={"ref_source": "nl", "field": "qty.root", "action": "confirm"})
    cc = c.get(f"/api/verify/{RUN}/index").get_json()[0]["conds"]["vis_c1"]
    assert cc["counts"] == {"realized_asserted": 1, "contradicted": 1, "left_open": 1}     # effective
    assert cc["human"] == {"contradicted": 1}                                             # confirm is not an override
    assert cc["machine_counts"] == {"realized_asserted": 1, "abstain": 1, "left_open": 1}
    # a stale override no longer replaces the machine verdict
    rec = json.loads((env["art"] / "vis_verdicts.json").read_text())
    rec["references"]["nl"]["fields"]["comparator"]["reason"] = "no_match"
    _w(env["art"] / "vis_verdicts.json", rec)
    cc = c.get(f"/api/verify/{RUN}/index").get_json()[0]["conds"]["vis_c1"]
    assert cc["human"] == {} and cc["counts"]["abstain"] == 1 and cc["stale"] == 1
