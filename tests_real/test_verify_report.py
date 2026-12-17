"""Phase 6: report tables derived from verdict rows (synthetic rows; no datasets)."""

import json

import pytest

pytest.importorskip("polars")


def _row(hyp, cond, src, field, outcome, reason=None, where=None, witness=None):
    r = {"run": "r", "hyp": hyp, "cond": cond, "ref_source": src, "field": field, "outcome": outcome,
         "reason": reason, "detail": None, "witness_id": witness, "verifier_version": "v"}
    if where:
        r["where"] = where
    return r


ROWS = [
    _row("H1", "vis_c1", "nl", "qty.root", "realized_asserted", witness="w1"),
    _row("H1", "vis_c1", "ir", "qty.root", "realized_asserted", witness="w1"),
    _row("H1", "vis_c1", "nl", "conditions", "contradicted", witness="w2"),
    _row("H1", "vis_c1", "ir", "conditions", "realized_asserted", witness="w3"),
    _row("H1", "vis_c1", "nl", "comparator", "abstain", reason="orientation_unknown"),
    _row("H1", "vis_c1", "ir", "comparator", "abstain", reason="orientation_unknown"),
    _row("H1", "vis_c1", "nl", "slot:ref.value", "specialized", where="chart", witness="w4"),
    _row("H1", "vis_c1", "ir", "slot:ref.value", "specialized", where="chart", witness="w4"),
    _row("H1", "vis_c2", "nl", "qty.root", "unencoded", witness="w5"),
    _row("H1", "vis_c2", "nl", "conditions", "abstain", reason="unexecuted_conditions"),
    _row("H1", "vis_c2", "nl", "slot:ref.value", "specialized", where="code_only", witness="w6"),
    _row("H2", "vis_c1", "nl", "qty.root", "contradicted", witness="w7"),
    _row("H2", "vis_c1", "ir", "qty.root", "contradicted", witness="w7"),
]
NLIR = [{"hyp": "H1", "field": "qty.root", "nl_ir": "match"}, {"hyp": "H1", "field": "conditions", "nl_ir": "differ"},
        {"hyp": "H1", "field": "comparator", "nl_ir": "match"}, {"hyp": "H1", "field": "ref.value", "nl_ir": "match",
                                                                  "thorn": "open_in_both"},
        {"hyp": "H2", "field": "qty.root", "nl_ir": "match"}]


def test_verdict_table_shape_and_empty_fields():
    from campsite.campsite_lib.extract.verify.report import verdict_table
    t = {(a["hyp"], a["cond"], a["ref_source"]): a for a in verdict_table(ROWS)}
    assert len(t) == 5
    a = t[("H1", "vis_c1", "nl")]
    assert a["qty.root"] == {"outcome": "realized_asserted", "reason": None, "witness": "w1"}
    assert a["comparator"]["reason"] == "orientation_unknown"
    assert "qty.model" not in a                                       # no verdict row: left empty, not filled
    assert a["slots"] == [{"slot": "ref.value", "outcome": "specialized", "where": "chart", "reason": None,
                           "witness": "w4"}]


def test_bounds_use_decided_cells():
    from campsite.campsite_lib.extract.verify.report import bounds
    b = bounds(ROWS)["vis_c1/nl/*"]
    assert (b["cells"], b["abstain"], b["decided"]) == (4, 1, 3)       # slot rows are not cells
    assert b["realized_lower_bound"] == round(1 / 3, 3) and b["contradicted_lower_bound"] == round(2 / 3, 3)
    assert bounds(ROWS)["vis_c2/nl/conditions"]["realized_lower_bound"] is None   # nothing decided
    # v6: an open slot is part of its field's verdict; the composed field row is a decided cell
    composed = ROWS + [_row("H3", "vis_c1", "nl", "ref.value", "added", where="chart", witness="w8"),
                       _row("H3", "vis_c1", "nl", "slot:ref.value", "specialized", where="chart", witness="w9")]
    b = bounds(composed)["vis_c1/nl/ref.value"]
    assert "open_slot" not in b and (b["cells"], b["decided"], b["added_chart"]) == (1, 1, 1)


def test_profiles_commitments_coverage():
    from campsite.campsite_lib.extract.verify.report import commitments, coverage, profiles
    p = profiles(ROWS)
    assert p["qty.root"]["vis_c1"]["counts"] == {"realized_asserted": 1, "contradicted": 1}
    assert p["qty.root"]["vis_c2"]["counts"] == {"unencoded": 1}
    assert "ir" not in json.dumps(p)                                   # NL reference only
    c = commitments(ROWS)
    assert c["vis_c1/nl"]["specialized_chart"] == 1 and c["vis_c2/nl"]["specialized_code_only"] == 1
    cov = coverage(ROWS)
    assert cov["vis_c2/nl"]["conditions"]["abstain_reasons"] == {"unexecuted_conditions": 1}
    assert cov["vis_c1/nl"]["slot:ref.value"]["outcomes"] == {"specialized:chart": 1}


def test_drift_attribution():
    from campsite.campsite_lib.extract.verify.report import drift
    d = {(r["hyp"], r["field"]): r["attribution"] for r in drift(ROWS, NLIR)}
    assert d[("H1", "qty.root")] == "preserved_end_to_end"
    assert d[("H2", "qty.root")] == "drift_at_ir_vis"
    assert d[("H1", "conditions")] == "drift_at_nl_ir_carried_by_vis"
    assert d[("H1", "comparator")] == "other:match/abstain/abstain"            # not forced into a table row
    assert all(h != "vis_c2" for h, _ in d)


def test_drift_table_rows():
    from campsite.campsite_lib.extract.verify.report import drift
    rows = [_row("H3", "vis_c1", "ir", "qty.root", "realized_recoverable"), _row("H3", "vis_c1", "nl", "qty.root", "contradicted"),
            _row("H4", "vis_c1", "ir", "qty.root", "contradicted"), _row("H4", "vis_c1", "nl", "qty.root", "realized_asserted")]
    nlir = [{"hyp": "H3", "field": "qty.root", "nl_ir": "differ"}, {"hyp": "H4", "field": "qty.root", "nl_ir": "differ"}]
    d = {r["hyp"]: r["attribution"] for r in drift(rows, nlir)}
    assert d == {"H3": "drift_at_nl_ir_carried_by_vis", "H4": "vis_recovered_nl_inspect"}


def test_specialization_stages():
    from campsite.campsite_lib.extract.verify.report import specialization_stages
    s = specialization_stages(ROWS, NLIR)
    assert s == {"vis_c1": {"ir_vis:chart": 1}, "vis_c2": {"nl_vis:code_only": 1}}
    nlir = [dict(r, thorn="specialized_at_nl_ir") if r["field"] == "ref.value" else r for r in NLIR]
    assert specialization_stages(ROWS, nlir)["vis_c1"] == {"nl_ir": 1}


def test_build_writes_outputs(tmp_path):
    from campsite.campsite_lib.extract.verify.report import build
    out = tmp_path / "verification"
    out.mkdir()
    (out / "verdicts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    (out / "nl_ir.jsonl").write_text("".join(json.dumps(r) + "\n" for r in NLIR))
    rep = build(tmp_path, with_nl_ir=False, log=lambda *_: None)
    for f in ("verdict_table.csv", "verdict_table.json", "drift.jsonl", "report.json", "report.md"):
        assert (out / f).exists(), f
    assert rep["drift"]["preserved_end_to_end"] == 1
    header = (out / "verdict_table.csv").read_text().splitlines()[0].split(",")
    assert header[:4] == ["hyp", "cond", "ref_source", "comparator"] and header[-1] == "slots"
    assert "## Drift attribution (c1)" in (out / "report.md").read_text()


def test_added_is_its_own_drift_class():
    from campsite.campsite_lib.extract.verify.report import bounds, drift, profiles, render_md
    rows = [_row("H5", "vis_c1", "nl", "qty.uncertainty.form", "added", where="chart", witness="a1"),
            _row("H5", "vis_c1", "ir", "qty.uncertainty.form", "added", where="chart", witness="a1"),
            _row("H5", "vis_c1", "nl", "qty.model", "added", where="code_only", witness="a2"),
            _row("H5", "vis_c1", "ir", "qty.model", "realized_asserted", witness="a3"),
            _row("H5", "vis_c1", "nl", "qty.root", "realized_asserted", witness="a4"),
            _row("H5", "vis_c1", "nl", "qty.uncertainty.value", "abstain", reason="reference_not_applicable")]
    b = bounds(rows)["vis_c1/nl/*"]
    assert (b["decided"], b["added"], b["added_chart"], b["added_code_only"]) == (3, 2, 1, 1)
    assert b["added_lower_bound"] == round(1 / 3, 3) and b["contradicted"] == 0     # chart additions only
    assert b["not_applicable"] == 1
    assert profiles(rows)["qty.model"]["vis_c1"]["counts"] == {"added": 1}
    nlir = [{"hyp": "H5", "field": "qty.uncertainty.form", "nl_ir": "match"},
            {"hyp": "H5", "field": "qty.model", "nl_ir": "differ"}]
    d = {r["field"]: r["attribution"] for r in drift(rows, nlir)}
    assert d == {"qty.uncertainty.form": "added_at_ir_vis", "qty.model": "added_at_nl_ir_carried_by_vis",
                 "qty.root": "other:none/none/realized", "qty.uncertainty.value": "other:none/none/not_applicable"}
    md = render_md({"run": "r", "verifier_version": "v", "report_version": "r", "hypotheses": ["H5"],
                    "bounds": bounds(rows), "profiles": profiles(rows), "drift": {}, "commitments": {},
                    "specialization_stages": {}, "additions": {}, "coverage": {},
                    "nl_ir": {"by_field": {}, "root_extensional": {}, "thorn_diff": {}}})
    assert "added (chart)" in md and "added ≥" in md
