"""Phase 5: verification on the default paths (check_artifacts, comparison rows) and the
opt-in LLM compatibility tier (stubbed LLM, no API calls)."""

import json

import pytest

pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
pytest.importorskip("altair")

from campsite.campsite_lib.extract.check import check_artifacts  # noqa: E402
from campsite.campsite_lib.extract.verify import compat  # noqa: E402
from campsite.campsite_lib.extract.verify.pipeline import (  # noqa: E402
    NOT_CHECKED,
    field_displays,
    vis_comparisons,
    vis_record,
)
from campsite.campsite_lib.extract.verify.reference import _build  # noqa: E402
from campsite.campsite_lib.extract.verify.witness import FieldVerdict, Witness, abstain  # noqa: E402

CODE = '''sub = df[df["queue"].isin(["a", "b", "c"])]
med = sub.groupby("queue", as_index=False)["wait"].median()
chart = alt.Chart(med).mark_bar().encode(x="queue:N", y="wait:Q").properties(title="Median wait by queue")
'''
NL = {"qty.root": "MEDIAN(wait)", "comparator": "!=", "ref.value": "ᚦ", "qty.model": [],
      "qty.uncertainty.type": "none", "qty.uncertainty.form": "NA",
      "conditions": [{"attr": "queue", "role": "filter", "values": "{a, b, c}"},
                     {"attr": "queue", "role": "partition-key", "values": "each"}]}
IR = "MEDIAN(wait) != 0 ACROSS EACH(queue)"          # drops the filter the chart applies


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(1)
    return pd.DataFrame({"queue": np.array(list("abcd"))[np.arange(800) % 4], "wait": rng.gamma(2, 30, 800).round(2)})


def test_check_artifacts_verifies_by_default(df):
    r = check_artifacts(nl_fields=NL, ir_text=IR, code=CODE, df=df)
    assert r["vis"]["fields"]["qty.root"] == "realized_asserted"
    assert set(r["vis"]["verdicts"]) == {"nl", "ir"}
    # the IR has no filter; the chart filters: contradicted against the IR only
    got = {(f["invariantID"], f["violationType"]) for f in r["failures"]}
    assert ("conditions", "ir_vis_mismatch") in got
    assert ("conditions", "nl_vis_mismatch") not in got
    assert all(f["violationType"] != "missing_in_vis" for f in r["failures"])
    assert {"qty.type", "ref.type", "event.partition"} <= set(r["vis"]["fields"])      # v7: checked too


def test_type_fields_raise_violations():
    verdicts = [_v("qty.type", "contradicted"), _v("ref.type", "added"), _v("event.partition", "realized_asserted")]
    verdicts[1] = FieldVerdict("ref.type", "added", Witness("search", {"where": "chart", "elements": ["unit:$.layer[1]"]}))
    comps = {c.field_id: c for c in vis_comparisons({}, None, None, {"nl": (None, verdicts)})}
    assert [v.violation_type.value for v in comps["qty.type"].violations] == ["nl_vis_mismatch"]
    assert [v.violation_type.value for v in comps["ref.type"].violations] == ["nl_vis_added"]
    assert comps["event.partition"].nl_vis_pass is True


def test_check_artifacts_legacy_flag(df):
    r = check_artifacts(nl_fields=NL, ir_text=IR, code=CODE, df=df, legacy_vis=True)
    assert "verdicts" not in r["vis"] and "event.partition" in r["vis"]["fields"]   # SI-shaped bundle


def test_check_artifacts_without_code_is_nl_ir_only(df):
    r = check_artifacts(nl_fields=NL, ir_text=IR)
    assert r["vis"] is None
    assert all(c.vis_value is None for c in r["comparisons"])
    assert any(f["violationType"] == "nl_ir_mismatch" for f in r["failures"])


def _v(field, outcome, reason=""):
    if outcome == "abstain":
        return abstain(field, reason or "no_match")
    return FieldVerdict(field, outcome, Witness("claim", {"x": field, "elements": ["call:ttest@L7"]}))


def test_vis_comparisons_rows_and_violations():
    verdicts = [_v("qty.root", "realized_asserted"), _v("qty.model", "contradicted"),
                _v("conditions", "abstain", "chart_finer_partition")]
    comps = {c.field_id: c for c in vis_comparisons({"qty.root": "MEDIAN(x)"}, None, None, {"nl": (None, verdicts)})}
    assert comps["qty.root"].nl_vis_pass is True and comps["qty.root"].vis_value == "realized_asserted"
    assert comps["qty.model"].nl_vis_pass is False
    assert [v.violation_type.value for v in comps["qty.model"].violations] == ["nl_vis_mismatch"]
    assert comps["conditions"].nl_vis_pass is None and not comps["conditions"].violations
    assert comps["qty.type"].vis_value == NOT_CHECKED


def test_added_is_its_own_violation_kind():
    from campsite.campsite_lib.extract.verify.run import verdict_row
    added = lambda f, where: FieldVerdict(f, "added", Witness("search", {"where": where, "elements": []}), detail="interval")
    verdicts = [added("qty.uncertainty.form", "chart"), added("qty.model", "code_only")]
    comps = {c.field_id: c for c in vis_comparisons({}, {}, None, {"nl": (None, verdicts), "ir": (None, verdicts)})}
    c = comps["qty.uncertainty.form"]
    assert c.nl_vis_pass is False and c.ir_vis_pass is False and c.vis_value == "IR: added (chart) | NL: added (chart)"
    assert sorted((v.violation_type.value, v.criticality.value) for v in c.violations) == \
        [("ir_vis_added", "warn"), ("nl_vis_added", "warn")]
    m = comps["qty.model"]                                   # code only: tracked, not a chart violation
    assert m.nl_vis_pass is None and not m.violations and m.vis_value.endswith("added (code only)")
    assert verdict_row(verdicts[1])["where"] == "code_only"


def test_not_verified_marker_and_record():
    comps = vis_comparisons({}, None, None, None, "not verified (test split locked)")
    assert {c.vis_value for c in comps} == {"not verified (test split locked)"}
    rec = vis_record({"nl": (None, [_v("qty.model", "realized_asserted")])})
    assert rec["status"] == "verified" and rec["source_locations"] == {"qty.model": [7]}
    assert vis_record(None, reason="locked")["status"] == "not verified"


def test_slot_rows_shown_with_their_field():
    slot = FieldVerdict("slot:ref.value", "specialized", Witness("commitment", {"value": 5.0, "where": "chart"}))
    shown = field_displays([abstain("ref.value", "open_slot"), slot])
    assert shown["ref.value"] == "abstain: open_slot · slot specialized: 5.0 (chart)"
    # v6: the verifier composes the slot into its field
    from campsite.campsite_lib.extract.verify.verifier import compose_slots
    shown = field_displays(compose_slots([abstain("ref.value", "open_slot"), slot]))
    assert shown["ref.value"] == "added (chart) · slot specialized: 5.0 (chart)"


# ── compatibility tier ────────────────────────────────────────────────────────

REF = _build("H99", "nl", {**NL, "comparator": ">", "ref.value": 100}, strict=False, columns=["queue", "wait"])
FACTS = {"shown": {"views": [{"units": [{"mark": "bar", "role": "estimate",
                                         "encoding": {"y": {"field": "wait", "type": "quantitative"}}}]}],
                   "texts": [{"text": "Median wait by queue"}]},
         "tables": {"t": {"columns": ["queue", "wait"]}}}
VERDICTS = [_v("qty.root", "realized_asserted"), _v("ref.value", "abstain", "no_claim_found"),
            _v("comparator", "abstain", "orientation_unknown"), abstain("qty.uncertainty.type", "reference_none"),
            abstain("qty.model", "pending_codebook:CB-12")]


def _stub(answers, calls):
    def call(prompt):
        calls.append(prompt)
        return compat.Answers(answers=[compat.Answer(**a) for a in answers])
    return call


def test_compat_asks_only_judgeable_abstentions():
    qs = {q["field_id"] for q in compat.questions(REF, VERDICTS)}
    assert qs == {"ref.value", "comparator"}           # not realized, reference_none, pending_codebook


def test_compat_answers_cached_and_filtered(tmp_path):
    calls = []
    answers = [{"field_id": "ref.value", "answer": "cannot_tell", "evidence": "no rule"},
               {"field_id": "comparator", "answer": "compatible", "evidence": "title"},
               {"field_id": "qty.root", "answer": "incompatible", "evidence": "not asked"}]
    out = compat.ask(FACTS, REF, VERDICTS, cache_dir=tmp_path, llm=_stub(answers, calls))
    assert out["status"] == "answered" and set(out["answers"]) == {"ref.value", "comparator"}
    assert "python" not in calls[0].lower() and "Median wait by queue" in calls[0]   # the chart, never the code
    again = compat.ask(FACTS, REF, VERDICTS, cache_dir=tmp_path, llm=_stub([], calls))
    assert again["status"] == "cached" and again["answers"] == out["answers"] and len(calls) == 1
    assert json.loads((tmp_path / compat.CACHE_NAME).read_text())


def test_compat_offline_and_separate_section(tmp_path):
    out = compat.ask(FACTS, REF, VERDICTS, cache_dir=tmp_path, offline=True)
    assert out["status"] == "offline_missing" and not out["answers"]
    rec = vis_record({"nl": (REF, VERDICTS)}, compat={"nl": out})
    assert rec["compat"]["nl"]["status"] == "offline_missing"
    assert rec["references"]["nl"]["fields"]["ref.value"]["outcome"] == "abstain"   # verdicts untouched
