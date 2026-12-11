"""Phase 7: the mutation / metamorphic suite end to end on synthetic artifacts.

Real tracer, real executor, synthetic data (no project datasets), so this runs anywhere the
numpy / pandas / altair / polars stack is installed. Each test builds an artifact whose
reference is realized, applies the operators and checks the expected status.
"""

import pytest

pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
pytest.importorskip("altair")

from campsite.campsite_lib.extract.verify import mutate as M  # noqa: E402
from campsite.campsite_lib.extract.verify.facts import build_facts  # noqa: E402
from campsite.campsite_lib.extract.verify.reference import FIELDS, _build  # noqa: E402

NAME = "Synthetic"
BASE_FIELDS = {"ref.type": "absent", "qty.type": "level", "qty.uncertainty.type": "none",
               "qty.uncertainty.value": "NA", "qty.uncertainty.form": "NA", "qty.uncertainty.propagation": "NA",
               "qty.model": [], "event.partition": "stratified"}

GROUPED = '''
sub = df[df["queue"].isin(["a", "b", "c"])]
med = sub.groupby("queue", as_index=False)["wait"].median()
chart = alt.Chart(med).mark_bar().encode(x="queue:N", y="wait:Q").properties(title="Median wait by queue")
'''

CONTRAST = '''
med = df.groupby("queue")["wait"].median()
diff = med["a"] - med["b"]
out = pd.DataFrame({"contrast": ["a - b"], "diff": [diff]})
chart = alt.Chart(out).mark_bar().encode(x="contrast:N", y="diff:Q").properties(
    title="Median wait, queue a minus queue b: is the difference > 5 s?")
'''


def _frame(n=2400, seed=7):
    rng = np.random.default_rng(seed)
    queue = np.array(list("abcd"))[np.arange(n) % 4]
    scale = {"a": 100.0, "b": 50.0, "c": 75.0, "d": 30.0}
    wait = np.round([rng.gamma(2.0, scale[q] / 2.0) for q in queue], 3)
    return pd.DataFrame({"queue": queue, "wait": wait})


def _setup(tmp_path, code, fields):
    df = _frame()
    lf = pl.from_pandas(df).lazy()
    schema = dict(lf.collect_schema())
    data = M.Data(NAME, lf, schema, {"sha256": "synthetic-v1", "n_rows": len(df)}, {(NAME, None): df})
    run_dir = tmp_path / "run"
    art = run_dir / "no_ir" / "H99"
    art.mkdir(parents=True)
    (art / "visualization.py").write_text(code, encoding="utf-8")
    facts = build_facts(run_dir, "H99", "vis_c2", NAME, fp_cache={NAME: data.fp}, df_cache=data.df_cache,
                        spec_from_trace=True)
    assert not facts.get("error") and not facts["legacy"]["render_failed"], facts.get("legacy", {}).get("error")
    ref = _build("H99", "nl", {**BASE_FIELDS, **fields}, strict=False, columns=list(schema))
    assert set(FIELDS) <= set(ref.fields)
    return run_dir, facts, ref, data, tmp_path / "exec"


def _meta():
    return {"run": "synthetic", "hyp": "H99", "cond": "vis_c2", "ref_source": "nl"}


def _by(rows, op, field=None):
    out = [r for r in rows if r["op"] == op and (field is None or r["field"] == field)]
    assert out, f"no rows for {op} {field}"
    return out


GROUPED_REF = {"qty.root": "MEDIAN(wait)", "comparator": "!=", "ref.value": "ᚦ",
               "conditions": [{"attr": "queue", "role": "filter", "values": "{a, b, c}", "ordered": False},
                              {"attr": "queue", "role": "partition-key", "values": "each", "ordered": False}]}
CONTRAST_REF = {"qty.root": "MEDIAN(wait)", "comparator": ">", "ref.value": 5, "qty.type": "diff-contrast",
                "event.partition": "single",
                "conditions": [{"attr": "queue", "role": "contrast-arm", "values": "{a, b}", "ordered": False}]}


@pytest.fixture(scope="module")
def grouped(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("grouped")
    run_dir, facts, ref, data, ec = _setup(tmp, GROUPED, GROUPED_REF)
    rows, base = M.run_pair_reference(run_dir, "H99", "vis_c2", ref, facts, GROUPED, data, ec, None, _meta())
    code_rows = M.run_artifact_code(run_dir, "H99", "vis_c2", {"nl": ref}, data, ec, None, lambda s: _meta(),
                                    {"nl": base}, log=lambda *_: None)
    return base, rows, code_rows


def test_baseline_realized(grouped):
    base, _, _ = grouped
    assert base["qty.root"] == "realized_asserted"
    assert base["conditions"] == "realized_asserted"


@pytest.mark.parametrize("op", ["median_mean", "drop_filter", "complement", "pool_partition"])
def test_reference_mutations_detected(grouped, op):
    _, rows, _ = grouped
    for r in _by(rows, op):
        assert r["status"] == "detected", r


def test_code_identity_matches_stored_baseline(grouped):
    _, _, code_rows = grouped
    (r,) = _by(code_rows, "identity")
    assert r["status"] == "invariant", r["changed"]


@pytest.mark.parametrize("op,expect", [("hardcode_literal", "asserted_unsupported"),
                                       ("drop_from_chart", "computed_not_shown"),
                                       ("print_not_plot", "computed_not_shown")])
def test_code_mutations_detected(grouped, op, expect):
    _, _, code_rows = grouped
    (r,) = _by(code_rows, op, "qty.root")
    assert r["outcome"] == expect and r["status"] == "detected", r


def test_unrelated_element_is_an_addition_only(grouped):
    _, _, code_rows = grouped
    (r,) = _by(code_rows, "unrelated_element")
    assert r["status"] == "invariant" and not r["false_alarms"], r["changed"]
    assert r["additions_delta"] >= 1


def test_unit_rescale_invariant(grouped):
    _, _, code_rows = grouped
    (r,) = _by(code_rows, "unit_rescale")
    assert r["status"] == "invariant" and not r["false_alarms"], r["changed"]


def test_summary_rates(grouped):
    _, rows, code_rows = grouped
    s = M.summarize(rows + code_rows)
    assert s["totals"]["all"]["false_alarm_rate"] == 0.0
    assert s["totals"]["all"]["sensitivity"] == 1.0
    assert not s["missed"]


@pytest.fixture(scope="module")
def contrast(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("contrast")
    run_dir, facts, ref, data, ec = _setup(tmp, CONTRAST, CONTRAST_REF)
    rows, base = M.run_pair_reference(run_dir, "H99", "vis_c2", ref, facts, CONTRAST, data, ec, None, _meta())
    return base, rows


def test_contrast_orientation_established(contrast):
    base, _ = contrast
    assert base["qty.root"] == "realized_asserted"
    assert base["comparator"] == "realized_asserted" and base["ref.value"] == "realized_asserted"


def test_reverse_arms_contradicts_comparator_and_value(contrast):
    _, rows = contrast
    got = {r["field"]: r for r in _by(rows, "reverse_arms")}
    assert got["comparator"]["outcome"] == "contradicted", got["comparator"]
    assert got["ref.value"]["outcome"] == "contradicted", got["ref.value"]


def test_open_slots_specialized_by_the_claim(contrast):
    _, rows = contrast
    got = {r["field"]: r for r in _by(rows, "open_slot")}
    assert got["slot:comparator"]["status"] == "detected", got["slot:comparator"]
    assert got["slot:ref.value"]["status"] == "detected", got["slot:ref.value"]


def test_orientation_unknown_is_not_a_witness(tmp_path):
    """The same claim on a chart that shows only the two arm medians (no plotted contrast):
    the operand order is not established, so the comparator abstains."""
    code = GROUPED.replace('isin(["a", "b", "c"])', 'isin(["a", "b"])').replace(
        'title="Median wait by queue"', 'title="Median wait: is the difference > 5 s?"')
    run_dir, facts, ref, data, ec = _setup(tmp_path, code, CONTRAST_REF)
    _, base = M.run_pair_reference(run_dir, "H99", "vis_c2", ref, facts, code, data, ec, set(), _meta())
    assert base["comparator"] == "abstain:orientation_unknown"
    assert base["ref.value"] == "abstain:orientation_unknown"


def test_equivalent_mutant_excluded(tmp_path):
    """A filter that selects every row is redundant: dropping it changes nothing."""
    fields = {**GROUPED_REF, "conditions": [
        {"attr": "wait", "role": "filter", "values": ">= 0", "ordered": True},
        *GROUPED_REF["conditions"]]}
    run_dir, facts, ref, data, ec = _setup(tmp_path, GROUPED, fields)
    rows, base = M.run_pair_reference(run_dir, "H99", "vis_c2", ref, facts, GROUPED, data, ec, {"drop_filter"}, _meta())
    redundant = [r for r in rows if "wait" in r["detail"]]
    assert redundant and all(r["status"] == "equivalent" for r in redundant), redundant
