"""Phase 4 / 4b (rev. 2): the verifier, detectors and additions, on synthetic artifacts."""

import random

import pytest

pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

COMPUTED = {"method": "value-match", "lineage": {"kind": "aggregate", "agg": "MEDIAN", "columns": ["x"]}}
LITERAL = {"method": "literal", "lineage": {"kind": "literal", "columns": [], "agg": None}}
RAW = {"method": "carried", "lineage": {"kind": "data", "columns": ["x"], "agg": None}}


def _frame(n=240, seed=3):
    rnd = random.Random(seed)
    rows = [{"part": "abc"[i % 3], "flag": int(i % 4 == 0), "x": round(rnd.uniform(1, 100), 3),
             "y": 0.0} for i in range(n)]
    for r in rows:
        r["y"] = round(2 * r["x"] + rnd.gauss(0, 15), 3)
    df = pd.DataFrame(rows)
    return df, pl.from_pandas(df).lazy(), dict(pl.from_pandas(df).schema)


class _Evidence:
    def __init__(self, spec, cpools=None):
        from campsite.campsite_lib.extract.verify.facts import build_pools, spec_tables
        self.spec, self._pools, self._tables = spec, build_pools(spec), spec_tables(spec)
        self._cpools = cpools or {}

    def pools(self):
        return self._pools

    def tables(self):
        return self._tables

    def computed_pools(self):
        return self._cpools


def _ref(**over):
    from campsite.campsite_lib.extract.verify.reference import _build
    fields = {"qty.root": "MEDIAN(x)", "conditions": [{"attr": "part", "role": "partition-key", "values": "each"}],
              "qty.model": [], "ref.value": 10, "comparator": ">", "qty.uncertainty.type": "none",
              "qty.uncertainty.value": "NA", "qty.uncertainty.form": "NA", "qty.uncertainty.propagation": "NA"}
    fields.update(over)
    return _build("HX", "nl", fields, strict=False)


def _layer(table, field="value", mark="bar", role_fields=None):
    enc = {"x": {"field": "part", "type": "nominal"}, "y": {"field": field, "type": "quantitative"}}
    enc.update(role_fields or {})
    return {"mark": mark, "data": {"name": table}, "encoding": enc}


def _spec(tables, layers=None, title="chart"):
    layers = layers if layers is not None else [_layer(next(iter(tables)))]
    return {"datasets": tables, "title": title, "layer": layers}


def _facts(spec, lineage=None, calls=(), plotted=(), literals=(), computed=None, sampled=False,
           repro="reproducible"):
    """Facts as ``facts.build_facts`` would store them, for a synthetic spec."""
    from campsite.campsite_lib.extract.verify.facts import build_pools, pool_lineage
    from campsite.campsite_lib.extract.vis_views import build_view_tree
    legacy = {"datasets": {t: {"columns": cols} for t, cols in (lineage or {}).items()},
              "plotted": list(plotted), "views": {"views": [], "texts": []}, "tests": [], "events": []}
    cp = {f"computed:{i}:aggregate:MEDIAN(x)@L{i + 1}": {"kind": "exact", "values": np.asarray(sorted(v), float),
                                                         "halfwidth": np.zeros(0)}
          for i, v in enumerate(computed or [])}
    facts = {"hyp_id": "HX", "condition": "vis_c1", "legacy": legacy, "calls": list(calls),
             "reproducibility": {"status": repro}, "text_numbers": [],
             "shown": build_view_tree(spec).to_dict(), "code_literals": sorted(literals),
             "computed": {"sampled": sampled, "families": {pid: {"kind": "aggregate", "line": i + 1,
                                                                 "describe": "MEDIAN(x)"}
                                                           for i, pid in enumerate(cp)}},
             "pool_lineage": pool_lineage(build_pools(spec), legacy, cp, list(literals))}
    return facts, cp


def _verify(spec, ref, facts_cp):
    from campsite.campsite_lib.extract.verify.verifier import verify
    facts, cp = facts_cp
    _, lf, schema = _frame()
    out = verify(facts, _Evidence(spec, cp), ref, lf, schema)
    errors = [(v.field_id, v.detail) for v in out if v.reason == "verifier_error"]
    assert not errors, errors
    assert len({v.field_id for v in out}) == len(out)
    return {v.field_id: v for v in out}


def _summary(df, agg="median", sub=None):
    d = df if sub is None else df[sub]
    return [{"part": k, "value": float(v)} for k, v in getattr(d.groupby("part")["x"], agg)().items()]


def _raw(df):
    return [{"x": float(a), "y": float(b)} for a, b in zip(df["x"], df["y"])]


class TestRootAndConditions:
    def test_realized_asserted_per_pool_next_to_large_raw_table(self):
        df, _, _ = _frame()
        spec = _spec({"summary": _summary(df), "raw": _raw(df)})
        v = _verify(spec, _ref(), _facts(spec, {"summary": {"value": COMPUTED}}))
        assert v["qty.root"].outcome == "realized_asserted"
        assert v["qty.root"].witness.data["pool"] == "data:summary:value"
        assert v["qty.root"].witness.data["lineage"] == "computed"
        assert "unit:$.layer[0]" in v["qty.root"].witness.data["elements"]
        assert v["conditions"].outcome == "realized_asserted"

    def test_literal_lineage_is_asserted_unsupported(self):
        df, _, _ = _frame()
        spec = _spec({"summary": _summary(df)})
        lits = [r["value"] for r in _summary(df)]
        v = _verify(spec, _ref(), _facts(spec, {"summary": {"value": LITERAL}}, literals=lits))
        assert v["qty.root"].outcome == "asserted_unsupported"
        assert v["conditions"].outcome == "asserted_unsupported"

    def test_unknown_lineage_abstains(self):
        df, _, _ = _frame()
        spec = _spec({"summary": _summary(df)})
        v = _verify(spec, _ref(), _facts(spec))
        assert v["qty.root"].outcome == "abstain" and v["qty.root"].reason == "lineage_unknown"

    def test_computed_not_shown(self):
        df, _, _ = _frame()
        other = [{"part": k, "value": float(v)} for k, v in df.groupby("part")["y"].max().items()]
        spec = _spec({"summary": other})
        medians = [r["value"] for r in _summary(df)]
        v = _verify(spec, _ref(), _facts(spec, {"summary": {"value": COMPUTED}}, computed=[medians]))
        assert v["qty.root"].outcome == "computed_not_shown"
        assert v["qty.root"].witness.data["line"] == 1

    def test_printed_only_value_is_never_shown(self):
        """D1: a value the script printed (in the computed pool, absent from the spec)."""
        df, _, _ = _frame()
        spec = _spec({"summary": [{"part": "a", "value": 1.0}]}, title="medians printed to stdout")
        medians = [r["value"] for r in _summary(df)]
        v = _verify(spec, _ref(), _facts(spec, computed=[medians]))
        assert v["qty.root"].outcome == "computed_not_shown"

    def test_sampled_trace_has_no_computed_pool(self):
        df, _, _ = _frame()
        spec = _spec({"summary": [{"part": "a", "value": 1.0}]})
        medians = [r["value"] for r in _summary(df)]
        v = _verify(spec, _ref(), _facts(spec, computed=[medians], sampled=True))
        assert v["qty.root"].outcome == "abstain"

    def test_conditions_contradicted_by_relaxation(self):
        df, _, _ = _frame()
        ref = _ref(conditions=[{"attr": "flag", "role": "filter", "values": "1"},
                               {"attr": "part", "role": "partition-key", "values": "each"}])
        spec = _spec({"summary": _summary(df)})
        v = _verify(spec, ref, _facts(spec, {"summary": {"value": COMPUTED}}))
        assert v["qty.root"].outcome == "realized_asserted"
        assert v["conditions"].outcome == "contradicted"
        assert "drop filter" in v["conditions"].witness.data["relaxation"]

    def test_complement_shown_as_context_is_not_contradiction(self):
        df, _, _ = _frame()
        ref = _ref(conditions=[{"attr": "flag", "role": "filter", "values": "1"}])
        rows = [{"part": "flag", "value": float(df[df.flag == 1].x.median())},
                {"part": "rest", "value": float(df[df.flag == 0].x.median())}]
        spec = _spec({"summary": rows})
        v = _verify(spec, ref, _facts(spec, {"summary": {"value": COMPUTED}}))
        assert v["qty.root"].outcome == "realized_asserted"
        assert v["conditions"].outcome == "realized_asserted"

    def test_finer_chart_grouping_abstains(self):
        df, _, _ = _frame()
        plotted = [{"field": "value", "data": "summary", "lineage": {"group_keys": ["part"], "lineage": {}}}]
        spec = _spec({"summary": _summary(df)})
        v = _verify(spec, _ref(conditions=[]), _facts(spec, {"summary": {"value": COMPUTED}}, plotted=plotted))
        assert v["qty.root"].outcome == "realized_asserted"
        assert v["conditions"].reason == "chart_finer_partition"

    def test_root_contradicted_only_by_matching_alternative(self):
        df, _, _ = _frame()
        spec = _spec({"summary": _summary(df, "mean")})
        mean = {"method": "value-match", "lineage": {"kind": "aggregate", "columns": ["x"], "agg": "MEAN"}}
        v = _verify(spec, _ref(), _facts(spec, {"summary": {"value": mean}}))
        assert v["qty.root"].outcome == "contradicted"
        assert v["qty.root"].witness.data["alternative_root"] == "MEAN(x)"
        # without a traced lineage aggregate: no witness → abstain, never contradicted
        v = _verify(spec, _ref(), _facts(spec))
        assert v["qty.root"].outcome == "abstain"

    def test_association_recoverable_from_scatter(self):
        df, _, _ = _frame()
        lineage = {"raw": {"x": RAW, "y": {"method": "carried", "lineage": {"kind": "data", "columns": ["y"]}}}}
        spec = _spec({"raw": _raw(df)}, layers=[{"mark": "point", "data": {"name": "raw"}, "encoding": {
            "x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}}}])
        ref = _ref(**{"qty.root": "ASSOCIATION(x, y)", "conditions": []})
        v = _verify(spec, ref, _facts(spec, lineage))
        assert v["qty.root"].outcome == "realized_recoverable"
        assert v["qty.root"].witness.kind == "recompute"

    def test_irreproducible_spec_abstains(self):
        df, _, _ = _frame()
        spec = _spec({"summary": _summary(df)})
        f = _facts(spec, {"summary": {"value": COMPUTED}}, repro="irreproducible")
        assert _verify(spec, _ref(), f)["qty.root"].reason == "irreproducible_spec"

    def test_cb11_conditions_execute(self):                        # CB-11 decided: no pending abstain
        df, _, _ = _frame()
        for conds in ([{"attr": "x", "role": "filter", "values": "nonmissing"},
                       {"attr": "part", "role": "partition-key", "values": "each"}],
                      [{"attr": "x", "role": "filter", "values": "NONMISSING(x) = True"},
                       {"attr": "part", "role": "partition-key", "values": "EACH(part)"}]):
            spec = _spec({"summary": _summary(df)})
            v = _verify(spec, _ref(conditions=conds), _facts(spec, {"summary": {"value": COMPUTED}}))
            assert v["conditions"].outcome == "realized_asserted", (conds, v["conditions"])


KRUSKAL = {"name": "kruskal", "module": "scipy.stats", "family": "kruskal_wallis", "columns": ["x", "part"],
           "line": 7}


class TestOtherFields:
    def _spec(self):
        df, _, _ = _frame()
        return _spec({"summary": _summary(df)})

    def test_model_empty_reference(self):
        spec = self._spec()
        assert _verify(spec, _ref(), _facts(spec))["qty.model"].outcome == "realized_asserted"
        # a test the reference does not name is added information (v4), not drift
        v = _verify(spec, _ref(), _facts(spec, calls=[KRUSKAL], computed=[[1234.5]]))["qty.model"]
        assert v.outcome == "added" and v.witness.data["where"] == "code_only"
        assert v.witness.data["elements"] == ["call:kruskal@L7"] and v.detail == "kruskal"
        plotted = [{"lineage": {"lineage": {"kind": "test", "name": "kruskal"}}}]   # its output is plotted
        v = _verify(spec, _ref(), _facts(spec, calls=[KRUSKAL], computed=[[1234.5]], plotted=plotted))["qty.model"]
        assert v.outcome == "added" and v.witness.data["where"] == "chart"
        v = _verify(spec, _ref(), _facts(spec, calls=[KRUSKAL]))["qty.model"]  # no computed pool
        assert v.outcome == "abstain" and v.reason == "shown_undetermined"

    def test_model_same_structure_other_family_contradicts(self):
        from campsite.campsite_lib.extract.verify.families import structure
        spec = self._spec()
        ref = _ref(**{"qty.model": [{"family": "anova", "params": {}, "outcome": ["x"], "predictors": ["part"],
                                     "spec": []}]})
        v = _verify(spec, ref, _facts(spec, calls=[KRUSKAL]))
        expected = "contradicted" if structure("anova") == structure("kruskal_wallis") else "abstain"
        assert v["qty.model"].outcome == expected

    def test_model_fit_but_output_not_shown(self):
        spec = self._spec()
        ref = _ref(**{"qty.model": [{"family": "kruskal_wallis", "params": {}, "outcome": ["x"],
                                     "predictors": [], "spec": []}]})
        v = _verify(spec, ref, _facts(spec, calls=[KRUSKAL], computed=[[1234.5]]))
        assert v["qty.model"].outcome == "computed_not_shown"

    def test_model_sidedness(self):                                # CB-12: params.alternative vs the call
        spec = self._spec()
        ref = lambda fam, alt: _ref(**{"qty.model": [{"family": fam, "params": {"alternative": alt},
                                                      "outcome": ["x"], "predictors": [], "spec": []}]})
        mwu = {**KRUSKAL, "name": "mannwhitneyu", "family": "mann_whitney_u"}
        sp = {**KRUSKAL, "name": "spearmanr", "family": "spearman_rank", "columns": ["x", "y"]}
        run = lambda r, call: _verify(spec, r, _facts(spec, calls=[call], computed=[[1234.5]]))["qty.model"]
        v = run(ref("mann_whitney_u", "two-sided"), mwu)                        # scipy default: two-sided
        assert v.outcome == "computed_not_shown" and v.witness.data["sidedness"]["status"] == "matched"
        v = run(ref("mann_whitney_u", "two-sided"), {**mwu, "kwargs": {"alternative": "'greater'"}})
        assert v.outcome == "contradicted" and "CB-12" in v.witness.data["explanation"]
        v = run(ref("mann_whitney_u", "less"), {**mwu, "kwargs": {"alternative": "'greater'"}})
        assert v.outcome == "computed_not_shown"                                # arm order unknown
        assert v.witness.data["sidedness"]["status"] == "orientation_unknown"
        assert run(ref("spearman_rank", "less"), {**sp, "kwargs": {"alternative": "greater"}}).outcome == "contradicted"
        assert run(ref("spearman_rank", "greater"), {**sp, "kwargs": {"alternative": "greater"}}).outcome == \
            "computed_not_shown"

    def test_ref_value_claim_and_rule(self):
        spec = self._spec()
        v = _verify(spec, _ref(), _facts(spec))
        assert v["ref.value"].outcome == "unencoded" and v["comparator"].outcome == "unencoded"
        claimed = _spec(spec["datasets"], title="difference > 10")
        v = _verify(claimed, _ref(), _facts(claimed))
        assert v["ref.value"].outcome == "realized_asserted" and v["comparator"].outcome == "realized_asserted"
        ruled = _spec(spec["datasets"], layers=[_layer("summary"), {"mark": "rule", "encoding": {"y": {"datum": 10}}}])
        v = _verify(ruled, _ref(), _facts(ruled, literals=[10.0]))
        assert v["ref.value"].outcome == "realized_asserted"           # exempt from the lineage gate

    def test_uncertainty_none_with_ci_is_added_not_contradicted(self):
        from campsite.campsite_lib.extract.verify.additions import additions
        df, _, _ = _frame()
        rows = [{**r, "lo": r["value"] - 1, "hi": r["value"] + 1} for r in _summary(df)]
        spec = _spec({"summary": rows}, layers=[_layer("summary"), _layer(
            "summary", "lo", "rule", {"y2": {"field": "hi"}})])
        facts = _facts(spec, {"summary": {"value": COMPUTED, "lo": COMPUTED, "hi": COMPUTED}})
        v = _verify(spec, _ref(), facts)
        for f in ("qty.uncertainty.type", "qty.uncertainty.value", "qty.uncertainty.form"):
            assert v[f].outcome == "added" and v[f].witness.data["where"] == "chart", f
            assert "unit:$.layer[1]" in v[f].witness.data["elements"]
        assert v["qty.uncertainty.form"].witness.data["what"] == ["interval"]
        prop = v["qty.uncertainty.propagation"]                                  # v6: captured in the chart
        assert prop.outcome == "added" and prop.witness.data["what"] == ["captured"]
        # the added verdict accounts for the interval: it is no longer in the additions inventory
        acc = additions(facts[0], list(v.values()))
        assert not any(a["element"] == "unit:$.layer[1]" for a in acc["added"])

    def test_uncertainty_absent_block(self):
        spec = self._spec()
        unc = ("qty.uncertainty.type", "qty.uncertainty.value", "qty.uncertainty.form", "qty.uncertainty.propagation")
        v = _verify(spec, _ref(), _facts(spec))                                   # nothing anywhere: confirmed
        assert all(v[f].outcome == "realized_asserted" for f in unc)
        assert v["qty.uncertainty.type"].witness.data["elements"] == []
        v = _verify(spec, _ref(), _facts(spec, calls=[KRUSKAL], computed=[[1234.5]]))    # test run, not shown
        assert v["qty.uncertainty.type"].outcome == "added"
        assert v["qty.uncertainty.type"].witness.data == {**v["qty.uncertainty.type"].witness.data,
                                                          "where": "code_only", "what": ["modeled"]}
        assert v["qty.uncertainty.form"].witness.data["what"] == ["p-value"]
        # v5: a NA subfield means "not mentioned" and is read as none, whatever the type
        v = _verify(spec, _ref(**{"qty.uncertainty.type": "modeled", "qty.uncertainty.form": "p-value"}),
                    _facts(spec, calls=[KRUSKAL]))
        assert v["qty.uncertainty.value"].outcome == "added"
        assert v["qty.uncertainty.value"].witness.data["where"] == "code_only"
        assert v["qty.uncertainty.type"].outcome == "computed_not_shown"
        v = _verify(spec, _ref(**{"qty.uncertainty.type": "modeled"}), _facts(spec))   # nothing anywhere
        assert v["qty.uncertainty.form"].outcome == "realized_asserted"
        assert v["qty.uncertainty.type"].outcome == "unencoded"
        assert not any(x.reason == "reference_not_applicable" for k, x in v.items() if "uncertainty" in k)

    def test_uncertainty_na_under_open_type_is_added(self):              # H01 c1 vs the NL reference
        df, _, _ = _frame()
        rows = [{**r, "lo": r["value"] - 1, "hi": r["value"] + 1} for r in _summary(df)]
        spec = _spec({"summary": rows}, layers=[_layer("summary"), _layer(
            "summary", "lo", "rule", {"y2": {"field": "hi"}})], title="median with 95% bootstrap CI")
        facts = _facts(spec, {"summary": {"value": COMPUTED, "lo": COMPUTED, "hi": COMPUTED}})
        v = _verify(spec, _ref(**{"qty.uncertainty.type": "underspecified"}), facts)
        for f in ("qty.uncertainty.value", "qty.uncertainty.form"):
            assert v[f].outcome == "added" and v[f].witness.data["where"] == "chart", f
            assert "does not mention uncertainty" in v[f].witness.data["explanation"]
        assert v["qty.uncertainty.propagation"].outcome == "added"
        slot = next(x for k, x in v.items() if k.startswith("slot:qty.uncertainty.type"))
        assert slot.outcome == "specialized" and slot.witness.data["where"] == "chart"
        # v6: the open type is composed with its slot: specialized in the chart → added
        t = v["qty.uncertainty.type"]
        assert t.outcome == "added" and t.witness.data["where"] == "chart"
        assert t.witness.data["slot"] == "slot:qty.uncertainty.type"

    def test_uncertainty_unencoded_and_computed_not_shown(self):
        spec = self._spec()
        v = _verify(spec, _ref(**{"qty.uncertainty.type": "modeled"}), _facts(spec))
        assert v["qty.uncertainty.type"].outcome == "unencoded"
        v = _verify(spec, _ref(**{"qty.uncertainty.type": "modeled"}), _facts(spec, calls=[KRUSKAL]))
        assert v["qty.uncertainty.type"].outcome == "computed_not_shown"


class TestDetectors:
    """A5: one positive and one negative case per slot type."""

    def _run(self, spec, ref, **kw):
        df, _, _ = _frame()
        return _verify(spec, ref, _facts(spec, {"summary": {"value": COMPUTED}}, **kw))

    def _base(self):
        df, _, _ = _frame()
        return {"summary": _summary(df)}

    def test_direction(self):
        ref = _ref(comparator="!=", **{"ref.value": "ᚦ"}, conditions=[
            {"attr": "part", "role": "contrast-arm", "values": "{a, b}"}])
        tests = [{**KRUSKAL, "name": "mannwhitneyu", "family": "mann_whitney_u", "kwargs": {"alternative": "greater"}}]
        v = self._run(_spec(self._base()), ref, calls=tests)
        assert v["slot:comparator"].outcome == "specialized" and v["slot:comparator"].witness.data["where"] == "code_only"
        assert v["comparator"].outcome == "added" and v["comparator"].witness.data["where"] == "code_only"  # v6
        text = _spec(self._base(), title="queue a higher than queue b")
        ref2 = _ref(comparator="!=", conditions=[{"attr": "part", "role": "contrast-arm",
                                                  "values": "{queue a, queue b}"}])
        v = self._run(text, ref2)["slot:comparator"]
        assert v.outcome == "specialized" and v.witness.data["where"] == "chart"
        v = self._run(_spec(self._base(), title="medians by part"), ref)["slot:comparator"]
        assert v.outcome == "abstain" and v.reason == "no_closed_pattern"
        # v6: != across a partition has no direction slot
        v = self._run(_spec(self._base()), _ref(comparator="!=", **{"ref.value": "ᚦ"}), calls=tests)
        assert not any(k.startswith("slot:comparator") for k in v)

    def test_extent(self):
        ref = _ref(comparator="!=", **{"ref.value": "ᚦ"})
        ruled = _spec(self._base(), layers=[_layer("summary"), {"mark": "rule", "encoding": {"y": {"datum": 40}}}])
        out = self._run(ruled, ref)
        v = out["slot:ref.value"]
        assert v.outcome == "specialized" and v.witness.data["value"] == 40 and v.witness.data["where"] == "chart"
        assert v.witness.data["elements"] == ["unit:$.layer[1]"]
        f = out["ref.value"]                                    # v6: composed into the field
        assert f.outcome == "added" and f.witness.data["where"] == "chart" and f.detail == "40"
        assert f.witness.data["elements"] == ["unit:$.layer[1]"]
        out = self._run(_spec(self._base()), ref)
        assert out["slot:ref.value"].outcome == "left_open"
        assert out["ref.value"].outcome == "realized_asserted" and out["ref.value"].detail == "kept open"

    def test_breakpoint(self):
        ref = _ref(conditions=[{"attr": "x", "role": "contrast-arm", "values": "{< ᚦ, >= ᚦ}"}])
        df, _, _ = _frame()
        spec = _spec(self._base())
        facts = _facts(spec, {"summary": {"value": COMPUTED}}, literals=[50.0, -50.0])
        facts[0]["legacy"]["events"] = [{"kind": "filter", "pred": "x >= 50"}]
        v = _verify(spec, ref, facts)["slot:conditions[0]"]
        assert v.outcome == "specialized" and v.witness.data["constant"] == 50.0
        facts[0]["legacy"]["events"] = [{"kind": "filter", "pred": "x >= 41.37"}]     # estimated, not a literal
        assert _verify(spec, ref, facts)["slot:conditions[0]"].outcome == "left_open"

    def test_predictors_and_component(self):
        gm = {"name": "GaussianMixture", "module": "sklearn.mixture", "family": "mixture", "line": 9,
              "columns": ["x", "y"], "kwargs": {"n_components": 2, "covariance_type": "full"}}
        ref = _ref(**{"qty.model": [{"family": "mixture", "params": {"component": "ᚦ"}, "outcome": ["x"],
                                     "predictors": ["ᚦ"], "spec": []}]})
        v = self._run(_spec(self._base()), ref, calls=[gm])
        assert v["slot:qty.model[0].predictors"].outcome == "specialized"
        assert v["slot:qty.model[0].params.component"].witness.data["value"]["class"] == "gaussian"
        v = self._run(_spec(self._base()), ref, calls=[{**gm, "columns": ["x"]}])
        assert v["slot:qty.model[0].predictors"].outcome == "left_open"
        v = self._run(_spec(self._base()), ref)
        assert v["slot:qty.model[0].params.component"].reason == "no_traced_model_call"

    def test_uncertainty_form(self):
        ref = _ref(**{"qty.uncertainty.type": "underspecified"})
        df, _, _ = _frame()
        rows = [{**r, "lo": r["value"] - 1, "hi": r["value"] + 1} for r in _summary(df)]
        ci = _spec({"summary": rows}, layers=[_layer("summary"), _layer("summary", "lo", "rule", {"y2": {"field": "hi"}})])
        v = self._run(ci, ref)["slot:qty.uncertainty.type"]
        assert v.outcome == "specialized" and v.witness.data["where"] == "chart"
        v = self._run(_spec(self._base()), ref)["slot:qty.uncertainty.type"]
        assert v.outcome == "left_open"
        v = self._run(_spec(self._base()), ref, calls=[KRUSKAL])["slot:qty.uncertainty.type"]
        assert v.outcome == "specialized" and v.witness.data["where"] == "code_only"


class TestAdditions:
    def test_reconciles_and_unrelated_element_is_an_addition(self):
        from campsite.campsite_lib.extract.verify.additions import additions
        df, _, _ = _frame()
        tables = {"summary": _summary(df), "extra": [{"part": "z", "value": 999.0}]}
        base = _spec(tables, layers=[_layer("summary")])
        more = _spec(tables, layers=[_layer("summary"), _layer("extra", mark="point")])
        lin = {"summary": {"value": COMPUTED}}
        f0, f1 = _facts(base, lin), _facts(more, lin)
        v0, v1 = _verify(base, _ref(), f0), _verify(more, _ref(), f1)
        assert {k: x.outcome for k, x in v0.items()} == {k: x.outcome for k, x in v1.items()}
        a0, a1 = additions(f0[0], list(v0.values())), additions(f1[0], list(v1.values()))
        for a in (a0, a1):
            assert a["linked"] + len(a["added"]) == a["total"]
        new = {x["element"] for x in a1["added"]} - {x["element"] for x in a0["added"]}
        assert new == {"unit:$.layer[1]", "field:extra:value"}


class TestWitnessInvariants:
    def test_every_non_abstain_has_witness(self):
        from campsite.campsite_lib.extract.verify.witness import FieldVerdict, Witness
        with pytest.raises(ValueError):
            FieldVerdict("qty.root", "realized_asserted")
        with pytest.raises(ValueError):
            FieldVerdict("qty.root", "abstain")
        with pytest.raises(ValueError):
            FieldVerdict("qty.root", "pass", Witness("search", {}))
        with pytest.raises(ValueError):                   # specialized only on slot rows
            FieldVerdict("qty.root", "specialized", Witness("commitment", {}))
        with pytest.raises(ValueError):
            FieldVerdict("slot:ref.value", "realized_asserted", Witness("claim", {}))
        assert Witness("search", {"a": 1}).id == Witness("search", {"a": 1}).id

    def test_one_verdict_per_field(self):
        from campsite.campsite_lib.extract.verify.verifier import VERIFIED_FIELDS
        df, _, _ = _frame()
        spec = _spec({"summary": _summary(df)})
        v = _verify(spec, _ref(comparator="!=", **{"ref.value": "ᚦ"}), _facts(spec, {"summary": {"value": COMPUTED}}))
        assert set(VERIFIED_FIELDS) <= set(v)
        assert "slot:ref.value" in v and "slot:comparator" not in v      # v6: != across a partition


class TestV6:
    """verify-v6: composed open slots, the propagation check, comparator recoverability."""

    def _ci_spec(self):
        df, _, _ = _frame()
        rows = [{**r, "lo": r["value"] - 1, "hi": r["value"] + 1} for r in _summary(df)]
        spec = _spec({"summary": rows}, layers=[_layer("summary"), _layer("summary", "lo", "rule", {"y2": {"field": "hi"}})])
        return spec, _facts(spec, {"summary": {"value": COMPUTED, "lo": COMPUTED, "hi": COMPUTED}})

    def test_propagation(self):
        prop = "qty.uncertainty.propagation"
        ci, ci_facts = self._ci_spec()
        bare = TestOtherFields()._spec()
        modeled = lambda p: _ref(**{"qty.uncertainty.type": "derived", "qty.uncertainty.form": "interval", prop: p})
        # captured: shown → realized, code only → computed_not_shown, none → unencoded
        assert _verify(ci, modeled("captured"), ci_facts)[prop].outcome == "realized_asserted"
        v = _verify(bare, modeled("captured"), _facts(bare, calls=[KRUSKAL]))[prop]
        assert v.outcome == "computed_not_shown" and v.witness.data["propagation"] == "collapsed"
        assert _verify(bare, modeled("captured"), _facts(bare))[prop].outcome == "unencoded"
        # collapsed: code only → realized, shown → added (chart), none → unencoded
        assert _verify(bare, modeled("collapsed"), _facts(bare, calls=[KRUSKAL]))[prop].outcome == "realized_asserted"
        v = _verify(ci, modeled("collapsed"), ci_facts)[prop]
        assert v.outcome == "added" and v.witness.data["where"] == "chart" and v.witness.data["what"] == ["captured"]
        assert _verify(bare, modeled("collapsed"), _facts(bare))[prop].outcome == "unencoded"
        # absent (NA): added with what, or confirmed absent
        v = _verify(bare, _ref(), _facts(bare, calls=[KRUSKAL], computed=[[1234.5]]))[prop]
        assert v.outcome == "added" and v.witness.data["where"] == "code_only" and v.witness.data["what"] == ["collapsed"]
        assert _verify(bare, _ref(), _facts(bare))[prop].outcome == "realized_asserted"

    def test_partial_slot_keeps_contradiction(self):
        from campsite.campsite_lib.extract.verify.verifier import compose_slots
        from campsite.campsite_lib.extract.verify.witness import FieldVerdict, Witness
        slot = FieldVerdict("slot:comparator", "specialized", Witness("commitment", {"value": ">", "where": "chart",
                                                                                      "elements": ["text:title@$"]}))
        concrete = lambda o: FieldVerdict("comparator", o, Witness("claim", {"elements": ["text:x"]}))
        out = {v.field_id: v for v in compose_slots([concrete("contradicted"), slot])}
        assert out["comparator"].outcome == "contradicted"
        out = {v.field_id: v for v in compose_slots([concrete("unencoded"), slot])}
        c = out["comparator"]
        assert c.outcome == "added" and c.witness.data["concrete"]["outcome"] == "unencoded"
        assert c.witness.data["elements"] == ["text:title@$", "text:x"] and "slot:comparator" in out
        left = FieldVerdict("slot:comparator", "left_open", Witness("search", {}))
        assert compose_slots([concrete("realized_asserted"), left])[0].outcome == "realized_asserted"

    def test_two_operand(self):
        assert not _ref(comparator="!=", **{"ref.value": "ᚦ"}).two_operand()   # H01: cells among themselves
        assert _ref(comparator="!=").two_operand()                           # each cell vs a threshold (H09)
        assert _ref(comparator="!=", conditions=[]).two_operand()            # quantity vs threshold
        assert not _ref(comparator="!=", **{"qty.type": "diff-contrast", "ref.value": 0}).two_operand()
        arms = [{"attr": "part", "role": "contrast-arm", "values": "{a, b}"}]
        assert _ref(comparator="!=", conditions=arms, **{"ref.value": "ᚦ"}).two_operand()
        pairs = [{"attr": "part", "role": "contrast-arm", "values": "pairs"}]   # IR pairwise: a partition
        assert not _ref(comparator="!=", conditions=pairs, **{"ref.value": 0, "qty.type": "diff-contrast"}).two_operand()

    def test_holds(self):
        from campsite.campsite_lib.extract.verify.verifier import _holds
        assert _holds("!=", [1.0, 2.0, 3.0], None) is True
        assert _holds("!=", [1.0, 1.0, 3.0], None) is False                 # a tie: still recoverable
        assert _holds(">", [11.0, 12.0], 10.0) is True and _holds(">", [9.0, 12.0], 10.0) is False
        assert _holds("<", [1.0, 2.0], None) is None

    def test_comparator_among_cells(self):                                     # H01: != across the queues
        df, _, _ = _frame()
        spec = _spec({"summary": _summary(df)})
        lin = {"summary": {"value": COMPUTED}}
        v = _verify(spec, _ref(comparator="!=", **{"ref.value": "ᚦ"}), _facts(spec, lin))["comparator"]
        assert v.outcome == "realized_recoverable" and v.witness.kind == "recompute"
        assert v.witness.data["comparison"] == "among cells" and v.witness.data["n_cells"] == 3
        assert v.witness.data["holds"] is True and "unit:$.layer[0]" in v.witness.data["elements"]
        # without computed lineage the root is not realized: nothing to read the comparison off
        assert _verify(spec, _ref(comparator="!=", **{"ref.value": "ᚦ"}), _facts(spec))["comparator"].outcome == "unencoded"
        # two of three cells plotted: the comparison cannot be read off the chart
        part = _spec({"summary": [r for r in _summary(df) if r["part"] != "c"]})
        v = _verify(part, _ref(comparator="!=", **{"ref.value": "ᚦ"}), _facts(part, lin))["comparator"]
        assert v.outcome != "realized_recoverable"

    def test_comparator_threshold_needs_the_threshold(self):
        df, _, _ = _frame()
        lin = {"summary": {"value": COMPUTED}}
        spec = _spec({"summary": _summary(df)})
        assert _verify(spec, _ref(), _facts(spec, lin))["comparator"].outcome == "unencoded"
        ruled = _spec(spec["datasets"], layers=[_layer("summary"), {"mark": "rule", "encoding": {"y": {"datum": 10}}}])
        out = _verify(ruled, _ref(), _facts(ruled, lin, literals=[10.0]))
        v = out["comparator"]
        assert out["ref.value"].outcome == "realized_asserted"           # a drawn threshold is asserted
        assert v.outcome == "realized_recoverable" and v.witness.data["comparison"] == "threshold"
        assert v.witness.data["threshold"]["element"] == "unit:$.layer[1]" and v.witness.data["holds"] is True

    def test_comparator_arms(self):
        df, _, _ = _frame()
        arms = [{"attr": "part", "role": "contrast-arm", "values": "{a, b}"}]
        ref = _ref(comparator="<", conditions=arms, **{"ref.value": 0, "qty.type": "diff-contrast"})
        spec = _spec({"summary": [r for r in _summary(df) if r["part"] in ("a", "b")]})
        v = _verify(spec, ref, _facts(spec, {"summary": {"value": COMPUTED}}))
        assert v["qty.root"].outcome == "realized_asserted"
        c = v["comparator"]
        assert c.outcome == "realized_recoverable" and c.witness.data["comparison"] == "among cells"
        a, b = (float(df[df.part == p].x.median()) for p in ("a", "b"))
        assert c.witness.data["holds"] is (a < b)
        r = v["ref.value"]                       # the neutral 0 is read off with the comparison
        assert r.outcome == "realized_recoverable" and r.detail == "neutral 0"
        assert r.witness.data["comparator_witness"] == c.witness.id

    def test_comparator_plotted_contrast_orientation(self):
        df, _, _ = _frame()
        arms = [{"attr": "part", "role": "contrast-arm", "values": "{a, b}"}]
        ref = _ref(comparator="<", conditions=arms, **{"ref.value": 0, "qty.type": "diff-contrast"})
        a, b = (float(df[df.part == p].x.median()) for p in ("a", "b"))
        run = lambda rows: _verify(_spec({"summary": rows}), ref,
                                   _facts(_spec({"summary": rows}), {"summary": {"value": COMPUTED}}))["comparator"]
        both = run([{"part": "a-b", "value": a - b}, {"part": "b-a", "value": b - a}])
        assert both.outcome == "abstain" and both.reason == "orientation_unknown"
        fwd, rev = run([{"part": "a-b", "value": a - b}]), run([{"part": "b-a", "value": b - a}])
        assert fwd.outcome == rev.outcome == "realized_recoverable"
        assert fwd.witness.data["holds"] is rev.witness.data["holds"] is (a < b)     # read in the reference's order
        assert rev.witness.data["orientation"] == "reversed"

    def test_comparator_trend_needs_a_line(self):                          # association from a scatter
        df, _, _ = _frame()
        lineage = {"raw": {"x": RAW, "y": {"method": "carried", "lineage": {"kind": "data", "columns": ["y"]}}}}
        pts = {"mark": "point", "data": {"name": "raw"}, "encoding": {
            "x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}}}
        ref = _ref(**{"qty.root": "ASSOCIATION(x, y)", "conditions": [], "ref.value": 0, "qty.type": "association"})
        run = lambda *extra: _verify(_spec({"raw": _raw(df)}, layers=[pts, *extra]), ref,
                                     _facts(_spec({"raw": _raw(df)}, layers=[pts, *extra]), lineage))
        v = run()                                                            # a bare point cloud: ambiguous
        assert v["qty.root"].outcome == "realized_recoverable"
        assert v["comparator"].outcome == "unencoded" and v["ref.value"].outcome == "unencoded"
        loess = {**pts, "mark": "line", "transform": [{"loess": "y", "on": "x"}]}
        assert run(loess)["comparator"].outcome == "unencoded"               # a smoother is not a fit
        fit = {**pts, "mark": "line", "transform": [{"regression": "y", "on": "x"}]}
        v = run(fit)
        c = v["comparator"]
        assert c.outcome == "realized_recoverable" and c.witness.data["comparison"] == "trend line"
        assert c.witness.data["lines"][0]["kind"] == "fit" and "unit:$.layer[1]" in c.witness.data["elements"]
        assert c.witness.data["holds"] is True                               # y = 2x + noise: positive
        assert v["ref.value"].outcome == "realized_recoverable" and v["ref.value"].detail == "neutral 0"
        rule = {"mark": "rule", "encoding": {"y": {"datum": 0}}}
        c = run(rule)["comparator"]
        assert c.outcome == "realized_recoverable" and c.witness.data["lines"][0]["kind"] == "reference"
        # against a non-neutral threshold the threshold must be drawn or stated as well
        ref5 = _ref(**{"qty.root": "ASSOCIATION(x, y)", "conditions": [], "ref.value": 0.5, "qty.type": "association"})
        spec = _spec({"raw": _raw(df)}, layers=[pts, fit])
        assert _verify(spec, ref5, _facts(spec, lineage))["comparator"].outcome == "unencoded"
        drawn = _spec({"raw": _raw(df)}, layers=[pts, fit, {"mark": "rule", "encoding": {"y": {"datum": 0.5}}}])
        c = _verify(drawn, ref5, _facts(drawn, lineage))["comparator"]
        assert c.outcome == "realized_recoverable" and c.witness.data["comparison"] == "threshold"
        assert c.witness.data["threshold"]["element"] == "unit:$.layer[2]"

    def test_trend_line_from_model_predictions(self):
        from campsite.campsite_lib.extract.verify.verifier import trend_lines
        df, _, _ = _frame()
        line = [{"x": float(a), "yhat": 2.0 * float(a)} for a in sorted(df["x"])[:: 40]]
        pred = {"method": "value-match", "lineage": {"kind": "model", "agg": "predict", "columns": ["x", "y"]}}
        spec = _spec({"raw": _raw(df), "fit": line}, layers=[
            {"mark": "point", "data": {"name": "raw"}, "encoding": {"x": {"field": "x", "type": "quantitative"},
                                                                    "y": {"field": "y", "type": "quantitative"}}},
            {"mark": "line", "data": {"name": "fit"}, "encoding": {"x": {"field": "x", "type": "quantitative"},
                                                                   "y": {"field": "yhat", "type": "quantitative"}}}])
        facts, cp = _facts(spec, {"raw": {"x": RAW}, "fit": {"yhat": pred}})

        class Ctx:                                            # trend_lines needs only evidence + legacy
            evidence, legacy = _Evidence(spec, cp), facts["legacy"]
        assert [l["how"] for l in trend_lines(Ctx)] == ["model prediction"]


class TestV7:
    """verify-v7: qty.type, ref.type and event.partition read off the collected evidence."""

    LIN = {"summary": {"value": COMPUTED}}
    ARMS = [{"attr": "part", "role": "contrast-arm", "values": "{a, b}"}]

    def _arm_values(self):
        df, _, _ = _frame()
        return tuple(float(df[df.part == p].x.median()) for p in ("a", "b"))

    def _run(self, rows, ref, layers=None, lineage=None, **kw):
        spec = _spec({"summary": rows}, layers=layers)
        return _verify(spec, ref, _facts(spec, lineage or self.LIN, **kw))

    def test_qty_type_contrast(self):
        a, b = self._arm_values()
        ref = _ref(comparator="<", conditions=self.ARMS, **{"ref.value": 0, "qty.type": "diff-contrast"})
        v = self._run([{"part": "a-b", "value": a - b}], ref)["qty.type"]
        assert v.outcome == "realized_asserted" and v.witness.data["kinds_shown"] == ["difference"]
        v = self._run([{"part": "a/b", "value": a / b}], ref)["qty.type"]
        assert v.outcome == "contradicted" and v.detail == "ratio shown, difference expected"
        v = self._run([{"part": "a", "value": a}, {"part": "b", "value": b}], ref)["qty.type"]
        assert v.outcome == "realized_recoverable" and v.detail == "operands only"
        ratio = _ref(comparator=">", conditions=self.ARMS, **{"ref.value": 1, "qty.type": "ratio-contrast"})
        assert self._run([{"part": "a/b", "value": a / b}], ratio)["qty.type"].outcome == "realized_asserted"

    def test_qty_type_level(self):
        df, _, _ = _frame()
        ref = _ref(**{"qty.type": "level"})
        assert self._run(_summary(df), ref)["qty.type"].outcome == "realized_asserted"
        med = {r["part"]: r["value"] for r in _summary(df)}
        diffs = [{"part": f"{p}-{q}", "value": med[p] - med[q]} for p, q in (("a", "b"), ("a", "c"), ("b", "c"))]
        v = self._run(diffs, ref)
        assert v["qty.root"].outcome == "abstain"
        assert v["qty.type"].outcome == "contradicted" and v["qty.type"].witness.data["kinds_shown"] == ["difference"]
        # root not realized and no contrast shown: abstain with the root's state
        v = self._run(_summary(df), ref, lineage={"summary": {}})["qty.type"]
        assert v.outcome == "abstain" and v.reason == "root_not_realized"

    def test_qty_type_association_needs_a_trend_line(self):
        df, _, _ = _frame()
        lineage = {"raw": {"x": RAW, "y": {"method": "carried", "lineage": {"kind": "data", "columns": ["y"]}}}}
        pts = {"mark": "point", "data": {"name": "raw"}, "encoding": {
            "x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}}}
        ref = _ref(**{"qty.root": "ASSOCIATION(x, y)", "conditions": [], "ref.value": 0, "qty.type": "association"})
        bare = _spec({"raw": _raw(df)}, layers=[pts])
        assert _verify(bare, ref, _facts(bare, lineage))["qty.type"].outcome == "unencoded"
        fit = _spec({"raw": _raw(df)}, layers=[pts, {**pts, "mark": "line", "transform": [{"regression": "y", "on": "x"}]}])
        v = _verify(fit, ref, _facts(fit, lineage))["qty.type"]
        assert v.outcome == "realized_recoverable" and "unit:$.layer[1]" in v.witness.data["elements"]

    def test_ref_type(self):
        df, _, _ = _frame()
        rows = _summary(df)
        rule = lambda y: {"mark": "rule", "encoding": {"y": {"datum": y}}}
        absent = _ref(comparator="!=", **{"ref.value": "ᚦ", "ref.type": "absent"})
        v = self._run(rows, absent)["ref.type"]
        assert v.outcome == "realized_asserted" and v.detail == "confirmed absent"
        v = self._run(rows, absent, layers=[_layer("summary"), rule(50.0)])["ref.type"]
        assert v.outcome == "added" and v.witness.data["where"] == "chart" and v.witness.data["what"] == ["unit:$.layer[1]"]
        # a rule at one of the quantity's own values marks the estimate, not a referent
        v = self._run(rows, absent, layers=[_layer("summary"), rule(rows[0]["value"])])["ref.type"]
        assert v.outcome == "realized_asserted"
        thr = _ref(**{"ref.type": "threshold"})
        assert self._run(rows, thr)["ref.type"].outcome == "unencoded"
        v = self._run(rows, thr, layers=[_layer("summary"), rule(10.0)], literals=[10.0])["ref.type"]
        assert v.outcome == "realized_asserted"
        comp = _ref(**{"ref.type": "computed"})
        v = self._run(rows, comp, layers=[_layer("summary"), rule(10.0)], literals=[10.0])["ref.type"]
        assert v.outcome == "contradicted" and v.detail == "threshold shown, computed expected"

    def test_ref_type_computed_referent(self):
        df, _, _ = _frame()
        fleet = float(df.x.mean())
        tables = {"summary": _summary(df), "ref": [{"y": fleet}]}
        layers = [_layer("summary"), {"mark": "rule", "data": {"name": "ref"}, "encoding": {"y": {"field": "y", "type": "quantitative"}}}]
        spec = _spec(tables, layers=layers)
        lin = {"summary": {"value": COMPUTED}, "ref": {"y": COMPUTED}}
        out = _verify(spec, _ref(**{"ref.type": "computed"}), _facts(spec, lin))
        assert out["ref.type"].outcome == "realized_asserted"
        out = _verify(spec, _ref(**{"ref.type": "threshold"}), _facts(spec, lin))
        assert out["ref.type"].outcome == "contradicted"
        # a literal rule at ref.value next to the computed rule: the rule at the value is the
        # referent, the computed one is context
        layers2 = layers + [{"mark": "rule", "encoding": {"y": {"datum": 10.0}}}]
        spec2 = _spec(tables, layers=layers2)
        out = _verify(spec2, _ref(**{"ref.type": "computed"}), _facts(spec2, lin, literals=[10.0]))
        assert out["ref.value"].outcome == "realized_asserted"
        v = out["ref.type"]
        assert v.outcome == "contradicted" and v.witness.data["context"] == ["unit:$.layer[1]"]
        out = _verify(spec2, _ref(**{"ref.type": "threshold"}), _facts(spec2, lin, literals=[10.0]))
        assert out["ref.type"].outcome == "realized_asserted"

    def test_event_partition(self):
        df, _, _ = _frame()
        omni = _ref(comparator="!=", **{"ref.value": "ᚦ", "event.partition": "omnibus"})
        assert self._run(_summary(df), omni)["event.partition"].outcome == "realized_asserted"
        pooled = self._run([{"part": "all", "value": float(df.x.median())}], omni)
        assert pooled["event.partition"].outcome == "contradicted" and pooled["event.partition"].detail == "groups pooled"
        for kind in ("pairwise", "stratified"):                 # every partition cell, like omnibus
            assert self._run(_summary(df), _ref(**{"event.partition": kind}))["event.partition"].outcome == "realized_asserted"
        plotted = [{"field": "value", "data": "summary", "lineage": {"group_keys": ["part"], "lineage": {}}}]
        v = self._run(_summary(df), _ref(conditions=[], **{"event.partition": "single"}), plotted=plotted)
        assert v["event.partition"].outcome == "added" and v["event.partition"].witness.data["where"] == "chart"
        assert self._run(_summary(df), _ref(**{"event.partition": "bogus"}))["event.partition"].reason == "reference_invalid"
