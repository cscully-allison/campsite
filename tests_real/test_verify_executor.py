"""Phase 2: the reference executor (polars), on small synthetic frames."""

import math
from datetime import datetime, timedelta

import pytest

pl = pytest.importorskip("polars")


def _lf():
    rows = []
    for i in range(200):
        rows.append({
            "EXIT_CODE": [0, 0, 1, 2][i % 4],
            "part": ["a", "b", "c", "d"][i % 4] if i % 7 else "a",
            "x": float(i % 37) + 1.0,
            "y": float((i * 7) % 53) + 0.5 * (i % 37),
            "ts": datetime(2026, 1, 1) + timedelta(hours=7 * i),
            "wait": timedelta(seconds=30 * (i % 11)),
        })
    df = pl.DataFrame(rows)
    return df.lazy(), dict(df.schema)


def _run(root, conditions=None, models=None, **kw):
    from campsite.campsite_lib.extract.verify.executor import build_query, execute
    lf, schema = _lf()
    q = build_query(root, conditions or [], schema, models)
    return q, execute(q, lf, **kw)


def _vals(res, agg=None, derived=False):
    return [c.value for c in res.cells if c.derived == derived and (agg is None or c.agg == agg)]


class TestExecutorDocCases:
    def test_proportion_equals_sum_over_count(self):
        _, a = _run("PROPORTION(EXIT_CODE != 0)")
        _, b = _run("COUNT(*) WHERE EXIT_CODE != 0 / COUNT(*)")
        assert math.isclose(_vals(a)[0], _vals(b)[0]) and math.isclose(_vals(a)[0], 0.5)

    def test_spearman_association_invariant_under_log1p(self):
        _, a = _run("ASSOCIATION(x, y)")
        _, b = _run("ASSOCIATION(log1p(x), log1p(y))")
        assert math.isclose(_vals(a, "SPEARMAN")[0], _vals(b, "SPEARMAN")[0], rel_tol=1e-12)
        assert not math.isclose(_vals(a, "PEARSON")[0], _vals(b, "PEARSON")[0], rel_tol=1e-6)

    def test_filter_plus_same_attribute_stratification_equals_filter(self):
        f = {"attr": "part", "role": "filter", "values": "= b"}
        _, a = _run("MEDIAN(x)", [f])
        _, b = _run("MEDIAN(x)", [f, {"attr": "part", "role": "partition-key", "values": "each"}])
        assert _vals(a) == _vals(b)


class TestExecutorFunctions:
    def test_quantile(self):
        _, r = _run("QUANTILE(x, 0.75)")
        lf, _ = _lf()
        assert math.isclose(_vals(r)[0], lf.select(pl.col("x").quantile(0.75, interpolation="linear")).collect().item())

    def test_logit_of_proportion(self):
        _, r = _run("LOGIT(PROPORTION(EXIT_CODE != 0))")
        assert math.isclose(_vals(r)[0], 0.0, abs_tol=1e-12)

    def test_share_vector_sums_to_one_per_cell(self):
        _, r = _run("PROPORTION(EXIT_CODE = each)", [{"attr": "part", "role": "partition-key", "values": "each"}])
        by_cell = {}
        for c in r.cells:
            by_cell.setdefault(c.key[0], 0.0)
            by_cell[c.key[0]] += c.value
        assert by_cell and all(math.isclose(v, 1.0) for v in by_cell.values())

    def test_depicted_roots(self):
        for root in ("DISTRIBUTION(x)", "FUNCTION(y ~ x)", "log1p(x)", "DISTRIBUTION(STANDARDIZE(x), y)"):
            _, r = _run(root)
            assert r.status == "depicted" and r.depicted["columns"]

    def test_durations_in_seconds(self):
        _, r = _run("MAX(wait)")
        assert _vals(r) == [300.0]

    def test_p_is_model_estimated(self):
        from campsite.campsite_lib.extract.verify.executor import Unsupported
        with pytest.raises(Unsupported) as e:
            _run("P(EXIT_CODE != 0)")
        assert e.value.code == "model_estimated_unsupported"
        _, r = _run("P(EXIT_CODE != 0)", models=[{"family": "bayesian_binomial"}])
        assert math.isclose(_vals(r)[0], (100 + 1) / (200 + 2))

    def test_p_of_a_column_is_a_model_prediction(self):
        from campsite.campsite_lib.extract.verify.executor import Unsupported
        with pytest.raises(Unsupported) as e:
            _run("P(wait)", models=[{"family": "logistic_regression"}])
        assert e.value.code == "model_prediction_unsupported"
        with pytest.raises(Unsupported) as e:
            _run("P(wait)")
        assert e.value.code == "unsupported_function"

    def test_regression_root_without_fitter(self):
        from campsite.campsite_lib.extract.verify.executor import Unsupported
        with pytest.raises(Unsupported) as e:
            _run("SLOPE(y ~ x)", models=[{"family": "robust_regression"}])
        assert e.value.code == "model_estimated_unsupported"
        _, r = _run("SLOPE(y ~ x)", models=[{"family": "linear_model"}])
        assert r.status == "ok"

    def test_unknown_column_and_prose(self):
        from campsite.campsite_lib.extract.verify.executor import Unsupported
        for root, code in [("MEDIAN(nope)", "unknown_column"), ("MEDIAN(MEAN(x))", "nested_aggregate")]:
            with pytest.raises(Unsupported) as e:
                _run(root)
            assert e.value.code == code


class TestExecutorRoles:
    def test_contrast_arms_cb16_orientation(self):
        _, r = _run("MEDIAN(x)", [{"attr": "part", "role": "contrast-arm", "values": "{a, COMPLEMENT}"}])
        prim = {dict(c.key)["arm"]: c.value for c in r.cells if not c.derived}
        diffs = {c.orientation: c.value for c in r.cells if c.derived and c.kind == "difference"}
        assert math.isclose(diffs["primary"], prim["a"] - prim["COMPLEMENT"])
        assert math.isclose(diffs["reversed"], -diffs["primary"])

    def test_arm_label_unresolved(self):
        _, r = _run("MEDIAN(x)", [{"attr": "part", "role": "contrast-arm", "values": "{top_decile, COMPLEMENT}"}])
        assert r.status == "unexecutable" and r.reason == "arm_label_unresolved"

    def test_filter_label_unresolved(self):
        _, r = _run("MEDIAN(x)", [{"attr": "part", "role": "filter", "values": "part = zzz"}])
        assert r.reason == "filter_label_unresolved"

    def test_top_filter(self):                                    # CB-11: attr IN TOP(k, BY agg)
        _, a = _run("MEDIAN(x)", [{"attr": "part", "role": "filter", "values": "part = a"}])
        for v in ("part IN TOP(1, BY COUNT(*))", "top_1_by_record_count", "part IN TOP(0.25, BY COUNT(*))"):
            _, b = _run("MEDIAN(x)", [{"attr": "part", "role": "filter", "values": v}])
            assert _vals(a) == _vals(b), v
        _, c = _run("COUNT(*)", [{"attr": "part", "role": "filter", "values": "part IN TOP(1, BY MEAN(x))"}])
        lf, _ = _lf()
        best = lf.group_by("part").agg(pl.col("x").mean()).sort("x", descending=True).collect()["part"][0]
        assert _vals(c) == [float(lf.filter(pl.col("part") == best).select(pl.len()).collect().item())]

    def test_unit_change_grain(self):
        _, r = _run("COUNT(*)", [{"attr": "ts", "role": "unit-change", "values": "day"}])
        assert len(_vals(r)) == len({(datetime(2026, 1, 1) + timedelta(hours=7 * i)).date() for i in range(200)})
        assert sum(_vals(r)) == 200

    def test_cross_is_multi_key_grouping(self):
        _, r = _run("COUNT(*)", [{"cross": [{"attr": "part", "role": "partition-key", "values": "each"},
                                            {"attr": "ts", "role": "unit-change", "values": "month"}]}])
        assert all(len(c.key) == 2 for c in r.cells) and sum(_vals(r)) == 200

    def test_outer_arm_against_each_level(self):
        _, r = _run("MEDIAN(x)", [{"attr": "part", "role": "partition-key", "values": "each as $a"},
                                  {"attr": "part", "role": "contrast-arm-outer", "values": "{a, $a}"}])
        assert r.status == "ok" and any(c.derived for c in r.cells)

    def test_aggregate_arms(self):
        _, r = _run("x", [{"attr": "x", "role": "contrast-arm", "values": "{MAX(x), QUANTILE(x, 0.75)}"}])
        lf, _ = _lf()
        mx = lf.select(pl.col("x").max()).collect().item()
        q3 = lf.select(pl.col("x").quantile(0.75, interpolation="linear")).collect().item()
        ratios = [c.value for c in r.cells if c.kind == "ratio" and c.orientation == "primary"]
        assert ratios and math.isclose(ratios[0], mx / q3)

    def test_nonmissing_filter(self):                             # CB-11: NONMISSING(attr) = True
        for v in ("nonmissing", "NONMISSING(part) = True"):
            q, r = _run("COUNT(*)", [{"attr": "part", "role": "filter", "values": v}])
            assert not q.unsupported and _vals(r) == [200.0], v
        q, r = _run("MEDIAN(x)", [{"attr": "part", "role": "filter", "values": "NONMISSING(part) = False"}])
        assert r.reason == "filter_label_unresolved"

    def test_prose_value_is_unsupported(self):
        q, _ = _run("COUNT(*)", [{"attr": "part", "role": "contrast-arm", "values": ["highest-risk host", "ALL"]}])
        assert q.unsupported and q.unsupported[0].reason == "unsupported_predicate"

    @pytest.mark.parametrize("legacy,cb11", [
        ([{"attr": "part", "role": "filter", "values": "{a, b}"}],
         [{"attr": "part", "role": "filter", "values": "part IN {a, b}"}]),
        ([{"attr": "part", "role": "filter", "values": "= b"}, {"attr": "part", "role": "partition-key", "values": "each"}],
         [{"attr": "part", "role": "filter", "values": "part = b"},
          {"attr": "part", "role": "partition-key", "values": "EACH(part)"}]),
        ([{"attr": "x", "role": "contrast-arm", "values": "{>= 10, < 10}"}],
         [{"attr": "x", "role": "contrast-arm", "values": ["x >= 10", "x < 10"]}]),
        ([{"attr": "part", "role": "contrast-arm", "values": "{a, COMPLEMENT}"}],
         [{"attr": "part", "role": "contrast-arm", "values": ["part = a", "COMPLEMENT"]}]),
        ([{"attr": "part", "role": "partition-key", "values": "each as $a"},
          {"attr": "part", "role": "contrast-arm-outer", "values": "{a, $a}"}],
         [{"attr": "part", "role": "partition-key", "values": "EACH(part) AS $a"},
          {"attr": "part", "role": "contrast-arm-outer", "values": ["part = a", "$a"]}]),
    ])
    def test_cb11_equals_legacy(self, legacy, cb11):              # same cells, same labels
        _, a = _run("MEDIAN(x)", legacy)
        _, b = _run("MEDIAN(x)", cb11)
        assert a.status == b.status == "ok"
        assert sorted((c.key, c.agg, c.value) for c in a.cells) == sorted((c.key, c.agg, c.value) for c in b.cells)


class TestRootEquivalence:
    def test_equivalent_spellings(self):
        from campsite.campsite_lib.extract.verify.executor import roots_equivalent
        lf, schema = _lf()
        out = roots_equivalent("PROPORTION(EXIT_CODE != 0)", "COUNT(*) WHERE EXIT_CODE != 0 / COUNT(*)",
                               [{"attr": "part", "role": "partition-key", "values": "each"}], lf, schema)
        assert out["equivalent"] is True

    def test_coincidence_guard(self):
        from campsite.campsite_lib.extract.verify.executor import roots_equivalent
        lf, schema = _lf()
        assert roots_equivalent("MEDIAN(x)", "MEAN(x)", [], lf, schema)["equivalent"] is False
