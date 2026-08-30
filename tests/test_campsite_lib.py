"""Tests for the Campsite Python backend."""

import pytest
import json


class TestIRParser:
    """Tests for the hypothesis IR parser."""

    def test_parse_simple_expectation(self):
        """Conditional expr (WHERE clause) as quantity — E[...] removed from grammar."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (y = 1) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["type"] == "comparison"
        qty = d["event"]["quantity"]
        assert qty["type"] == "conditioned_expr"
        assert qty["expr"]["type"] == "attr"
        assert qty["expr"]["name"] == "x"
        assert qty["predicate"]["attr"] == "y"
        assert qty["predicate"]["comparator"] == "="
        assert qty["predicate"]["value"] == 1.0
        assert d["event"]["comparator"] == ">"
        assert d["event"]["referent"]["value"] == 0.0

    def test_parse_contrast(self):
        """Binary of two conditioned exprs — replaces former E[...] contrast."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("(x WHERE (g = 1)) - (x WHERE (g = 0)) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["quantity"]["type"] == "binary"
        assert d["event"]["quantity"]["lhs"]["type"] == "conditioned_expr"
        assert d["event"]["quantity"]["rhs"]["type"] == "conditioned_expr"
        assert d["event"]["quantity"]["op"] == "-"

    def test_parse_rv(self):
        """Distribution wrapping a conditioned expr: Distribution(x WHERE (y = 1)) BETWEEN (0, 1)."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("Distribution(x WHERE (y = 1)) BETWEEN (0, 1)")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["quantity"]["type"] == "distribution"
        assert d["event"]["quantity"]["expr"]["type"] == "conditioned_expr"
        assert d["event"]["quantity"]["expr"]["expr"]["type"] == "attr"
        assert d["event"]["comparator"] == "BETWEEN"
        assert d["event"]["referent"]["value"] == [0.0, 1.0]

    def test_parse_string_predicate(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis('salary WHERE (dept = "Engineering") > 50000')
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        qty = d["event"]["quantity"]
        assert qty["type"] == "conditioned_expr"
        assert qty["predicate"]["value"] == "Engineering"
        assert d["event"]["referent"]["value"] == 50000.0

    def test_parse_boolean_predicate(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("(failure WHERE (flag = true)) / (failure WHERE (flag = false)) > 1")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["quantity"]["type"] == "binary"
        assert d["event"]["quantity"]["lhs"]["type"] == "conditioned_expr"
        assert d["event"]["quantity"]["rhs"]["type"] == "conditioned_expr"
        assert d["event"]["quantity"]["lhs"]["predicate"]["value"] is True
        assert d["event"]["quantity"]["rhs"]["predicate"]["value"] is False
        assert d["event"]["quantity"]["op"] == "/"

    def test_parse_conjunction_predicate(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (a = 1 ^ b = 2) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        pred = d["event"]["quantity"]["predicate"]
        assert pred["type"] == "predicate"
        assert pred["kind"] == "conjunction"
        assert pred["lhs"]["attr"] == "a"
        assert pred["lhs"]["value"] == 1.0
        assert pred["rhs"]["attr"] == "b"
        assert pred["rhs"]["value"] == 2.0

    def test_parse_triple_conjunction_predicate(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (a = 1 ^ b = 2 ^ c = 3) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        pred = d["event"]["quantity"]["predicate"]
        assert pred["kind"] == "conjunction"
        # Left-associative: (a=1 ^ b=2) ^ c=3
        assert pred["lhs"]["kind"] == "conjunction"
        assert pred["lhs"]["lhs"]["attr"] == "a"
        assert pred["lhs"]["rhs"]["attr"] == "b"
        assert pred["rhs"]["attr"] == "c"

    def test_parse_disjunction_predicate(self):
        """Disjunction predicate: x WHERE (a = 1 v b = 2) > 0."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (a = 1 v b = 2) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        pred = d["event"]["quantity"]["predicate"]
        assert pred["type"] == "predicate"
        assert pred["kind"] == "disjunction"
        assert pred["lhs"]["attr"] == "a"
        assert pred["lhs"]["value"] == 1.0
        assert pred["rhs"]["attr"] == "b"
        assert pred["rhs"]["value"] == 2.0

    def test_parse_attr_var_predicate(self):
        """Attribute variable as predicate value: x WHERE (threshold = cutoff) > 0."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (threshold = cutoff) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        pred = d["event"]["quantity"]["predicate"]
        assert pred["attr"] == "threshold"
        assert pred["comparator"] == "="
        assert pred["value"]["type"] == "attr"
        assert pred["value"]["name"] == "cutoff"

    def test_parse_func_predicate(self):
        """Function call as predicate value: x WHERE (salary > AVG(salary)) > 0."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (salary > AVG(salary)) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        pred = d["event"]["quantity"]["predicate"]
        assert pred["attr"] == "salary"
        assert pred["comparator"] == ">"
        assert pred["value"]["type"] == "func"
        assert pred["value"]["name"] == "AVG"

    def test_parse_binary_predicate_value(self):
        """Binary expression as predicate value: x WHERE (val > baseline + 10) > 0."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (val > baseline + 10) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        pred = d["event"]["quantity"]["predicate"]
        assert pred["attr"] == "val"
        assert pred["comparator"] == ">"
        assert pred["value"]["type"] == "binary"
        assert pred["value"]["lhs"]["type"] == "attr"
        assert pred["value"]["lhs"]["name"] == "baseline"
        assert pred["value"]["op"] == "+"
        assert pred["value"]["rhs"] == 10.0

    def test_parse_extract_in_predicate(self):
        """Extract as predicate value: x WHERE (coeff > p_value(m([], []))) > 0."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (coeff > p_value(m([], []))) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        pred = d["event"]["quantity"]["predicate"]
        assert pred["attr"] == "coeff"
        assert pred["comparator"] == ">"
        assert pred["value"]["type"] == "extract"
        assert pred["value"]["extract_type"] == "p_value"
        assert pred["value"]["model"]["ident"] == "m"

    def test_parse_extract(self):
        """Extract as top-level quantity: p_value(linear_model([X], [Y])) > 0."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("p_value(linear_model([X], [Y])) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["quantity"]["type"] == "extract"
        assert d["event"]["quantity"]["extract_type"] == "p_value"
        assert d["event"]["quantity"]["model"]["ident"] == "linear_model"
        assert d["event"]["quantity"]["model"]["predictors"][0]["name"] == "X"
        assert d["event"]["quantity"]["model"]["outcomes"][0]["name"] == "Y"

    def test_parse_expr_with_predicate_func(self):
        """func_call with WHERE predicate: AVG(salary) WHERE (dept = "eng")."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis('AVG(salary) WHERE (dept = "eng") > 50000')
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["type"] == "comparison"
        qty = d["event"]["quantity"]
        assert qty["type"] == "conditioned_expr"
        assert qty["expr"]["type"] == "func"
        assert qty["expr"]["name"] == "AVG"
        assert qty["predicate"]["attr"] == "dept"
        assert qty["predicate"]["comparator"] == "="
        assert qty["predicate"]["value"] == "eng"
        assert d["event"]["comparator"] == ">"
        assert d["event"]["referent"]["value"] == 50000.0

    def test_parse_expr_with_predicate_var(self):
        """attr var with WHERE predicate: salary WHERE (age > 30)."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("salary WHERE (age > 30) > 50000")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        qty = d["event"]["quantity"]
        assert qty["type"] == "conditioned_expr"
        assert qty["expr"]["type"] == "attr"
        assert qty["expr"]["name"] == "salary"
        assert qty["predicate"]["attr"] == "age"
        assert qty["predicate"]["comparator"] == ">"
        assert qty["predicate"]["value"] == 30.0

    def test_parse_expr_without_predicate_regression(self):
        """Plain expr without predicate should still work."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("salary > 50000")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["type"] == "comparison"
        assert d["event"]["quantity"]["type"] == "attr"
        assert d["event"]["quantity"]["name"] == "salary"

    def test_parse_thorn_unspecified_comparator(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (a = 1) \u16A6 5")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["type"] == "comparison"
        assert d["event"]["quantity"]["type"] == "conditioned_expr"
        assert d["event"]["comparator"] == "\u16A6"
        assert d["event"]["referent"]["value"] == 5.0

    def test_parse_thorn_unspecified_referent(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (a = 1) > \u16A6")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["type"] == "comparison"
        assert d["event"]["quantity"]["type"] == "conditioned_expr"
        assert d["event"]["comparator"] == ">"
        assert d["event"]["referent"]["type"] == "unspecified"

    def test_parse_error_returns_error_node(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("invalid hypothesis string without structure")
        assert parse_result.is_partial
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["type"] == "error"
        assert "Parse error" in d["event"]["message"]

    # -- New grammar feature tests --

    def test_parse_simple_expectation_no_predicate(self):
        """Plain attribute quantity — E[x] removed from grammar; use plain attr."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x > 5")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["event"]["quantity"]["type"] == "attr"
        assert d["event"]["quantity"]["name"] == "x"
        assert d["event"]["comparator"] == ">"
        assert d["event"]["referent"]["value"] == 5.0

    def test_parse_hypothesis_across(self):
        """Hypothesis with ACROSS EACH(attr) partition."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("salary > 50000 ACROSS EACH(department)")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["event"]["type"] == "comparison"
        assert d["across_partition"]["type"] == "each_partition"
        assert d["across_partition"]["grouping_key"]["attr"] == "department"
        assert d["within_partition"] is None

    def test_parse_hypothesis_within(self):
        """Hypothesis with WITHIN EACH(attr) partition."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("salary > 50000 WITHIN EACH(region)")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["within_partition"]["type"] == "each_partition"
        assert d["within_partition"]["grouping_key"]["attr"] == "region"
        assert d["across_partition"] is None

    def test_parse_hypothesis_across_within(self):
        """Hypothesis with ACROSS EACH(dept) WITHIN EACH(region) partitions."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("salary > 50000 ACROSS EACH(dept) WITHIN EACH(region)")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "hypothesis"
        assert d["across_partition"]["type"] == "each_partition"
        assert d["across_partition"]["grouping_key"]["attr"] == "dept"
        assert d["within_partition"]["type"] == "each_partition"
        assert d["within_partition"]["grouping_key"]["attr"] == "region"

    def test_parse_partition_with_pred(self):
        """Partition with a WHERE predicate: ACROSS EACH(dept) WHERE dept > 10."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("salary > 50000 ACROSS EACH(dept) WHERE dept > 10")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        part = d["across_partition"]
        assert part["type"] == "each_partition"
        assert part["grouping_key"]["attr"] == "dept"
        assert part["pred"]["type"] == "predicate"
        assert part["pred"]["kind"] == "comparison"
        assert part["pred"]["attr"] == "dept"
        assert part["pred"]["comparator"] == ">"
        assert part["pred"]["value"] == 10.0

    def test_parse_cross_partition(self):
        """Cross partition: ACROSS EACH(dept) X EACH(region)."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("salary > 50000 ACROSS EACH(dept) X EACH(region)")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        part = d["across_partition"]
        assert part["type"] == "cross_partition"
        assert part["lhs"]["type"] == "each_partition"
        assert part["lhs"]["grouping_key"]["attr"] == "dept"
        assert part["rhs"]["type"] == "each_partition"
        assert part["rhs"]["grouping_key"]["attr"] == "region"

    def test_parse_rv_with_expr(self):
        """Distribution wrapping a plain expression: Distribution(salary) BETWEEN (0, 100)."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("Distribution(salary) BETWEEN (0, 100)")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["event"]["quantity"]["type"] == "distribution"
        assert d["event"]["quantity"]["expr"]["type"] == "attr"
        assert d["event"]["quantity"]["expr"]["name"] == "salary"

    def test_parse_referent_func(self):
        """Function call as referent: salary > AVG(baseline)."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("salary > AVG(baseline)")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["event"]["referent"]["type"] == "func"
        assert d["event"]["referent"]["name"] == "AVG"
        assert len(d["event"]["referent"]["args"]) == 1

    def test_parse_binary_expr_chain(self):
        """Binary expression chain: AVG(x) + AVG(y) > 0."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("AVG(x) + AVG(y) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        qty = d["event"]["quantity"]
        assert qty["type"] == "binary"
        assert qty["lhs"]["type"] == "func"
        assert qty["lhs"]["name"] == "AVG"
        assert qty["op"] == "+"
        assert qty["rhs"]["type"] == "func"
        assert qty["rhs"]["name"] == "AVG"

    def test_parse_quantile_func(self):
        """QUANTILE function is recognized."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("QUANTILE(salary) > 0.5")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["event"]["quantity"]["type"] == "func"
        assert d["event"]["quantity"]["name"] == "QUANTILE"

    def test_parse_nested_conditioned_expr_in_expectation(self):
        """Nested conditioned exprs with outer WHERE (no E[...]):
        ((salary WHERE (dept="eng")) - (salary WHERE (dept="sci"))) WHERE (year > 2020) > 0."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis(
            '((salary WHERE (dept = "eng")) - (salary WHERE (dept = "sci"))) WHERE (year > 2020) > 0'
        )
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        qty = d["event"]["quantity"]
        assert qty["type"] == "conditioned_expr"
        assert qty["predicate"]["attr"] == "year"
        assert qty["predicate"]["comparator"] == ">"
        subject = qty["expr"]
        assert subject["type"] == "binary"
        assert subject["op"] == "-"

    def test_parse_let_subject_ref(self):
        """LET SUBJECT @s.name can be referenced inside the body."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("LET SUBJECT @s.foo := salary IN @s.foo > 50000")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "bound_hypothesis"
        assert d["bindings"][0]["name"] == "@s.foo"
        assert d["body"]["event"]["quantity"]["type"] == "subject_ref"
        assert d["body"]["event"]["quantity"]["name"] == "@s.foo"

    def test_parse_let_expr_ref(self):
        """LET EXPR @e.name can be referenced inside the body."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis(
            'LET EXPR @e.bar := salary WHERE (dept = "eng") IN @e.bar > 50000'
        )
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "bound_hypothesis"
        assert d["bindings"][0]["name"] == "@e.bar"
        assert d["body"]["event"]["quantity"]["type"] == "expr_ref"
        assert d["body"]["event"]["quantity"]["name"] == "@e.bar"

    def test_parse_let_predicate_ref(self):
        """LET PREDICATE @p.name can be referenced inside a WHERE clause."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis(
            'LET PREDICATE @p.cond := dept = "eng" IN salary WHERE (@p.cond) > 50000'
        )
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["type"] == "bound_hypothesis"
        assert d["bindings"][0]["name"] == "@p.cond"
        qty = d["body"]["event"]["quantity"]
        assert qty["type"] == "conditioned_expr"
        assert qty["predicate"]["type"] == "predicate_ref"
        assert qty["predicate"]["name"] == "@p.cond"

    def test_parse_paren_grouped_subject(self):
        """Grouping parens with WHERE predicate:
        (AVG(x) + MAX(y)) WHERE (z > 5) > 0."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("(AVG(x) + MAX(y)) WHERE (z > 5) > 0")
        assert parse_result.errors == []
        d = hypothesis_to_dict(parse_result.hypothesis)

        qty = d["event"]["quantity"]
        assert qty["type"] == "conditioned_expr"
        assert qty["predicate"]["attr"] == "z"
        # The subject is a binary expr inside grouping parens
        assert qty["expr"]["type"] == "binary"
        assert qty["expr"]["lhs"]["type"] == "func"
        assert qty["expr"]["lhs"]["name"] == "AVG"
        assert qty["expr"]["rhs"]["type"] == "func"
        assert qty["expr"]["rhs"]["name"] == "MAX"

    def test_parse_let_bound_with_string_predicate_and_thorn_unit_series(self):
        """Complex LET block with a string-valued predicate filter and ᚦ(...) BY EACH(...)."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        ir = (
            'LET EXPR @e.fail_rate := ((COUNT(*) WHERE EXIT_CODE != 0) / COUNT(*)); '
            'EXPR @e.disc_rate := @e.fail_rate WHERE ALLOCATION_AWARD_CATEGORY = "Discretionary"; '
            'EXPR @e.gap := ᚦ(@e.fail_rate, @e.disc_rate) BY EACH(ALLOCATION_AWARD_CATEGORY); '
            'EXPR @e.max_gap := MAX(@e.gap); '
            'PREDICATE @p.exceeds := @e.max_gap >= 0.02 '
            'IN (posterior_probability(bayesian_binomial([ALLOCATION_AWARD_CATEGORY], [EXIT_CODE])) '
            'WHERE @p.exceeds) > 0.80'
        )
        result = parse_hypothesis(ir)
        assert result.errors == [], result.errors
        d = hypothesis_to_dict(result.hypothesis)
        assert d["type"] == "bound_hypothesis"
        assert len(d["bindings"]) == 5
        assert d["body"]["event"]["comparator"] == ">"


class TestSICheckers:
    """Tests for the canonical field semantic invariant checkers."""

    # -- IR Fixtures --

    SIMPLE_EXPECTATION_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {
                "type": "expectation",
                "expr": {
                    "type": "conditioned_expr",
                    "expr": {"type": "attr", "name": "x"},
                    "predicate": {"type": "predicate", "kind": "comparison", "attr": "y", "comparator": "=", "value": 1},
                },
            },
            "comparator": ">",
            "referent": {"type": "const", "value": 0},
        },
    }

    CONTRAST_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {
                "type": "contrast",
                "lhs": {
                    "type": "expectation",
                    "expr": {
                        "type": "conditioned_expr",
                        "expr": {"type": "attr", "name": "x"},
                        "predicate": {"type": "predicate", "kind": "comparison", "attr": "g", "comparator": "=", "value": 1},
                    },
                },
                "op": "-",
                "rhs": {
                    "type": "expectation",
                    "expr": {
                        "type": "conditioned_expr",
                        "expr": {"type": "attr", "name": "x"},
                        "predicate": {"type": "predicate", "kind": "comparison", "attr": "g", "comparator": "=", "value": 0},
                    },
                },
            },
            "comparator": ">",
            "referent": {"type": "const", "value": 0},
        },
    }

    RV_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {
                "type": "rv",
                "distribution": "bootstrap",
                "estimand": {
                    "type": "expectation",
                    "expr": {
                        "type": "conditioned_expr",
                        "expr": {"type": "attr", "name": "x"},
                        "predicate": {"type": "predicate", "kind": "comparison", "attr": "y", "comparator": "=", "value": 1},
                    },
                },
            },
            "comparator": "BETWEEN",
            "referent": {"type": "const", "value": [0, 1]},
        },
    }

    UNDERSPECIFIED_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {"type": "expectation", "expr": {"type": "attr", "name": "x"}},
            "comparator": "\u16A6",
            "referent": {"type": "const", "value": 5},
        },
    }

    EMPTY_EVENT_IR = {"type": "hypothesis", "event": {}}

    CONDITIONED_EVENT_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {
                "type": "expectation",
                "expr": {
                    "type": "conditioned_expr",
                    "expr": {"type": "attr", "name": "x"},
                    "predicate": {
                        "type": "predicate",
                        "kind": "conjunction",
                        "lhs": {"type": "predicate", "kind": "comparison", "attr": "a", "comparator": "=", "value": 1},
                        "rhs": {"type": "predicate", "kind": "comparison", "attr": "b", "comparator": "=", "value": 2},
                    },
                },
            },
            "comparator": ">",
            "referent": {"type": "const", "value": 5},
        },
    }

    QUANTITY_REFERENT_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {
                "type": "expectation",
                "expr": {
                    "type": "conditioned_expr",
                    "expr": {"type": "attr", "name": "x"},
                    "predicate": {"type": "predicate", "kind": "comparison", "attr": "a", "comparator": "=", "value": 1},
                },
            },
            "comparator": ">",
            "referent": {
                "type": "expectation",
                "expr": {
                    "type": "conditioned_expr",
                    "expr": {"type": "attr", "name": "x"},
                    "predicate": {"type": "predicate", "kind": "comparison", "attr": "a", "comparator": "=", "value": 0},
                },
            },
        },
    }

    # -- ComparatorChecker tests --

    def test_comparator_extracts_valid(self):
        from campsite.campsite_lib.si_checkers import ComparatorChecker

        checker = ComparatorChecker()
        result = checker.extract_from_ir(self.SIMPLE_EXPECTATION_IR)
        assert result.value == {"direction": "greater", "strictness": "strict", "polarity": "na", "form": "binary"}
        assert result.exists is True

    def test_comparator_missing_in_empty_event(self):
        from campsite.campsite_lib.si_checkers import ComparatorChecker

        checker = ComparatorChecker()
        result = checker.extract_from_ir(self.EMPTY_EVENT_IR)
        assert result.exists is False

    def test_comparator_invalid_not_in_valid_set(self):
        from campsite.campsite_lib.si_checkers import ComparatorChecker

        ir = {
            "type": "hypothesis",
            "event": {"type": "comparison", "quantity": {}, "comparator": "~~", "referent": {"value": 0}},
        }
        checker = ComparatorChecker()
        result = checker.extract_from_ir(ir)
        # Invalid operator gets unspecified decomposition
        assert result.value == {"direction": "none", "strictness": "na", "polarity": "na", "form": "unspecified"}
        assert result.exists is False

    def test_comparator_thorn_is_unspecified(self):
        """Thorn character should be extracted as unspecified decomposition."""
        from campsite.campsite_lib.si_checkers import ComparatorChecker

        checker = ComparatorChecker()
        result = checker.extract_from_ir(self.UNDERSPECIFIED_IR)
        assert result.value == {"direction": "none", "strictness": "na", "polarity": "na", "form": "unspecified"}
        assert result.exists is True

    def test_comparator_existence_violation_on_missing(self):
        from campsite.campsite_lib.si_checkers import ComparatorChecker

        checker = ComparatorChecker()
        violations = checker.check(ir=self.EMPTY_EVENT_IR)
        ids = [v.invariantID for v in violations]
        assert "comparator-EX-IR" in ids

    def test_comparator_no_violation_on_valid(self):
        from campsite.campsite_lib.si_checkers import ComparatorChecker

        checker = ComparatorChecker()
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR)
        ex_violations = [v for v in violations if "EX-IR" in v.invariantID and "comparator" in v.invariantID]
        assert len(ex_violations) == 0

    # -- RefTypeChecker tests --

    def test_referent_extracts_constant(self):
        """Const referent should be categorized as 'threshold'."""
        from campsite.campsite_lib.si_checkers import RefTypeChecker

        checker = RefTypeChecker()
        result = checker.extract_from_ir(self.SIMPLE_EXPECTATION_IR)
        assert result.value == "threshold"
        assert result.exists is True

    def test_referent_extracts_absent_for_unspecified(self):
        """Unspecified referent should be categorized as 'absent'."""
        from campsite.campsite_lib.si_checkers import RefTypeChecker

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "attr", "name": "x"},
                "comparator": ">",
                "referent": {"type": "unspecified"},
            },
        }
        checker = RefTypeChecker()
        result = checker.extract_from_ir(ir)
        assert result.value == "absent"
        assert result.exists is True

    def test_referent_extracts_absent_for_none(self):
        """None referent should be categorized as 'absent'."""
        from campsite.campsite_lib.si_checkers import RefTypeChecker

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "attr", "name": "x"},
                "comparator": ">",
                "referent": None,
            },
        }
        checker = RefTypeChecker()
        result = checker.extract_from_ir(ir)
        assert result.value == "absent"
        assert result.exists is True

    def test_referent_extracts_computed(self):
        """Func-call referent should be categorized as 'computed'."""
        from campsite.campsite_lib.si_checkers import RefTypeChecker

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "attr", "name": "x"},
                "comparator": ">",
                "referent": {"type": "func", "name": "MEAN", "args": [{"type": "attr", "name": "x"}]},
            },
        }
        checker = RefTypeChecker()
        result = checker.extract_from_ir(ir)
        assert result.value == "computed"
        assert result.exists is True

    # -- QtyTypeChecker tests --

    FUNC_AGG_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {"type": "func", "name": "AVG", "args": [{"type": "attr", "name": "x"}]},
            "comparator": ">",
            "referent": {"type": "const", "value": 0},
        },
    }

    BINARY_DIFF_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {
                "type": "binary",
                "lhs": {"type": "conditioned_expr", "expr": {"type": "attr", "name": "x"}, "predicate": {"type": "predicate", "kind": "comparison", "attr": "g", "comparator": "=", "value": 1, "lhs": None, "rhs": None}},
                "op": "-",
                "rhs": {"type": "conditioned_expr", "expr": {"type": "attr", "name": "x"}, "predicate": {"type": "predicate", "kind": "comparison", "attr": "g", "comparator": "=", "value": 0, "lhs": None, "rhs": None}},
            },
            "comparator": ">",
            "referent": {"type": "const", "value": 0},
        },
    }

    STDDEV_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {"type": "func", "name": "STDDEV", "args": [{"type": "attr", "name": "x"}]},
            "comparator": ">",
            "referent": {"type": "const", "value": 0},
        },
    }

    def test_quantity_type_level(self):
        """AVG func \u2192 'level'."""
        from campsite.campsite_lib.si_checkers import QtyTypeChecker

        checker = QtyTypeChecker()
        result = checker.extract_from_ir(self.FUNC_AGG_IR)
        assert result.value == "level"

    def test_quantity_type_diff_contrast(self):
        """Binary '-' expression \u2192 'diff-contrast'."""
        from campsite.campsite_lib.si_checkers import QtyTypeChecker

        checker = QtyTypeChecker()
        result = checker.extract_from_ir(self.BINARY_DIFF_IR)
        assert result.value == "diff-contrast"

    def test_quantity_type_distribution(self):
        """Bare conditioned_expr (no aggregate) \u2192 'distribution'."""
        from campsite.campsite_lib.si_checkers import QtyTypeChecker

        checker = QtyTypeChecker()
        result = checker.extract_from_ir(self.SIMPLE_EXPECTATION_IR)
        assert result.value == "distribution"

    def test_quantity_type_malformed_on_error_node(self):
        """Error node in quantity \u2192 malformed, exists=False."""
        from campsite.campsite_lib.si_checkers import QtyTypeChecker

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "error", "boundary": "quantity", "message": "bad qty"},
                "comparator": ">",
                "referent": {"type": "const", "value": 0},
            },
        }
        checker = QtyTypeChecker()
        result = checker.extract_from_ir(ir)
        assert result.exists is False
        assert result.metadata.get("malformed") is True

    # -- ConditionsChecker tests --

    def test_conditions_extracts_predicates(self):
        from campsite.campsite_lib.si_checkers import ConditionsChecker

        checker = ConditionsChecker()
        result = checker.extract_from_ir(self.SIMPLE_EXPECTATION_IR)
        assert result.exists is True
        assert len(result.value) == 1
        assert result.value[0]["attr"] == "y"
        assert result.value[0]["role"] == "filter"

    def test_conditions_contrast_predicates(self):
        from campsite.campsite_lib.si_checkers import ConditionsChecker

        checker = ConditionsChecker()
        result = checker.extract_from_ir(self.CONTRAST_IR)
        assert result.exists is True
        assert len(result.value) == 2
        # g appears on both arms → filter (canonical binding rule)
        roles = {c["attr"]: c["role"] for c in result.value}
        assert roles["g"] == "filter"

    def test_conditions_no_predicates(self):
        from campsite.campsite_lib.si_checkers import ConditionsChecker

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "expectation", "expr": {"type": "attr", "name": "x"}},
                "comparator": ">",
                "referent": {"type": "const", "value": 0},
            },
        }
        checker = ConditionsChecker()
        result = checker.extract_from_ir(ir)
        assert result.exists is False
        assert result.value == []

    def test_conditions_no_existence_violation(self):
        """Conditions are optional -- absence should not generate a violation."""
        from campsite.campsite_lib.si_checkers import ConditionsChecker

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "expectation", "expr": {"type": "attr", "name": "x"}},
                "comparator": ">",
                "referent": {"type": "const", "value": 0},
            },
        }
        checker = ConditionsChecker()
        violations = checker.check(ir=ir)
        ex_violations = [v for v in violations if "EX-" in v.invariantID]
        assert len(ex_violations) == 0

    def test_conditions_includes_compound_predicates(self):
        """Compound predicate should produce all constituent conditions."""
        from campsite.campsite_lib.si_checkers import ConditionsChecker

        checker = ConditionsChecker()
        result = checker.extract_from_ir(self.CONDITIONED_EVENT_IR)
        attrs = [c["attr"] for c in result.value]
        assert "a" in attrs
        assert "b" in attrs

    def test_conditions_across_partition(self):
        """ACROSS partition attrs should get partition-key role."""
        from campsite.campsite_lib.si_checkers import ConditionsChecker

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "expectation", "expr": {"type": "attr", "name": "x"}},
                "comparator": ">",
                "referent": {"type": "const", "value": 0},
            },
            "across_partition": {"type": "partition", "attr": "dept", "pred": None},
        }
        checker = ConditionsChecker()
        result = checker.extract_from_ir(ir)
        assert result.exists is True
        roles = {c["attr"]: c["role"] for c in result.value}
        assert roles["dept"] == "partition-key"

    def test_conditions_within_partition(self):
        """WITHIN partition attrs should get stratification-key role."""
        from campsite.campsite_lib.si_checkers import ConditionsChecker

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "expectation", "expr": {"type": "attr", "name": "x"}},
                "comparator": ">",
                "referent": {"type": "const", "value": 0},
            },
            "within_partition": {"type": "partition", "attr": "region", "pred": None},
        }
        checker = ConditionsChecker()
        result = checker.extract_from_ir(ir)
        assert result.exists is True
        roles = {c["attr"]: c["role"] for c in result.value}
        assert roles["region"] == "stratification-key"

    # -- UncertaintyTypeChecker tests --

    def test_uncertainty_type_none(self):
        """AVG aggregate with no uncertainty → 'none'."""
        from campsite.campsite_lib.si_checkers import UncertaintyTypeChecker

        checker = UncertaintyTypeChecker()
        result = checker.extract_from_ir(self.FUNC_AGG_IR)
        assert result.value == "none"

    def test_uncertainty_type_derived(self):
        """STDDEV func → 'derived'."""
        from campsite.campsite_lib.si_checkers import UncertaintyTypeChecker

        checker = UncertaintyTypeChecker()
        result = checker.extract_from_ir(self.STDDEV_IR)
        assert result.value == "derived"

    # -- Pairwise check tests (using nl_values dict) --

    def test_pairwise_comparator_match(self):
        from campsite.campsite_lib.si_checkers import ComparatorChecker, ExtractedValue, decompose_comparator

        checker = ComparatorChecker()
        nl_values = {"comparator": ExtractedValue(value=decompose_comparator(">"), exists=True)}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw_violations) == 0

    def test_pairwise_comparator_mismatch(self):
        from campsite.campsite_lib.si_checkers import ComparatorChecker, ExtractedValue, decompose_comparator

        checker = ComparatorChecker()
        nl_values = {"comparator": ExtractedValue(value=decompose_comparator("<"), exists=True)}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID]
        # Direction sub-field mismatch: less vs greater
        assert len(pw_violations) == 1
        assert pw_violations[0].invariantID == "comparator.direction-PW-NLIR"
        assert pw_violations[0].expected == "less"
        assert pw_violations[0].observed == "greater"

    def test_pairwise_skipped_when_source_missing(self):
        from campsite.campsite_lib.si_checkers import ComparatorChecker, ExtractedValue

        checker = ComparatorChecker()
        nl_values = {"comparator": ExtractedValue(value=None, exists=False)}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-" in v.invariantID]
        assert len(pw_violations) == 0

    # -- Pairwise with nl_values dict --

    def test_pairwise_referent_match(self):
        """NL 'threshold' should match IR 'threshold'."""
        from campsite.campsite_lib.si_checkers import RefTypeChecker, ExtractedValue

        checker = RefTypeChecker()
        nl_values = {"ref.type": ExtractedValue(value="threshold", exists=True)}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw_violations) == 0

    def test_pairwise_referent_mismatch(self):
        """NL 'computed' should NOT match IR 'threshold'."""
        from campsite.campsite_lib.si_checkers import RefTypeChecker, ExtractedValue

        checker = RefTypeChecker()
        nl_values = {"ref.type": ExtractedValue(value="computed", exists=True)}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw_violations) >= 1

    def test_pairwise_uncertainty_match(self):
        """NL 'derived' should match IR 'derived'."""
        from campsite.campsite_lib.si_checkers import UncertaintyTypeChecker, ExtractedValue

        checker = UncertaintyTypeChecker()
        nl_values = {"qty.uncertainty.type": ExtractedValue(value="derived", exists=True)}
        violations = checker.check(ir=self.STDDEV_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw_violations) == 0

    def test_pairwise_uncertainty_mismatch(self):
        """NL 'derived' should NOT match IR 'none'."""
        from campsite.campsite_lib.si_checkers import UncertaintyTypeChecker, ExtractedValue

        checker = UncertaintyTypeChecker()
        nl_values = {"qty.uncertainty.type": ExtractedValue(value="derived", exists=True)}
        violations = checker.check(ir=self.FUNC_AGG_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw_violations) == 1

    # ConditionsChecker -- pairwise with role-aware records

    def test_pairwise_conditions_both_dicts_match(self):
        """Two record lists with same attrs and matching roles should match."""
        from campsite.campsite_lib.si_checkers import ConditionsChecker, ExtractedValue

        checker = ConditionsChecker()
        nl_values = {"conditions": ExtractedValue(
            value=[
                {"attr": "b", "role": "filter", "values": "2", "ordered": False},
                {"attr": "a", "role": "filter", "values": "1", "ordered": False},
            ],
            exists=True,
        )}
        violations = checker.check(ir=self.CONDITIONED_EVENT_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw_violations) == 0

    def test_pairwise_conditions_attr_mismatch(self):
        """Different attrs should produce MISSING violations."""
        from campsite.campsite_lib.si_checkers import ConditionsChecker, ExtractedValue

        checker = ConditionsChecker()
        nl_values = {"conditions": ExtractedValue(
            value=[{"attr": "z", "role": "filter", "values": "9", "ordered": False}],
            exists=True,
        )}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID or "MISSING" in v.invariantID]
        assert len(pw_violations) >= 1

    def test_pairwise_conditions_role_mismatch(self):
        """Same attr with different roles should produce role violation."""
        from campsite.campsite_lib.si_checkers import ConditionsChecker, ExtractedValue

        checker = ConditionsChecker()
        nl_values = {"conditions": ExtractedValue(
            value=[{"attr": "y", "role": "partition-key", "values": "1", "ordered": False}],
            exists=True,
        )}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        role_violations = [v for v in violations if "conditions[y].role" in v.invariantID]
        assert len(role_violations) == 1

    # -- Confidence threshold tests --

    def test_low_confidence_downgrades_to_warn(self):
        """Low-confidence NL extraction should produce WARN, not FAIL, on mismatch."""
        from campsite.campsite_lib.si_checkers import ComparatorChecker, ExtractedValue, Criticality, decompose_comparator

        checker = ComparatorChecker()
        nl_values = {"comparator": ExtractedValue(value=decompose_comparator("<"), exists=True, confidence=0.2)}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw_violations) >= 1
        assert pw_violations[0].criticality == Criticality.WARN

    def test_high_confidence_stays_fail(self):
        """High-confidence NL extraction should keep FAIL on mismatch."""
        from campsite.campsite_lib.si_checkers import ComparatorChecker, ExtractedValue, Criticality, decompose_comparator

        checker = ComparatorChecker()
        nl_values = {"comparator": ExtractedValue(value=decompose_comparator("<"), exists=True, confidence=0.9)}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw_violations) >= 1
        assert pw_violations[0].criticality == Criticality.FAIL

    # -- ScopeChecker tests --

    ACROSS_PARTITION_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {"type": "expectation", "expr": {"type": "attr", "name": "x"}},
            "comparator": ">",
            "referent": {"type": "const", "value": 0},
        },
        "across_partition": {"type": "partition", "attr": "dept"},
    }

    WITHIN_PARTITION_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {"type": "expectation", "expr": {"type": "attr", "name": "x"}},
            "comparator": ">",
            "referent": {"type": "const", "value": 0},
        },
        "within_partition": {"type": "partition", "attr": "region"},
    }

    CROSS_PARTITION_IR = {
        "type": "hypothesis",
        "event": {
            "type": "comparison",
            "quantity": {"type": "expectation", "expr": {"type": "attr", "name": "x"}},
            "comparator": ">",
            "referent": {"type": "const", "value": 0},
        },
        "across_partition": {
            "type": "cross_partition",
            "lhs": {"type": "partition", "attr": "dept"},
            "rhs": {"type": "partition", "attr": "region"},
        },
    }

    def test_scope_extracts_single_without_partition(self):
        from campsite.campsite_lib.si_checkers import EventPartitionChecker

        checker = EventPartitionChecker()
        result = checker.extract_from_ir(self.SIMPLE_EXPECTATION_IR)
        assert result.value == "single"
        assert result.exists is True

    def test_scope_extracts_omnibus_with_across(self):
        from campsite.campsite_lib.si_checkers import EventPartitionChecker

        checker = EventPartitionChecker()
        result = checker.extract_from_ir(self.ACROSS_PARTITION_IR)
        assert result.value == "omnibus"
        assert result.exists is True

    def test_scope_pairwise_violation_on_mismatch(self):
        from campsite.campsite_lib.si_checkers import EventPartitionChecker, ExtractedValue

        checker = EventPartitionChecker()
        nl_values = {"event.partition": ExtractedValue(value="omnibus", exists=True)}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw) == 1

    def test_scope_no_violation_when_matching(self):
        from campsite.campsite_lib.si_checkers import EventPartitionChecker, ExtractedValue

        checker = EventPartitionChecker()
        nl_values = {"event.partition": ExtractedValue(value="omnibus", exists=True)}
        violations = checker.check(ir=self.ACROSS_PARTITION_IR, nl_values=nl_values)
        pw = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw) == 0

    # -- EventPartitionChecker (frame/within) tests --

    def test_frame_extracts_single_without_within(self):
        from campsite.campsite_lib.si_checkers import EventPartitionChecker

        checker = EventPartitionChecker()
        result = checker.extract_from_ir(self.SIMPLE_EXPECTATION_IR)
        assert result.value == "single"
        assert result.exists is True

    def test_frame_extracts_stratified_with_within(self):
        from campsite.campsite_lib.si_checkers import EventPartitionChecker

        checker = EventPartitionChecker()
        result = checker.extract_from_ir(self.WITHIN_PARTITION_IR)
        assert result.value == "stratified"
        assert result.exists is True

    def test_frame_pairwise_violation_on_mismatch(self):
        from campsite.campsite_lib.si_checkers import EventPartitionChecker, ExtractedValue

        checker = EventPartitionChecker()
        nl_values = {"event.partition": ExtractedValue(value="stratified", exists=True)}
        violations = checker.check(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw) == 1

    def test_frame_no_violation_when_matching(self):
        from campsite.campsite_lib.si_checkers import EventPartitionChecker, ExtractedValue

        checker = EventPartitionChecker()
        nl_values = {"event.partition": ExtractedValue(value="stratified", exists=True)}
        violations = checker.check(ir=self.WITHIN_PARTITION_IR, nl_values=nl_values)
        pw = [v for v in violations if "PW-NLIR" in v.invariantID]
        assert len(pw) == 0

    # -- SICheckRunner tests --

    def test_runner_ir_only_no_violations_on_valid(self):
        from campsite.campsite_lib.si_checkers import SICheckRunner

        runner = SICheckRunner()
        violations = runner.run_ir_only(ir=self.SIMPLE_EXPECTATION_IR)
        # Valid IR should have no existence violations for required fields
        ex_ir_violations = [v for v in violations if "EX-IR" in v.invariantID]
        assert len(ex_ir_violations) == 0

    def test_runner_ir_only_violations_on_empty(self):
        from campsite.campsite_lib.si_checkers import SICheckRunner

        runner = SICheckRunner()
        violations = runner.run_ir_only(ir=self.EMPTY_EVENT_IR)
        # Should have multiple existence violations
        assert len(violations) > 0
        ids = [v.invariantID for v in violations]
        assert "comparator-EX-IR" in ids

    def test_runner_run_field(self):
        from campsite.campsite_lib.si_checkers import SICheckRunner

        runner = SICheckRunner()
        violations = runner.run_field("comparator", ir=self.SIMPLE_EXPECTATION_IR)
        # Should only return violations for that field
        for v in violations:
            assert "comparator" in v.invariantID

    def test_runner_get_checker(self):
        from campsite.campsite_lib.si_checkers import SICheckRunner, ComparatorChecker

        runner = SICheckRunner()
        checker = runner.get_checker("comparator")
        assert isinstance(checker, ComparatorChecker)

    def test_runner_with_nl_values(self):
        """Runner should accept nl_values dict for pairwise checking."""
        from campsite.campsite_lib.si_checkers import SICheckRunner, ExtractedValue, decompose_comparator

        runner = SICheckRunner()
        nl_values = {
            "comparator": ExtractedValue(value=decompose_comparator("<"), exists=True),
        }
        violations = runner.run_all(ir=self.SIMPLE_EXPECTATION_IR, nl_values=nl_values)
        pw_violations = [v for v in violations if "PW-NLIR" in v.invariantID and "comparator" in v.invariantID]
        assert len(pw_violations) >= 1

    # -- Violation serialization --

    def test_violation_to_dict(self):
        from campsite.campsite_lib.si_checkers import Violation, ViolationType, Criticality

        v = Violation(
            invariantID="comparator-EX-IR",
            violationType=ViolationType.MISSING_IN_IR,
            message="test",
            criticality=Criticality.WARN,
            expected="present",
            observed=None,
        )
        d = v.to_dict()
        assert d["invariantID"] == "comparator-EX-IR"
        assert d["violationType"] == "missing_in_ir"
        assert d["criticality"] == "warn"

    def test_violation_type_nl_artifact(self):
        """NL_ARTIFACT_MISMATCH violation type should exist."""
        from campsite.campsite_lib.si_checkers import ViolationType

        assert ViolationType.NL_ARTIFACT_MISMATCH.value == "nl_artifact_mismatch"

    # -- Integration test: parser + runner --

    def test_parsed_hypothesis_through_runner(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict
        from campsite.campsite_lib.si_checkers import SICheckRunner

        parse_result = parse_hypothesis("x WHERE (y = 1) > 0")
        assert parse_result.errors == []
        ir_dict = hypothesis_to_dict(parse_result.hypothesis)
        runner = SICheckRunner()
        violations = runner.run_ir_only(ir=ir_dict)
        ex_ir_violations = [v for v in violations if "EX-IR" in v.invariantID]
        assert len(ex_ir_violations) == 0

    def test_parsed_contrast_through_runner(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict
        from campsite.campsite_lib.si_checkers import SICheckRunner

        parse_result = parse_hypothesis("(x WHERE (g = 1)) - (x WHERE (g = 0)) > 0")
        assert parse_result.errors == []
        ir_dict = hypothesis_to_dict(parse_result.hypothesis)
        runner = SICheckRunner()
        violations = runner.run_ir_only(ir=ir_dict)
        ex_ir_violations = [v for v in violations if "EX-IR" in v.invariantID]
        assert len(ex_ir_violations) == 0

    # -- ErrorNode produces MALFORMED violations --

    def test_error_node_event_produces_malformed(self):
        """ErrorNode at event level should produce MALFORMED violations."""
        from campsite.campsite_lib.si_checkers import ComparatorChecker, ViolationType

        ir = {
            "type": "hypothesis",
            "event": {"type": "error", "boundary": "event", "message": "bad parse"},
        }
        checker = ComparatorChecker()
        violations = checker.check(ir=ir)
        malformed = [v for v in violations if v.violationType == ViolationType.MALFORMED]
        assert len(malformed) == 1
        assert "malformed" in malformed[0].message.lower()
        assert "event" in malformed[0].message.lower()

    def test_error_node_quantity_only_affects_quantity_checkers(self):
        """ErrorNode in quantity should not affect ComparatorChecker."""
        from campsite.campsite_lib.si_checkers import (
            ComparatorChecker, QtyTypeChecker, ViolationType,
        )

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "error", "boundary": "quantity", "message": "bad qty"},
                "comparator": ">",
                "referent": {"type": "const", "value": 0},
            },
        }
        # ComparatorChecker should work fine (event is not an error)
        comp_checker = ComparatorChecker()
        comp_violations = comp_checker.check(ir=ir)
        comp_malformed = [v for v in comp_violations if v.violationType == ViolationType.MALFORMED]
        assert len(comp_malformed) == 0

        # QtyTypeChecker should report MALFORMED
        qty_checker = QtyTypeChecker()
        qty_violations = qty_checker.check(ir=ir)
        qty_malformed = [v for v in qty_violations if v.violationType == ViolationType.MALFORMED]
        assert len(qty_malformed) == 1

    def test_error_node_referent_affects_referent_checker(self):
        """ErrorNode in referent should produce MALFORMED from RefTypeChecker."""
        from campsite.campsite_lib.si_checkers import RefTypeChecker, ViolationType

        ir = {
            "type": "hypothesis",
            "event": {
                "type": "comparison",
                "quantity": {"type": "attr", "name": "x"},
                "comparator": ">",
                "referent": {"type": "error", "boundary": "referent", "message": "bad ref"},
            },
        }
        checker = RefTypeChecker()
        violations = checker.check(ir=ir)
        malformed = [v for v in violations if v.violationType == ViolationType.MALFORMED]
        assert len(malformed) == 1


class TestComparatorScanner:
    """Tests for the bracket-aware comparator scanner."""

    def test_simple_greater_than(self):
        from campsite.campsite_lib.ir_parser import _find_event_comparator

        result = _find_event_comparator("x > 5")
        assert result is not None
        assert result[0] == ">"

    def test_skips_bracket_depth(self):
        from campsite.campsite_lib.ir_parser import _find_event_comparator

        result = _find_event_comparator("(x WHERE (y = 1)) > 5")
        assert result is not None
        comp, start, end = result
        assert comp == ">"
        # ">" should be after the closing ")", not the "=" inside parens
        assert start > 12

    def test_longest_match_first(self):
        from campsite.campsite_lib.ir_parser import _find_event_comparator

        result = _find_event_comparator("x >= 5")
        assert result is not None
        assert result[0] == ">="

    def test_between(self):
        from campsite.campsite_lib.ir_parser import _find_event_comparator

        result = _find_event_comparator("x BETWEEN (0, 1)")
        assert result is not None
        assert result[0] == "BETWEEN"

    def test_no_comparator(self):
        from campsite.campsite_lib.ir_parser import _find_event_comparator

        result = _find_event_comparator("just some text")
        assert result is None

    def test_nested_parens(self):
        from campsite.campsite_lib.ir_parser import _find_event_comparator

        result = _find_event_comparator("AVG((x WHERE (y = 1))) BETWEEN (0, 1)")
        assert result is not None
        assert result[0] == "BETWEEN"

    def test_thorn(self):
        from campsite.campsite_lib.ir_parser import _find_event_comparator

        result = _find_event_comparator("(x WHERE (a = 1)) \u16A6 5")
        assert result is not None
        assert result[0] == "\u16A6"

    def test_contrast_inner_ops_skipped(self):
        from campsite.campsite_lib.ir_parser import _find_event_comparator

        result = _find_event_comparator("(x WHERE (g = 1)) - (x WHERE (g = 0)) > 0")
        assert result is not None
        assert result[0] == ">"


class TestPartialRecovery:
    """Tests for partial parse recovery."""

    def test_recovery_bad_quantity_good_referent(self):
        """Malformed quantity but valid comparator and referent."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        # Old pipe syntax is invalid in new grammar; "> 5" is valid
        parse_result = parse_hypothesis("E[x | y = 1] > 5")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert parse_result.is_partial
        assert d["event"]["type"] == "comparison"
        assert d["event"]["comparator"] == ">"
        assert d["event"]["quantity"]["type"] == "error"
        assert d["event"]["quantity"]["boundary"] == "quantity"
        assert d["event"]["referent"]["value"] == 5.0

    def test_recovery_good_quantity_bad_referent(self):
        """Valid quantity and comparator but malformed referent."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (y = 1) > @@@bad")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert parse_result.is_partial
        assert d["event"]["type"] == "comparison"
        qty = d["event"]["quantity"]
        assert qty["type"] == "conditioned_expr"
        assert qty["expr"]["name"] == "x"
        assert d["event"]["comparator"] == ">"
        assert d["event"]["referent"]["type"] == "error"
        assert d["event"]["referent"]["boundary"] == "referent"

    def test_recovery_both_sides_bad(self):
        """Both quantity and referent are malformed, but comparator found."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("$$$ > ???")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert len(parse_result.errors) == 2
        assert d["event"]["type"] == "comparison"
        assert d["event"]["comparator"] == ">"
        assert d["event"]["quantity"]["type"] == "error"
        assert d["event"]["referent"]["type"] == "error"

    def test_recovery_no_comparator_falls_back(self):
        """No comparator at depth 0 -- falls back to full event ErrorNode."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("just random words")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert parse_result.is_partial
        assert d["event"]["type"] == "error"
        assert d["event"]["boundary"] == "event"

    def test_recovery_missing_referent(self):
        """Comparator found but nothing after -- quantity OK, referent error."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (y = 1) >")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert parse_result.is_partial
        assert d["event"]["type"] == "comparison"
        assert d["event"]["quantity"]["type"] == "conditioned_expr"
        assert d["event"]["comparator"] == ">"
        assert d["event"]["referent"]["type"] == "error"

    def test_recovery_between_comparator(self):
        """Recovery works with multi-character comparators like BETWEEN."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("$$$ BETWEEN (0, 1)")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["event"]["type"] == "comparison"
        assert d["event"]["comparator"] == "BETWEEN"
        assert d["event"]["quantity"]["type"] == "error"

    def test_recovery_thorn_comparator(self):
        """Recovery works with thorn comparator."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("$$$ \u16A6 5")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["event"]["type"] == "comparison"
        assert d["event"]["comparator"] == "\u16A6"
        assert d["event"]["quantity"]["type"] == "error"

    def test_recovery_errors_have_positions(self):
        """ErrorNodes from recovery should have start/end positions."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis

        parse_result = parse_hypothesis("$$$ > ???")
        for err in parse_result.errors:
            assert isinstance(err.start, int)
            assert isinstance(err.end, int)

    def test_recovery_preserves_quantity_with_bad_referent(self):
        """When quantity parses but referent fails, quantity is preserved."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis("x WHERE (y = 1) >= @@@bad")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert d["event"]["type"] == "comparison"
        assert d["event"]["comparator"] == ">="
        assert d["event"]["quantity"]["type"] == "conditioned_expr"
        assert d["event"]["referent"]["type"] == "error"

    def test_successful_parse_returns_empty_errors(self):
        """Successful full parse returns ParseResult with empty errors."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis

        parse_result = parse_hypothesis("x WHERE (y = 1) > 0")
        assert not parse_result.is_partial
        assert parse_result.errors == []
        assert parse_result.hypothesis.type == "hypothesis"
        assert parse_result.hypothesis.event.type == "comparison"

    def test_parse_result_to_dict(self):
        """parse_result_to_dict serializes both hypothesis and errors."""
        from campsite.campsite_lib.ir_parser import parse_hypothesis, parse_result_to_dict

        parse_result = parse_hypothesis("$$$ > 5")
        d = parse_result_to_dict(parse_result)

        assert "hypothesis" in d
        assert "errors" in d
        assert isinstance(d["errors"], list)
        assert len(d["errors"]) > 0


class TestContracts:
    """Tests for artifact contracts."""

    def test_code_artifact_contract(self):
        from campsite.campsite_lib.contracts import code_artifact_contract

        assert code_artifact_contract["uncertainty_estimator"] == "bootstrap"
        assert code_artifact_contract["n_draws"] == 1000

    def test_vis_artifact_contract(self):
        from campsite.campsite_lib.contracts import vis_artifact_contract

        assert vis_artifact_contract["output_format"] == "altair"
        assert "x" in vis_artifact_contract["encodings"]
        assert "y" in vis_artifact_contract["encodings"]
        assert "point" in vis_artifact_contract["continuous_markings"]


class TestIRAst:
    """Tests for IR AST dataclasses."""

    def test_comparison_const_referent_dataclass(self):
        from campsite.campsite_lib.ir_ast import (
            Hypothesis, Comparison, Expectation, Predicate, Const,
            ConditionedExpr, AttrVar,
        )

        cond_expr = ConditionedExpr(
            type="conditioned_expr",
            expr=AttrVar(name="x"),
            predicate=Predicate(type="predicate", kind="comparison", attr="y", comparator="=", value=1),
        )
        exp = Expectation(type="expectation", expr=cond_expr)
        ref = Const(type="const", value=0)
        comp = Comparison(type="comparison", quantity=exp, comparator=">", referent=ref)
        hyp = Hypothesis(type="hypothesis", event=comp)

        assert hyp.type == "hypothesis"
        assert hyp.event.type == "comparison"
        assert hyp.event.quantity.expr.expr.name == "x"
        assert hyp.event.referent.value == 0

    def test_contrast_dataclass(self):
        from campsite.campsite_lib.ir_ast import (
            Comparison, Expectation, Contrast, Const, AttrVar,
            ConditionedExpr, Predicate,
        )

        pred1 = Predicate(type="predicate", kind="comparison", attr="g", comparator="=", value=1)
        pred2 = Predicate(type="predicate", kind="comparison", attr="g", comparator="=", value=0)
        lhs = Expectation(type="expectation", expr=ConditionedExpr(expr=AttrVar(name="x"), predicate=pred1))
        rhs = Expectation(type="expectation", expr=ConditionedExpr(expr=AttrVar(name="x"), predicate=pred2))
        contrast = Contrast(type="contrast", lhs=lhs, op="-", rhs=rhs)
        comp = Comparison(type="comparison", quantity=contrast, comparator=">", referent=Const(value=0))

        assert comp.quantity.type == "contrast"
        assert comp.quantity.lhs.expr.expr.name == "x"
        assert comp.quantity.rhs.expr.expr.name == "x"

    def test_unspecified_dataclass(self):
        from campsite.campsite_lib.ir_ast import Comparison, Expectation, Unspecified, AttrVar

        exp = Expectation(type="expectation", expr=AttrVar(name="x"))
        comp = Comparison(type="comparison", quantity=exp, comparator=">", referent=Unspecified())

        assert comp.referent.type == "unspecified"

    def test_conjunction_predicate_dataclass(self):
        from campsite.campsite_lib.ir_ast import Predicate

        p1 = Predicate(type="predicate", kind="comparison", attr="a", comparator="=", value=1)
        p2 = Predicate(type="predicate", kind="comparison", attr="b", comparator="=", value=2)
        conj = Predicate(type="predicate", kind="conjunction", lhs=p1, rhs=p2)

        assert conj.kind == "conjunction"
        assert conj.lhs.attr == "a"
        assert conj.rhs.attr == "b"

    def test_error_node(self):
        from campsite.campsite_lib.ir_ast import ErrorNode

        err = ErrorNode(
            type="error",
            boundary="event",
            message="Test error",
            text="bad input",
            start=0,
            end=9,
        )

        assert err.type == "error"
        assert err.boundary == "event"
        assert err.message == "Test error"

    def test_partition_dataclass(self):
        from campsite.campsite_lib.ir_ast import Partition, PartitionPred, CrossPartition

        part = Partition(type="partition", attr="dept", pred=None)
        assert part.type == "partition"
        assert part.attr == "dept"

        pred = PartitionPred(type="partition_pred", comparator=">", value=10)
        part_with_pred = Partition(type="partition", attr="dept", pred=pred)
        assert part_with_pred.pred.comparator == ">"

        cross = CrossPartition(
            type="cross_partition",
            lhs=Partition(attr="dept"),
            rhs=Partition(attr="region"),
        )
        assert cross.type == "cross_partition"
        assert cross.lhs.attr == "dept"
        assert cross.rhs.attr == "region"

    def test_hypothesis_with_partitions(self):
        from campsite.campsite_lib.ir_ast import Hypothesis, Comparison, Const, AttrVar, Partition

        comp = Comparison(
            type="comparison",
            quantity=AttrVar(name="salary"),
            comparator=">",
            referent=Const(value=50000),
        )
        hyp = Hypothesis(
            type="hypothesis",
            event=comp,
            across_partition=Partition(attr="dept"),
            within_partition=Partition(attr="region"),
        )
        assert hyp.across_partition.attr == "dept"
        assert hyp.within_partition.attr == "region"


class TestNLExtractors:
    """Tests for the NL extractor classes."""

    def test_comparator_normalize_greater_than(self):
        from campsite.campsite_lib.nl_extractors import ComparatorNLExtractor

        extractor = ComparatorNLExtractor()
        assert extractor.normalize("greater than") == ">"
        assert extractor.normalize("higher than") == ">"
        assert extractor.normalize("no more than") == "<="
        assert extractor.normalize("between") == "BETWEEN"

    def test_signature_normalize_aliases(self):
        from campsite.campsite_lib.nl_extractors import QtyTypeNLExtractor

        extractor = QtyTypeNLExtractor()
        assert extractor.normalize("mean") == "level"
        assert extractor.normalize("correlation") == "association"
        assert extractor.normalize("difference") == "diff-contrast"
        assert extractor.normalize("ratio") == "ratio-contrast"

    def test_uncertainty_normalize_aliases(self):
        from campsite.campsite_lib.nl_extractors import UncertaintyTypeNLExtractor

        extractor = UncertaintyTypeNLExtractor()
        assert extractor.normalize("none") == "none"
        assert extractor.normalize("derived") == "derived"
        assert extractor.normalize("modeled") == "modeled"
        assert extractor.normalize("underspecified") == "underspecified"
        assert extractor.normalize("invalid_value") is None

    def test_nl_extractor_orchestrator(self):
        """NLExtractor.extract_all should return a dict with all field IDs."""
        from campsite.campsite_lib.nl_extractors import NLExtractor

        extractor = NLExtractor()
        # Verify current field IDs
        assert extractor.get_extractor("comparator") is not None
        assert extractor.get_extractor("ref.type") is not None
        assert extractor.get_extractor("ref.value") is not None
        assert extractor.get_extractor("qty.type") is not None
        assert extractor.get_extractor("qty.root") is not None
        assert extractor.get_extractor("qty.uncertainty.type") is not None
        assert extractor.get_extractor("qty.uncertainty.form") is not None
        assert extractor.get_extractor("qty.uncertainty.propagation") is not None
        assert extractor.get_extractor("qty.model") is not None
        assert extractor.get_extractor("event.partition") is not None
        assert extractor.get_extractor("conditions") is not None
        # Old/removed field IDs should not exist
        assert extractor.get_extractor("referent") is None
        assert extractor.get_extractor("quantity.signature") is None
        assert extractor.get_extractor("quantity.shape") is None
        assert extractor.get_extractor("quantity.uncertainty") is None
        assert extractor.get_extractor("scope") is None
        assert extractor.get_extractor("partition") is None
        assert extractor.get_extractor("frame") is None
        assert extractor.get_extractor("nonexistent") is None


class TestVegaUtils:
    """Tests for vega-lite spec traversal utilities."""

    def test_walk_units_flat_spec(self):
        """Single unit spec returns itself."""
        from campsite.campsite_lib.vega_utils import walk_units

        spec = {"mark": "point", "encoding": {"x": {"field": "a"}}}
        units = walk_units(spec)
        assert len(units) == 1
        assert units[0] is spec

    def test_walk_units_layered(self):
        """Layered spec returns all layer children."""
        from campsite.campsite_lib.vega_utils import walk_units

        spec = {
            "layer": [
                {"mark": "point", "encoding": {}},
                {"mark": "rule", "encoding": {}},
            ]
        }
        units = walk_units(spec)
        assert len(units) == 2

    def test_walk_units_hconcat(self):
        """hconcat spec returns all children."""
        from campsite.campsite_lib.vega_utils import walk_units

        spec = {
            "hconcat": [
                {"mark": "point", "encoding": {}},
                {"mark": "point", "encoding": {}},
            ]
        }
        units = walk_units(spec)
        assert len(units) == 2

    def test_walk_units_nested(self):
        """Nested composition (layer inside hconcat) returns all leaf units."""
        from campsite.campsite_lib.vega_utils import walk_units

        spec = {
            "hconcat": [
                {"layer": [{"mark": "point", "encoding": {}}, {"mark": "rule", "encoding": {}}]},
                {"mark": "line", "encoding": {}},
            ]
        }
        units = walk_units(spec)
        assert len(units) == 3

    def test_walk_units_empty(self):
        """Empty dict returns empty list."""
        from campsite.campsite_lib.vega_utils import walk_units

        assert walk_units({}) == []

    def test_get_mark_type_string(self):
        """String mark shorthand."""
        from campsite.campsite_lib.vega_utils import get_mark_type

        assert get_mark_type({"mark": "point"}) == "point"

    def test_get_mark_type_object(self):
        """Object mark form."""
        from campsite.campsite_lib.vega_utils import get_mark_type

        assert get_mark_type({"mark": {"type": "area", "opacity": 0.5}}) == "area"

    def test_get_mark_type_missing(self):
        """No mark key returns None."""
        from campsite.campsite_lib.vega_utils import get_mark_type

        assert get_mark_type({"encoding": {}}) is None

    def test_get_transforms_walks_tree(self):
        """Transforms at different composition levels are all collected."""
        from campsite.campsite_lib.vega_utils import get_transforms

        spec = {
            "transform": [{"filter": "datum.x > 0"}],
            "layer": [
                {"mark": "point", "encoding": {}, "transform": [{"calculate": "datum.a + 1", "as": "b"}]},
                {"mark": "line", "encoding": {}},
            ],
        }
        transforms = get_transforms(spec)
        assert len(transforms) == 2
        assert transforms[0].get("filter") == "datum.x > 0"
        assert transforms[1].get("calculate") == "datum.a + 1"

    def test_has_uncertainty_encoding(self):
        """Area with y+y2 is detected as uncertainty."""
        from campsite.campsite_lib.vega_utils import has_uncertainty_encoding

        spec = {
            "layer": [
                {"mark": "line", "encoding": {"y": {"field": "mean"}}},
                {"mark": "area", "encoding": {"y": {"field": "lo"}, "y2": {"field": "hi"}}},
            ]
        }
        assert has_uncertainty_encoding(spec) is True

    def test_has_uncertainty_encoding_none(self):
        """Simple spec has no uncertainty encoding."""
        from campsite.campsite_lib.vega_utils import has_uncertainty_encoding

        spec = {"mark": "point", "encoding": {"y": {"field": "val"}}}
        assert has_uncertainty_encoding(spec) is False

    def test_get_aggregate_groupby_fields(self):
        """Groupby fields are extracted from aggregate transforms."""
        from campsite.campsite_lib.vega_utils import get_aggregate_groupby_fields

        spec = {
            "transform": [
                {"aggregate": [{"op": "mean", "field": "val", "as": "mean_val"}], "groupby": ["cat", "grp"]}
            ],
            "mark": "point",
            "encoding": {},
        }
        fields = get_aggregate_groupby_fields(spec)
        assert fields == ["cat", "grp"]

    def test_has_division_calculate(self):
        """Calculate transform with / is detected."""
        from campsite.campsite_lib.vega_utils import has_division_calculate

        spec = {"transform": [{"calculate": "datum.a / datum.b", "as": "ratio"}], "mark": "point"}
        assert has_division_calculate(spec) is True

    def test_has_division_calculate_none(self):
        """Spec without calculate transform returns False."""
        from campsite.campsite_lib.vega_utils import has_division_calculate

        spec = {"mark": "point", "encoding": {}}
        assert has_division_calculate(spec) is False

    def test_get_facet_fields(self):
        """Row and column encoding fields are detected."""
        from campsite.campsite_lib.vega_utils import get_facet_fields

        spec = {
            "mark": "point",
            "encoding": {
                "x": {"field": "x"},
                "row": {"field": "region", "type": "nominal"},
            },
        }
        assert get_facet_fields(spec) == ["region"]


class TestEncodingValidation:
    """Tests for encoding channel validation in artifact_gen."""

    def test_valid_channels_pass(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings

        spec = {
            "mark": "point",
            "encoding": {
                "x": {"field": "a", "type": "nominal"},
                "y": {"field": "b", "type": "quantitative"},
                "color": {"field": "c", "type": "nominal"},
            },
        }
        assert validate_encodings(spec) == []

    def test_disallowed_channel_detected(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings

        spec = {
            "mark": "point",
            "encoding": {
                "x": {"field": "a", "type": "nominal"},
                "angle": {"field": "b", "type": "quantitative"},   # not in allowlist
            },
        }
        assert validate_encodings(spec) == ["angle"]

    def test_multiple_disallowed_channels(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings

        spec = {
            "mark": "point",
            "encoding": {
                "x": {"field": "a", "type": "nominal"},
                "angle": {"field": "b", "type": "quantitative"},   # not in allowlist
                "theta": {"value": 0.5},                           # not in allowlist
            },
        }
        bad = validate_encodings(spec)
        assert set(bad) == {"angle", "theta"}

    def test_nested_layer_channels(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings

        spec = {
            "layer": [
                {
                    "mark": "point",
                    "encoding": {"x": {"field": "a"}, "y": {"field": "b"}},
                },
                {
                    "mark": "line",
                    "encoding": {"x": {"field": "a"}, "radius": {"field": "b"}},  # not in allowlist
                },
            ]
        }
        assert validate_encodings(spec) == ["radius"]

    def test_no_encoding_key(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings

        spec = {"mark": "point"}
        assert validate_encodings(spec) == []

    def test_y2_and_text_allowed(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings

        spec = {
            "layer": [
                {
                    "mark": "area",
                    "encoding": {
                        "x": {"field": "a"},
                        "y": {"field": "lo"},
                        "y2": {"field": "hi"},
                    },
                },
                {
                    "mark": "text",
                    "encoding": {
                        "x": {"field": "a"},
                        "y": {"field": "b"},
                        "text": {"field": "label"},
                    },
                },
            ]
        }
        assert validate_encodings(spec) == []

    def test_faceted_with_row_column(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings

        spec = {
            "mark": "point",
            "encoding": {
                "x": {"field": "a"},
                "y": {"field": "b"},
                "row": {"field": "r"},
                "column": {"field": "c"},
            },
        }
        assert validate_encodings(spec) == []


class TestExpandedChannels:
    """Tests for the expanded ALLOWED_CHANNELS set (x2, opacity, shape, size, etc.)."""

    def test_x2_allowed(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings
        spec = {"mark": "rule", "encoding": {"x": {"field": "a"}, "x2": {"field": "b"}}}
        assert validate_encodings(spec) == []

    def test_opacity_allowed(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings
        spec = {"mark": "point", "encoding": {"x": {"field": "a"}, "opacity": {"value": 0.5}}}
        assert validate_encodings(spec) == []

    def test_shape_allowed(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings
        spec = {"mark": "point", "encoding": {"x": {"field": "a"}, "shape": {"field": "c"}}}
        assert validate_encodings(spec) == []

    def test_size_allowed(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings
        spec = {"mark": "point", "encoding": {"x": {"field": "a"}, "size": {"field": "b"}}}
        assert validate_encodings(spec) == []

    def test_tooltip_allowed(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings
        spec = {"mark": "point", "encoding": {"x": {"field": "a"}, "tooltip": {"field": "b"}}}
        assert validate_encodings(spec) == []

    def test_facet_allowed(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings
        spec = {"mark": "point", "encoding": {"x": {"field": "a"}, "facet": {"field": "c"}}}
        assert validate_encodings(spec) == []

    def test_detail_order_allowed(self):
        from campsite.campsite_lib.artifact_gen import validate_encodings
        spec = {"mark": "line", "encoding": {
            "x": {"field": "a"}, "detail": {"field": "g"}, "order": {"field": "t"}
        }}
        assert validate_encodings(spec) == []

    def test_allowed_channels_matches_contracts(self):
        """ALLOWED_CHANNELS in artifact_gen must match contracts.ALLOWED_CHANNELS."""
        from campsite.campsite_lib.artifact_gen import ALLOWED_CHANNELS as ag_channels
        from campsite.campsite_lib.contracts import ALLOWED_CHANNELS as ct_channels
        assert ag_channels == set(ct_channels)


class TestSIComparators:
    """Tests for deterministic SI comparison logic."""

    def test_exact_match_pass(self):
        from campsite.campsite_lib.pipeline.si_comparators import SIComparatorRunner
        from campsite.campsite_lib.pipeline.records import SIBundle
        runner = SIComparatorRunner()
        nl_b = SIBundle("nl", {"comparator": "!="})
        ir_b = SIBundle("ir", {"comparator": "!="})
        vis_b = SIBundle("vis", {"comparator": None})
        comps = runner.compare_ir(nl_b, ir_b, vis_b)
        comp = next(c for c in comps if c.field_id == "comparator")
        assert comp.nl_ir_pass is True
        assert comp.nl_ir_similarity == 1.0
        assert comp.violations == []

    def test_exact_match_fail(self):
        from campsite.campsite_lib.pipeline.si_comparators import SIComparatorRunner
        from campsite.campsite_lib.pipeline.records import SIBundle
        runner = SIComparatorRunner()
        nl_b = SIBundle("nl", {"comparator": ">"})
        ir_b = SIBundle("ir", {"comparator": "!="})
        vis_b = SIBundle("vis", {"comparator": None})
        comps = runner.compare_ir(nl_b, ir_b, vis_b)
        comp = next(c for c in comps if c.field_id == "comparator")
        assert comp.nl_ir_pass is False
        assert len(comp.violations) == 1

    def test_bow_scalar_high_similarity_passes(self):
        from campsite.campsite_lib.pipeline.si_comparators import SIComparatorRunner, _bow_cosine
        from campsite.campsite_lib.pipeline.records import SIBundle
        # Identical strings → cosine 1.0
        sim = _bow_cosine("median wait seconds", "median wait seconds")
        assert sim == 1.0

    def test_bow_scalar_low_similarity_fails(self):
        from campsite.campsite_lib.pipeline.si_comparators import _bow_cosine
        sim = _bow_cosine("median wait seconds", "total revenue")
        assert sim < 0.5

    def test_greedy_list_match_perfect(self):
        from campsite.campsite_lib.pipeline.si_comparators import _greedy_match_lists
        src = ["filter on queue_name", "partition by department"]
        tgt = ["filter on queue_name", "partition by department"]
        matched, unm_s, unm_t = _greedy_match_lists(src, tgt)
        assert len(matched) == 2
        assert unm_s == []
        assert unm_t == []

    def test_greedy_list_unmatched_source(self):
        from campsite.campsite_lib.pipeline.si_comparators import _greedy_match_lists
        src = ["filter on queue_name", "partition by department"]
        tgt = ["filter on queue_name"]
        matched, unm_s, unm_t = _greedy_match_lists(src, tgt)
        assert len(unm_s) == 1   # "partition by department" has no match

    def test_no_ir_compares_nl_vis(self):
        from campsite.campsite_lib.pipeline.si_comparators import SIComparatorRunner
        from campsite.campsite_lib.pipeline.records import SIBundle
        runner = SIComparatorRunner()
        nl_b = SIBundle("nl", {"event.partition": "omnibus"})
        vis_b = SIBundle("vis", {"event.partition": "single"})
        comps = runner.compare_no_ir(nl_b, vis_b)
        comp = next(c for c in comps if c.field_id == "event.partition")
        assert comp.nl_vis_pass is False
        assert comp.ir_value is None   # no IR in No IR condition


class TestCodeAnalysis:
    """Tests for Python AST-based code analysis."""

    def test_extract_ols_model(self):
        from campsite.campsite_lib.code_analysis import extract_model_from_code
        code = """
import statsmodels.formula.api as smf
model = smf.ols("y ~ x + z", data=df)
result = model.fit()
"""
        models = extract_model_from_code(code)
        # ols() is not in the direct class list, but 'ols' lowercase is a common wrapper
        # The test verifies no crash; direct class hits depend on capitalization
        assert isinstance(models, list)

    def test_extract_linear_regression(self):
        from campsite.campsite_lib.code_analysis import extract_model_from_code
        code = """
from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(X_train, y_train)
"""
        models = extract_model_from_code(code)
        assert any(m["model_class"] == "LinearRegression" for m in models)

    def test_trace_provenance_simple(self):
        from campsite.campsite_lib.code_analysis import trace_quantity_provenance
        code = """
median_wait = df['QUEUED_WAIT_SECONDS'].median()
"""
        chain = trace_quantity_provenance(code, "median_wait")
        assert len(chain) >= 1

    def test_detect_collapsing_aggregates(self):
        from campsite.campsite_lib.code_analysis import (
            trace_quantity_provenance, detect_collapsing_aggregates
        )
        code = "result = values.mean()"
        chain = trace_quantity_provenance(code, "result")
        aggs = detect_collapsing_aggregates(code, chain)
        assert "mean" in aggs

    def test_detect_uncertainty_std(self):
        from campsite.campsite_lib.code_analysis import detect_uncertainty_operations
        code = "err = df['x'].std()"
        ops = detect_uncertainty_operations(code)
        assert any("std" in op for op in ops)

    def test_syntax_error_returns_empty(self):
        from campsite.campsite_lib.code_analysis import extract_model_from_code
        models = extract_model_from_code("def broken(")
        assert models == []


class TestNewIRProductions:
    """Tests for the new grammar productions: EACH, PAIRS, MEDIAN, BY, etc."""

    def test_parse_across_each(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis
        pr = parse_hypothesis("MEDIAN(QUEUED_WAIT_SECONDS) != 0 ACROSS EACH(QUEUE_NAME)")
        assert not pr.is_partial, f"Parse error: {pr.errors}"
        from campsite.campsite_lib.ir_parser import parse_result_to_dict
        d = parse_result_to_dict(pr)
        assert d is not None

    def test_parse_simple_median_comparison(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis
        pr = parse_hypothesis("MEDIAN(QUEUED_WAIT_SECONDS) > 0")
        assert not pr.is_partial, f"Parse error: {pr.errors}"

    def test_parse_within_each(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis
        pr = parse_hypothesis("AVG(SALARY) > 50000 WITHIN EACH(DEPARTMENT)")
        assert not pr.is_partial, f"Parse error: {pr.errors}"

    def test_parse_across_within(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis
        pr = parse_hypothesis("AVG(VALUE) != 0 ACROSS EACH(GROUP) WITHIN EACH(REGION)")
        assert not pr.is_partial, f"Parse error: {pr.errors}"

    def test_si_checker_runner_smoke(self):
        """SICheckRunner.run_ir_only runs without crashing on valid IR.

        run_ir_only returns Violation objects (checking invariants), not
        extractions. An empty list means no violations — that's fine.
        """
        from campsite.campsite_lib.ir_parser import parse_hypothesis
        from campsite.campsite_lib.si_checkers import SICheckRunner
        pr = parse_hypothesis("MEDIAN(QUEUED_WAIT_SECONDS) != 0 ACROSS EACH(QUEUE_NAME)")
        if pr.is_partial:
            pytest.skip(f"Parse failed: {pr.errors}")
        runner = SICheckRunner()
        violations = runner.run_ir_only(pr.hypothesis)
        assert isinstance(violations, list)


class TestVegaTransformAliasMap:
    """Tests for build_transform_alias_map and resolve_field_to_roots."""

    def _import(self):
        from campsite.campsite_lib.vega_utils import (
            build_transform_alias_map,
            resolve_field_to_roots,
        )
        return build_transform_alias_map, resolve_field_to_roots

    def test_calculate_alias(self):
        build, _ = self._import()
        spec = {"transform": [{"calculate": "datum.QUEUE_NAME", "as": "q1"}]}
        m = build(spec)
        assert m["q1"] == "datum.QUEUE_NAME"

    def test_aggregate_alias(self):
        build, _ = self._import()
        spec = {"transform": [
            {"aggregate": [{"op": "median", "field": "QUEUED_WAIT_SECONDS", "as": "median_wait"}],
             "groupby": ["QUEUE_NAME"]}
        ]}
        m = build(spec)
        assert m["median_wait"] == "MEDIAN(QUEUED_WAIT_SECONDS)"

    def test_lookup_key_alias(self):
        build, _ = self._import()
        spec = {"transform": [{
            "lookup": "q1",
            "from": {"data": {"url": "x.csv"}, "key": "QUEUE_NAME", "fields": ["QUEUE_NAME"]},
            "as": ["q2"]
        }]}
        m = build(spec)
        assert m["q2"] == "QUEUE_NAME"

    def test_lookup_nested_aggregate_alias(self):
        """Nested aggregates inside from.data.transform should be resolved."""
        build, _ = self._import()
        spec = {"transform": [{
            "lookup": "q1",
            "from": {
                "data": {
                    "url": "x.csv",
                    "transform": [
                        {"aggregate": [{"op": "median", "field": "QUEUED_WAIT_SECONDS", "as": "median_wait_q2"}],
                         "groupby": ["QUEUE_NAME"]}
                    ]
                },
                "key": "QUEUE_NAME",
                "fields": ["median_wait_q2", "QUEUE_NAME"]
            },
            "as": ["median_wait_q2", "q2"]
        }]}
        m = build(spec)
        # Nested aggregate takes precedence over self-referential lookup alias
        assert m["median_wait_q2"] == "MEDIAN(QUEUED_WAIT_SECONDS)"
        assert m["q2"] == "QUEUE_NAME"

    def test_layer_transforms_collected(self):
        build, _ = self._import()
        spec = {
            "layer": [
                {"mark": "bar", "transform": [{"calculate": "datum.X", "as": "a"}]},
                {"mark": "text", "transform": [{"calculate": "datum.Y", "as": "b"}]},
            ]
        }
        m = build(spec)
        assert m["a"] == "datum.X"
        assert m["b"] == "datum.Y"

    def test_resolve_leaf_field_not_in_map(self):
        _, resolve = self._import()
        assert resolve("RAW_COL", {}) == ["RAW_COL"]

    def test_resolve_calculate_chain(self):
        _, resolve = self._import()
        alias_map = {
            "diff": "datum.median_wait - datum.median_wait_q2",
            "median_wait": "MEDIAN(QUEUED_WAIT_SECONDS)",
            "median_wait_q2": "MEDIAN(QUEUED_WAIT_SECONDS)",
        }
        roots = resolve("diff", alias_map)
        assert roots == ["MEDIAN(QUEUED_WAIT_SECONDS)"]

    def test_resolve_cycle_guard(self):
        _, resolve = self._import()
        # If an alias somehow points to itself, should not infinite-loop
        alias_map = {"a": "datum.a"}
        result = resolve("a", alias_map)
        assert result == ["a"]

    def test_resolve_single_datum_ref(self):
        _, resolve = self._import()
        alias_map = {"q1": "datum.QUEUE_NAME"}
        assert resolve("q1", alias_map) == ["QUEUE_NAME"]


class TestVegaQtyRootExtractor:
    """Tests for extract_qty_root_fields with alias resolution."""

    def _fn(self):
        from campsite.campsite_lib.vega_utils import extract_qty_root_fields
        return extract_qty_root_fields

    def _bar_spec(self, field="QUEUED_WAIT_SECONDS", agg="median"):
        return {
            "mark": "bar",
            "encoding": {
                "x": {"field": "QUEUE_NAME", "type": "nominal"},
                "y": {"field": field, "aggregate": agg, "type": "quantitative"},
            }
        }

    def test_simple_bar_returns_aggregated_field(self):
        fn = self._fn()
        result = fn(self._bar_spec())
        assert result == ["MEDIAN(QUEUED_WAIT_SECONDS)"]

    def test_nominal_channels_skipped(self):
        fn = self._fn()
        # x is nominal, y is quantitative — only y should appear
        result = fn(self._bar_spec())
        assert "QUEUE_NAME" not in result

    def test_pairwise_heatmap_resolves_diff_to_root(self):
        """Core regression: color=diff:Q where diff is a calculate alias."""
        fn = self._fn()
        spec = {
            "transform": [
                {"aggregate": [{"op": "median", "field": "QUEUED_WAIT_SECONDS", "as": "median_wait"}],
                 "groupby": ["QUEUE_NAME"]},
                {"calculate": "datum.QUEUE_NAME", "as": "q1"},
                {"lookup": "q1",
                 "from": {
                     "data": {
                         "url": "x.csv",
                         "transform": [
                             {"aggregate": [{"op": "median", "field": "QUEUED_WAIT_SECONDS", "as": "median_wait_q2"}],
                              "groupby": ["QUEUE_NAME"]}
                         ]
                     },
                     "key": "QUEUE_NAME",
                     "fields": ["median_wait_q2", "QUEUE_NAME"]
                 },
                 "as": ["median_wait_q2", "q2"]},
                {"calculate": "datum.median_wait - datum.median_wait_q2", "as": "diff"},
            ],
            "layer": [
                {
                    "mark": "rect",
                    "encoding": {
                        "x": {"field": "q2", "type": "nominal"},
                        "y": {"field": "q1", "type": "nominal"},
                        "color": {"field": "diff", "type": "quantitative"},
                    }
                }
            ]
        }
        result = fn(spec)
        assert result == ["MEDIAN(QUEUED_WAIT_SECONDS)"], f"Got: {result}"

    def test_color_quantitative_included(self):
        fn = self._fn()
        spec = {
            "mark": "rect",
            "encoding": {
                "x": {"field": "a", "type": "nominal"},
                "y": {"field": "b", "type": "nominal"},
                "color": {"field": "val", "type": "quantitative"},
            }
        }
        result = fn(spec)
        assert "val" in result
        assert "a" not in result
        assert "b" not in result

    def test_code_fallback_for_pandas_derived_column(self):
        fn = self._fn()
        spec = {
            "mark": "bar",
            "encoding": {
                "y": {"field": "residuals", "type": "quantitative"},
            }
        }
        code = "residuals = model.resid\n"
        result = fn(spec, code=code)
        assert "model.resid" in result

    def test_rule_and_text_marks_skipped(self):
        fn = self._fn()
        spec = {
            "layer": [
                {"mark": "rule", "encoding": {"y": {"field": "threshold", "type": "quantitative"}}},
                {"mark": "text", "encoding": {"y": {"field": "label", "type": "quantitative"}}},
                {"mark": "bar",  "encoding": {"y": {"field": "VALUE", "type": "quantitative"}}},
            ]
        }
        result = fn(spec)
        assert result == ["VALUE"]


class TestBuildCodeAliasMap:
    """Tests for build_code_alias_map from code_analysis."""

    def _fn(self):
        from campsite.campsite_lib.code_analysis import build_code_alias_map
        return build_code_alias_map

    def test_plain_variable_assignment(self):
        fn = self._fn()
        code = "x = some_df['col'].median()\n"
        m = fn(code)
        assert "x" in m
        assert "median" in m["x"]

    def test_dataframe_subscript_assignment(self):
        fn = self._fn()
        code = "df['residuals'] = model.resid\n"
        m = fn(code)
        assert "residuals" in m
        assert m["residuals"] == "model.resid"

    def test_attribute_assignment(self):
        fn = self._fn()
        code = "df.score = df.value / df.total\n"
        m = fn(code)
        assert "score" in m

    def test_syntax_error_returns_empty(self):
        fn = self._fn()
        assert fn("def (broken") == {}

    def test_last_assignment_wins(self):
        fn = self._fn()
        code = "x = 1\nx = 2\n"
        m = fn(code)
        assert m["x"] == "2"


class TestTraceQuantityProvenance:
    """Tests for trace_quantity_provenance from code_analysis."""

    def _fn(self):
        from campsite.campsite_lib.code_analysis import trace_quantity_provenance
        return trace_quantity_provenance

    def test_traces_simple_variable_chain(self):
        fn = self._fn()
        code = "a = df['X'].mean()\nb = a + 1\n"
        chain = fn(code, "b")
        # chain should contain the expression for b and recurse into a
        assert any("a" in item or "mean" in item for item in chain)

    def test_returns_empty_for_unknown_field(self):
        fn = self._fn()
        chain = fn("x = 1\n", "unknown_var")
        assert chain == []

    def test_pairwise_heatmap_altair_code(self):
        """Altair transform keyword args are not Python variable assignments;
        trace_quantity_provenance returns empty/short chain for them.
        This confirms the spec-based path is needed for such cases."""
        fn = self._fn()
        code = (
            "chart = alt.Chart(data).mark_rect().encode(\n"
            "    color=alt.Color('diff:Q')\n"
            ").transform_calculate(\n"
            "    diff='datum.median_wait - datum.median_wait_q2'\n"
            ")\n"
        )
        chain = fn(code, "diff")
        # diff is not a Python variable assignment — chain should be empty
        assert chain == []


_SPEC_EXAMPLE_CODE = """
import pandas as pd
import numpy as np
import altair as alt
from scipy import stats

queues_of_interest = {"tiny", "nre-priority", "diag", "debug", "lustre_scaling"}
df_filtered = df[df["QUEUE_NAME"].isin(queues_of_interest)].copy()
df_filtered = df_filtered.dropna(subset=["QUEUE_NAME", "QUEUED_WAIT_SECONDS"])

groups = [
    grp["QUEUED_WAIT_SECONDS"].values
    for _, grp in df_filtered.groupby("QUEUE_NAME")
    if len(grp) > 0
]
stat, p_value = stats.kruskal(*groups)

summary = (
    df_filtered.groupby("QUEUE_NAME")["QUEUED_WAIT_SECONDS"]
    .agg(
        median="median",
        q25=lambda x: np.percentile(x, 25),
        q75=lambda x: np.percentile(x, 75),
        q5=lambda x: np.percentile(x, 5),
        q95=lambda x: np.percentile(x, 95),
        count="count",
    )
    .reset_index()
)
summary.columns = ["QUEUE_NAME", "median", "q25", "q75", "q5", "q95", "count"]

hypothesis_met = p_value < 0.01
result_label = f"Kruskal-Wallis H={stat:.2f}, p={p_value:.4g}"
p_color = "green" if hypothesis_met else "red"

sample_size = min(2000, len(df_filtered))
df_sample = df_filtered.sample(n=sample_size, random_state=42).copy()
df_sample["log_wait"] = np.log1p(df_sample["QUEUED_WAIT_SECONDS"])
summary["log_median"] = np.log1p(summary["median"])
summary["log_q25"] = np.log1p(summary["q25"])
summary["log_q75"] = np.log1p(summary["q75"])
summary["log_q5"] = np.log1p(summary["q5"])
summary["log_q95"] = np.log1p(summary["q95"])

strip = (
    alt.Chart(df_sample)
    .mark_point(opacity=0.25, size=18, filled=True)
    .encode(
        x=alt.X("QUEUE_NAME:N", title="Queue Name"),
        y=alt.Y("log_wait:Q", title="log(1 + Queued Wait Seconds)"),
        color=alt.Color("QUEUE_NAME:N", legend=None),
    )
)

iqr_bar = (
    alt.Chart(summary)
    .mark_bar(opacity=0.5, width=30)
    .encode(
        x=alt.X("QUEUE_NAME:N"),
        y=alt.Y("log_q25:Q"),
        y2=alt.Y2("log_q75:Q"),
        color=alt.Color("QUEUE_NAME:N", legend=None),
    )
)

median_tick = (
    alt.Chart(summary)
    .mark_tick(color="white", thickness=2, size=30)
    .encode(
        x=alt.X("QUEUE_NAME:N"),
        y=alt.Y("log_median:Q"),
    )
)

main_chart = alt.layer(strip, iqr_bar, median_tick).properties(
    width=500, height=380,
    title=alt.TitleParams(
        text="QUEUED_WAIT_SECONDS Distribution by Queue",
        subtitle=result_label,
        subtitleColor=p_color,
    ),
)
chart = main_chart
"""


class TestCodeProvenance:
    """Tests for the scoped provenance backtracer (Stage 2)."""

    # ── build_scoped_alias_map ────────────────────────────────────────────────

    def test_scoped_map_subscript_assignment(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = "summary['log_q25'] = np.log1p(summary['q25'])\n"
        m = build_scoped_alias_map(code)
        assert ("summary", "log_q25") in m
        entry = m[("summary", "log_q25")]
        assert entry["src_col"] == "q25"
        assert entry["transform"] is not None
        assert "_" in entry["transform"]

    def test_scoped_map_agg_lambda(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = (
            "summary = df.groupby('QUEUE_NAME')['QUEUED_WAIT_SECONDS']"
            ".agg(q25=lambda x: np.percentile(x, 25)).reset_index()\n"
        )
        m = build_scoped_alias_map(code)
        assert ("summary", "q25") in m
        entry = m[("summary", "q25")]
        assert entry["src_col"] == "QUEUED_WAIT_SECONDS"
        assert "QUEUED_WAIT_SECONDS" in entry["raw_expr"]
        assert "_" in entry["transform"]
        assert "QUEUED_WAIT_SECONDS" not in entry["transform"]

    def test_scoped_map_agg_string_shorthand(self):
        """median='median' string shorthand is normalized to MEDIAN(src_col)."""
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = (
            "summary = df.groupby('QUEUE_NAME')['QUEUED_WAIT_SECONDS']"
            ".agg(median='median').reset_index()\n"
        )
        m = build_scoped_alias_map(code)
        assert ("summary", "median") in m
        entry = m[("summary", "median")]
        assert entry["src_col"] == "QUEUED_WAIT_SECONDS"
        assert entry["raw_expr"] == "MEDIAN(QUEUED_WAIT_SECONDS)"
        assert entry["transform"] == "MEDIAN(_)"

    # ── trace_field_provenance ────────────────────────────────────────────────

    def test_trace_log_q25_reaches_queued_wait(self):
        """log_q25 → q25 → QUEUED_WAIT_SECONDS trace using the spec example."""
        from campsite.campsite_lib.code_analysis import trace_field_provenance
        stack, root_col = trace_field_provenance(
            _SPEC_EXAMPLE_CODE, "log_q25", "summary", channel="y"
        )
        assert root_col == "QUEUED_WAIT_SECONDS"
        assert stack.derived_field == "log_q25"
        assert len(stack.transforms) == 2
        assert "QUEUED_WAIT_SECONDS" in stack.full_expr

    def test_trace_log_q75_diverges_from_log_q25(self):
        """log_q75 and log_q25 share the same root but have different transforms."""
        from campsite.campsite_lib.code_analysis import trace_field_provenance
        stack_q25, root_q25 = trace_field_provenance(
            _SPEC_EXAMPLE_CODE, "log_q25", "summary"
        )
        stack_q75, root_q75 = trace_field_provenance(
            _SPEC_EXAMPLE_CODE, "log_q75", "summary"
        )
        assert root_q25 == root_q75 == "QUEUED_WAIT_SECONDS"
        assert stack_q25.transforms != stack_q75.transforms
        assert "25" in " ".join(stack_q25.transforms)
        assert "75" in " ".join(stack_q75.transforms)

    def test_trace_log_median_string_shorthand(self):
        """log_median → median (via string shorthand 'median') → QUEUED_WAIT_SECONDS."""
        from campsite.campsite_lib.code_analysis import trace_field_provenance
        stack, root_col = trace_field_provenance(
            _SPEC_EXAMPLE_CODE, "log_median", "summary", channel="y"
        )
        assert root_col == "QUEUED_WAIT_SECONDS"
        assert any("MEDIAN" in t.upper() for t in stack.transforms)

    def test_trace_unknown_field_returns_self_as_root(self):
        from campsite.campsite_lib.code_analysis import trace_field_provenance
        stack, root_col = trace_field_provenance("x = 1\n", "QUEUE_NAME", "df")
        assert root_col == "QUEUE_NAME"
        assert stack.transforms == []

    # ── extract_statistical_model_provenance ──────────────────────────────────

    def test_kruskal_wallis_detected(self):
        from campsite.campsite_lib.code_analysis import extract_statistical_model_provenance
        models = extract_statistical_model_provenance(_SPEC_EXAMPLE_CODE)
        assert len(models) >= 1
        kruskal = next((m for m in models if m["model"] == "kruskal"), None)
        assert kruskal is not None

    def test_kruskal_predictors_include_source_columns(self):
        from campsite.campsite_lib.code_analysis import extract_statistical_model_provenance
        models = extract_statistical_model_provenance(_SPEC_EXAMPLE_CODE)
        kruskal = next(m for m in models if m["model"] == "kruskal")
        predictors = kruskal["predictors"]
        assert "QUEUED_WAIT_SECONDS" in predictors
        assert "QUEUE_NAME" in predictors

    def test_kruskal_outputs_include_p_value(self):
        from campsite.campsite_lib.code_analysis import extract_statistical_model_provenance
        models = extract_statistical_model_provenance(_SPEC_EXAMPLE_CODE)
        kruskal = next(m for m in models if m["model"] == "kruskal")
        outputs = kruskal["outputs"]
        assert "p_value" in outputs
        assert "stat" in outputs

    def test_p_value_is_chart_referenced(self):
        """p_value must appear in outputs because it's used in result_label (chart subtitle)."""
        from campsite.campsite_lib.code_analysis import extract_statistical_model_provenance
        models = extract_statistical_model_provenance(_SPEC_EXAMPLE_CODE)
        kruskal = next(m for m in models if m["model"] == "kruskal")
        assert "p_value" in kruskal["outputs"]

    # ── extract_all_provenance ────────────────────────────────────────────────

    def test_extract_all_provenance_spec_example(self):
        """Full integration test using the exact spec example code."""
        from campsite.campsite_lib.code_analysis import extract_all_provenance
        result = extract_all_provenance(_SPEC_EXAMPLE_CODE)

        root_provenances = result["root_provenances"]
        stat_models = result["statistical_models"]

        # Should have at least QUEUED_WAIT_SECONDS and QUEUE_NAME as roots
        root_cols = {rp.root_col for rp in root_provenances}
        assert "QUEUED_WAIT_SECONDS" in root_cols

        # QUEUED_WAIT_SECONDS root should have multiple divergent stacks
        qw_prov = next(rp for rp in root_provenances if rp.root_col == "QUEUED_WAIT_SECONDS")
        derived = {s.derived_field for s in qw_prov.stacks}
        assert "log_q25" in derived
        assert "log_q75" in derived

        # Statistical model present
        assert len(stat_models) >= 1
        assert any(m["model"] == "kruskal" for m in stat_models)

    def test_root_provenance_groups_divergent_stacks(self):
        """q25 and q75 must appear as distinct stacks under the same root."""
        from campsite.campsite_lib.code_analysis import extract_all_provenance
        result = extract_all_provenance(_SPEC_EXAMPLE_CODE)
        qw = next(
            rp for rp in result["root_provenances"]
            if rp.root_col == "QUEUED_WAIT_SECONDS"
        )
        q25_stack = next((s for s in qw.stacks if s.derived_field == "log_q25"), None)
        q75_stack = next((s for s in qw.stacks if s.derived_field == "log_q75"), None)
        assert q25_stack is not None
        assert q75_stack is not None
        assert q25_stack.transforms != q75_stack.transforms


_PAIRWISE_EXAMPLE_CODE = """
import pandas as pd
import numpy as np
import altair as alt
from itertools import combinations

queues_of_interest = {"tiny", "nre-priority", "diag", "debug", "lustre_scaling"}
df_filtered = df[df["QUEUE_NAME"].isin(queues_of_interest)].copy()

median_per_queue = (
    df_filtered.groupby("QUEUE_NAME")["QUEUED_WAIT_SECONDS"]
    .median()
    .reset_index()
    .rename(columns={"QUEUED_WAIT_SECONDS": "median_wait"})
)

queue_names = sorted(median_per_queue["QUEUE_NAME"].tolist())
pairs = list(combinations(queue_names, 2))

rows = []
for q1, q2 in pairs:
    m1 = median_per_queue.loc[median_per_queue["QUEUE_NAME"] == q1, "median_wait"].values[0]
    m2 = median_per_queue.loc[median_per_queue["QUEUE_NAME"] == q2, "median_wait"].values[0]
    diff = m1 - m2
    rows.append({
        "q1": q1,
        "q2": q2,
        "median_q1": m1,
        "median_q2": m2,
        "diff": diff,
        "abs_diff": abs(diff),
        "pair_key": f"{q1} vs {q2}",
    })
pairs_df = pd.DataFrame(rows)

bar = alt.Chart(median_per_queue).mark_bar().encode(
    x=alt.X("QUEUE_NAME:N", title="Queue Name", sort="-y"),
    y=alt.Y("median_wait:Q", title="Median Wait (seconds)"),
    color=alt.Color("QUEUE_NAME:N", legend=None),
)

dot = alt.Chart(pairs_df).mark_point(filled=True, size=120).encode(
    x=alt.X("abs_diff:Q", title="Absolute Difference in Median Wait (s)"),
    y=alt.Y("pair_key:N", title="Queue Pair", sort="-x"),
    color=alt.Color("diff:Q", scale=alt.Scale(scheme="redblue", domainMid=0)),
)

chart = bar | dot
"""


class TestCodeProvenanceChains:
    """Tests for Stage 2b: extended scoped alias map with pandas method chains."""

    # ── Phase 3: direct groupby method chain ──────────────────────────────────

    def test_groupby_direct_median(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = """
result = df.groupby("G")["C"].median().reset_index()
chart = alt.Chart(result).mark_bar().encode(y="C:Q")
"""
        m = build_scoped_alias_map(code)
        assert ("result", "C") in m
        assert m[("result", "C")]["transform"] == "MEDIAN(_)"
        assert m[("result", "C")]["src_col"] == "C"

    def test_groupby_direct_with_rename(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = """
result = df.groupby("G")["C"].median().reset_index().rename(columns={"C": "median_wait"})
chart = alt.Chart(result).mark_bar().encode(y="median_wait:Q")
"""
        m = build_scoped_alias_map(code)
        assert ("result", "median_wait") in m
        assert m[("result", "median_wait")]["src_col"] == "C"
        assert m[("result", "median_wait")]["transform"] == "MEDIAN(_)"
        # The original column name must not appear (rename consumed it)
        assert ("result", "C") not in m

    def test_groupby_direct_multiple_keys(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = """
result = df.groupby(["G1", "G2"])["C"].sum().reset_index()
chart = alt.Chart(result).mark_bar().encode(y="C:Q")
"""
        m = build_scoped_alias_map(code)
        assert m[("result", "C")]["transform"] == "SUM(_)"
        assert ("result", "G1") in m
        assert m[("result", "G1")]["transform"] is None
        assert ("result", "G2") in m
        assert m[("result", "G2")]["transform"] is None

    def test_groupby_direct_std(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = "result = df.groupby('G')['C'].std().reset_index()\n"
        m = build_scoped_alias_map(code)
        assert m[("result", "C")]["transform"] == "STD(_)"

    def test_groupby_direct_count(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = "result = df.groupby('G')['C'].count().reset_index()\n"
        m = build_scoped_alias_map(code)
        assert m[("result", "C")]["transform"] == "COUNT(_)"

    def test_groupby_keys_passthrough(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = """
result = df.groupby("QUEUE_NAME")["QUEUED_WAIT_SECONDS"].median().reset_index()
"""
        m = build_scoped_alias_map(code)
        assert ("result", "QUEUE_NAME") in m
        assert m[("result", "QUEUE_NAME")]["transform"] is None
        assert m[("result", "QUEUE_NAME")]["src_col"] == "QUEUE_NAME"

    # ── Phase 2 extension: dict-positional .agg() ─────────────────────────────

    def test_agg_dict_positional_string(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = "result = df.groupby('G').agg({'C': 'median'})\n"
        m = build_scoped_alias_map(code)
        assert ("result", "C") in m
        assert m[("result", "C")]["transform"] == "MEDIAN(_)"

    def test_agg_dict_positional_multi_col(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = "result = df.groupby('G').agg({'C': 'median', 'D': 'sum'})\n"
        m = build_scoped_alias_map(code)
        assert m[("result", "C")]["transform"] == "MEDIAN(_)"
        assert m[("result", "D")]["transform"] == "SUM(_)"

    # ── Phase 4: standalone rename ────────────────────────────────────────────

    def test_standalone_rename(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = "df2 = df.rename(columns={'old_name': 'new_name'})\n"
        m = build_scoped_alias_map(code)
        assert ("df2", "new_name") in m
        assert m[("df2", "new_name")]["src_col"] == "old_name"
        assert m[("df2", "new_name")]["transform"] is None

    def test_standalone_rename_does_not_overwrite_phase3(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = """
result = df.groupby("G")["C"].median().reset_index().rename(columns={"C": "median_wait"})
other = result.rename(columns={"median_wait": "renamed_again"})
"""
        m = build_scoped_alias_map(code)
        # Phase 3 entry must be intact
        assert m[("result", "median_wait")]["transform"] == "MEDIAN(_)"
        # Phase 4 rename of `other` should not affect `result`
        assert ("result", "renamed_again") not in m
        assert ("other", "renamed_again") in m
        assert m[("other", "renamed_again")]["src_col"] == "median_wait"

    # ── End-to-end trace ──────────────────────────────────────────────────────

    def test_trace_groupby_direct_median(self):
        from campsite.campsite_lib.code_analysis import trace_field_provenance
        code = """
median_per_queue = (
    df_filtered.groupby("QUEUE_NAME")["QUEUED_WAIT_SECONDS"]
    .median()
    .reset_index()
    .rename(columns={"QUEUED_WAIT_SECONDS": "median_wait"})
)
chart = alt.Chart(median_per_queue).mark_bar().encode(y="median_wait:Q")
"""
        ts, root_col = trace_field_provenance(code, "median_wait", "median_per_queue", channel="y")
        assert root_col == "QUEUED_WAIT_SECONDS"
        assert ts.transforms == ["MEDIAN(_)"]
        assert ts.full_expr == "MEDIAN(QUEUED_WAIT_SECONDS)"

    def test_extract_all_provenance_pairwise_example(self):
        from campsite.campsite_lib.code_analysis import extract_all_provenance
        result = extract_all_provenance(_PAIRWISE_EXAMPLE_CODE)
        root_cols = [rp.root_col for rp in result["root_provenances"]]

        # median_wait must trace back to QUEUED_WAIT_SECONDS
        qw = next(
            (rp for rp in result["root_provenances"] if rp.root_col == "QUEUED_WAIT_SECONDS"),
            None,
        )
        assert qw is not None, f"Expected QUEUED_WAIT_SECONDS root, got: {root_cols}"
        mw_stack = next((s for s in qw.stacks if s.derived_field == "median_wait"), None)
        assert mw_stack is not None, f"median_wait stack not found under QUEUED_WAIT_SECONDS"
        assert mw_stack.transforms == ["MEDIAN(_)"]

        # QUEUE_NAME must appear (groupby key passthrough)
        assert "QUEUE_NAME" in root_cols

        # No scipy.stats calls in this example
        assert result["statistical_models"] == []


_SPEARMAN_EXAMPLE_CODE = """
import pandas as pd
import numpy as np
import altair as alt

df_filtered = df[df['NODES_REQUESTED'] > 0].copy()

df_filtered['log1p_nodes'] = np.log1p(df_filtered['NODES_REQUESTED'])
df_filtered['log1p_runtime'] = np.log1p(df_filtered['RUNTIME_SECONDS'])

df_filtered = df_filtered.dropna(subset=['log1p_nodes', 'log1p_runtime'])

n = len(df_filtered)

sample_size = min(3000, len(df_filtered))
df_sample = df_filtered.sample(n=sample_size, random_state=42).copy()

n_bins = 20
df_filtered['nodes_bin'] = pd.qcut(df_filtered['log1p_nodes'], q=n_bins, duplicates='drop')
bin_summary = (
    df_filtered.groupby('nodes_bin', observed=True)
    .agg(
        x_mid=('log1p_nodes', 'median'),
        y_med=('log1p_runtime', 'median'),
        y_q25=('log1p_runtime', lambda s: s.quantile(0.25)),
        y_q75=('log1p_runtime', lambda s: s.quantile(0.75)),
    )
    .reset_index(drop=True)
    .sort_values('x_mid')
)

scatter = alt.Chart(df_sample).mark_point(opacity=0.25, size=20).encode(
    x=alt.X('log1p_nodes:Q', title='log1p(NODES_REQUESTED)'),
    y=alt.Y('log1p_runtime:Q', title='log1p(RUNTIME_SECONDS)'),
)

trend_line = alt.Chart(bin_summary).mark_line(color='firebrick').encode(
    x=alt.X('x_mid:Q'),
    y=alt.Y('y_med:Q'),
)

trend_band = alt.Chart(bin_summary).mark_area(color='firebrick', opacity=0.15).encode(
    x=alt.X('x_mid:Q'),
    y=alt.Y('y_q25:Q'),
    y2=alt.Y2('y_q75:Q'),
)

chart = alt.vconcat(scatter + trend_band + trend_line)
"""


class TestCodeProvenanceCrossDF:
    """Tests for Stage 2c: (col, lambda) tuple in .agg() and cross-DataFrame fallback."""

    def test_agg_named_tuple_with_lambda(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = """
bin_summary = df.groupby('bin', observed=True).agg(
    y_q25=('log1p_runtime', lambda s: s.quantile(0.25)),
)
"""
        m = build_scoped_alias_map(code)
        assert ("bin_summary", "y_q25") in m
        entry = m[("bin_summary", "y_q25")]
        assert entry["src_col"] == "log1p_runtime"
        assert entry["transform"] is not None

    def test_global_fallback_single_hop(self):
        from campsite.campsite_lib.code_analysis import trace_field_provenance
        code = """
df_filtered['log1p_nodes'] = np.log1p(df_filtered['NODES_REQUESTED'])
df_sample = df_filtered.sample(n=100, random_state=42).copy()
chart = alt.Chart(df_sample).mark_point().encode(x='log1p_nodes:Q')
"""
        ts, root_col = trace_field_provenance(code, "log1p_nodes", "df_sample", channel="x")
        assert root_col == "NODES_REQUESTED"
        assert "np.log1p(_)" in ts.transforms

    def test_global_fallback_multi_hop(self):
        from campsite.campsite_lib.code_analysis import trace_field_provenance
        code = """
df_filtered['log1p_nodes'] = np.log1p(df_filtered['NODES_REQUESTED'])
bin_summary = df_filtered.groupby('bin').agg(
    x_mid=('log1p_nodes', 'median'),
).reset_index(drop=True)
chart = alt.Chart(bin_summary).mark_line().encode(x='x_mid:Q')
"""
        ts, root_col = trace_field_provenance(code, "x_mid", "bin_summary", channel="x")
        assert root_col == "NODES_REQUESTED"
        assert "MEDIAN(_)" in ts.transforms
        assert "np.log1p(_)" in ts.transforms

    def test_global_fallback_ambiguous_col_does_not_resolve(self):
        from campsite.campsite_lib.code_analysis import trace_field_provenance
        code = """
df_a['count'] = df_a['X'].str.len()
df_b['count'] = df_b['Y'].str.upper()
chart = alt.Chart(df_c).mark_bar().encode(y='count:Q')
"""
        ts, root_col = trace_field_provenance(code, "count", "df_c", channel="y")
        # Two candidates — fallback must not fire; column stays as its own root
        assert root_col == "count"
        assert ts.transforms == []

    def test_extract_all_provenance_spearman_example(self):
        from campsite.campsite_lib.code_analysis import extract_all_provenance
        result = extract_all_provenance(_SPEARMAN_EXAMPLE_CODE)
        root_cols = [rp.root_col for rp in result["root_provenances"]]

        # log1p_nodes must trace back to NODES_REQUESTED (via cross-DataFrame fallback)
        nodes_rp = next(
            (rp for rp in result["root_provenances"] if rp.root_col == "NODES_REQUESTED"),
            None,
        )
        assert nodes_rp is not None, f"Expected NODES_REQUESTED root, got: {root_cols}"
        log_stack = next((s for s in nodes_rp.stacks if s.derived_field == "log1p_nodes"), None)
        assert log_stack is not None, "log1p_nodes stack not found under NODES_REQUESTED"

        # log1p_runtime must trace back to RUNTIME_SECONDS
        rt_rp = next(
            (rp for rp in result["root_provenances"] if rp.root_col == "RUNTIME_SECONDS"),
            None,
        )
        assert rt_rp is not None, f"Expected RUNTIME_SECONDS root, got: {root_cols}"
        rt_stack = next((s for s in rt_rp.stacks if s.derived_field == "log1p_runtime"), None)
        assert rt_stack is not None, "log1p_runtime stack not found under RUNTIME_SECONDS"

        # No scipy.stats calls in this example
        assert result["statistical_models"] == []


_SPEARMAN_SCIPY_EXAMPLE_CODE = """
import pandas as pd
import numpy as np
import altair as alt
from scipy import stats

df_filtered = df[df['NODES_REQUESTED'] > 0].copy()
df_filtered['log1p_nodes'] = np.log1p(df_filtered['NODES_REQUESTED'])
df_filtered['log1p_runtime'] = np.log1p(df_filtered['RUNTIME_SECONDS'])
df_filtered['nodes_bin'] = pd.qcut(df_filtered['log1p_nodes'], q=20, duplicates='drop')

bin_summary = (
    df_filtered.groupby('nodes_bin', observed=True)
    .agg(x_mid=('log1p_nodes', 'median'), y_med=('log1p_runtime', 'median'))
    .reset_index(drop=True)
)

spearman_corr, spearman_pvalue = stats.spearmanr(
    df_filtered['log1p_nodes'], df_filtered['log1p_runtime']
)

chart = alt.Chart(bin_summary).mark_line().encode(
    x='x_mid:Q',
    y='y_med:Q',
).properties(title=f"r={spearman_corr:.3f}, p={spearman_pvalue:.4g}")
"""


class TestStatisticalModelProvenance:
    """Tests for predictor extraction in extract_statistical_model_provenance."""

    def test_spearmanr_uses_direct_arg_columns(self):
        """spearmanr with direct column args must not pick up unrelated groupby keys."""
        from campsite.campsite_lib.code_analysis import extract_statistical_model_provenance
        models = extract_statistical_model_provenance(_SPEARMAN_SCIPY_EXAMPLE_CODE)
        spearman = next((m for m in models if m["model"] == "spearmanr"), None)
        assert spearman is not None
        predictors = spearman["predictors"]
        assert "nodes_bin" not in predictors, (
            f"nodes_bin (unrelated groupby key) must not appear in predictors: {predictors}"
        )

    def test_spearmanr_traces_predictors_to_root(self):
        """spearmanr predictor columns must be traced to root dataset attributes."""
        from campsite.campsite_lib.code_analysis import extract_statistical_model_provenance
        models = extract_statistical_model_provenance(_SPEARMAN_SCIPY_EXAMPLE_CODE)
        spearman = next(m for m in models if m["model"] == "spearmanr")
        predictors = spearman["predictors"]
        assert "NODES_REQUESTED" in predictors, f"Expected NODES_REQUESTED in {predictors}"
        assert "RUNTIME_SECONDS" in predictors, f"Expected RUNTIME_SECONDS in {predictors}"

    def test_spearmanr_outputs_include_referenced_result_vars(self):
        """Result variables referenced in chart (e.g. f-string title) appear in outputs."""
        from campsite.campsite_lib.code_analysis import extract_statistical_model_provenance
        models = extract_statistical_model_provenance(_SPEARMAN_SCIPY_EXAMPLE_CODE)
        spearman = next(m for m in models if m["model"] == "spearmanr")
        outputs = spearman["outputs"]
        assert "spearman_corr" in outputs or "spearman_pvalue" in outputs

    def test_kruskal_still_uses_groupby_fallback(self):
        """kruskal(*groups) has no direct column args — groupby fallback must activate."""
        from campsite.campsite_lib.code_analysis import extract_statistical_model_provenance
        models = extract_statistical_model_provenance(_SPEC_EXAMPLE_CODE)
        kruskal = next(m for m in models if m["model"] == "kruskal")
        predictors = kruskal["predictors"]
        assert "QUEUED_WAIT_SECONDS" in predictors
        assert "QUEUE_NAME" in predictors

    def test_direct_col_extraction_minimal(self):
        """Minimal case: stats.func(df['a'], df['b']) → predictors ['a', 'b']."""
        from campsite.campsite_lib.code_analysis import _extract_call_arg_columns
        import ast
        code = "stat, pval = stats.spearmanr(df['col_a'], df['col_b'])"
        tree = ast.parse(code)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        spearman_call = next(c for c in calls if hasattr(c.func, 'attr') and c.func.attr == 'spearmanr')
        cols = _extract_call_arg_columns(spearman_call)
        assert cols == ["col_a", "col_b"]

    def test_starred_args_skipped(self):
        """Starred *groups args must not be treated as direct column subscripts."""
        from campsite.campsite_lib.code_analysis import _extract_call_arg_columns
        import ast
        code = "stat, p = stats.kruskal(*groups)"
        tree = ast.parse(code)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        kruskal_call = next(c for c in calls if hasattr(c.func, 'attr') and c.func.attr == 'kruskal')
        cols = _extract_call_arg_columns(kruskal_call)
        assert cols == []


_OLS_SPEARMAN_CODE = """
import pandas as pd
import numpy as np
import altair as alt
from scipy import stats
import statsmodels.api as sm

df_filtered = df[df['NODES_REQUESTED'] > 0].copy()
df_filtered['log1p_nodes'] = np.log1p(df_filtered['NODES_REQUESTED'])
df_filtered['log1p_runtime'] = np.log1p(df_filtered['RUNTIME_SECONDS'])
df_filtered['nodes_bin'] = pd.qcut(df_filtered['log1p_nodes'], q=10, duplicates='drop')

bin_summary = (
    df_filtered.groupby('nodes_bin', observed=True)
    .agg(median_log1p_nodes=('log1p_nodes', 'median'), median_log1p_runtime=('log1p_runtime', 'median'))
    .reset_index(drop=True)
)

corr_val, p_val = stats.spearmanr(df_filtered['log1p_nodes'], df_filtered['log1p_runtime'])

X = sm.add_constant(df_filtered['log1p_nodes'])
model = sm.OLS(df_filtered['log1p_runtime'], X).fit()

x_range = np.linspace(df_filtered['log1p_nodes'].min(), df_filtered['log1p_nodes'].max(), 100)
pred_ci = model.get_prediction(sm.add_constant(x_range))
pred_df = pred_ci.summary_frame(alpha=0.05)

reg_df = pd.DataFrame({
    'log1p_nodes': x_range,
    'ci_lower': pred_df['mean_ci_lower'].values,
    'ci_upper': pred_df['mean_ci_upper'].values,
})

sample_size = min(3000, len(df_filtered))
df_sample = df_filtered.sample(n=sample_size, random_state=42).copy()

scatter = alt.Chart(df_sample).mark_point(opacity=0.3).encode(
    x=alt.X('log1p_nodes:Q', title='log1p(NODES_REQUESTED)'),
    y=alt.Y('log1p_runtime:Q', title='log1p(RUNTIME_SECONDS)'),
)

ci_band = alt.Chart(reg_df).mark_area(opacity=0.2).encode(
    x=alt.X('log1p_nodes:Q'),
    y=alt.Y('ci_lower:Q'),
    y2=alt.Y2('ci_upper:Q'),
)

bin_dots = alt.Chart(bin_summary).mark_point(color='red', size=80).encode(
    x=alt.X('median_log1p_nodes:Q'),
    y=alt.Y('median_log1p_runtime:Q'),
)

chart = scatter + ci_band + bin_dots
"""


class TestModelOutputProvenance:
    """Tests for Stage 2d: model-output provenance (CI bands from OLS)."""

    # ── Phase 5: pd.DataFrame({...}) constructor ──────────────────────────────

    def test_phase5_pd_dataframe_basic(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = "reg_df = pd.DataFrame({'ci_lower': pred_df['mean_ci_lower'].values})\n"
        m = build_scoped_alias_map(code)
        assert ("reg_df", "ci_lower") in m
        entry = m[("reg_df", "ci_lower")]
        assert entry["src_col"] == "mean_ci_lower"
        assert entry["_src_var"] == "pred_df"
        assert entry["transform"] is None

    def test_phase5_pd_dataframe_multi_source(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = """
reg_df = pd.DataFrame({
    'ci_lower': pred_df['mean_ci_lower'].values,
    'ci_upper': pred_df['mean_ci_upper'].values,
    'log1p_nodes': x_range,
})
"""
        m = build_scoped_alias_map(code)
        assert m[("reg_df", "ci_lower")]["src_col"] == "mean_ci_lower"
        assert m[("reg_df", "ci_upper")]["src_col"] == "mean_ci_upper"
        # x_range is not a subscript — no entry
        assert ("reg_df", "log1p_nodes") not in m

    def test_phase5_non_subscript_value_skipped(self):
        from campsite.campsite_lib.code_analysis import build_scoped_alias_map
        code = "df2 = pd.DataFrame({'x': x_range, 'y': y_vals})\n"
        m = build_scoped_alias_map(code)
        assert ("df2", "x") not in m
        assert ("df2", "y") not in m

    # ── _find_model_fit_vars ──────────────────────────────────────────────────

    def test_find_model_fit_vars_ols_inline(self):
        from campsite.campsite_lib.code_analysis import _find_model_fit_vars
        import ast
        code = "model = sm.OLS(y, X).fit()\n"
        tree = ast.parse(code)
        result = _find_model_fit_vars(tree)
        assert result.get("model") == "OLS"

    def test_find_model_fit_vars_sklearn(self):
        from campsite.campsite_lib.code_analysis import _find_model_fit_vars
        import ast
        code = "clf = LinearRegression().fit(X_train, y_train)\n"
        tree = ast.parse(code)
        result = _find_model_fit_vars(tree)
        assert result.get("clf") == "LinearRegression"

    def test_find_model_fit_vars_two_step(self):
        from campsite.campsite_lib.code_analysis import _find_model_fit_vars
        import ast
        code = "m = sm.OLS(y, X)\nfitted = m.fit()\n"
        tree = ast.parse(code)
        result = _find_model_fit_vars(tree)
        assert result.get("fitted") == "OLS"

    # ── _resolve_var_to_subscript_cols ────────────────────────────────────────

    def test_resolve_var_to_subscript_cols(self):
        from campsite.campsite_lib.code_analysis import _resolve_var_to_subscript_cols
        import ast
        code = "X = sm.add_constant(df_filtered['log1p_nodes'])\n"
        tree = ast.parse(code)
        cols = _resolve_var_to_subscript_cols(tree, "X")
        assert "log1p_nodes" in cols

    # ── _build_model_output_chain ─────────────────────────────────────────────

    def test_build_model_output_chain_direct(self):
        from campsite.campsite_lib.code_analysis import _build_model_output_chain
        import ast
        code = "pred_ci = model.get_prediction(sm.add_constant(x_range))\n"
        tree = ast.parse(code)
        chain = _build_model_output_chain(tree, {"model"})
        assert chain.get("pred_ci") == "model"

    def test_build_model_output_chain_transitive(self):
        from campsite.campsite_lib.code_analysis import _build_model_output_chain
        import ast
        code = """
pred_ci = model.get_prediction(sm.add_constant(x_range))
pred_df = pred_ci.summary_frame(alpha=0.05)
"""
        tree = ast.parse(code)
        chain = _build_model_output_chain(tree, {"model"})
        assert chain.get("pred_ci") == "model"
        assert chain.get("pred_df") == "model"

    # ── Integration ───────────────────────────────────────────────────────────

    def test_ci_columns_in_model_derived(self):
        from campsite.campsite_lib.code_analysis import extract_all_provenance
        result = extract_all_provenance(_OLS_SPEARMAN_CODE)
        derived = result["model_derived_columns"]
        derived_fields = {d.derived_field for d in derived}
        assert "ci_lower" in derived_fields, f"ci_lower not in model_derived_columns: {derived_fields}"
        assert "ci_upper" in derived_fields, f"ci_upper not in model_derived_columns: {derived_fields}"

    def test_ci_root_inputs_traced_to_data_attrs(self):
        from campsite.campsite_lib.code_analysis import extract_all_provenance
        result = extract_all_provenance(_OLS_SPEARMAN_CODE)
        derived = result["model_derived_columns"]
        ci_lower = next(d for d in derived if d.derived_field == "ci_lower")
        assert "NODES_REQUESTED" in ci_lower.all_root_inputs, (
            f"Expected NODES_REQUESTED in root inputs, got: {ci_lower.all_root_inputs}"
        )
        assert "RUNTIME_SECONDS" in ci_lower.all_root_inputs, (
            f"Expected RUNTIME_SECONDS in root inputs, got: {ci_lower.all_root_inputs}"
        )

    def test_model_class_correct(self):
        from campsite.campsite_lib.code_analysis import extract_all_provenance
        result = extract_all_provenance(_OLS_SPEARMAN_CODE)
        derived = result["model_derived_columns"]
        ci_lower = next(d for d in derived if d.derived_field == "ci_lower")
        assert ci_lower.model_class == "OLS"

    def test_model_derived_not_in_root_provenances(self):
        from campsite.campsite_lib.code_analysis import extract_all_provenance
        result = extract_all_provenance(_OLS_SPEARMAN_CODE)
        root_cols = {rp.root_col for rp in result["root_provenances"]}
        all_derived_fields = {s.derived_field for rp in result["root_provenances"] for s in rp.stacks}
        assert "ci_lower" not in root_cols
        assert "ci_upper" not in root_cols
        assert "ci_lower" not in all_derived_fields
        assert "ci_upper" not in all_derived_fields


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
