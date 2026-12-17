from pathlib import Path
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


class TestIRComments:
    """Tests for # line and /* */ block comments in IR strings."""

    def test_trailing_line_comment_ignored(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        plain = parse_hypothesis("AVG(salary) > 50000")
        commented = parse_hypothesis("AVG(salary) > 50000  # pay floor")

        assert not commented.is_partial
        assert hypothesis_to_dict(commented.hypothesis) == hypothesis_to_dict(plain.hypothesis)
        assert len(commented.comments) == 1
        c = commented.comments[0]
        assert c.kind == "line"
        assert c.text == "pay floor"
        assert (c.start, c.end) == (21, 32)

    def test_multiline_let_with_line_comments(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        text = (
            "LET EXPR @e.treated := AVG(y) WHERE (g = 1);  # treated mean\n"
            "    EXPR @e.control := AVG(y) WHERE (g = 0)   # control mean\n"
            "IN @e.treated - @e.control > 0  # positive effect"
        )
        parse_result = parse_hypothesis(text)
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert not parse_result.is_partial
        assert d["type"] == "bound_hypothesis"
        assert len(d["bindings"]) == 2
        assert [c.text for c in parse_result.comments] == [
            "treated mean", "control mean", "positive effect",
        ]

    def test_block_comment_across_lines(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        plain = parse_hypothesis("AVG(salary) > AVG(bonus)")
        commented = parse_hypothesis("/* H1: salary\n   beats bonus */\nAVG(salary) > /* ref */ AVG(bonus)")

        assert not commented.is_partial
        assert hypothesis_to_dict(commented.hypothesis) == hypothesis_to_dict(plain.hypothesis)
        assert [(c.kind, c.text) for c in commented.comments] == [
            ("block", "H1: salary\n   beats bonus"), ("block", "ref"),
        ]

    def test_hash_inside_string_is_not_comment(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        parse_result = parse_hypothesis('salary WHERE (dept = "R#D /* x */") > 50000')
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert not parse_result.is_partial
        assert parse_result.comments == []
        assert d["event"]["quantity"]["predicate"]["value"] == "R#D /* x */"

    def test_block_comment_next_to_division(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        plain = parse_hypothesis("AVG(x) / COUNT(*) > 0")
        commented = parse_hypothesis("AVG(x) /* c */ / COUNT(*) > 0")

        assert not commented.is_partial
        assert hypothesis_to_dict(commented.hypothesis) == hypothesis_to_dict(plain.hypothesis)

    def test_recovery_ignores_comparator_in_comment(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        # "E[x]" forces recovery; the ">" in the comment must not be the split point
        parse_result = parse_hypothesis("E[x] # ratio > 1\n<= 5")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert parse_result.is_partial
        assert d["event"]["comparator"] == "<="
        assert d["event"]["referent"]["type"] == "const"
        assert parse_result.comments[0].text == "ratio > 1"

    def test_recovery_quantity_ending_in_comment(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, hypothesis_to_dict

        # Quantity segment ends in a comment; recovery must not comment out its " > 0" wrapper
        parse_result = parse_hypothesis("AVG(x) # mean\n> E[y]")
        d = hypothesis_to_dict(parse_result.hypothesis)

        assert parse_result.is_partial
        assert d["event"]["quantity"]["type"] != "error"
        assert [e.boundary for e in parse_result.errors] == ["referent"]

    def test_parse_result_to_dict_includes_comments(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis, parse_result_to_dict

        d = parse_result_to_dict(parse_hypothesis("x > 0 # note"))

        assert d["comments"] == [
            {"type": "comment", "kind": "line", "text": "note", "start": 6, "end": 12,
             "scope": "clause", "anchor": 0},
        ]
        assert d["clauses"][0]["kind"] == "event"


class _StubResponse:
    def __init__(self, content, stop_reason="end_turn", output_tokens=0):
        self.content = content
        self.response_metadata = {"stop_reason": stop_reason}
        self.usage_metadata = {"input_tokens": 10, "output_tokens": output_tokens}


class _StubLLM:
    """Returns queued responses in order and records each prompt."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0)


class TestIREmptyResponse:
    """Tests for handling LLM responses that contain no text during IR generation."""

    @pytest.fixture
    def ir_mod(self, monkeypatch):
        from campsite.campsite_lib.pipeline import ir

        self.logged = []
        monkeypatch.setattr(ir, "log", self.logged.append)
        return ir

    def _install(self, monkeypatch, ir_mod, responses):
        stub = _StubLLM(responses)
        monkeypatch.setattr(ir_mod, "get_llm_instance", lambda: stub)
        return stub

    def test_thinking_only_response_logs_diagnostic(self, ir_mod):
        resp = _StubResponse([{"type": "thinking", "thinking": "..."}],
                             stop_reason="refusal", output_tokens=42)

        assert ir_mod._response_text(resp, "ir_gen") == ""
        assert len(self.logged) == 1
        assert "stop_reason=refusal" in self.logged[0]
        assert "blocks=['thinking']" in self.logged[0]
        assert "output_tokens=42" in self.logged[0]

    def test_text_response_does_not_log(self, ir_mod):
        resp = _StubResponse([{"type": "thinking", "thinking": "..."},
                              {"type": "text", "text": "x > 0"}])

        assert ir_mod._response_text(resp, "ir_gen") == "x > 0"
        assert self.logged == []

    def test_empty_first_response_regenerates_instead_of_repairing(self, monkeypatch, ir_mod):
        import asyncio

        stub = self._install(monkeypatch, ir_mod, [
            _StubResponse([]),
            _StubResponse([{"type": "text", "text": "AVG(x) > 0  # mean is positive"}]),
        ])
        ir_text, parse_result = asyncio.run(
            ir_mod._generate_ir_with_retry("mean x is positive", {"columns": ["x"]})
        )

        assert ir_text == "AVG(x) > 0  # mean is positive"
        assert not parse_result.is_partial
        assert len(stub.prompts) == 2
        assert all("Previous (invalid) IR output" not in p for p in stub.prompts)

    def test_unparsable_response_still_uses_repair_prompt(self, monkeypatch, ir_mod):
        import asyncio

        stub = self._install(monkeypatch, ir_mod, [
            _StubResponse([{"type": "text", "text": "E[x] >"}]),
            _StubResponse([{"type": "text", "text": "AVG(x) > 0"}]),
        ])
        ir_text, _ = asyncio.run(
            ir_mod._generate_ir_with_retry("mean x is positive", {"columns": ["x"]})
        )

        assert ir_text == "AVG(x) > 0"
        assert "Previous (invalid) IR output" in stub.prompts[1]

    def test_prompts_share_guidance_without_thinking_request(self, ir_mod):
        # Asking the model to write its "thinking" into comments triggers stop_reason=refusal
        fmt = dict(grammar="G", hypothesis="H", columns="C", previous_ir="P", errors="E")
        gen = ir_mod._IR_GEN_PROMPT.format(**fmt)
        retry = ir_mod._IR_RETRY_PROMPT.format(**fmt)

        assert ir_mod._COMMENT_GUIDANCE in gen
        assert ir_mod._COMMENT_GUIDANCE in retry
        assert "thinking" not in ir_mod._COMMENT_GUIDANCE.lower()

    def test_run_ir_stops_when_every_attempt_is_empty(self, monkeypatch, ir_mod):
        import asyncio

        self._install(monkeypatch, ir_mod, [_StubResponse([]) for _ in range(3)])

        async def _no_artifact(*args, **kwargs):
            raise AssertionError("artifact generation must not run on empty IR")

        monkeypatch.setattr(ir_mod, "generate_artifact_ir", _no_artifact)
        result = asyncio.run(ir_mod.run_ir("H_EMPTY", "mean x is positive", {"columns": ["x"]}))

        assert result.ir_text == ""
        assert "empty output" in result.error


class TestIRFenceStripping:
    """Tests for stripping a Markdown code fence that wraps the whole IR response."""

    @pytest.fixture
    def ir_mod(self, monkeypatch):
        from campsite.campsite_lib.pipeline import ir

        self.logged = []
        monkeypatch.setattr(ir, "log", self.logged.append)
        return ir

    def _text(self, ir_mod, text):
        return ir_mod._response_text(_StubResponse([{"type": "text", "text": text}]), "ir_gen")

    def test_strips_plain_fence(self, ir_mod):
        from campsite.campsite_lib.ir_parser import parse_hypothesis

        text = self._text(ir_mod, "```\n# mean is positive\nAVG(x) > 0\n```")

        assert text == "# mean is positive\nAVG(x) > 0"
        assert not parse_hypothesis(text).is_partial
        assert any("Stripped wrapping code fence" in m for m in self.logged)

    def test_strips_fence_with_language_tag(self, ir_mod):
        assert self._text(ir_mod, "```ir\nAVG(x) > 0\n```") == "AVG(x) > 0"

    def test_unfenced_output_unchanged(self, ir_mod):
        assert self._text(ir_mod, "/* note */\nAVG(x) > 0") == "/* note */\nAVG(x) > 0"
        assert self.logged == []

    def test_fence_with_trailing_prose_left_for_retry(self, ir_mod):
        # Only a fence wrapping the entire response is stripped
        raw = "```\nAVG(x) > 0\n```\nThis encodes the mean."
        assert self._text(ir_mod, raw) == raw


class TestActiveModel:
    """The configured model drives cost rates and the cost summary's model field."""

    def test_cost_summary_records_active_model(self, monkeypatch, tmp_path):
        import json
        from campsite.campsite_lib import utils
        from campsite.campsite_lib.pipeline.disk_io import write_cost_summary

        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.setattr(utils, "ANTHROPIC_MODEL", "claude-opus-5")
        write_cost_summary(tmp_path, [])

        assert json.loads((tmp_path / "cost_summary.json").read_text())["model"] == "claude-opus-5"
        assert utils.compute_cost(1_000_000, 0) == 5.0

        monkeypatch.setattr(utils, "ANTHROPIC_MODEL", "claude-sonnet-5")
        assert utils.compute_cost(1_000_000, 0) == 2.0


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

    def test_ir_check_smoke(self):
        """The IR-only check path (server /parse) runs on valid IR without an LLM."""
        from campsite.campsite_lib.extract.check import check_artifacts
        res = check_artifacts(ir_text="MEDIAN(QUEUED_WAIT_SECONDS) != 0 ACROSS EACH(QUEUE_NAME)")
        assert res["ir"]["fields"]["event.partition"] == "omnibus"
        assert isinstance(res["failures"], list)

class TestGroundTruth:
    """Ground-truth loading for the extractor evaluation harness."""

    RUN_DIR = __import__("pathlib").Path(__file__).parent.parent / "results" / "run_20260825_combined"

    def _gt(self):
        if not self.RUN_DIR.exists():
            pytest.skip("human-coded run not available")
        from campsite.campsite_lib.extract.ground_truth import load_ground_truth
        return load_ground_truth(self.RUN_DIR)

    def test_correction_overrides_displayed(self):
        gt = self._gt()
        e = gt["H01"]["vis_c1"]["event.partition"]
        assert e.corrected and e.value == "omnibus"
        # corrections stored as JSON text are decoded
        conds = gt["H01"]["vis_c1"]["conditions"].value
        assert isinstance(conds, list) and conds[0]["attr"] == "QUEUE_NAME"

    def test_uncorrected_keeps_displayed(self):
        gt = self._gt()
        e = gt["H01"]["ir"]["comparator"]
        assert not e.corrected and e.value == e.displayed == "!="

    def test_stale_uncorrected_unverified(self):
        gt = self._gt()
        e = gt["H29"]["ir"]["conditions"]
        assert not e.corrected and not e.verified

    def test_split_partitions_all_hypotheses(self):
        from campsite.campsite_lib.extract.ground_truth import load_split
        split = load_split()
        ids = [f"H{i:02d}" for i in range(1, 37)]
        assert sorted(split["dev"] + split["test"]) == ids
        assert not set(split["dev"]) & set(split["test"])


class TestCodebook:
    """Codebook normalisation: vocabulary aliases and structured values."""

    def _n(self, field, value, columns=None):
        from campsite.campsite_lib.extract.codebook import normalize
        return normalize(field, value, columns)

    def test_categorical_aliases(self):
        assert self._n("qty.uncertainty.propagation", "direct") == "captured"
        assert self._n("qty.uncertainty.propagation", "push-forward") == "captured"
        assert self._n("ref.type", "threhsold") == "threshold"
        assert self._n("comparator", "NOT BETEEN") == "NOT BETWEEN"
        assert self._n("comparator", "< ") == "<"
        assert self._n("qty.type", "diff-in-diff-contrast") == "diff-of-diff-contrast"
        assert self._n("event.partition", "none") == "single"

    def test_set_valued_fields_are_order_insensitive(self):
        a = self._n("qty.uncertainty.form", "p-value, interval")
        b = self._n("qty.uncertainty.form", "interval, p-value ")
        assert a == b == ["interval", "p-value"]
        assert self._n("qty.uncertainty.form", "NA") == []
        assert self._n("qty.uncertainty.form", "information-criterion") == ["information criterion"]
        assert self._n("qty.uncertainty.type", "modeled, dervied") == ["derived", "modeled"]

    def test_none_is_not_na(self):
        assert self._n("qty.uncertainty.form", None) is None
        assert self._n("comparator", None) is None

    def test_root_equivalences(self):
        cols = ["COBALT_JOBID", "EXIT_CODE"]
        a = self._n("qty.root", "COUNT(*) WHERE EXIT_CODE != 0 / COUNT(*)", cols)
        b = self._n("qty.root", "(COUNT(COBALT_JOBID) WHERE EXIT_CODE != 0) / COUNT(COBALT_JOBID)", cols)
        c = self._n("qty.root", "SUM(EXIT_CODE != 0) / n()", cols)
        assert a == b == c

    def test_root_column_snapping_and_thorn(self):
        cols = ["GPU_UTILIZATION_AVG", "GPU_POWER_USAGE_AVG"]
        assert (self._n("qty.root", "CORR(GPU_UTLILIZATION_AVG, GPU_POWER_USAGE_AVG)", cols)
                == self._n("qty.root", "CORR(GPU_POWER_USAGE_AVG, GPU_UTILIZATION_AVG)", cols))
        assert self._n("ref.value", "Þ") == self._n("ref.value", "ᚦ") == "ᚦ"

    def test_prose_templates(self):
        assert (self._n("qty.root", "slope of cpu_used over processors_req")
                == self._n("qty.root", "SLOPE(cpu_used ~ processors_req)"))
        assert (self._n("qty.root", "correlation between A and B")
                == self._n("qty.root", "CORR(B, A)"))
        assert self._n("qty.root", "association between x monthly").startswith("text:")

    def test_ref_value_numbers(self):
        assert self._n("ref.value", "10000.0") == self._n("ref.value", 10000) == "10000"
        assert self._n("ref.value", "2, -2") == self._n("ref.value", "-2, 2")

    def test_conditions(self):
        a = self._n("conditions", '[{"attr":"cpu_eff","role":"contrast-arm","values":"{<= 0.030006, any}","ordered":true}]')
        b = self._n("conditions", [{"attr": "cpu_eff", "role": "contrast-arm", "values": "{all, <=0.030006}", "ordered": True}])
        assert a == b
        assert self._n("conditions", "NA") == []

    def test_models(self):
        a = self._n("qty.model", [{"assumptions": ["Kruskal-Wallis test"], "outcomes": ["QUEUED_WAIT_SECONDS"], "predictors": ["QUEUE_NAME"]}])
        b = self._n("qty.model", [{"model": "kruscal_wallis", "characteristic": "p_value", "outcome": "QUEUED_WAIT_SECONDS",
                                   "predictors": ["QUEUE_NAME"], "assumptions": []}])
        assert a == b
        assert self._n("qty.model", "NA") == self._n("qty.model", []) == []
        u = self._n("qty.model", [{"assumptions": ["x"], "outcomes": "Þ", "predictors": "underspecified"}])
        assert '"ᚦ"' in u[0]


class TestStandardizedVocabulary:
    """Standardized NL codebook (normalized_ground_truth_docs): canonical forms, legacy aliases."""

    def _n(self, field, value, columns=None):
        from campsite.campsite_lib.extract.codebook import normalize
        return normalize(field, value, columns)

    def test_proportion_and_count(self):                         # CB-04, CB-05
        p = self._n("qty.root", "PROPORTION(EXIT_CODE != 0)")
        assert p == "PROPORTION(EXIT_CODE != 0)"
        assert p == self._n("qty.root", "SUM(EXIT_CODE != 0) / n()") == self._n("qty.root", "COUNT(*) WHERE EXIT_CODE != 0 / COUNT(*)")
        assert p != self._n("qty.root", "P(EXIT_CODE != 0)")       # observed share vs modeled probability
        assert self._n("qty.root", "COUNT(host-hours)") == self._n("qty.root", "COUNT(jobs)") == "COUNT(*)"
        assert self._n("qty.root", "COUNT(SLOPE(y ~ x))") == "COUNT(SLOPE(y ~ x))"

    def test_association_quantile(self):                         # CB-06, CB-15, CB-18
        assert self._n("qty.root", "ASSOCIATION(B, A)") == self._n("qty.root", "CORR(A, B)") == "ASSOCIATION(A, B)"
        assert self._n("qty.root", "ASSOCIATION(y, x)") != self._n("qty.root", "SLOPE(y ~ x)")
        q = self._n("ref.value", "QUANTILE(x, 0.75)")
        assert q == self._n("ref.value", "PERCENTILE(x, 75)") == self._n("ref.value", "QUARTILE(x, 3)") == "QUANTILE(x, 0.75)"

    def test_cross_and_time_grain(self):                         # CB-09, CB-13
        new = [{"cross": [{"attr": "HOST", "role": "unit-change", "values": "each", "ordered": False},
                          {"attr": "TIMESTAMP", "role": "unit-change", "values": "hour", "ordered": True}]}]
        old = [{"attr": ["HOST", "TIMESTAMP"], "role": "cross-product", "values": "each", "ordered": False},
               {"attr": "HOST", "role": "unit-change", "values": "each", "ordered": False},
               {"attr": "TIMESTAMP", "role": "unit-change", "values": "hour", "ordered": True}]
        assert self._n("conditions", new) == self._n("conditions", old)
        a = self._n("conditions", [{"attr": "week(timestamp)", "role": "unit-change", "values": "each week", "ordered": True}])
        b = self._n("conditions", [{"attr": "timestamp", "role": "unit-change", "values": "week", "ordered": True}])
        assert a == b == ["timestamp|unit-change|week|true"]

    def test_arm_tokens(self):                                   # CB-08
        f = lambda v: self._n("conditions", [{"attr": "x", "role": "filter", "values": v}])
        assert f("{a, all}") == f("{a, ALL}") == f("{a, any}")
        assert f("{a, all_other_hosts}") == f("{a, COMPLEMENT}") != f("{a, ALL}")

    def test_cb11_condition_values(self):                        # CB-11
        from campsite.campsite_lib.extract.values import cb11_arm_label, cb11_condition
        c = lambda attr, role, v: cb11_condition({"attr": attr, "role": role, "values": v})["values"]
        assert c("Q", "partition-key", "each") == "EACH(Q)"
        assert c("Q", "partition-key", "each as $a") == "EACH(Q) AS $a"
        assert c("Q", "filter", "{tiny, nre-priority}") == "Q IN {tiny, nre-priority}"
        assert c("H", "filter", "= x3001c0s1b0n0") == "H = x3001c0s1b0n0"
        assert c("N", "filter", "> 0 AND < 5") == "N > 0 AND N < 5"
        assert c("p", "filter", 'contains "gpu"') == 'CONTAINS(p, "gpu") = True'
        assert c("w", "filter", "nonmissing") == "NONMISSING(w) = True"
        assert c("p", "filter", "top_5_by_record_count") == "p IN TOP(5, BY COUNT(*))"
        assert c("H", "contrast-arm", "{top_decile_by_observation_count, all_other_hosts}") == \
            ["H IN TOP(0.10, BY COUNT(*))", "COMPLEMENT"]
        assert c("N", "contrast-arm", "{>= 16, = 1}") == ["N >= 16", "N = 1"]
        assert c("u", "contrast-arm", "{c6b628f, all}") == ["u = c6b628f", "ALL"]
        assert c("q", "contrast-arm", "{MAX(q), QUANTILE(q, 0.75)}") == ["MAX(q)", "QUANTILE(q, 0.75)"]
        assert c("A", "contrast-arm-outer", "{Discretionary, $a}") == ["A = Discretionary", "$a"]
        for attr, role, v in [("Q", "partition-key", "EACH(Q) AS $a"), ("Q", "filter", "Q IN {a, b}"),
                              ("p", "filter", "p IN TOP(5, BY COUNT(*))"), ("N", "contrast-arm", ["N >= 16", "N = 1"]),
                              ("w", "filter", "NONMISSING(w) = True"), ("H", "unit-change", "each")]:
            assert c(attr, role, v) == v                                  # idempotent on CB-11
        assert [cb11_arm_label(i, "N") for i in ["N >= 16", "N = 1", "ALL", "MAX(N)"]] == [">= 16", "1", "ALL", "MAX(N)"]

    def test_cb11_normalizes_like_legacy(self):                   # CB-11: legacy and CB-11 compare equal
        legacy = [{"attr": "Q", "role": "filter", "values": "{tiny, debug}", "ordered": False},
                  {"attr": "Q", "role": "partition-key", "values": "each as $a", "ordered": False},
                  {"attr": "N", "role": "filter", "values": ">= 5400", "ordered": True},
                  {"attr": "N", "role": "contrast-arm", "values": "{>= 16, = 1}", "ordered": True}]
        cb11 = [{"attr": "Q", "role": "filter", "values": "Q IN {debug, tiny}", "ordered": False},
                {"attr": "Q", "role": "partition-key", "values": "EACH(Q) AS $a", "ordered": False},
                {"attr": "N", "role": "filter", "values": "N >= 5400", "ordered": True},
                {"attr": "N", "role": "contrast-arm", "values": ["N >= 16", "N = 1"], "ordered": True}]
        assert self._n("conditions", legacy) == self._n("conditions", cb11)
        assert self._n("conditions", legacy) != self._n("conditions", [{**legacy[2], "values": ">= 5401"}] + legacy[:2] + legacy[3:])
        from campsite.campsite_lib.extract.codebook import to_canonical
        assert self._n("conditions", to_canonical("conditions", legacy)) == self._n("conditions", legacy)

    def test_model_schema(self):                                 # CB-07
        new = [{"family": "kruskal_wallis", "params": {}, "outcome": ["W"], "predictors": [], "spec": []}]
        old = [{"assumptions": ["Kruskal-Wallis test"], "outcomes": ["W"], "predictors": ["Q"]}]
        assert self._n("qty.model", new) == self._n("qty.model", old)       # test: groupings are conditions
        sp_new = [{"family": "spearman_rank", "params": {}, "outcome": ["a", "b"], "predictors": [], "spec": []}]
        sp_old = [{"assumptions": ["Spearman Rank Test"], "outcome": "", "predictors": ["b", "a"]}]
        assert self._n("qty.model", sp_new) == self._n("qty.model", sp_old)
        mix = lambda k, a: self._n("qty.model", [{"family": "mixture", "params": {"k": k}, "outcome": ["y"],
                                                 "predictors": ["ᚦ"], "spec": []}]) == \
            self._n("qty.model", [{"assumptions": [a], "outcomes": "y", "predictors": "Þ"}])
        assert mix(2, "two-component mixture") and mix(1, "one component logramithic")
        assert not mix(2, "one component logramithic")
        reg = lambda preds: self._n("qty.model", [{"family": "robust_regression", "params": {}, "outcome": ["y"],
                                                  "predictors": preds, "spec": ["Huber"]}])
        assert reg(["x"]) == self._n("qty.model", [{"assumptions": ["robust regression", "Huber RLM"],
                                                    "outcome": "y", "predictors": ["x"]}])
        assert reg([]) != reg(["ᚦ"])                                          # CB-19: ruled out vs open

    def test_to_canonical_display_forms(self):
        from campsite.campsite_lib.extract.codebook import to_canonical as t
        assert t("qty.root", "COUNT(*) WHERE s = 'F' / COUNT(*)") == 'PROPORTION(s = "F")'
        assert t("qty.root", "COUNT(host-hours)") == "COUNT(*)"
        assert t("qty.root", "CORR(b, a)") == "ASSOCIATION(a, b)"
        assert t("ref.value", "PERCENTILE(x, 75)") == "QUANTILE(x, 0.75)"
        assert t("qty.root", "SLOPE(y ~ part_gpu-h100, hour)") == "SLOPE(y ~ part_gpu-h100, hour)"   # untouched
        assert t("ref.value", "Þ") == "ᚦ" and t("qty.root", "slope ? unknown") == "slope ? unknown"
        conds = t("conditions", [
            {"attr": "HOST", "role": "unit-change", "values": "each", "ordered": False},
            {"attr": "TS", "role": "unit-change", "values": "hour", "ordered": True},
            {"attr": ["HOST", "TS"], "role": "cross-product", "values": "each", "ordered": False},
            {"attr": "x", "role": "contrast-arm", "values": "{<= 3, all}", "ordered": True},
            {"attr": "WEEK(ts)", "role": "unit-change", "values": "each", "ordered": True}])
        assert conds[0] == {"cross": [{"attr": "HOST", "role": "unit-change", "values": "each", "ordered": False},
                                      {"attr": "TS", "role": "unit-change", "values": "hour", "ordered": True}]}
        assert conds[1]["values"] == ["x <= 3", "ALL"]                           # CB-11 arm list
        assert (conds[2]["attr"], conds[2]["values"]) == ("ts", "week")
        models = t("qty.model", [{"assumptions": ["two-regime Hidden Markov model", "gaussian emissions"],
                                  "outcomes": "y", "predictors": "Þ"}])
        assert models == [{"family": "hidden_markov_model", "params": {"states": 2}, "outcome": ["y"],
                           "predictors": ["ᚦ"], "spec": ["gaussian emissions"]}]
        sym = t("qty.model", [{"assumptions": ["spearman rank test"], "outcomes": [], "predictors": ["a", "b"]}])
        assert sym[0]["outcome"] == ["a", "b"] and sym[0]["predictors"] == []

    def test_to_canonical_preserves_normalized_value_and_is_idempotent(self):
        from campsite.campsite_lib.extract.codebook import normalize as n, to_canonical as t
        samples = {
            "qty.root": ["SUM(EXIT_CODE != 0) / n()", "MAX(q) / PERCENTILE(q, 75)", "CORR(x, y)", "MEDIAN(w)"],
            "ref.value": ["QUARTILE(x, 3)", "0.01", "MEDIAN(*)"],
            "conditions": [[{"attr": ["A", "B"], "role": "cross-product", "values": "each", "ordered": False},
                            {"attr": "A", "role": "unit-change", "values": "each", "ordered": False},
                            {"attr": "B", "role": "unit-change", "values": "hour", "ordered": True}],
                           [{"attr": "week(t)", "role": "unit-change", "values": "each week", "ordered": True}]],
            "qty.model": [[{"assumptions": ["Kruskal-Wallis test"], "outcomes": ["W"], "predictors": ["Q"]}],
                          [{"assumptions": ["robust regression", "Huber RLM"], "outcome": "y", "predictors": ["x"]}]],
        }
        for f, vals in samples.items():
            for v in vals:
                c = t(f, v)
                assert n(f, c) == n(f, v) and t(f, c) == c, (f, v, c)

    def test_nl_ground_truth_is_standardized_sheet(self):
        from campsite.campsite_lib.extract.ground_truth import load_ground_truth, load_nl_ground_truth
        run = Path(__file__).resolve().parents[1] / "results" / "run_20260825_combined"
        if not run.exists():
            pytest.skip("human-coded run not available")
        nl = load_nl_ground_truth()
        assert sorted(nl) == [f"H{i:02d}" for i in range(1, 37)]
        gt = load_ground_truth(run)
        e = gt["H32"]["nl"]["conditions"]                 # nl correction ([]) is superseded by the sheet
        assert e.value == nl["H32"]["conditions"] and not e.corrected and e.verified
        assert gt["H01"]["nl"]["ref.value"].value == "ᚦ"
        assert gt["H02"]["nl"]["qty.model"].value[0]["family"] == "kruskal_wallis"

    def test_nl_extractor_model_schema(self):
        from campsite.campsite_lib.nl_extractors import QtyModelNLExtractor
        out = QtyModelNLExtractor().normalize([{"family": "Kruskal-Wallis", "outcome": "x"},
                                               {"assumptions": ["two-component Gaussian mixture"]}])
        assert [m["family"] for m in out] == ["kruskal_wallis", "mixture"]
        assert set(out[0]) == {"family", "params", "outcome", "predictors", "spec"}


class TestGrammarParity:
    """The Lark grammar accepts every production of grammar.peg."""

    PEG_EXAMPLES = [
        # event forms
        "MEDIAN(x) > 0", "MEDIAN(x) BETWEEN (1, 2)", "MEDIAN(x) IN {1, 2}",
        "MEDIAN(x) ᚦ 3", "MEDIAN(x) > ᚦ", "MEDIAN(x) BETWEEN ᚦ", "MEDIAN(x) IN ᚦ", "MEDIAN(x) ᚦ ᚦ",
        # referents
        "MEDIAN(x) > MEDIAN(y)", "MEDIAN(x) > {1, MEDIAN(y)}",
        # quantity / expressions
        "NORMAL(x) > 0", "(MEDIAN(x) - MEDIAN(y)) > 0", "MEDIAN(x) WHERE y = 1 > 0",
        "COUNT(*) > 0", "ᚦ(x) > 0", "LOG1P(x) > 0", "MEDIAN(x) BY EACH(WEEK(t)) > 0",
        "COUNT(*) BY EACH(a) X EACH(HOUR(t)) > 0",
        "p_value(kruscal_wallis([g], [MEDIAN(y)])) < 0.01", "expectation(ols([ᚦ], [y])) > 0",
        # predicates
        "MEDIAN(x) WHERE NOT (a = 1 AND b < 2) OR c IN {\"u\", \"v\"} > 0",
        "MEDIAN(x) WHERE a BETWEEN (1, 2) > 0", "MEDIAN(x) WHERE a = 1 ^ b = 2 v c = 3 > 0",
        "MEDIAN(x) WHERE ᚦ(COUNT(id)) <= 5 > 0", "MEDIAN(x) WHERE (a + b) > 1 > 0",
        # scopes and partitions
        "MEDIAN(x) > 0 ACROSS EACH(g)", "MEDIAN(x) > 0 WITHIN EACH(g)",
        "MEDIAN(x) > 0 ACROSS EACH(g) WITHIN EACH(h)", "MEDIAN(x) > 0 ACROSS EACH(g) X EACH(h)",
        "MEDIAN(x) > 0 ACROSS EACH(g) AS $a WHERE g IN {\"u\", \"v\"}",
        "MEDIAN(x) > 0 ACROSS PAIRS(g) AS ($a, $b)",
        # bindings
        "LET SUBJECT @s.m := MEDIAN(x); EXPR @e.d := @s.m - 1; PREDICATE @p.ok := y > 0 "
        "IN @e.d WHERE @p.ok > 0",
        "LET PREDICATE @p.q := g IN {\"a\", \"b\"} IN MEDIAN(x) > 0 ACROSS EACH(g) WHERE @p.q",
        "LET EXPR @e.f := x IN MEDIAN(x) WHERE @e.f > 0 > 0",
    ]

    def test_peg_productions_parse(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis

        failures = [(t, [e.message for e in r.errors])
                    for t in self.PEG_EXAMPLES for r in [parse_hypothesis(t)] if r.errors]
        assert failures == []

    def test_all_pipeline_irs_parse(self):
        import glob
        from pathlib import Path
        from campsite.campsite_lib.ir_parser import parse_hypothesis

        root = Path(__file__).parent.parent / "results"
        paths = glob.glob(str(root / "run_20260825_combined/ir/*/ir.txt")) + \
            glob.glob(str(root / "run_20261016_combined/ir/*/ir.txt"))
        if not paths:
            pytest.skip("pipeline runs not available")
        failures = [p for p in paths if parse_hypothesis(Path(p).read_text()).errors]
        assert failures == []


class TestClausesAndAnchoring:
    """Clause segmentation, clause-wise recovery and comment anchoring."""

    TEXT = (
        "/* Translator's notes: overall */\n"
        "LET\n"
        "  # the rate\n"
        "  EXPR @e.r := (COUNT(*) WHERE s = \"F\") / COUNT(*);\n"
        "  # target groups\n"
        "  PREDICATE @p.g := g IN {\"a\", \"b\"}\n"
        "IN\n"
        "  # the claim\n"
        "  STDDEV(@e.r)\n"
        "  # ... is positive\n"
        "  > 0\n"
        "  # by group\n"
        "  ACROSS EACH(g) WHERE @p.g\n"
    )

    def test_segments(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis

        r = parse_hypothesis(self.TEXT)
        assert not r.errors
        assert [(c.kind, c.name) for c in r.clauses] == [
            ("binding", "@e.r"), ("binding", "@p.g"), ("event", None), ("across", None)]

    def test_anchors(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis

        r = parse_hypothesis(self.TEXT)
        anchors = {c.text: (c.scope, r.clauses[c.anchor].kind if c.anchor is not None else None)
                   for c in r.comments}
        assert anchors["Translator's notes: overall"] == ("hypothesis", None)
        assert anchors["the rate"] == ("clause", "binding")
        assert anchors["the claim"] == ("clause", "event")
        assert anchors["... is positive"] == ("clause", "event")   # inside a multi-line event
        assert anchors["by group"] == ("clause", "across")

    def test_recovery_keeps_bindings_and_scope(self):
        from campsite.campsite_lib.ir_parser import parse_hypothesis

        # the event's quantity is unparseable; bindings and the partition must survive
        r = parse_hypothesis("LET EXPR @e.r := MEDIAN(x) IN E[@e.r] > 0 ACROSS EACH(g)")
        assert r.is_partial
        assert [e.boundary for e in r.errors] == ["quantity"]
        assert r.hypothesis.bindings[0].name == "@e.r"
        assert r.hypothesis.body.across_partition.grouping_key.attr == "g"
        assert r.hypothesis.body.event.referent.value == 0.0


class TestIRExtractor:
    """Deterministic IR field rules (one test per convention in the extractor plan)."""

    def _x(self, ir):
        from campsite.campsite_lib.extract.ir_extractor import extract_ir_text
        return extract_ir_text(ir).fields

    def _n(self, field, value):
        from campsite.campsite_lib.extract.codebook import normalize
        return normalize(field, value)

    def _conds(self, f):
        return self._n("conditions", f["conditions"])

    def test_bindings_are_resolved(self):
        f = self._x("LET EXPR @e.r := MEDIAN(x) IN @e.r > 1")
        assert f["qty.root"] == "MEDIAN(x)"
        assert "@e" not in str(f)

    def test_contrast_by_operator_and_peeling(self):            # rules 1, 4, 11
        f = self._x("(MEDIAN(w) WHERE n >= 16) - (MEDIAN(w) WHERE n = 1) < 0")
        assert f["qty.type"] == "diff-contrast"
        assert f["qty.root"] == "MEDIAN(w)"
        assert self._conds(f) == self._n("conditions", [
            {"attr": "n", "role": "contrast-arm", "values": "{>= 16, = 1}", "ordered": True}])

    def test_order_statistic_ratio(self):                       # rule 1, A5
        f = self._x("MAX(q) / PERCENTILE(q, 75) > 100")
        assert (f["qty.type"], f["qty.root"]) == ("ratio-contrast", "q")
        assert self._conds(f) == self._n("conditions", [
            {"attr": "q", "role": "contrast-arm", "values": "{max, Q3}", "ordered": True}])
        assert f["qty.uncertainty.type"] == "none"                # A4

    def test_aggregates_of_one_model_output(self):              # rule 1 for model output, H12
        f = self._x("LET SUBJECT @s.m := prediction(logistic_regression([h], [t])); "
                    "EXPR @e.hp := MEDIAN(@s.m) BY EACH(h) WHERE t >= 54.25; "
                    "EXPR @e.fp := AVG(@s.m) WHERE t >= 54.25 IN (MAX(@e.hp) - @e.fp) >= 0.10")
        assert (f["qty.type"], f["qty.root"]) == ("diff-contrast", "P(t)")

    def test_max_of_a_non_interval_is_an_aggregate(self):
        f = self._x("LET SUBJECT @s.m := prediction(logistic_regression([h], [t])); "
                    "EXPR @e.hp := MEDIAN(@s.m) BY EACH(h) IN MAX(@e.hp) > 0.5")
        assert f["qty.root"] == "MAX(MEDIAN(P(t)))"
        f = self._x("LET EXPR @e.ci := confidence_interval(segmented_regression([x], [y])) IN MAX(@e.ci) < 0")
        assert f["qty.root"] == "SLOPE(y ~ x)"                      # MAX of an interval: the bound

    def test_boolean_literal_case(self):                        # H19: = true vs = True
        f = self._x('MEDIAN(c) > 0 WITHIN EACH(p) WHERE CONTAINS(p, "gpu") = true')
        filt = next(c for c in f["conditions"] if c["role"] == "filter")
        assert filt["values"].endswith("= True")
        assert self._conds(f) == self._n("conditions", [
            {"attr": "p", "role": "stratification-key", "values": "each", "ordered": False},
            {"attr": "CONTAINS(p, gpu)", "role": "filter", "values": "= TRUE", "ordered": False}])
        assert self._n("conditions", [{"attr": "s", "role": "filter", "values": 's = "true"'}]) != \
            self._n("conditions", [{"attr": "s", "role": "filter", "values": "s = True"}])  # a string stays a string

    def test_iqr_is_level_with_interval(self):                  # rule 1 exception, H33
        f = self._x("PERCENTILE(u, 0.75) - PERCENTILE(u, 0.25) >= 90")
        assert (f["qty.type"], f["qty.root"]) == ("level", "u")
        assert (f["qty.uncertainty.form"], f["qty.uncertainty.propagation"]) == ("interval", "captured")

    def test_rate_under_diff(self):                             # rule 2, A2, H03
        f = self._x('LET EXPR @e.r := (COUNT(*) WHERE e != 0) / COUNT(*) IN '
                    '(@e.r WHERE g = 1) - (@e.r WHERE g = 0) > 0')
        assert f["qty.type"] == "diff-of-ratio-contrast"
        assert self._n("qty.root", f["qty.root"]) == self._n("qty.root", "COUNT(*) WHERE e != 0 / COUNT(*)")
        assert not any(c["attr"] == "e" for c in f["conditions"])   # rate definition, not a filter

    def test_test_family_type_and_root(self):                   # rule 3, A1, A7
        f = self._x("p_value(kruscal_wallis([g], [w])) < 0.01")
        assert (f["qty.type"], f["qty.root"]) == ("association", "MEDIAN(w)")
        assert (f["qty.uncertainty.type"], f["qty.uncertainty.form"]) == ("modeled", "p-value")
        f = self._x("p_value(mann_whitney_u([a], [w])) < 0.01")
        assert (f["qty.type"], f["qty.root"]) == ("diff-contrast", "MEDIAN(w)")
        f = self._x("p_value(wilcoxon_signed_rank([ᚦ], [t])) < 0.01")
        assert (f["qty.type"], f["qty.root"]) == ("level", "MEDIAN(t)")

    def test_one_sample_shape_test(self):                       # rule 4, A13
        f = self._x("p_value(dip_test([u], [])) < 0.01")
        assert (f["qty.type"], f["qty.root"]) == ("distribution", "u")
        assert f["qty.model"][0]["outcome"] == ["u"] and f["qty.model"][0]["predictors"] == []

    def test_dispersion_and_unit_series(self):                  # rule 4, 8
        f = self._x("LET EXPR @e.d := COUNT(*) BY EACH(day) IN VARIANCE(@e.d) / AVG(@e.d) > 5")
        assert self._n("qty.root", f["qty.root"]) == "COUNT(*)"
        assert {"attr": "day", "role": "unit-change", "values": "each", "ordered": True} in f["conditions"]

    def test_regression_slope_and_bound_accessor(self):         # rules 6, 7, A8
        f = self._x("LET EXPR @e.ci := confidence_interval(segmented_regression([LOG1P(n)], [LOG1P(r)])) "
                    "IN MAX(@e.ci) < 0")
        assert f["qty.root"] == "SLOPE(LOG1P(r) ~ LOG1P(n))"
        assert (f["qty.uncertainty.form"], f["qty.uncertainty.propagation"]) == ("interval", "captured")

    def test_collapsed_propagation(self):                       # rule 7, H12
        f = self._x("LET SUBJECT @s.m := prediction(logistic_regression([h], [t])) IN "
                    "MEDIAN(@s.m) - AVG(@s.m) >= 0.1")
        assert f["qty.uncertainty.propagation"] == "collapsed"
        assert f["qty.uncertainty.form"] == "probability"           # rule 5

    def test_cross_unit_series(self):                           # rule 8, H23
        f = self._x("LET EXPR @e.hh := MEDIAN(p) BY EACH(HOST) X EACH(HOUR(TS)) IN MEDIAN(@e.hh) > 0")
        cross = [c["cross"] for c in f["conditions"] if "cross" in c]      # CB-13
        assert len(cross) == 1
        roles = {(c["attr"], c["role"], c["values"]) for c in cross[0]}
        assert roles == {("HOST", "unit-change", "each"), ("TS", "unit-change", "hour")}
        assert f["qty.root"] == "MEDIAN(p)"

    def test_pairs_partition(self):                             # rule 9, H05
        f = self._x("((MEDIAN(w) WHERE p = $a) - (MEDIAN(w) WHERE p = $b)) != 0 "
                    "ACROSS PAIRS(p) AS ($a, $b)")
        assert f["event.partition"] == "pairwise"
        assert self._conds(f) == self._n("conditions", [
            {"attr": "p", "role": "pairwise-key", "values": "{$a,$b}", "ordered": False},
            {"attr": "p", "role": "contrast-arm", "values": "pairs", "ordered": False}])

    def test_part_of_whole(self):                               # rule 10, A11, H17
        f = self._x("(SUM(e) WHERE c <= 0.03) / SUM(e) > 0.25")
        assert (f["qty.type"], f["qty.root"]) == ("ratio-contrast", "SUM(e)")
        assert self._conds(f) == self._n("conditions", [
            {"attr": "c", "role": "contrast-arm", "values": "{<= 0.03, all}", "ordered": True}])

    def test_within_single_value_is_stratified(self):          # A3
        f = self._x('MEDIAN(t) > 38.5 WITHIN EACH(HOST) WHERE HOST = "x1"')
        assert f["event.partition"] == "stratified"
        roles = {c["role"] for c in f["conditions"]}
        assert roles == {"stratification-key", "filter"}

    def test_thorn_referent_and_filters(self):                  # rules 13, 14, 15
        f = self._x('MEDIAN(w) != ᚦ ACROSS EACH(q) WHERE q IN {"a", "b"}')
        assert (f["ref.type"], f["ref.value"], f["event.partition"]) == ("absent", "ᚦ", "omnibus")
        f = self._x("p_value(mann_whitney_u([c], [w])) WHERE c <= 0.03 v c >= 0.92 < 0.01")
        assert self._conds(f) == self._n("conditions", [
            {"attr": "c", "role": "filter", "values": "<= 0.03 OR >= 0.92", "ordered": True}])

    def test_no_partition_is_single(self):                      # rule 16
        assert self._x("MEDIAN(x) < 0.5")["event.partition"] == "single"
        assert self._x("MEDIAN(x) < 0.5")["qty.uncertainty.type"] == "none"   # rule 17

    def test_low_confidence_marks(self):
        from campsite.campsite_lib.extract.ir_extractor import extract_ir_text
        x = extract_ir_text("posterior_probability(bayes_model([a], [e])) > 0.8")
        assert x.provenance["qty.root"]["confidence"] == "low"
        assert extract_ir_text("MEDIAN(x) > 1").provenance["qty.root"]["confidence"] == "high"


class TestIRCommentChannel:
    """Comment-derived updates: validation, merge, caching (stub LLM, no network)."""

    IR = ("/* Translator's notes: ᚦ stands for log1p. */\n"
          "LET\n"
          "  # transformed runtime\n"
          "  EXPR @e.t := ᚦ(RUNTIME_SECONDS)\n"
          "IN\n"
          "  MEDIAN(@e.t) WHERE NODES > 0 > 1\n")

    def _stub(self, updates, calls):
        from campsite.campsite_lib.extract.ir_comments import CommentCoding, CommentUpdate

        def call(prompt):
            calls.append(prompt)
            return CommentCoding(updates=[CommentUpdate(**u) for u in updates])
        return call

    def test_prompt_has_clauses_comments_and_flags_but_no_nl(self):
        from campsite.campsite_lib.extract.ir_comments import extract_ir_with_comments
        calls = []
        extract_ir_with_comments(self.IR, llm=self._stub([], calls))
        prompt = calls[0]
        assert "(0) on hypothesis: Translator's notes" in prompt
        assert "on clause [0]: transformed runtime" in prompt
        assert "confidence=low" in prompt                 # root contains ᚦ
        assert "hypothesis_text" not in prompt

    def test_updates_merge_with_evidence(self):
        from campsite.campsite_lib.extract.ir_comments import extract_ir_with_comments
        calls = []
        x = extract_ir_with_comments(self.IR, llm=self._stub([
            {"field_id": "qty.root", "op": "replace", "value": "MEDIAN(LOG1P(RUNTIME_SECONDS))",
             "comment_ids": [0], "rationale": "ᚦ is log1p"},
            {"field_id": "qty.uncertainty.form", "op": "add", "value": "interval",
             "comment_ids": [1], "rationale": "x"},
            {"field_id": "conditions", "op": "remove",
             "value": '{"attr": "NODES", "role": "filter", "values": "> 0", "ordered": true}',
             "comment_ids": [1], "rationale": "x"},
        ], calls))
        assert x.formal["qty.root"] == "MEDIAN(RUNTIME_SECONDS)"     # formal strips the ᚦ() wrapper
        assert x.fields["qty.root"] == "MEDIAN(LOG1P(RUNTIME_SECONDS))"
        assert x.fields["qty.uncertainty.form"] == "interval"
        assert x.fields["conditions"] == []
        assert x.provenance["qty.root"]["source"] == "formal+comment"
        assert x.provenance["qty.root"]["comment_ids"] == [0]

    def test_invalid_updates_reprompt_then_drop(self):
        from campsite.campsite_lib.extract.ir_comments import extract_ir_with_comments
        calls = []
        bad = [{"field_id": "qty.type", "op": "replace", "value": "sideways", "comment_ids": [0], "rationale": "x"},
               {"field_id": "comparator", "op": "replace", "value": ">=", "comment_ids": [9], "rationale": "x"}]
        x = extract_ir_with_comments(self.IR, llm=self._stub(bad, calls))
        assert len(calls) == 2 and "invalid updates" in calls[1]
        assert len(x.dropped) == 2
        assert x.fields == x.formal

    def test_cache_and_offline(self, tmp_path):
        from campsite.campsite_lib.extract.ir_comments import extract_ir_with_comments
        calls = []
        upd = [{"field_id": "ref.value", "op": "replace", "value": "2", "comment_ids": [0], "rationale": "x"}]
        a = extract_ir_with_comments(self.IR, cache_dir=tmp_path, llm=self._stub(upd, calls))
        b = extract_ir_with_comments(self.IR, cache_dir=tmp_path, llm=self._stub(upd, calls))
        assert len(calls) == 1 and b.cached and b.fields == a.fields
        c = extract_ir_with_comments(self.IR + " ", offline=True)       # no cache entry: formal only
        assert not c.called_llm and c.fields == c.formal

    def test_no_comments_no_call(self):
        from campsite.campsite_lib.extract.ir_comments import extract_ir_with_comments
        calls = []
        x = extract_ir_with_comments("MEDIAN(x) > 1", llm=self._stub([], calls))
        assert calls == [] and x.fields == x.formal


class TestIRExtractorNewerConstructs:
    """Formal-extractor fixes for constructs first seen in run_20261016 (H08, H12, H16, H20)."""

    def _x(self, ir):
        from campsite.campsite_lib.extract.ir_extractor import extract_ir_text
        return extract_ir_text(ir).fields

    def test_contrast_fallback_keeps_operand_filters(self):          # H12
        f = self._x("LET PREDICATE @p.hot := t >= 54 IN (MEDIAN(x) - (COUNT(*) WHERE @p.hot / COUNT(*))) >= 0.1")
        assert f["qty.root"] == "MEDIAN(x) - PROPORTION(t >= 54)"         # CB-04

    def test_labelled_slopes_and_ci(self):                            # H16
        f = self._x('LET SUBJECT @s.m := expectation(segmented_regression([LOG1P(n)], [LOG1P(r)])); '
                    'EXPR @e.d := (SLOPE(@s.m, "post") - SLOPE(@s.m, "pre")) '
                    'IN MAX(CI(@e.d, 0.95)) < 0')
        assert f["qty.root"] == "SLOPE(LOG1P(r) ~ LOG1P(n))"
        assert f["qty.type"] == "diff-of-diff-contrast"

    def test_suffixed_extract_forms(self):                            # H20
        f = self._x("LET SUBJECT @s.u := confidence_interval_upper_95(robust_regression([p], [c])) "
                    "IN @s.u < 1")
        assert f["qty.uncertainty.form"] == "interval"

    def test_count_of_partition_levels_over_model(self):             # H08
        f = self._x("LET SUBJECT @s.ci := confidence_interval(logistic_regression([partition, hour], [s])); "
                    "PREDICATE @p.ex := MIN(@s.ci) > 0 v MAX(@s.ci) < 0 "
                    "IN COUNT($p) WHERE @p.ex >= 1 ACROSS EACH(partition) AS $p")
        assert f["qty.root"] == "COUNT(SLOPE(s ~ hour, partition))"


class TestVisViews:
    """View tree and roles from Vega-Lite specs."""

    def test_layered_answer_view_and_text_panel(self):
        from campsite.campsite_lib.extract.vis_views import build_view_tree
        spec = {"datasets": {"d": [{"q": "a", "m": 1.0, "lo": 0.5, "hi": 1.5}], "r": [{"ref": 1.2}]},
                "hconcat": [
                    {"data": {"name": "d"}, "layer": [
                        {"mark": "point", "encoding": {"x": {"field": "m", "type": "quantitative"},
                                                       "y": {"field": "q", "type": "nominal"}}},
                        {"mark": "rule", "encoding": {"x": {"field": "lo", "type": "quantitative"},
                                                      "x2": {"field": "hi"}, "y": {"field": "q", "type": "nominal"}}},
                        {"data": {"name": "r"}, "mark": "rule",
                         "encoding": {"x": {"field": "ref", "type": "quantitative"}}}]},
                    {"mark": "text", "encoding": {"text": {"value": "p < 0.01"}}}]}
        t = build_view_tree(spec)
        assert [v.role for v in t.views] == ["A", "T"]
        assert [u.role for u in t.views[0].units] == ["estimate", "interval", "reference"]
        assert any(x["text"] == "p < 0.01" for x in t.texts)


class TestVisRules:
    """Deterministic VIS field rules over synthetic vis_facts."""

    @staticmethod
    def _facts(plotted, views=None, texts=(), tests=(), datasets=None, resampling=False, mentions=()):
        views = views or [{"index": 0, "role": "A", "units": [], "facet": [], "title": ""}]
        return {"render_failed": False, "views": {"views": views, "texts": [{"source": "t", "text": t} for t in texts]},
                "plotted": plotted, "tests": list(tests), "datasets": datasets or {"d": {"n_rows": 5}},
                "resampling": resampling, "static": {"test_mentions": list(mentions)}}

    @staticmethod
    def _p(field, role, lineage, data="d", view=0, group_keys=()):
        return {"view": view, "unit": "u", "role": role, "channel": "x", "data": data, "field": field,
                "lineage": {"lineage": lineage, "group_keys": list(group_keys)} if lineage else None}

    MED = {"kind": "aggregate", "agg": "MEDIAN", "columns": ["W"], "filters": ["Q IN {a, b, c}"],
           "transform": [], "group": []}

    def test_bootstrap_ci_with_literal_reference(self):
        from campsite.campsite_lib.extract.vis_fields import extract_vis
        ci = {"kind": "aggregate", "agg": "PERCENTILE", "q": 2.5, "columns": ["W"], "resampled": True,
              "inner": self.MED, "filters": [], "transform": []}
        f, prov = extract_vis(self._facts(
            [self._p("med", "estimate", self.MED, group_keys=["Q"]), self._p("lo", "interval", ci),
             self._p("z", "reference", {"kind": "literal", "values": [0.0], "columns": []})],
            texts=["Hypothesis: median > 0"], resampling=True))
        assert f["qty.root"] == "MEDIAN(W)"
        assert (f["comparator"], f["ref.type"], f["ref.value"]) == (">", "threshold", "0")
        assert (f["qty.uncertainty.type"], f["qty.uncertainty.form"]) == ("derived", "interval")
        conds = {(c["attr"], c["role"]) for c in f["conditions"]}
        assert ("Q", "filter") in conds and ("Q", "partition-key") in conds
        assert f["event.partition"] == "omnibus"

    def test_difference_of_filtered_medians_is_contrast_with_arms(self):
        from campsite.campsite_lib.extract.vis_fields import extract_vis
        a = {**self.MED, "filters": ["N >= 16"]}
        b = {**self.MED, "filters": ["N = 1"]}
        diff = {**self.MED, "filters": ["N >= 16"], "arithmetic": "difference", "operands": [a, b]}
        f, _ = extract_vis(self._facts([self._p("diff", "estimate", diff)], datasets={"d": {"n_rows": 1}}))
        assert (f["qty.type"], f["qty.root"]) == ("diff-contrast", "MEDIAN(W)")
        assert f["conditions"][0]["role"] == "contrast-arm" and f["conditions"][0]["values"] == ["N >= 16", "N = 1"]
        assert f["event.partition"] == "single"

    def test_tests_pvalue_text_and_alpha(self):
        from campsite.campsite_lib.extract.vis_fields import extract_vis
        f, _ = extract_vis(self._facts(
            [self._p("med", "estimate", self.MED)],
            texts=["Kruskal-Wallis H = 12.1, p = 0.002 (alpha = 0.01)"],
            tests=[{"kind": "test", "name": "kruskal", "columns": ["W"], "groups": ["Q"], "kwargs": {}}]))
        assert f["qty.model"] == [{"family": "kruskal_wallis", "params": {}, "outcome": ["W"],
                                   "predictors": [], "spec": []}]                  # CB-07: groups are conditions
        assert f["qty.type"] == "association" and f["event.partition"] == "omnibus"
        assert "p-value" in f["qty.uncertainty.form"]
        assert (f["comparator"], f["ref.value"]) == ("<", "0.01")

    def test_no_criterion_is_absent_thorn(self):
        from campsite.campsite_lib.extract.vis_fields import extract_vis
        f, _ = extract_vis(self._facts([self._p("med", "estimate", self.MED)]))
        assert (f["comparator"], f["ref.type"], f["ref.value"]) == ("NA", "absent", "ᚦ")
        assert f["qty.uncertainty.type"] == "none"

    def test_rate_rendering(self):
        from campsite.campsite_lib.extract.vis_fields import render
        lin = {"kind": "aggregate", "agg": "MEAN", "columns": ["E"], "transform": ["[E != 0]"]}
        assert render(lin) == "COUNT(*) WHERE E != 0 / COUNT(*)"


class TestVisCoder:
    """VIS residue coder: requested fields, validation, guard, cache (stub LLM)."""

    FACTS = {"render_failed": False, "resampling": False, "datasets": {"d": {"n_rows": 2}},
             "views": {"views": [{"index": 0, "role": "A", "title": "Hill tail index", "facet": [],
                                  "units": [{"path": "$", "mark": "point", "role": "estimate", "data": "d",
                                             "encoding": {"y": {"field": "alpha", "type": "quantitative"}}}]}],
                       "texts": [{"source": "t", "text": "ACROSS EACH(x) leaked"}, {"source": "t", "text": "tail index"}]},
             "plotted": [{"view": 0, "unit": "$", "role": "estimate", "channel": "y", "data": "d", "field": "alpha",
                          "lineage": None}],
             "tests": [], "static": {"test_mentions": [], "leaked_lines": []}}

    def _stub(self, values, calls):
        from campsite.campsite_lib.extract.vis_coder import Coding, CodedValue

        def call(prompt):
            calls.append(prompt)
            return Coding(values=[CodedValue(**v) for v in values])
        return call

    def test_requests_unresolved_root_and_hides_leaked_text(self, tmp_path):
        from campsite.campsite_lib.extract.vis_coder import code_vis
        calls = []
        f, prov, dropped = code_vis(self.FACTS, "x = 1\nd = {'alpha': 2}\n", cache_dir=tmp_path,
                                    llm=self._stub([{"field_id": "qty.root", "value": "REQUESTED_CORE_HOURS",
                                                     "evidence": ["line 2"]}], calls))
        assert "qty.root" in calls[0].split("REQUESTED FIELDS:")[1]
        assert "leaked" not in calls[0] and "tail index" in calls[0]
        assert f["qty.root"] == "REQUESTED_CORE_HOURS" and prov["qty.root"]["method"] == "llm"

    def test_unrequested_and_invalid_values_dropped_then_cached(self, tmp_path):
        from campsite.campsite_lib.extract.vis_coder import code_vis
        calls = []
        bad = [{"field_id": "event.partition", "value": "omnibus", "evidence": ["view 0"]},
               {"field_id": "qty.root", "value": "X", "evidence": []}]
        f, prov, dropped = code_vis(self.FACTS, "", cache_dir=tmp_path, llm=self._stub(bad, calls))
        assert len(calls) == 2 and len(dropped) == 2
        assert f["event.partition"] == "single"
        code_vis(self.FACTS, "", cache_dir=tmp_path, llm=self._stub(bad, calls))
        assert len(calls) == 2                       # served from the cache


class TestVisAdjudication:
    """VIS conventions from the 2026-10-20 adjudication (V2–V9)."""

    def _n(self, f, v):
        from campsite.campsite_lib.extract.codebook import normalize
        return normalize(f, v)

    def test_v5_arms_compare_on_attr_and_role(self):
        a = self._n("conditions", [{"attr": "HOST", "role": "contrast-arm", "values": "{top_decile, rest}", "ordered": True}])
        b = self._n("conditions", [{"attr": "HOST", "role": "contrast-arm", "values": "{>= 90th, < 90th}", "ordered": True}])
        assert a == b
        f1 = self._n("conditions", [{"attr": "HOST", "role": "filter", "values": "= a", "ordered": False}])
        f2 = self._n("conditions", [{"attr": "HOST", "role": "filter", "values": "= b", "ordered": False}])
        assert f1 != f2                                  # filters still compare values

    def test_v8_fuzzy_model_names(self):
        from campsite.campsite_lib.extract.values import model_name_key as k
        assert k("two-component mixture") == k("2-component Gaussian mixture via EM") == "mixture:2"
        assert k("two-regime Hidden Markov model") == k("hidden markov model two regime") == "hmm:2"
        assert k("one component logramithic") == k("single lognormal") == "mixture:1"
        assert k("Spearman Rank Test") == k("spearman correlation")

    def _facts(self, title="", units=(), plotted=()):
        return {"render_failed": False, "resampling": False, "datasets": {"d": {"n_rows": 2, "columns": {}}},
                "views": {"views": [{"index": 0, "role": "A", "title": title, "facet": [], "units": list(units)}],
                          "texts": []},
                "plotted": list(plotted), "tests": [], "static": {"test_mentions": []}}

    def test_v2_v3_types(self):
        from campsite.campsite_lib.extract.vis_fields import extract_vis
        unit = {"path": "$", "mark": "bar", "role": "estimate", "data": "d",
                "encoding": {"y": {"field": "delta_BIC", "type": "quantitative"}}}
        f, _ = extract_vis(self._facts("ΔBIC (1 − 2 components)", [unit]))
        assert f["qty.type"] == "diff-contrast"
        unit["encoding"]["y"]["field"] = "vmr"
        f, _ = extract_vis(self._facts("Variance-to-mean ratio of daily counts", [unit]))
        assert f["qty.type"] == "ratio-contrast"

    def test_v4_histogram_with_estimate_is_level(self):
        from campsite.campsite_lib.extract.vis_fields import extract_vis
        hist = {"path": "$.l0", "mark": "bar", "role": "distribution", "data": "d", "encoding": {}}
        rule = {"path": "$.l1", "mark": "rule", "role": "reference-series", "data": "d", "encoding": {}}
        assert extract_vis(self._facts("Temperatures", [hist, rule]))[0]["qty.type"] == "level"
        assert extract_vis(self._facts("Temperatures", [hist]))[0]["qty.type"] == "distribution"


class TestStructuralComparator:
    """Codebook-normalised SI comparison (replaces bag-of-words cosine)."""

    class B:
        def __init__(self, **fields):
            self.fields = fields

    def test_vocabulary_and_structure_equivalences_pass(self):
        from campsite.campsite_lib.extract.compare import StructuralComparator
        nl = self.B(**{"qty.uncertainty.propagation": "direct", "ref.value": "Þ",
                       "qty.root": "COUNT(*) WHERE EXIT_CODE != 0 / COUNT(*)"})
        ir = self.B(**{"qty.uncertainty.propagation": "captured", "ref.value": "ᚦ",
                       "qty.root": "((COUNT(*) WHERE EXIT_CODE != 0) / COUNT(*))"})
        vis = self.B(**{"qty.uncertainty.propagation": "captured", "ref.value": "ᚦ",
                        "qty.root": "MEDIAN(x)"})
        comps = {c.field_id: c for c in StructuralComparator(["EXIT_CODE"]).compare_ir(nl, ir, vis)}
        assert comps["qty.uncertainty.propagation"].nl_ir_pass and comps["ref.value"].nl_ir_pass
        assert comps["qty.root"].nl_ir_pass and not comps["qty.root"].ir_vis_pass
        assert comps["qty.root"].violations[0].violation_type.value == "ir_vis_mismatch"

    def test_missing_side_is_a_missing_violation(self):
        from campsite.campsite_lib.extract.compare import StructuralComparator
        comps = {c.field_id: c for c in StructuralComparator().compare_no_ir(self.B(comparator=">"), self.B())}
        v = comps["comparator"].violations
        assert comps["comparator"].nl_vis_pass is False and v[0].violation_type.value == "missing_in_vis"


class TestDifferenceOrientation:
    """a - b >= k and b - a <= -k are the same claim (H28, H32, H36)."""

    NL = {"qty.model": [{"family": "mixture", "params": {"k": 2}, "outcome": ["x"], "predictors": [], "spec": []},
                        {"family": "mixture", "params": {"k": 1}, "outcome": ["x"], "predictors": [], "spec": []}],
          "comparator": "<=", "ref.value": -10}

    class B:
        def __init__(self, **fields):
            self.fields = fields

    def test_name_counts(self):
        from campsite.campsite_lib.extract.orientation import _name_count
        for name, k in [("bic1", 1), ("@e.hmm2", 2), ("waic_two", 2), ("waic_one_regime", 1),
                        ("one_component_lognormal", 1), ("two_component_mixture_model", 2),
                        ("bic_lognormal", 1), ("bic_mixture", 2), ("@s.bic_one_component", 1),
                        ("hidden_markov_model_two_regime", 2), ("queue_wait", None)]:
            assert _name_count(name) == k, name

    def test_nl_order_follows_model_list(self):
        from campsite.campsite_lib.extract.orientation import nl_order
        assert nl_order(self.NL) == (("count", 2), ("count", 1))
        assert nl_order({"qty.model": self.NL["qty.model"][:1]}) is None

    def test_ir_order_resolves_bindings(self):
        from campsite.campsite_lib.extract.orientation import ir_order
        ast = {"hypothesis": {"bindings": [
            {"name": "@e.a", "expr": {"type": "extract", "model": {"ident": "lognormal_model"}}},
            {"name": "@e.b", "expr": {"type": "extract", "model": {"ident": "two_component_mixture_model"}}}],
            "body": {"event": {"quantity": {"type": "binary", "op": "-", "lhs": {"type": "expr_ref", "name": "@e.a"},
                                            "rhs": {"type": "expr_ref", "name": "@e.b"}}}}}}
        assert ir_order(ast) == (("count", 1), ("count", 2))

    def test_vis_order_uses_thresholded_difference(self):
        from campsite.campsite_lib.extract.orientation import vis_order
        code = ("Z = X - mu\ndelta = bic1 - bic2  # positive => mixture preferred\n"
                "verdict = 'SUPPORTED' if delta >= 10 else 'NO'\n")
        assert vis_order(code, "10") == (("count", 1), ("count", 2))
        assert vis_order("d = a - b\nok = d > 0\n", "0") is None          # operands without counts

    def test_reflect(self):
        from campsite.campsite_lib.extract.orientation import reflect
        assert reflect("comparator", "<=") == ">=" and reflect("comparator", "!=") == "!="
        assert reflect("ref.value", "10") == -10.0 and reflect("ref.value", -10) == 10
        assert reflect("ref.value", "ᚦ") == "ᚦ"

    def test_reversed_orientation_passes(self):
        from campsite.campsite_lib.extract.compare import StructuralComparator
        orders = {"nl": (("count", 2), ("count", 1)), "vis": (("count", 1), ("count", 2))}
        comps = {c.field_id: c for c in StructuralComparator().compare_no_ir(
            self.B(**self.NL), self.B(comparator=">=", **{"ref.value": "10"}), orders)}
        assert comps["comparator"].nl_vis_pass and comps["ref.value"].nl_vis_pass

    def test_same_orientation_opposite_claim_fails(self):
        from campsite.campsite_lib.extract.compare import StructuralComparator
        orders = {"nl": (("count", 2), ("count", 1)), "vis": (("count", 2), ("count", 1))}
        comps = {c.field_id: c for c in StructuralComparator().compare_no_ir(
            self.B(**self.NL), self.B(comparator=">=", **{"ref.value": "10"}), orders)}
        assert comps["comparator"].nl_vis_pass is False and comps["ref.value"].nl_vis_pass is False

    def test_unknown_orientation_is_strict(self):
        from campsite.campsite_lib.extract.compare import StructuralComparator
        comps = {c.field_id: c for c in StructuralComparator().compare_no_ir(
            self.B(**self.NL), self.B(comparator=">=", **{"ref.value": "10"}))}
        assert comps["comparator"].nl_vis_pass is False


class TestVerifyReference:
    """Phase 1: typed references, strict CB-06 roots, distinct ᚦ / [] / NA."""

    def test_nl_references_load_and_round_trip(self):
        from campsite.campsite_lib.extract.verify.reference import NL_GT_PATH, load_nl_references
        refs = load_nl_references()
        data = json.loads(NL_GT_PATH.read_text(encoding="utf-8"))
        assert len(refs) == 36
        assert all(r.to_json() == data[h]["fields"] for h, r in refs.items())

    def test_markers_stay_distinct(self):
        from campsite.campsite_lib.extract.verify.reference import EMPTY, NA, THORN, load_nl_references
        refs = load_nl_references()
        assert refs["H01"].get("ref.value") is THORN
        assert refs["H01"].get("qty.model") is EMPTY or isinstance(refs["H01"].get("qty.model"), list)
        assert any(r.get("qty.uncertainty.form") is NA for r in refs.values())
        assert len({id(THORN), id(EMPTY), id(NA)}) == 3 and THORN != NA

    def test_strict_root_parser(self):
        from campsite.campsite_lib.extract.verify.reference import RootError, parse_root
        assert parse_root("PROPORTION(EXIT_CODE != 0)").functions() == ["PROPORTION"]
        assert parse_root("log1p(RUNTIME_SECONDS)").tree is not None
        for bad, code in [("FOO(x)", "unsupported_function"), ("MEDIAN(x", "parse_error"),
                          ("median of queue wait", "prose_root"), ("MEAN(a b)", "prose_root"),
                          ("CORR(a, b)", "unsupported_function")]:
            with pytest.raises(RootError) as e:
                parse_root(bad)
            assert e.value.code == code, bad

    def test_lint_rejects_bad_reference(self, tmp_path):
        from campsite.campsite_lib.extract.verify.reference import NL_GT_PATH, ReferenceLoadError, load_nl_references
        data = json.loads(NL_GT_PATH.read_text(encoding="utf-8"))
        data["H01"]["fields"]["comparator"] = "≥"
        p = tmp_path / "gt.json"
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ReferenceLoadError):
            load_nl_references(p)

    def test_lint_cb11_cb12(self):
        from campsite.campsite_lib.extract.verify.lint import lint
        model = lambda fam, params: json.dumps([{"family": fam, "params": params, "outcome": ["x"],
                                                 "predictors": [], "spec": []}])
        conds = json.dumps([{"attr": "p", "role": "partition-key", "values": "EACH(p)", "ordered": False}])
        issues = lambda rec: {i for _, _, i in lint("H", rec)}
        ok = issues({"qty.model": model("mann_whitney_u", {"alternative": "two-sided"}), "conditions": conds})
        assert not any("CB-1" in i for i in ok)
        assert any("params.alternative required" in i for i in issues({"qty.model": model("spearman_rank", {})}))
        assert any("omit alternative" in i for i in issues({"qty.model": model("gam", {"alternative": "less"})}))
        legacy = json.dumps([{"attr": "p", "role": "partition-key", "values": "each", "ordered": False},
                             {"attr": "n", "role": "contrast-arm", "values": "{>= 16, = 1}", "ordered": True},
                             {"attr": "s", "role": "filter", "values": "= COMPLETED", "ordered": False}])
        assert sum("CB-11" in i for i in issues({"conditions": legacy})) == 3

    def test_thorn_positions(self):
        from campsite.campsite_lib.extract.verify.reference import load_nl_references
        refs = load_nl_references()
        assert ("ref.value", "") in refs["H01"].thorn_positions()
        assert ("conditions", "[0]") in refs["H16"].thorn_positions()

    def test_derivability_report(self):
        from campsite.campsite_lib.extract.verify.derivability import derivability
        from campsite.campsite_lib.extract.verify.reference import _build
        base = {"qty.root": "MEDIAN(x)", "conditions": [], "qty.model": [], "comparator": ">", "ref.value": 1,
                "qty.type": "level", "event.partition": "omnibus"}
        refs = {"A": _build("A", "nl", base, strict=False),
                "B": _build("B", "nl", {**base, "qty.type": "difference"}, strict=False),
                "C": _build("C", "nl", {**base, "qty.root": "MEAN(x)"}, strict=False)}
        rep = derivability(refs)
        assert rep["qty.type"]["derivable_on_this_data"] is False
        assert rep["qty.type"]["conflicting_pairs"][0]["pair"] == ["A", "B"]
        assert rep["event.partition"]["derivable_on_this_data"] is True
        lone = derivability({"C": refs["C"]})
        assert lone["qty.type"]["derivable_on_this_data"] is None

    def test_underspecified_is_open_slot(self):
        from campsite.campsite_lib.extract.verify.reference import (
            THORN, UNDERSPECIFIED, is_open, load_nl_references)
        refs = load_nl_references()
        assert is_open(THORN) and is_open(UNDERSPECIFIED) and UNDERSPECIFIED is not THORN
        und = [h for h, r in refs.items() if r.get("qty.uncertainty.type") is UNDERSPECIFIED]
        assert len(und) == 8
        for h in und:
            assert ("qty.uncertainty.type", "", "uncertainty_form") in refs[h].open_slots()
            assert refs[h].to_json()["qty.uncertainty.type"] == "underspecified"
        # v6: '!=' across a partition asserts the cells differ collectively: no direction to open
        assert refs["H05"].get("comparator") == "!=" and not refs["H05"].two_operand()
        assert not any(f == "comparator" for f, _, _ in refs["H05"].open_slots())

    def test_outcome_precedence(self):
        from campsite.campsite_lib.extract.verify.witness import OUTCOMES, PRECEDENCE
        assert PRECEDENCE == ("contradicted", "asserted_unsupported", "added", "realized_asserted",
                              "realized_recoverable", "computed_not_shown", "unencoded")
        assert set(PRECEDENCE) < set(OUTCOMES)
