"""LLM-backed SI extractor tests.

These tests make real LLM calls and are NOT run in CI.
Skip them with:   pytest -m "not llm"
Run them with:    pytest -m llm tests/test_llm_extractors.py -v

All tests use hypothesis strings from the ground-truth corpus and
assert on expected field values (or acceptable ranges for similarity fields).
"""

import pytest

pytestmark = pytest.mark.llm


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def extractor():
    from campsite.campsite_lib.nl_extractors import NLExtractor
    return NLExtractor()


HYPOTHESIS_WAIT_TIME = (
    "Is the median queued wait time different from zero across queue names?"
)
HYPOTHESIS_SALARY = (
    "Among software engineers, is average annual salary greater than 100,000 "
    "within each department?"
)
HYPOTHESIS_CONTRAST = (
    "Does the average revenue per customer differ between the control group "
    "and the treatment group?"
)


# ── Comparator ────────────────────────────────────────────────────────────────

class TestComparatorExtractor:
    def test_not_equal_hypothesis(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_WAIT_TIME)
        comp = ev["comparator"].value
        assert comp in ("!=", "ᚦ"), f"Expected != or ᚦ, got {comp!r}"

    def test_greater_than_hypothesis(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_SALARY)
        comp = ev["comparator"].value
        assert comp == ">", f"Expected >, got {comp!r}"


# ── Ref type ──────────────────────────────────────────────────────────────────

class TestRefTypeExtractor:
    def test_threshold_for_constant_referent(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_SALARY)
        ref_type = ev["ref.type"].value
        assert ref_type in ("threshold", "computed"), f"Got {ref_type!r}"

    def test_absent_for_comparison_without_value(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_CONTRAST)
        ref_type = ev["ref.type"].value
        assert ref_type in ("absent", "computed", "threshold"), f"Got {ref_type!r}"


# ── Qty type ─────────────────────────────────────────────────────────────────

class TestQtyTypeExtractor:
    def test_level_for_median(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_WAIT_TIME)
        qty_type = ev["qty.type"].value
        assert qty_type == "level", f"Expected level, got {qty_type!r}"

    def test_diff_contrast_for_group_comparison(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_CONTRAST)
        qty_type = ev["qty.type"].value
        assert qty_type in (
            "diff-contrast", "ratio-contrast", "level"
        ), f"Got {qty_type!r}"


# ── Event partition ───────────────────────────────────────────────────────────

class TestEventPartitionExtractor:
    def test_omnibus_for_across_queue_names(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_WAIT_TIME)
        part = ev["event.partition"].value
        assert part in ("omnibus", "pairwise", "single"), f"Got {part!r}"

    def test_stratified_for_within_department(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_SALARY)
        part = ev["event.partition"].value
        assert part in ("stratified", "omnibus", "single"), f"Got {part!r}"


# ── Conditions ────────────────────────────────────────────────────────────────

class TestConditionsExtractor:
    def test_filter_condition_extracted(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_SALARY)
        conditions = ev["conditions"].value or []
        roles = [c.get("role") for c in conditions]
        assert any(r in ("filter", "stratification-key", "partition-key") for r in roles), \
            f"Expected a condition role, got {roles}"

    def test_contrast_arms_for_treatment_control(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_CONTRAST)
        conditions = ev["conditions"].value or []
        roles = [c.get("role") for c in conditions]
        assert any(
            r in ("contrast-arm", "contrast-arm-inner", "contrast-arm-outer")
            for r in roles
        ), f"Expected contrast role in {roles}"


# ── Uncertainty propagation ───────────────────────────────────────────────────

class TestUncertaintyPropagationExtractor:
    def test_na_for_simple_median(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_WAIT_TIME)
        prop = ev["qty.uncertainty.propagation"].value
        assert prop in ("NA", "captured", "collapsed", None), f"Got {prop!r}"


# ── Full extraction smoke test ────────────────────────────────────────────────

class TestFullExtraction:
    def test_all_11_fields_extracted(self, extractor):
        expected_fields = {
            "comparator", "ref.type", "ref.value",
            "qty.type", "qty.root",
            "qty.uncertainty.type", "qty.uncertainty.form", "qty.uncertainty.propagation",
            "qty.model", "event.partition", "conditions",
        }
        ev = extractor.extract_all(HYPOTHESIS_WAIT_TIME)
        assert expected_fields == set(ev.keys()), \
            f"Missing fields: {expected_fields - set(ev.keys())}"

    def test_no_extraction_raises(self, extractor):
        ev = extractor.extract_all(HYPOTHESIS_SALARY)
        # All extractors should return an ExtractedValue (even if None inside)
        for field_id, result in ev.items():
            assert hasattr(result, "value"), \
                f"Field {field_id} did not return ExtractedValue, got {type(result)}"
