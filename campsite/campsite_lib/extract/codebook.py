"""Canonical coding vocabulary and lookup tables shared by NL, IR and VIS.

The canonical forms are the standardized human coding vocabulary: the Codebook and
Families sheets of ``normalized_ground_truth_docs/NL_Extractions_Vocabulary_Review_v3.xlsx``
(applied to the NL codes in ``NL_ground_truth_standardized.xlsx``), plus the IR/VIS
conventions in ``results/run_20260825_combined/gt_adjudication.md``. Earlier spellings
(old human codes, the IR/VIS codes, extractor output, ``contracts.py``) are aliases.

``normalize(field_id, value, columns)`` maps any representation's value to a
canonical, JSON-serialisable form, so two values are equivalent iff their
normalised forms are ``==``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from . import values as V

THORN = "ᚦ"  # canonical unspecified marker; Þ (U+00DE) is an alias
NA = "NA"

# ── Categorical vocabularies ──────────────────────────────────────────────────

COMPARATORS = ("=", "!=", ">", "<", ">=", "<=", "BETWEEN", "NOT BETWEEN", "IN", THORN, NA)
REF_TYPES = ("threshold", "computed", "absent")
QTY_TYPES = (
    "level", "distribution", "association",
    "diff-contrast", "ratio-contrast",
    "diff-of-diff-contrast", "diff-of-ratio-contrast",
    "ratio-of-diff-contrast", "ratio-of-ratio-contrast",
)
UNCERTAINTY_TYPES = ("underspecified", "derived", "modeled")       # set-valued; {} = none
UNCERTAINTY_FORMS = ("variance", "interval", "probability", "distribution",
                     "p-value", "information criterion")             # set-valued; {} = NA
PROPAGATIONS = ("captured", "collapsed", NA)
PARTITIONS = ("single", "omnibus", "pairwise", "stratified")
CONDITION_ROLES = (
    "filter", "partition-key", "stratification-key", "pairwise-key", "cross-product",
    "contrast-arm", "contrast-arm-inner", "contrast-arm-outer", "unit-change",
)
# CB-13: crossed units are a list element {"cross": [condition, condition]};
# the legacy {"attr": [a, b], "role": "cross-product"} compares equal to it.
ARM_TOKENS = ("ALL", "COMPLEMENT")           # CB-08: whole analysis set / set minus the other arm
TIME_GRAINS = ("hour", "day", "week", "month")   # CB-09: unit-change values for a time column
# CB-06 closed list of root functions (plus arithmetic and log1p over columns)
ROOT_FUNCTIONS = ("MEDIAN", "MEAN", "SUM", "MAX", "MIN", "COUNT", "PROPORTION", "P", "QUANTILE",
                  "ASSOCIATION", "SLOPE", "LOGIT", "FUNCTION", "DISTRIBUTION", "STANDARDIZE", "LOG1P")

# CB-07 / Families sheet: model family → kind. Kinds drive the test rule in
# values.normalize_models. Families after the blank line are outside the closed list
# but occur in generated code.
MODEL_FAMILIES: dict[str, str] = {
    "kruskal_wallis": "group", "mann_whitney_u": "group", "chi_square_gof": "group",
    "spearman_rank": "symmetric", "wilcoxon_signed_rank": "one-sample", "hartigan_dip": "one-sample",
    "hill_estimator": "one-sample", "likelihood_ratio_test": "comparison",
    "logistic_regression": "model", "bayesian_binomial": "model", "robust_regression": "model",
    "segmented_regression": "model", "linear_model": "model", "gam": "model",
    "mixture": "latent", "hidden_markov_model": "latent",

    "t_test": "group", "anova": "group", "kolmogorov_smirnov": "group", "two_proportion_z": "group",
    "pearson": "symmetric", "kendall_tau": "symmetric",
    "sign_test": "one-sample", "binomial_test": "one-sample", "z_test": "one-sample",
    "generalized_linear_model": "model", "mixed_effects_model": "model",
}

# The CB-07 closed list (the Families sheet); MODEL_FAMILIES adds families seen only in generated code.
CLOSED_FAMILIES = ("kruskal_wallis", "mann_whitney_u", "chi_square_gof", "spearman_rank", "wilcoxon_signed_rank",
                   "hartigan_dip", "hill_estimator", "likelihood_ratio_test", "logistic_regression",
                   "bayesian_binomial", "robust_regression", "segmented_regression", "linear_model", "gam",
                   "mixture", "hidden_markov_model")
assert set(CLOSED_FAMILIES) <= set(MODEL_FAMILIES)

# Name (family id, legacy 'assumptions' entry, scipy / statsmodels identifier) → family.
# First match wins, so the order matters. Chi-square independence and goodness-of-fit
# share one family here, as they did before the standardization (flag F15 is open).
_FAMILY_PATTERNS = [(re.compile(p), fam) for p, fam in (
    (r"kruskal|kruscal", "kruskal_wallis"),
    (r"mann.?whitney|rank.?compare|brunner|ranksums", "mann_whitney_u"),
    (r"chi.?sq|chi2|chi.?square", "chi_square_gof"),
    (r"spearman", "spearman_rank"),
    (r"kendall", "kendall_tau"),
    (r"pearson", "pearson"),
    (r"wilcoxon|signed.?rank", "wilcoxon_signed_rank"),
    (r"\bdip\b|hartigan", "hartigan_dip"),
    (r"\bhill\b", "hill_estimator"),
    (r"likelihood.?ratio|\blrt\b", "likelihood_ratio_test"),
    (r"hidden.?markov|\bhmm\b|regime|markov", "hidden_markov_model"),
    (r"mixture|component|\bem\b", "mixture"),
    (r"bayes|baysean|baysian", "bayesian_binomial"),
    (r"logistic|\blogit\b", "logistic_regression"),
    (r"segmented|piecewise|breakpoint", "segmented_regression"),
    (r"robust|\brlm\b|theil|huber", "robust_regression"),
    (r"generali[sz]ed.?additive|\bgam\b", "gam"),
    (r"generali[sz]ed.?linear|\bglm\b", "generalized_linear_model"),
    (r"mixed.?effects?.?model|mixedlm", "mixed_effects_model"),
    (r"linear.?(model|regression)|\bols\b|linregress", "linear_model"),
    (r"\bt.?test|ttest|welch", "t_test"),
    (r"anova|f.?oneway", "anova"),
    (r"kolmogorov|\bks.?2samp", "kolmogorov_smirnov"),
    (r"two.?proportion|proportions.?z", "two_proportion_z"),
    (r"\bsign\b", "sign_test"),
    (r"binom", "binomial_test"),
    (r"\bz.?test|ztest", "z_test"),
    (r"lognormal|log-normal|logarithmic|logramithic|gaussian|normal", "mixture"),   # single-distribution fit
)]


def model_family(name: str) -> Optional[str]:
    """Canonical model family of a family id, legacy model name or code identifier."""
    low = str(name).strip().lower()
    if low in MODEL_FAMILIES:
        return low
    low = low.replace("_", " ")
    for pattern, fam in _FAMILY_PATTERNS:
        if pattern.search(low):
            return fam
    return None

_ALIASES: dict[str, dict[str, str]] = {
    "comparator": {
        "==": "=", "≠": "!=", "<>": "!=", "≥": ">=", "≤": "<=",
        "not between": "NOT BETWEEN", "not beteen": "NOT BETWEEN", "between": "BETWEEN",
        "in": "IN", "þ": THORN, "missing": NA, "absent": NA, "none": NA, "na": NA,
    },
    "ref.type": {
        "threhsold": "threshold", "thredhold": "threshold", "constant": "threshold",
        "na": "absent", "none": "absent", "unspecified": "absent",
    },
    "qty.type": {
        "ratio_contrast": "ratio-contrast", "diff_contrast": "diff-contrast",
        "diff-in-diff-contrast": "diff-of-diff-contrast", "diff-in-diff-": "diff-of-diff-contrast",
        "diff-in-ratio-contrast": "diff-of-ratio-contrast", "diff-in-ratio-": "diff-of-ratio-contrast",
        "ratio-of-diff-": "ratio-of-diff-contrast", "ratio-of-ratio-": "ratio-of-ratio-contrast",
        "distirbution": "distribution",
    },
    "qty.uncertainty.type": {"dervied": "derived", "modelled": "modeled"},
    "qty.uncertainty.form": {
        "information-criterion": "information criterion", "information crieterion": "information criterion",
        "information_criterion": "information criterion", "distirbution": "distribution",
        "pvalue": "p-value", "p_value": "p-value", "p value": "p-value", "ci": "interval",
    },
    "qty.uncertainty.propagation": {"direct": "captured", "push-forward": "captured", "none": NA, "na": NA},
    "event.partition": {"none": "single"},
}

_EMPTY_SET_TOKENS = {"", "na", "none", "n/a"}


def _alias(field_id: str, token: str) -> str:
    t = token.strip()
    return _ALIASES.get(field_id, {}).get(t.lower(), t)


def _scalar(field_id: str, value: Any) -> Any:
    if value is None:
        return None
    return _alias(field_id, str(value))


def _set_valued(field_id: str, value: Any) -> Any:
    if value is None:
        return None
    items = value if isinstance(value, (list, tuple, set)) else str(value).split(",")
    out = set()
    for item in items:
        t = str(item).strip()
        if t.lower() in _EMPTY_SET_TOKENS:
            continue
        out.add(_alias(field_id, t))
    return sorted(out)


# ── Function and test tables (used by the IR / VIS extractors) ────────────────

FUNCTION_ALIASES = {
    "AVG": "MEAN", "AVERAGE": "MEAN", "N": "COUNT", "STD": "STDDEV", "VAR": "VARIANCE",
    "QUANTILE": "PERCENTILE", "SPEARMAN_RHO": "CORR",
}
COLLAPSING_AGGREGATES = frozenset({"SUM", "MEAN", "MEDIAN", "COUNT", "MAX", "MIN", "PERCENTILE"})
DISPERSION_FUNCS = frozenset({"STDDEV", "VARIANCE"})
BOUND_ACCESSORS = frozenset({"MAX", "MIN", "CI_UPPER", "CI_LOWER"})   # applied to an interval

# extract-type → uncertainty form
EXTRACT_FORMS = {
    "p_value": "p-value",
    "confidence_interval": "interval",
    "ci": "interval",
    "posterior_probability": "probability",
    "prediction": "probability",
    "aic": "information criterion",
    "bic": "information criterion",
    "waic": "information criterion",
    "expectation": None,
}

def extract_form(kind: str) -> Optional[str]:
    """Uncertainty form of an extract, including suffixed variants (confidence_interval_upper_95)."""
    k = kind.lower()
    if k in EXTRACT_FORMS:
        return EXTRACT_FORMS[k]
    for prefix, form in (("confidence_interval", "interval"), ("ci_", "interval"), ("p_value", "p-value"),
                         ("posterior", "probability"), ("bic", "information criterion"),
                         ("aic", "information criterion")):
        if k.startswith(prefix):
            return form
    return None


# Test / model identifier (normalised: lowercase, words) → (display name, family)
# family drives qty.type: one-sample → level, two-sample → diff-contrast,
# k-sample / independence / correlation / regression → association, shape → distribution.
TEST_FAMILIES: dict[str, tuple[str, str]] = {
    "kruskal wallis": ("kruskal-wallis test", "k-sample"),
    "anova": ("anova", "k-sample"),
    "one way anova": ("anova", "k-sample"),
    "chi squared": ("chi squared test", "independence"),
    "chi square": ("chi squared test", "independence"),
    "chi2 contingency": ("chi squared test", "independence"),
    "mann whitney": ("mann-whitney u test", "two-sample"),
    "mann whitney u": ("mann-whitney u test", "two-sample"),
    "t": ("t-test", "two-sample"),
    "welch t": ("t-test", "two-sample"),
    "two proportion z": ("two-proportion z-test", "two-sample"),
    "proportions z": ("two-proportion z-test", "two-sample"),
    "wilcoxon signed rank": ("wilcoxon signed-rank test", "one-sample"),
    "one sample t": ("t-test", "one-sample"),
    "dip": ("hartigan's dip test", "shape"),
    "hartigans dip": ("hartigan's dip test", "shape"),
    "spearman": ("spearman rank test", "correlation"),
    "spearman rank": ("spearman rank test", "correlation"),
    "pearson": ("pearson correlation", "correlation"),
    "linear regression": ("linear regression", "regression"),
    "ols": ("linear regression", "regression"),
    "logistic regression": ("logistic regression", "regression"),
    "logit": ("logistic regression", "regression"),
    "robust regression": ("robust regression", "regression"),
    "rlm": ("robust regression", "regression"),
    "segmented regression": ("segmented regression", "regression"),
    "generalized additive model": ("generalized additive model", "regression"),
    "gam": ("generalized additive model", "regression"),
    "likelihood ratio": ("likelihood ratio test", "regression"),
    # scipy / statsmodels function and class names, as traced in generated code
    "kruskal": ("kruskal-wallis test", "k-sample"),
    "f oneway": ("anova", "k-sample"),
    "anova lm": ("anova", "k-sample"),
    "mannwhitneyu": ("mann-whitney u test", "two-sample"),
    "ranksums": ("mann-whitney u test", "two-sample"),
    "ttest ind": ("t-test", "two-sample"),
    "ttest rel": ("t-test", "two-sample"),
    "ttest 1samp": ("t-test", "one-sample"),
    "wilcoxon": ("wilcoxon signed-rank test", "one-sample"),
    "sign": ("sign test", "one-sample"),
    "binomtest": ("binomial test", "one-sample"),
    "proportions ztest": ("two-proportion z-test", "two-sample"),
    "chi2 contingency": ("chi squared test", "independence"),
    "chisquare": ("chi squared test", "independence"),
    "table. nominal association": ("chi squared test", "independence"),
    "table. ordinal association": ("chi squared test", "independence"),
    "ztest": ("z-test", "one-sample"),
    "logistic": ("logistic regression", "regression"),
    "spearmanr": ("spearman rank test", "correlation"),
    "pearsonr": ("pearson correlation", "correlation"),
    "kendalltau": ("kendall tau", "correlation"),
    "corr spearman": ("spearman rank test", "correlation"),
    "corr pearson": ("pearson correlation", "correlation"),
    "corr kendall": ("kendall tau", "correlation"),
    "ks 2samp": ("kolmogorov-smirnov test", "two-sample"),
    "linregress": ("linear regression", "regression"),
    "theilslopes": ("robust regression", "regression"),
    "glm": ("generalized linear model", "regression"),
    "binomialbayesmixedglm": ("bayesian mixed glm", "regression"),
    "markovregression": ("hidden markov model", None),
    "mixedlm": ("mixed effects model", "regression"),
    "rank compare 2indep": ("mann-whitney u test", "two-sample"),
    "brunnermunzel": ("mann-whitney u test", "two-sample"),
}
FAMILY_QTY_TYPE = {
    "one-sample": "level",
    "two-sample": "diff-contrast",
    "k-sample": "association",
    "independence": "association",
    "correlation": "association",
    "regression": "association",
    "shape": "distribution",
}
RANK_TESTS_STATISTIC = "MEDIAN"   # A7: rank-based tests are coded on the median


def test_key(name: str) -> str:
    """Normalise a test / model identifier for lookup and comparison."""
    s = name.lower().replace("kruscal", "kruskal").replace("'", "")
    s = re.sub(r"[_\-]+", " ", s)
    s = re.sub(r"\b(test|tests|h test)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def test_display(name: str) -> str:
    key = test_key(name)
    return TEST_FAMILIES.get(key, (key, None))[0]


def test_family(name: str) -> Optional[str]:
    return TEST_FAMILIES.get(test_key(name), (None, None))[1]


# ── Normalisation entry point ─────────────────────────────────────────────────

SCALAR_FIELDS = ("comparator", "ref.type", "qty.type", "qty.uncertainty.propagation", "event.partition")
SET_FIELDS = ("qty.uncertainty.type", "qty.uncertainty.form")


def normalize(field_id: str, value: Any, columns: Optional[Iterable[str]] = None) -> Any:
    """Canonical, JSON-serialisable form of ``value`` for ``field_id``.

    ``None`` (not extracted) is preserved as ``None`` so it never matches a code.
    ``columns`` (dataset column names) enables snapping of misspelt attributes.
    """
    value = V.decode_json(value)
    cols = V.ColumnIndex(columns)
    if field_id in SCALAR_FIELDS:
        v = _scalar(field_id, value)
        if field_id == "comparator" and v is not None:
            v = v.upper() if v.lower() in ("between", "not between", "in") else v
        return v
    if field_id in SET_FIELDS:
        return _set_valued(field_id, value)
    if field_id == "qty.root":
        return None if value is None else V.canonical_expr(value, cols)
    if field_id == "ref.value":
        return V.normalize_ref_value(value, cols)
    if field_id == "conditions":
        return V.normalize_conditions(value, cols)
    if field_id == "qty.model":
        return V.normalize_models(value, cols)
    return value


def to_canonical(field_id: str, value: Any) -> Any:
    """``value`` in the standardized vocabulary, in display (human code) form.

    Unlike ``normalize`` (comparison keys), this is what the extractors emit:
    PROPORTION / COUNT(*) / QUANTILE / ASSOCIATION roots, ``{"cross": [...]}`` units,
    unit-change as column + grain, ALL / COMPLEMENT arms and
    ``{family, params, outcome, predictors, spec}`` models. Invariant:
    ``normalize(f, v) == normalize(f, to_canonical(f, v))``.
    """
    if value is None:
        return None
    if field_id in SCALAR_FIELDS:
        v = _scalar(field_id, value)
        if field_id == "comparator" and v.lower() in ("between", "not between", "in"):
            v = v.upper()
        return v
    if field_id in SET_FIELDS:
        if not isinstance(value, str):
            return value
        items = [_alias(field_id, t) for t in value.split(",") if t.strip()]
        return ", ".join(items) if items else value
    if field_id in ("qty.root", "ref.value"):
        return V.display_expr(value)
    if field_id == "conditions":
        return V.canonical_conditions(value)
    if field_id == "qty.model":
        return V.canonical_models(value)
    return value


def canonical_fields(fields: dict) -> dict:
    """``to_canonical`` over a field dict; keys starting with ``_`` are kept as they are."""
    return {k: v if k.startswith("_") else to_canonical(k, v) for k, v in fields.items()}


# ── Condition ordering (adjudication A9) ──────────────────────────────────────

_TIME_RE = re.compile(r"week|month|day|hour|date|timestamp|time\b", re.I)
_INEQ_RE = re.compile(r"(<=|>=|<|>)")
_ORDER_STATS_RE = re.compile(r"(max|min|\bq[1-3]\b|percentile|quantile|decile|above|below|top_|bottom_)", re.I)


def condition_ordered(attr: Any, role: str, values: str) -> bool:
    """A9: ordered for inequality comparators, order statistics and time groupings;
    unordered for =, IN and each over categoricals."""
    vals = str(values or "")
    if _INEQ_RE.search(vals) or _ORDER_STATS_RE.search(vals):
        return True
    return bool(_TIME_RE.search(str(attr)) or _TIME_RE.search(vals))
