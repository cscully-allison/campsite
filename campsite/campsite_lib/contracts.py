"""Single source of truth for SI field constants, valid value sets, and thresholds.

Used by nl_extractors.py (NL vocabularies), ir_parser.py (VALID_COMPARATORS) and
artifact_gen.py (allowed marks / channels). The canonical SI vocabulary for extraction and
comparison is extract/codebook.py; the NL vocabularies below follow the standardized NL
coding (normalized_ground_truth_docs/NL_Extractions_Vocabulary_Review_v3.xlsx, Codebook
and Families sheets).
"""

# ── BoW cosine similarity threshold ──────────────────────────────────────────

# ── Comparator ───────────────────────────────────────────────────────────────
VALID_COMPARATORS: frozenset[str] = frozenset([
    "=", "!=", ">", "<", ">=", "<=", "BETWEEN", "IN",
    "ᚦ",   # unspecified
])
# NL coding also uses NOT BETWEEN (H08); the IR grammar does not.
NL_COMPARATORS: frozenset[str] = VALID_COMPARATORS | {"NOT BETWEEN"}

# ── ref.type ─────────────────────────────────────────────────────────────────
REF_TYPES: frozenset[str] = frozenset([
    "absent",     # ᚦ / unspecified referent
    "threshold",  # literal constant (Const node)
    "computed",   # FuncCall or BinaryExpr referent
])

# ── qty.type ─────────────────────────────────────────────────────────────────
QTY_TYPES: frozenset[str] = frozenset([
    "level",                         # scalar + collapsing aggregate (MEDIAN, PROPORTION, …)
    "distribution",                  # shape of a (joint) distribution, no collapsing aggregate
    "association",                   # ASSOCIATION / SLOPE / test of association
    "diff-contrast",                 # a - b
    "ratio-contrast",                # a / b
    "diff-of-diff-contrast",         # (a - b) - (c - d)
    "ratio-of-diff-contrast",        # (a - b) / (c - d)
    "diff-of-ratio-contrast",        # (a / b) - (c / d)
    "ratio-of-ratio-contrast",       # (a / b) / (c / d)
])

# ── qty.uncertainty.type ─────────────────────────────────────────────────────
UNCERTAINTY_TYPES: frozenset[str] = frozenset([
    "none",           # collapsing aggregate with no uncertainty term
    "underspecified", # bare attribute reference, no aggregate
    "derived",        # STDDEV / VARIANCE on a non-modeled attribute
    "modeled",        # model syntax (extract(model, ...))
])

# ── qty.uncertainty.form ─────────────────────────────────────────────────────
UNCERTAINTY_FORMS: frozenset[str] = frozenset([
    "NA",                    # no uncertainty present
    "variance",              # STDDEV / VARIANCE
    "interval",              # CI
    "probability",           # probability expression
    "p-value",               # p-value from a test or model
    "information criterion", # BIC / WAIC / AIC / LOO
])

# ── qty.uncertainty.propagation ───────────────────────────────────────────────
UNCERTAINTY_PROPAGATIONS: frozenset[str] = frozenset([
    "captured",   # uncertainty source is NOT further collapsed (carried forward)
    "collapsed",  # uncertainty source IS wrapped by a collapsing aggregate
    "NA",         # no uncertainty present
])

# ── event.partition ───────────────────────────────────────────────────────────
PARTITION_STRUCTURES: frozenset[str] = frozenset([
    "single",     # no across/within partition
    "omnibus",    # EACH partition (one group per value)
    "pairwise",   # PAIRS partition (pairs of groups)
    "stratified", # WITHIN partition present
])

# ── conditions roles ──────────────────────────────────────────────────────────
CONDITIONS_ROLES: frozenset[str] = frozenset([
    "filter",              # reduces the dataset to a subset
    "partition-key",       # groups data for comparison
    "stratification-key",  # used in WITHIN clause
    "contrast-arm",        # one side of a comparison
    "contrast-arm-inner",  # inner factor in a nested contrast
    "contrast-arm-outer",  # outer factor in a nested contrast
    "unit-change",         # change unit (BY EACH grouping key); time column + grain
])
# Crossed units are a list element {"cross": [condition, condition]} (CB-13).
ARM_TOKENS: frozenset[str] = frozenset(["ALL", "COMPLEMENT"])          # CB-08
TIME_GRAINS: frozenset[str] = frozenset(["hour", "day", "week", "month"])  # CB-09

# ── qty.root functions (CB-06 closed list) ────────────────────────────────────
ROOT_FUNCTIONS: frozenset[str] = frozenset([
    "MEDIAN", "MEAN", "SUM", "MAX", "MIN", "COUNT", "PROPORTION", "P", "QUANTILE",
    "ASSOCIATION", "SLOPE", "LOGIT", "FUNCTION", "DISTRIBUTION", "STANDARDIZE", "log1p",
])

# ── qty.model families (CB-07, Families sheet) ────────────────────────────────
MODEL_KEYS: tuple[str, ...] = ("family", "params", "outcome", "predictors", "spec")
TEST_FAMILIES: frozenset[str] = frozenset([
    "kruskal_wallis", "mann_whitney_u", "chi_square_gof", "spearman_rank",
    "wilcoxon_signed_rank", "hartigan_dip", "hill_estimator", "likelihood_ratio_test",
])
MODEL_FAMILIES: frozenset[str] = TEST_FAMILIES | frozenset([
    "logistic_regression", "bayesian_binomial", "robust_regression", "segmented_regression",
    "linear_model", "gam", "mixture", "hidden_markov_model",
])

# ── Artifact generation channels ──────────────────────────────────────────────
ALLOWED_CHANNELS: frozenset[str] = frozenset([
    "x", "y", "x2", "y2", "xOffset", "yOffset",
    "color", "size", "shape", "opacity",
    "row", "column", "facet",
    "tooltip", "text",
    "detail", "order",
])

# ── Grouping functions (recognized in grouping_key) ───────────────────────────
GROUPING_FUNCS: frozenset[str] = frozenset([
    "WEEK", "MONTH", "DAY_OF_WEEK", "QUARTILE", "DECILE", "BIN",
])

# ── Model characteristics (recognized in Extract second arg) ──────────────────
MODEL_CHARACTERISTICS: frozenset[str] = frozenset([
    "SUMMARY", "QUALITY", "FIT_METRIC", "PARAMETER_VALUE",
    "BIC", "WAIC", "AIC", "LOO", "PVALUE",
])

# ── Collapsing aggregate functions ────────────────────────────────────────────
COLLAPSING_AGGREGATES: frozenset[str] = frozenset([
    "AVG", "MEAN", "MEDIAN", "SUM", "COUNT", "MIN", "MAX",
])

# ── Uncertainty functions ─────────────────────────────────────────────────────
UNCERTAINTY_FUNCS: frozenset[str] = frozenset([
    "STDDEV", "VARIANCE", "CI",
])

# ── Association functions ─────────────────────────────────────────────────────
ASSOCIATION_FUNCS: frozenset[str] = frozenset([
    "CORR", "PERCENTILE", "QUANTILE",
])

# ── Artifact generation (legacy) ──────────────────────────────────────────────
code_artifact_contract: dict = {
    "uncertainty_estimator": "bootstrap",
    "n_draws": 1000,
    "confidence_level": 0.95,
}

vis_artifact_contract: dict = {
    "output_format": "altair",
    "encodings": list(ALLOWED_CHANNELS),
    "continuous_markings": ["point", "area"],
}
