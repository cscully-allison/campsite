"""Single source of truth for SI field constants, valid value sets, and thresholds.

Used by si_checkers.py, nl_extractors.py, vega_utils.py, and si_comparators.py.
"""

# ── BoW cosine similarity threshold ──────────────────────────────────────────
BOW_COSINE_THRESHOLD: float = 0.90

# ── Comparator ───────────────────────────────────────────────────────────────
VALID_COMPARATORS: frozenset[str] = frozenset([
    "=", "!=", ">", "<", ">=", "<=", "BETWEEN", "IN",
    "ᚦ",   # unspecified
])

# ── ref.type ─────────────────────────────────────────────────────────────────
REF_TYPES: frozenset[str] = frozenset([
    "absent",     # ᚦ / unspecified referent
    "threshold",  # literal constant (Const node)
    "computed",   # FuncCall or BinaryExpr referent
])

# ── qty.type ─────────────────────────────────────────────────────────────────
QTY_TYPES: frozenset[str] = frozenset([
    "level",                         # scalar + collapsing aggregate (AVG, MEDIAN, …)
    "distribution",                  # DistributionQuantity wrapper or no collapsing aggregate
    "association",                   # CORR or equivalent
    "diff-contrast",                 # a - b
    "ratio-contrast",                # a / b
    "diff-in-diff-contrast",         # (a - b) - (c - d)
    "ratio-of-diff-contrast",        # (a - b) / (c - d)
    "diff-in-ratio-contrast",        # (a / b) - (c / d)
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
    "distribution",          # DistributionQuantity
    "p-value",               # p-value from model
    "information-criterion", # BIC / WAIC / AIC / LOO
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
    "unit-change",         # change unit (BY EACH grouping key)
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
