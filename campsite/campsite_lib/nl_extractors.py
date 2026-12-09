"""Natural Language extractors for the 11 semantic invariant fields.

Each extractor targets a single SI field and calls the LLM once.
The NLExtractor orchestrator runs all extractors and returns
dict[str, ExtractedValue].
"""

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Optional

from .utils import llm, log, extract_text_content, content_to_str, prompt_logger
from dataclasses import dataclass, field
from .contracts import (
    NL_COMPARATORS, REF_TYPES, QTY_TYPES, MODEL_FAMILIES,
    UNCERTAINTY_TYPES, UNCERTAINTY_FORMS, UNCERTAINTY_PROPAGATIONS,
    PARTITION_STRUCTURES,
)


@dataclass
class ExtractedValue:
    """One NL-extracted field value."""
    value:      Any = None
    exists:     bool = False
    confidence: float = 1.0
    metadata:   dict = field(default_factory=dict)


_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)


def parse_llm_json(content: Any) -> dict:
    """Parse JSON from an LLM response, tolerating common wrappers."""
    text = content_to_str(content)
    if not text:
        raise json.JSONDecodeError("empty LLM response", text or "", 0)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError("no parsable JSON in LLM response", text, 0)


# ── Base class ────────────────────────────────────────────────────────────────

class NLFieldExtractor(ABC):
    """Base class for extracting a single SI field from NL text via LLM."""

    field_id: str = ""
    prompt_template: str = ""

    def __init__(self, include_rationale: bool = True):
        self.include_rationale = include_rationale

    def _format_prompt(self, nl: str) -> str:
        rationale = ', "rationale": "<short explanation>"' if self.include_rationale else ""
        return self.prompt_template.format(nl=nl, rationale=rationale)

    @abstractmethod
    def normalize(self, raw_value: Any) -> Any:
        """Normalize a raw LLM-extracted value to canonical form."""
        ...

    def extract(self, nl: str, usage_records: Optional[list] = None) -> ExtractedValue:
        """Extract this SI field from NL text using the LLM."""
        if not nl or not self.prompt_template:
            return ExtractedValue(value=None, exists=False)

        prompt = self._format_prompt(nl)
        prompt_logger.log_prompt(f"NL extractor: {self.field_id}", prompt)
        response = None
        try:
            response = llm.invoke(prompt)
            if usage_records is not None:
                meta = getattr(response, "usage_metadata", None) or {}
                usage_records.append({
                    "stage": f"nl_extract_{self.field_id}",
                    "input_tokens": meta.get("input_tokens", 0),
                    "output_tokens": meta.get("output_tokens", 0),
                })
            resp = parse_llm_json(response.content)
            raw_value = resp.get("value")
            normalized = self.normalize(raw_value)
            kwargs: dict[str, Any] = dict(
                value=normalized,
                exists=normalized is not None,
                confidence=resp.get("confidence", 0.8),
            )
            if self.include_rationale:
                kwargs["metadata"] = resp
            return ExtractedValue(**kwargs)
        except Exception as e:
            raw = extract_text_content(response) if response is not None else ""
            log(f"NL extraction failed for {self.field_id}: {e}\nraw: {raw!r}\n")
            return ExtractedValue(
                value=None, exists=False,
                metadata={"extraction_failed": True, "error": str(e), "raw": raw},
            )


# ── Comparator ────────────────────────────────────────────────────────────────

class ComparatorNLExtractor(NLFieldExtractor):
    """Extract the event comparator as a canonical operator symbol."""

    field_id = "comparator"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Extract the comparator that relates the main quantity to a reference value.\n"
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        "Use ASCII operators. If the hypothesis commits to a comparison but deliberately "
        "leaves its direction open, return \"ᚦ\".\n"
        '{{"value": "<one of: >, <, =, >=, <=, !=, BETWEEN, NOT BETWEEN, IN, ᚦ, or null if absent>", '
        '"confidence": <0.0-1.0>{rationale}}}'
    )

    _NL_ALIASES: dict[str, str] = {
        "greater than": ">", "more than": ">", "exceeds": ">",
        "above": ">", "higher than": ">",
        "less than": "<", "fewer than": "<", "below": "<",
        "under": "<", "lower than": "<",
        "no more than": "<=", "no less than": ">=",
        "equal to": "=", "equals": "=", "equal": "=",
        "at least": ">=", "greater than or equal to": ">=",
        "at most": "<=", "less than or equal to": "<=",
        "not equal": "!=", "not equal to": "!=", "differs from": "!=",
        "between": "BETWEEN", "not between": "NOT BETWEEN", "outside": "NOT BETWEEN", "in": "IN",
        "≥": ">=", "≤": "<=", "≠": "!=", "þ": "ᚦ", "unspecified": "ᚦ",
    }

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, str):
            mapped = self._NL_ALIASES.get(raw_value.lower().strip(), raw_value.upper().strip())
            return mapped if mapped in NL_COMPARATORS else raw_value
        return None


# ── ref.type ──────────────────────────────────────────────────────────────────

class RefTypeNLExtractor(NLFieldExtractor):
    """Extract referent type: absent | threshold | computed."""

    field_id = "ref.type"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Classify what the main quantity is being compared against:\n"
        '- "absent" — no referent stated (e.g., "X increases over time")\n'
        '- "threshold" — a fixed literal constant (e.g., "greater than 5", "equals zero")\n'
        '- "computed" — a derived or computed value such as a summary statistic '
        '(e.g., "above the median", "relative to the baseline mean")\n'
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "absent"|"threshold"|"computed", "confidence": <0.0-1.0>{rationale}}}'
    )

    _NL_ALIASES: dict[str, str] = {
        "constant": "threshold", "fixed": "threshold", "literal": "threshold",
        "number": "threshold", "numeric": "threshold",
        "derived": "computed", "calculated": "computed", "summary": "computed",
        "statistic": "computed", "measure": "computed",
        "none": "absent", "implicit": "absent", "unspecified": "absent",
        "missing": "absent", "null": "absent",
    }

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, str):
            mapped = self._NL_ALIASES.get(raw_value.lower().strip(), raw_value.lower().strip())
            return mapped if mapped in REF_TYPES else None
        return None


# ── ref.value ─────────────────────────────────────────────────────────────────

class RefValueNLExtractor(NLFieldExtractor):
    """Extract the referent value as a literal or descriptive expression."""

    field_id = "ref.value"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Extract the referent value: the specific value, constant, or expression "
        "the main quantity is compared against.\n"
        "If the referent is a literal number or threshold, return that number as a string. "
        "Write proportions and probabilities as fractions (10 percentage points → 0.1); "
        "columns measured in percent keep their units.\n"
        "If it is a computed quantity, return it as an expression (e.g., 'MEDIAN(x)', "
        "'5 * MEAN(COUNT(*))').\n"
        "If no reference is stated and the extent of the claim is deliberately left open, "
        "return \"ᚦ\".\n"
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "<referent value string, or null>", "confidence": <0.0-1.0>{rationale}}}'
    )

    def normalize(self, raw_value: Any) -> Any:
        if raw_value is None:
            return None
        return str(raw_value).strip() if str(raw_value).strip() else None


# ── qty.type ──────────────────────────────────────────────────────────────────

class QtyTypeNLExtractor(NLFieldExtractor):
    """Extract quantity type from the 9-value taxonomy."""

    field_id = "qty.type"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Classify the quantity type. Use the FIRST category that fits:\n"
        '1. "diff-contrast" — a simple difference between two groups (A - B)\n'
        '2. "ratio-contrast" — a ratio between two groups (A / B)\n'
        '3. "diff-of-diff-contrast" — difference of differences: (A-B)-(C-D)\n'
        '4. "ratio-of-diff-contrast" — ratio of differences: (A-B)/(C-D)\n'
        '5. "diff-of-ratio-contrast" — difference of rates or proportions: (A/B)-(C/D)\n'
        '6. "ratio-of-ratio-contrast" — ratio of ratios: (A/B)/(C/D)\n'
        '7. "association" — correlation or directional relationship between attributes, '
        'or a test of association across groups\n'
        '8. "distribution" — a claim about the shape of a distribution (e.g., unimodality)\n'
        '9. "level" — a scalar aggregate of a single attribute (mean, median, count, proportion)\n'
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "<one of the 9 categories>", "confidence": <0.0-1.0>{rationale}}}'
    )

    _NL_ALIASES: dict[str, str] = {
        "level value": "level", "scalar": "level", "aggregate": "level",
        "mean": "level", "average": "level",
        "difference": "diff-contrast", "subtraction": "diff-contrast",
        "ratio": "ratio-contrast", "proportion": "level", "rate": "level",
        "diff-in-diff-contrast": "diff-of-diff-contrast", "diff-in-ratio-contrast": "diff-of-ratio-contrast",
        "correlation": "association", "relationship": "association",
        "shape": "distribution", "unimodality": "distribution",
    }

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, str):
            mapped = self._NL_ALIASES.get(raw_value.lower().strip(), raw_value.lower().strip())
            return mapped if mapped in QTY_TYPES else raw_value.lower().strip()
        return None


# ── qty.root ──────────────────────────────────────────────────────────────────

class QtyRootNLExtractor(NLFieldExtractor):
    """Extract the core data attribute(s) and direct summary function.

    Returns an expression in the standardized root syntax (CB-06), e.g.
    'MEDIAN(QUEUED_WAIT_SECONDS)' or 'ASSOCIATION(NODES_REQUESTED, RUNTIME)'.
    """

    field_id = "qty.root"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Extract the core quantity root: the primary data attribute(s) and the "
        "direct summary function applied, if any.\n"
        "Use only these functions: MEDIAN, MEAN, SUM, MAX, MIN, COUNT(*), PROPORTION(p), P(p), "
        "QUANTILE(x, q), ASSOCIATION(x, y), SLOPE(y ~ x), LOGIT(p), FUNCTION(y ~ x), "
        "DISTRIBUTION(x, ...), STANDARDIZE(x), log1p(x).\n"
        "Examples:\n"
        '- "The median queue wait time" → "MEDIAN(queue_wait_time)"\n'
        '- "Number of jobs" → "COUNT(*)"\n'
        '- "The share of jobs with EXIT_CODE != 0" → "PROPORTION(EXIT_CODE != 0)" '
        '(observed share; P(p) is a model-estimated probability)\n'
        '- "The 75th percentile of x" → "QUANTILE(x, 0.75)"\n'
        '- "Nodes and runtime are positively associated" → "ASSOCIATION(nodes, runtime)" '
        '(use SLOPE(runtime ~ nodes) when the claim is about the slope\'s magnitude)\n'
        '- "Power as a function of utilization" → "FUNCTION(power ~ utilization)"\n'
        '- "The joint distribution of a and b" → "DISTRIBUTION(a, b)"\n'
        "Rank-based tests are coded on the median of the tested variable. Use attribute "
        "names from the text and ASCII comparison operators.\n"
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "<quantity root expression>", "confidence": <0.0-1.0>{rationale}}}'
    )

    def normalize(self, raw_value: Any) -> Any:
        if raw_value is None:
            return None
        return str(raw_value).strip() if str(raw_value).strip() else None


# ── qty.uncertainty.type ──────────────────────────────────────────────────────

class UncertaintyTypeNLExtractor(NLFieldExtractor):
    """Extract uncertainty type: none | underspecified | derived | modeled."""

    field_id = "qty.uncertainty.type"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Classify how uncertainty about the quantity is handled:\n"
        '- "none" — no uncertainty mentioned; quantity is a point estimate\n'
        '- "underspecified" — uncertainty implied but not quantified '
        '(e.g., "approximately", "tends to", no explicit method)\n'
        '- "derived" — uncertainty is computed from the data '
        '(e.g., standard deviation, bootstrap CI, empirical interval)\n'
        '- "modeled" — uncertainty comes from a statistical model '
        '(e.g., regression SE, Bayesian posterior, model-based CI)\n'
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "none"|"underspecified"|"derived"|"modeled", '
        '"confidence": <0.0-1.0>{rationale}}}'
    )

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, str):
            v = raw_value.lower().strip()
            return v if v in UNCERTAINTY_TYPES else None
        return None


# ── qty.uncertainty.form ──────────────────────────────────────────────────────

class UncertaintyFormNLExtractor(NLFieldExtractor):
    """Extract uncertainty form (representation type)."""

    field_id = "qty.uncertainty.form"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Classify the FORM of uncertainty representation:\n"
        '- "NA" — no uncertainty present\n'
        '- "variance" — standard deviation or variance (e.g., "SD of ...", "±")\n'
        '- "interval" — confidence or credible interval (e.g., "95% CI", "error bars")\n'
        '- "probability" — probability statement (e.g., "P(...) > 0.95")\n'
        '- "p-value" — hypothesis test p-value (e.g., "p < 0.05")\n'
        '- "information criterion" — model selection criterion (e.g., BIC, AIC, WAIC)\n'
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "NA"|"variance"|"interval"|"probability"|"p-value"|"information criterion", '
        '"confidence": <0.0-1.0>{rationale}}}'
    )

    _NL_ALIASES: dict[str, str] = {
        "none": "NA", "no uncertainty": "NA", "point": "NA",
        "standard deviation": "variance", "sd": "variance", "std": "variance",
        "confidence interval": "interval", "ci": "interval", "credible interval": "interval",
        "error bar": "interval", "error bars": "interval",
        "posterior": "probability", "bootstrap": "interval",
        "p value": "p-value", "p-val": "p-value", "pvalue": "p-value",
        "information-criterion": "information criterion",
        "bic": "information criterion", "aic": "information criterion",
        "waic": "information criterion", "loo": "information criterion",
    }

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, str):
            mapped = self._NL_ALIASES.get(raw_value.lower().strip(), raw_value.lower().strip())
            return mapped if mapped in UNCERTAINTY_FORMS else None
        return None


# ── qty.uncertainty.propagation ───────────────────────────────────────────────

class UncertaintyPropagationNLExtractor(NLFieldExtractor):
    """Extract uncertainty propagation: captured | collapsed | NA."""

    field_id = "qty.uncertainty.propagation"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Determine how the uncertainty in the quantity is propagated:\n"
        '- "NA" — no uncertainty in the hypothesis\n'
        '- "captured" — uncertainty is preserved and reported '
        '(e.g., "the 95% CI for the mean", "show the bootstrap distribution")\n'
        '- "collapsed" — uncertainty is reduced to a point before further '
        'aggregation (e.g., "the average of the CI widths", '
        '"mean of the bootstrap standard deviations")\n'
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "NA"|"captured"|"collapsed", "confidence": <0.0-1.0>{rationale}}}'
    )

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, str):
            v = raw_value.lower().strip()
            # Map common synonyms
            if v in ("none", "no uncertainty", "absent"):
                return "NA"
            if v in ("preserved", "reported", "propagated", "retained"):
                return "captured"
            if v in ("reduced", "aggregated", "summarized", "averaged"):
                return "collapsed"
            return v if v in UNCERTAINTY_PROPAGATIONS else None
        return None


# ── qty.model ─────────────────────────────────────────────────────────────────

class QtyModelNLExtractor(NLFieldExtractor):
    """Extract model specifications (CB-07): list of {family, params, outcome, predictors, spec}."""

    field_id = "qty.model"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Identify any statistical tests or models stated or implied.\n"
        "For each, extract:\n"
        '- "family": one of kruskal_wallis, mann_whitney_u, chi_square_gof, spearman_rank, '
        "wilcoxon_signed_rank, hartigan_dip, hill_estimator, likelihood_ratio_test, "
        "logistic_regression, bayesian_binomial, robust_regression, segmented_regression, "
        "linear_model, gam, mixture, hidden_markov_model\n"
        '- "params": settings as an object, e.g. {{"k": 2}} for a two-component mixture, '
        '{{"states": 2}} for a two-regime HMM, otherwise {{}}\n'
        '- "outcome": list of variables. For tests, the tested variable(s) (both variables '
        "for a correlation test); for models, the response\n"
        '- "predictors": list of predictors. Always [] for tests (grouping variables are '
        'conditions, not predictors). For models, [] if the hypothesis rules covariates out, '
        '["ᚦ"] if it leaves them open\n'
        '- "spec": list of other stated specifics (e.g., "random intercept: HOST"), often []\n'
        "Statistics such as p-values or BIC are not models; they belong to uncertainty.\n"
        "If no test or model is implied, return an empty list.\n"
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": [{{"family": "...", "params": {{}}, "outcome": [...], "predictors": [...], '
        '"spec": [...]}}], "confidence": <0.0-1.0>{rationale}}}'
    )

    @staticmethod
    def _as_list(v: Any) -> list:
        if v is None or v == "":
            return []
        return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]

    def normalize(self, raw_value: Any) -> Any:
        if not isinstance(raw_value, list):
            return []
        out = []
        for m in raw_value:
            if not isinstance(m, dict):
                continue
            legacy = self._as_list(m.get("assumptions"))
            family = str(m.get("family") or (legacy[0] if legacy else "")).strip().lower()
            family = family.replace("-", "_").replace(" ", "_")
            if family not in MODEL_FAMILIES:
                from .extract.codebook import model_family
                family = model_family(family) or family
            out.append({
                "family": family,
                "params": m.get("params") if isinstance(m.get("params"), dict) else {},
                "outcome": self._as_list(m.get("outcome", m.get("outcomes"))),
                "predictors": self._as_list(m.get("predictors")),
                "spec": self._as_list(m.get("spec")),
            })
        return out


# ── event.partition ───────────────────────────────────────────────────────────

class EventPartitionNLExtractor(NLFieldExtractor):
    """Extract event partition structure: single | omnibus | pairwise | stratified."""

    field_id = "event.partition"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Classify the partition structure of the analysis:\n"
        '- "single" — no grouping; one overall quantity\n'
        '- "omnibus" — one quantity per group across all groups '
        '(signals: "for each X", "by X", "across X")\n'
        '- "pairwise" — direct pairwise comparison between specific groups '
        '(signals: "A vs B", "comparing A to B", "the difference between A and B")\n'
        '- "stratified" — analysis repeated independently within strata '
        '(signals: "within each X", "separately for each X", "stratified by X")\n'
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "single"|"omnibus"|"pairwise"|"stratified", '
        '"confidence": <0.0-1.0>{rationale}}}'
    )

    _NL_ALIASES: dict[str, str] = {
        "none": "single", "overall": "single", "no partition": "single",
        "grouped": "omnibus", "across groups": "omnibus",
        "comparison": "pairwise", "contrast": "pairwise",
        "repeated": "stratified", "nested": "stratified",
    }

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, str):
            mapped = self._NL_ALIASES.get(raw_value.lower().strip(), raw_value.lower().strip())
            return mapped if mapped in PARTITION_STRUCTURES else None
        return None


# ── conditions ────────────────────────────────────────────────────────────────

class ConditionsNLExtractor(NLFieldExtractor):
    """Extract structured condition records from NL hypothesis.

    Each condition: {attr, role, values, ordered}
    """

    field_id = "conditions"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Extract all conditions — data attributes that restrict, partition, "
        "or stratify the analysis.\n\n"
        "For each condition, determine:\n"
        '1. "attr": data attribute name (e.g., "QUEUE_NAME")\n'
        '2. "role": exactly one of:\n'
        '   - "filter" — restricts to a subset '
        '(signals: "among X", "where X = y", "only for", "restricted to")\n'
        '   - "partition-key" — groups data for omnibus analysis '
        '(signals: "by X", "across each X", "for each X", "grouped by")\n'
        '   - "contrast-arm" — one side of a simple A vs B comparison\n'
        '   - "contrast-arm-inner" — inner factor in a nested contrast '
        '(e.g., within-group comparison in a diff-in-diff)\n'
        '   - "contrast-arm-outer" — outer factor in a nested contrast\n'
        '   - "unit-change" — defines the unit of repeated measurement '
        '(signals: "per X", "for each time point", "by day/week/month"). For time units, '
        'attr is the time column and values is one of hour, day, week, month\n'
        '3. "values": value specification — '
        '"each" for all levels, "{{a, b}}" for specific levels, '
        '"= x" for exact filters. For contrast arms list the first arm (minuend or '
        'numerator) first; write ALL for the whole analysis set and COMPLEMENT for '
        '"all others" (the analysis set minus the other arm)\n'
        '4. "ordered": true if levels have intrinsic order '
        "(time, dose, rank), false otherwise\n"
        'Units crossed with each other (e.g., host-hours) are one list element '
        '{{"cross": [condition, condition]}}.\n\n'
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": [{{"attr": "...", "role": "...", "values": "...", "ordered": true|false}}], '
        '"confidence": <0.0-1.0>{rationale}}}'
    )

    @staticmethod
    def _condition(c: dict) -> dict:
        return {
            "attr": c.get("attr", ""),
            "role": c.get("role", "filter"),
            "values": str(c.get("values", "")),
            "ordered": bool(c.get("ordered", False)),
        }

    def normalize(self, raw_value: Any) -> Any:
        if not isinstance(raw_value, list):
            return []
        out = []
        for c in raw_value:
            if not isinstance(c, dict):
                continue
            if isinstance(c.get("cross"), list):
                out.append({"cross": [self._condition(m) for m in c["cross"] if isinstance(m, dict)]})
            else:
                out.append(self._condition(c))
        return out


# ── Orchestrator ──────────────────────────────────────────────────────────────

_ALL_EXTRACTORS: list[type[NLFieldExtractor]] = [
    ComparatorNLExtractor,
    RefTypeNLExtractor,
    RefValueNLExtractor,
    QtyTypeNLExtractor,
    QtyRootNLExtractor,
    UncertaintyTypeNLExtractor,
    UncertaintyFormNLExtractor,
    UncertaintyPropagationNLExtractor,
    QtyModelNLExtractor,
    EventPartitionNLExtractor,
    ConditionsNLExtractor,
]


class NLExtractor:
    """Orchestrates all 11 SI field extractors.

    Runs each extractor and returns dict[field_id → ExtractedValue].
    Pass extractors=["comparator", "conditions"] to run a subset.
    """

    def __init__(
        self,
        extractors: Optional[list[str]] = None,
        include_rationale: bool = True,
    ):
        self.include_rationale = include_rationale
        if extractors is None:
            self.extractors: list[NLFieldExtractor] = [
                cls(include_rationale=include_rationale) for cls in _ALL_EXTRACTORS
            ]
        else:
            requested = set(extractors)
            self.extractors = [
                cls(include_rationale=include_rationale)
                for cls in _ALL_EXTRACTORS
                if cls.field_id in requested
            ]

    def extract_all(
        self, nl: str, usage_records: Optional[list] = None
    ) -> dict[str, ExtractedValue]:
        """Extract all configured SI fields from an NL hypothesis string."""
        results = {}
        for extractor in self.extractors:
            results[extractor.field_id] = extractor.extract(nl, usage_records=usage_records)
        return results

    def get_extractor(self, field_id: str) -> Optional[NLFieldExtractor]:
        """Return the extractor for a given field_id, or None."""
        for extractor in self.extractors:
            if extractor.field_id == field_id:
                return extractor
        return None
