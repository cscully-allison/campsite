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
from .si_checkers import ExtractedValue
from .contracts import (
    VALID_COMPARATORS, REF_TYPES, QTY_TYPES,
    UNCERTAINTY_TYPES, UNCERTAINTY_FORMS, UNCERTAINTY_PROPAGATIONS,
    PARTITION_STRUCTURES,
)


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
        '{{"value": "<one of: >, <, =, >=, <=, !=, BETWEEN, IN, or null if absent>", '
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
        "between": "BETWEEN", "in": "IN",
    }

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, str):
            mapped = self._NL_ALIASES.get(raw_value.lower().strip(), raw_value.upper().strip())
            return mapped if mapped in VALID_COMPARATORS else raw_value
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
        "If the referent is a literal number or threshold, return that number as a string.\n"
        "If it is a derived quantity (e.g., 'the median', 'the national average'), "
        "return a short descriptive phrase.\n"
        "If no referent is stated, return null.\n"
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
        '3. "diff-in-diff-contrast" — difference of differences: (A-B)-(C-D)\n'
        '4. "ratio-of-diff-contrast" — ratio of differences: (A-B)/(C-D)\n'
        '5. "diff-in-ratio-contrast" — difference of ratios: (A/B)-(C/D)\n'
        '6. "ratio-of-ratio-contrast" — ratio of ratios: (A/B)/(C/D)\n'
        '7. "association" — correlation or directional relationship between two attributes\n'
        '8. "distribution" — an uncertainty distribution (CI, bootstrap, posterior)\n'
        '9. "level" — a scalar aggregate of a single attribute (mean, median, count)\n'
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "<one of the 9 categories>", "confidence": <0.0-1.0>{rationale}}}'
    )

    _NL_ALIASES: dict[str, str] = {
        "level value": "level", "scalar": "level", "aggregate": "level",
        "mean": "level", "average": "level",
        "difference": "diff-contrast", "subtraction": "diff-contrast",
        "ratio": "ratio-contrast", "proportion": "ratio-contrast",
        "correlation": "association", "relationship": "association",
        "uncertainty": "distribution", "ci": "distribution",
        "confidence interval": "distribution", "bootstrap": "distribution",
    }

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, str):
            mapped = self._NL_ALIASES.get(raw_value.lower().strip(), raw_value.lower().strip())
            return mapped if mapped in QTY_TYPES else raw_value.lower().strip()
        return None


# ── qty.root ──────────────────────────────────────────────────────────────────

class QtyRootNLExtractor(NLFieldExtractor):
    """Extract the core data attribute(s) and direct summary function.

    Returns a short phrase like 'MEDIAN(QUEUED_WAIT_SECONDS)' or
    'correlation between NODES_REQUESTED and RUNTIME'.
    """

    field_id = "qty.root"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Extract the core quantity root: the primary data attribute(s) and the "
        "direct summary function applied, if any.\n"
        "Examples:\n"
        '- "The median queue wait time" → "MEDIAN(queue_wait_time)"\n'
        '- "Number of jobs" → "COUNT(jobs)"\n'
        '- "Correlation between nodes and runtime" → "CORR(nodes, runtime)"\n'
        "Use attribute names from the text, capitalize function names.\n"
        "If no specific attribute or function is mentioned, return a short "
        "noun phrase describing the quantity.\n"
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
        '- "distribution" — full predictive/posterior distribution '
        '(e.g., "the distribution of ...", "bootstrap draws")\n'
        '- "p-value" — hypothesis test p-value (e.g., "p < 0.05")\n'
        '- "information-criterion" — model selection criterion (e.g., BIC, AIC, WAIC)\n'
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": "NA"|"variance"|"interval"|"probability"|"distribution"|"p-value"|"information-criterion", '
        '"confidence": <0.0-1.0>{rationale}}}'
    )

    _NL_ALIASES: dict[str, str] = {
        "none": "NA", "no uncertainty": "NA", "point": "NA",
        "standard deviation": "variance", "sd": "variance", "std": "variance",
        "confidence interval": "interval", "ci": "interval", "credible interval": "interval",
        "error bar": "interval", "error bars": "interval",
        "posterior": "distribution", "bootstrap": "distribution",
        "p value": "p-value", "p-val": "p-value", "pvalue": "p-value",
        "bic": "information-criterion", "aic": "information-criterion",
        "waic": "information-criterion", "loo": "information-criterion",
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
    """Extract model specifications: list of {outcome, predictors, assumptions}."""

    field_id = "qty.model"
    prompt_template = (
        "You are given a natural language hypothesis.\n"
        "Identify any statistical models implied or stated.\n"
        "For each model, extract:\n"
        '- "outcome": the dependent variable or estimand\n'
        '- "predictors": list of independent variables or covariates (may be [])\n'
        '- "assumptions": list of model assumptions mentioned '
        '(e.g., "linearity", "independence", "normality")\n'
        "If no model is implied, return an empty list.\n"
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": [{{"outcome": "...", "predictors": [...], "assumptions": [...]}}], '
        '"confidence": <0.0-1.0>{rationale}}}'
    )

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, list):
            return [
                {
                    "outcome": m.get("outcome", ""),
                    "predictors": list(m.get("predictors", [])),
                    "assumptions": list(m.get("assumptions", [])),
                }
                for m in raw_value
                if isinstance(m, dict)
            ]
        return []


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
        '   - "stratification-key" — repeats analysis within strata '
        '(signals: "within each X", "separately for each X", "stratified by")\n'
        '   - "contrast-arm" — one side of a simple A vs B comparison\n'
        '   - "contrast-arm-inner" — inner factor in a nested contrast '
        '(e.g., within-group comparison in a diff-in-diff)\n'
        '   - "contrast-arm-outer" — outer factor in a nested contrast\n'
        '   - "unit-change" — defines the unit of repeated measurement '
        '(signals: "per X", "for each time point", "by day/week/month")\n'
        '3. "values": value specification — '
        '"each" for all levels, "{a, b}" for specific levels, '
        '"= x" for exact filters\n'
        '4. "ordered": true if levels have intrinsic order '
        "(time, dose, rank), false otherwise\n\n"
        "Natural Language Hypothesis: {nl}\n\n"
        "Return a JSON object:\n"
        '{{"value": [{{"attr": "...", "role": "...", "values": "...", "ordered": true|false}}], '
        '"confidence": <0.0-1.0>{rationale}}}'
    )

    def normalize(self, raw_value: Any) -> Any:
        if isinstance(raw_value, list):
            return [
                {
                    "attr": c.get("attr", ""),
                    "role": c.get("role", "filter"),
                    "values": str(c.get("values", "")),
                    "ordered": bool(c.get("ordered", False)),
                }
                for c in raw_value
                if isinstance(c, dict)
            ]
        return []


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
