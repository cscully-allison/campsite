"""IR: grammar-guided NL → IR → VIS pipeline step.

Sequence:
  1. NL → IR  (LLM with grammar conventions in prompt)
  2. IR → AST (ir_parser.parse_hypothesis)
  3. IR → VIS (artifact_gen_ir: grammar-guided prompt)
  4. Extract IR SI bundle  (direct AST traversal)
  5. Extract VIS SI bundle (vega_utils + code_analysis)
"""

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ..artifact_gen import generate_artifact_ir
from ..ir_ast import ParseResult
from ..ir_parser import parse_hypothesis, parse_result_to_dict
from ..utils import get_llm_instance, log, extract_text_content, prompt_logger
from ..vega_utils import (
    extract_conditions_from_spec,
    extract_qty_root_fields,
    extract_ref_value,
)
from ..code_analysis import (
    extract_model_from_code,
    extract_qty_root_from_code,
    extract_conditions_from_code,
    detect_event_partition_from_code,
    find_vis_source_locations,
)
from .records import IRResult, SIBundle

_GRAMMAR = ""

with open(Path(__file__).resolve().parent / ".." / "grammar_specs" / "grammar.peg", 'r') as f:
    _GRAMMAR = f.read()

# Prompt to generate the IR string from NL
_IR_GEN_PROMPT = """\
You are a formal hypothesis translator. Convert the following natural language hypothesis \
into a structured formal hypothesis using the grammar provided:

{grammar}

Be very careful to translate this using only production rules allowable by the grammar. The result
should be deterministically parsable.

Return ONLY the formal hypothesis string — no explanation, no markdown, no code fences.

Natural language hypothesis: {hypothesis}

Dataset columns available: {columns}
"""

_IR_RETRY_PROMPT = """\
You are a formal hypothesis translator. A previous attempt to translate the natural language \
hypothesis below produced an IR string that could not be parsed.

Grammar:
{grammar}

Natural language hypothesis: {hypothesis}
Dataset columns available: {columns}

Previous (invalid) IR output:
{previous_ir}

Parse errors encountered:
{errors}

Correct the IR so it is valid according to the grammar above. \
Adhere exactly to the grammar — only use production rules the grammar allows. \
Return ONLY the corrected formal hypothesis string — no explanation, no markdown, no code fences.
"""

_MAX_IR_RETRIES = 2


def _columns_to_str(data_summary: dict) -> str:
    """Flatten columns into a string.

    Handles three formats:
      - dict[str, dict]: {col_name: metadata_dict, ...} (e.g. aurora_data_summary.json)
      - list[dict]: [{"name": col, "type": ...}, ...]
      - list[str]: ["col1", "col2", ...]
    """
    cols = data_summary.get("columns", [])
    if not cols:
        return "(unknown)"
    if isinstance(cols, dict):
        parts = []
        for name, meta in cols.items():
            dtype = meta.get("dtype") or meta.get("type") or "" if isinstance(meta, dict) else ""
            parts.append(f"{name} ({dtype})" if dtype else name)
        return ", ".join(parts)
    if isinstance(cols[0], dict):
        return ", ".join(
            f"{c['name']} ({c.get('type', '')})" if c.get('type') else c['name']
            for c in cols
        )
    return ", ".join(cols)


async def _generate_ir(
    hypothesis_text: str,
    data_summary: dict,
    usage_records: Optional[list] = None,
) -> str:
    """Call LLM to translate NL → formal IR string."""
    columns = _columns_to_str(data_summary)
    prompt = _IR_GEN_PROMPT.format(
        hypothesis=hypothesis_text,
        columns=columns,
        grammar=_GRAMMAR
    )
    prompt_logger.log_prompt("IR generation", prompt)
    response = await get_llm_instance().ainvoke(prompt)
    if usage_records is not None:
        meta = getattr(response, "usage_metadata", None) or {}
        usage_records.append({
            "stage": "ir_gen",
            "input_tokens": meta.get("input_tokens", 0),
            "output_tokens": meta.get("output_tokens", 0),
        })
    return extract_text_content(response)


def _format_parse_errors(parse_result: "ParseResult") -> str:
    """Format ErrorNode list into a human-readable string for the retry prompt."""
    lines = []
    for err in parse_result.errors:
        loc = f" (chars {err.start}–{err.end})" if err.end > err.start else ""
        lines.append(f"- [{err.boundary}]{loc}: {err.message}")
        if err.text:
            lines.append(f"  near: {err.text!r}")
    return "\n".join(lines) if lines else "(no detail available)"


async def _generate_ir_with_retry(
    hypothesis_text: str,
    data_summary: dict,
    usage_records: Optional[list] = None,
) -> "tuple[str, ParseResult]":
    """Generate IR and retry up to _MAX_IR_RETRIES times if the parse fails."""
    columns = _columns_to_str(data_summary)
    ir_text = await _generate_ir(hypothesis_text, data_summary, usage_records)
    parse_result = parse_hypothesis(ir_text)

    for attempt in range(_MAX_IR_RETRIES):
        if not parse_result.is_partial:
            break
        error_detail = _format_parse_errors(parse_result)
        log(f"[IR retry {attempt + 1}/{_MAX_IR_RETRIES}] Parse failed — re-prompting with errors:\n{error_detail}\n")
        prompt = _IR_RETRY_PROMPT.format(
            grammar=_GRAMMAR,
            hypothesis=hypothesis_text,
            columns=columns,
            previous_ir=ir_text,
            errors=error_detail,
        )
        prompt_logger.log_prompt(f"IR retry (attempt {attempt + 1})", prompt)
        response = await get_llm_instance().ainvoke(prompt)
        if usage_records is not None:
            meta = getattr(response, "usage_metadata", None) or {}
            usage_records.append({
                "stage": "ir_gen_retry",
                "input_tokens": meta.get("input_tokens", 0),
                "output_tokens": meta.get("output_tokens", 0),
            })
        ir_text = extract_text_content(response)
        parse_result = parse_hypothesis(ir_text)

    return ir_text, parse_result


# ── AST traversal helpers ─────────────────────────────────────────────────────

def _node_to_str(node) -> Optional[str]:
    """Convert an AST node to a human-readable string (no predicate detail)."""
    if node is None:
        return None
    t = getattr(node, "type", None)
    if t == "attr":
        return node.name
    if t == "const":
        return str(node.value)
    if t == "partition_var":
        return f"${node.name}"
    if t == "func":
        args_str = ", ".join(filter(None, (_node_to_str(a) for a in node.args)))
        return f"{node.name}({args_str})"
    if t == "binary":
        return f"({_node_to_str(node.lhs)} {node.op} {_node_to_str(node.rhs)})"
    if t == "conditioned_expr":
        return _node_to_str(node.expr)  # strip the WHERE clause
    if t == "unit_series":
        fc = _node_to_str(node.func_call) or ""
        gk_attrs = [gk.attr for gk in (node.grouping or [])]
        return f"{fc} BY {', '.join(gk_attrs)}" if gk_attrs else fc
    if t == "extract":
        m = node.model
        if m:
            preds = ", ".join(filter(None, (_node_to_str(p) for p in m.predictors)))
            outs = ", ".join(filter(None, (_node_to_str(o) for o in m.outcomes)))
            return f"{node.extract_type}({m.ident}([{preds}], [{outs}]))"
        return f"{node.extract_type}(?)"
    if t == "distribution":
        return f"Distribution({_node_to_str(node.expr)})"
    if t == "expectation":
        return f"E[{_node_to_str(node.expr)}]"
    if t == "contrast":
        return f"({_node_to_str(node.lhs)} {node.op} {_node_to_str(node.rhs)})"
    if t == "set_referent":
        items_str = ", ".join(filter(None, (_node_to_str(i) for i in node.items)))
        return f"{{{items_str}}}"
    if t == "unspecified":
        return "ᚦ"
    if t == "error":
        return None
    return str(node)


def _qty_root_str(qty) -> Optional[str]:
    """Extract the core quantity expression as a readable string."""
    if qty is None:
        return None
    t = getattr(qty, "type", None)
    if t == "contrast":
        lhs = qty.lhs
        inner = getattr(lhs, "expr", None) if hasattr(lhs, "expr") else lhs
        return _node_to_str(inner)
    if t == "expectation":
        return _node_to_str(qty.expr)
    if t == "distribution":
        return _node_to_str(qty.expr)
    return _node_to_str(qty)


def _classify_qty_type(qty) -> str:
    """Classify quantity type from AST structure."""
    if qty is None:
        return "level"
    t = getattr(qty, "type", None)
    if t == "distribution":
        return "distribution"
    if t == "contrast":
        outer_op = qty.op
        lhs_type = _classify_qty_type(qty.lhs)
        rhs_type = _classify_qty_type(qty.rhs)
        inner_is_contrast = "contrast" in lhs_type or "contrast" in rhs_type
        inner = lhs_type if "contrast" in lhs_type else rhs_type
        if outer_op in ("-", "+"):
            if inner_is_contrast:
                return "diff-in-ratio-contrast" if "ratio" in inner else "diff-in-diff-contrast"
            return "diff-contrast"
        if outer_op in ("*", "/"):
            if inner_is_contrast:
                return "ratio-of-diff-contrast" if "diff" in inner else "ratio-of-ratio-contrast"
            return "ratio-contrast"
    if t == "expectation":
        return _classify_qty_type(qty.expr)
    if t == "func":
        fname = qty.name.upper()
        if fname == "CORR":
            return "association"
        if fname in ("STDDEV", "VARIANCE", "CI"):
            return "distribution"
        return "level"
    if t == "binary":
        return "ratio-contrast" if qty.op == "/" else "diff-contrast"
    if t == "attr":
        return "distribution"  # bare attribute, no aggregate = under-aggregated
    if t == "unit_series":
        return _classify_qty_type(qty.func_call)
    if t == "conditioned_expr":
        return _classify_qty_type(qty.expr)
    if t == "extract":
        return "level"
    return "level"


def _extract_uncertainty_info(qty) -> dict:
    """Scan a quantity subtree for uncertainty-related nodes."""
    has_extract = False
    has_stddev = False
    has_variance = False
    has_ci = False
    has_collapse = False

    def scan(node, depth=0):
        nonlocal has_extract, has_stddev, has_variance, has_ci, has_collapse
        if node is None or depth > 20:
            return
        t = getattr(node, "type", None)
        if t == "extract":
            has_extract = True
            return
        if t == "func":
            fname = node.name.upper()
            if fname == "STDDEV":
                has_stddev = True
            elif fname == "VARIANCE":
                has_variance = True
            elif fname == "CI":
                has_ci = True
            elif fname in ("AVG", "MEAN", "MEDIAN", "SUM", "COUNT"):
                has_collapse = True
            for a in node.args:
                scan(a, depth + 1)
        if t in ("binary", "contrast"):
            scan(getattr(node, "lhs", None), depth + 1)
            scan(getattr(node, "rhs", None), depth + 1)
        if t in ("expectation", "distribution"):
            scan(getattr(node, "expr", None), depth + 1)
        if t == "conditioned_expr":
            scan(getattr(node, "expr", None), depth + 1)
        if t == "unit_series":
            scan(getattr(node, "func_call", None), depth + 1)

    scan(qty)
    is_distribution = getattr(qty, "type", None) == "distribution"

    if has_extract:
        unc_type = "modeled"
    elif has_stddev or has_variance or has_ci:
        unc_type = "derived"
    elif is_distribution:
        unc_type = "underspecified"
    else:
        unc_type = "none"

    if unc_type == "none":
        unc_form = "NA"
    elif has_ci:
        unc_form = "interval"
    elif has_stddev or has_variance:
        unc_form = "variance"
    elif is_distribution:
        unc_form = "distribution"
    else:
        unc_form = "NA"

    if unc_type == "none":
        unc_prop = "NA"
    elif has_collapse and (has_stddev or has_variance or has_ci or has_extract):
        unc_prop = "collapsed"
    else:
        unc_prop = "captured"

    return {
        "qty.uncertainty.type": unc_type,
        "qty.uncertainty.form": unc_form,
        "qty.uncertainty.propagation": unc_prop,
    }


def _collect_models(qty) -> list:
    """Collect extract() nodes from a quantity subtree."""
    models: list[dict] = []

    def scan(node, depth=0):
        if node is None or depth > 20:
            return
        t = getattr(node, "type", None)
        if t == "extract":
            m = node.model
            if m:
                models.append({
                    "model": m.ident,
                    "characteristic": node.extract_type,
                    "predictors": [_node_to_str(p) for p in m.predictors],
                    "outcomes": [_node_to_str(o) for o in m.outcomes],
                    "assumptions": [],
                })
            return
        if t == "func":
            for a in node.args:
                scan(a, depth + 1)
        if t in ("binary", "contrast"):
            scan(getattr(node, "lhs", None), depth + 1)
            scan(getattr(node, "rhs", None), depth + 1)
        if t in ("expectation", "distribution"):
            scan(getattr(node, "expr", None), depth + 1)
        if t == "conditioned_expr":
            scan(getattr(node, "expr", None), depth + 1)
        if t == "unit_series":
            scan(getattr(node, "func_call", None), depth + 1)

    scan(qty)
    return models


def _classify_partition(across_partition, within_partition) -> str:
    if across_partition is None and within_partition is None:
        return "single"
    if within_partition is not None:
        return "stratified"
    t = getattr(across_partition, "type", None)
    if t == "pairs_partition":
        return "pairwise"
    if t in ("each_partition", "partition"):
        return "omnibus"
    if t == "cross_partition":
        return "stratified"
    return "omnibus"


def _predicate_to_conditions(pred, conditions: list, role: str = "filter") -> None:
    if pred is None:
        return
    if getattr(pred, "type", None) != "predicate":
        return
    kind = pred.kind
    attr_str = _node_to_str(pred.attr) if hasattr(pred.attr, "type") else str(pred.attr)
    if kind == "comparison":
        val = pred.value
        val_str = _node_to_str(val) if hasattr(val, "type") else str(val)
        conditions.append({
            "attr": attr_str,
            "role": role,
            "values": f"{pred.comparator} {val_str}",
            "ordered": False,
        })
    elif kind == "set":
        val_str = _node_to_str(pred.value) or "{}"
        conditions.append({
            "attr": attr_str,
            "role": role,
            "values": val_str,
            "ordered": False,
        })
    elif kind == "range":
        val = pred.value
        if hasattr(val, "value") and isinstance(val.value, tuple):
            lo, hi = val.value
        else:
            lo = hi = ""
        conditions.append({
            "attr": attr_str,
            "role": role,
            "values": f"BETWEEN {lo} AND {hi}",
            "ordered": False,
        })
    elif kind in ("conjunction", "disjunction"):
        _predicate_to_conditions(pred.lhs, conditions, role)
        _predicate_to_conditions(pred.rhs, conditions, role)
    elif kind == "negation":
        _predicate_to_conditions(pred.lhs, conditions, role)


def _partition_to_conditions(partition, conditions: list, role: str = "partition-key") -> None:
    if partition is None:
        return
    t = getattr(partition, "type", None)
    if t == "partition":
        conditions.append({"attr": partition.attr, "role": role, "values": "each", "ordered": False})
        if partition.pred:
            _predicate_to_conditions(partition.pred, conditions, "filter")
    elif t == "each_partition":
        attr = partition.grouping_key.attr if partition.grouping_key else ""
        conditions.append({"attr": attr, "role": role, "values": "each", "ordered": False})
        if partition.pred:
            _predicate_to_conditions(partition.pred, conditions, "filter")
    elif t == "pairs_partition":
        attr = partition.grouping_key.attr if partition.grouping_key else ""
        conditions.append({"attr": attr, "role": "contrast-arm", "values": "pairs", "ordered": False})
        if partition.pred:
            _predicate_to_conditions(partition.pred, conditions, "filter")
    elif t == "cross_partition":
        _partition_to_conditions(partition.lhs, conditions, role)
        _partition_to_conditions(partition.rhs, conditions, "stratification-key")


def _collect_conditions_from_qty(qty, conditions: list, depth: int = 0) -> None:
    if qty is None or depth > 20:
        return
    t = getattr(qty, "type", None)
    if t == "conditioned_expr":
        _predicate_to_conditions(qty.predicate, conditions, "filter")
        _collect_conditions_from_qty(qty.expr, conditions, depth + 1)
    elif t in ("expectation", "distribution"):
        _collect_conditions_from_qty(qty.expr, conditions, depth + 1)
    elif t == "contrast":
        _collect_conditions_from_qty(qty.lhs, conditions, depth + 1)
        _collect_conditions_from_qty(qty.rhs, conditions, depth + 1)
    elif t == "func":
        for a in qty.args:
            _collect_conditions_from_qty(a, conditions, depth + 1)
    elif t == "binary":
        _collect_conditions_from_qty(qty.lhs, conditions, depth + 1)
        _collect_conditions_from_qty(qty.rhs, conditions, depth + 1)
    elif t == "unit_series":
        for gk in (qty.grouping or []):
            is_temporal = gk.func in ("WEEK", "MONTH", "DAY_OF_WEEK") if gk.func else False
            conditions.append({
                "attr": gk.attr,
                "role": "unit-change",
                "values": "each",
                "ordered": is_temporal,
            })


# ── Source location helpers ───────────────────────────────────────────────────

def _find_ir_locations(raw_ir: str, fields: dict) -> dict:
    """Return character-offset spans for each SI field found in the raw IR string."""
    if not raw_ir:
        return {}
    locations: dict[str, list[dict]] = {}

    def _search(field_id: str, needle: str) -> None:
        if not needle or needle in ("NA", "ᚦ"):
            return
        start = 0
        while True:
            pos = raw_ir.find(needle, start)
            if pos == -1:
                break
            locations.setdefault(field_id, []).append(
                {"start": pos, "end": pos + len(needle), "text": needle}
            )
            start = pos + 1

    _search("comparator", fields.get("comparator") or "")
    _search("qty.root", fields.get("qty.root") or "")
    _search("ref.value", fields.get("ref.value") or "")

    partition = fields.get("event.partition")
    if partition:
        for kw in ("ACROSS", "EACH", "PAIRS"):
            _search("event.partition", kw)

    seen_attrs: set[str] = set()
    for cond in (fields.get("conditions") or []):
        attr = cond.get("attr", "") if isinstance(cond, dict) else ""
        if attr and attr not in seen_attrs:
            seen_attrs.add(attr)
            _search("conditions", attr)

    unc_type = fields.get("qty.uncertainty.type")
    if unc_type and unc_type not in ("none", "NA"):
        for kw in ("NORMAL", "BETA", "GAMMA", "POISSON", "BINOMIAL", "RV(", "UNCERTAINTY(", "~"):
            _search("qty.uncertainty.type", kw)

    for kw in ("EXTRACT(", "PREDICTORS"):
        _search("qty.model", kw)
    for m in (fields.get("qty.model") or []):
        if isinstance(m, dict):
            mc = m.get("model_class") or m.get("model") or ""
            if mc:
                _search("qty.model", mc)

    return locations


# ── SI bundle extractors ──────────────────────────────────────────────────────

def _extract_ir_si_bundle(parse_result: Optional[ParseResult], raw_ir: str = "") -> SIBundle:
    """Extract all SI field values directly from the parsed IR AST."""
    fields: dict[str, Any] = {}
    warnings: list[dict] = []

    if parse_result is None:
        warnings.append({"field_id": "all", "representation": "ir",
                         "message": "IR parse did not produce a result"})
        return SIBundle(representation="ir", fields=fields, warnings=warnings)

    if parse_result.is_partial:
        warnings.append({"field_id": "all", "representation": "ir",
                         "message": f"Partial parse — errors: {parse_result.errors}"})

    # Unwrap BoundHypothesis
    h = parse_result.hypothesis
    hyp = h.body if getattr(h, "type", None) == "bound_hypothesis" else h

    event = getattr(hyp, "event", None)
    if event is None or getattr(event, "type", None) == "error":
        warnings.append({"field_id": "all", "representation": "ir",
                         "message": "Event node missing or errored"})
        return SIBundle(representation="ir", fields=fields, warnings=warnings)

    qty = getattr(event, "quantity", None)
    ref = getattr(event, "referent", None)

    # 1. comparator
    fields["comparator"] = getattr(event, "comparator", None)

    # 2. ref.type
    ref_t = getattr(ref, "type", None)
    if ref_t == "unspecified":
        fields["ref.type"] = "absent"
    elif ref_t in ("func", "binary", "conditioned_expr", "expectation", "contrast"):
        fields["ref.type"] = "computed"
    elif ref_t in ("const", "set_referent", "partition_var"):
        fields["ref.type"] = "threshold"
    else:
        fields["ref.type"] = "threshold"  # default

    # 3. ref.value
    if ref_t == "unspecified":
        fields["ref.value"] = None
    else:
        fields["ref.value"] = _node_to_str(ref)

    # 4. qty.type
    fields["qty.type"] = _classify_qty_type(qty)

    # 5. qty.root
    fields["qty.root"] = _qty_root_str(qty)

    # 6–8. Uncertainty
    fields.update(_extract_uncertainty_info(qty))

    # 9. qty.model
    fields["qty.model"] = _collect_models(qty)

    # 10. event.partition
    fields["event.partition"] = _classify_partition(
        getattr(hyp, "across_partition", None),
        getattr(hyp, "within_partition", None),
    )

    # 11. conditions — from quantity WHERE clauses + partitions
    conditions: list[dict] = []
    _collect_conditions_from_qty(qty, conditions)
    _partition_to_conditions(getattr(hyp, "across_partition", None), conditions, "partition-key")
    _partition_to_conditions(getattr(hyp, "within_partition", None), conditions, "stratification-key")
    fields["conditions"] = conditions

    return SIBundle(
        representation="ir", fields=fields, warnings=warnings,
        source_locations=_find_ir_locations(raw_ir, fields),
    )


def _extract_vis_si_bundle(spec: dict, code: str) -> SIBundle:
    """Extract all SI fields from a Vega-Lite spec + Python code."""
    fields: dict[str, Any] = {}
    warnings: list[dict] = []

    ref_val = extract_ref_value(spec)
    fields["ref.value"] = ref_val

    # qty.type, qty.uncertainty.form, event.partition: deferred to Stage 3
    fields["qty.type"] = None
    fields["qty.uncertainty.form"] = None

    qty_root_fields = extract_qty_root_fields(spec, code=code)
    if not qty_root_fields:
        qty_root_fields = extract_qty_root_from_code(code)
    fields["qty.root"] = " ".join(qty_root_fields) if qty_root_fields else None

    partition = detect_event_partition_from_code(code)
    fields["event.partition"] = partition

    conditions = extract_conditions_from_spec(spec)
    if not conditions:
        conditions = extract_conditions_from_code(code)
    fields["conditions"] = conditions

    models = extract_model_from_code(code)
    fields["qty.model"] = models if models else []

    # Fields not extractable from VIS alone
    fields.setdefault("comparator", None)
    fields.setdefault("ref.type", None)
    fields.setdefault("qty.uncertainty.type", None)
    fields.setdefault("qty.uncertainty.propagation", None)

    return SIBundle(
        representation="vis", fields=fields, warnings=warnings,
        source_locations=find_vis_source_locations(code, fields),
    )


async def run_ir(
    hypothesis_id: str,
    hypothesis_text: str,
    data_summary: dict,
    df: Optional[pd.DataFrame] = None,
    usage_records: Optional[list] = None,
) -> IRResult:
    """Run the full IR pipeline for one hypothesis."""
    log(f"[IR:{hypothesis_id}] Starting grammar-guided pipeline\n")

    # ── Stage 1: NL → IR (with parse-failure retry) ───────────────────────────
    parse_result: Optional[ParseResult] = None
    try:
        ir_text, parse_result = await _generate_ir_with_retry(
            hypothesis_text, data_summary, usage_records
        )
        log(f"[IR:{hypothesis_id}] IR generated ({len(ir_text)} chars)"
            + (" — partial parse after retries" if parse_result.is_partial else "") + "\n")
    except Exception as exc:
        log(f"[IR:{hypothesis_id}] IR generation failed: {exc}\n")
        return IRResult(
            hypothesis_id=hypothesis_id,
            ir_text="",
            ir_ast=None,
            vega_lite_spec={},
            python_code="",
            nl_bundle=SIBundle(representation="nl", fields={}, warnings=[]),
            ir_bundle=SIBundle(representation="ir", fields={}, warnings=[]),
            vis_bundle=SIBundle(representation="vis", fields={}, warnings=[]),
            error=f"IR generation failed: {exc}",
        )

    # ── Stage 2: IR → AST (parse_result already computed in Stage 1) ──────────
    ir_ast_dict: Optional[dict] = None
    try:
        ir_ast_dict = parse_result_to_dict(parse_result)
        if parse_result.is_partial:
            ir_ast_dict["_partial"] = True
            ir_ast_dict["_parse_errors"] = [
                {
                    "boundary": e.boundary,
                    "message": e.message,
                    "text": e.text,
                    "start": e.start,
                    "end": e.end,
                }
                for e in parse_result.errors
            ]
    except Exception as exc:
        log(f"[IR:{hypothesis_id}] IR AST dict conversion warning: {exc}\n")

    # ── Stage 3: IR → VIS ─────────────────────────────────────────────────────
    try:
        artifact_result = await generate_artifact_ir(ir_text, data_summary, df, usage_records)
        python_code = artifact_result.python_code
        vega_lite_spec = artifact_result.parsed_vega_lite_spec
        log(f"[IR:{hypothesis_id}] Visualization generated\n")
    except Exception as exc:
        log(f"[IR:{hypothesis_id}] VIS generation failed: {exc}\n")
        return IRResult(
            hypothesis_id=hypothesis_id,
            ir_text=ir_text,
            ir_ast=ir_ast_dict,
            vega_lite_spec={},
            python_code="",
            nl_bundle=SIBundle(representation="nl", fields={}, warnings=[]),
            ir_bundle=_extract_ir_si_bundle(parse_result, ir_text),
            vis_bundle=SIBundle(representation="vis", fields={}, warnings=[]),
            error=f"VIS generation failed: {exc}",
        )

    # ── Stages 4–5: Extract IR + VIS SI bundles ───────────────────────────────
    ir_bundle = _extract_ir_si_bundle(parse_result, ir_text)
    vis_bundle = _extract_vis_si_bundle(vega_lite_spec, python_code)

    log(f"[IR:{hypothesis_id}] SI extraction complete\n")
    return IRResult(
        hypothesis_id=hypothesis_id,
        ir_text=ir_text,
        ir_ast=ir_ast_dict,
        vega_lite_spec=vega_lite_spec,
        python_code=python_code,
        nl_bundle=SIBundle(representation="nl", fields={}, warnings=[]),
        ir_bundle=ir_bundle,
        vis_bundle=vis_bundle,
    )
