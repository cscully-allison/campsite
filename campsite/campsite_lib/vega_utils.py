"""Vega-Lite specification traversal and inspection utilities.

Pure, stateless functions for walking composed vega-lite specs and
extracting structural information used by the artifact extractors
in si_checkers.py.
"""

import re
from typing import Optional


# ---------------------------------------------------------------------------
# Core traversal
# ---------------------------------------------------------------------------


def walk_units(spec: dict) -> list[dict]:
    """Flatten a composed vega-lite spec into terminal unit specs.

    A unit spec is one that has a ``mark`` key. Composition operators
    (layer, hconcat, vconcat, concat) are recursed.  Faceted specs
    (``facet`` key with a ``spec`` sub-key) are also walked.
    """
    units: list[dict] = []

    if "mark" in spec:
        units.append(spec)

    for key in ("layer", "hconcat", "vconcat", "concat"):
        for child in spec.get(key, []):
            if isinstance(child, dict):
                units.extend(walk_units(child))

    facet_spec = spec.get("spec")
    if isinstance(facet_spec, dict) and "facet" in spec:
        units.extend(walk_units(facet_spec))

    return units


def get_mark_type(unit: dict) -> Optional[str]:
    """Extract the mark type string from a unit spec.

    Handles shorthand (``"mark": "point"``) and object form
    (``"mark": {"type": "point", ...}``).
    """
    mark = unit.get("mark")
    if isinstance(mark, str):
        return mark
    if isinstance(mark, dict):
        return mark.get("type")
    return None


def extract_all_marks(spec: dict) -> list[str]:
    """Extract all mark type strings from a possibly-composed spec."""
    marks: list[str] = []
    for unit in walk_units(spec):
        mt = get_mark_type(unit)
        if mt is not None:
            marks.append(mt)
    return marks


# ---------------------------------------------------------------------------
# Encoding inspection
# ---------------------------------------------------------------------------


def get_encodings(unit: dict) -> dict:
    """Get the encoding dict from a unit spec."""
    return unit.get("encoding", {}) or {}


def get_encoding_type(encoding_def: dict) -> Optional[str]:
    """Get the type (quantitative/nominal/ordinal/temporal) from an encoding definition."""
    if isinstance(encoding_def, dict):
        return encoding_def.get("type")
    return None


def get_encoding_field(encoding_def: dict) -> Optional[str]:
    """Get the field name from an encoding channel definition."""
    if isinstance(encoding_def, dict):
        return encoding_def.get("field")
    return None


def get_encoding_aggregate(encoding_def: dict) -> Optional[str]:
    """Get the aggregate function from an encoding channel definition."""
    if isinstance(encoding_def, dict):
        return encoding_def.get("aggregate")
    return None


# ---------------------------------------------------------------------------
# Transform collection
# ---------------------------------------------------------------------------


def get_transforms(spec: dict) -> list[dict]:
    """Collect all transforms from the entire composition tree."""
    transforms: list[dict] = []

    for t in spec.get("transform", []):
        if isinstance(t, dict):
            transforms.append(t)

    for key in ("layer", "hconcat", "vconcat", "concat"):
        for child in spec.get(key, []):
            if isinstance(child, dict):
                transforms.extend(get_transforms(child))

    facet_spec = spec.get("spec")
    if isinstance(facet_spec, dict) and "facet" in spec:
        transforms.extend(get_transforms(facet_spec))

    return transforms


def get_filter_transforms(spec: dict) -> list[dict]:
    """Get only filter transforms from the composition tree."""
    return [t for t in get_transforms(spec) if "filter" in t]


def get_calculate_transforms(spec: dict) -> list[dict]:
    """Get only calculate transforms from the composition tree."""
    return [t for t in get_transforms(spec) if "calculate" in t]


def get_aggregate_groupby_fields(spec: dict) -> list[str]:
    """Extract groupby field names from aggregate transforms."""
    fields: list[str] = []
    for t in get_transforms(spec):
        if "aggregate" in t:
            for field_name in t.get("groupby", []):
                if isinstance(field_name, str):
                    fields.append(field_name)
    return fields


# ---------------------------------------------------------------------------
# Transform alias resolution
# ---------------------------------------------------------------------------

_DATUM_REF_RE = re.compile(r"\bdatum\.([A-Za-z_][A-Za-z0-9_]*)\b")


def _collect_transform_aliases(transforms: list, alias_map: dict) -> None:
    """Populate alias_map from a flat list of Vega-Lite transform dicts.

    Handles calculate, aggregate, and lookup transforms.  For lookup
    transforms, nested from.data.transform entries are processed before
    the outer alias assignments so that aggregate expressions take
    precedence over self-referential field names.
    """
    for t in transforms:
        if not isinstance(t, dict):
            continue
        if "calculate" in t and "as" in t:
            alias_map[t["as"]] = t["calculate"]
        if "aggregate" in t:
            for agg_def in t.get("aggregate", []):
                if not isinstance(agg_def, dict):
                    continue
                alias = agg_def.get("as")
                op = agg_def.get("op", "")
                field = agg_def.get("field", "")
                if alias and op and field:
                    alias_map[alias] = f"{op.upper()}({field})"
        if "lookup" in t and "from" in t:
            from_spec = t["from"]
            # Recurse into from.data.transform first so nested aggregates
            # (e.g. the second operand in a pairwise lookup) populate the
            # map before we add the outer alias assignments.
            if isinstance(from_spec, dict):
                from_data = from_spec.get("data", {})
                if isinstance(from_data, dict):
                    nested = from_data.get("transform", [])
                    if nested:
                        _collect_transform_aliases(nested, alias_map)
            as_list = t.get("as", [])
            if isinstance(as_list, str):
                as_list = [as_list]
            from_fields = (
                from_spec.get("fields", []) if isinstance(from_spec, dict) else []
            )
            from_key = from_spec.get("key") if isinstance(from_spec, dict) else None
            for i, alias in enumerate(as_list):
                if not isinstance(alias, str) or alias in alias_map:
                    continue
                if i < len(from_fields) and from_fields[i] != alias:
                    alias_map[alias] = from_fields[i]
                elif from_key and from_key != alias:
                    alias_map[alias] = from_key


def build_transform_alias_map(spec: dict) -> dict[str, str]:
    """Build a field alias map from all Vega-Lite transforms in the spec.

    Maps computed alias names to their source expressions so that field
    names introduced by calculate, aggregate, and lookup transforms can be
    traced back to their original column expressions.
    """
    alias_map: dict[str, str] = {}
    _collect_transform_aliases(spec.get("transform", []), alias_map)
    for key in ("layer", "hconcat", "vconcat", "concat"):
        for child in spec.get(key, []):
            if isinstance(child, dict):
                alias_map.update(build_transform_alias_map(child))
    facet_spec = spec.get("spec")
    if isinstance(facet_spec, dict) and "facet" in spec:
        alias_map.update(build_transform_alias_map(facet_spec))
    return alias_map


def resolve_field_to_roots(
    field: str,
    alias_map: dict[str, str],
    _visited: frozenset = frozenset(),
) -> list[str]:
    """Recursively resolve a field name to its root source expressions.

    Traces through calculate/aggregate/lookup aliases until reaching
    raw column names or complete aggregate expressions such as
    MEDIAN(QUEUED_WAIT_SECONDS).  Returns a deduplicated list preserving
    first-seen order.
    """
    if field in _visited or field not in alias_map:
        return [field]
    expr = alias_map[field]
    new_visited = _visited | {field}
    datum_refs = _DATUM_REF_RE.findall(expr)
    if not datum_refs:
        return [expr]
    roots: list[str] = []
    seen: set[str] = set()
    for ref in datum_refs:
        for r in resolve_field_to_roots(ref, alias_map, new_visited):
            if r not in seen:
                roots.append(r)
                seen.add(r)
    return roots


# ---------------------------------------------------------------------------
# Grouping and faceting
# ---------------------------------------------------------------------------


def get_facet_fields(spec: dict) -> list[str]:
    """Extract row/column/facet field names from the spec."""
    fields: list[str] = []

    for unit in walk_units(spec):
        enc = get_encodings(unit)
        for channel in ("row", "column"):
            ch_def = enc.get(channel)
            if isinstance(ch_def, dict):
                field_name = ch_def.get("field")
                if field_name:
                    fields.append(field_name)

    # Explicit facet at top level
    facet = spec.get("facet")
    if isinstance(facet, dict):
        field_name = facet.get("field")
        if field_name:
            fields.append(field_name)
        for sub in ("row", "column"):
            sub_def = facet.get(sub)
            if isinstance(sub_def, dict) and sub_def.get("field"):
                fields.append(sub_def["field"])

    return fields


def has_grouping(spec: dict) -> bool:
    """Check if any unit spec has a nominal/ordinal grouping encoding.

    Grouping channels: color, row, column mapped to nominal or ordinal data.
    """
    for unit in walk_units(spec):
        enc = get_encodings(unit)
        for channel in ("color", "row", "column"):
            ch_def = enc.get(channel)
            if isinstance(ch_def, dict):
                if ch_def.get("type") in ("nominal", "ordinal"):
                    return True
    return False


def get_color_grouping_fields(spec: dict) -> list[str]:
    """Get field names from color encodings with nominal/ordinal type."""
    fields: list[str] = []
    for unit in walk_units(spec):
        enc = get_encodings(unit)
        color_def = enc.get("color")
        if isinstance(color_def, dict):
            if color_def.get("type") in ("nominal", "ordinal"):
                field_name = color_def.get("field")
                if field_name:
                    fields.append(field_name)
    return fields


# ---------------------------------------------------------------------------
# Semantic detection (higher-level, reused across checkers)
# ---------------------------------------------------------------------------


def _is_uncertainty_band(unit: dict) -> bool:
    """Check if a unit is an uncertainty band (area/rule with y+y2)."""
    mark = get_mark_type(unit)
    if mark not in ("area", "rule"):
        return False
    enc = get_encodings(unit)
    return "y" in enc and "y2" in enc



def has_uncertainty_encoding(spec: dict) -> bool:
    """Check for y2/band-style uncertainty encodings.

    Detects area marks with y+y2 (confidence bands) and
    rule marks with y+y2 (error bars).
    """
    for unit in walk_units(spec):
        if _is_uncertainty_band(unit):
            return True
    return False


def has_division_calculate(spec: dict) -> bool:
    """Check for calculate transforms with division operations."""
    for t in get_calculate_transforms(spec):
        expr = t.get("calculate", "")
        if isinstance(expr, str) and "/" in expr:
            return True
    return False


def detect_partition_ordering(spec: dict) -> bool:
    """Check if the primary grouping dimension uses temporal or ordinal type.

    Returns True if the grouping axis is temporal or ordinal, False otherwise.
    """
    for unit in walk_units(spec):
        enc = get_encodings(unit)
        for channel in ("x", "color", "row", "column"):
            ch_def = enc.get(channel, {})
            if isinstance(ch_def, dict):
                ch_type = ch_def.get("type")
                if ch_type in ("temporal", "ordinal"):
                    return True
    return False


# ---------------------------------------------------------------------------
# New SI-field extraction functions (added for 11-field pipeline)
# ---------------------------------------------------------------------------


def extract_ref_value(spec: dict) -> Optional[str]:
    """Extract the referent value from a rule mark or text annotation.

    Looks for:
    - rule mark with a ``datum`` transform that includes a numeric value
    - text/rect mark with a ``datum`` or constant y encoding

    Returns the value as a string, or None if not found.
    """
    for unit in walk_units(spec):
        mark = get_mark_type(unit)
        enc = get_encodings(unit)

        if mark == "rule":
            # Check for y/y2 constant value
            for channel in ("y", "x"):
                ch = enc.get(channel, {})
                if isinstance(ch, dict):
                    # datum encoding: {"datum": 5}
                    datum = ch.get("datum")
                    if datum is not None:
                        return str(datum)
                    # value encoding shorthand in calculate transforms
        if mark == "text":
            for channel in ("y", "x"):
                ch = enc.get(channel, {})
                if isinstance(ch, dict):
                    datum = ch.get("datum")
                    if datum is not None:
                        return str(datum)

    # Check calculate transforms for reference values
    for t in get_calculate_transforms(spec):
        expr = t.get("calculate", "")
        as_field = t.get("as", "")
        if isinstance(expr, str) and "reference" in as_field.lower():
            return expr.strip()

    return None



_QUANTITY_CHANNELS = ("y", "x", "color", "size", "theta", "radius", "angle")
_CATEGORICAL_TYPES = frozenset(("N", "O", "T", "nominal", "ordinal", "temporal"))


def extract_qty_root_fields(spec: dict, code: Optional[str] = None) -> list[str]:
    """Extract primary field name(s) encoding the measured quantity.

    Scans quantitative encoding channels across all mark types, skipping
    channels whose type is nominal, ordinal, or temporal (partition
    dimensions).  Computed alias names (from calculate/aggregate/lookup
    transforms) are resolved back to their source column expressions.

    When ``code`` is provided, Python-level column assignments are used as
    a fallback for aliases not resolved via Vega-Lite transforms alone
    (e.g. pandas-derived columns passed directly to the chart).
    """
    alias_map = build_transform_alias_map(spec)
    if code:
        from .code_analysis import build_code_alias_map
        code_map = build_code_alias_map(code)
        alias_map = {**code_map, **alias_map}

    fields: list[str] = []
    seen: set[str] = set()
    for unit in walk_units(spec):
        mark = get_mark_type(unit)
        if mark in ("rule", "text", None):
            continue
        enc = get_encodings(unit)
        for channel in _QUANTITY_CHANNELS:
            ch = enc.get(channel, {})
            if not isinstance(ch, dict):
                continue
            if ch.get("type") in _CATEGORICAL_TYPES:
                continue
            f = get_encoding_field(ch)
            if not f:
                continue
            agg = get_encoding_aggregate(ch)
            roots = resolve_field_to_roots(f, alias_map)
            for root in roots:
                display = f"{agg.upper()}({root})" if agg and "(" not in root else root
                if display not in seen:
                    fields.append(display)
                    seen.add(display)
    return fields



def extract_conditions_from_spec(spec: dict) -> list[dict]:
    """Extract structured condition records from a vega-lite spec.

    Each record: {attr, role, values, ordered}.
    """
    conditions: list[dict] = []
    seen: set[str] = set()

    # filter transforms → filter role
    for ft in get_filter_transforms(spec):
        fv = ft.get("filter")
        if isinstance(fv, dict):
            field_name = fv.get("field", "?")
            if field_name not in seen:
                conditions.append({
                    "attr": field_name,
                    "role": "filter",
                    "values": str(fv.get("equal", fv.get("gte", fv.get("range", "")))),
                    "ordered": False,
                })
                seen.add(field_name)
        elif isinstance(fv, str) and fv not in seen:
            conditions.append({"attr": fv, "role": "filter", "values": "", "ordered": False})
            seen.add(fv)

    # color grouping → partition-key
    for field_name in get_color_grouping_fields(spec):
        if field_name not in seen:
            ordered = detect_partition_ordering(spec)
            conditions.append({
                "attr": field_name,
                "role": "partition-key",
                "values": "each",
                "ordered": ordered,
            })
            seen.add(field_name)

    # facet fields → stratification-key
    for field_name in get_facet_fields(spec):
        if field_name not in seen:
            conditions.append({
                "attr": field_name,
                "role": "stratification-key",
                "values": "each",
                "ordered": False,
            })
            seen.add(field_name)

    # aggregate groupby (not already covered)
    for field_name in get_aggregate_groupby_fields(spec):
        if field_name not in seen:
            conditions.append({
                "attr": field_name,
                "role": "partition-key",
                "values": "each",
                "ordered": False,
            })
            seen.add(field_name)

    return conditions
