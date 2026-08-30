"""Python AST-based extraction from generated visualization code.

Provides pure functions that analyze the Python source code produced by
the artifact generator to extract model specifications, uncertainty
operations, and quantity provenance chains.
"""

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Optional


# ── Model extraction ──────────────────────────────────────────────────────────

_STATSMODELS_CLASSES = frozenset([
    "OLS", "WLS", "GLS", "GLSAR", "RLM", "GLM",
    "MixedLM", "GEE", "MNLogit", "Logit", "Probit",
    "ARIMA", "SARIMAX", "VAR", "BayesGaussianMixture",
])

_SKLEARN_CLASSES = frozenset([
    "LinearRegression", "LogisticRegression", "Ridge", "Lasso", "ElasticNet",
    "RandomForestClassifier", "RandomForestRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "SVC", "SVR", "KNeighborsClassifier", "KNeighborsRegressor",
    "DecisionTreeClassifier", "DecisionTreeRegressor",
])

_ALL_MODEL_CLASSES = _STATSMODELS_CLASSES | _SKLEARN_CLASSES


def extract_model_from_code(code: str) -> list[dict]:
    """Scan Python source for model instantiation + fit calls.

    Returns a list of dicts with keys:
    - model_class: str (e.g. "OLS", "LinearRegression")
    - outcome: str or None (dependent variable)
    - predictors: list[str] (independent variables / features)
    - assumptions: list[str] (inferred from class name)
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    models: list[dict] = []
    # Map variable name → model class for subsequent .fit() calls
    assigned_models: dict[str, str] = {}

    for node in ast.walk(tree):
        # model = ClassName(...)
        if isinstance(node, ast.Assign):
            value = node.value
            if isinstance(value, ast.Call):
                cls_name = _get_call_name(value)
                if cls_name in _ALL_MODEL_CLASSES:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            assigned_models[target.id] = cls_name

        # model.fit(...) or ClassName(...).fit(...)
        if isinstance(node, ast.Call):
            fit_cls, outcome, predictors = _extract_fit_call(node, assigned_models)
            if fit_cls:
                assumptions = _infer_assumptions(fit_cls)
                models.append({
                    "model_class": fit_cls,
                    "outcome": outcome,
                    "predictors": predictors,
                    "assumptions": assumptions,
                })

    return models


def _get_call_name(node: ast.Call) -> str:
    """Extract the callable name from a Call node."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _extract_fit_call(
    node: ast.Call, assigned_models: dict[str, str]
) -> tuple[Optional[str], Optional[str], list[str]]:
    """Extract model class, outcome, and predictors from a .fit() call.

    Returns (model_class, outcome, predictors) or (None, None, []) if
    this is not a recognized fit call.
    """
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr != "fit":
        return None, None, []

    # Identify model class
    caller = func.value
    model_cls = None
    if isinstance(caller, ast.Name):
        model_cls = assigned_models.get(caller.id)
    elif isinstance(caller, ast.Call):
        candidate = _get_call_name(caller)
        if candidate in _ALL_MODEL_CLASSES:
            model_cls = candidate
    if not model_cls:
        return None, None, []

    # Extract args — first positional arg is often y (outcome)
    args = node.args
    keywords = {kw.arg: kw.value for kw in node.keywords}

    outcome = None
    predictors: list[str] = []

    if "y" in keywords:
        outcome = _ast_name_or_str(keywords["y"])
    elif "endog" in keywords:
        outcome = _ast_name_or_str(keywords["endog"])
    elif args:
        outcome = _ast_name_or_str(args[0])

    if "X" in keywords:
        predictors = _ast_list_names(keywords["X"])
    elif "exog" in keywords:
        predictors = _ast_list_names(keywords["exog"])
    elif len(args) >= 2:
        predictors = _ast_list_names(args[1])

    return model_cls, outcome, predictors


def _ast_name_or_str(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Subscript):
        # df["col"] or df[col]
        slice_node = node.slice
        if isinstance(slice_node, ast.Constant):
            return str(slice_node.value)
        if isinstance(slice_node, ast.Name):
            return slice_node.id
    return None


def _ast_list_names(node: ast.expr) -> list[str]:
    """Extract a flat list of string names from an AST node."""
    if isinstance(node, ast.List):
        return [
            str(elt.value) if isinstance(elt, ast.Constant) else
            elt.id if isinstance(elt, ast.Name) else ""
            for elt in node.elts
        ]
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Constant):
        return [str(node.value)]
    return []


def _infer_assumptions(model_cls: str) -> list[str]:
    """Infer standard modeling assumptions from the model class name."""
    assumptions: list[str] = []
    if model_cls in ("OLS", "WLS", "GLS"):
        assumptions = ["linearity", "independence", "homoscedasticity", "normality"]
    elif model_cls in ("Logit", "Probit", "MNLogit"):
        assumptions = ["linearity in log-odds", "independence", "no multicollinearity"]
    elif model_cls == "GLM":
        assumptions = ["exponential family distribution", "independence"]
    elif model_cls in ("ARIMA", "SARIMAX"):
        assumptions = ["stationarity", "autoregression", "independence of residuals"]
    elif model_cls in ("LinearRegression", "Ridge", "Lasso", "ElasticNet"):
        assumptions = ["linearity", "independence"]
    elif model_cls in ("RandomForestClassifier", "RandomForestRegressor",
                       "GradientBoostingClassifier", "GradientBoostingRegressor"):
        assumptions = ["nonparametric", "feature independence not required"]
    elif model_cls in ("SVC", "SVR"):
        assumptions = ["kernel trick", "max-margin classification"]
    return assumptions


# ── Uncertainty detection ─────────────────────────────────────────────────────

_UNCERTAINTY_PATTERNS = frozenset([
    ".std()", ".var()", ".sem()", ".stderr",
    "bootstrap", "resample", "np.random",
    "posterior", "trace", "mcmc", "pymc", "stan",
    "scipy.stats.t.interval", "scipy.stats.norm.interval",
])


def detect_uncertainty_operations(code: str) -> list[str]:
    """Find uncertainty-related operations in Python source.

    Returns a list of descriptive operation strings found.
    """
    found: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return found

    for node in ast.walk(tree):
        # .std() / .var() / .sem() calls
        if isinstance(node, ast.Call):
            attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            if attr in ("std", "var", "sem", "stderr"):
                found.append(f"statistical-spread: .{attr}()")
            # bootstrap / resample
            if attr in ("resample", "bootstrap"):
                found.append(f"resampling: .{attr}()")
            # np.random.* or np.percentile
            name = _get_call_name(node)
            if name in ("percentile", "quantile"):
                found.append(f"quantile-based: {name}()")
            if isinstance(node.func, ast.Attribute):
                parent = _chain_name(node.func)
                if "random" in parent or "bootstrap" in parent:
                    found.append(f"sampling: {parent}")

        # String literals indicating MCMC / posterior
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lower = node.value.lower()
            for pat in ("mcmc", "pymc", "stan", "posterior", "arviz"):
                if pat in lower:
                    found.append(f"bayesian: {pat}")
                    break

    return list(dict.fromkeys(found))  # deduplicate, preserve order


def _chain_name(node: ast.Attribute) -> str:
    """Reconstruct dotted attribute chain: a.b.c → 'a.b.c'."""
    if isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    if isinstance(node.value, ast.Attribute):
        return f"{_chain_name(node.value)}.{node.attr}"
    return node.attr


# ── Quantity provenance ───────────────────────────────────────────────────────

def build_code_alias_map(code: str) -> dict[str, str]:
    """Extract variable and DataFrame column assignments from Python source.

    Returns the last assignment expression for each name, covering:
    - plain variables:       var = expr
    - DataFrame subscripts:  df["col"] = expr
    - attribute assignments:  df.col = expr

    This map feeds into VIS quantity alias resolution as a fallback for
    fields derived in Python/pandas before being passed to Altair.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}

    assignments: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AugAssign)):
            continue
        expr_str = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
        if not expr_str:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                assignments[target.id] = expr_str
            elif isinstance(target, ast.Subscript):
                slice_node = target.slice
                if isinstance(slice_node, ast.Constant) and isinstance(slice_node.value, str):
                    assignments[slice_node.value] = expr_str
            elif isinstance(target, ast.Attribute):
                assignments[target.attr] = expr_str

    # Extra pass: capture .agg(name=(src_col, fn)) named-aggregation columns.
    # e.g. df.groupby(...).agg(median_wait=("QUEUED_WAIT_SECONDS", "median"))
    # adds: assignments["median_wait"] = "MEDIAN(QUEUED_WAIT_SECONDS)"
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "agg"):
            continue
        for kw in node.keywords:
            if kw.arg is None:
                continue
            val = kw.value
            if (
                isinstance(val, ast.Tuple)
                and len(val.elts) == 2
                and isinstance(val.elts[0], ast.Constant)
                and isinstance(val.elts[1], ast.Constant)
                and isinstance(val.elts[0].value, str)
                and isinstance(val.elts[1].value, str)
            ):
                src_col = val.elts[0].value
                fn_name = val.elts[1].value
                assignments[kw.arg] = f"{fn_name.upper()}({src_col})"

    return assignments


def trace_quantity_provenance(code: str, field_name: str) -> list[str]:
    """Walk variable assignments backward from a field used in Altair encoding.

    Returns a list of operation strings describing how ``field_name`` was
    derived.  Empty list if the field cannot be traced.
    """
    assignments_multi: dict[str, list[str]] = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    line = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                    assignments_multi.setdefault(target.id, []).append(line)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                line = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                assignments_multi.setdefault(node.target.id, []).append(line)

    chain: list[str] = []
    _trace_recursive(field_name, assignments_multi, chain, visited=set())
    return chain


def _trace_recursive(
    name: str, assignments: dict[str, list[str]], chain: list[str], visited: set[str]
) -> None:
    if name in visited:
        return
    visited.add(name)
    for expr in assignments.get(name, []):
        chain.append(expr)
        # Recursively trace any referenced names in the expression
        try:
            sub = ast.parse(expr, mode="eval")
            for node in ast.walk(sub):
                if isinstance(node, ast.Name) and node.id != name:
                    _trace_recursive(node.id, assignments, chain, visited)
        except SyntaxError:
            pass


def detect_collapsing_aggregates(code: str, provenance_chain: list[str]) -> list[str]:
    """Identify collapsing aggregate operations in a provenance chain.

    Returns a list of aggregate function names found.
    """
    _AGGS = frozenset(["mean", "median", "sum", "count", "min", "max", "avg"])
    found: list[str] = []
    for expr in provenance_chain:
        lower = expr.lower()
        for agg in _AGGS:
            if f".{agg}(" in lower or f" {agg}(" in lower or f"{agg}(" in lower:
                found.append(agg)
    return list(dict.fromkeys(found))


def log_provenance(hypothesis_id: str, field_name: str, chain: list[str]) -> dict:
    """Format provenance data as a structured record for disk output."""
    return {
        "hypothesis_id": hypothesis_id,
        "field": field_name,
        "provenance_chain": chain,
        "length": len(chain),
    }


# ── Altair chart encoding analysis ────────────────────────────────────────────

_SHORTHAND_WITH_AGG_RE = re.compile(r"^(\w+)\(([^)]+)\)(?::([NQOT]))?$")
_SHORTHAND_NO_AGG_RE = re.compile(r"^([^:()\[\]\n]+?)(?::([NQOT]))?$")
_SUBSCRIPT_COL_RE = re.compile(r'\[[\'"]([\w ]+)[\'"]\]')
_ISIN_RE = re.compile(r'\[[\'"]([\w ]+)[\'"]\]\.isin\(\[(.+?)\]\)')
_ISIN_VAR_RE = re.compile(r'\[[\'"]([\w ]+)[\'"]\]\.isin\((\w+)\)')
_STRUCTURAL_CHANNELS = frozenset([
    "column", "row", "facet", "detail", "order", "tooltip", "text", "shape",
])


def _parse_altair_shorthand(s: str) -> Optional[dict]:
    """Parse Altair encoding shorthand into {field, aggregate, type_code}.

    Handles 'agg(field):T' and 'field:T' forms.
    """
    s = s.strip()
    m = _SHORTHAND_WITH_AGG_RE.match(s)
    if m:
        return {"field": m.group(2).strip(), "aggregate": m.group(1).lower(), "type_code": m.group(3)}
    m = _SHORTHAND_NO_AGG_RE.match(s)
    if m:
        return {"field": m.group(1).strip(), "aggregate": None, "type_code": m.group(2)}
    return None


def _find_method_in_chain(node: ast.expr, method_name: str) -> Optional[ast.Call]:
    """Find a .method_name() call by walking down the receiver chain."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == method_name:
        return node
    if isinstance(func, ast.Name) and func.id == method_name:
        return node
    if isinstance(func, ast.Attribute):
        return _find_method_in_chain(func.value, method_name)
    return None


def _parse_encoding_value(node: ast.expr) -> Optional[dict]:
    """Parse an encoding channel value (shorthand string or alt.X/Y/... call)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _parse_altair_shorthand(node.value)
    if isinstance(node, ast.Call):
        # Positional shorthand arg: alt.Y("field:Q")
        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            return _parse_altair_shorthand(node.args[0].value)
        # Keyword args: alt.Y(field="col", aggregate="median", type="Q")
        field = None
        aggregate = None
        type_code = None
        for kw in node.keywords:
            if kw.arg == "field" and isinstance(kw.value, ast.Constant):
                field = kw.value.value
            elif kw.arg == "aggregate" and isinstance(kw.value, ast.Constant):
                aggregate = kw.value.value
            elif kw.arg == "type" and isinstance(kw.value, ast.Constant) and kw.value.value:
                type_code = kw.value.value[0].upper()
            elif kw.arg == "shorthand" and isinstance(kw.value, ast.Constant):
                return _parse_altair_shorthand(kw.value.value)
        if field:
            return {"field": field, "aggregate": aggregate, "type_code": type_code}
    return None


def _build_assignment_map(tree: ast.Module) -> dict[str, ast.expr]:
    """Build {var_name: last_rhs} for every simple variable assignment in the tree."""
    result: dict[str, ast.expr] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = node.value
    return result


def _extract_encoding_from_rhs(rhs: ast.expr) -> tuple[Optional[str], dict[str, dict]]:
    """Extract (data_var, encoding_fields) from a single chart method-chain RHS.

    Returns empty dict if no .encode() call is found in the chain.
    """
    encode_call = _find_method_in_chain(rhs, "encode")
    if encode_call is None:
        return None, {}

    encoding_fields: dict[str, dict] = {}

    # Positional args: alt.X(...), alt.Y(...) → channel name from class name
    for arg in encode_call.args:
        if isinstance(arg, ast.Call):
            func = arg.func
            cls_name = (
                func.attr.lower() if isinstance(func, ast.Attribute) else
                func.id.lower() if isinstance(func, ast.Name) else ""
            )
            if cls_name:
                info = _parse_encoding_value(arg)
                if info:
                    encoding_fields[cls_name] = info

    # Keyword args: x="field:Q", color=alt.Color(...)
    for kw in encode_call.keywords:
        if kw.arg is None:
            continue
        info = _parse_encoding_value(kw.value)
        if info:
            encoding_fields[kw.arg] = info

    # Extract data_var from alt.Chart(data_var) in the chain
    chart_call = _find_method_in_chain(rhs, "Chart")
    data_var = None
    if chart_call and chart_call.args and isinstance(chart_call.args[0], ast.Name):
        data_var = chart_call.args[0].id

    return data_var, encoding_fields


def _collect_referenced_vars(
    node: ast.expr,
    all_assignments: dict[str, ast.expr],
    visited: Optional[set[str]] = None,
) -> set[str]:
    """Transitively collect all variable names referenced from node.

    Follows variable definitions in all_assignments (e.g. chart1 → bar + error_bars
    → bar is also collected). Stops at variables not in all_assignments (df, np, alt, etc.).
    """
    if visited is None:
        visited = set()
    result: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id not in visited:
            result.add(n.id)
            visited.add(n.id)
            defn = all_assignments.get(n.id)
            if defn is not None:
                result |= _collect_referenced_vars(defn, all_assignments, visited)
    return result


def _extract_chart_encoding_info(code: str) -> dict:
    """Find the chart= assignment and extract data variable(s) + per-channel encoding info.

    Handles two cases:

    Case A — simple chart:
        ``chart = alt.Chart(df).mark_bar().encode(x=..., y=...)``
        → reads encoding directly from the ``chart`` assignment.

    Case B — composed chart:
        ``chart = alt.hconcat(chart1, chart2).properties(...)``
        where sub-charts like ``bar``, ``heatmap`` have their own ``.encode()`` calls.
        → collects sub-chart variables transitively referenced from ``chart``,
          merges their encoding fields (first-seen channel wins) and data variables.

    Returns::
        {
          "data_var":  "ci_df",             # first data variable (backward compat)
          "data_vars": ["ci_df", "pairs_df"],  # all distinct data vars across sub-charts
          "encoding_fields": {              # merged encoding channels (first-seen wins)
              "y": {"field": "median_wait", "aggregate": None, "type_code": "Q"},
              "x": {"field": "QUEUE_NAME",  "aggregate": None, "type_code": "N"},
          }
        }
    """
    _empty = {"data_var": None, "data_vars": [], "encoding_fields": {}}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return _empty

    all_assignments = _build_assignment_map(tree)
    chart_rhs = all_assignments.get("chart")
    if chart_rhs is None:
        return _empty

    # Case A: chart= has .encode() directly
    data_var, enc_fields = _extract_encoding_from_rhs(chart_rhs)
    if enc_fields:
        dvs = [data_var] if data_var else []
        return {"data_var": data_var, "data_vars": dvs, "encoding_fields": enc_fields}

    # Case B: chart= is a composition — find sub-charts with .encode()
    encode_vars: dict[str, ast.expr] = {}
    for var_name, rhs in all_assignments.items():
        _, fields = _extract_encoding_from_rhs(rhs)
        if fields:
            encode_vars[var_name] = rhs

    referenced = _collect_referenced_vars(chart_rhs, all_assignments)
    combined_encoding: dict[str, dict] = {}
    data_vars: list[str] = []

    for var_name, rhs in encode_vars.items():
        if var_name not in referenced:
            continue
        dv, fields = _extract_encoding_from_rhs(rhs)
        if dv and dv not in data_vars:
            data_vars.append(dv)
        for ch, fi in fields.items():
            if ch not in combined_encoding:  # first-seen channel wins
                combined_encoding[ch] = fi

    if not combined_encoding:
        return _empty

    return {
        "data_var": data_vars[0] if data_vars else None,
        "data_vars": data_vars,
        "encoding_fields": combined_encoding,
    }


def _find_source_col_in_chain(
    chain: list[str], hint_field: Optional[str] = None
) -> Optional[str]:
    """Find a DataFrame column name referenced in a provenance chain.

    If hint_field is given, return it if found as a subscript; otherwise
    return the first subscript column found (excluding .isin() filter contexts
    which identify grouping/filter columns, not the quantity being measured).
    """
    if hint_field:
        for expr in chain:
            if f'["{hint_field}"]' in expr or f"['{hint_field}']" in expr:
                return hint_field
    for expr in reversed(chain):
        if ".isin(" in expr:
            continue  # subscripts here are filter keys, not quantity columns
        m = _SUBSCRIPT_COL_RE.search(expr)
        if m:
            return m.group(1)
    return None


def extract_qty_root_from_code(code: str) -> list[str]:
    """Extract quantity root(s) by directed backward trace from the chart's encoding.

    Entry point: the chart= variable assignment. Resolves each encoding channel's
    field back to a source column + aggregation function via provenance tracing.
    Only includes channels that carry a measurable quantity (not nominal/ordinal
    grouping variables unless they have an explicit aggregate).

    Returns de-duplicated list of 'AGGFN(column)' or 'column' strings.
    """
    info = _extract_chart_encoding_info(code)
    encoding_fields = info.get("encoding_fields", {})
    data_vars = info.get("data_vars") or ([info["data_var"]] if info.get("data_var") else [])
    alias_map = build_code_alias_map(code)

    roots: list[str] = []
    seen: set[str] = set()

    for channel, field_info in encoding_fields.items():
        if channel in _STRUCTURAL_CHANNELS or field_info is None:
            continue

        field = field_info.get("field") or ""
        aggregate = field_info.get("aggregate")
        type_code = field_info.get("type_code")

        if not field:
            continue

        # Skip explicitly nominal/ordinal channels with no aggregate
        if type_code in ("N", "O") and not aggregate:
            continue

        if aggregate:
            result = f"{aggregate.upper()}({field})"
        else:
            chain = trace_quantity_provenance(code, field)
            aggs = detect_collapsing_aggregates(code, chain)
            src_col = _find_source_col_in_chain(chain)

            if not aggs:
                # Field may be a column name on a pre-aggregated DataFrame;
                # try each data source variable to find the agg that produced it.
                for dv in data_vars:
                    dv_chain = trace_quantity_provenance(code, dv)
                    dv_aggs = detect_collapsing_aggregates(code, dv_chain)
                    if dv_aggs:
                        aggs = dv_aggs
                        if not src_col:
                            src_col = (
                                _find_source_col_in_chain(dv_chain, hint_field=field) or field
                            )
                        break

            if not aggs and type_code != "Q":
                # Cannot confirm this channel carries a quantity — skip
                continue

            result = f"{aggs[0].upper()}({src_col or field})" if aggs else (src_col or field)

        if not result:
            continue

        # If result is a derived column name, resolve via alias map.
        # Handles .agg(name=(src_col, fn)) → "name" becomes "AGGFN(src_col)".
        resolved = alias_map.get(result, result)

        if resolved not in seen:
            roots.append(resolved)
            seen.add(resolved)

    return roots


def extract_conditions_from_code(code: str) -> list[dict]:
    """Extract filter conditions by directed backward trace from the chart's data source.

    Entry point: the variable passed to alt.Chart(). Follows variable assignments
    backward looking for .isin() filter patterns.

    Returns list of condition dicts with keys: attr, role, values, ordered.
    """
    info = _extract_chart_encoding_info(code)
    data_vars = info.get("data_vars") or ([info["data_var"]] if info.get("data_var") else [])

    if not data_vars:
        return []

    conditions: list[dict] = []
    seen: set[str] = set()

    for data_var in data_vars:
        chain = trace_quantity_provenance(code, data_var)
        for expr in chain:
            # Pattern 1: col.isin(["a", "b", ...]) — literal list
            for m in _ISIN_RE.finditer(expr):
                col = m.group(1)
                vals_raw = m.group(2)
                vals = [v.strip().strip("'\"") for v in vals_raw.split(",") if v.strip()]
                _add_isin_condition(conditions, seen, col, vals)

            # Pattern 2: col.isin(varname) — look up the variable's list definition
            for m in _ISIN_VAR_RE.finditer(expr):
                col = m.group(1)
                var_name = m.group(2)
                var_chain = trace_quantity_provenance(code, var_name)
                for var_expr in var_chain:
                    vals = _parse_str_list_literal(var_expr)
                    if vals:
                        _add_isin_condition(conditions, seen, col, vals)
                        break

    return conditions


def _add_isin_condition(
    conditions: list[dict], seen: set[str], col: str, vals: list[str]
) -> None:
    if not vals:
        return
    key = f"{col}:{','.join(sorted(vals))}"
    if key not in seen:
        conditions.append({
            "attr": col,
            "role": "filter",
            "values": "{" + ", ".join(sorted(vals)) + "}",
            "ordered": False,
        })
        seen.add(key)


def _parse_str_list_literal(expr: str) -> list[str]:
    """Extract string values from a list-literal expression string."""
    try:
        node = ast.parse(expr.strip(), mode="eval")
        if isinstance(node.body, ast.List):
            return [
                elt.value for elt in node.body.elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            ]
    except Exception:
        pass
    return []


def detect_event_partition_from_code(code: str) -> Optional[str]:
    """Detect comparison structure from the generated code.

    Entry point: the chart= variable assignment. Returns 'omnibus' if a
    groupby or multi-facet encoding is found; 'single' otherwise.
    """
    info = _extract_chart_encoding_info(code)
    data_vars = info.get("data_vars") or ([info["data_var"]] if info.get("data_var") else [])
    encoding_fields = info.get("encoding_fields", {})

    if any(ch in encoding_fields for ch in ("column", "row", "facet")):
        return "omnibus"

    # Multiple distinct data sources → separate sub-charts → omnibus comparison
    if len(data_vars) > 1:
        return "omnibus"

    # Categorical x + aggregated y → grouped comparison (inline Altair aggregation)
    x_info = encoding_fields.get("x")
    y_info = encoding_fields.get("y")
    if (
        x_info and x_info.get("type_code") in ("N", "O")
        and y_info and y_info.get("aggregate")
    ):
        return "omnibus"

    if not data_vars:
        return None

    for dv in data_vars:
        chain = trace_quantity_provenance(code, dv)
        for expr in chain:
            if ".groupby(" in expr:
                return "omnibus"

    return "single"


# ── Scoped provenance backtracer ──────────────────────────────────────────────


@dataclass
class TransformStack:
    """One unique transformation path from a root column to a derived chart field."""
    derived_field: str
    channel: str
    transforms: list[str] = field(default_factory=list)
    full_expr: str = ""


@dataclass
class RootProvenance:
    """All divergent transform stacks that share the same root column."""
    root_col: str
    stacks: list[TransformStack] = field(default_factory=list)


@dataclass
class ModelDerivedColumn:
    """A chart column that derives from a fitted statistical model's output.

    Produced by extract_all_provenance when a chart encoding can be traced
    back through model.get_prediction().summary_frame() (or similar) to a
    fitted model whose inputs are known root data attributes.
    """
    derived_field: str          # e.g. "ci_lower"
    channel: str                # e.g. "y"
    model_var: str              # e.g. "model"
    model_class: str            # e.g. "OLS"
    all_root_inputs: list[str]  # e.g. ["NODES_REQUESTED", "RUNTIME_SECONDS"]
    output_source: str          # e.g. "mean_ci_lower" (column in the model output df)


_DIRECT_AGG_METHODS = frozenset([
    "median", "mean", "sum", "std", "var", "count",
    "min", "max", "first", "last", "nunique", "sem", "skew", "prod",
])

_CHAIN_PASSTHROUGH = frozenset([
    "reset_index", "copy", "dropna", "sort_values",
    "head", "tail", "squeeze", "fillna", "astype",
])


def _parse_groupby_chain(rhs: ast.expr) -> Optional[dict]:
    """Parse a direct groupby + single-method aggregation chain.

    Matches patterns like:
        df.groupby("G")["C"].median().reset_index()
        df.groupby(["G1","G2"])["C"].sum().reset_index().rename(columns={"C": "new"})

    Returns dict with keys: src_var, groupby_keys, src_col, agg_func, rename_map.
    Returns None if the chain doesn't match.
    """
    rename_map: dict[str, str] = {}
    node = rhs

    # Strip outer passthrough / rename methods, collect any rename mappings
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        method = node.func.attr
        if method in _CHAIN_PASSTHROUGH:
            node = node.func.value
        elif method == "rename":
            for kw in node.keywords:
                if kw.arg == "columns" and isinstance(kw.value, ast.Dict):
                    for k, v in zip(kw.value.keys, kw.value.values):
                        if isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
                            rename_map[str(k.value)] = str(v.value)
            node = node.func.value
        else:
            break

    # Must be a direct aggregation method call
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    agg_func = node.func.attr
    if agg_func not in _DIRECT_AGG_METHODS:
        return None
    node = node.func.value  # move into receiver

    # Strip any additional passthrough between groupby and the agg method
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in _CHAIN_PASSTHROUGH:
            node = node.func.value
        else:
            break

    # Optional column subscript: groupby_result["COL"]
    src_col: Optional[str] = None
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
            src_col = sl.value
        node = node.value  # move into groupby call

    # Must now be .groupby(...)
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    if node.func.attr != "groupby":
        return None

    groupby_keys: list[str] = []
    if node.args:
        first_arg = node.args[0]
        if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
            groupby_keys = [first_arg.value]
        elif isinstance(first_arg, ast.List):
            for elt in first_arg.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    groupby_keys.append(elt.value)

    src_var: Optional[str] = None
    if isinstance(node.func.value, ast.Name):
        src_var = node.func.value.id

    return {
        "src_var": src_var,
        "groupby_keys": groupby_keys,
        "src_col": src_col,
        "agg_func": agg_func,
        "rename_map": rename_map,
    }


def _parse_direct_rename(rhs: ast.expr) -> Optional[dict]:
    """Parse a standalone rename assignment: df2 = df.rename(columns={...}).

    Strips passthrough methods between the base var and .rename().
    Returns {src_var, rename_map} or None. Returns None if a .groupby()
    call appears in the chain (Phase 3 handles those).
    """
    node = rhs

    # Walk inward through passthrough methods to find .rename()
    rename_node: Optional[ast.Call] = None
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        method = node.func.attr
        if method == "rename":
            rename_node = node
            break
        if method in _CHAIN_PASSTHROUGH:
            node = node.func.value
        else:
            return None  # unrecognized method before rename — bail

    if rename_node is None:
        return None

    # Reject if .groupby() appears anywhere in the chain (Phase 3 territory)
    chain_node = rename_node.func.value
    while isinstance(chain_node, ast.Call) and isinstance(chain_node.func, ast.Attribute):
        if chain_node.func.attr == "groupby":
            return None
        chain_node = chain_node.func.value

    rename_map: dict[str, str] = {}
    for kw in rename_node.keywords:
        if kw.arg == "columns" and isinstance(kw.value, ast.Dict):
            for k, v in zip(kw.value.keys, kw.value.values):
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
                    rename_map[str(k.value)] = str(v.value)

    if not rename_map:
        return None

    # Extract source var (the base of the rename chain)
    src_var: Optional[str] = None
    inner = rename_node.func.value
    while isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
        inner = inner.func.value
    if isinstance(inner, ast.Name):
        src_var = inner.id

    return {"src_var": src_var, "rename_map": rename_map}


def _find_subscript_col_in_expr(expr_ast: ast.expr, data_var: str) -> Optional[str]:
    """Return the first data_var["col"] column name referenced in expr_ast."""
    for node in ast.walk(expr_ast):
        if (isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == data_var):
            s = node.slice
            if isinstance(s, ast.Constant) and isinstance(s.value, str):
                return s.value
    return None


def _replace_df_subscript(expr_str: str, data_var: str, col_name: str) -> str:
    """Replace data_var["col_name"] or data_var['col_name'] with _ in expr_str."""
    pattern = (
        rf'\b{re.escape(data_var)}'
        rf'\[(?:"{re.escape(col_name)}"|\'(?:{re.escape(col_name)})\')\]'
    )
    return re.sub(pattern, "_", expr_str)


def _find_agg_source_col(agg_call: ast.Call) -> Optional[str]:
    """Walk the receiver chain of an .agg() call to find the subscripted source column.

    For df.groupby(key)["COL"].agg(...), returns "COL".
    """
    func = agg_call.func
    if not isinstance(func, ast.Attribute):
        return None
    node = func.value
    while True:
        if isinstance(node, ast.Subscript):
            s = node.slice
            if isinstance(s, ast.Constant) and isinstance(s.value, str):
                return s.value
            break
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            node = node.func.value
        else:
            break
    return None


def _parse_agg_keyword(val: ast.expr, src_col: Optional[str]) -> Optional[dict]:
    """Parse a single .agg() keyword value into a scoped alias entry.

    Returns dict with keys: raw_expr, src_col, transform.
    transform uses _ as a placeholder for the input.
    """
    if isinstance(val, ast.Constant) and isinstance(val.value, str):
        fn = val.value.upper()
        if src_col:
            return {"raw_expr": f"{fn}({src_col})", "src_col": src_col, "transform": f"{fn}(_)"}
        return {"raw_expr": fn, "src_col": None, "transform": None}

    if isinstance(val, ast.Lambda):
        body_str = ast.unparse(val.body) if hasattr(ast, "unparse") else ""
        if not body_str:
            return None
        param = val.args.args[0].arg if val.args.args else None
        if param and src_col:
            raw_expr = re.sub(r"\b" + re.escape(param) + r"\b", src_col, body_str)
            transform = re.sub(r"\b" + re.escape(param) + r"\b", "_", body_str)
            return {"raw_expr": raw_expr, "src_col": src_col, "transform": transform}
        return {"raw_expr": body_str, "src_col": None, "transform": None}

    if (isinstance(val, ast.Tuple)
            and len(val.elts) == 2
            and isinstance(val.elts[0], ast.Constant)
            and isinstance(val.elts[1], ast.Constant)):
        tc = val.elts[0].value
        fn = val.elts[1].value.upper()
        return {"raw_expr": f"{fn}({tc})", "src_col": tc, "transform": f"{fn}(_)"}

    # Branch 4: (src_col_str, lambda_fn) — e.g. agg(y_q25=('col', lambda s: s.quantile(0.25)))
    if (isinstance(val, ast.Tuple)
            and len(val.elts) == 2
            and isinstance(val.elts[0], ast.Constant)
            and isinstance(val.elts[1], ast.Lambda)):
        tc = str(val.elts[0].value)
        lam = val.elts[1]
        body_str = ast.unparse(lam.body) if hasattr(ast, "unparse") else ""
        if not body_str:
            return None
        param = lam.args.args[0].arg if lam.args.args else None
        if param:
            transform = re.sub(r"\b" + re.escape(param) + r"\b", "_", body_str)
            raw_expr = re.sub(r"\b" + re.escape(param) + r"\b", tc, body_str)
            return {"raw_expr": raw_expr, "src_col": tc, "transform": transform}
        return {"raw_expr": body_str, "src_col": tc, "transform": None}

    return None


def build_scoped_alias_map(code: str) -> dict:
    """Build a scoped alias map keyed by (data_var, col_name).

    Each entry is a dict with:
      raw_expr  — full expression string with the source column inlined
      src_col   — the intermediate or root column (if determinable)
      transform — raw_expr with src_col replaced by _ (the transform template)

    Handles these patterns in order of precedence:
    1. df["col"] = expr                     subscript assignment
    2. var = ...agg(col="fn")              .agg() keyword (string/lambda/named-tuple)
       var = ...agg({"col": "fn"})         .agg() dict-positional form
    3. var = df.groupby("G")["C"].METHOD() direct aggregation method chain
       (with optional .rename(columns={...}) inline)
    4. df2 = df.rename(columns={...})       standalone rename (transparent hop)
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}

    result: dict[tuple, dict] = {}

    # ── Phases 1 & 2 ──────────────────────────────────────────────────────────
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        rhs_str = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
        if not rhs_str:
            continue

        for target in node.targets:
            # Phase 1: df["col"] = expr
            if (isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)):
                data_var = target.value.id
                sl = target.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    col_name = sl.value
                    src_col = _find_subscript_col_in_expr(node.value, data_var)
                    transform = (
                        _replace_df_subscript(rhs_str, data_var, src_col)
                        if src_col else None
                    )
                    result[(data_var, col_name)] = {
                        "raw_expr": rhs_str,
                        "src_col": src_col,
                        "transform": transform,
                    }

            # Phase 2: var = ...agg(...)
            if isinstance(target, ast.Name):
                df_var = target.id
                agg_call = _find_method_in_chain(node.value, "agg")
                if not agg_call:
                    continue
                src_col = _find_agg_source_col(agg_call)

                # keyword forms: agg(col=lambda...) / agg(col="median") / agg(col=("C","fn"))
                for kw in agg_call.keywords:
                    if kw.arg is None:
                        continue
                    entry = _parse_agg_keyword(kw.value, src_col)
                    if entry:
                        result[(df_var, kw.arg)] = entry

                # dict-positional form: agg({"col": "median"})
                if agg_call.args and isinstance(agg_call.args[0], ast.Dict):
                    d = agg_call.args[0]
                    for k, v in zip(d.keys, d.values):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            col_name = k.value
                            entry = _parse_agg_keyword(v, col_name)
                            if entry:
                                result[(df_var, col_name)] = entry

    # ── Phase 3: direct groupby + method chain ────────────────────────────────
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            result_var = target.id
            chain_info = _parse_groupby_chain(node.value)
            if chain_info is None:
                continue
            src_col = chain_info["src_col"]
            agg_func = chain_info["agg_func"]
            rename_map = chain_info["rename_map"]
            groupby_keys = chain_info["groupby_keys"]

            if src_col:
                out_col = rename_map.get(src_col, src_col)
                result[(result_var, out_col)] = {
                    "raw_expr": f"{agg_func.upper()}({src_col})",
                    "src_col": src_col,
                    "transform": f"{agg_func.upper()}(_)",
                }

            for key in groupby_keys:
                out_key = rename_map.get(key, key)
                if (result_var, out_key) not in result:
                    result[(result_var, out_key)] = {
                        "raw_expr": key,
                        "src_col": key,
                        "transform": None,
                    }

    # ── Phase 4: standalone rename ────────────────────────────────────────────
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            result_var = target.id
            rename_info = _parse_direct_rename(node.value)
            if rename_info is None:
                continue
            for old_col, new_col in rename_info["rename_map"].items():
                if (result_var, new_col) not in result:
                    result[(result_var, new_col)] = {
                        "raw_expr": old_col,
                        "src_col": old_col,
                        "transform": None,
                    }

    # ── Phase 5: pd.DataFrame({"col": df2["col2"].values, ...}) ───────────────
    # Handles DataFrame construction from dict with subscript column sources.
    # Stores _src_var as internal metadata so model-output chain detection
    # in extract_all_provenance can find the source variable.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        rhs = node.value
        if not isinstance(rhs, ast.Call):
            continue
        if _get_call_name(rhs) != "DataFrame":
            continue
        # Accept positional dict arg or data= keyword
        dict_node: Optional[ast.Dict] = None
        if rhs.args and isinstance(rhs.args[0], ast.Dict):
            dict_node = rhs.args[0]
        else:
            for kw in rhs.keywords:
                if kw.arg == "data" and isinstance(kw.value, ast.Dict):
                    dict_node = kw.value
                    break
        if dict_node is None:
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            result_var = target.id
            for k, v in zip(dict_node.keys, dict_node.values):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                    continue
                col_name = k.value
                # Find the first df['src_col'] subscript anywhere in the value expr
                src_subscript: Optional[tuple[str, str]] = None
                for n in ast.walk(v):
                    if (isinstance(n, ast.Subscript)
                            and isinstance(n.value, ast.Name)
                            and isinstance(n.slice, ast.Constant)
                            and isinstance(n.slice.value, str)):
                        src_subscript = (n.value.id, n.slice.value)
                        break
                if src_subscript is None:
                    continue
                src_var, src_col = src_subscript
                key = (result_var, col_name)
                if key not in result:
                    result[key] = {
                        "raw_expr": f"{src_var}['{src_col}']",
                        "src_col": src_col,
                        "transform": None,
                        "_src_var": src_var,
                    }

    return result


def _compose_full_expr(root_col: str, transforms: list[str]) -> str:
    """Apply transforms bottom-up (innermost first) to produce the full composed expression."""
    current = root_col
    for t in transforms:
        current = t.replace("_", current, 1)
    return current


def trace_field_provenance(
    code: str, field_name: str, data_var: str, channel: str = ""
) -> tuple[TransformStack, str]:
    """Trace an encoding field backward to its root column through the scoped alias map.

    Returns (TransformStack, root_col). root_col defaults to field_name when no
    trace is found. The TransformStack.transforms list is ordered innermost-first.
    """
    scoped = build_scoped_alias_map(code)
    transform_stack: list[str] = []
    current = field_name
    visited: set = set()

    while True:
        key = (data_var, current)
        if key in visited:
            break
        if key not in scoped:
            # Global fallback: find this column under any data_var.
            # Only applies when exactly one unvisited candidate exists.
            candidates = [
                (k, v) for k, v in scoped.items()
                if k[1] == current and k not in visited
            ]
            if len(candidates) != 1:
                break
            key, entry = candidates[0]
            data_var = key[0]
        else:
            entry = scoped[key]
        visited.add(key)
        if entry.get("transform"):
            transform_stack.append(entry["transform"])
        next_col = entry.get("src_col")
        if not next_col or next_col == current:
            current = next_col or current
            break
        current = next_col

    root_col = current
    transforms = list(reversed(transform_stack))
    full_expr = _compose_full_expr(root_col, transforms)

    return (
        TransformStack(
            derived_field=field_name,
            channel=channel,
            transforms=transforms,
            full_expr=full_expr,
        ),
        root_col,
    )


# ── Statistical model provenance ──────────────────────────────────────────────

_SCIPY_STATS_FUNCS = frozenset([
    "kruskal", "mannwhitneyu", "ttest_ind", "ttest_rel", "ttest_1samp",
    "wilcoxon", "ks_2samp", "kstest", "normaltest", "shapiro",
    "pearsonr", "spearmanr", "kendalltau", "chi2_contingency",
    "f_oneway", "friedmanchisquare",
])


def _get_stat_func_name(call: ast.Call) -> Optional[str]:
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in _SCIPY_STATS_FUNCS:
        return func.attr
    return None


def _extract_groupby_predictors(tree: ast.Module) -> list[str]:
    """Collect groupby keys and subscripted column names from groupby chains."""
    predictors: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if name not in seen:
            predictors.append(name)
            seen.add(name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "groupby"):
            continue
        # Collect groupby key(s)
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                _add(arg.value)
            elif isinstance(arg, ast.List):
                for elt in arg.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        _add(elt.value)

    # Collect column subscripted after groupby: df.groupby(key)["COL"]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        if not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if isinstance(call.func, ast.Attribute) and call.func.attr == "groupby":
            s = node.slice
            if isinstance(s, ast.Constant) and isinstance(s.value, str):
                _add(s.value)

    return predictors


def _extract_call_arg_columns(call_node: ast.Call) -> list[str]:
    """Extract DataFrame column subscripts from the direct args of a call.

    For stats.spearmanr(df['col1'], df['col2']), returns ['col1', 'col2'].
    Starred (*unpacked) arguments are skipped — their column names can only
    be recovered by following the variable reference, which requires a separate
    pass (see groupby fallback in extract_statistical_model_provenance).
    """
    cols: list[str] = []
    seen: set[str] = set()

    def _collect(node: ast.expr) -> None:
        for n in ast.walk(node):
            if (isinstance(n, ast.Subscript)
                    and isinstance(n.slice, ast.Constant)
                    and isinstance(n.slice.value, str)):
                col = n.slice.value
                if col not in seen:
                    cols.append(col)
                    seen.add(col)

    for arg in call_node.args:
        if not isinstance(arg, ast.Starred):
            _collect(arg)
    for kw in call_node.keywords:
        _collect(kw.value)

    return cols


def _trace_predictor_to_root(col: str, scoped: dict) -> str:
    """Trace a predictor column name to its root using global cross-df fallback.

    Mirrors the global-fallback logic in trace_field_provenance but without a
    starting data_var — useful for predictors where we don't know which
    DataFrame they came from.
    """
    current = col
    visited: set = set()
    while True:
        candidates = [
            (k, v) for k, v in scoped.items()
            if k[1] == current and k not in visited
        ]
        if len(candidates) != 1:
            break
        key, entry = candidates[0]
        visited.add(key)
        src = entry.get("src_col")
        if not src or src == current:
            break
        current = src
    return current


def extract_statistical_model_provenance(code: str) -> list[dict]:
    """Find scipy.stats test calls and return structured provenance records.

    Each record: {model, predictors, outputs}.
    outputs maps result variable names to themselves for all result variables
    that are referenced (loaded) anywhere in the code — indicating they
    propagate into the chart.

    Predictor columns are resolved to root dataset attributes by tracing
    through the scoped alias map (e.g. log1p_nodes → NODES_REQUESTED).
    Direct call arguments take priority over global groupby columns to avoid
    picking up unrelated groupby operations elsewhere in the code.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    # All names referenced as loads anywhere in the code
    loaded_names: set[str] = {
        n.id for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }

    scoped = build_scoped_alias_map(code)
    groupby_predictors = _extract_groupby_predictors(tree)
    models: list[dict] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        # Find a scipy.stats call in the RHS (may be wrapped by list() etc.)
        call_node: Optional[ast.Call] = None
        candidate = node.value
        while isinstance(candidate, ast.Call):
            if _get_stat_func_name(candidate):
                call_node = candidate
                break
            # Unwrap single-arg wrappers like list(...)
            if candidate.args and isinstance(candidate.args[0], ast.Call):
                candidate = candidate.args[0]
            else:
                break
        if not call_node:
            continue

        model_name = _get_stat_func_name(call_node)
        if not model_name:
            continue

        # Collect result variable names from assignment targets
        result_vars: dict[str, str] = {}
        for target in node.targets:
            if isinstance(target, ast.Name):
                result_vars[target.id] = target.id
            elif isinstance(target, ast.Tuple):
                for elt in target.elts:
                    if isinstance(elt, ast.Name):
                        result_vars[elt.id] = elt.id

        # Predictor resolution: direct call args take priority over global groupby.
        # Direct args cover calls like spearmanr(df['col1'], df['col2']).
        # Groupby fallback covers unpacked-arg calls like kruskal(*groups).
        direct_cols = _extract_call_arg_columns(call_node)
        raw_predictors = direct_cols if direct_cols else groupby_predictors

        # Trace each predictor to its root dataset column
        seen_roots: list[str] = []
        seen_root_set: set[str] = set()
        for col in raw_predictors:
            root = _trace_predictor_to_root(col, scoped)
            if root not in seen_root_set:
                seen_roots.append(root)
                seen_root_set.add(root)

        # Only keep outputs that are referenced (loaded) elsewhere
        used_outputs = {k: v for k, v in result_vars.items() if k in loaded_names}

        models.append({
            "model": model_name,
            "predictors": seen_roots,
            "outputs": used_outputs if used_outputs else result_vars,
        })

    return models


# ── Model-output provenance helpers ──────────────────────────────────────────

_MODEL_OUTPUT_METHODS = frozenset([
    "get_prediction", "predict", "summary_frame", "conf_int",
    "get_forecast", "forecast", "summary",
])


def _find_model_fit_vars(tree: ast.Module) -> dict[str, str]:
    """Find variables assigned the result of a model .fit() call.

    Handles:
    - model = sm.OLS(y, X).fit()      (inline: OLS class call then .fit())
    - clf = LogisticRegression().fit() (sklearn style)
    - fitted = model.fit()            (pre-assigned model object)

    Returns {var_name: model_class}.
    """
    # First pass: collect vars assigned to model class instances (not yet fit)
    pre_assigned: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            cls_name = _get_call_name(node.value)
            if cls_name in _ALL_MODEL_CLASSES:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        pre_assigned[target.id] = cls_name

    result: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for call in ast.walk(node.value):
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            if not isinstance(func, ast.Attribute) or func.attr != "fit":
                continue
            # Determine model class from receiver
            receiver = func.value
            model_cls: Optional[str] = None
            if isinstance(receiver, ast.Call):
                candidate = _get_call_name(receiver)
                if candidate in _ALL_MODEL_CLASSES:
                    model_cls = candidate
            elif isinstance(receiver, ast.Name):
                model_cls = pre_assigned.get(receiver.id)
            if not model_cls:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = model_cls
    return result


def _resolve_var_to_subscript_cols(tree: ast.Module, var_name: str) -> list[str]:
    """Collect df['col'] subscript column names from the assignment RHS of var_name.

    Used to resolve variable-name predictors like X = sm.add_constant(df['col']).
    Returns column names in order of first appearance.
    """
    cols: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not (isinstance(target, ast.Name) and target.id == var_name):
                continue
            for n in ast.walk(node.value):
                if (isinstance(n, ast.Subscript)
                        and isinstance(n.slice, ast.Constant)
                        and isinstance(n.slice.value, str)):
                    col = n.slice.value
                    if col not in seen:
                        cols.append(col)
                        seen.add(col)
    return cols


def _extract_model_inputs(
    tree: ast.Module,
    fit_vars: dict[str, str],
    scoped: dict,
) -> dict[str, dict]:
    """For each model fit variable, extract outcome and predictor columns.

    Resolves variable-name arguments (e.g. X) by scanning their definition.
    Traces all columns to root dataset attributes using the scoped alias map.

    Returns {model_var: {'model_class': str, 'all_root_inputs': list[str]}}.
    """
    result: dict[str, dict] = {}

    # Pre-collect pre-assigned model vars for chained fit() resolution
    pre_assigned: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            cls_name = _get_call_name(node.value)
            if cls_name in _ALL_MODEL_CLASSES:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        pre_assigned[target.id] = cls_name

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        # Find the .fit() call in this assignment
        fit_call: Optional[ast.Call] = None
        for call in ast.walk(node.value):
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            if not isinstance(func, ast.Attribute) or func.attr != "fit":
                continue
            receiver = func.value
            if isinstance(receiver, ast.Call):
                if _get_call_name(receiver) in _ALL_MODEL_CLASSES:
                    fit_call = call
                    break
            elif isinstance(receiver, ast.Name) and receiver.id in pre_assigned:
                fit_call = call
                break
        if not fit_call:
            continue

        # Check if this assignment target is a known fit var
        target_var: Optional[str] = None
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in fit_vars:
                target_var = target.id
                break
        if not target_var:
            continue

        model_cls = fit_vars[target_var]
        # Extract model constructor args — outcome (endog/y/first arg),
        # predictors (exog/X/second arg)
        model_call: Optional[ast.Call] = None
        func = fit_call.func
        if isinstance(func, ast.Attribute):
            receiver = func.value
            if isinstance(receiver, ast.Call):
                model_call = receiver

        raw_cols: list[str] = []
        if model_call:
            args = model_call.args
            keywords = {kw.arg: kw.value for kw in model_call.keywords}
            relevant_args: list[ast.expr] = []
            for kw_name in ("y", "endog", "X", "exog"):
                if kw_name in keywords:
                    relevant_args.append(keywords[kw_name])
            relevant_args.extend(args[:2])
            for arg in relevant_args:
                name = _ast_name_or_str(arg)
                if name is None:
                    continue
                # If it's a variable name (not a column string), resolve it
                if all(c.isidentifier() or c == "_" for c in name) and name[0].isalpha():
                    cols_from_var = _resolve_var_to_subscript_cols(tree, name)
                    if cols_from_var:
                        raw_cols.extend(cols_from_var)
                    else:
                        raw_cols.append(name)
                else:
                    raw_cols.append(name)

        # Trace each raw column to its root
        seen_roots: list[str] = []
        seen_root_set: set[str] = set()
        for col in raw_cols:
            root = _trace_predictor_to_root(col, scoped)
            if root not in seen_root_set:
                seen_roots.append(root)
                seen_root_set.add(root)

        result[target_var] = {
            "model_class": model_cls,
            "all_root_inputs": seen_roots,
        }

    return result


def _build_model_output_chain(
    tree: ast.Module,
    fit_vars: set[str],
) -> dict[str, str]:
    """Map variables holding model prediction/summary outputs to their source fit vars.

    Detects patterns like:
      pred_ci = model.get_prediction(...)   → {pred_ci: model}
      pred_df = pred_ci.summary_frame()    → {pred_df: model}  (transitive)

    Returns a flat map {derived_var: fit_var}.
    """
    # Direct (non-transitive) map var → source var
    direct: dict[str, str] = {}

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        rhs = node.value
        if not isinstance(rhs, ast.Call):
            continue
        func = rhs.func
        if not (isinstance(func, ast.Attribute) and func.attr in _MODEL_OUTPUT_METHODS):
            continue
        receiver = func.value
        if not isinstance(receiver, ast.Name):
            continue
        src = receiver.id
        if src in fit_vars or src in direct:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    direct[target.id] = src

    # Resolve transitively to the ultimate fit var
    resolved: dict[str, str] = {}
    for var in direct:
        current = direct[var]
        depth = 0
        while current not in fit_vars and current in direct and depth < 20:
            current = direct[current]
            depth += 1
        if current in fit_vars:
            resolved[var] = current

    return resolved


# ── Top-level entry point ─────────────────────────────────────────────────────


def _extract_all_encoding_fields(code: str) -> list[tuple]:
    """Return (data_var, channel, field_info) for every encoding in every sub-chart.

    Unlike _extract_chart_encoding_info, this does NOT deduplicate by channel.
    Multiple sub-charts may each encode 'y' differently (e.g. strip uses log_wait,
    iqr_bar uses log_q25) — all of those are returned.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    all_assignments = _build_assignment_map(tree)
    chart_rhs = all_assignments.get("chart")
    if chart_rhs is None:
        return []

    referenced = _collect_referenced_vars(chart_rhs, all_assignments)

    results: list[tuple] = []
    for var_name, rhs in all_assignments.items():
        if var_name not in referenced:
            continue
        data_var, fields = _extract_encoding_from_rhs(rhs)
        for channel, field_info in fields.items():
            if channel in _STRUCTURAL_CHANNELS or not field_info:
                continue
            results.append((data_var, channel, field_info))
    return results


def extract_all_provenance(code: str) -> dict:
    """Extract full quantity provenance from generated visualization code.

    Entry point for Stage 2 of the artifact SI pipeline. Returns:
        {
            "root_provenances": list[RootProvenance],
            "statistical_models": list[dict],
            "model_derived_columns": list[ModelDerivedColumn],
        }
    Each RootProvenance groups all divergent TransformStacks that share
    the same root column, so Stage 3 can inspect all operations applied
    to a given source column in one place.

    model_derived_columns holds fields whose values derive from a fitted
    statistical model's output (e.g. OLS prediction CIs). These are NOT
    included in root_provenances to avoid double-listing.
    """
    all_encodings = _extract_all_encoding_fields(code)

    # Build the scoped alias map once — shared by tracing and model detection
    scoped = build_scoped_alias_map(code)

    # Detect model fit variables and their output chains
    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = None

    fit_vars: dict[str, str] = _find_model_fit_vars(tree) if tree else {}
    output_chain: dict[str, str] = (
        _build_model_output_chain(tree, set(fit_vars)) if tree else {}
    )
    model_inputs: dict[str, dict] = (
        _extract_model_inputs(tree, fit_vars, scoped) if tree and fit_vars else {}
    )

    root_map: dict[str, list[TransformStack]] = {}
    seen_derived: set[str] = set()
    # field_name → (data_var, channel) for the first occurrence
    field_to_origin: dict[str, tuple[str, str]] = {}

    for data_var, channel, field_info in all_encodings:
        field_name = field_info.get("field", "")
        if not field_name or field_name in seen_derived:
            continue
        seen_derived.add(field_name)
        field_to_origin[field_name] = (data_var, channel)

        # Try the chart's own data_var first; fall back to the full code alias map
        candidates = [data_var] if data_var else []
        ts, root_col = trace_field_provenance(code, field_name, candidates[0] if candidates else "", channel=channel)
        if not ts.transforms and len(candidates) > 1:
            for dv in candidates[1:]:
                ts2, rc2 = trace_field_provenance(code, field_name, dv, channel=channel)
                if ts2.transforms:
                    ts, root_col = ts2, rc2
                    break

        root_map.setdefault(root_col, []).append(ts)

    # Detect model-derived columns and remove them from root_map
    model_derived: list[ModelDerivedColumn] = []
    model_derived_fields: set[str] = set()

    for field_name, (data_var, channel) in field_to_origin.items():
        # Case A: the encoding's data_var is directly a model output variable
        model_fit_var: Optional[str] = output_chain.get(data_var)
        output_source = field_name
        if model_fit_var is None:
            # Case B: the field was built via pd.DataFrame({...}) from a model output var
            entry = scoped.get((data_var, field_name), {})
            src_var = entry.get("_src_var")
            if src_var and src_var in output_chain:
                model_fit_var = output_chain[src_var]
                output_source = entry.get("src_col", field_name)

        if model_fit_var is None:
            continue

        info = model_inputs.get(model_fit_var, {})
        model_derived.append(ModelDerivedColumn(
            derived_field=field_name,
            channel=channel,
            model_var=model_fit_var,
            model_class=info.get("model_class", fit_vars.get(model_fit_var, "unknown")),
            all_root_inputs=info.get("all_root_inputs", []),
            output_source=output_source,
        ))
        model_derived_fields.add(field_name)

    # Build root_provenances, excluding model-derived fields from both the stacks
    # and any root_col that was itself a model-derived field name
    clean_root_map: dict[str, list[TransformStack]] = {}
    for rc, stacks in root_map.items():
        if rc in model_derived_fields:
            continue
        filtered_stacks = [s for s in stacks if s.derived_field not in model_derived_fields]
        if filtered_stacks:
            clean_root_map[rc] = filtered_stacks

    root_provenances = [
        RootProvenance(root_col=rc, stacks=stacks)
        for rc, stacks in clean_root_map.items()
    ]

    return {
        "root_provenances": root_provenances,
        "statistical_models": extract_statistical_model_provenance(code),
        "model_derived_columns": model_derived,
    }


# ── Line-number tracking for source_locations ─────────────────────────────────


def build_assignment_lineno_map(code: str) -> dict[str, list[int]]:
    """Map variable names to the line numbers of their assignments.

    Covers plain assignments, augmented assignments, and named-aggregation
    columns from .agg(col=(src, fn)) patterns. Multiple assignments to the
    same name accumulate all line numbers.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}

    result: dict[str, list[int]] = {}

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", None)
        if lineno is None:
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result.setdefault(target.id, []).append(lineno)
                elif (isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Name)):
                    sl = target.slice
                    if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                        result.setdefault(sl.value, []).append(lineno)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                result.setdefault(node.target.id, []).append(lineno)

    # Named-aggregation: var = ...agg(col=...) → col is defined at the
    # enclosing assignment's line (not the .agg() call line).
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        lineno = getattr(node, "lineno", None)
        if lineno is None:
            continue
        for subnode in ast.walk(node.value):
            if not (isinstance(subnode, ast.Call)
                    and isinstance(subnode.func, ast.Attribute)
                    and subnode.func.attr == "agg"):
                continue
            for kw in subnode.keywords:
                if kw.arg is not None:
                    result.setdefault(kw.arg, []).append(lineno)

    return result


def trace_field_lines(code: str, field_name: str) -> list[int]:
    """Collect all line numbers involved in computing field_name via backward trace.

    Uses the same recursive variable-assignment walk as trace_quantity_provenance
    but returns line numbers instead of expression strings. The result is a
    sorted, deduplicated list that may contain non-contiguous lines (e.g. the
    filter on line 3, groupby on line 8, agg on line 12, and Altair encoding
    line each contribute separately).

    Named-aggregation columns (e.g. agg(median_wait="median")) are handled by
    injecting a synthetic assignment that chains through the parent variable, so
    the backward trace continues through the groupby and filter steps.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    # Rebuild the assignments dict the same way trace_quantity_provenance does
    assignments_multi: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    expr_str = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                    assignments_multi.setdefault(target.id, []).append(expr_str)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                expr_str = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                assignments_multi.setdefault(node.target.id, []).append(expr_str)

    # Inject synthetic entries for named-aggregation columns so the backward
    # trace can continue from e.g. "median_wait" → parent "agg" variable → "filtered"
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for subnode in ast.walk(node.value):
            if not (isinstance(subnode, ast.Call)
                    and isinstance(subnode.func, ast.Attribute)
                    and subnode.func.attr == "agg"):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    parent_var = target.id
                    for kw in subnode.keywords:
                        if kw.arg is not None:
                            assignments_multi.setdefault(kw.arg, []).append(parent_var)

    # Run the backward trace; visited accumulates all variable names encountered
    visited: set[str] = set()
    _trace_recursive(field_name, assignments_multi, [], visited)

    # Map visited names to their line numbers
    lineno_map = build_assignment_lineno_map(code)
    lines: set[int] = set()
    for name in visited:
        for line in lineno_map.get(name, []):
            lines.add(line)
    return sorted(lines)


def trace_uncertainty_lines(code: str) -> list[int]:
    """Find line numbers of uncertainty-related operations in Python source.

    Mirrors detect_uncertainty_operations but returns line numbers instead of
    descriptive strings.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    lines: set[int] = set()
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", None)
        if lineno is None:
            continue
        if isinstance(node, ast.Call):
            attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            if attr in ("std", "var", "sem", "stderr", "resample", "bootstrap"):
                lines.add(lineno)
            if _get_call_name(node) in ("percentile", "quantile"):
                lines.add(lineno)
            if isinstance(node.func, ast.Attribute):
                parent = _chain_name(node.func)
                if "random" in parent or "bootstrap" in parent:
                    lines.add(lineno)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lower = node.value.lower()
            for pat in ("mcmc", "pymc", "stan", "posterior", "arviz"):
                if pat in lower:
                    lines.add(lineno)
                    break
    return sorted(lines)


def trace_model_lines(code: str) -> list[int]:
    """Find line numbers of model definitions, fit calls, and upstream data prep.

    Includes assignment lines for model instantiation, .fit() calls, and
    scipy.stats test calls. Then traces upstream data-preparation assignments
    for each model variable via trace_field_lines, capturing all non-contiguous
    lines involved in building the inputs.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    lines: set[int] = set()
    model_var_names: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        lineno = getattr(node, "lineno", None)
        if lineno is None:
            continue
        for subnode in ast.walk(node.value):
            if not isinstance(subnode, ast.Call):
                continue
            matched = False
            if _get_call_name(subnode) in _ALL_MODEL_CLASSES:
                matched = True
            elif (isinstance(subnode.func, ast.Attribute)
                    and subnode.func.attr == "fit"):
                matched = True
            elif _get_stat_func_name(subnode):
                matched = True
            if matched:
                lines.add(lineno)
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        model_var_names.append(target.id)
                break

    for var_name in set(model_var_names):
        for line in trace_field_lines(code, var_name):
            lines.add(line)

    return sorted(lines)


_COMPARATOR_OP_MAP: dict[str, tuple] = {
    "=": (ast.Eq,), "!=": (ast.NotEq,),
    ">": (ast.Gt,), "<": (ast.Lt,),
    ">=": (ast.GtE,), "<=": (ast.LtE,),
}


def find_vis_source_locations(python_code: str, fields: dict) -> dict:
    """Return line numbers (1-indexed) for each SI field found in the Python code.

    Consumes the extracted SI fields dict (as in SIBundle.fields) and returns
    a dict mapping field_id → sorted list of 1-indexed line numbers where that
    field's value can be traced in the generated visualization code.
    """
    if not python_code:
        return {}
    locations: dict[str, list[int]] = {}
    code_lines = python_code.split("\n")

    def _str_search(field_id: str, needle: str) -> None:
        for i, line in enumerate(code_lines, start=1):
            if needle in line and i not in locations.get(field_id, []):
                locations.setdefault(field_id, []).append(i)

    # qty.root — backward trace from derived field names
    qty_root_fields = extract_qty_root_from_code(python_code)
    all_qty_lines: list[int] = []
    for fname in qty_root_fields:
        for ln in trace_field_lines(python_code, fname):
            if ln not in all_qty_lines:
                all_qty_lines.append(ln)
    if all_qty_lines:
        locations["qty.root"] = sorted(all_qty_lines)

    # conditions — backward trace + string-search fallback for raw column names
    conditions = extract_conditions_from_code(python_code)
    all_cond_lines: list[int] = []
    seen_attrs: set[str] = set()
    for cond in conditions:
        attr = cond.get("attr", "") if isinstance(cond, dict) else ""
        if not attr or attr in seen_attrs:
            continue
        seen_attrs.add(attr)
        traced = trace_field_lines(python_code, attr)
        if traced:
            for ln in traced:
                if ln not in all_cond_lines:
                    all_cond_lines.append(ln)
        else:
            _str_search("conditions", f'"{attr}"')
            _str_search("conditions", f"'{attr}'")
    if all_cond_lines:
        for ln in all_cond_lines:
            if ln not in locations.get("conditions", []):
                locations.setdefault("conditions", []).append(ln)
        locations["conditions"] = sorted(set(locations.get("conditions", [])))

    # qty.model — model definition + fit calls + upstream data prep
    model_lines = trace_model_lines(python_code)
    if model_lines:
        locations["qty.model"] = model_lines

    # qty.uncertainty.* — shared set of uncertainty operation lines
    unc_lines = trace_uncertainty_lines(python_code)
    if unc_lines:
        for fid in ("qty.uncertainty.type", "qty.uncertainty.form", "qty.uncertainty.propagation"):
            locations[fid] = unc_lines

    # comparator — AST walk for Compare nodes matching the extracted comparator
    comp_val = fields.get("comparator")
    op_types = _COMPARATOR_OP_MAP.get(comp_val, ()) if comp_val else ()
    if op_types:
        try:
            tree = ast.parse(python_code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare):
                    for op in node.ops:
                        if isinstance(op, op_types):
                            ln = getattr(node, "lineno", None)
                            if ln:
                                locations.setdefault("comparator", []).append(ln)
        except SyntaxError:
            pass

    # ref.value — scan for constant matching the threshold
    ref_val = fields.get("ref.value")
    if ref_val and ref_val not in ("NA", "ᚦ"):
        try:
            tree = ast.parse(python_code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and str(node.value) == str(ref_val):
                    ln = getattr(node, "lineno", None)
                    if ln:
                        locations.setdefault("ref.value", []).append(ln)
        except SyntaxError:
            pass

    for fid in locations:
        locations[fid] = sorted(set(locations[fid]))
    return locations
