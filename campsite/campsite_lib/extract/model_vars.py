"""Model variables of a traced model call (formula / endog / exog resolved through the
traced model events, dummies collapsed).

Fact-reading logic shared by the verifier (``verify.verifier._call_columns``) and the
legacy VIS rules (``vis_fields.rule_models``); moved out of ``vis_fields`` in phase 5 so
the default (verification) path does not import the SI-inversion rules.
"""

from __future__ import annotations

import re


def _parse_formula(formula: Optional[str]) -> tuple[list, list]:
    if not formula or "~" not in formula:
        return [], []
    lhs, rhs = formula.split("~", 1)
    preds = [re.sub(r"^C\((.*)\)$", r"\1", t.strip()) for t in re.split(r"[+*:]", rhs) if t.strip() and t.strip() != "1"]
    return [lhs.strip()], preds


_GENERIC_VAR = re.compile(r"^(y|x\d*|endog|exog|const|intercept)$", re.I)


def _collapse_dummies(names: list) -> list:
    """partition_standard, partition_short → partition; C(q)[T.a] → q."""
    out = []
    for n in names:
        n = re.sub(r"^C\((.*?)\)(\[.*\])?$", r"\1", str(n))
        n = re.sub(r"\[T\..*\]$", "", n)
        out.append(n)
    prefixes = {}
    for n in out:
        if "_" in n:
            prefixes.setdefault(n.split("_", 1)[0], []).append(n)
    collapsed = []
    for n in out:
        pre = n.split("_", 1)[0] if "_" in n else None
        name = pre if pre and len(prefixes.get(pre, [])) >= 2 else n
        if name not in collapsed:
            collapsed.append(name)
    return collapsed


def _model_vars(m: dict, model_events: list) -> tuple[list, list]:
    outs, preds = _parse_formula(m.get("formula"))
    ev = next((e for e in model_events if e.get("name") == m.get("name")), {})
    variables = ev.get("variables") or {}
    if outs or preds:
        def res(v):
            info = variables.get(v)
            if info and info.get("columns"):
                base = ", ".join(info["columns"])
                for t in info.get("transform") or []:
                    if not t.startswith("[") and "·" not in t:
                        base = f"{t}({base})"
                return base
            return v
        return [res(v) for v in outs], _collapse_dummies([res(v) for v in preds])
    en, ex = m.get("endog"), m.get("exog")
    outs = [en] if isinstance(en, str) else []
    preds = [x for x in (ex or []) if not _GENERIC_VAR.match(str(x))]
    arg_cols = ev.get("arg_columns") or []
    if (not outs or _GENERIC_VAR.match(outs[0])) and arg_cols and arg_cols[0]:
        outs = arg_cols[0][:1]
    if (not preds) and len(arg_cols) > 1:
        preds = [c for c in arg_cols[1] if not _GENERIC_VAR.match(str(c))]
    return [o for o in outs if not _GENERIC_VAR.match(str(o))], _collapse_dummies(preds)
