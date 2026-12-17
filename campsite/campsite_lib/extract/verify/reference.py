"""Reference SIs as typed objects (verification plan, phase 1).

A reference is the SI an artifact is verified against: the standardized NL coding
(``extract/nl_ground_truth.json``, built from the sheet) or the IR extractor's output
in codebook vocabulary. The verifier takes either; nothing downstream is specific to
one source.

Three values are kept distinct and are never coerced into one another (ground rule 4,
CB-19):

  - ``THORN`` (ᚦ): a dimension the hypothesis deliberately leaves open;
  - ``EMPTY`` (``[]``): a JSON field (conditions, qty.model) that does not apply;
  - ``NA``: a scalar field that does not apply.

``UNDERSPECIFIED`` (the token ``underspecified``) is an open slot exactly like ᚦ (rev. 2,
D2); ``is_open`` is true for both. ``open_slots()`` lists every open slot with its type.

``qty.root`` is parsed *strictly* against the CB-06 closed function list
(``codebook.ROOT_FUNCTIONS``): prose, unbalanced parentheses, juxtaposed bare words and
unknown functions are errors, not silently repaired as ``values.parse_expr`` does.
For NL references any lint issue or parse error raises ``ReferenceLoadError``; for IR
references they are recorded per field in ``Reference.issues`` (the verifier then
abstains with ``reference_invalid`` on those fields).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from ..codebook import ROOT_FUNCTIONS
from ..values import ColumnIndex, Func, Node, Text, _ParseError, _Parser, _tokenize, cb11_condition
from .lint import CODED, JSON_FIELDS, lint

ARM_ROLES = {"contrast-arm", "contrast-arm-outer", "contrast-arm-inner"}

NL_GT_PATH = Path(__file__).resolve().parent.parent / "nl_ground_truth.json"
FIELDS = tuple(CODED)          # all 12 coded fields, including qty.uncertainty.value


class _Marker:
    __slots__ = ("text",)

    def __init__(self, text: str):
        self.text = text

    def __repr__(self) -> str:
        return self.text

    def __reduce__(self):                      # keep singletons across copy / pickle
        return (_marker, (self.text,))


THORN = _Marker("ᚦ")
EMPTY = _Marker("[]")
NA = _Marker("NA")
UNDERSPECIFIED = _Marker("underspecified")      # ≡ ᚦ (D2); the token is kept for round-tripping
_MARKERS = {m.text: m for m in (THORN, EMPTY, NA, UNDERSPECIFIED)}
SLOT_TYPES = ("direction", "extent", "breakpoint", "predictors", "outcome", "component", "uncertainty_form",
              "open")


def _marker(text: str) -> _Marker:
    return _MARKERS[text]


def is_marker(v: Any) -> bool:
    return isinstance(v, _Marker)


def is_open(v: Any) -> bool:
    """An open slot: ᚦ or ``underspecified``."""
    return v is THORN or v is UNDERSPECIFIED


class ReferenceLoadError(ValueError):
    pass


# ── qty.root ──────────────────────────────────────────────────────────────────


class RootError(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


@dataclass(frozen=True)
class Root:
    text: str
    tree: Node

    def functions(self) -> list[str]:
        out: list[str] = []

        def walk(n):
            if isinstance(n, Func):
                out.append(n.name.upper())
            for k in ("args", "items"):
                for a in getattr(n, k, ()) or ():
                    walk(a)
            for k in ("lhs", "rhs", "expr", "pred", "item"):
                if getattr(n, k, None) is not None:
                    walk(getattr(n, k))
        walk(self.tree)
        return out


def parse_root(text: Any, columns: Optional[list[str]] = None) -> Root:
    """Strict CB-06 parse of a ``qty.root`` string; raises ``RootError``."""
    s = str(text).strip() if text is not None else ""
    if not s:
        raise RootError("empty_root", "no qty.root")
    depth = 0
    for ch in s:
        depth += ch == "("
        depth -= ch == ")"
        if depth < 0:
            break
    if depth != 0:
        raise RootError("parse_error", f"unbalanced parentheses in {s!r}")
    try:
        toks = _tokenize(s)
    except _ParseError as e:
        raise RootError("parse_error", str(e)) from e
    for a, b in zip(toks, toks[1:]):
        if a[0] == "name" and b[0] == "name":
            raise RootError("prose_root", f"juxtaposed words {a[1]!r} {b[1]!r} in {s!r}")
    try:
        tree = _Parser(toks, ColumnIndex(columns or [])).parse_top()
    except (_ParseError, IndexError, AttributeError, ValueError) as e:
        raise RootError("parse_error", f"{e} in {s!r}") from e
    root = Root(s, tree)
    if isinstance(tree, Text):
        raise RootError("prose_root", s)
    # function names as written (the parser maps aliases, e.g. QUANTILE → PERCENTILE)
    written = {a[1].upper() for a, b in zip(toks, toks[1:]) if a[0] == "name" and b == ("op", "(")}
    unknown = sorted(f for f in written if f not in ROOT_FUNCTIONS)
    if unknown:
        raise RootError("unsupported_function", f"{', '.join(unknown)} not in CB-06 ({s!r})")
    return root


# ── conditions and models ─────────────────────────────────────────────────────


@dataclass
class Cond:
    attr: Union[str, list]
    role: str
    values: Any
    ordered: Optional[bool] = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Cond":
        known = {"attr", "role", "values", "ordered"}
        return cls(d.get("attr"), str(d.get("role", "")), d.get("values"), d.get("ordered"),
                   {k: v for k, v in d.items() if k not in known})

    def to_dict(self) -> dict:
        out = {"attr": self.attr, "role": self.role, "values": self.values}
        if self.ordered is not None:
            out["ordered"] = self.ordered
        out.update(self.extra)
        return out

    @property
    def has_thorn(self) -> bool:
        return THORN.text in json.dumps(self.values, ensure_ascii=False)


@dataclass
class Cross:
    members: list

    def to_dict(self) -> dict:
        return {"cross": [m.to_dict() for m in self.members]}


@dataclass
class Model:
    family: str
    params: dict
    outcome: list
    predictors: list
    spec: list
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Model":
        known = {"family", "params", "outcome", "predictors", "spec"}
        return cls(str(d.get("family", "")), dict(d.get("params") or {}), list(d.get("outcome") or []),
                   list(d.get("predictors") or []), list(d.get("spec") or []),
                   {k: v for k, v in d.items() if k not in known})

    def to_dict(self) -> dict:
        return {"family": self.family, "params": self.params, "outcome": self.outcome,
                "predictors": self.predictors, "spec": self.spec, **self.extra}


def _conditions(v: Any) -> Any:
    if isinstance(v, str):
        v = v.strip()
        if v in ("", "[]"):
            return EMPTY
        if v == THORN.text:
            return THORN
        v = json.loads(v)
    if v == []:
        return EMPTY
    if isinstance(v, dict):
        v = [v]
    out = []
    for el in v:
        if isinstance(el, dict) and "cross" in el:                     # values in CB-11 syntax
            out.append(Cross([Cond.from_dict(cb11_condition(m)) for m in el["cross"]]))
        elif isinstance(el, dict):
            out.append(Cond.from_dict(cb11_condition(el)))
        else:
            raise ValueError(f"condition is not an object: {el!r}")
    return out


def _models(v: Any) -> Any:
    if isinstance(v, str):
        v = v.strip()
        if v in ("", "[]"):
            return EMPTY
        if v == THORN.text:
            return THORN
        v = json.loads(v)
    if v == []:
        return EMPTY
    if isinstance(v, dict):
        v = [v]
    return [Model.from_dict(m) for m in v]


def _scalar(v: Any) -> Any:
    if isinstance(v, str):
        s = v.strip()
        if s in (THORN.text, "Þ"):
            return THORN
        if s == "NA":
            return NA
        if s == UNDERSPECIFIED.text:
            return UNDERSPECIFIED
        return s
    return v


def _ref_value(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v
    s = _scalar(v)
    if is_marker(s):
        return s
    try:
        f = float(s)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return s


# ── Reference ─────────────────────────────────────────────────────────────────


@dataclass
class Reference:
    hyp_id: str
    source: str                         # nl | ir
    fields: dict
    issues: dict = field(default_factory=dict)     # field → reason (IR references)
    text: str = ""

    def get(self, field_id: str, default: Any = None) -> Any:
        return self.fields.get(field_id, default)

    def condition_roles(self) -> set:
        """Condition roles; a ``contrast-arm`` over ``pairs`` (IR pairwise contrast) is a
        partition across cells, read as ``pairwise-key``."""
        conds = self.fields.get("conditions")
        return {"pairwise-key" if m.role in ARM_ROLES and str(m.values).strip().lower() == "pairs" else m.role
                for c in (conds if isinstance(conds, list) else [])
                for m in (c.members if isinstance(c, Cross) else [c]) if isinstance(m, Cond)}

    def neutral_value(self) -> Optional[float]:
        """The ref.value at which a contrast / association compares its operands with each other
        (0 for a difference or association, 1 for a ratio); None for levels."""
        t = str(self.fields.get("qty.type") or "")
        if t.startswith("ratio"):
            return 1.0
        if t == "association" or t.endswith("contrast"):
            return 0.0
        return None

    def among_cells(self) -> bool:
        """No threshold operand: ref.value is open / NA, or the contrast's neutral value (the
        cells are compared with each other)."""
        k = self.fields.get("ref.value")
        if is_open(k) or k is NA or k is None:
            return True
        n = self.neutral_value()
        try:
            return n is not None and float(k) == n
        except (TypeError, ValueError):
            return False

    def two_operand(self) -> bool:
        """The comparison relates two operands: two contrast arms, or the quantity (per cell)
        and a threshold. Cells compared with each other across a partition (EACH / pairwise,
        no threshold) differ collectively: ``!=`` there has no direction (v6)."""
        if self.condition_roles() & ARM_ROLES:
            return True
        return not self.among_cells()

    def open_slots(self) -> list[tuple[str, str, str]]:
        """(field, path, slot_type) of every open slot (ᚦ / ``underspecified``; D2). The
        comparator ``!=`` leaves the direction of a two-operand difference open (project
        decision; v6: not across a partition)."""
        out = []
        for f, v in self.fields.items():
            if f == "comparator" and (is_open(v) or (v == "!=" and self.two_operand())):
                out.append((f, "", "direction"))
            elif f == "ref.value" and is_open(v):
                out.append((f, "", "extent"))
            elif f.startswith("qty.uncertainty.") and is_open(v):
                out.append((f, "", "uncertainty_form"))
            elif f.startswith("qty.uncertainty.") and isinstance(v, str) and \
                    UNDERSPECIFIED.text in [x.strip() for x in v.split(",")]:
                out.append((f, ".underspecified", "uncertainty_form"))
            elif is_open(v):
                out.append((f, "", "open"))
            elif f == "conditions" and isinstance(v, list):
                for i, c in enumerate(v):
                    for j, m in enumerate(c.members if isinstance(c, Cross) else [c]):
                        if m.has_thorn:
                            out.append((f, f"[{i}]" + (f".cross[{j}]" if isinstance(c, Cross) else ""), "breakpoint"))
            elif f == "qty.model" and isinstance(v, list):
                for i, m in enumerate(v):
                    for k, pv in m.params.items():
                        if pv in (THORN.text, UNDERSPECIFIED.text):
                            out.append((f, f"[{i}].params.{k}", "component"))
                    if THORN.text in m.predictors:
                        out.append((f, f"[{i}].predictors", "predictors"))
                    if THORN.text in m.outcome:
                        out.append((f, f"[{i}].outcome", "outcome"))
        return out

    def thorn_positions(self) -> list[tuple[str, str]]:
        """(field, path) of every open slot (kept for older callers)."""
        return [(f, p) for f, p, _ in self.open_slots()]

    def to_json(self) -> dict:
        """Serialize back to the ``nl_ground_truth.json`` field shape."""
        out = {}
        for f, v in self.fields.items():
            if v is EMPTY:
                out[f] = []
            elif is_marker(v):
                out[f] = v.text
            elif isinstance(v, Root):
                out[f] = v.text
            elif f == "conditions" and isinstance(v, list):
                out[f] = [c.to_dict() for c in v]
            elif f == "qty.model" and isinstance(v, list):
                out[f] = [m.to_dict() for m in v]
            else:
                out[f] = v
        return out


def _build(hyp_id: str, source: str, raw: dict, strict: bool, columns: Optional[list[str]] = None,
           text: str = "") -> Reference:
    fields: dict = {}
    issues: dict = {}
    for f in FIELDS:
        if f not in raw:
            continue
        v = raw[f]
        try:
            if f == "qty.root":
                fields[f] = parse_root(v, columns)
            elif f == "conditions":
                fields[f] = _conditions(v)
            elif f == "qty.model":
                fields[f] = _models(v)
            elif f == "ref.value":
                fields[f] = _ref_value(v)
            else:
                fields[f] = _scalar(v)
        except RootError as e:
            if strict:
                raise ReferenceLoadError(f"{hyp_id} {f}: {e}") from e
            issues[f] = e.code
            fields[f] = v
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            if strict:
                raise ReferenceLoadError(f"{hyp_id} {f}: {e}") from e
            issues[f] = "reference_invalid"
            fields[f] = v
    return Reference(hyp_id, source, fields, issues, text)


def _sheet_record(fields: dict) -> dict:
    """Raw sheet-string form of decoded NL fields (what ``lint`` checks)."""
    rec = {}
    for f in CODED:
        v = fields.get(f)
        if f in JSON_FIELDS and not isinstance(v, str):
            rec[f] = json.dumps(v, ensure_ascii=False) if v is not None else None
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            rec[f] = str(v)
        else:
            rec[f] = v
    return rec


def load_nl_references(path: Optional[Path] = None) -> dict[str, Reference]:
    """All NL references; raises ``ReferenceLoadError`` on any lint issue or parse error."""
    data = json.loads(Path(path or NL_GT_PATH).read_text(encoding="utf-8"))
    refs: dict[str, Reference] = {}
    problems = []
    for hid, entry in sorted(data.items()):
        if not isinstance(entry, dict):          # "_source"
            continue
        fields = entry["fields"]
        problems += lint(hid, _sheet_record(fields))
        missing = [f for f in FIELDS if f not in fields]
        if missing:
            problems.append((hid, ",".join(missing), "missing field"))
        if problems:
            continue
        refs[hid] = _build(hid, "nl", fields, strict=True, text=entry.get("hypothesis_text", ""))
    if problems:
        raise ReferenceLoadError("NL reference lint failed:\n" + "\n".join(f"  {h} {f}: {i}" for h, f, i in problems))
    return refs


def ir_reference(hyp_id: str, ir_text: str, columns: Optional[list[str]] = None) -> Reference:
    """The IR SI as a reference: the IR extractor's output in codebook vocabulary."""
    from ...ir_parser import parse_hypothesis
    from ..codebook import canonical_fields
    from ..ir_extractor import extract_ir

    x = extract_ir(parse_hypothesis(ir_text))
    fields = dict(x.fields)
    fields.update(canonical_fields(fields))
    ref = _build(hyp_id, "ir", fields, strict=False, columns=columns)
    for e in getattr(x, "errors", []) or []:
        ref.issues.setdefault("_parse", "ir_parse_error")
    return ref
