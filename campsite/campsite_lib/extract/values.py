"""Structured canonical values: expressions, references, conditions and models.

Human codes are written in a loose expression syntax (``MEDIAN(QUEUED_WAIT_SECONDS)``,
``COUNT(*) WHERE EXIT_CODE != 0 / COUNT(*)``, ``SLOPE(y ~ x)``, ``P(x ≥ 54.25)``),
which is close to but not the IR grammar: it has unbalanced parentheses, ``≥``,
``~``, lowercase ``where`` and prose. ``parse_expr`` parses it leniently into a
small tree with a canonical rendering; anything that is genuinely prose becomes
``Text`` (compared after whitespace/case folding).

Semantic-equivalence normalisations applied while parsing:
  - function aliases (AVG/AVERAGE → MEAN, n() → COUNT(*), QUANTILE → PERCENTILE)
  - COUNT(<column>) → COUNT(*); COUNT(<predicate>) / SUM(<predicate>) → COUNT(*) WHERE <predicate>
  - ``WHERE`` binds to the operand on its left; its predicate's right-hand side is atomic
  - column names snap to the dataset's columns (case-insensitive, or a single close match)
  - numbers render without a trailing ``.0``; Þ (U+00DE) renders as ᚦ (U+16A6)

``parse_expr`` keeps the parse-level forms above (``si_exec`` executes them).
``canonicalize`` then rewrites legacy spellings into the standardized codebook forms
(``normalized_ground_truth_docs/NL_Extractions_Vocabulary_Review_v3.xlsx``, Codebook
sheet), and the field normalisers render that:
  - (COUNT(*) WHERE p) / COUNT(*), MEAN(p) → PROPORTION(p)                      (CB-04)
  - COUNT(jobs), COUNT(host-hours) → COUNT(*)                                (CB-05)
  - CORR / SPEARMAN → ASSOCIATION, arguments unordered                        (CB-06, CB-18)
  - PERCENTILE(x, 75), QUANTILE(x, 0.75), QUARTILE(x, 3) → QUANTILE(x, 0.75)  (CB-15)
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

THORN = "ᚦ"
NA = "NA"


def decode_json(value: Any) -> Any:
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in ("[", "{") and s[-1:] in ("]", "}"):
            try:
                return json.loads(s)
            except (json.JSONDecodeError, ValueError):
                return value
    return value


def fmt_number(x: float) -> str:
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return repr(float(x))


class ColumnIndex:
    """Snap attribute spellings to a dataset's column names."""

    def __init__(self, columns: Optional[Iterable[str]] = None):
        self.columns = list(columns or [])
        self._lower = {c.lower(): c for c in self.columns}

    def snap(self, name: str) -> str:
        if not self.columns:
            return name
        if name in self._lower.values():
            return name
        key = name.lower().replace(" ", "_")
        if key in self._lower:
            return self._lower[key]
        close = difflib.get_close_matches(key, list(self._lower), n=2, cutoff=0.85)
        if len(close) == 1 or (len(close) == 2 and
                               difflib.SequenceMatcher(None, key, close[0]).ratio()
                               - difflib.SequenceMatcher(None, key, close[1]).ratio() > 0.05):
            return self._lower[close[0]]
        return name


# ── Expression tree ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Node:
    def render(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Num(Node):
    value: float

    def render(self):
        return fmt_number(self.value)


@dataclass(frozen=True)
class Name(Node):
    """A column, a categorical level, a partition variable, ᚦ or ``*``."""
    name: str

    def render(self):
        return self.name


@dataclass(frozen=True)
class Str(Node):
    value: str

    def render(self):
        return self.value


@dataclass(frozen=True)
class Func(Node):
    name: str
    args: tuple

    def render(self):
        return f"{self.name}({', '.join(a.render() for a in self.args)})"


@dataclass(frozen=True)
class BinOp(Node):
    op: str
    lhs: Node
    rhs: Node

    def render(self):
        if self.op == "~":
            return f"{self.lhs.render()} ~ {self.rhs.render()}"
        return f"({self.lhs.render()} {self.op} {self.rhs.render()})"


@dataclass(frozen=True)
class Cmp(Node):
    op: str
    lhs: Node
    rhs: Node

    def render(self):
        return f"{self.lhs.render()} {self.op} {self.rhs.render()}"


@dataclass(frozen=True)
class BoolOp(Node):
    op: str            # AND / OR
    items: tuple

    def render(self):
        return f" {self.op} ".join(
            f"({i.render()})" if isinstance(i, BoolOp) else i.render() for i in self.items)


@dataclass(frozen=True)
class Not(Node):
    item: Node

    def render(self):
        return f"NOT {self.item.render()}"


@dataclass(frozen=True)
class Where(Node):
    expr: Node
    pred: Node

    def render(self):
        return f"({self.expr.render()} WHERE {self.pred.render()})"


@dataclass(frozen=True)
class SetLit(Node):
    items: tuple

    def render(self):
        return "{" + ", ".join(sorted(i.render() for i in self.items)) + "}"


@dataclass(frozen=True)
class ListLit(Node):
    """Top-level comma list (e.g. several roots) — order-insensitive."""
    items: tuple

    def render(self):
        return ", ".join(sorted(i.render() for i in self.items))


@dataclass(frozen=True)
class Text(Node):
    raw: str

    def render(self):
        return "text:" + re.sub(r"\s+", " ", self.raw.strip().lower())


# ── Lenient parser ────────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"""
    (?P<num>\d+\.\d*|\.\d+|\d+)
  | (?P<str>"[^"]*"|'[^']*')
  | (?P<op><=|>=|!=|==|<>|≥|≤|≠|[<>=+\-*/~(),\[\]{}^])
  | (?P<name>[\$@]?[A-Za-z_ᚦÞ][\w.ᚦÞ]*)
  | (?P<ws>\s+)
""", re.X)

_KEYWORDS = {"WHERE", "AND", "OR", "NOT", "BY", "IN", "BETWEEN"}
_CMP_OPS = {"<", ">", "<=", ">=", "=", "!=", "==", "<>", "≥", "≤", "≠", "IN", "BETWEEN"}
_CMP_CANON = {"==": "=", "<>": "!=", "≥": ">=", "≤": "<=", "≠": "!="}


class _ParseError(Exception):
    pass


def _tokenize(text: str) -> list[tuple[str, str]]:
    toks, pos = [], 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise _ParseError(f"bad char {text[pos]!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        val = m.group()
        if kind == "name" and val.upper() in _KEYWORDS:
            kind, val = "kw", val.upper()
        elif kind == "name" and val == "v":
            kind, val = "kw", "OR"
        elif kind == "op" and val == "^":
            kind, val = "kw", "AND"
        toks.append((kind, val))
    return _balance(toks)


def _balance(toks):
    """Drop unmatched closing parens and close unclosed ones (human-code slips)."""
    out, depth = [], 0
    for t in toks:
        if t == ("op", "("):
            depth += 1
        elif t == ("op", ")"):
            if depth == 0:
                continue
            depth -= 1
        out.append(t)
    return out + [("op", ")")] * depth


class _Parser:
    def __init__(self, toks, cols: ColumnIndex):
        self.toks, self.i, self.cols = toks, 0, cols
        self.depth = 0   # parenthesis depth; bare words only join inside parens

    def peek(self, k=0):
        j = self.i + k
        return self.toks[j] if j < len(self.toks) else ("eof", "")

    def take(self, val=None):
        t = self.peek()
        if val is not None and t[1] != val:
            raise _ParseError(f"expected {val}, got {t[1]!r}")
        self.i += 1
        return t

    def at(self, *vals):
        return self.peek()[1] in vals

    # top: comma list of predicates/expressions
    def parse_top(self):
        items = [self.pred()]
        while self.at(","):
            self.take(",")
            items.append(self.pred())
        if self.peek()[0] != "eof":
            raise _ParseError(f"trailing {self.peek()[1]!r}")
        return items[0] if len(items) == 1 else ListLit(tuple(items))

    def pred(self):
        items = [self.conj()]
        while self.at("OR"):
            self.take()
            items.append(self.conj())
        return items[0] if len(items) == 1 else BoolOp("OR", tuple(items))

    def conj(self):
        items = [self.neg()]
        while self.at("AND"):
            self.take()
            items.append(self.neg())
        return items[0] if len(items) == 1 else BoolOp("AND", tuple(items))

    def neg(self):
        if self.at("NOT"):
            self.take()
            return Not(self.neg())
        return self.cmp()

    def cmp(self):
        lhs = self.tilde()
        if self.peek()[1] in _CMP_OPS:
            op = self.take()[1]
            return Cmp(_CMP_CANON.get(op, op), lhs, self.tilde())
        return lhs

    def tilde(self):
        lhs = self.additive()
        if self.at("~"):
            self.take()
            rhs = self.additive()
            while self.at(","):          # SLOPE(y ~ a, b): extra predictors
                self.take()
                rhs = ListLit((*(rhs.items if isinstance(rhs, ListLit) else (rhs,)), self.additive()))
            return BinOp("~", lhs, rhs)
        return lhs

    def additive(self):
        node = self.term()
        while self.at("+", "-"):
            op = self.take()[1]
            node = BinOp(op, node, self.term())
        return node

    def term(self):
        node = self.where()
        while self.at("*", "/"):
            op = self.take()[1]
            node = BinOp(op, node, self.where())
        return node

    def where(self):
        node = self.unary()
        while self.at("BY"):              # unit-series grouping: kept as a suffix function
            self.take()
            node = Func("BY", (node, self.unary()))
        if self.at("WHERE"):
            self.take()
            node = Where(node, self.where_pred())
        return node

    def where_pred(self):
        """WHERE predicate whose comparison right-hand side is atomic."""
        disjuncts = [[self.where_atom()]]
        while self.at("AND", "OR"):
            op = self.take()[1]
            if op == "OR":
                disjuncts.append([])
            disjuncts[-1].append(self.where_atom())
        conj = [d[0] if len(d) == 1 else BoolOp("AND", tuple(d)) for d in disjuncts]
        return conj[0] if len(conj) == 1 else BoolOp("OR", tuple(conj))

    def where_atom(self):
        if self.at("NOT"):
            self.take()
            return Not(self.where_atom())
        lhs = self.unary()
        if self.peek()[1] in _CMP_OPS:
            op = self.take()[1]
            return Cmp(_CMP_CANON.get(op, op), lhs, self.unary())
        return lhs

    def unary(self):
        if self.at("-"):
            self.take()
            node = self.unary()
            return Num(-node.value) if isinstance(node, Num) else BinOp("-", Num(0), node)
        return self.primary()

    def primary(self):
        kind, val = self.peek()
        if kind == "num":
            self.take()
            return Num(float(val))
        if kind == "str":
            self.take()
            return Str(val[1:-1])
        if val == "(":
            self.take()
            self.depth += 1
            node = self.pred()
            if self.at(","):
                items = [node]
                while self.at(","):
                    self.take()
                    items.append(self.pred())
                node = ListLit(tuple(items))
            self.take(")")
            self.depth -= 1
            return node
        if val in ("{", "["):
            close = "}" if val == "{" else "]"
            self.take()
            items = []
            while not self.at(close):
                items.append(self.pred())
                if self.at(","):
                    self.take()
                elif not self.at(close):
                    raise _ParseError("bad set")
            self.take(close)
            return SetLit(tuple(items))
        if val == "*":
            self.take()
            return Name("*")
        if kind == "name":
            self.take()
            if self.at("("):
                self.take()
                self.depth += 1
                args = []
                while not self.at(")"):
                    args.append(self.arg())
                    if self.at(","):
                        self.take()
                    elif not self.at(")"):
                        raise _ParseError("bad args")
                self.take(")")
                self.depth -= 1
                return _canon_func(val, tuple(args))
            # adjacent bare words inside an argument ("RUNTIME SECONDS")
            words = [val]
            while self.depth and self.peek()[0] == "name" and self.peek(1)[1] != "(":
                words.append(self.take()[1])
            return self.name_node("_".join(words) if len(words) > 1 else val)
        raise _ParseError(f"unexpected {val!r}")

    def arg(self):
        return self.pred()

    def name_node(self, name: str) -> Node:
        if name in ("Þ", THORN):
            return Name(THORN)
        if name.startswith(("$", "@")):
            return Name(name)
        return Name(self.cols.snap(name))


def _canon_func(name: str, args: tuple) -> Node:
    from .codebook import FUNCTION_ALIASES

    if name in ("Þ", THORN):
        return Func(THORN, args)
    upper = name.upper()
    upper = FUNCTION_ALIASES.get(upper, upper)
    if upper in ("COUNT", "SUM") and len(args) == 1 and isinstance(args[0], (Cmp, BoolOp, Not)):
        return Where(Func("COUNT", (Name("*"),)), args[0])
    if upper == "COUNT" and len(args) <= 1 and not (args and isinstance(args[0], (Func, Where, BinOp))):
        return Func("COUNT", (Name("*"),))
    if upper == "CORR":   # symmetric
        args = tuple(sorted(args, key=lambda a: a.render()))
    return Func(upper, args)


# Lowercase connectives that only occur in prose codes ("association between A and B",
# "slope of y over x"); a word directly followed by "(" is a function name instead.
_PROSE_RE = re.compile(
    r"\b(between|of|with|over|as|the|function|association|correlation|positive|psotive|"
    r"monthly|proportions|coefficient|slope|standardized|difference)\b(?!\s*\()"
)


# Recurring prose templates in human codes → equivalent expressions.
_PROSE_TEMPLATES = [
    (re.compile(r"^(?:positive |negative |psotive )?(?:association|correlation) (?:between|of) (.+?) (?:and|with) (.+)$", re.I),
     lambda a, b: f"CORR({a}, {b})"),
    (re.compile(r"^slope of (.+?) over (.+)$", re.I), lambda y, x: f"SLOPE({y} ~ {x})"),
    # legacy prose keeps its adjudicated meaning (A8: SLOPE); standardized codes write FUNCTION(y ~ x)
    (re.compile(r"^(.+?) as a function of (.+)$", re.I), lambda y, x: f"SLOPE({y} ~ {x})"),
    (re.compile(r"^standardized (.+)$", re.I),
     lambda xs: ", ".join(f"STANDARDIZE({x.strip()})" for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", xs) if x.strip())),
    (re.compile(r"^(.+?) vs\.? (.+)$", re.I), lambda a, b: f"{{{a}, {b}}}"),
    (re.compile(r"^(median|mean|average|sum|count|max|min) ([A-Za-z_][\w]*)$", re.I), lambda f, x: f"{f.upper()}({x})"),
]


def _rewrite_prose(text: str) -> str:
    for pattern, build in _PROSE_TEMPLATES:
        m = pattern.match(text.strip())
        if m:
            return build(*m.groups())
    return text


def _is_prose(text: str) -> bool:
    return bool(_PROSE_RE.search(re.sub(r'"[^"]*"|\'[^\']*\'', "", text)))


def parse_expr(value: Any, cols: Optional[ColumnIndex] = None) -> Node:
    """Parse a quantity expression; never raises (prose → ``Text``)."""
    cols = cols or ColumnIndex()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return Num(float(value))
    if isinstance(value, (list, tuple)):
        return ListLit(tuple(parse_expr(v, cols) for v in value))
    text = str(value).strip()
    if text in ("", NA):
        return Name(NA)
    text = _rewrite_prose(text)
    if _is_prose(text):
        return Text(text)
    try:
        toks = _tokenize(text)
        return _Parser(toks, cols).parse_top()
    except (_ParseError, IndexError, AttributeError, ValueError):
        return Text(text)


# ── Canonical (standardized codebook) forms ───────────────────────────────────


def _is_count_star(n: Node) -> bool:
    return isinstance(n, Func) and n.name == "COUNT" and len(n.args) == 1 and n.args[0] == Name("*")


def _is_unit_name(n: Node) -> bool:
    """A row-unit label (jobs, host-hours): bare names joined by arithmetic, no functions."""
    if isinstance(n, Name):
        return True
    return isinstance(n, BinOp) and n.op in "-*/" and _is_unit_name(n.lhs) and _is_unit_name(n.rhs)


def canonicalize(node: Node) -> Node:
    """Rewrite legacy spellings into the standardized codebook forms (see module docstring)."""
    if isinstance(node, Func):
        args = tuple(canonicalize(a) for a in node.args)
        name = node.name
        if name == "COUNT" and len(args) == 1 and _is_unit_name(args[0]):      # CB-05 COUNT(host-hours)
            return Func("COUNT", (Name("*"),))
        if name in ("CORR", "SPEARMAN", "ASSOCIATION"):
            return Func("ASSOCIATION", tuple(sorted(args, key=lambda a: a.render())))
        if name in ("MEAN", "P_HAT") and len(args) == 1 and isinstance(args[0], (Cmp, BoolOp, Not)):
            return Func("PROPORTION", args)
        if name in ("PERCENTILE", "QUANTILE", "QUARTILE") and len(args) == 2 and isinstance(args[1], Num):
            q = args[1].value
            q = q / 4 if name == "QUARTILE" else q / 100 if q > 1 else q
            return Func("QUANTILE", (args[0], Num(round(q, 9))))
        return Func(name, args)
    if isinstance(node, BinOp):
        lhs, rhs = canonicalize(node.lhs), canonicalize(node.rhs)
        if node.op == "/" and isinstance(lhs, Where) and _is_count_star(lhs.expr) and _is_count_star(rhs):
            return Func("PROPORTION", (lhs.pred,))
        return BinOp(node.op, lhs, rhs)
    if isinstance(node, Where):
        return Where(canonicalize(node.expr), canonicalize(node.pred))
    if isinstance(node, Cmp):
        return Cmp(node.op, canonicalize(node.lhs), canonicalize(node.rhs))
    if isinstance(node, BoolOp):
        return BoolOp(node.op, tuple(canonicalize(i) for i in node.items))
    if isinstance(node, Not):
        return Not(canonicalize(node.item))
    if isinstance(node, SetLit):
        return SetLit(tuple(canonicalize(i) for i in node.items))
    if isinstance(node, ListLit):
        return ListLit(tuple(canonicalize(i) for i in node.items))
    if isinstance(node, Name) and node.name.lower() in ("true", "false"):
        return Name(node.name.capitalize())            # boolean literals: True / False (CB-11)
    return node


def canonical_expr(value: Any, cols: Optional[ColumnIndex] = None) -> str:
    """Rendered canonical form of a quantity expression."""
    return canonicalize(parse_expr(value, cols)).render()


# ── Field-level normalisers ───────────────────────────────────────────────────


def normalize_ref_value(value: Any, cols: ColumnIndex) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return sorted(normalize_ref_value(v, cols) for v in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return fmt_number(float(value))
    s = str(value).strip()
    if s in ("Þ", THORN):
        return THORN
    if s.upper() in (NA, "NONE", ""):
        return NA
    node = canonicalize(parse_expr(s, cols))
    if isinstance(node, ListLit) and all(isinstance(i, Num) for i in node.items):
        return sorted(fmt_number(i.value) for i in node.items)
    return node.render()


def canonical_arm_tokens(s: str) -> str:
    """CB-08 reference-arm tokens: all / any → ALL; all_other_* → COMPLEMENT."""
    s = re.sub(r"\ball_other_\w+|\bCOMPLEMENT\b", "COMPLEMENT", s)
    return re.sub(r"\b(any|all)\b", "ALL", s)


# ── CB-11 condition values ────────────────────────────────────────────────────
#
# Canonical (CB-11) condition values are grammar predicates:
#   partition-key / stratification-key   EACH(attr) [AS $a]
#   filter                               a full predicate: 'attr = v', 'attr IN {a, b}',
#                                        'attr IN TOP(k, BY agg)', 'CONTAINS(attr, "s") = True',
#                                        'NONMISSING(attr) = True'
#   contrast-arm*                        a JSON list of two predicates / expressions
#                                        (ALL, COMPLEMENT, aggregates, $vars stay bare)
# ``cb11_condition`` maps the legacy forms ('each', '= v', '{a, b}', 'contains "s"',
# 'nonmissing', '{>= 16, = 1}') onto these; it is idempotent on CB-11 values.

_CB11_GROUP_ROLES = {"partition-key", "stratification-key"}
_CB11_ARM_ROLES = {"contrast-arm", "contrast-arm-inner", "contrast-arm-outer"}
_LEGACY_EACH = re.compile(r"^each(?:\s+as\s+(\$\w+))?$", re.I)
_CB11_EACH = re.compile(r"^EACH\((.+)\)(?:\s+AS\s+(\$\w+))?$", re.I)
_LEAD_OP = re.compile(r"^(<=|>=|!=|==|=|<|>|≥|≤|≠)\s*(.*)$", re.S)
_FUNC_START = re.compile(r"^[A-Za-z_]\w*\s*\(")
_PRESENT = {"nonmissing", "notnull", "nonnull", "present", "notmissing"}
_ABSENT = {"missing", "null", "isnull"}
_TOP_LEGACY = re.compile(r"^top_(\d+|decile|quartile|quintile)_by_(?:record|observation|row)_count$", re.I)
_TOP_FRACTION = {"decile": "0.10", "quintile": "0.20", "quartile": "0.25"}
_LOPS = ("OR", "AND", "v", "^")
_SIMPLE_TOKEN = re.compile(r"[A-Za-z_]\w*|-?\d+(?:\.\d+)?")


def split_set(values: str) -> Optional[list[str]]:
    """'{a, b(c, d)}' → ['a', 'b(c, d)'] (commas inside parentheses stay with the item); None if not a set."""
    s = values.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    items, depth, cur = [], 0, ""
    for ch in s[1:-1]:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            items.append(cur)
            cur = ""
        else:
            cur += ch
    items.append(cur)
    return [x.strip().strip("\"'") for x in items if x.strip()]


def _starts_with_attr(s: str, attr: str) -> Optional[str]:
    """The rest of ``s`` after a leading ``attr`` (followed by an operator / IN), else None."""
    if not attr or not s[:len(attr)].lower() == attr.lower():
        return None
    rest = s[len(attr):]
    if re.match(r"^\s*(<=|>=|!=|==|=|<|>|≥|≤|≠)", rest) or re.match(r"^\s+(NOT\s+)?(IN|BETWEEN)\b", rest, re.I):
        return rest.strip()
    return None


def _cb11_rhs(token: str) -> str:
    token = token.strip()
    if _SIMPLE_TOKEN.fullmatch(token) or token in ("Þ", THORN) or token.startswith(('"', "'")):
        return token.replace("Þ", THORN)
    return f'"{token}"'


def _cb11_predicate(attr: str, item: str) -> str:
    """One legacy filter / arm item → a CB-11 predicate (CB-11 input is returned unchanged)."""
    s = re.sub(r"\s+", " ", str(item)).strip().replace("Þ", THORN)
    if _starts_with_attr(s, attr) is not None or _FUNC_START.match(s):
        return s
    if re.search(r"\s(OR|AND|v|\^)\s", s) and not s.startswith("{"):    # grammar LOP: ^ | v
        parts = re.split(r"\s+(OR|AND|v|\^)\s+", s)
        return " ".join(p if p in _LOPS else _cb11_predicate(attr, p) for p in parts)
    m = _LEAD_OP.match(s)
    if m:
        op = {"==": "=", "≥": ">=", "≤": "<=", "≠": "!="}.get(m.group(1), m.group(1))
        return f"{attr} {op} {m.group(2).strip()}"
    low = s.lower().replace("-", "").replace("_", "").replace(" ", "")
    if low in _PRESENT:
        return f"NONMISSING({attr}) = True"
    if low in _ABSENT:
        return f"NONMISSING({attr}) = False"
    if s.lower().startswith("contains "):
        return f"CONTAINS({attr}, {s.split(None, 1)[1]}) = True"
    t = _TOP_LEGACY.match(s)
    if t:
        k = _TOP_FRACTION.get(t.group(1).lower(), t.group(1))
        return f"{attr} IN TOP({k}, BY COUNT(*))"
    items = split_set(s)
    if items is not None:
        return f"{attr} IN {{{', '.join(items)}}}"
    if " " not in s:
        return f"{attr} = {_cb11_rhs(s)}"
    return s                                            # prose: left for the consumer to reject


def _cb11_arm_item(attr: str, item: Any) -> Any:
    if not isinstance(item, str):
        return item
    s = item.strip().strip("\"'").replace("Þ", THORN)
    if re.fullmatch(r"all|any|\*", s, re.I):
        return "ALL"
    if re.fullmatch(r"complement|all_other_\w+", s, re.I):
        return "COMPLEMENT"
    if s.startswith("$") or s == THORN:
        return s
    return _cb11_predicate(attr, s)


def cb11_arm_items(values: Any, attr: Any = None) -> Optional[list]:
    """The items of a contrast-arm value (CB-11 list or legacy '{a, b}' string), as CB-11 items."""
    a = attr if isinstance(attr, str) else ""
    if isinstance(values, (list, tuple)):
        return [_cb11_arm_item(a, i) for i in values]
    if isinstance(values, str):
        items = split_set(values)
        return None if items is None else [_cb11_arm_item(a, i) for i in items]
    return None


def cb11_arm_label(item: Any, attr: Any = None) -> str:
    """Short label of a CB-11 arm item, equal to the legacy item: 'user_hash = c6b628f' → 'c6b628f',
    'NODES_REQUESTED >= 16' → '>= 16', 'x IN {a, b}' → '{a, b}'; other items unchanged."""
    s = str(item).strip()
    parts = re.split(r"\s+(OR|AND|v|\^)\s+", s)
    if len(parts) > 1:
        return " ".join(p if p in _LOPS else cb11_arm_label(p, attr) for p in parts)
    rest = _starts_with_attr(s, attr) if isinstance(attr, str) else None
    if rest is None:
        return s
    m = re.match(r"^=\s*(.*)$", rest)
    if m and not rest.startswith("=="):
        return m.group(1).strip().strip("\"'")
    m = re.match(r"^IN\s+(.*)$", rest, re.I)
    return m.group(1).strip() if m else rest


def cb11_each(values: Any) -> Optional[tuple[str, Optional[str]]]:
    """(attr, $var or None) of an EACH(attr) [AS $a] value, else None."""
    m = _CB11_EACH.match(str(values).strip()) if isinstance(values, str) else None
    return (m.group(1).strip(), m.group(2)) if m else None


def cb11_condition(c: Any) -> Any:
    """Legacy condition values → CB-11 (idempotent); other keys and roles are kept as they are."""
    from .codebook import _alias

    if not isinstance(c, dict):
        return c
    if isinstance(c.get("cross"), list):
        return {**c, "cross": [cb11_condition(m) for m in c["cross"]]}
    attr, values = c.get("attr"), c.get("values")
    if not isinstance(attr, str):
        return c
    role = _alias("conditions", str(c.get("role", "")).strip())
    out = dict(c)
    if role in _CB11_GROUP_ROLES and isinstance(values, str):
        m = _LEGACY_EACH.match(values.strip())
        if m:
            out["values"] = f"EACH({attr})" + (f" AS {m.group(1)}" if m.group(1) else "")
    elif role == "filter" and isinstance(values, str) and values.strip():
        out["values"] = _cb11_predicate(attr, values)
    elif role in _CB11_ARM_ROLES:
        if isinstance(values, str) and values.strip().lower() == "pairs":
            return out
        items = cb11_arm_items(values, attr)
        if items is not None:
            out["values"] = items
    return out


def cb11_filter_parts(values: Any, attr: Any) -> Optional[tuple]:
    """A CB-11 filter as ('in', [items]) or ('cmp', op, rhs) on ``attr``; None for other forms."""
    if not (isinstance(values, str) and isinstance(attr, str)):
        return None
    rest = _starts_with_attr(_cb11_predicate(attr, values), attr)
    if rest is None:
        return None
    m = re.match(r"^IN\s+(\{.*\})$", rest, re.I)
    if m:
        items = split_set(m.group(1))
        return ("in", items) if items is not None else None
    m = re.match(r"^(<=|>=|!=|=|<|>)\s*(.+)$", rest)
    if m and not re.search(r"\s(OR|AND|v|\^)\s", m.group(2)):
        return ("cmp", m.group(1), m.group(2).strip())
    return None


def _norm_condition_values(values: Any, cols: ColumnIndex) -> str:
    if values is None:
        return ""
    s = re.sub(r"\s+", " ", str(values)).strip()
    s = s.replace("Þ", THORN)
    s = re.sub(r"\s+v\s+", " OR ", s)
    s = s.replace(" ^ ", " AND ")
    s = canonical_arm_tokens(s)

    def canon_item(item: str) -> str:
        item = item.strip().strip('"\'')
        item = re.sub(r"\b(True|False|TRUE|FALSE)\b", lambda m: m.group().lower(), item)
        item = re.sub(r"^(<=|>=|!=|==|=|<|>|≥|≤)\s*", lambda m: _CMP_CANON.get(m.group(1), m.group(1)) + " ", item)
        item = re.sub(r"\s+", " ", item).strip()
        return re.sub(r"(-?\d+\.\d+|-?\d+)", lambda m: fmt_number(float(m.group())), item)

    if s.startswith("{") and s.endswith("}"):
        items = [canon_item(x) for x in s[1:-1].split(",")]
        return "{" + ", ".join(sorted(items)) + "}"
    for op in (" OR ", " AND "):             # conjunct/disjunct order is not meaningful
        if op in s and "(" not in s:
            return op.join(sorted(canon_item(x) for x in s.split(op)))
    return canon_item(s)


def normalize_conditions(value: Any, cols: ColumnIndex) -> Any:
    from .codebook import _alias

    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().upper() in ("", NA, "[]", "NONE"):
            return []
        return ["text:" + re.sub(r"\s+", " ", value.strip().lower())]
    if isinstance(value, dict):
        value = [value]

    def attr_of(a: Any) -> str:
        if isinstance(a, list):
            return ", ".join(sorted(canonical_expr(x, cols) for x in a))
        return canonical_expr(a, cols) if a is not None else ""

    out = []
    items = list(value)
    while items:
        c = items.pop(0)
        if isinstance(c, dict) and isinstance(c.get("cross"), list):          # CB-13 crossed units
            members = [m for m in c["cross"] if isinstance(m, dict)]
            out.append(_cross_marker([_unit_change(m, cols)[0] if _role(m) == "unit-change"
                                      else attr_of(m.get("attr")) for m in members]))
            items = members + items
            continue
        if not isinstance(c, dict):
            out.append("text:" + str(c).strip().lower())
            continue
        role = _role(c)
        if role in ("cross-product", "cross"):                                 # legacy crossed units
            attrs = c.get("attr") if isinstance(c.get("attr"), list) else [c.get("attr")]
            out.append(_cross_marker([attr_of(a) for a in attrs]))
            continue
        if role == "unit-change":                                              # CB-09 column + grain
            attr_r, vals = _unit_change(c, cols)
        else:
            c = cb11_condition(c)                                              # CB-11 predicates
            attr_r = attr_of(c.get("attr"))
            v = c.get("values")
            each = cb11_each(v) if role in _CB11_GROUP_ROLES else None
            if role.startswith("contrast-arm"):
                vals = "*"                                                     # V5
            elif each is not None:
                vals = f"EACH({canonical_expr(each[0], cols)})" + (f" AS {each[1]}" if each[1] else "")
            elif role == "filter" and isinstance(v, str) and v.strip():
                node = canonicalize(parse_expr(canonical_arm_tokens(v.replace("Þ", THORN)), cols))
                vals = _norm_condition_values(v, cols) if isinstance(node, Text) else node.render()
            else:
                vals = _norm_condition_values(v, cols)
        out.append("|".join((attr_r, role, vals,
                             str(bool(c.get("ordered", False))).lower())))
    return sorted(out)


_TIME_GRAINS = {"hour": "hour", "hourly": "hour", "day": "day", "daily": "day", "date": "day",
                "week": "week", "weekly": "week", "month": "month", "monthly": "month"}


def _role(c: dict) -> str:
    from .codebook import _alias
    return _alias("conditions", str(c.get("role", "")).strip())


def _cross_marker(attrs: list[str]) -> str:
    return f"{', '.join(sorted(attrs))}|cross|each|false"


def _time_grain(c: dict, cols: ColumnIndex) -> tuple[Node, Optional[str]]:
    """(unit attribute node, grain or None) of a unit-change condition (CB-09)."""
    node = canonicalize(parse_expr(c.get("attr"), cols)) if c.get("attr") is not None else Name("")
    grain = None
    if isinstance(node, Func) and len(node.args) == 1 and node.name.lower() in _TIME_GRAINS:
        grain, node = _TIME_GRAINS[node.name.lower()], node.args[0]
    raw = re.sub(r"\s+", " ", str(c.get("values") or "")).strip().lower()
    word = re.sub(r"^(each|per|by|every)\s+", "", raw)
    if word in _TIME_GRAINS:
        grain = _TIME_GRAINS[word]
    return node, grain


def _unit_change(c: dict, cols: ColumnIndex) -> tuple[str, str]:
    """CB-09: a unit-change is a time column plus a grain in {hour, day, week, month};
    WEEK(ts) / 'each week' / 'weekly' all reduce to (ts, week). Non-time units keep their values."""
    node, grain = _time_grain(c, cols)
    return node.render(), grain or _norm_condition_values(c.get("values"), cols)


_UNSPECIFIED = {"Þ", THORN, "underspecified", "unspecified"}


def _norm_vars(v: Any, cols: ColumnIndex) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        s = v.strip()
        if not s or s.upper() == NA:
            return []
        v = [s]
    out = []
    for x in v:
        s = str(x).strip()
        if not s:
            continue
        out.append(THORN if s in _UNSPECIFIED else canonical_expr(s, cols))
    return sorted(out)


_NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "single": "1"}
_NAME_STOPWORDS = {"model", "models", "test", "the", "a", "an", "of", "with", "for"}


_NAMED_TESTS = [(re.compile(p), key) for p, key in (
    (r"spearman", "spearman"), (r"kendall", "kendall"), (r"pearson", "pearson"),
    (r"kruskal|kruscal", "kruskal wallis"), (r"chi[-\s_]?sq|chi2|chi[-\s]square", "chi squared"),
    (r"mann[-\s_]?whitney", "mann whitney"), (r"wilcoxon", "wilcoxon"), (r"\bsign[-_ ]test|^sign$", "sign"),
    (r"dip\b|hartigan", "dip"), (r"\bhill\b", "hill estimator"),
    (r"rank[-_ ]compare|brunner", "mann whitney"))]


_COUNT_WORDS = {"one": 1, "single": 1, "1": 1, "two": 2, "2": 2, "three": 3, "3": 3}


def _model_family_key(low: str) -> Optional[str]:
    """Mixtures / HMMs / single-distribution fits: '<family>:<k>'."""
    words = re.split(r"[^a-z0-9]+", low)
    k = next((_COUNT_WORDS[w] for w in words if w in _COUNT_WORDS), None)
    if re.search(r"hidden markov|\bhmm\b|regime|markov[- ]switching", low):
        return f"hmm:{k or '?'}"
    if re.search(r"mixture|component|\bem\b", low):
        return f"mixture:{k or '?'}"
    if re.search(r"lognormal|log-normal|logarithmic|logramithic|gaussian|normal", low) and (k == 1 or "single" in low):
        return "mixture:1"
    return None


def model_name_key(name: str) -> str:
    """Order- and punctuation-insensitive model name: 'two-component mixture model' and
    'two component mixture model' match, as do 'hidden markov model two regime' and
    'two-regime hidden Markov model'. Named tests reduce to their name
    ('Spearman Rank Test' = 'spearman correlation')."""
    low = name.lower()
    for pattern, key in _NAMED_TESTS:
        if pattern.search(low):
            return key
    fam = _model_family_key(low)                       # V8: family + component / regime count
    if fam:
        return fam
    words = re.split(r"[^a-z0-9]+", low)
    words = {_NUMBER_WORDS.get(w, w) for w in words if w and w not in _NAME_STOPWORDS}
    return " ".join(sorted(words))


_PARAM_COUNT_KEYS = ("k", "states", "components", "n_components", "regimes", "n_states")


def _model_count(m: dict, names: list[str]) -> Optional[int]:
    params = m.get("params") if isinstance(m.get("params"), dict) else {}
    for key in _PARAM_COUNT_KEYS:
        v = params.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
    for n in names:
        words = re.split(r"[^a-z0-9]+", n.lower())
        k = next((_COUNT_WORDS[w] for w in words if w in _COUNT_WORDS), None)
        if k is not None:
            return k
    if any(_SINGLE_FIT.search(n.lower()) and not re.search(r"mixture|component|regime|markov", n.lower())
           for n in names):
        return 1                      # a single fitted distribution is a one-component mixture (CB-07, F09)
    return None


_SINGLE_FIT = re.compile(r"lognormal|log-normal|logarithmic|logramithic|gaussian|\bnormal\b")


def normalize_models(value: Any, cols: ColumnIndex) -> Any:
    """CB-07: ``[{family, params, outcome[], predictors[], spec[]}]``.

    Compared on family, component / state count (latent-structure families only),
    outcome and predictors; ``spec`` and other ``params`` are not scored. Legacy
    ``{assumptions, outcomes, predictors}`` entries are read through the same family
    table (``codebook.model_family``). The test rule is applied to every side: tests
    keep their tested variables in ``outcome`` and have no predictors (groupings live in
    ``conditions``); symmetric tests compare their variables as a set.
    """
    from .codebook import test_display

    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if s.upper() in ("", NA, "[]", "NONE"):
            return []
        return ["text:" + re.sub(r"\s+", " ", s.lower())]
    if isinstance(value, dict):
        value = [value]
    out = []
    for m in value:
        if not isinstance(m, dict):
            out.append("text:" + str(m).strip().lower())
            continue
        names = _model_names(m)
        family, kind, count, _ = _resolve_model(m, model_name_key(test_display(names[0])) if names else None)
        outcome = _norm_vars(m.get("outcome", m.get("outcomes", m.get("outcoumes"))), cols)
        predictors = _norm_vars(m.get("predictors"), cols)
        outcome, predictors = _test_rule(kind, outcome, predictors)
        outcome = sorted(outcome) if kind == "symmetric" else outcome
        out.append(json.dumps({"family": family, "k": count, "outcome": outcome, "predictors": predictors},
                              ensure_ascii=False))
    return sorted(out)


def _model_names(m: dict) -> list[str]:
    names = []
    for k in ("family", "model", "model_class", "model_name", "name"):
        if m.get(k):
            names.append(str(m[k]))
    a = m.get("assumptions") or []
    names.extend([a] if isinstance(a, str) else [str(x) for x in a])
    return [n for n in names if n.strip()]


def _resolve_model(m: dict, fallback: Optional[str]) -> tuple[Optional[str], Optional[str], Optional[int], list[str]]:
    """(family, kind, component/state count, names not used for the family)."""
    from .codebook import MODEL_FAMILIES, model_family

    names = _model_names(m)
    family, used = None, None
    for i, n in enumerate(names):
        f = model_family(n)
        if f:
            family, used = f, i
            break
    if family is None and names:
        family, used = fallback, 0
    kind = MODEL_FAMILIES.get(family or "")
    count = _model_count(m, names) if kind == "latent" else None
    skip = {used} | ({0} if m.get("family") else set())
    rest = [n for i, n in enumerate(names) if i not in skip]
    return family, kind, count, rest


def _test_rule(kind: Optional[str], outcome: list, predictors: list) -> tuple[list, list]:
    """CB-07: tests keep tested variables in outcome and have no predictors."""
    if kind == "symmetric":
        merged = list(dict.fromkeys([*outcome, *predictors]))
        return [x for x in merged if x != THORN], []
    if kind == "one-sample":
        return outcome or predictors, []
    if kind in ("group", "comparison"):
        return outcome, []
    return outcome, predictors


# ── Canonical display forms (what extractors emit) ────────────────────────────
#
# ``normalize`` returns comparison keys; the functions below return values in the
# standardized vocabulary, written in the human code syntax, for extractor output,
# LLM prompts and worked examples. ``normalize(x) == normalize(display_form(x))``.


def render_display(node: Node, nested: bool = False) -> str:
    """Human-code rendering: no redundant parentheses, set/list order kept, log1p lowercase."""
    r = render_display
    if isinstance(node, Func):
        name = "log1p" if node.name == "LOG1P" else node.name
        return f"{name}({', '.join(r(a) for a in node.args)})"
    if isinstance(node, BinOp):
        if node.op == "~":
            return f"{r(node.lhs)} ~ {r(node.rhs)}"
        txt = f"{r(node.lhs, True)} {node.op} {r(node.rhs, True)}"
        return f"({txt})" if nested else txt
    if isinstance(node, Where):
        txt = f"{r(node.expr, True)} WHERE {r(node.pred)}"
        return f"({txt})" if nested else txt
    if isinstance(node, Cmp):
        return f"{r(node.lhs)} {node.op} {r(node.rhs)}"
    if isinstance(node, BoolOp):
        return f" {node.op} ".join(f"({r(i)})" if isinstance(i, BoolOp) else r(i) for i in node.items)
    if isinstance(node, Not):
        return f"NOT {r(node.item, True)}"
    if isinstance(node, SetLit):
        return "{" + ", ".join(r(i) for i in node.items) + "}"
    if isinstance(node, ListLit):
        return ", ".join(r(i) for i in node.items)
    if isinstance(node, Text):
        return node.raw
    if isinstance(node, Str):
        q = "'" if '"' in node.value else '"'
        return f"{q}{node.value}{q}"
    return node.render()


def display_expr(value: Any) -> Any:
    """Canonical expression in display form; prose and non-strings pass through."""
    if not isinstance(value, str):
        return value
    s = value.strip()
    if s in ("Þ", THORN):
        return THORN
    if s in ("", NA):
        return value
    node = parse_expr(value)
    if isinstance(node, Text):
        return value
    canon = canonicalize(node)
    if canon == node and not _UNIT_COUNT.search(value):
        return value          # nothing to rewrite: keep the original spelling (e.g. hyphenated names)
    return render_display(canon)


_UNIT_COUNT = re.compile(r"\bCOUNT\(\s*(?!\*)[\w\-]+\s*\)", re.I)   # COUNT(jobs), COUNT(host-hours) → COUNT(*)


def _display_vars(v: Any) -> list:
    if v is None:
        return []
    if isinstance(v, str):
        s = v.strip()
        if not s or s.upper() == NA:
            return []
        v = [s]
    return [THORN if str(x).strip() in _UNSPECIFIED else display_expr(str(x).strip())
            for x in v if str(x).strip()]


def canonical_models(value: Any) -> Any:
    """Legacy ``{assumptions, outcomes, predictors}`` → ``{family, params, outcome, predictors, spec}`` (CB-07)."""
    from .codebook import test_display

    value = decode_json(value)
    if isinstance(value, str) and value.strip().upper() in ("", NA, "[]", "NONE"):
        return []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return value
    out = []
    for m in value:
        if not isinstance(m, dict):
            out.append(m)
            continue
        names = _model_names(m)
        fallback = re.sub(r"[^a-z0-9]+", "_", test_display(names[0]).lower()).strip("_") if names else None
        family, kind, count, rest = _resolve_model(m, fallback)
        params = dict(m["params"]) if isinstance(m.get("params"), dict) else {}
        if count is not None and not any(k in params for k in _PARAM_COUNT_KEYS):
            params["states" if family == "hidden_markov_model" else "k"] = count
        outcome, predictors = _test_rule(kind, _display_vars(m.get("outcome", m.get("outcomes", m.get("outcoumes")))),
                                         _display_vars(m.get("predictors")))
        spec = list(m["spec"]) if isinstance(m.get("spec"), list) else []
        out.append({"family": family, "params": params, "outcome": outcome, "predictors": predictors,
                    "spec": spec + [n for n in rest if n not in spec]})
    return out


def _display_condition(c: Any) -> Any:
    from .codebook import _alias

    if not isinstance(c, dict):
        return c
    if isinstance(c.get("cross"), list):
        return {"cross": [_display_condition(m) for m in c["cross"]]}
    out = dict(c)
    role = _alias("conditions", str(c.get("role", "")).strip())
    attr = c.get("attr")
    if role == "unit-change" and isinstance(attr, str):
        node, grain = _time_grain(c, ColumnIndex())
        out["attr"] = render_display(node)
        if grain:
            out["values"] = grain
    elif isinstance(attr, str):
        out = cb11_condition(out)                       # CB-11 predicate syntax, on the raw attr
        out["attr"] = display_expr(attr)
    if role.startswith("contrast-arm") and isinstance(out.get("values"), str):
        out["values"] = canonical_arm_tokens(out["values"])
    v = out.get("values")
    if isinstance(v, str):
        out["values"] = _display_booleans(v)
    elif isinstance(v, list):
        out["values"] = [_display_booleans(x) if isinstance(x, str) else x for x in v]
    return out


_QUOTED = re.compile(r"(\"[^\"]*\"|'[^']*')")
_BOOL = re.compile(r"\b(true|false)\b", re.I)


def _display_booleans(s: str) -> str:
    """Boolean literals outside quoted strings as True / False (``canonicalize`` does the same)."""
    return "".join(p if _QUOTED.fullmatch(p) else _BOOL.sub(lambda m: m.group(1).capitalize(), p)
                   for p in _QUOTED.split(s))


def canonical_conditions(value: Any) -> Any:
    """Legacy cross-product → ``{"cross": [...]}``; unit-change as column + grain; ALL / COMPLEMENT arms."""
    from .codebook import _alias

    value = decode_json(value)
    if isinstance(value, str) and value.strip().upper() in ("", NA, "[]", "NONE"):
        return []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return value

    def role(c):
        return _alias("conditions", str(c.get("role", "")).strip()) if isinstance(c, dict) else ""

    consumed: set[int] = set()
    cross_at: dict[int, dict] = {}
    for i, c in enumerate(value):
        if role(c) in ("cross-product", "cross") and isinstance(c.get("attr"), list):
            members = []
            for a in c["attr"]:
                j = next((k for k, m in enumerate(value) if k not in consumed and k != i
                          and role(m) == "unit-change" and m.get("attr") == a), None)
                if j is None:     # legacy codes always list the members; synthesize only as a fallback
                    members.append({"attr": a, "role": "unit-change", "values": "each", "ordered": False})
                else:
                    consumed.add(j)
                    members.append(value[j])
            consumed.add(i)
            cross_at[i] = {"cross": [_display_condition(m) for m in members]}
    out = []
    for i, c in enumerate(value):
        if i in cross_at:
            out.append(cross_at[i])
        elif i not in consumed:
            out.append(_display_condition(c))
    return out
