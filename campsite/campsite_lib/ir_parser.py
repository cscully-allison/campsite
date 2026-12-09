"""IR Parser — converts maximal-grammar hypothesis strings to AST.

The Lark grammar is loaded from grammar_specs/grammar_maximal.lark so that
grammar changes do not require touching this file.
"""

import re
from pathlib import Path

from lark import Lark, Transformer, v_args, UnexpectedInput

from .ir_ast import (
    Hypothesis, BoundHypothesis, SubjectBinding, ExprBinding, PredicateBinding,
    Comparison, Unspecified,
    DistributionQuantity,
    Expectation, Contrast,
    Predicate,
    Const, SetReferent,
    AttrVar, ConstVar, PartitionVar,
    BinaryExpr, FuncCall, ConditionedExpr, Extract, UnitSeries,
    GroupingKey, Model,
    Partition, PartitionPred, EachPartition, PairsPartition, CrossPartition,
    SubjectRef, ExprRef, PredicateRef,
    ErrorNode, ParseResult, Comment, Clause,
    VALID_COMPARATORS,
)

_GRAMMAR_PATH = Path(__file__).parent / "grammar_specs" / "grammar_maximal.lark"
_GRAMMAR_TEXT = _GRAMMAR_PATH.read_text(encoding="utf-8")


@v_args(inline=True)
class HypothesisTransformer(Transformer):
    """Transform Lark parse tree nodes into IR AST dataclasses."""

    # ── Top-level hypothesis ──────────────────────────────────────────────

    def hypothesis(self, item):
        return item

    def hypothesis_body(self, item):
        return item

    def hyp_plain(self, event):
        return Hypothesis(event=event)

    def hyp_across(self, event, partition):
        return Hypothesis(event=event, across_partition=partition)

    def hyp_within(self, event, partition):
        return Hypothesis(event=event, within_partition=partition)

    def hyp_across_within(self, event, across, within):
        return Hypothesis(event=event, across_partition=across, within_partition=within)

    # ── LET … IN bindings ────────────────────────────────────────────────

    def bound_hypothesis_node(self, bindings, body):
        return BoundHypothesis(bindings=bindings, body=body)

    def binding_list_node(self, *bindings):
        return list(bindings)

    def subject_binding_node(self, name, subject):
        return SubjectBinding(name=str(name), subject=subject)

    def expr_binding_node(self, name, expr):
        return ExprBinding(name=str(name), expr=expr)

    def predicate_binding_node(self, name, predicate):
        return PredicateBinding(name=str(name), predicate=predicate)

    # ── Partitions ────────────────────────────────────────────────────────

    def partition_chain(self, *items):
        if len(items) == 1:
            return items[0]
        result = items[0]
        for rhs in items[1:]:
            result = CrossPartition(lhs=result, rhs=rhs)
        return result

    def paren_partition(self, inner):
        return inner

    def each_partition_node(self, grouping_key, *rest):
        var = None
        pred = None
        for item in rest:
            if isinstance(item, PartitionVar):
                var = item
            elif isinstance(item, Predicate):
                pred = item
        return EachPartition(grouping_key=grouping_key, var=var, pred=pred)

    def pairs_partition_node(self, grouping_key, lhs_var, rhs_var, *rest):
        pred = rest[0] if rest else None
        return PairsPartition(grouping_key=grouping_key, lhs_var=lhs_var, rhs_var=rhs_var, pred=pred)

    def partition_var_node(self, token):
        name = str(token)[1:]  # strip leading $
        return PartitionVar(name=name)

    def grouping_key_attr(self, attr):
        return GroupingKey(attr=str(attr))

    def grouping_key_func(self, func, attr, *args):
        return GroupingKey(attr=str(attr), func=str(func), args=list(args))

    # ── Events ────────────────────────────────────────────────────────────

    def event_node(self, quantity, comparator, referent):
        return Comparison(quantity=quantity, comparator=comparator, referent=referent)

    def event_unspecified_comparator(self, quantity, _thorn, referent):
        return Comparison(quantity=quantity, comparator="ᚦ", referent=referent)

    def event_unspecified_referent(self, quantity, comparator, _thorn):
        return Comparison(quantity=quantity, comparator=comparator, referent=Unspecified())

    def event_fully_unspecified(self, quantity, _thorn1, _thorn2):
        return Comparison(quantity=quantity, comparator="ᚦ", referent=Unspecified())

    # ── Referents ─────────────────────────────────────────────────────────

    def set_referent_node(self, *items):
        return SetReferent(items=list(items))

    def range_referent_node(self, lo, hi):
        return Const(value=(lo.value if isinstance(lo, Const) else lo,
                            hi.value if isinstance(hi, Const) else hi))

    def plain_referent(self, item):
        return item

    def referent_const(self, val):
        return val

    def referent_func(self, name, *args):
        arg_list = args[0] if args else []
        return FuncCall(name=str(name), args=arg_list)

    def var_list_node(self, *vars_):
        return list(vars_)

    # ── Quantity ──────────────────────────────────────────────────────────

    def distribution_quantity(self, dist_name, expr):
        return DistributionQuantity(dist_name=str(dist_name), expr=expr)

    # ── Unit series ───────────────────────────────────────────────────────

    def unit_series_node(self, name, *rest):
        # rest = [expr_list_or_None, unit_grouping]  when args present
        # rest = [unit_grouping]                     when no args
        if rest and isinstance(rest[-1], list) and all(isinstance(g, GroupingKey) for g in rest[-1]):
            grouping = rest[-1]
            arg_items = rest[:-1]
        else:
            grouping = rest[-1] if rest else []
            arg_items = rest[:-1]
        args = list(arg_items[0]) if arg_items and isinstance(arg_items[0], list) else []
        func_call = FuncCall(name=str(name), args=args)
        return UnitSeries(func_call=func_call, grouping=grouping)

    def unit_grouping_node(self, *factors):
        return list(factors)

    def ugf_node(self, gk):
        return gk

    # ── Model extraction ──────────────────────────────────────────────────

    def extract_node(self, extract_type, model):
        return Extract(extract_type=str(extract_type), model=model)

    def model_node(self, ident, predictor_list, outcome_list):
        return Model(ident=str(ident), predictors=predictor_list, outcomes=outcome_list)

    def model_var_list_node(self, *items):
        return list(items)

    def empty_list_node(self):
        return []

    def model_item_func(self, func_name, var_name):
        return FuncCall(name=str(func_name), args=[AttrVar(name=str(var_name))])

    def model_item_thorn_func(self, _thorn, var_name):
        return FuncCall(name="ᚦ", args=[AttrVar(name=str(var_name))])

    def model_item_var(self, name):
        return AttrVar(name=str(name))

    def model_item_thorn(self, _):
        return Unspecified()

    # ── Predicates ────────────────────────────────────────────────────────

    def disjunction_node(self, *items):
        # items = [conjunction, OR_OP, conjunction, OR_OP, ...] or single conjunction
        if len(items) == 1:
            return items[0]
        result = items[0]
        for i in range(1, len(items), 2):
            result = Predicate(kind="disjunction", lhs=result, rhs=items[i + 1])
        return result

    def conjunction_node(self, *items):
        # items = [negation, AND_OP, negation, AND_OP, ...] or single negation
        if len(items) == 1:
            return items[0]
        result = items[0]
        for i in range(1, len(items), 2):
            result = Predicate(kind="conjunction", lhs=result, rhs=items[i + 1])
        return result

    def negation_node(self, operand):
        return Predicate(kind="negation", lhs=operand)

    def predicate_comparison_node(self, lhs, comparator, value):
        attr = lhs.name if isinstance(lhs, (AttrVar, ExprRef, SubjectRef)) else lhs
        return Predicate(kind="comparison", attr=attr, comparator=comparator, value=value)

    def predicate_set_comparison(self, lhs, comparator, *items):
        attr = lhs.name if isinstance(lhs, (AttrVar, ExprRef, SubjectRef)) else lhs
        return Predicate(kind="set", attr=attr, comparator=comparator,
                         value=SetReferent(items=list(items)))

    def predicate_between(self, lhs, lo, hi):
        attr = lhs.name if isinstance(lhs, (AttrVar, ExprRef, SubjectRef)) else lhs
        lo_val = lo.value if isinstance(lo, Const) else lo
        hi_val = hi.value if isinstance(hi, Const) else hi
        return Predicate(kind="range", attr=attr, comparator="BETWEEN",
                         value=Const(value=(lo_val, hi_val)))

    def paren_predicate(self, pred):
        return pred

    def pred_ref(self, item):
        return item

    def pred_atom(self, item):
        return item

    def pred_attr_var(self, name):
        return AttrVar(name=str(name))

    def pred_expr_chain(self, *items):
        if len(items) == 1:
            return items[0]
        result = items[0]
        for i in range(1, len(items), 2):
            result = BinaryExpr(lhs=result, op=str(items[i]), rhs=items[i + 1])
        return result

    def pred_func_node(self, name, *args):
        arg_list = args[0] if args else []
        return FuncCall(name=str(name), args=arg_list)

    def pred_expr_list_node(self, *exprs):
        return list(exprs)

    # ── Expressions ───────────────────────────────────────────────────────

    def _chain_items(self, items):
        """Build a binary chain, promoting Expectation fop Expectation to Contrast."""
        if len(items) == 1:
            return items[0]
        result = items[0]
        for i in range(1, len(items), 2):
            lhs, op, rhs = result, str(items[i]), items[i + 1]
            if isinstance(lhs, Expectation) and isinstance(rhs, Expectation):
                result = Contrast(lhs=lhs, op=op, rhs=rhs)
            else:
                result = BinaryExpr(lhs=lhs, op=op, rhs=rhs)
        return result

    def expr_chain(self, *items):
        return self._chain_items(items)

    def conditioned_expr(self, subject, predicate):
        return ConditionedExpr(expr=subject, predicate=predicate)

    def plain_expr(self, item):
        return item

    def subject_chain_node(self, *items):
        return self._chain_items(items)

    def subject_ref_node(self, name):
        return SubjectRef(name=str(name))

    def expr_ref_node(self, name):
        return ExprRef(name=str(name))

    def predicate_ref_node(self, name):
        return PredicateRef(name=str(name))

    def paren_group(self, inner):
        return inner

    def func_node(self, name, *args):
        arg_list = args[0] if args else []
        return FuncCall(name=str(name), args=arg_list)

    def star_arg(self):
        return Const(value="*")

    def expr_list_node(self, *exprs):
        return list(exprs)

    # ── Variables and constants ───────────────────────────────────────────

    def attr_var(self, name):
        return AttrVar(name=str(name))

    def const_var(self, value):
        return ConstVar(value=value)

    def const_node(self, value):
        return Const(value=value)

    def boolean(self, b):
        return str(b) == "true"

    def number(self, n):
        return float(n)

    def string(self, s):
        s_str = str(s)
        return s_str[1:-1] if s_str.startswith('"') and s_str.endswith('"') else s_str

    def tuple_val(self, a, b):
        return (float(a), float(b))

    def comparator(self, c):
        return str(c)

    def fop(self, op):
        return str(op)

    def var(self, item):
        return item


# ── Parser singleton ─────────────────────────────────────────────────────

_parser: Lark | None = None


def get_parser() -> Lark:
    global _parser
    if _parser is None:
        _parser = Lark(_GRAMMAR_TEXT, start="start", parser="earley", ambiguity="resolve")
    return _parser


# ── Public API ────────────────────────────────────────────────────────────

def parse_hypothesis(text: str) -> ParseResult:
    """Parse a hypothesis string into an AST with partial recovery on failure."""
    parser = get_parser()
    transformer = HypothesisTransformer()
    blanked, comments = _scan_comments(text)

    clauses = segment_clauses(blanked, text)
    try:
        tree = parser.parse(text)
        hypothesis = transformer.transform(tree)
        result = ParseResult(hypothesis=hypothesis, errors=[])
    except UnexpectedInput as e:
        # Recovery scans raw text, so hand it the comment-free version
        result = _attempt_recovery(blanked, e, clauses)
    except Exception as e:
        err = ErrorNode(boundary="event", message=f"Parse error: {e}", text=text)
        result = ParseResult(hypothesis=Hypothesis(event=err), errors=[err])
    result.clauses = clauses
    result.comments = _anchor_comments(comments, clauses)
    return result


# ── Clause segmentation ───────────────────────────────────────────────────

_WORD_RE = re.compile(r"[A-Za-z_@$][\w.]*")
_BINDING_KINDS = ("SUBJECT", "EXPR", "PREDICATE")


def _top_level_words(text: str):
    """Yield (word, start, end) for identifiers/keywords at bracket depth 0, skipping strings."""
    depth, i, n = 0, 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            j = text.find('"', i + 1)
            i = n if j < 0 else j + 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0:
            m = _WORD_RE.match(text, i)
            if m and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                yield m.group(), m.start(), m.end()
                i = m.end()
                continue
        i += 1


def _is_let_in(text: str, end: int) -> bool:
    """An IN closing LET is not followed by a set-referent ``{`` (``attr IN {..}``)."""
    rest = text[end:].lstrip()
    return not rest.startswith("{") and not rest.startswith("ᚦ")


def _trimmed(blanked: str, raw: str, start: int, end: int, kind: str, name=None) -> Clause:
    seg = blanked[start:end]
    lead = len(seg) - len(seg.lstrip())
    tail = len(seg.rstrip())
    s, e = start + lead, start + max(lead, tail)
    return Clause(kind=kind, name=name, start=s, end=e, text=raw[s:e])


def segment_clauses(blanked: str, raw: str = None) -> list:
    """Split a hypothesis into top-level clauses: LET bindings, the event, ACROSS/WITHIN scopes.

    Works on comment-blanked text (offsets are preserved), so it never fails: it is used
    both for partial-parse recovery and to anchor comments to the clause they describe.
    """
    raw = raw if raw is not None else blanked
    words = list(_top_level_words(blanked))
    clauses = []
    body_start = 0

    if words and words[0][0] == "LET":
        let_end = None
        for w, s, e in words[1:]:
            if w == "IN" and _is_let_in(blanked, e):
                let_end = (s, e)
                break
        if let_end is not None:
            # bindings are separated by top-level ";"
            region_start, region_end = words[0][2], let_end[0]
            depth, cut = 0, [region_start]
            for i in range(region_start, region_end):
                ch = blanked[i]
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth = max(0, depth - 1)
                elif ch == ";" and depth == 0:
                    cut.append(i)
            cut.append(region_end)
            for a, b in zip(cut, cut[1:]):
                a = a + 1 if blanked[a] == ";" else a
                seg = blanked[a:b]
                m = re.match(r"\s*(SUBJECT|EXPR|PREDICATE)\s+(@[spe]\.\w+)", seg)
                if seg.strip():
                    clauses.append(_trimmed(blanked, raw, a, b, "binding", m.group(2) if m else None))
            body_start = let_end[1]

    scope_marks = [(w, s, e) for w, s, e in words if s >= body_start and w in ("ACROSS", "WITHIN")]
    event_end = scope_marks[0][1] if scope_marks else len(blanked)
    clauses.append(_trimmed(blanked, raw, body_start, event_end, "event"))
    for k, (w, s, e) in enumerate(scope_marks):
        nxt = scope_marks[k + 1][1] if k + 1 < len(scope_marks) else len(blanked)
        clauses.append(_trimmed(blanked, raw, s, nxt, w.lower()))
    return clauses


def _anchor_comments(comments: list, clauses: list) -> list:
    """Attach each comment to the clause it describes.

    - a comment inside a clause's span describes that clause (multi-line events);
    - otherwise it describes the next clause (comments precede what they annotate);
    - a trailing comment describes the last clause;
    - block comments that are translator's notes describe the whole hypothesis.
    """
    for c in comments:
        if c.kind == "block" and re.match(r"\s*translator", c.text, re.I):
            c.scope, c.anchor = "hypothesis", None
            continue
        inside = [i for i, cl in enumerate(clauses) if cl.start <= c.start < cl.end]
        if inside:
            c.anchor = inside[0]
            continue
        nxt = [i for i, cl in enumerate(clauses) if cl.start >= c.end]
        c.anchor = nxt[0] if nxt else (len(clauses) - 1 if clauses else None)
    return comments


# ── Comments ──────────────────────────────────────────────────────────────

# String literals are matched first so a "#" or "/*" inside quotes is skipped.
_COMMENT_RE = re.compile(r'"[^"]*"|#[^\n]*|/\*.*?\*/', re.DOTALL)


def _scan_comments(text: str) -> tuple[str, list[Comment]]:
    """Collect comments and return text with them blanked to spaces.

    Blanking preserves length and newlines so error offsets stay valid.
    An unterminated "/*" is left in place and surfaces as a parse error.
    """
    comments = []
    chars = list(text)
    for m in _COMMENT_RE.finditer(text):
        raw = m.group()
        if raw.startswith('"'):
            continue
        if raw.startswith("#"):
            comments.append(Comment(kind="line", text=raw[1:].strip(),
                                    start=m.start(), end=m.end()))
        else:
            comments.append(Comment(kind="block", text=raw[2:-2].strip(),
                                    start=m.start(), end=m.end()))
        for i in range(m.start(), m.end()):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars), comments


# ── Partial recovery ──────────────────────────────────────────────────────

_COMPARATOR_PATTERNS = [
    (">=", re.compile(r">=")),
    ("<=", re.compile(r"<=")),
    ("!=", re.compile(r"!=")),
    ("BETWEEN", re.compile(r"\bBETWEEN\b")),
    ("IN", re.compile(r"\bIN\b")),
    (">", re.compile(r">")),
    ("<", re.compile(r"<")),
    ("=", re.compile(r"(?<!:)=")),
    ("ᚦ", re.compile(r"ᚦ")),
]

_LET_KW = re.compile(r"\bLET\b")
_IN_KW  = re.compile(r"\bIN\b")


def _find_event_comparator(text: str):
    """Find the event-level comparator at bracket/paren depth 0 and LET depth 0.

    Returns (comparator_str, start, end) or None.
    """
    depth = 0
    let_depth = 0  # incremented on LET, decremented on its closing IN
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
            i += 1
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            m = _LET_KW.match(text, i)
            if m:
                let_depth += 1
                i = m.end()
                continue
            if let_depth > 0:
                m = _IN_KW.match(text, i)
                if m:
                    let_depth -= 1
                    i = m.end()
                    continue
            if let_depth == 0:
                for comp_str, pattern in _COMPARATOR_PATTERNS:
                    m = pattern.match(text, i)
                    if m:
                        return (comp_str, m.start(), m.end())
        i += 1
    return None


def _try_parse_segment(text: str, role: str):
    """Try to parse a text segment as a quantity or referent via dummy wrappers."""
    parser = get_parser()
    transformer = HypothesisTransformer()
    text = text.strip()

    if not text:
        err = ErrorNode(boundary=role, message=f"Empty {role}", text=text)
        return err, err

    if role == "quantity":
        try:
            tree = parser.parse(f"{text} > 0")
            result = transformer.transform(tree)
            hyp = result if isinstance(result, (Hypothesis, BoundHypothesis)) else result
            event = hyp.body.event if isinstance(hyp, BoundHypothesis) else hyp.event
            return event.quantity, None
        except Exception as e:
            err = ErrorNode(boundary="quantity", message=f"Parse error: {_first_line(e)}", text=text)
            return err, err

    if role == "referent":
        try:
            tree = parser.parse(f"x > {text}")
            result = transformer.transform(tree)
            hyp = result if isinstance(result, Hypothesis) else result
            event = hyp.event
            return event.referent, None
        except Exception as e:
            err = ErrorNode(boundary="referent", message=f"Parse error: {_first_line(e)}", text=text)
            return err, err

    err = ErrorNode(boundary="event", message=f"Unknown role: {role}", text=text)
    return err, err


def _first_line(e: Exception) -> str:
    return str(e).split("\n")[0]


def _parse_binding(text: str):
    """Parse one binding by wrapping it in a trivial LET."""
    tree = get_parser().parse(f"LET {text} IN x > 0")
    return HypothesisTransformer().transform(tree).bindings[0]


def _parse_scope(kind: str, text: str):
    """Parse an ``ACROSS``/``WITHIN`` clause by attaching it to a trivial event."""
    hyp = HypothesisTransformer().transform(get_parser().parse(f"x > 0 {text}"))
    return hyp.across_partition if kind == "across" else hyp.within_partition


def _attempt_recovery(text: str, original_error: Exception, clauses: list = None) -> ParseResult:
    """Recover clause by clause: bindings, event and scopes are parsed independently.

    A failure in one clause becomes an ErrorNode for that clause only, so LET bindings
    and ACROSS/WITHIN partitions survive an unparseable event (and vice versa).
    """
    clauses = clauses if clauses is not None else segment_clauses(text)
    errors, bindings, scopes = [], [], {}
    event_clause = next(c for c in clauses if c.kind == "event")

    for cl in clauses:
        seg = text[cl.start:cl.end]   # comment-blanked slice (cl.text keeps the raw text)
        if cl.kind == "binding":
            try:
                bindings.append(_parse_binding(seg))
            except Exception as e:
                errors.append(ErrorNode(boundary="binding", message=f"Parse error: {_first_line(e)}",
                                        text=cl.text, start=cl.start, end=cl.end))
        elif cl.kind in ("across", "within"):
            try:
                scopes[cl.kind] = _parse_scope(cl.kind, seg)
            except Exception as e:
                err = ErrorNode(boundary=cl.kind, message=f"Parse error: {_first_line(e)}",
                                text=cl.text, start=cl.start, end=cl.end)
                errors.append(err)
                scopes[cl.kind] = err

    event, event_errors = _recover_event(text[event_clause.start:event_clause.end],
                                         event_clause.start, original_error)
    errors.extend(event_errors)
    body = Hypothesis(event=event, across_partition=scopes.get("across"),
                      within_partition=scopes.get("within"))
    hyp = BoundHypothesis(bindings=bindings, body=body) if any(c.kind == "binding" for c in clauses) else body
    return ParseResult(hypothesis=hyp, errors=errors)


def _recover_event(text: str, offset: int, original_error: Exception):
    """Parse the event alone; on failure split at its top-level comparator."""
    try:
        return HypothesisTransformer().transform(get_parser().parse(text)).event, []
    except Exception:
        pass
    errors = []

    comp_match = _find_event_comparator(text)
    if comp_match is None:
        err = ErrorNode(
            boundary="event",
            message=f"Parse error: {_first_line(original_error)}",
            text=text,
            start=offset,
            end=offset + len(text),
        )
        return err, [err]

    comp_str, comp_start, comp_end = comp_match
    quantity_node, q_err = _try_parse_segment(text[:comp_start], "quantity")
    if q_err:
        q_err.start = offset
        q_err.end = offset + comp_start
        errors.append(q_err)

    referent_node, r_err = _try_parse_segment(text[comp_end:], "referent")
    if r_err:
        r_err.start = offset + comp_end
        r_err.end = offset + len(text)
        errors.append(r_err)

    if comp_str not in VALID_COMPARATORS:
        c_err = ErrorNode(boundary="comparator", message=f"Invalid comparator: {comp_str}",
                          text=comp_str, start=offset + comp_start, end=offset + comp_end)
        errors.append(c_err)

    return Comparison(quantity=quantity_node, comparator=comp_str, referent=referent_node), errors


# ── Serialization ─────────────────────────────────────────────────────────

def hypothesis_to_dict(h) -> dict:
    """Recursively convert an AST node to a JSON-serializable dict."""
    if hasattr(h, "__dataclass_fields__"):
        return {f: hypothesis_to_dict(getattr(h, f)) for f in h.__dataclass_fields__}
    if isinstance(h, list):
        return [hypothesis_to_dict(item) for item in h]
    if isinstance(h, tuple):
        return list(h)
    return h


def parse_result_to_dict(pr: ParseResult) -> dict:
    return {
        "hypothesis": hypothesis_to_dict(pr.hypothesis),
        "errors": [hypothesis_to_dict(e) for e in pr.errors],
        "comments": [hypothesis_to_dict(c) for c in pr.comments],
        "clauses": [hypothesis_to_dict(c) for c in pr.clauses],
    }
