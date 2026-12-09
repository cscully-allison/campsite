"""AST dataclasses for the hypothesis intermediate representation.

Corresponds to the maximal grammar in grammar_specs/grammar.peg.
"""

from dataclasses import dataclass, field
from typing import Union, Literal, Optional


# ---------- Constants ----------
@dataclass
class Const:
    type: Literal["const"] = "const"
    value: Union[int, float, str, tuple] = 0


ConstValue = Union[int, float, str, tuple]


# ---------- Unspecified (ᚦ) ----------
@dataclass
class Unspecified:
    """Intentionally unspecified part of a hypothesis (ᚦ)."""
    type: Literal["unspecified"] = "unspecified"


# ---------- Error Handling ----------
@dataclass
class ErrorNode:
    type: Literal["error"] = "error"
    boundary: str = "event"
    message: str = ""
    text: str = ""
    start: int = 0
    end: int = 0


# ---------- Predicates ----------
@dataclass
class Predicate:
    """Predicate in a WHERE clause or condition block."""
    type: Literal["predicate"] = "predicate"
    kind: Literal["comparison", "conjunction", "disjunction", "negation", "set", "range"] = "comparison"
    attr: Union[str, "PredRef"] = ""
    comparator: str = "="
    value: "PredRef" = 0
    lhs: Optional[Union["Predicate", "PredicateRef"]] = None
    rhs: Optional[Union["Predicate", "PredicateRef"]] = None


# ---------- Partition variables ----------
@dataclass(unsafe_hash=True)
class PartitionVar:
    """Named partition variable introduced by AS $name."""
    type: Literal["partition_var"] = "partition_var"
    name: str = ""


# ---------- Variables ----------
@dataclass(unsafe_hash=True)
class AttrVar:
    type: Literal["attr"] = "attr"
    name: str = ""


@dataclass(unsafe_hash=True)
class ConstVar:
    type: Literal["const"] = "const"
    value: ConstValue = 0


Var = Union[AttrVar, ConstVar, PartitionVar]


# ---------- Grouping keys ----------
@dataclass
class GroupingKey:
    """A grouping key: a bare attribute or a temporal/binning function applied to one."""
    type: Literal["grouping_key"] = "grouping_key"
    attr: str = ""
    func: Optional[str] = None    # WEEK, MONTH, DAY_OF_WEEK, QUARTILE, DECILE, BIN, etc.
    args: list = field(default_factory=list)   # extra const args, e.g. BIN(attr, 10)


# ---------- Referents ----------
@dataclass
class SetReferent:
    """A set referent: { val1, val2, ... }"""
    type: Literal["set_referent"] = "set_referent"
    items: list = field(default_factory=list)   # list of Const or FuncCall


# ---------- Statistical model ----------
@dataclass
class Model:
    """Structured statistical model: ident([predictors], [outcomes])."""
    type: Literal["model"] = "model"
    ident: str = ""
    predictors: list = field(default_factory=list)   # list[Union[AttrVar, FuncCall, Unspecified]]
    outcomes: list = field(default_factory=list)     # list[Union[AttrVar, FuncCall, Unspecified]]


# ---------- Expressions ----------
@dataclass
class FuncCall:
    type: Literal["func"] = "func"
    name: str = ""
    args: list = field(default_factory=list)


@dataclass
class BinaryExpr:
    type: Literal["binary"] = "binary"
    lhs: "Expr" = None
    op: Literal["+", "-", "*", "/"] = "+"
    rhs: "Expr" = None


@dataclass
class ConditionedExpr:
    """Expression conditioned on a predicate: expr WHERE predicate."""
    type: Literal["conditioned_expr"] = "conditioned_expr"
    expr: "Expr" = None
    predicate: Union[Predicate, "PredicateRef", ErrorNode] = None


@dataclass
class UnitSeries:
    """Aggregated series broken down by a grouping key: func(expr) BY EACH(key) [X EACH(key)]."""
    type: Literal["unit_series"] = "unit_series"
    func_call: "FuncCall" = None
    grouping: list = field(default_factory=list)   # list of GroupingKey


@dataclass
class Extract:
    """Extraction of a quantity from a model: extract_type(model)."""
    type: Literal["extract"] = "extract"
    extract_type: str = ""       # e.g. "p_value", "expectation", "confidence_interval"
    model: Optional["Model"] = None


# ---------- Binding references ----------
@dataclass
class SubjectRef:
    """Reference to a bound subject: @s.name."""
    type: Literal["subject_ref"] = "subject_ref"
    name: str = ""


@dataclass
class ExprRef:
    """Reference to a bound expression: @e.name."""
    type: Literal["expr_ref"] = "expr_ref"
    name: str = ""


@dataclass
class PredicateRef:
    """Reference to a bound predicate: @p.name."""
    type: Literal["predicate_ref"] = "predicate_ref"
    name: str = ""


Expr = Union[
    AttrVar, ConstVar, PartitionVar, FuncCall, BinaryExpr,
    Extract, UnitSeries, ConditionedExpr, SubjectRef, ExprRef, ErrorNode
]


# ---------- Predicate value types ----------
PredRef = Union[ConstValue, AttrVar, ConstVar, PartitionVar, FuncCall, BinaryExpr, Extract]


# ---------- Distribution quantity ----------
@dataclass
class DistributionQuantity:
    """Quantity wrapped in a named probability distribution: NORMAL(expr), BETA(expr), etc."""
    type: Literal["distribution"] = "distribution"
    dist_name: str = "Distribution"
    expr: Expr = None


# ---------- Estimands ----------
@dataclass
class Expectation:
    """Expectation estimand E[expr]."""
    type: Literal["expectation"] = "expectation"
    expr: Expr = None


@dataclass
class Contrast:
    """Contrast between two expectations."""
    type: Literal["contrast"] = "contrast"
    lhs: Union[Expectation, ErrorNode] = None
    op: Literal["+", "-", "*", "/"] = "-"
    rhs: Union[Expectation, ErrorNode] = None


Estimand = Union[Contrast, Expectation, ErrorNode]

# ---------- Quantities ----------
Quantity = Union[DistributionQuantity, Estimand, Expr, ErrorNode]


# ---------- Partitions ----------
@dataclass
class PartitionPred:
    """Condition restricting which groups participate in a partition."""
    type: Literal["partition_pred"] = "partition_pred"
    comparator: str = "="
    value: PredRef = None


@dataclass
class EachPartition:
    """Partition enumerating each group: EACH(grouping_key) [AS $var] [WHERE predicate]."""
    type: Literal["each_partition"] = "each_partition"
    grouping_key: GroupingKey = None
    var: Optional[PartitionVar] = None
    pred: Optional[Predicate] = None


@dataclass
class PairsPartition:
    """Pairwise partition: PAIRS(grouping_key) AS ($a, $b) [WHERE predicate]."""
    type: Literal["pairs_partition"] = "pairs_partition"
    grouping_key: GroupingKey = None
    lhs_var: PartitionVar = None
    rhs_var: PartitionVar = None
    pred: Optional[Predicate] = None


@dataclass
class CrossPartition:
    """Cartesian product of two partitions (X operator)."""
    type: Literal["cross_partition"] = "cross_partition"
    lhs: "PartitionType" = None
    rhs: "PartitionType" = None


# Legacy simple partition node kept for parse recovery compatibility
@dataclass
class Partition:
    """Simple single-attribute partition (legacy / recovery node)."""
    type: Literal["partition"] = "partition"
    attr: str = ""
    pred: Optional[PartitionPred] = None


PartitionType = Union[EachPartition, PairsPartition, Partition, CrossPartition]


# ---------- Named bindings (LET...IN) ----------
@dataclass
class SubjectBinding:
    type: Literal["subject_binding"] = "subject_binding"
    name: str = ""
    subject: Expr = None


@dataclass
class ExprBinding:
    type: Literal["expr_binding"] = "expr_binding"
    name: str = ""
    expr: Expr = None


@dataclass
class PredicateBinding:
    type: Literal["predicate_binding"] = "predicate_binding"
    name: str = ""
    predicate: Predicate = None


Binding = Union[SubjectBinding, ExprBinding, PredicateBinding]


@dataclass
class BoundHypothesis:
    """Hypothesis with named LET bindings: LET bindings IN hypothesis_body."""
    type: Literal["bound_hypothesis"] = "bound_hypothesis"
    bindings: list = field(default_factory=list)   # list of Binding
    body: "Hypothesis" = None


# ---------- Events ----------
@dataclass
class Comparison:
    """Core event: quantity comparator referent."""
    type: Literal["comparison"] = "comparison"
    quantity: Quantity = None
    comparator: str = "="   # "ᚦ" when unspecified; "BETWEEN" or "IN" for range/set
    referent: Union[Const, FuncCall, Unspecified, SetReferent, ErrorNode] = None


Event = Union[Comparison, ErrorNode]


# ---------- Top-level ----------
@dataclass
class Hypothesis:
    type: Literal["hypothesis"] = "hypothesis"
    event: Event = None
    across_partition: Optional[PartitionType] = None
    within_partition: Optional[PartitionType] = None


# ---------- Clauses ----------
@dataclass
class Clause:
    """A top-level span of the hypothesis text: one LET binding, the event, or a scope."""
    type: Literal["clause"] = "clause"
    kind: Literal["binding", "event", "across", "within"] = "event"
    name: Optional[str] = None   # binding name (@s.x / @e.x / @p.x) for kind="binding"
    start: int = 0
    end: int = 0
    text: str = ""


# ---------- Comments ----------
@dataclass
class Comment:
    """A `# ...` or `/* ... */` comment; start/end span the delimiters.

    ``anchor`` is the index into ``ParseResult.clauses`` the comment describes
    (None for hypothesis-level notes, ``scope="hypothesis"``).
    """
    type: Literal["comment"] = "comment"
    kind: Literal["line", "block"] = "line"
    text: str = ""
    start: int = 0
    end: int = 0
    scope: Literal["clause", "hypothesis"] = "clause"
    anchor: Optional[int] = None


# ---------- Parse Result ----------
@dataclass
class ParseResult:
    """Result of parsing a hypothesis string."""
    hypothesis: Union[Hypothesis, BoundHypothesis] = None
    errors: list = field(default_factory=list)   # list of ErrorNode
    comments: list = field(default_factory=list)  # list of Comment
    clauses: list = field(default_factory=list)   # list of Clause

    @property
    def is_partial(self) -> bool:
        return len(self.errors) > 0


# ---------- Constants ----------
VALID_COMPARATORS = frozenset(["=", ">", "<", ">=", "<=", "!=", "BETWEEN", "IN", "ᚦ"])

FUNC_NAMES = frozenset([
    "AVG", "MAX", "MIN", "SUM", "COUNT",
    "MEDIAN", "VARIANCE", "STDDEV",
    "CORR", "PERCENTILE", "QUANTILE", "CI",
])

GROUPING_FUNCS = frozenset(["WEEK", "MONTH", "DAY_OF_WEEK", "QUARTILE", "DECILE", "BIN"])

FIELD_OPS = frozenset(["+", "-", "*", "/"])

COLLAPSING_AGGREGATES = frozenset(["AVG", "MEAN", "MEDIAN", "SUM", "COUNT", "MIN", "MAX"])
UNCERTAINTY_FUNCS = frozenset(["STDDEV", "VARIANCE", "CI"])
