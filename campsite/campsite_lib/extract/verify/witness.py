"""Outcomes and witnesses (verification plan, phase 4; ground rule 2).

Every (artifact, reference, field) gets exactly one ``FieldVerdict``. Every outcome
other than ``abstain`` carries a ``Witness``, the stored record of the evidence (matched
values, the traced call, the relaxation that matched, or the search that found nothing
the chart could carry). An ``abstain`` carries a reason code instead.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional

OUTCOMES = ("realized_asserted", "realized_recoverable", "computed_not_shown", "asserted_unsupported",
            "contradicted", "added", "specialized", "unencoded", "left_open", "abstain")
# ``added`` (v4): the reference marks the field absent (no uncertainty block, qty.model []), leaves
# it open (v6: a specialized slot) or collapses it (v6: propagation), and the chart (witness
# ``where=chart``) or only the script (``where=code_only``) supplies it. Its own drift class, never
# folded into ``contradicted``.
# PRECEDENCE: when several apply to one field (rev. 2). ``specialized`` / ``left_open`` belong to
# open-slot rows (``slot:<field><path>``), kept as evidence; v6 composes them into the field's
# verdict (``verifier.compose_slots``)
PRECEDENCE = ("contradicted", "asserted_unsupported", "added", "realized_asserted", "realized_recoverable",
              "computed_not_shown", "unencoded")
SLOT_OUTCOMES = ("specialized", "left_open", "abstain")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float):
        return round(x, 12)
    if hasattr(x, "item") and callable(x.item):       # numpy scalars
        return _jsonable(x.item())
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    return str(x)


@dataclass(frozen=True)
class Witness:
    kind: str                  # value_match | recompute | lineage | relaxation | call | claim | search | commitment | type
    data: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        blob = json.dumps({"kind": self.kind, "data": _jsonable(self.data)}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {"witness_id": self.id, "kind": self.kind, "data": _jsonable(self.data)}


@dataclass
class FieldVerdict:
    field_id: str
    outcome: str
    witness: Optional[Witness] = None
    reason: str = ""
    detail: str = ""

    def __post_init__(self):
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome!r}")
        if self.outcome == "abstain":
            if not self.reason:
                raise ValueError(f"{self.field_id}: abstain without a reason")
        elif self.witness is None:
            raise ValueError(f"{self.field_id}: {self.outcome} without a witness")
        if self.field_id.startswith("slot:") != (self.outcome in ("specialized", "left_open")) and \
                self.outcome != "abstain":
            raise ValueError(f"{self.field_id}: {self.outcome} (slot rows: specialized | left_open | abstain)")

    def row(self) -> dict:
        return {"field": self.field_id, "outcome": self.outcome, "reason": self.reason or None,
                "witness_id": self.witness.id if self.witness else None, "detail": self.detail[:300] or None}


def abstain(field_id: str, reason: str, detail: str = "") -> FieldVerdict:
    return FieldVerdict(field_id, "abstain", reason=reason, detail=detail)
