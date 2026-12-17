"""Are ``qty.type`` and ``event.partition`` derivable from the other fields?

Plan rev. 2 deferred verifying these two fields until this was known: if they were
functions of the other fields, two references that agree on every other field would agree on
them as well. This report lists the pairs of NL references for which that fails (the evidence
that they carry information of their own). On the 36 references it is untestable (no two agree
on every other field), so verify-v7 checks them directly (``verifier.check_types``).

    python -m campsite.campsite_lib.extract.verify.derivability [--out PATH]
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Optional

from .reference import Reference, load_nl_references

TARGETS = ("qty.type", "event.partition")
IGNORED = ("ref.type",)          # descriptive, like the targets


def _canon(v) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def derivability(refs: dict[str, Reference], targets=TARGETS) -> dict:
    out = {}
    js = {h: r.to_json() for h, r in refs.items()}
    for t in targets:
        others = sorted({f for j in js.values() for f in j} - {t} - set(IGNORED) - set(targets))
        buckets: dict[str, list[str]] = {}
        for h, j in sorted(js.items()):
            buckets.setdefault(_canon({f: j.get(f) for f in others}), []).append(h)
        conflicts = []
        for hs in buckets.values():
            for a, b in combinations(hs, 2):
                if _canon(js[a].get(t)) != _canon(js[b].get(t)):
                    conflicts.append({"pair": [a, b], t: [js[a].get(t), js[b].get(t)]})
        out[t] = {"references": len(js), "groups_sharing_other_fields": sum(len(h) > 1 for h in buckets.values()),
                  "conflicting_pairs": conflicts,
                  # None: no two references share the other fields, so the data cannot tell
                  "derivable_on_this_data": (not conflicts) if any(len(h) > 1 for h in buckets.values()) else None,
                  "note": "" if any(len(h) > 1 for h in buckets.values()) else
                  "untestable: no two references agree on all other fields"}
    return out


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    rep = derivability(load_nl_references())
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
