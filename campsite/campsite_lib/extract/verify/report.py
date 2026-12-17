"""Phase 6 outputs: tables and analyses derived from the stored verification records.

    python -m campsite.campsite_lib.extract.verify.report results/<run> [--no-nl-ir]

Reads ``verification/verdicts.jsonl`` and ``additions.jsonl`` (written by ``verify.run``),
the NL references and the run's ``ir.txt`` files. It never re-runs a generated script; the
only computation is the extensional NL→IR root comparison on the dataset. Writes to
``results/<run>/verification/``:

  verdict_table.csv / .json  one row per (hyp, cond, ref_source), one column group per field
                             (outcome, abstain reason, witness id); slot rows in ``slots``.
                             A field with no verdict row stays empty (a finding, not a gap).
  nl_ir.jsonl                NL→IR SI-to-SI comparison per (hyp, field), in codebook vocabulary
                             (orientation-aware); qty.root also compared extensionally; the ᚦ diff.
  drift.jsonl                c1 drift attribution per (hyp, field): NL→IR × VIS-vs-IR × VIS-vs-NL.
  report.json                coverage (outcomes and abstain reasons per cond × reference × field),
                             rates as bounds (decided cells as denominator), outcome profiles c1 vs c2,
                             silent vs visible commitments, specialization stages, additions,
                             drift and NL→IR summaries, the phase-7 mutation summary.
  report.md                  the same, as tables.

Only the hypotheses present in ``verdicts.jsonl`` are reported, so a dev-only verification
yields a dev-only report.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from .verifier import VERIFIER_VERSION

REPORT_VERSION = "report-v4"
FIELDS = ("comparator", "ref.type", "ref.value", "qty.type", "qty.root", "conditions", "qty.model",
          "qty.uncertainty.type", "qty.uncertainty.value", "qty.uncertainty.form", "qty.uncertainty.propagation",
          "event.partition")
CODED = ("comparator", "ref.type", "ref.value", "qty.type", "qty.root", "qty.uncertainty.type",
         "qty.uncertainty.value", "qty.uncertainty.form", "qty.uncertainty.propagation", "qty.model",
         "event.partition", "conditions")
REALIZED = {"realized_asserted", "realized_recoverable"}
OUTCOMES = ("realized_asserted", "realized_recoverable", "computed_not_shown", "asserted_unsupported",
            "contradicted", "added", "unencoded", "abstain", "not_applicable")
SLOT_OUTCOMES = ("specialized", "left_open", "abstain")
PAIRS = (("vis_c1", "nl"), ("vis_c2", "nl"), ("vis_c1", "ir"))

# NL→IR × VIS-vs-IR × VIS-vs-NL → attribution (plan, phase 6). Any other combination is its own
# category ("other:<nl_ir>/<vis_ir>/<vis_nl>"), never forced into these rows.
ATTRIBUTION = {
    ("match", "realized", "realized"): "preserved_end_to_end",
    ("differ", "realized", "contradicted"): "drift_at_nl_ir_carried_by_vis",
    ("match", "contradicted", "contradicted"): "drift_at_ir_vis",
    ("differ", "contradicted", "realized"): "vis_recovered_nl_inspect",
    # ``added`` (v4): the reference marks the field absent and the chart / script supplies it
    ("match", "added", "added"): "added_at_ir_vis",
    ("differ", "realized", "added"): "added_at_nl_ir_carried_by_vis",
}


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def _is_slot(r: dict) -> bool:
    return r["field"].startswith("slot:")


# Abstentions that are not verifier gaps: the reference marks the field NA. Reported as their own
# column / class, never as "abstain". (v6: open slots are composed into their field's verdict.)
NOT_GAPS = {"reference_not_applicable": "not_applicable"}


def _kind(r: Optional[dict]) -> Optional[str]:
    """Outcome, with the non-gap abstentions split out."""
    if r is None:
        return None
    if r["outcome"] == "abstain" and r.get("reason") in NOT_GAPS:
        return NOT_GAPS[r["reason"]]
    return r["outcome"]


def _cls(r: Optional[dict]) -> str:
    """Verdict class for drift attribution."""
    k = _kind(r)
    if k is None:
        return "none"
    return "realized" if k in REALIZED else k


def _share(n: int, d: int) -> Optional[float]:
    return round(n / d, 3) if d else None


# ── per-artifact table ────────────────────────────────────────────────────────


def verdict_table(rows: list[dict]) -> list[dict]:
    arts: dict[tuple, dict] = {}
    for r in rows:
        key = (r["hyp"], r["cond"], r["ref_source"])
        a = arts.setdefault(key, {"hyp": key[0], "cond": key[1], "ref_source": key[2], "slots": []})
        if _is_slot(r):
            a["slots"].append({"slot": r["field"][5:], "outcome": r["outcome"], "where": r.get("where"),
                               "reason": r.get("reason"), "witness": r.get("witness_id")})
        else:
            a[r["field"]] = {"outcome": r["outcome"], "reason": r.get("reason"), "witness": r.get("witness_id")}
    return [arts[k] for k in sorted(arts)]


def _table_csv(table: list[dict], path: Path) -> None:
    cols = ["hyp", "cond", "ref_source"] + [f"{f}{s}" for f in FIELDS for s in ("", ".reason", ".witness")] + ["slots"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for a in table:
            row = [a["hyp"], a["cond"], a["ref_source"]]
            for f in FIELDS:
                v = a.get(f) or {}
                row += [v.get("outcome") or "", v.get("reason") or "", v.get("witness") or ""]
            row.append("; ".join(f"{s['slot']}={s['outcome']}" + (f"@{s['where']}" if s.get("where") else "")
                                 + (f"({s['reason']})" if s.get("reason") else "") for s in a["slots"]))
            w.writerow(row)


# ── coverage, bounds, profiles, commitments ───────────────────────────────────


def coverage(rows: list[dict]) -> dict:
    """Outcome counts and abstain reasons per cond × reference × field (slot rows by ``where``)."""
    out: dict = {}
    for r in rows:
        k = f"{r['cond']}/{r['ref_source']}"
        c = out.setdefault(k, {}).setdefault(r["field"], {"outcomes": Counter(), "abstain_reasons": Counter()})
        c["outcomes"][r["outcome"] + (f":{r['where']}" if r.get("where") else "")] += 1
        if r["outcome"] == "abstain":
            c["abstain_reasons"][r.get("reason") or "unspecified"] += 1
    return {k: {f: {"outcomes": dict(sorted(v["outcomes"].items())),
                    "abstain_reasons": dict(v["abstain_reasons"].most_common())}
                for f, v in sorted(fs.items())} for k, fs in sorted(out.items())}


def bounds(rows: list[dict]) -> dict:
    """Rates as bounds: per cond × reference × field (and over all fields), decided cells
    (every non-abstain verdict) are the denominator. ``realized`` is a lower bound on
    preservation and ``contradicted`` a lower bound on distortion; abstentions are reported
    beside them, never in the denominator. Fields the reference marks NA (``not_applicable``)
    are counted apart from abstentions; an open slot is part of its field's verdict (v6).
    ``added`` (information the reference marks absent, leaves open or collapses) is decided drift of its own class, split
    by where it is (``chart`` / ``code_only``); its bound counts the chart additions only."""
    acc: dict = defaultdict(Counter)
    for r in rows:
        if _is_slot(r):
            continue
        for k in (f"{r['cond']}/{r['ref_source']}/{r['field']}", f"{r['cond']}/{r['ref_source']}/*"):
            acc[k]["cells"] += 1
            acc[k][_kind(r)] += 1
            if r["outcome"] == "added":
                acc[k][f"added:{r.get('where') or 'unknown'}"] += 1
    out = {}
    for k, c in sorted(acc.items()):
        decided = c["cells"] - c["abstain"] - c["not_applicable"]
        realized = sum(c[o] for o in REALIZED)
        out[k] = {"cells": c["cells"], "not_applicable": c["not_applicable"],
                  "abstain": c["abstain"], "decided": decided,
                  "realized": realized, "contradicted": c["contradicted"],
                  "added": c["added"], "added_chart": c["added:chart"], "added_code_only": c["added:code_only"],
                  "computed_not_shown": c["computed_not_shown"], "asserted_unsupported": c["asserted_unsupported"],
                  "unencoded": c["unencoded"],
                  "realized_lower_bound": _share(realized, decided),
                  "contradicted_lower_bound": _share(c["contradicted"], decided),
                  "added_lower_bound": _share(c["added:chart"], decided)}
    return out


def profiles(rows: list[dict]) -> dict:
    """Outcome distribution per field for c1 and c2 against the shared NL reference. There is
    no VIS-to-VIS comparison; shares are over each field's cells (abstentions included)."""
    acc: dict = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        if r["ref_source"] == "nl" and not _is_slot(r):
            acc[r["field"]][r["cond"]][_kind(r)] += 1
    out = {}
    for f in [f for f in FIELDS if f in acc]:
        out[f] = {}
        for cond in ("vis_c1", "vis_c2"):
            c = acc[f][cond]
            n = sum(c.values())
            out[f][cond] = {"cells": n, "counts": {o: c[o] for o in OUTCOMES if c[o]},
                            "shares": {o: _share(c[o], n) for o in OUTCOMES if c[o]}}
    return out


def commitments(rows: list[dict]) -> dict:
    """Silent vs visible commitments: slot outcomes per cond × reference; specializations split
    by where the open value got its concrete value (``chart`` or ``code_only``)."""
    acc: dict = defaultdict(Counter)
    for r in rows:
        if _is_slot(r):
            acc[f"{r['cond']}/{r['ref_source']}"][r["outcome"] + (f":{r['where']}" if r.get("where") else "")] += 1
    return {k: {"slots": sum(c.values()), "specialized_chart": c["specialized:chart"],
                "specialized_code_only": c["specialized:code_only"], "left_open": c["left_open"],
                "abstain": c["abstain"]} for k, c in sorted(acc.items())}


# ── NL→IR, ᚦ diff, specialization stages, drift ───────────────────────────────


def _slot_fields(ref) -> dict[str, set]:
    out: dict[str, set] = defaultdict(set)
    for f, p, _ in ref.open_slots():
        out[f].add(p)
    return out


def nl_ir(run_dir: Path, hyps: list[str], session=None, extensional: bool = True, log=print) -> list[dict]:
    """NL→IR per (hyp, field) for c1: the structural comparison in codebook vocabulary
    (orientation-aware), the extensional root comparison where the roots differ structurally,
    and the ᚦ diff (``specialized_at_nl_ir``: open in NL, concrete in IR; ``opened_at_nl_ir``:
    the reverse)."""
    from ..compare import StructuralComparator
    from ..orientation import orders_for
    from .executor import roots_equivalent
    from .run import Session

    session = session or Session(run_dir)
    meta = {r["hypothesis_id"]: r for r in json.loads((run_dir / "hypotheses.json").read_text())}
    out = []
    for hyp in hyps:
        nl = session.nl.get(hyp)
        if nl is None or hyp not in meta:
            continue
        lf, schema, _ = session.data(meta[hyp]["data"])          # lazy scan; collected only if roots differ
        ir = session.reference(hyp, "vis_c1", "ir", schema)
        if ir is None:
            out.extend({"hyp": hyp, "field": f, "nl_ir": "no_ir"} for f in CODED)
            continue
        nl_j, ir_j = nl.to_json(), ir.to_json()
        cmp = StructuralComparator(list(schema))
        bundle = lambda rep, fields: type("B", (), {"representation": rep, "fields": fields})()
        comps = {c.field_id: c for c in cmp.compare_ir(bundle("nl", nl_j), bundle("ir", ir_j), bundle("vis", {}),
                                                       orders_for(nl_j, run_dir / "ir" / hyp))}
        nl_open, ir_open = _slot_fields(nl), _slot_fields(ir)
        for f in CODED:
            c = comps.get(f)
            ok = c.nl_ir_pass if c is not None else None
            row = {"hyp": hyp, "field": f, "nl": nl_j.get(f), "ir": ir_j.get(f),
                   "structural": None if ok is None else ("match" if ok else "differ")}
            # qty.uncertainty.value is free text, outside the comparator's fields (ground_truth.FIELDS)
            row["nl_ir"] = row["structural"] or ("not_compared" if c is None else "na")
            if f == "qty.root" and ok is False and extensional:
                conds = nl.get("conditions") if isinstance(nl.get("conditions"), list) else []
                eq = roots_equivalent(nl.get("qty.root"), ir.get("qty.root"), conds, lf, schema,
                                      models=nl.get("qty.model"))
                row["extensional"] = eq
                if eq.get("equivalent") is True:
                    row["nl_ir"] = "match"
            if nl_open.get(f) and not ir_open.get(f):
                row["thorn"] = "specialized_at_nl_ir"
            elif ir_open.get(f) and not nl_open.get(f):
                row["thorn"] = "opened_at_nl_ir"
            elif nl_open.get(f):
                row["thorn"] = "open_in_both"
            out.append(row)
        log(f"nl_ir {hyp}: " + ", ".join(f"{r['field']}={r['nl_ir']}" for r in out if r["hyp"] == hyp))
    return out


def drift(rows: list[dict], nlir: list[dict]) -> list[dict]:
    """c1 drift attribution per (hyp, field) over the verified fields."""
    v = {(r["hyp"], r["ref_source"], r["field"]): r for r in rows if r["cond"] == "vis_c1" and not _is_slot(r)}
    n = {(r["hyp"], r["field"]): r for r in nlir}
    out = []
    for hyp in sorted({h for h, _, _ in v}):
        for f in FIELDS:
            vi, vn = v.get((hyp, "ir", f)), v.get((hyp, "nl", f))
            if vi is None and vn is None:
                continue
            ni = (n.get((hyp, f)) or {}).get("nl_ir", "none")
            key = (ni, _cls(vi), _cls(vn))
            out.append({"hyp": hyp, "field": f, "nl_ir": key[0], "vis_ir": key[1], "vis_nl": key[2],
                        "attribution": ATTRIBUTION.get(key, "other:" + "/".join(key)),
                        "vis_ir_reason": vi and vi.get("reason"), "vis_nl_reason": vn and vn.get("reason")})
    return out


def specialization_stages(rows: list[dict], nlir: list[dict]) -> dict:
    """Where an open slot of the NL reference got a concrete value: the first stage at which
    the ᚦ disappears. c1: ``nl_ir`` if the IR is concrete there, else the VIS-vs-IR slot
    outcome (``ir_vis:<where>`` / ``kept_open`` / ``undetermined``). c2: the VIS-vs-NL slot outcome."""
    slots = {(r["hyp"], r["cond"], r["ref_source"], r["field"][5:]): r for r in rows if _is_slot(r)}
    thorn = {(r["hyp"], r["field"]): r.get("thorn") for r in nlir}
    out: dict = {"vis_c1": Counter(), "vis_c2": Counter()}
    for (hyp, cond, src, slot), r in slots.items():
        if src != "nl":
            continue
        field = slot.split("[")[0]
        if cond == "vis_c2":
            out[cond][_slot_stage("nl_vis", r)] += 1
        elif thorn.get((hyp, field)) == "specialized_at_nl_ir":
            out[cond]["nl_ir"] += 1
        else:
            ir_row = slots.get((hyp, cond, "ir", slot))
            out[cond][_slot_stage("ir_vis", ir_row) if ir_row else "undetermined:no_ir_slot_row"] += 1
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def _slot_stage(stage: str, r: dict) -> str:
    if r["outcome"] == "specialized":
        return f"{stage}:{r.get('where') or 'unknown'}"
    return "kept_open" if r["outcome"] == "left_open" else f"undetermined:{r.get('reason') or 'abstain'}"


# ── assembly ──────────────────────────────────────────────────────────────────


def build(run_dir: Path, session=None, with_nl_ir: bool = True, log=print) -> dict:
    run_dir = Path(run_dir)
    out_dir = run_dir / "verification"
    rows = _read_jsonl(out_dir / "verdicts.jsonl")
    if not rows:
        raise SystemExit(f"no verdicts in {out_dir}; run verify.run first")
    table = verdict_table(rows)
    (out_dir / "verdict_table.json").write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    _table_csv(table, out_dir / "verdict_table.csv")

    c1_hyps = sorted({r["hyp"] for r in rows if r["cond"] == "vis_c1"})
    nlir = nl_ir(run_dir, c1_hyps, session, log=log) if with_nl_ir else _read_jsonl(out_dir / "nl_ir.jsonl")
    if with_nl_ir:
        (out_dir / "nl_ir.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False, default=str)
                                                     + "\n" for r in nlir), encoding="utf-8")
    dr = drift(rows, nlir)
    (out_dir / "drift.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in dr),
                                         encoding="utf-8")
    from .additions import summarize
    report = {
        "report_version": REPORT_VERSION, "verifier_version": VERIFIER_VERSION, "run": run_dir.name,
        "hypotheses": sorted({r["hyp"] for r in rows}),
        "coverage": coverage(rows),
        "bounds": bounds(rows),
        "profiles": profiles(rows),
        "commitments": commitments(rows),
        "specialization_stages": specialization_stages(rows, nlir),
        "additions": summarize(_read_jsonl(out_dir / "additions.jsonl")),
        "drift": dict(sorted(Counter(r["attribution"] for r in dr).items(), key=lambda kv: (-kv[1], kv[0]))),
        "drift_by_field": {f: dict(Counter(r["attribution"] for r in dr if r["field"] == f)) for f in FIELDS
                           if any(r["field"] == f for r in dr)},
        "nl_ir": _nl_ir_summary(nlir),
    }
    mut = out_dir / "mutations.json"
    if mut.exists():
        m = json.loads(mut.read_text(encoding="utf-8"))
        report["mutation"] = {"totals": m.get("totals"), "scope": m.get("scope"),
                              "stale": m.get("verifier_version") != VERIFIER_VERSION}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    (out_dir / "report.md").write_text(render_md(report), encoding="utf-8")
    return report


def _nl_ir_summary(nlir: list[dict]) -> dict:
    by = defaultdict(Counter)
    thorn = Counter()
    ext = Counter()
    for r in nlir:
        by[r["field"]][r["nl_ir"]] += 1
        if r.get("thorn"):
            thorn[f"{r['field']}:{r['thorn']}"] += 1
        if "extensional" in r:
            e = r["extensional"].get("equivalent")
            ext[{True: "equivalent", False: "not_equivalent", None: "undecided"}[e]] += 1
    return {"by_field": {f: dict(by[f]) for f in CODED if f in by}, "thorn_diff": dict(sorted(thorn.items())),
            "root_extensional": dict(ext)}


def _md_table(header: list[str], rows: list[list]) -> str:
    fmt = lambda x: "" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]) + "\n"


def render_md(rep: dict) -> str:
    s = [f"# Verification report: {rep['run']}\n\n",
         f"{rep['verifier_version']}, {rep['report_version']}. Hypotheses: {', '.join(rep['hypotheses'])}.\n\n",
         "## Rates as bounds (decided cells as denominator)\n\n",
         "Realized is a lower bound on preservation, contradicted a lower bound on distortion, "
         "added (in chart) a lower bound on information the reference marks absent, leaves open or collapses. "
         "Abstentions are listed beside the rates, never divided in; n/a (the reference marks ref.value / comparator NA; "
         "uncertainty NA reads as none) is not an abstention. An open slot is part of its field's verdict: kept open "
         "is realized, specialized is added.\n\n"]
    b = rep["bounds"]
    s.append(_md_table(["cond / reference / field", "cells", "n/a", "abstain", "decided", "realized",
                        "contradicted", "added (chart)", "added (code only)", "computed_not_shown",
                        "asserted_unsupported", "unencoded", "realized ≥", "contradicted ≥", "added ≥"],
                       [[k, v["cells"], v["not_applicable"], v["abstain"], v["decided"], v["realized"],
                         v["contradicted"], v["added_chart"], v["added_code_only"],
                         v["computed_not_shown"], v["asserted_unsupported"], v["unencoded"],
                         v["realized_lower_bound"], v["contradicted_lower_bound"], v["added_lower_bound"]]
                        for k, v in b.items()]))
    s.append("\n## Outcome profiles, c1 vs c2 (NL reference)\n\n")
    s.append(_md_table(["field"] + [f"{c} {o}" for c in ("c1", "c2")
                                    for o in ("realized", "contradicted", "added", "other", "abstain", "n/a")],
                       [[f] + [x for c in ("vis_c1", "vis_c2") for x in _profile_cells(p[c])]
                        for f, p in rep["profiles"].items()]))
    s.append("\n## Drift attribution (c1)\n\n")
    s.append(_md_table(["attribution", "cells"], [[k, v] for k, v in rep["drift"].items()]))
    s.append("\n## NL→IR\n\n")
    s.append(_md_table(["field", "match", "differ", "other"],
                       [[f, v.get("match", 0), v.get("differ", 0), sum(n for k, n in v.items() if k not in ("match", "differ"))]
                        for f, v in rep["nl_ir"]["by_field"].items()]))
    if rep["nl_ir"]["root_extensional"]:
        s.append(f"\nRoots that differ structurally, compared on the data: {_kv(rep['nl_ir']['root_extensional'])}.\n")
    if rep["nl_ir"]["thorn_diff"]:
        s.append(f"\nᚦ diff: {_kv(rep['nl_ir']['thorn_diff'])}.\n")
    s.append("\n## Commitments (open slots)\n\n")
    s.append(_md_table(["cond / reference", "slots", "specialized in chart", "specialized in code only", "left open", "abstain"],
                       [[k, v["slots"], v["specialized_chart"], v["specialized_code_only"], v["left_open"], v["abstain"]]
                        for k, v in rep["commitments"].items()]))
    s.append("\nWhere the NL reference's open slots got a value (first stage where the ᚦ disappears):\n\n"
             + "".join(f"- {c}: {_kv(v)}\n" for c, v in rep["specialization_stages"].items()))
    s.append("\n## Additions\n\n")
    s.append(_md_table(["cond / reference", "artifacts", "incomplete (excluded)", "with addition", "share", "classes"],
                       [[k, v["artifacts"], v["incomplete_pairs"], v["with_addition"], v["share_with_addition"],
                         ", ".join(f"{c}={n}" for c, n in v["classes"].items())] for k, v in rep["additions"].items()]))
    s.append("\n## Abstentions by reason\n\n")
    for k, fs in rep["coverage"].items():
        reasons = Counter()
        for v in fs.values():
            reasons.update(v["abstain_reasons"])
        s.append(f"- {k}: " + ", ".join(f"{r}={n}" for r, n in reasons.most_common()) + "\n")
    if rep.get("mutation"):
        t = (rep["mutation"].get("totals") or {}).get("all") or {}
        s.append(f"\n## Mutation suite (phase 7)\n\nsensitivity {t.get('sensitivity')}, false-alarm rate "
                 f"{t.get('false_alarm_rate')}" + (" (stale: older verifier version)" if rep["mutation"]["stale"] else "")
                 + ".\n")
    return "".join(s)


def _kv(d: dict) -> str:
    return ", ".join(f"{k} = {v}" for k, v in d.items()) or "none"


def _profile_cells(p: dict) -> list:
    c, n = p["counts"], p["cells"]
    realized = sum(c.get(o, 0) for o in REALIZED)
    na = c.get("not_applicable", 0)
    other = n - realized - c.get("contradicted", 0) - c.get("added", 0) - c.get("abstain", 0) - na
    return [f"{realized}/{n}", f"{c.get('contradicted', 0)}/{n}", f"{c.get('added', 0)}/{n}", f"{other}/{n}",
            f"{c.get('abstain', 0)}/{n}", f"{na}/{n}"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--no-nl-ir", action="store_true", help="reuse the stored nl_ir.jsonl")
    a = ap.parse_args(argv)
    rep = build(a.run_dir, with_nl_ir=not a.no_nl_ir)
    print(json.dumps({"drift": rep["drift"], "bounds": rep["bounds"].get("vis_c1/nl/*")}, indent=1))


if __name__ == "__main__":
    main()
