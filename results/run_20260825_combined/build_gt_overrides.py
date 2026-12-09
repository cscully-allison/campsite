"""Build gt_overrides.json from the gt_adjudication.md decisions (2026-10-19)."""
import copy
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/Users/cscully/Projects/campsite")
from campsite.campsite_lib.extract.ground_truth import load_ground_truth  # noqa: E402

RUN = Path("/Users/cscully/Projects/campsite/results/run_20260825_combined")
gt = load_ground_truth(RUN, overrides_path=RUN / "_none.json")

over: dict = {}
log: list = []


def cur(h, rep, f):
    """Current value, including overrides already set in this script."""
    return copy.deepcopy(over.get(h, {}).get(rep, {}).get(f, gt[h][rep][f].value))


def put(h, rep, f, value, why):
    old = cur(h, rep, f)
    if old == value:
        return
    over.setdefault(h, {}).setdefault(rep, {})[f] = value
    log.append((why, h, rep, f, old, value))


def cond(attr, role, values, ordered):
    return {"attr": attr, "role": role, "values": values, "ordered": ordered}


def add_forms(h, rep, forms, types, why):
    def split(v):
        if v in (None, "", "NA", "none"):
            return []
        return [x.strip() for x in str(v).split(",") if x.strip()]
    f = split(cur(h, rep, "qty.uncertainty.form"))
    t = split(cur(h, rep, "qty.uncertainty.type"))
    for x in forms:
        if x not in f:
            f.append(x)
    for x in types:
        if x not in t and not (x == "derived" and "dervied" in t):
            t.append(x)
    put(h, rep, "qty.uncertainty.form", ", ".join(f), why)
    put(h, rep, "qty.uncertainty.type", ", ".join(t), why)


def drop_form(h, rep, form, why):
    f = [x.strip() for x in str(cur(h, rep, "qty.uncertainty.form")).split(",") if x.strip() != form]
    put(h, rep, "qty.uncertainty.form", ", ".join(x for x in f if x), why)


# ── A. conventions ────────────────────────────────────────────────────────────
put("H02", "ir", "qty.type", "association", "A1")
put("H11", "ir", "qty.type", "diff-of-ratio-contrast", "A2")
put("H17", "ir", "event.partition", "stratified", "A3")
put("H17", "ir", "conditions", [
    cond("state_simple", "stratification-key", "each", False),
    cond("state_simple", "filter", "= COMPLETED", False),
    cond("cpu_eff", "contrast-arm", "{<= 0.030006, all}", True),   # A11 any→all
], "A3/A11")
for f, v in (("qty.uncertainty.type", "none"), ("qty.uncertainty.form", "NA"),
             ("qty.uncertainty.propagation", "NA")):
    put("H25", "ir", f, v, "A4")
put("H25", "ir", "conditions", [cond("REQUESTED_CORE_HOURS", "contrast-arm", "{max, Q3}", True)], "A5")
put("H14", "ir", "event.partition", "single", "A6")
put("H15", "ir", "event.partition", "single", "A6")
put("H18", "ir", "qty.root", "MEDIAN(queue_wait)", "A7")
put("H08", "ir", "qty.root", "COUNT(SLOPE(state_simple ~ partition, hour))", "A8")
put("H16", "ir", "qty.root", "SLOPE(log1p(RUNTIME_SECONDS) ~ log1p(NODES_REQUESTED))", "A8")
put("H20", "ir", "qty.root", "SLOPE(cpu_used ~ processors_req)", "A8")
put("H24", "ir", "qty.root", "SLOPE(GPU_POWER_USAGE_AVG ~ GPU_UTILIZATION_AVG)", "A8")
# A8 extended for consistency: the same template for H08's VIS roots and H30's IR root
put("H08", "vis_c1", "qty.root", "SLOPE(state_simple ~ partition, hour)", "A8-ext")
put("H08", "vis_c2", "qty.root", "SLOPE(state_simple ~ partition, hour)", "A8-ext")
put("H30", "ir", "qty.root", "CORR(state_simple, month)", "A8-ext")
put("H18", "ir", "conditions", [
    cond("state_simple", "filter", "= COMPLETED", False),
    cond("cpu_eff", "filter", "<= 0.030006 OR >= 0.922936", True),
], "A10")
put("H22", "ir", "qty.model", [{"assumptions": ["Spearman Rank Test"],
                                "predictors": ["GPU_UTILIZATION_AVG"],
                                "outcomes": ["GPU_POWER_USAGE_AVG"]}], "A12")
for rep in ("ir", "vis_c1", "vis_c2"):
    m = cur("H36", rep, "qty.model")
    if isinstance(m, list) and m and isinstance(m[0], dict) and m[0].get("outcomes") == "Þ":
        put("H36", rep, "qty.model",
            [{"assumptions": x["assumptions"], "predictors": [], "outcomes": x["predictors"]} for x in m], "A13")

# ── B. IR slips ───────────────────────────────────────────────────────────────
put("H07", "ir", "conditions", [
    cond("partition", "partition-key", "each", False),
    cond("partition", "filter", "ᚦ(COUNT(id)) <= 5", True),
], "B1")
put("H14", "ir", "conditions", [
    cond("NODES_REQUESTED", "filter", "> 0", True),
    cond("expectation(spearman_test([log1p(NODES_REQUESTED)], [log1p(RUNTIME_SECONDS)]))", "filter", "> 0", True),
], "B2")
put("H11", "ir", "qty.root", "COUNT(*) WHERE GPU_TEMPERATURE_AVG >= 54.25 / COUNT(*)", "B3")
put("H20", "ir", "qty.uncertainty.form", "interval", "B4")
put("H27", "ir", "qty.uncertainty.propagation", "captured", "B5")
put("H24", "ir", "qty.type", "association", "B6")
for rep in ("ir", "vis_c1", "vis_c2"):   # same {0, all} slip in all three
    c = cur("H04", rep, "conditions")
    if isinstance(c, list):
        for x in c:
            if x.get("attr") == "EXIT_CODE" and x.get("values") == "{0, all}":
                x["values"] = "{!= 0, all}"
        put("H04", rep, "conditions", c, "B7")

# B9 (Stage 3 review): H24 outcome typo GPU_POWER_USAGE → GPU_POWER_USAGE_AVG
for rep in ("ir", "vis_c1", "vis_c2"):
    m = cur("H24", rep, "qty.model")
    if isinstance(m, list) and any(isinstance(x, dict) and x.get("outcome", x.get("outcomes")) in
                                   ("GPU_POWER_USAGE", ["GPU_POWER_USAGE"]) for x in m):
        fixed = []
        for x in m:
            x = dict(x)
            for k in ("outcome", "outcomes"):
                if x.get(k) == "GPU_POWER_USAGE":
                    x[k] = "GPU_POWER_USAGE_AVG"
                elif x.get(k) == ["GPU_POWER_USAGE"]:
                    x[k] = ["GPU_POWER_USAGE_AVG"]
            fixed.append(x)
        put("H24", rep, "qty.model", fixed, "B9")

# ── C. VIS conventions ────────────────────────────────────────────────────────
# C1: stated criterion → use it
for h, rep, comp, val in (("H06", "vis_c1", "<", "0.01"),    # "hypothesis (p < 0.01)"
                          ("H11", "vis_c1", ">", "0"),       # "hypothesis (diff > 0)"
                          ("H18", "vis_c2", "<", "0.01"),    # "H0 at alpha = 0.01"
                          ("H24", "vis_c2", "<", "0.01")):   # "at alpha = 0.01"
    put(h, rep, "comparator", comp, "C1")
    put(h, rep, "ref.type", "threshold", "C1")
    put(h, rep, "ref.value", val, "C1")
put("H27", "vis_c2", "ref.type", "threshold", "C3")
put("H27", "vis_c2", "ref.value", "5", "C3")
put("H02", "vis_c2", "ref.type", "computed", "C4")
put("H02", "vis_c2", "ref.value", "MEAN(RANK(QUEUED_WAIT_SECONDS))", "C4")
for h, rep in (("H09", "vis_c2"), ("H16", "vis_c2"), ("H18", "vis_c2"), ("H19", "vis_c2"),
               ("H21", "vis_c2"), ("H27", "vis_c2"), ("H35", "vis_c2"), ("H23", "vis_c1")):
    add_forms(h, rep, ["p-value"], ["modeled"], "C5")
for h, rep in (("H02", "vis_c1"), ("H11", "vis_c1"), ("H31", "vis_c1"), ("H03", "vis_c2")):
    add_forms(h, rep, ["interval"], ["derived"], "C6")
for h, rep in (("H22", "vis_c1"), ("H22", "vis_c2")):    # log10(count) heatmaps
    add_forms(h, rep, ["distribution"], ["derived"], "C6b")
for h, rep in (("H25", "vis_c1"), ("H25", "vis_c2"), ("H31", "vis_c1"), ("H31", "vis_c2")):
    drop_form(h, rep, "variance", "C7")
put("H20", "vis_c2", "qty.uncertainty.form", "interval", "C8")
put("H20", "vis_c2", "qty.uncertainty.type", "modeled", "C8")
put("H20", "vis_c2", "qty.uncertainty.propagation", "captured", "C8")
put("H34", "vis_c1", "qty.root", "GPU_UTILIZATION_AVG", "C9")
put("H34", "vis_c2", "qty.root", "GPU_UTILIZATION_AVG", "C9")
put("H15", "vis_c2", "conditions", [cond("WALLTIME_SECONDS", "contrast-arm", "{>= 5400, < 5400}", True)], "C11")
c = cur("H04", "vis_c1", "conditions")
c.append(cond("ALLOCATION_AWARD_CATEGORY", "contrast-arm-outer", "{Discretionary ,$a}", False))
put("H04", "vis_c1", "conditions", c, "C12")

# ── V. VIS adjudication (2026-10-20) ──────────────────────────────────────────
put("H01", "vis_c2", "qty.model", [{"assumptions": ["rank-based ANOVA"], "outcomes": ["QUEUED_WAIT_SECONDS"],
                                    "predictors": ["QUEUE_NAME"]}], "V1")
put("H03", "vis_c1", "qty.model", [{"assumptions": ["t-test"], "outcomes": ["COUNT(*) WHERE EXIT_CODE != 0 / COUNT(*)"],
                                    "predictors": []}], "V1")
put("H09", "vis_c2", "qty.model", [{"assumptions": ["sign test"], "outcomes": ["GPU_TEMPERATURE_AVG"],
                                    "predictors": []}], "V1")
put("H23", "vis_c1", "qty.model", [{"assumptions": ["z-test"], "outcomes": ["MEDIAN(GPU_POWER_USAGE_AVG)"],
                                    "predictors": ["GPU_MEMORY_UTILIZATION_AVG"]}], "V1")
for h in ("H09", "H10"):                                    # V4: histogram + drawn estimate is a level
    for rep in ("vis_c1", "vis_c2"):
        put(h, rep, "qty.type", "level", "V4")
for rep in ("ir", "vis_c1", "vis_c2"):                       # V6: unit-change as column + unit
    c = cur("H03", rep, "conditions")
    if isinstance(c, list):
        c = [dict(x, attr="QUEUED_TIMESTAMP", values="week") if isinstance(x, dict) and x.get("role") == "unit-change"
             and "week" in str(x.get("attr", "")) else x for x in c]
        put("H03", rep, "conditions", c, "V6")
put("H21", "vis_c2", "qty.model", [{"assumptions": ["sign test"], "outcomes": ["GPU_POWER_USAGE_AVG"],
                                    "predictors": []}], "V7")

# ── D. oversights ─────────────────────────────────────────────────────────────
put("H07", "vis_c1", "conditions", [
    cond("partition", "partition-key", "each", False),
    cond("partition", "filter", "COUNT(id) > 5", True),   # script keeps partitions with > 5 jobs
], "D1")
put("H19", "vis_c2", "qty.root", "MEDIAN(cpu_eff)", "D2")
put("H07", "vis_c2", "qty.model", [{"assumptions": ["chi squared test"], "predictors": ["partition"],
                                    "outcomes": ["state_simple = NODE_FAIL"]}], "D3")

# ── N. NL standardization review (2026-12-09; gt_adjudication.md section N) ──
# R3: H24 is a GAM nonlinearity test → FUNCTION (CB-06/CB-18); narrows A8 for H24.
for rep in ("ir", "vis_c1", "vis_c2"):
    put("H24", rep, "qty.root", "FUNCTION(GPU_POWER_USAGE_AVG ~ GPU_UTILIZATION_AVG)", "N-R3")
# R4: both VIS fit a segmented regression comparing slopes → SLOPE (A8 template).
for rep in ("vis_c1", "vis_c2"):
    put("H16", rep, "qty.root", "SLOPE(log1p(RUNTIME_SECONDS) ~ log1p(NODES_REQUESTED))", "N-R4")
# R5: distribution-shape claims → DISTRIBUTION (CB-17); supersedes C9 for H34.
for rep in ("vis_c1", "vis_c2"):
    put("H34", rep, "qty.root", "DISTRIBUTION(GPU_UTILIZATION_AVG)", "N-R5")
    put("H36", rep, "qty.root",
        "DISTRIBUTION(STANDARDIZE(GPU_UTILIZATION_AVG), STANDARDIZE(GPU_POWER_USAGE_AVG), "
        "STANDARDIZE(GPU_TEMPERATURE_AVG))", "N-R5")
# R6: A7 extended to VIS (rank test → MEDIAN).
for rep in ("vis_c1", "vis_c2"):
    put("H18", rep, "qty.root", "MEDIAN(queue_wait)", "N-R6")
# R7: both VIS compute hot_count / n and run proportions_ztest.
for rep in ("vis_c1", "vis_c2"):
    put("H11", rep, "qty.root", "PROPORTION(GPU_TEMPERATURE_AVG >= 54.25)", "N-R7")
    put("H11", rep, "qty.type", "diff-of-ratio-contrast", "N-R7")
# R8: binomial outcome is the failure predicate (CB-04); the inner arm double-codes it.
for rep in ("ir", "vis_c1", "vis_c2"):
    m = cur("H04", rep, "qty.model")
    for e in m if isinstance(m, list) else []:
        if isinstance(e, dict) and e.get("outcome") == "EXIT_CODE":
            e["outcome"] = "EXIT_CODE != 0"
    put("H04", rep, "qty.model", m, "N-R8")
for rep in ("vis_c1", "vis_c2"):
    c = [x for x in cur("H04", rep, "conditions")
         if not (isinstance(x, dict) and x.get("role") == "contrast-arm-inner"
                 and x.get("attr") == "EXIT_CODE")]
    put("H04", rep, "conditions", c, "N-R8")
# R9: c1 floors submit_time to day and builds a daily median series.
put("H32", "vis_c1", "conditions", [cond("submit_time", "unit-change", "day", True)], "N-R9")
# R11b: c2 runs a chi-square test of independence ("differs"); the missing alpha is ref.value's.
put("H07", "vis_c2", "comparator", "!=", "N-R11b")

# ── A9: ordered rule over every condition ────────────────────────────────────
TIME = re.compile(r"week|month|day|hour|date|timestamp|time\b", re.I)
INEQ = re.compile(r"(<=|>=|<|>)")
ORDER_STATS = re.compile(r"(max|min|\bq[1-3]\b|percentile|quantile|decile|above|below|top_|bottom_)", re.I)


def ordered_rule(c):
    role, vals, attr = c.get("role"), str(c.get("values", "")), c.get("attr")
    if role == "cross-product" or isinstance(attr, list):
        return c.get("ordered")
    if INEQ.search(vals) or ORDER_STATS.search(vals):
        return True
    if TIME.search(str(attr)) or TIME.search(vals):   # time units / time groupings
        return True
    return False


for h in gt:
    for rep in ("ir", "vis_c1", "vis_c2"):
        if not gt[h][rep]["conditions"].verified:
            continue
        cs = cur(h, rep, "conditions")
        if not isinstance(cs, list):
            continue
        new = [dict(x, ordered=ordered_rule(x)) if isinstance(x, dict) else x for x in cs]
        put(h, rep, "conditions", new, "A9")

out = {"_source": "gt_adjudication.md decisions, 2026-10-19", **over}
(RUN / "gt_overrides.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
for why, h, rep, f, old, new in log:
    if why == "A9":
        flips = [(x.get("attr"), x.get("values"), x.get("ordered"), y.get("ordered"))
                 for x, y in zip(old, new) if isinstance(x, dict) and x.get("ordered") != y.get("ordered")]
        print(f"A9  {h} {rep:7} ordered flips: {flips}")
    else:
        print(f"{why:5} {h} {rep:7} {f}: {json.dumps(old, ensure_ascii=False)[:90]}  →  {json.dumps(new, ensure_ascii=False)[:90]}")
print(f"\n{sum(len(r) for h in over.values() for r in h.values())} field overrides across {len(over)} hypotheses")
