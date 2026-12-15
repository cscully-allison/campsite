# Propagating the standardized NL ground truth

Status as of 2026-12-09. Source: `NL_ground_truth_standardized.xlsx` (sheet `Normalized`, 99 applied changes from `NL_Extractions_Vocabulary_Review_v3.xlsx`).

## What is canonical now

- **NL ground truth** is the standardized sheet. `python -m campsite.campsite_lib.extract.build_nl_gt` writes:
  - `campsite/campsite_lib/extract/nl_ground_truth.json`, which `ground_truth.load_ground_truth` reads for the `nl` representation;
  - `normalized_ground_truth_docs/NL_ground_truth_standardized.csv`, the pipeline input. It replaces `.claude/docs/Natural Language Extractions - NL Input Coding 4 - 07_27_26.csv` in `pipeline_run.ipynb` and `recompare.py`.
- **Comparator vocabulary** (`extract/codebook.py`, `extract/values.py`): the canonical forms are the Codebook/Families sheets. Legacy forms are aliases, so old IR/VIS human codes and current extractor output still compare correctly:
  - `COUNT(*) WHERE p / COUNT(*)`, `SUM(p) / n()` and `MEAN(p)` → `PROPORTION(p)`;
  - `COUNT(jobs)` and `COUNT(host-hours)` → `COUNT(*)`;
  - `CORR` → `ASSOCIATION`;
  - `PERCENTILE(x, 75)` and `QUARTILE(x, 3)` → `QUANTILE(x, 0.75)`;
  - `any`/`all` → `ALL`, and `all_other_*` → `COMPLEMENT`;
  - a `cross-product` role is treated the same as a `{"cross": [...]}` element;
  - `week(ts)` with "each week" → `ts` with `week`;
  - legacy `assumptions` names → `family`.
- **Model comparison (CB-07)** is on family, component/state count (mixture and HMM only), outcome and predictors. `spec` and other `params` are not scored. The test rule applies on every side:
  - tests have no predictors, because groupings live in conditions;
  - symmetric tests compare their variables as a set;
  - one-sample tests put the variable in outcome.
- **Chi-square independence and goodness-of-fit** still share one family in the comparator, as before (F15 is open).

## Data outputs

- `si_nl.json` was rewritten with the standardized fields in every source run:
  - `run_20260825_combined`, which is tracked in git, so the old values are in history;
  - `run_20261016_combined`;
  - `run_20261016_124026`;
  - the `run_20261015_*` runs.
- In the two 2026-10-16 runs, H29's user hash is `24b498e` (the run's hypothesis text), not `c6b628f`.
- Derived runs were regenerated into new directories. The old ones are untouched.
  - `results/run_20260825_combined_nlstd_20261209`: the human-corrected recompare (IR/VIS corrections applied, NL from the standardized CSV).
  - `results/run_20261016_combined_v2_nlstd_20261209`: v2 extraction with comments and coder, offline. The IR/VIS bundles are identical to `run_20261016_combined_v2_20261020_162630`; violations went from 502 to 482.
- The original `comparisons/` files in `run_20260825_combined` are left as the review-time record.
- `run_20260825_combined/eval/*.json` was refreshed. Scores are unchanged or higher:
  - v2llm (all) IR 351→353/366, VIS-c1 283→285/395, VIS-c2 249→251/394;
  - the gains are CB-07 matches (test predictors, the "Baysean" typo, spec items such as "Huber RLM");
  - no regressions;
  - every extractor output and LLM cache entry is unchanged.
- `eval/verify_{dev,test}.json` was refreshed. The changes come from NL references that changed (vis_c2 uses NL as reference):
  - the verifier abstains on `FUNCTION`/`DISTRIBUTION` roots and on H32's unit-change;
  - H18's now-executable `MEDIAN(queue_wait)` root exposes a false *fail* on its filter.
- `si_exec` now executes `PROPORTION`, `ASSOCIATION` and `COMPLEMENT` arms.

## Retired `nl` corrections

The `nl` entries in `Hxx/corrections.json` are no longer applied; the sheet wins. Most were folded into the review (H01–H36 `qty.model` `[]`, H08 NOT BETWEEN, H32 `<=`, propagation `captured`). Two need your decision:

- **H25 `qty.uncertainty.propagation`:** you corrected it to `collapsed` during review, but the sheet has `captured` (the review never touched it). The sheet value is in effect.
- **H28 comparator/ref:** you corrected the comparator to `>=` (with ref 10). The sheet has `<=` and `-10` (C082). These are equivalent only if the BIC difference is taken in the opposite order. The IR and both VIS codes still say `>=` / `10`.

## Review list: human IR/VIS codes vs the standardized NL

**Resolved 2026-12-09.** Decisions are in `results/run_20260825_combined/gt_adjudication.md`, section N:
- 22 IR/VIS recodes are in `gt_overrides.json` (tags `N-R*`).
- The NL sheet got H25 propagation `collapsed` (C103). H28 was flipped to `>=` / `10` and then reverted to `<=` / `-10` (C104–C107), once the comparator became orientation-aware (see below).
- Kept as drift: H05 qty.type (×3), H03 ir uncertainty, H25 VIS propagation.

The tables below are the list as reviewed.

Verified human codes that **agreed with the old NL and now disagree** (semantic recodes under the new rules, not vocabulary):

| hyp | rep | field | standardized NL | human IR/VIS code |
|---|---|---|---|---|
| H03 | ir | qty.uncertainty.type | `underspecified` | `none` |
| H04 | ir | qty.model | `[{"family": "bayesian_binomial", "params": {}, "outcome": ["EXIT_CODE != 0"], "predicto…` | `[{"assumptions": ["Baysean binomial"], "outcome": "EXIT_CODE", "predictors": ["ALLOCATI…` |
| H04 | vis_c1 | qty.model | `[{"family": "bayesian_binomial", "params": {}, "outcome": ["EXIT_CODE != 0"], "predicto…` | `[{"assumptions": ["Baysean binomial"], "outcome": "EXIT_CODE", "predictors": ["ALLOCATI…` |
| H04 | vis_c2 | qty.model | `[{"family": "bayesian_binomial", "params": {}, "outcome": ["EXIT_CODE != 0"], "predicto…` | `[{"assumptions": ["Baysean binomial"], "outcome": "EXIT_CODE", "predictors": ["ALLOCATI…` |
| H04 | vis_c1 | conditions | `[{"attr": "ALLOCATION_AWARD_CATEGORY", "role": "partition-key", "values": "each as $a",…` | `[{"attr": "EXIT_CODE", "ordered": false, "role": "contrast-arm-inner", "values": "{!= 0…` |
| H04 | vis_c2 | conditions | `[{"attr": "ALLOCATION_AWARD_CATEGORY", "role": "partition-key", "values": "each as $a",…` | `[{"attr": "EXIT_CODE", "ordered": false, "role": "contrast-arm-inner", "values": "{!= 0…` |
| H05 | ir | qty.type | `level` | `diff-contrast` |
| H05 | vis_c1 | qty.type | `level` | `diff-contrast` |
| H05 | vis_c2 | qty.type | `level` | `diff-contrast` |
| H07 | vis_c2 | comparator | `!=` | `missing` |
| H11 | vis_c1 | qty.type | `diff-of-ratio-contrast` | `diff-contrast` |
| H11 | vis_c2 | qty.type | `diff-of-ratio-contrast` | `diff-contrast` |
| H11 | vis_c1 | qty.root | `PROPORTION(GPU_TEMPERATURE_AVG >= 54.25)` | `COUNT(*) WHERE GPU_TEMPERATURE_AVG >= 54.25` |
| H11 | vis_c2 | qty.root | `PROPORTION(GPU_TEMPERATURE_AVG >= 54.25)` | `COUNT(*) WHERE GPU_TEMPERATURE_AVG >= 54.25` |
| H16 | vis_c1 | qty.root | `SLOPE(log1p(RUNTIME_SECONDS) ~ log1p(NODES_REQUESTED))` | `association of log1p(RUNTIME_SECONDS) with log1p(NODES_REQUESTED)` |
| H16 | vis_c2 | qty.root | `SLOPE(log1p(RUNTIME_SECONDS) ~ log1p(NODES_REQUESTED))` | `association of log1p(RUNTIME_SECONDS) with log1p(NODES_REQUESTED)` |
| H18 | vis_c1 | qty.root | `MEDIAN(queue_wait)` | `queue_wait` |
| H18 | vis_c2 | qty.root | `MEDIAN(queue_wait)` | `queue_wait` |
| H24 | ir | qty.root | `FUNCTION(GPU_POWER_USAGE_AVG ~ GPU_UTILIZATION_AVG)` | `SLOPE(GPU_POWER_USAGE_AVG ~ GPU_UTILIZATION_AVG)` |
| H24 | vis_c1 | qty.root | `FUNCTION(GPU_POWER_USAGE_AVG ~ GPU_UTILIZATION_AVG)` | `GPU_POWER_USAGE_AVG as a function of GPU_UTILIZATION_AVG ` |
| H24 | vis_c2 | qty.root | `FUNCTION(GPU_POWER_USAGE_AVG ~ GPU_UTILIZATION_AVG)` | `GPU_POWER_USAGE_AVG as a function of GPU_UTILIZATION_AVG ` |
| H28 | ir | comparator | `<=` | `>=` |
| H28 | vis_c1 | comparator | `<=` | `>=` |
| H28 | vis_c2 | comparator | `<=` | `>=` |
| H28 | ir | ref.value | `-10` | `10.0` |
| H28 | vis_c1 | ref.value | `-10` | `10` |
| H28 | vis_c2 | ref.value | `-10` | `10` |
| H32 | vis_c1 | conditions | `[{"attr": "submit_time", "role": "unit-change", "values": "day", "ordered": true}]` | `[]` |
| H36 | vis_c1 | qty.root | `DISTRIBUTION(STANDARDIZE(GPU_UTILIZATION_AVG), STANDARDIZE(GPU_POWER_USAGE_AVG), STANDA…` | `standardized GPU_UTILIZATION_AVG, GPU_POWER_USAGE_AVG, GPU_TEMPERATURE_AVG` |
| H36 | vis_c2 | qty.root | `DISTRIBUTION(STANDARDIZE(GPU_UTILIZATION_AVG), STANDARDIZE(GPU_POWER_USAGE_AVG), STANDA…` | `standardized GPU_UTILIZATION_AVG, GPU_POWER_USAGE_AVG, and GPU_TEMPERATURE_AVG` |

These now **agree** where they used to disagree:

| hyp | rep | field | standardized NL | human IR/VIS code |
|---|---|---|---|---|
| H07 | vis_c1 | comparator | `!=` | `!=` |
| H11 | ir | qty.type | `diff-of-ratio-contrast` | `diff-of-ratio-contrast` |
| H11 | ir | qty.root | `PROPORTION(GPU_TEMPERATURE_AVG >= 54.25)` | `COUNT(*) WHERE GPU_TEMPERATURE_AVG >= 54.25 / COUNT(*)` |
| H12 | ir | ref.value | `0.1` | `0.1` |
| H16 | ir | qty.root | `SLOPE(log1p(RUNTIME_SECONDS) ~ log1p(NODES_REQUESTED))` | `SLOPE(log1p(RUNTIME_SECONDS) ~ log1p(NODES_REQUESTED))` |
| H18 | ir | qty.root | `MEDIAN(queue_wait)` | `MEDIAN(queue_wait)` |
| H21 | ir | qty.uncertainty.type | `none` | `none` |
| H22 | ir | ref.type | `threshold` | `threshold` |
| H22 | vis_c1 | ref.type | `threshold` | `threshold` |
| H22 | vis_c2 | ref.type | `threshold` | `threhsold` |
| H25 | vis_c1 | qty.uncertainty.propagation | `captured` | `captured` |
| H25 | vis_c2 | qty.uncertainty.propagation | `captured` | `captured` |

## IR/VIS extractor vocabulary (done 2026-12-09, including the online LLM re-run)

The extractors now emit the standardized vocabulary.

- **Converter:** `codebook.to_canonical(field, value)` / `canonical_fields(fields)`, with display helpers in `values.py` (`display_expr`, `canonical_conditions`, `canonical_models`, `render_display`).
  - Expressions are rewritten only when canonicalization changes them. COUNT of a unit is always rewritten. Otherwise the original spelling (for example, hyphenated column names) is kept.
  - Checked on 3,960 values (all extractor outputs and every human code): `normalize(v) == normalize(to_canonical(v))`, and the conversion is idempotent.
- **Boundaries:**
  - `ir_extractor.extract_ir` and `vis_fields.extract_vis` convert their output at the end. The internal rules still use working names (CORR, PERCENTILE, cross-product).
  - `ir_comments` output and `vis_coder` values go through the converter.
  - The coder's worked examples (human VIS codes) are converted too.
- **Prompts:** `ir_comments` is now `ir-comments-v3` and `vis_coder` is `vis-coder-v2`. They carry the CB-06 roots, the CB-07 model schema, ALL/COMPLEMENT, time grains and `{"cross": [...]}`. `ir_comments` validates cross items.
- **Vocabulary additions:**
  - "signed rank" → `wilcoxon_signed_rank`;
  - a single fitted distribution ("lognormal", "normal fit") → `mixture` with `k = 1`.
- **Deterministic gate (passed):**
  - v2 codebook scores are unchanged: IR 353/366, VIS-c1 264/395, VIS-c2 219/394;
  - the mismatch sets are identical on dev, test and all;
  - 173 + 6 tests pass.
- **LLM caches:** the old caches no longer match the new prompt and input keys. They are archived in `results/run_20260825_combined/_llm_cache_pre_vocab.tar.gz` (55 `vis_coder.json`) and `results/run_20261016_combined/_llm_cache_pre_vocab.tar.gz` (79 files).
- **Online re-run (2026-12-09, claude-opus-5):** the caches are regenerated in place, so offline v2llm reproduces these numbers.

  | v2llm (codebook) | v1 prompts | v2/v3 prompts |
  |---|---|---|
  | all, VIS-c1 | 285/395 | 287/395 |
  | all, VIS-c2 | 251/394 | 250/394 |
  | test, VIS-c1 | 198/285 | 201/285 |
  | test, VIS-c2 | 176/284 | 175/284 |

  - Fixed: H07 vis_c1 comparator and ref.type; H30 vis_c1 and vis_c2 qty.root.
  - Regressed: H31 vis_c1 (`MAX(queue_wait)`) and H32 vis_c2 (`log1p(median_wait)`, a plot column name) look like LLM variance. H34 vis_c2 (`DISTRIBUTION(GPU_UTILIZATION_AVG)` vs the bare column) is a real ambiguity; see the open item below.
  - `results/run_20261016_combined_v2_vocab_20261209`: 472 violations, down from 482 in `_v2_nlstd_`.
  - `CODER_FIELDS` are unchanged.
- **Open: single-variable `DISTRIBUTION(x)` vs a bare `x` for shape claims.** The standardized NL uses both: H30 is `DISTRIBUTION(state_simple)` and H34 is `GPU_UTILIZATION_AVG`. The legacy VIS codes use the bare column. Decide under CB-17 / F01 / F17; once decided, either alias them in `values.canonicalize` or recode.

## After the review (2026-12-09)

- **Eval** (`run_20260825_combined/eval`, offline, codebook, all):

  | extractor | IR | VIS-c1 | VIS-c2 |
  |---|---|---|---|
  | v2 | 353 → 351 | 264 → 262 | 219 |
  | v2llm | 353 → 351 | 287 → 285 | 250 → 253 |

  - Every change is a recoded row. The extractors still emit the old reading for:
    - H04 ir outcome `EXIT_CODE`;
    - H11 VIS qty.type `diff-contrast`;
    - H24 ir `SLOPE`;
    - H34 c1 bare variable.
  - The VIS coder already emitted `PROPORTION`, `MEDIAN` and `DISTRIBUTION` for H11, H18 and H34 c2; those are now scored right. H07 c2 comparator is now right for both extractors.
  - These are extractor work, not GT problems.
- **`verify_{dev,test}.json`** were refreshed:
  - 12 test labels flipped, all from the recodes.
  - The H35 c2 root flip comes from the earlier `COUNT(host-hours)` bridge.
- **Derived runs** were regenerated in place:
  - `run_20260825_combined_nlstd_20261209`: 378 → 374 → 369 violations (after the review, then after the orientation fix).
  - `run_20261016_combined_v2_vocab_20261209`: 472 → 463.
  - `_v2_nlstd_` (pre-vocabulary extractors) is superseded and was not regenerated.
- `recompare` reads `corrections.json`, not `gt_overrides.json`, so the R3–R11b recodes affect eval and the verifier only.
- **Orientation-aware comparison** (`extract/orientation.py`): `a − b ≥ k` and `b − a ≤ −k` are the same claim.
  - Each representation's operand order comes from what it records:
    - NL: the model-list order (CB-16; C082 makes H28 "k=2 minus k=1");
    - IR: the AST's top-level `lhs - rhs`, resolved through LET bindings;
    - VIS: the `delta = a - b` assignment of the variable the script thresholds.
  - Operands are keyed by component / regime count. When two sides' orders are reversed, the comparator mirrors the comparator and negates ref.value before comparing, and the violation message says so. Unknown orders stay strict.
  - Arm differences (e.g. `hot_share_top - hot_share_rest`) aren't oriented: nothing reliable ties IR/VIS operand names to NL arm values.
  - Effect: only H28, H32 and H36 get orders (all 12 checked by hand). 5 false violations are gone in the recompare run and 10 in the v2 run; nothing was added. Eval and the verifier are unchanged.
  - Two real mismatches remain:
    - 2026-08-25 H32 c2: the human VIS code is `< 10`, but the script tests `>= 10`;
    - 2026-10-16 H28 c2: the VIS extractor read `>` for a script `>= 10`.

## Open flags from the review workbook

F01–F18 in the Flags sheet are still undecided. None of these were applied. CB-11 and CB-12 were decided in review v4 (see below).

## Review v4: CB-11 / CB-12 (2026-12-15)

- `NL_Extractions_Vocabulary_Review_v4.xlsx` applied (140 rows); `nl_ground_truth.json` and the CSV rebuilt (commit a614327).
  - CB-11: condition values are grammar predicates: `EACH(attr) [AS $a]`, full-predicate filters (`attr IN {...}`, `attr IN TOP(k, BY agg)`, `NONMISSING(attr) = True`), contrast arms as a list of two predicates.
  - CB-12: directional test families state `params.alternative`; H14 / H22 `qty.uncertainty.value` "one tailed p-value" → "p-value" with `alternative: greater`.
  - Legacy forms still compare equal: `values.cb11_condition` converts them in the loader, `to_canonical` and `normalize`.
- `si_nl.json` was rewritten from the rebuilt ground truth in the same source runs as before (216 of 258 files changed; the rest had no changed field):
  - `run_20260825_combined` (tracked in git);
  - `run_20261016_combined` and `run_20261016_124026`, where H29 keeps the hash `24b498e`;
  - the `run_20261015_*` runs.
- In the untracked runs, the pre-refresh files are in `results/<run>/_si_nl_pre_cb11.tar.gz`.
- Derived runs (`*_nlstd_*`, `*_v2_*`) were not regenerated.
