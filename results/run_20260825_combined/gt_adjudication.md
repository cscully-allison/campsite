# Ground-truth adjudication: run_20260825_combined

Each row is a place where your codes contradict each other, or look like a slip. **Proposed** is my suggested resolution. Fill in **Decision** with one of:

- `accept`: apply the proposed resolution;
- `keep`: leave the ground truth as it is;
- your own value or rule.

Accepted rows become per-field entries in `gt_overrides.json`, or a rule the extractors follow, and win over `corrections.json` in the harness. Your original corrections are never edited.

**About "kept" values.** The review tool saves only fields you changed. Every uncorrected value is therefore scored as correct, even where it was probably an oversight. Rows marked † are such cases.


## Decisions (2026-10-19)

All decisions are applied in `gt_overrides.json`, built by `build_gt_overrides.py` (83 field overrides across 26 hypotheses).

- **A (conventions):**
  - **Accepted as proposed:** A1, A2, A5–A14.
  - **A3:** **stratified + stratification-key**, not the proposal. H17 changes; H09 is kept.
  - **A4:** none / NA / NA, as proposed. H25 changes.
  - **A9 (ordered):** applied as a rule. It flipped 10 flags:
    - H21 `>= 98.5` (×3) and H08's CI predicate become true;
    - H30 `month` (×3) becomes true;
    - H30 `state_simple` (×2) and no_ir H07 `partition each` become false.
- **B (IR slips):** all accepted.
  - **B7** is also applied to vis_c1 and vis_c2, which had the same `{0, all}` slip.
  - **B8** (typos) is handled by snapping column names in the codebook.
- **B9 (Stage 3 review):** H24 `GPU_POWER_USAGE` → `GPU_POWER_USAGE_AVG` (typo override).
- **H30 ir qty.model (Stage 3 review):** kept as coded ("chi-square goodness-of-fit test" plus "stationary state distribution"). This is deliberate drift: the IR encodes an independence test, and the NL reading is kept. It is an expected miss.
- **C (VIS conventions):**
  - **C1:** a stated criterion is used. That covers both "α = 0.01" and "hypothesis (diff > 0)", which gave **ir H11 → `>` / threshold / 0**. With no criterion stated: NA / absent / Þ.
  - **C2, C10, C13:** confirmed with no change.
  - **C5:** `p-value` is added to the form, and `modeled` to the type when missing.
  - **C6:** `interval` is added to the form, and `derived` to the type when missing.
  - **C6b:** ir and no_ir H22 heatmaps are log10(count), so `distribution` is added.
  - **C3, C4, C7, C8, C9, C11, C12:** accepted.
- **A8-ext (added in Stage 1, for consistency with A8):** H08 vis_c1 and vis_c2 roots → `SLOPE(state_simple ~ partition, hour)`; H30 ir root → `CORR(state_simple, month)`, matching its VIS codes. 86 overrides in total.
- **D (oversights):**
  - **D1:** ir H07 VIS gets partition-key `partition` each, plus filter `COUNT(id) > 5` (the script's analysis set).
  - **D2:** accepted.
  - **D3:** the H05 and H07 files hold identical strings on disk. no_ir H07 is re-coded from its script: outcomes `state_simple = NODE_FAIL`.

---

## V. VIS conventions (2026-10-20)

- **V1:** every displayed test or model is coded in qty.model. The 4 uncoded cases are filled in: H01 no-IR rank-based ANOVA, H03 IR t-test, H09 no-IR sign test, H23 IR z-test.
- **V2:** model-comparison (BIC/WAIC) charts are `diff-contrast` (rule).
- **V3:** a ratio of two statistics is `ratio-contrast`, however it is computed (rule).
- **V4:** a histogram with a drawn estimate is `level`; a histogram alone is `distribution`. H09 and H10 VIS change to `level`.
- **V5:** contrast-arm values are scored on attribute and role only; label wording is ignored.
- **V6:** unit-change is column + unit. H03 becomes `QUEUED_TIMESTAMP` "week".
- **V7:** one-sample tests put the measured column in outcomes. H21 no-IR changes.
- **V8:** model names are fuzzy-matched on model family and component or regime count.
- **V9:** colored or faceted categories in any data view are partition keys, except fields derived from p-values or CIs.
- **V10:** every displayed test is listed.

## A. Conventions: one rule needed (these drive the deterministic rules)

| ID | Conflict | Cases and current ground truth | Proposed | Decision |
|---|---|---|---|---|
| A1 | qty.type of `p_value(k-sample test)` | H02 ir `level`† · H06 ir `association` (identical KW structure) | `association` for H02 too | |
| A2 | A rate inside a difference | H03 ir `diff-of-ratio-contrast` · H11 ir `diff-contrast`† (same rate-minus-rate structure) | `diff-of-ratio-contrast` for both: nesting is typed by operator | |
| A3 | `WITHIN EACH(k) WHERE k = v` (one stratum selected) | H09 ir `stratified` + stratification-key + filter† · H17 ir `single` + filter only | `single` + `filter`: with one stratum nothing is stratified | |
| A4 | Uncertainty of a single-percentile ratio | H25 ir `derived / variance / collapsed` · H31 ir `none / NA / NA` (both `MAX(x)/PERCENTILE(x,75)`) | `none / NA / NA` for both. The IR has no uncertainty source, and nothing aggregates over one | |
| A5 | Contrast arms for MAX vs percentile | H25 ir `[]`† · H31 ir `contrast-arm {max, Q3}` | Contrast arm for both (`{MAX, PERCENTILE 75}`) | |
| A6 | No partition | `single` in 27 cases · `none` in H14 ir, H15 ir | `single` everywhere (`none` becomes an alias in the codebook) | |
| A7 | Canonical root for rank tests | KW → `MEDIAN(col)` (H02, H06) · Wilcoxon → `MEDIAN(col)` (H10) · Mann–Whitney → bare `queue_wait` (H18) | `MEDIAN(col)` for every rank-based test, so H18 becomes `MEDIAN(queue_wait)` | |
| A8 | Root of a regression or model-coefficient claim | H08 `COUNT(logistic regression coefficient)` · H16 `segmented_regression([...],[...])` · H20 `slope of cpu_used over processors_req` · H24 `GPU_POWER_USAGE_AVG as a function of GPU_UTILIZATION_AVG` | One template, `SLOPE(y ~ x)` (H08 → `COUNT(SLOPE(state_simple ~ partition, hour))`, H16 → `SLOPE(log1p(RUNTIME_SECONDS) ~ log1p(NODES_REQUESTED))`, …). Structural scoring then compares outcome and predictor | |
| A9 | `ordered` flag | Numeric inequality marked false: H18 ir†, H21 ir†. Categorical marked true: H07 ir. Time unit marked false: H30 ir `month`† | Ordered = true for inequality comparators and time groupings; false for `=`, `IN` and `each` over categoricals. Applied to all cases | |
| A10 | Two predicates on one attribute | H18 ir: two filters† · H26 ir: merged `"> 327.11104 AND > 0"` · H08 / H35: one disjunction | Keep as one condition with the full predicate (`<= 0.030006 OR >= 0.922936`) | |
| A11 | Arm with no predicate | `all` (H04, H35) · `any` (H17) | `all` | |
| A12 | Symmetric tests (correlation) in qty.model | H22: both variables as predictors, outcome `""` · H14: predictor/outcome kept | Keep the IR's order (predictors → outcome), as H14 does | |
| A13 | Variable of a one-sample test | H34: moved to outcomes · H36: kept as predictors | Outcomes, for both | |
| A14 | qty.model shape | `outcome` vs `outcomes`; list vs dict (H14 ir); `[]` / `""` / `"Þ"` / `["Þ"]` / `"underspecified"` for empty | Normalized in the codebook, so no ground-truth edit is needed. Empty is `[]`; `Þ` stays meaningful as unspecified | |

## B. IR values that look like slips

| ID | Case | Current ground truth | Proposed | Decision |
|---|---|---|---|---|
| B1 | H07 ir conditions | filter `COUNT(*) < 5` | `ᚦ(COUNT(id)) <= 5`, matching the IR (`<=`, and keep the ᚦ wrapper) | |
| B2 | H14 ir conditions | filter on `p_value(spearman...)` `"> 0.1"` | Filter `NODES_REQUESTED > 0`, plus `expectation(spearman) > 0`. The current value looks like event and filter swapped | |
| B3 | H11 ir qty.root | `COUNT(*) WHERE GPU_TEMPERATURE_AVG >= 54.25` (denominator dropped) | `COUNT(*) WHERE GPU_TEMPERATURE_AVG >= 54.25 / COUNT(*)`, as in H03 | |
| B4 | H20 ir qty.uncertainty.form | `p-value` (the IR has only `confidence_interval`) | `interval` | |
| B5 | H27 ir propagation | `collapsed`† (no aggregate above VARIANCE) | `captured` | |
| B6 | H24 ir qty.type | `level`† (`p_value(GAM)`) | `association`: a model-based dependence test | |
| B7 | H04 ir conditions | contrast-arm-inner `EXIT_CODE {0, all}` | `{!= 0, all}`. The numerator is failures, `EXIT_CODE != 0` | |
| B8 | H22 ir qty.root | typo `GPU_UTLILIZATION_AVG` | Normalized automatically against the dataset column list, so no edit is needed | |

## C. VIS values (decide the convention; affected cases are listed)

| ID | Conflict | Cases and current ground truth | Proposed | Decision |
|---|---|---|---|---|
| C1 | A test result is shown, but no criterion is stated | ir H06, ir H11, no_ir H18 → `NA/NA/NA` · ir H18 (same chart text) → `< 0.01 threshold` · no_ir H01, H05 → `absent / Þ` · no_ir H24 → `= / NA / NA` | If the text gives α ("at α = 0.01", "p < 0.01"), use `<` / threshold / α. With no α, use comparator `NA`, ref `absent`, value `Þ` | |
| C2 | Several reference lines across views | ir H04 `0.8` (answer view) · no_ir H04 `NOT BETWEEN 2, -2` | Keep both as they are. The rule takes the answer view's literal rule; no_ir H04 is single-view. No change | |
| C3 | Reference value vs. a computed expression | no_ir H27 `computed 5 * MEAN(COUNT(Jobs))` · ir H27 `threshold 5.0` (same "VMR > 5" chart) | `threshold 5`, as in ir H27: the plotted rule is at VMR = 5 | |
| C4 | Grand-mean-rank rule | no_ir H02 `threshold 315786` | `computed`, `MEAN(RANK(QUEUED_WAIT_SECONDS))`: the rule sits at a statistic computed from the data | |
| C5 | A p-value in the title or a text panel, but not coded as uncertainty | no_ir H09, H16, H18, H19, H21, H27, H35; ir H23 (form lacks `p-value`) · elsewhere a p-value in a T panel is coded (ir H02, H30, H11) | Add `p-value` whenever a p-value is rendered anywhere (title, subtitle, text) | |
| C6 | Drawn intervals or distributions not coded | ir H02 (IQR, 5–95 rules), ir H11 (CI), ir H22 / no_ir H22 (heatmap), ir H31 (bootstrap CI), no_ir H03 (Wilson band) | Code every drawn form: H02 + `interval`, H11 + `interval`, H31 + `interval`, no_ir H03 + `interval`. Heatmaps (H22) count as `distribution` only when the cells are counts or densities | |
| C7 | `variance` with no drawn variance | H25 c1 and c2; H31 c1 and c2 (max/Q3 rules coded as variance) | Drop `variance`: rules at MAX and Q3 are reference statistics, not spread. Keep `distribution` from the histogram | |
| C8 | no_ir H20: drawn band coded as `none / collapsed` | form `none`, type `modeled`, propagation `collapsed` | Keep only if you mean "the band shows the fit's CI, not the claim's". Otherwise use `interval / modeled / captured` | |
| C9 | qty.root over several views | ir H34 `GPU_UTILIZATION_AVG, Dip Statistic` (union) · no_ir H34 `Dip Statistic` | `GPU_UTILIZATION_AVG` for both: the measured variable, with the dip statistic as the test (already in qty.model) | |
| C10 | ir H13 root merges views | `MEDIAN(log10(RUNTIME_SECONDS/NODES_REQUESTED))` | Keep. The answer view's median of the context view's transformed variable is the documented rule | |
| C11 | Facet arms coded as filters | no_ir H15: two filters on `WALLTIME_SECONDS` (`>= 5400`, `< 5400`), qty.type `diff-contrast` | One `contrast-arm {>= 5400, < 5400}` (ordered), consistent with its diff-contrast type | |
| C12 | ir H04 is missing the Discretionary arm that no_ir H04 has | — | Add `ALLOCATION_AWARD_CATEGORY contrast-arm-outer {Discretionary, $a}` if the IR chart compares against Discretionary; otherwise keep | |
| C13 | ir H06 had broken panels | — | Keep as coded: the coded intent stands, and the case is marked `render_failed` in the facts | |

## D. Kept values that are probably oversights (†)

| ID | Case | Current ground truth | Proposed | Decision |
|---|---|---|---|---|
| D1 | ir H07 conditions | `group_label` partition-key (a derived label column) | The real grouping attribute (`partition`, each) | |
| D2 | no_ir H19 qty.root | `median_cpu_eff` (plot column name) | `MEDIAN(cpu_eff)` | |
| D3 | no_ir H07 qty.model | Copied verbatim from no_ir H05 (`chi squared test`, partition → queue_wait) | Re-code from the H07 script, or mark unverified | |

## E. Excluded from scoring (stale)

The IR and VIS for these were regenerated after the comparisons file was written. Your corrections were made later, against the new artifacts, so they are trusted. Fields you did not correct still show the old auto value and are excluded from scoring:

- **ir:** H14, H16, H20, H29, H32 (e.g. H29's filter hash `c6b628f`, while the current IR uses `24b498e`)
- **vis_c1:** H14, H16, H20, H29, H32
- **vis_c2:** H29, H32

That is 33 fields. You can re-code them to bring them back into scoring.

## F. Dev/test split (seed 20261019)

- **dev** (used for rule tuning and LLM examples): H01, H05, H08, H09, H12, H14, H19, H21, H23, H31
- **test** (reported accuracy only): all others

## N. NL standardization review (2026-12-09)

These resolve the review list in `normalized_ground_truth_docs/PROPAGATION.md`: verified codes that agreed with the old NL and disagree with the standardized one. Recodes are applied in `build_gt_overrides.py` (tags `N-R*`; 22 field overrides, 118 in total). NL edits went into the standardized sheet (Applied log C103; C104–C105 reverted by C106–C107).

| # | Rows | Decision | Evidence |
|---|---|---|---|
| R1 | H25 propagation | **NL** → `collapsed` (reviewer's code). VIS stays `captured`, so the disagreement is kept as drift | max and Q3 enter the claim as constants |
| R2 | H28 comparator, ref.value (ir, c1, c2) | ~~NL → `>=` / `10`~~ **Superseded the same day:** the NL stays `<=` / `-10` (k=2 minus k=1, CB-16/C082), and the comparator is orientation-aware (`extract/orientation.py`). Sheet log C106–C107 reverts C104–C105 | All three artifacts compute `bic_lognormal - bic_mixture >= 10`; same claim, opposite operand order. The 2026-10-16 run uses the NL order |
| R3 | H24 qty.root (ir, c1, c2) | **Recode** → `FUNCTION(GPU_POWER_USAGE_AVG ~ GPU_UTILIZATION_AVG)`. Narrows A8 to linear-coefficient claims | GAM nonlinearity test against a linear term (CB-06/CB-18) |
| R4 | H16 qty.root (c1, c2) | **Recode** → `SLOPE(log1p(RUNTIME_SECONDS) ~ log1p(NODES_REQUESTED))` | Both VIS fit a piecewise regression and compare slopes |
| R5 | H34, H36 qty.root (c1, c2) | **Recode** → `DISTRIBUTION(...)`. Supersedes C9 for H34 | Dip test and GMM are distribution-shape claims (CB-17) |
| R6 | H18 qty.root (c1, c2) | **Recode** → `MEDIAN(queue_wait)`. A7 extended to VIS | Matches the IR (A7) |
| R7 | H11 qty.root, qty.type (c1, c2) | **Recode** → `PROPORTION(GPU_TEMPERATURE_AVG >= 54.25)`, `diff-of-ratio-contrast` | Both VIS compute `hot_count / n` and run `proportions_ztest` |
| R8 | H04 qty.model (ir, c1, c2); conditions (c1, c2) | **Recode** → outcome `EXIT_CODE != 0`; drop the `contrast-arm-inner EXIT_CODE {!= 0, all}` arm | The VIS model `EXIT_CODE != 0`; the predicate belongs in the root (CB-04) |
| R9 | H32 conditions (c1) | **Recode** → `submit_time` unit-change `day` | c1 floors `submit_time` to the day and builds a daily median series |
| R10 | H05 qty.type (ir, c1, c2) | **Keep** (drift) | The IR turns the omnibus claim into `ACROSS PAIRS` differences |
| R11a | H03 qty.uncertainty.type (ir) | **Keep** (drift) | The IR resolves an underspecified NL slot to `none` |
| R11b | H07 comparator (c2) | **Recode** → `!=` | c2 runs a chi-square test of independence; the missing α belongs to ref.value |
