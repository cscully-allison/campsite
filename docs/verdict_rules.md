# VIS verification: how each field gets its verdict

State as of verify-v7 (adds `qty.type`, `ref.type` and `event.partition`), taken from `extract/verify/verifier.py` and `specialize.py`.

Each table lists outcomes in the order they are tried, so the first matching row wins. Counts in brackets are from the dev split: 373 rows, which is 30 artifact × reference pairs.

---

## 0. Ground rules that apply everywhere

| Rule | What it means |
|---|---|
| **Only the stored chart is "shown" (D1)** | Marks, data tables, titles and text marks in the stored Vega-Lite spec count as shown. Printed output, notebook text and code comments never do. "Computed" means the value is in the runtime trace. |
| **Value matching** | The reference SI is computed on the full dataset and its numbers are looked for among the chart's plotted numbers, with a chance test per source. Details in §0.1. |
| **Lineage gate** | A value-based `realized_*` requires the matched plotted value to trace to a computation on the data. A script literal gives `asserted_unsupported`; no lineage gives `abstain(lineage_unknown)`. **ref.value and comparator are exempt**, because a threshold comes from the hypothesis. |
| **Orientation** | For an ordered two-arm contrast, A − B vs B − A is settled only extensionally: the root has to match plotted contrast cells of exactly one orientation. Until then, any claim whose meaning depends on the order gives `abstain(orientation_unknown)`. |
| **Precedence** (when several apply) | contradicted > asserted_unsupported > added > realized_asserted > realized_recoverable > computed_not_shown > unencoded |
| **Abstain** | "Could not decide", always with a reason. Abstentions never enter the rates. |

### 0.1 Value matching in detail

**The question.** Does the chart show the numbers the hypothesis is about? To answer it, the verifier computes those numbers itself and then looks for them in the chart. It compares numbers, not wording, so a chart passes whatever its labels say, as long as it plots the right values.

**Terms used below**
- **Reference**: the hypothesis coded into fields. For example, `qty.root` = `MEDIAN(QUEUED_WAIT_SECONDS)` (the quantity) and `conditions` = "only queues tiny, nre-priority, diag, debug and lustre_scaling; one value per queue" (which rows, split how).
- **Stored chart**: the Vega-Lite JSON saved with the artifact. It holds the plotted data, the marks, titles and labels. This is the only thing counted as "the chart" (D1).
- **Trace**: a record made while re-running the artifact's Python script. It lists the values the script computed and which data columns each came from.

**Running example (H01, no-IR condition).** The hypothesis: the median queued wait differs across five Aurora queues. The chart is a bar chart with one bar per queue. Each bar has a label such as "146.0 s (n=214865)" and black rules showing a bootstrap 95% CI.

---

**Step 1: compute what the chart ought to show.** The reference is turned into one database-style query and run on the dataset:
- each filter becomes a row filter (keep only the five queues);
- each partition key becomes a group-by (one group per queue);
- the root becomes the aggregate computed per group (the median).

The result is a list of **cells**, one number per group. For H01 that is five cells: debug 94 s, lustre_scaling 95 s, nre-priority 101 s, diag 135 s, tiny 146 s.

Details that matter:
- **Always the complete dataset.** The stored chart was drawn when the script ran on all rows, so the reference is computed on all rows too. One dataset (GPU Node) is so large that its scripts are re-traced on a random 5-million-row sample. That speeds up tracing, but the sample's values don't equal the full-data values. So for GPU Node artifacts the verifier can't use the traced values as evidence of what the script computed; see Step 7.
- **Durations become seconds.** A wait stored as a time duration is converted to seconds before aggregating. A chart drawn in minutes or hours is still caught, by the unit scales in Step 3.
- **Roots with more than one reading.** Some quantities can be computed in more than one standard way. `ASSOCIATION(x, y)` is computed both as a Pearson and as a Spearman correlation. Each version (a "reading") is searched for separately, and the result records which one matched.
- **Contrasts get extra cells.** Take a hypothesis comparing two groups, e.g. H19: the median CPU efficiency of jobs requesting more than one GPU (A) vs exactly one GPU (B). Besides the two group values (A = 0.203, B = 0.037), the verifier adds every way a chart might show the comparison: A − B = 0.166, B − A = −0.166, A / B = 5.55 and B / A = 0.180. A chart that plots the difference in either direction, or the ratio, can still be matched. Which one matched also tells us the chart's operand order (A − B or B − A), which the comparator check needs. Pairwise hypotheses ("every pair of queues") get these extra cells for every pair, up to 60 groups.
- If the root can't be computed this way (e.g. a probability that only a fitted model can produce), the field abstains with that reason instead of guessing.

**Step 2: collect every number the chart shows into pools.** A pool is one source of numbers in the stored chart. They are kept apart because sources differ a lot in how easily they match by accident.

| Pool | What goes in | H01 example | Matches when |
|---|---|---|---|
| a data column | every value of one numeric column in the chart's embedded data | `median_wait` (the bar heights: 94, 95, 101, 135, 146), `ci_low`, `ci_high` | equal to within 1 part in a million |
| numbers in a text column | numbers written inside text values, such as data labels | from "146.0 s (n=214865)": 146.0 and 214865 | equal at the precision shown: "146.0" covers 145.95–146.05 |
| constants | fixed positions written into the spec, e.g. the height of a reference line | none in H01 | equal to within 1 part in a million |
| titles and text | numbers in titles, subtitles and text marks | from the title "… bootstrap 95% CI (500 resamples) … F = 9,515.7, p = 0": 95, 500 and 515.7 (see below for why not 9,515.7) | equal at the precision shown |
| render-time aggregates | only when the chart asks Vega-Lite to aggregate raw rows while drawing (e.g. "plot the median of these rows"). Since those results are not in the stored data, the verifier precomputes the likely ones: median, mean, sum, min, max and count of each numeric column, overall and per category | not used in H01 | equal to within 1 part in a million |

Numbers in text join a pool only if they show at least two significant digits and at most three decimals. "0.52" or "146.0" qualify; "1" or "0.5" don't, because they would match almost anything. A comma ends a number, so the H01 title's "9,515.7" is read as 9 (dropped, one digit) and 515.7, and its "p = 0" is dropped as well.

**Step 3: look for each cell in each pool, allowing for units.** A chart may show the same value in other units. Each cell is tried as is, then ×100 or ÷100 (proportion ↔ percent), then the seconds ↔ minutes / hours / days factors, then ×1000 / ×10⁶ / ×10⁹ and their inverses. So a proportion of 0.42 matches a bar at 42 (%), and a wait of 7,200 s matches a bar at 2.0 (hours). Cells whose value is exactly 0 are not searched for.

For H01, all five medians appear in the `median_wait` column, unscaled: 5 hits out of 5 cells.

**Step 4: one plotted number can't stand for many cells.** Different cells often have the same value. Without this step, a single number in the chart would be "found" once for every cell that shares its value. The rule:
- **Data column:** a value counts for at most as many cells as the number of times it appears in the column.
- **Numbers in text:** each distinct number counts once, however often it is written. A label repeated on every row of a table counts once. (This is strict: ten bars each labelled "38.5" also count once in their label pool, though their own data column can still count ten.)

*Example (H09, no-IR condition; real chart and data).* The hypothesis is about one GPU node: "the median GPU temperature of host x3001c0s1b0n0 is above the fleet median of 38.5 °C".

**The chart's summary table** (one row, verbatim from the stored chart; the chart also has a 39-bar temperature histogram and a rule at 38.5):

| label | median | lo | hi | n | p_value | diff | annotation |
|---|---|---|---|---|---|---|---|
| x3001c0s1b0n0 median | 32.5 | 32.25 | 32.5 | 279743 | 0.0 | -6.0 | median = 32.5  (95% CI 32.25–32.5) \| diff vs 38.5 = -6.0 \| sign-test p = 0 \| n = 279743 |

**A wrong reference.** Suppose the hypothesis had been coded without the host filter, as "the median GPU temperature of each host". Step 1 then gives one cell per host, 624 in all. Temperatures are recorded in steps of 0.25 °C, so many hosts share a median:

| host | median temp (°C) |
|---|---|
| x3001c0s1b0n0 (the hypothesis's host) | 32.5 |
| x3001c0s25b1n0 | 32.5 |
| x3003c0s1b0n0 | 32.5 |
| … 36 more hosts | 32.5 |
| x3001c0s1b1n0 | 32.25 |
| x3001c0s37b1n0 | 32.25 |
| … 23 more hosts | 32.25 |
| polaris-amn-01 | 8.75 |
| polaris-adminvm-01 | 0.0 |
| … 553 more hosts, 47 distinct values in all | |

59 hosts have a median of exactly 0; those cells aren't searched (Step 3), which leaves 565.

**The count, pool by pool** (15 pools, so the cutoff is 0.05 / 15 ≈ 0.0033; luck probability as in Step 5):

| pool | numbers in the pool | host cells found | without the rule: hits, luck | with the rule: hits, luck |
|---|---|---|---|---|
| `median` column | 32.5 | 39 | 39, 2 × 10⁻³² | 1, 0.93 |
| `hi` column | 32.5 | 39 | 39, 2 × 10⁻³² | 1, 0.93 |
| `lo` column | 32.25 | 25 | 25, 4 × 10⁻²² | 1, 0.78 |
| `annotation` text | −6.0, 32.25, 32.5, 32.5, 38.5, 95, 279743 | 64 | 64, 4 × 10⁻⁴⁰ | 2, 0.99 |
| histogram `count` column | 39 bar counts | 1 (polaris-login-04, median 9.0, equals one bar's count) | 1, 0.98 | 1, 0.98 |

- **Without the rule**, every pool but the histogram passes the cutoff, and the annotation wins: 64 hits of 565, coverage 0.11. The verifier would conclude that a chart of one host shows the per-host medians.
- **With the rule**, `median` holds 32.5 once, so it counts for 1 cell. The annotation writes 32.5 twice (median and upper CI), but as text it counts each distinct number once: 2 hits. No pool passes, which is correct.
- If the chart *did* show every host (one bar each), its `median` column would hold 32.5 thirty-nine times, and all 39 of those hosts could be matched.

For H01 nothing changes: the five queue medians are all different values, each found once, so the count stays 5 of 5.

**Step 5: ask whether that many hits could be luck.** Matching numbers can happen by coincidence, especially in big columns. So each pool is tested against **decoys**: numbers close to the real ones but deliberately wrong.
How it works:
1. **Decoys.** For each cell value, 40 decoys are made at 1%, 2%, …, 20% above and below it, rounded to the value's own precision.
2. **Chance rate of a cell.** The share of its decoys that would also be "found" in the pool, by the same search as Steps 3–4 (units included). A cell with no decoy found gets the floor, 0.001.
3. **Chance rate of a pool.** The average over the cells (over a sample of 100 when there are more).
4. **Luck probability.** If each cell were "found" with probability equal to the chance rate, how likely is at least this many hits? This is the binomial tail.
5. **Cutoff.** The pool matches if the luck probability is below 0.05 divided by the number of pools in the chart. More pools means more chances for a lucky match, so the bar gets stricter.

*Example (H01).* The chart's `median_wait` column holds 94, 95, 101, 135 and 146. The decoys for the debug queue (94 s), at whole seconds because 94 is a whole number; the two found in the column are in bold:

| | decoys at 1%, 2%, …, 20% |
|---|---|
| above 94 | **95**, 96, 97, 98, 99, 100, **101**, 102, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113 |
| below 94 | 93, 92, 91, 90, 89, 88, 87, 86, 86, 85, 84, 83, 82, 81, 80, 79, 78, 77, 76, 75 |

(102 and 86 appear twice: +8% and +9% both round to 102, −8% and −9% both to 86.) So 94's chance rate is 2 / 40 = 0.05: two of the other bars sit within 1–7% of it. The same for every cell:

| queue | median (s) | decoy range | decoys found in `median_wait` | chance rate |
|---|---|---|---|---|
| debug | 94 | 75–113 | 95, 101 | 2 / 40 = 0.050 |
| lustre_scaling | 95 | 76–114 | 94, 101 | 2 / 40 = 0.050 |
| nre-priority | 101 | 81–121 | 94, 95 | 2 / 40 = 0.050 |
| diag | 135 | 108–162 | 146 | 1 / 40 = 0.025 |
| tiny | 146 | 117–175 | none | floor, 0.001 |
| **the column** | | | | **average 0.0352** |

All 5 cells were found. By luck that has probability 0.0352⁵ ≈ 5.4 × 10⁻⁸.

The chart has six pools, so the cutoff is 0.05 / 6 ≈ 0.0083:

| pool | numbers in it | cells found | chance rate | luck probability | matches? |
|---|---|---|---|---|---|
| `median_wait` column | 94, 95, 101, 135, 146 | 5 / 5 | 0.0352 | 5.4 × 10⁻⁸ | yes |
| `label` text column ("146.0 s (n=214865)", …) | 94, 95, 101, 135, 146 and the job counts 66127, 73125, 84789, 192664, 214865 | 5 / 5 | 0.0352 | 5.4 × 10⁻⁸ | yes |
| titles and headings | 95 ("95% CI" in the subtitle and two tooltip headings), 500 ("500 resamples"), 515.7 (the F statistic, Step 2) | 1 / 5: lustre_scaling's 95 equals the "95" of "95% CI" | 0.0106 | 0.052 | no |
| `ci_high` column | 95, 97, 102, 137, 150 | 1 / 5: lustre_scaling's 95 equals debug's upper CI bound | 0.060 | 0.27 | no |
| `ci_low` column | 93, 93.475, 100, 134, 143 | 0 / 5 | 0.050 | 1 | no |
| `n_jobs` column | 66127, 73125, 84789, 192664, 214865 | 0 / 5 | 0.001 | 1 | no |

The two coincidences (95 in "95% CI", 95 as debug's upper bound) are exactly what the test is for. One hit out of five is not unlikely enough, so neither pool matches.

*A pool that can't match (H23, no-IR condition).* The chart embeds 60,000 sampled host-hours, each with its median GPU memory utilisation in a `med_mem` column. That column holds 643 distinct values between 0.125 and 100, in steps of 0.125.
- Take a cell of 30. All 40 of its decoys (24–36) are in the column, so its chance rate is 1.0.
- Take a proportion of 0.42. Its decoys 0.34–0.50 are all "found" as 34–50 (percent), so its chance rate is also 1.0.

With a chance rate of 1, the luck probability is 1 whatever the number of hits, so this column never matches. A five-row summary table like H01's almost never contains a decoy, so a few exact hits there are convincing.

**Step 6: keep the best pool.** If several pools pass, the one least likely to have matched by luck wins. When the root has several readings or contrast cells, a match covering at least half the cells is preferred over a smaller one. The result records:
- the pool and the reading;
- hits out of cells;
- **coverage**: the share of reference cells found in the chart;
- the chance rate and the luck probability;
- up to six matched cells, each with its computed and plotted value.

H01: pool `median_wait`, reading MEDIAN, 5 / 5 hits, coverage 1.0. The `label` text column ties with it at 5.4 × 10⁻⁸; on a tie the pool examined first is kept, and data columns are examined before text.

**Step 7: what the match is used for**

| Field / check | How the match is used |
|---|---|
| `qty.root` | A match → realized. The plotted values must also trace back to a computation in the script, not a number typed in by hand. Typed-in numbers → `asserted_unsupported`. |
| `conditions` | Realized only with coverage 1.0, i.e. every reference cell plotted. If the cells match only after changing the conditions (dropping a filter, pooling groups, using the chart's own filters, …), the conditions are `contradicted` (§2). |
| contrast orientation | If the matched cells are A − B (or B − A) values, the chart's operand order is known. |
| root `contradicted` | The search is repeated with a different aggregate of the same column (e.g. the mean where the reference says median). Only if that one matches is the root contradicted. |
| root `computed_not_shown` | The search is repeated against the values the trace says the script computed. A hit there but not in the chart means the script computed the number and never showed it. GPU Node artifacts can't be checked this way (their trace ran on a sample), so they abstain instead. |
| comparator | The matched cells are the values a reader would compare (§6). H01's five bars can be compared directly: `realized_recoverable`. |

**Known gaps**
- The verifier reads the chart's stored data and doesn't replay Vega-Lite's own data transforms: filters, binning, or `timeUnit` grouping defined inside the spec. The render-time aggregate pool covers common cases only roughly, and can include combinations the chart never draws.
- Thousands separators split a number in text: "9,515.7" or "n=214,865" is never found as 9515.7 or 214865. Plain data columns are unaffected.
- When the stored chart can't be reproduced from today's data (e.g. the Kestrel queue-wait charts), the root abstains (`irreproducible_spec`) rather than reporting a mismatch.

**Abstentions that apply to any field**
- `no_artifact`: the script failed.
- `reference_invalid`: the reference fails the lint.
- `render_failed`
- `verifier_error`
- `pending_codebook:F17`: uncertainty fields of H25, H27 and H33 (data spread vs uncertainty is undecided).
- `pending_codebook:CB-12`: sidedness written in a legacy uncertainty field.

**Checked from the other fields' evidence** (v7, §6a–6c): `qty.type`, `ref.type`, `event.partition`. They run after the root, ref.value and comparator, and reuse what those checks found; nothing is executed again.

---

## 1. `qty.root` (the quantity)

| Outcome | When |
|---|---|
| `realized_recoverable` (depicted root) | The root is DISTRIBUTION / FUNCTION / a bare column, and a plotted field's traced lineage derives from those columns. Otherwise `abstain(depicted_not_found)`. |
| `abstain(irreproducible_spec)` | The stored spec cannot be reproduced from the current data (e.g. Kestrel queue_wait). |
| `abstain(<executor reason>)` | The reference cannot be executed: `unsupported_function`, `model_estimated_unsupported` [4], `model_prediction_unsupported` [1] (`P(y)` of a column under a model, i.e. the model's predicted outcome; H12's IR root), `unexecuted_conditions` [4]. |
| `realized_asserted` [15] | A pool matches the cells under the reference analysis set, or under one of the relaxed sets listed in §2. Lineage gate applies. |
| `contradicted` | Not matched; but a **different aggregate of the same column** (MEDIAN / MEAN / SUM / MIN / MAX) that the traced lineage suggests *does* match a pool. |
| `realized_recoverable` [1] | Not matched; but an ASSOCIATION / CORR / SLOPE recomputed from two plotted raw columns equals the reference (exact, or within 0.02). |
| `computed_not_shown` | Not matched in the chart, but matched in the **computed pool**, i.e. values the script produced at runtime. |
| `abstain(no_match` [4] `/ sampled_trace)` | None of the above. |

When several of the three "not shown" outcomes apply, precedence decides.

## 2. `conditions` (filters, partitions, arms)

Conditions are decided together with the root, by asking which analysis set reproduces the plotted values.

| Outcome | When |
|---|---|
| `realized_asserted` [13] | The root matched under the **reference** analysis set, covering every cell, and every condition was executable. |
| `contradicted` | The root matched only under a relaxation: drop a filter, drop all filters, pool the groups, pool the arms, add the chart's own traced filters, the chart's analysis set, or the complement of a filter. Also when the root partly matched but a relaxation matches more cells. Lineage gate applies. |
| `abstain(chart_finer_partition)` [1] | It matched only when the chart's extra groupings are added: the chart stratifies further, so the pooled values aren't shown. |
| `abstain(partial_match)` | Reference cells are partly plotted and no relaxation explains why. |
| `abstain(<root's reason>)` | The root was not realized (`no_match`, `unexecuted_conditions`, `depicted_root`, …). |

Showing the complement or other groups *as context* next to the reference cells is not a contradiction.

## 3. `qty.model` (tests / models)

Traced calls are mapped to families through `families.json`.

| Reference | Outcome | When |
|---|---|---|
| `[]` | `realized_asserted` (confirmed absent) | Complete trace with no test or model call. |
| `[]` | `added(chart` [1] `/ code_only` [2]`)` | A call the reference doesn't name. `chart` if any call's output reaches the chart, else `code_only`. Can't tell (sampled trace) → `abstain(shown_undetermined)`. |
| list | `contradicted` [1] | (a) A same-family call whose `alternative` contradicts `params.alternative` (CB-12: one- vs two-sided; greater vs less only for symmetric families). (b) No same-family call, but a call with the **same structure, different family** (e.g. ANOVA vs Kruskal–Wallis). |
| list | `realized_asserted` [16] | A same-family call whose output reaches the chart. |
| list | `computed_not_shown` | A same-family call whose output doesn't reach the chart. |
| list | `abstain(no_traced_model_call` [3] `/ family_not_traced / shown_undetermined` [7] `/ mixed_model_outcomes)` | Otherwise. With several models: contradicted if any model is contradicted, else only a unanimous outcome counts. |

"Output reaches the chart" means a plotted field has model / test lineage, or a value from that call's computed pool is found in a shown pool.

## 4. `qty.uncertainty.*` (type, value, form, propagation)

**What counts as shown uncertainty:**
- interval marks: errorbar / errorband, or a rule / area / bar with x2 / y2;
- distribution marks: boxplot, density, binned bars, a scatter of more than 60 raw points;
- chart text: "p =", "p-value", α, "CI", "confidence", "bootstrap", BIC / AIC / WAIC / LOO, "posterior", "credible".

**What counts as computed:** traced interval calls, test calls, model calls, and resampling.

**A. The reference doesn't mention the subfield** (NA / null / `none`, whatever the type; v5)

| Outcome | When |
|---|---|
| `realized_asserted` (confirmed absent) | No uncertainty in the chart or the trace. |
| `added(chart)` [20–23 per subfield] | The chart shows uncertainty. `what` = the inferred type (modeled / derived) or the forms. For propagation, `what` = `captured`. |
| `added(code_only)` | Only the trace has it. For propagation, `what` = `collapsed`. |

**B. The reference type is `underspecified`:** this is an open slot (§7).

**C. The reference states a value**

| Subfield | realized_asserted | computed_not_shown | otherwise |
|---|---|---|---|
| type | modeled needs a model or test call, derived needs resampling or an interval call; and the chart shows uncertainty | confirmed but not shown | `abstain(type_not_confirmed)` [3] |
| form | a reference form is among the shown forms | among the computed forms | `abstain(form_not_confirmed)` [2] |
| value | a token from the reference (word of 3+ letters, or a number like "95%") appears in the chart text | appears in the traced call arguments | `abstain(value_not_confirmed)` [2] |
| propagation (v6) | reference `captured` and the chart shows uncertainty; **or** reference `collapsed` and only the code has it | reference `captured`, only the code has it | reference `collapsed` but the chart shows it → `added(chart)` |

Nothing in the chart or trace → `unencoded`, for every subfield.

Interval-based `realized_asserted` goes through the lineage gate (interval bounds that are literals → `asserted_unsupported`).

**Uncertainty is never `contradicted`.**

## 5. `ref.value` (the threshold)

| Outcome | When |
|---|---|
| `abstain(reference_not_applicable` / `non_numeric_reference` [2]`)` | The reference is NA, or a computed reference such as "fleet median (38.5)". |
| ᚦ → open slot | See §7. |
| `abstain(orientation_unknown)` [5] | Ordered contrast with unknown orientation, and the chart states the value under either reading (k, −k, 1/k). |
| `realized_asserted` [14] | A stated claim `<op> k` in chart text (read reflected if the orientation is reversed), or a **reference rule drawn at k** (any scale). |
| `contradicted` | (a) Reversed orientation and the chart states the reference value literally: a claim about the opposite contrast. (b) The chart has **exactly one** inequality claim, with a different non-zero value. |
| `realized_recoverable` [1] (v6) | k is the neutral value (0 for a difference / association, 1 for a ratio) and the comparator is recoverable among the cells or from a trend line (§6). |
| `unencoded` [6] | No claim and no rule. |

Claims: `<op> <number>` in titles and text marks. A p-value claim ("p < 0.01") counts only when the reference's uncertainty form is p-value.

## 6. `comparator`

| Outcome | When |
|---|---|
| `abstain(reference_not_applicable` / `non_standard_comparator` [2]`)` | NA; BETWEEN / NOT BETWEEN / IN are not checked. |
| ᚦ → open slot | See §7. `!=` is checked here as "differs", and opens a direction slot only for two operands (§7). |
| `realized_asserted` [10] | A claim at the reference value with the same op (mirrored op if the orientation is reversed). |
| `abstain(orientation_unknown)` [7] | Ordered contrast, unknown orientation, and a claim whose op or its mirror is at ±k. |
| `contradicted` | A claim **at the reference value** with a different op. Reversed orientation: a claim restating the reference literally. |
| `realized_recoverable` [5] (v6) | No claim, but the comparison can be read off the chart. Whether it **holds** is recorded, not judged. See the conditions below the table. |
| `unencoded` [6] | Otherwise. |

When `realized_recoverable` applies:
- **Cells:** every reference cell is plotted under the reference analysis set, with the root matched at full coverage. Matching only under a relaxed or finer set doesn't count (e.g. H19 c1). If only the contrast itself is plotted, both orientations present → `abstain(orientation_unknown)`.
- **Operands:**
  - Among cells (ref.value ᚦ / NA / neutral): the cells are enough.
  - Against a threshold: the threshold must also be drawn or stated.
  - An association / slope recovered from points has no cells. It is readable only with a **line of best fit** (Vega-Lite `regression` transform, or a line of traced model predictions; *not* loess) or a **reference line** (reference rule, or a y = x diagonal) in the chart. A bare point cloud stays `unencoded`.

## 6a. `qty.type` (level, contrast, association, distribution)

The reference kind is read from the first token: `diff-…` is a difference and `ratio-…` a ratio, so the outer contrast decides (`diff-of-ratio` is a difference). Then the kinds `level`, `association` and `distribution`.

| Outcome | When |
|---|---|
| `abstain(root_not_realized)` [14] | `qty.root` is not realized, so the plotted cells are unknown. One exception, below: a level reference whose contrasts are plotted. |
| `realized_recoverable` / `abstain(depicted_root)` [1] | Depicted root (DISTRIBUTION / FUNCTION / bare column): recoverable if the chart shows a distribution mark, else abstain. |
| **Contrast reference** | |
| `realized_asserted` | The root matched a contrast cell of the reference's kind (difference or ratio). |
| `contradicted` | The root matched contrast cells of the **other** kind only: a ratio plotted for a difference reference, or the reverse. |
| `realized_recoverable` [1] | The root matched the arms, no contrast cell is plotted, and **every operand** is plotted specifically in some pool (found there with a chance rate below 0.05). H19 c2 plots both arms. |
| `unencoded` [2] | Arms only, and an operand is not plotted. H31: the chart's P75 rule is 12,884 s; the reference P75 on the full data is 19,221 s. Only the MAX arm matches. |
| **Level reference** | |
| `realized_asserted` | The root matched level cells. |
| `contradicted` | The root matched contrast cells instead, or (root not realized) differences / ratios **between the reference cells** match a pool. The verifier forms these pairs itself from the reference execution, every ordered pair of cells of one reading, both kinds, up to 60 groups. |
| **Association reference** | |
| `realized_asserted` | The root matched an association reading (Pearson / Spearman / slope cells). |
| `realized_recoverable` / `unencoded` | The association was recomputed from plotted points. Recoverable only with a trend line, i.e. a line of best fit or a reference line (same rule as the comparator, §6); a bare point cloud is unencoded. |

## 6b. `ref.type` (threshold, computed, absent)

**Referent elements** are the reference rules in the chart and the stated inequality claims (`> 100`, `>= 0.10`; a statistic reported with `=` is not a referent). Two exclusions:
- A rule at one of the quantity's own values (a reference cell, or a plotted value the root matched) marks the estimate, not a referent. Example: H09 draws its estimate 32.5 as a rule.
- When the root is not realized, the quantity's plotted values are unknown, so rules and claims whose lineage is not literal are held back. Only held-back elements → `abstain(root_not_realized)` [1] (H23 c2).

**Which element is the referent.** When `ref.value` is a number k and some elements sit at k, −k or 1/k (rules at any scale), those are the referent and the rest stay in the witness as `context`. Both operand orders are accepted because orientation changes how a claim reads, not which line is the referent. Example: H31 draws a literal rule at 100 plus computed rules at MAX and at the chart's own P75, so only the rule at 100 counts.

**Lineage decides the type:** a script literal is a threshold, a computed value is computed. Data rules take their pool's lineage. A datum rule is literal when its value is a script literal. Claims are literal or unknown.

| Reference | Outcome | When |
|---|---|---|
| `absent` | `realized_asserted` (confirmed absent) | No referent element. |
| `absent` | `added(chart)` [2] | A referent element. `what` = the element ids. H01 c1 draws a computed rule at 114 next to the per-queue cells. |
| threshold / computed | `realized_asserted` [20] | An element of the reference's type. |
| threshold / computed | `contradicted` [2] | Only elements of the other type. H09: the script hard-codes `REF = 38.5` where the NL reference calls for the fleet median, so a threshold is drawn where a computed referent is expected. |
| threshold / computed | `abstain(lineage_unknown)` | Elements, none with a traced lineage. |
| threshold / computed | `realized_recoverable` [1] | No element, but ref.value is the neutral value recovered with the comparator (§5). H19 c2. |
| threshold / computed | `unencoded` [4] | No element. |

`ref.type` judges the kind of referent, not its value. Whether the value equals the reference value stays `ref.value`'s job.

## 6c. `event.partition` (single, omnibus, pairwise, stratified)

Decided from which analysis set the root matched under (§2) and how many partition cells are plotted.

| Outcome | When |
|---|---|
| `abstain(root_not_realized` [14] `/ depicted_root` [1]`)` | Root not realized, or depicted. |
| `added(chart)` [1] | The root matched only under the chart's finer partition (the chart stratifies further than the reference). `what` = "finer partition". H19 c1 (NL). |
| `realized_asserted` [13] | `single`: the root matched under the reference analysis set. `omnibus` / `pairwise` / `stratified`: matched under the reference set with **every** partition cell plotted. |
| `contradicted` | The root matched only after pooling the groups (the chart shows one pooled value where the reference compares groups). |
| `unencoded` [1] | Matched, but some partition cells are not plotted and no pooling explains it. H19 c1 (IR, stratified): 21% of cells. |

## 7. Open slots (ᚦ, `underspecified`, `!=` direction)

**Which slots exist** (`Reference.open_slots`):
- ref.value ᚦ → *extent*
- comparator ᚦ → *direction*
- comparator `!=` → *direction*, **only for two operands**: two contrast arms, or a quantity vs a threshold. Not when cells are compared with each other across a partition (H01, H05).
- uncertainty type `underspecified` → *uncertainty form*
- ᚦ inside a condition → *breakpoint*
- ᚦ in a model's predictors / params → *predictors* / *component*

**Detectors** (one slot row each, kept as evidence):

| Slot | specialized (where) | left_open | abstain |
|---|---|---|---|
| direction | an inequality claim at the reference value (chart); a one-sided `alternative=` kwarg (code_only); text naming both arms with a comparative ("A higher than B", "A > B") (chart); a one-sided band (chart) | **never** | `no_closed_pattern`; `orientation_unknown` (a claim, but the operand order is unknown) |
| extent | a reference rule at a non-zero value (chart); an inequality claim (chart); a non-zero null-value kwarg such as `mu` / `popmean` (code_only) | the search found nothing | `orientation_unknown` (a claim, but the operand order is unknown) |
| breakpoint | a traced filter on the attribute whose constant is a script literal (chart if the number is in chart text, else code_only) | a filter on the attribute, but the constant was estimated from the data | `no_commitment_found` |
| predictors | the same-family call uses columns beyond the reference's variables (code_only) | no extra columns | `no_traced_model_call` |
| component | **any** traced same-family call: class + kwargs (code_only) | never | `no_traced_model_call` |
| uncertainty form | forms shown (chart) / only computed (code_only) | no uncertainty anywhere | none |

A ᚦ in a model outcome, or a whole-field ᚦ elsewhere, gives `abstain(no_detector)`.

**Composition into the field** (v6, `compose_slots`):
- **Whole field open** (ref.value ᚦ, type `underspecified`):
  - left_open → `realized_asserted`, detail "kept open" [3]
  - specialized → `added(where)` [10]
  - slot abstain → field abstain
- **Part open** (`!=` direction, breakpoint, model params): the field keeps its own verdict. A specialized slot raises it to `added(where)` unless that verdict is contradicted, asserted_unsupported or abstain.

---

## 8. What happens downstream

| | |
|---|---|
| Violations | `contradicted` → `NL_VIS_MISMATCH` / `IR_VIS_MISMATCH` (ERROR). `added(chart)` → `NL_VIS_ADDED` / `IR_VIS_ADDED` (WARN). `added(code_only)` → none. |
| Rates (report) | Decided cells = everything except abstain and NA. Realized ≥, contradicted ≥ and added (chart) ≥ are lower bounds over decided cells. Slot rows are not cells. |
| Additions inventory | Chart elements that no verdict's witness lists, in closed classes. It never changes a verdict. Elements listed by an `added` verdict count as linked. |
| Mutation suite (dev) | 113/117 detected (0.966), 0 false alarms over 61 controls (v6: 94/98). The v7 operators `swap_contrast_kind` (diff ↔ ratio) and `swap_ref_type` (threshold ↔ computed) are detected 2/2 and 17/17; the 4 flagged cells are H19 c1 qty.root, as before. `open_slot` / `reverse_arms` mutations target only values the chart asserts. |

## 9. Heuristics worth a second look

1. **Comparator contradiction from any claim at the reference value.** Any `<op> k` text at the reference value with a different op contradicts. A non-p-value number that happens to equal k can trigger it; this is the H02 c2 "alpha = 0.01" audit item. The p-value filter covers only text right after "p" / α.
2. **ref.value contradicted by a single claim.** If the chart has exactly one inequality claim with another non-zero value, ref.value is contradicted, whatever that claim is about.
3. **Model variables are recorded, not used.** Whether the traced call uses the reference's outcome / predictors (`variables_matched`) is in the witness but doesn't change the outcome. Family alone decides.
4. **Distribution marks count as uncertainty** (boxplots, histograms, dense scatters). This drives many `added(chart)` cells (e.g. H12, H21, H23) and is the open F17 question.
5. **The direction detector never returns `left_open`**, only specialized or abstain. The component detector specializes whenever a call exists.
6. **Uncertainty value matching is token-based**: any 3-letter word from the reference appearing in the chart text counts.
7. **Trend lines** (v6) are validated only on synthetic charts. No dev artifact exercises them; H16, H20 and H22 (test) are the cases.
8. **Level → contradicted only sees pairwise contrasts** between reference cells of one reading. A contrast against a fleet value, or between pooled groups, is not found; the field then abstains with the root.
9. **Referent claims are inequality-only.** A threshold stated as prose ("the 100× line") or reported with `=` is not a referent.
10. **Computed referents are held back when the root is not realized**, because a computed rule may mark the estimate itself. A literal referent still counts.
11. **"Every operand plotted"** (qty.type, arms only) means each operand is found in some pool with a chance rate below 0.05, judged one value at a time. A lone value in a small pool passes easily.
12. **The referent is picked by value.** Without a numeric ref.value (ᚦ, a computed expression), or with no element at it, every referent element counts, and a chart with both a literal and a computed line satisfies either reference type.
