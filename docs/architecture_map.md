# Architecture map: SI extraction and VIS verification

Status as of tag `pre-verification` (2026-12-09). From this tag, the legacy v2 / v2llm evaluation
(`results/run_20260825_combined/eval/{v2,v2llm}_codebook_*.json`) reproduces exactly, offline.

All paths are relative to `campsite/campsite_lib/extract/`.

| Role (verification plan) | Module(s) | Notes |
|---|---|---|
| IR extractor | `ir_extractor.py` (`extract_ir`), `ir_comments.py` (LLM comment channel) | Deterministic rules over the IR AST with LET bindings resolved. Output goes through `codebook.canonical_fields`. Used as the c1 IR reference. |
| Runtime tracer | `vis_trace.py` (`run_traced` → `Trace`) | Patches pandas/altair; proxies numpy/scipy/statsmodels. Records `Lin` lineage per value (columns, filters, group, agg, transform), test/model calls (`_test_wrap`, `_wrap_instance`). `Trace.values` and the executed spec are **not** persisted. |
| Vega-Lite spec reader | `vis_views.py` (`build_view_tree`), `vis_static.py` (comments, test mentions, IR leakage) | Leaf views with layer roles (estimate / interval / reference / distribution / text) and texts. |
| Evidence bundle (legacy) | `vis_facts.py` (`build_vis_facts`, `facts_for_run`) → `<art>/vis_facts.json` | Keys: `render_failed, error, seconds, views, datasets, plotted, events, tests, resampling, static`. No schema version, IDs or hashes. GPU Node is traced on a 5M-row sample. |
| VIS field rules (SI inversion) | `vis_fields.py` (`extract_vis`) | The deterministic v2 extractor: vis facts → SI values. Retired in phase 5: only `extract.run --legacy-vis-extraction`, `check_artifacts(legacy_vis=True)` and `evaluate.py` (v2) use it. Its formula/model-variable helpers moved to `model_vars.py`, which the verifier imports. |
| LLM VIS coder (SI inversion) | `vis_coder.py` (`code_vis`, `build_examples`, `CODER_FIELDS`) | v2llm. Cached in `<art>/vis_coder.json`. Legacy only (`--legacy-vis-extraction --coder`, `evaluate.py` v2llm). Replaced on the default path by `verify/compat.py`. |
| Codebook and comparator | `codebook.py` (`normalize`, `to_canonical`, `ROOT_FUNCTIONS`, `MODEL_FAMILIES`, `_FAMILY_PATTERNS`, `TEST_FAMILIES`), `values.py` (`parse_expr`, `canonicalize`), `compare.py` (`StructuralComparator`), `orientation.py` | `parse_expr` is lenient (never raises). The family mapping lives in two overlapping tables. |
| Ground truth | `ground_truth.py`, `build_nl_gt.py` → `nl_ground_truth.json`, `gt_split.json` | NL reference = the standardized sheet. Reviewed IR/VIS codes = comparisons + `corrections.json` + `gt_overrides.json` (run_20260825_combined only). |
| Extensional verifier (prototype) | `si_exec.py` (polars executor), `si_verify.py` (target–decoy matching, relaxations) | Frozen as the prototype record (pass/fail/abstain on `qty.root` and `conditions`); reports in `eval/verify_{dev,test}.json`. |
| Verification (new) | `verify/` | Phases 1–7: `reference.py`, `lint.py`, `executor.py`, `families.py`, `facts.py`, `verifier.py` (v6: `compose_slots` folds open-slot rows into their field — kept open → realized, specialized → `added`; propagation captured / collapsed; comparator `realized_recoverable` read off the plotted cells; v7 `check_types`: `qty.type` from the kind of cells the root matched, `ref.type` from referent lineage, `event.partition` from cell coverage / the analysis set matched), `specialize.py` (open-slot detectors; their `slot:` rows stay as evidence), `additions.py` (phase 4b), `witness.py`, `run.py`, `derivability.py`, `mutate.py` (phase 7, mutate-v2 adds `swap_contrast_kind` / `swap_ref_type`: mutation / metamorphic suite; `tests_real/test_verify_mutation.py` runs it on synthetic data), `pipeline.py` (phase 5: verdicts → display strings, comparison rows, `NL_VIS_MISMATCH` / `IR_VIS_MISMATCH` violations for contradicted fields and `NL_VIS_ADDED` / `IR_VIS_ADDED` (WARN) for `added` in the chart, `vis_verdicts.json` record, `verify_in_memory` for the widget), `report.py` (phase 6: verdict table, coverage, rates as bounds incl. the `added` class (verify-v4: information the reference marks absent; v5: uncertainty NA reads as `none`; v6: also a value the reference leaves open or uncertainty it collapses), c1/c2 profiles, NL→IR report with extensional roots and ᚦ diff, drift attribution, commitments, additions; `report.md`), `compat.py` (phase 5 LLM compatibility tier: one closed question per abstained field, compatible / incompatible / cannot_tell, sees only the stored chart; cached in `<art>/vis_compat.json`; reported separately, never changes a verdict). |
| Pipeline / evaluation drivers | `run.py` (post-hoc extraction), `evaluate.py` (`EXTRACTORS`: displayed / v2 / v2llm), `check.py` (widget path) | `run.py` and `check.py` verify by default (`verify.run.Session` / `pipeline.verify_in_memory`); the old path is behind `--legacy-vis-extraction` / `legacy_vis=True` and reproduces HEAD output. `evaluate.py` keeps scoring the legacy extractors so v2 / v2llm stay reproducible. |

## Legacy data flow (`--legacy-vis-extraction`)

```
visualization.py ──run_traced──► Trace ──build_vis_facts──► vis_facts.json ──extract_vis / code_vis──► si_vis.json
ir.txt ──parse_hypothesis──► AST ──extract_ir──► si_ir.json
si_nl.json / si_ir.json / si_vis.json ──StructuralComparator──► comparisons, violations
```

## Data flow after phases 1–4

```
nl_ground_truth.json ──load_nl_references──► Reference (nl)
ir.txt ──extract_ir + canonical_fields──► Reference (ir)
visualization.py + vega_lite.json ──build_facts──► verification/facts/<cond>/<hyp>.json  (hashed store)
Reference + facts + dataset ──verify──► verdicts.jsonl + witnesses.jsonl (regenerable)
```

## Data flow after phase 5 (default `extract.run`, widget `check_artifacts`)

```
si_nl.json / si_ir.json ──StructuralComparator──► NL→IR comparisons
Session.verify_artifact (facts + NL / IR references) ──► vis_verdicts.json per artifact
verdicts ──pipeline.vis_comparisons──► VIS column (verdict display; "not checked" for fields without a check),
                                       contradicted → NL_VIS_MISMATCH / IR_VIS_MISMATCH violations
abstained fields ──compat.ask (opt-in, --llm-compat-tier)──► vis_compat.json (separate section)
```

Only hypotheses the split guard allows are verified (default `--split dev`); the rest get a
"not verified (test split locked)" record. The widget path builds facts in memory (`facts.facts_in_memory`)
from the loaded DataFrame and verifies against the NL fields and / or the IR.
