# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install
pip install -e .
npm install

# Build frontend (TypeScript → static/campsite.js)
node esbuild.config.js

# Run all tests
pytest tests/test_campsite_lib.py -v

# Run a single test class or test
pytest tests/test_campsite_lib.py -v -k "TestIRParser"
pytest tests/test_campsite_lib.py -v -k "test_parse_simple_expectation"

# Format Python (line-length 88, py310)
black campsite/
```

There is no lint step (no mypy/flake8 configured). `watch.sh` provides esbuild watch mode but requires `inotifywait` (Linux only).

### SI extraction v2 (`campsite/campsite_lib/extract/`)

Post-hoc extraction and evaluation, run over a finished pipeline run (the pipeline itself still uses the legacy extractors in-run):

```bash
# Re-extract a run → new run dir results/<run>_v2_<stamp>. Default: IR extractor + VIS verification
# (vis_verdicts.json per artifact; only --split dev hypotheses are verified unless the test guard passes)
python -m campsite.campsite_lib.extract.run results/<run> [--comments] [--offline] [--split dev|test|all] [--llm-compat-tier]
# Old VIS SI inversion (si_vis.json), reproduces the pre-phase-5 output
python -m campsite.campsite_lib.extract.run results/<run> --legacy-vis-extraction [--coder] [--retrace]
# Score extractors against the human codes (dev/test split in extract/gt_split.json)
python -m campsite.campsite_lib.extract.evaluate results/run_20260825_combined --extractor v2|v2llm|legacy --split test
# Tests that need the real numpy/pandas/altair stack (tests/conftest.py stubs them)
pytest tests_real -v
```

- `codebook.py` / `values.py`: canonical vocabulary (human coding is canonical), lenient parser for the human code syntax, structural normalisation. `compare.py`: codebook-based comparator (also used by `recompare.py`); comparator / ref.value are orientation-aware via `orientation.py` (`a - b >= k` ≡ `b - a <= -k`, operand order from the NL model list, the IR AST and the VIS `delta = a - b`; callers pass `orders_for(...)`).
- `ir_extractor.py`: deterministic IR rules over the AST with LET bindings resolved; `ir_comments.py`: LLM channel for IR comments.
- `vis_trace.py` (runtime tracer), `vis_views.py`, `vis_static.py`, `vis_facts.py` → `vis_facts.json`; `vis_fields.py` (deterministic VIS rules) and `vis_coder.py` (LLM coder for the residue, limited to `CODER_FIELDS`) are legacy SI inversion: used only by `--legacy-vis-extraction`, `check_artifacts(legacy_vis=True)` and `evaluate.py` (v2 / v2llm). `model_vars.py` holds the formula / model-variable helpers shared with the verifier.
- Ground truth: `ground_truth.py` (comparisons + `corrections.json` + `gt_overrides.json`); adjudications live in `results/run_20260825_combined/gt_adjudication.md` and are applied by `build_gt_overrides.py` there.
- NL ground truth is the standardized coding sheet `normalized_ground_truth_docs/NL_ground_truth_standardized.xlsx` (output of `apply_review.py` over the vocabulary review). `python -m campsite.campsite_lib.extract.build_nl_gt` turns it into `extract/nl_ground_truth.json` (read by `ground_truth.py`; the `nl` entries in `corrections.json` are no longer applied) and `normalized_ground_truth_docs/NL_ground_truth_standardized.csv` (pipeline / `recompare` input). Rerun it after editing the sheet, then refresh `si_nl.json` in source runs. Propagation notes and open review items: `normalized_ground_truth_docs/PROPAGATION.md`.
- Canonical vocabulary follows the review workbook's Codebook/Families sheets (`PROPORTION`, `COUNT(*)`, `QUANTILE(x, q)`, `ASSOCIATION`, `ALL`/`COMPLEMENT`, `{"cross": [...]}`, unit-change = time column + grain, qty.model `{family, params, outcome, predictors, spec}`). `codebook.normalize` maps legacy forms (old IR/VIS codes, current extractor output) onto it; `values.canonicalize` does this for expressions while `parse_expr` keeps the parse-level forms `si_exec` executes. The IR/VIS extractors keep working names internally (CORR, PERCENTILE, cross-product) and convert at their output boundary with `codebook.to_canonical` / `canonical_fields` (display form; invariant `normalize(v) == normalize(to_canonical(v))`); `ir_comments` (`ir-comments-v3`) and `vis_coder` (`vis-coder-v2`) prompts use the standardized vocabulary, and their output and the coder's worked examples go through the same converter. Pre-change LLM caches are archived in `results/<run>/_llm_cache_pre_vocab.tar.gz`.
- Verification (`extract/verify/`, replacing VIS SI inversion; plan rev. 2 in `vis_verification_implementation_plan(2).md`, map in `docs/architecture_map.md`): checks each VIS artifact against a reference SI (NL for c1/c2, IR extractor output for c1). Per field one of `realized_asserted | realized_recoverable | computed_not_shown | asserted_unsupported | contradicted | added(where=chart|code_only) | unencoded | abstain(reason)`; `added` (verify-v4) is information the reference marks absent: a CI / p-value / interval in an uncertainty subfield the reference leaves NA / null / `none` (v5: NA means the hypothesis does not mention it and reads as `none` whatever the type), a traced test / model when `qty.model` is `[]` (where from `_call_shown`; undeterminable → `abstain(shown_undetermined)`), a value the reference leaves open (v6, below), uncertainty the reference collapses (v6 propagation). It is drift of its own class, never `contradicted`; with nothing added these fields are confirmed absent (`realized_asserted`). Propagation (v6): uncertainty in the chart = `captured`, computed but not shown = `collapsed`; reference captured vs collapsed → `computed_not_shown`, reference collapsed vs captured → `added(chart)`. Open slots (ᚦ, `underspecified`, comparator `!=` as direction only for two operands — two arms or quantity vs threshold, not across a partition) get `slot:<field><path>` evidence rows (`specialized(value, where=chart|code_only) | left_open | abstain`); v6 composes them into the field's verdict (`verifier.compose_slots`): whole-field slot kept open → `realized_asserted` (detail `kept open`), specialized → `added(where)`, undecided → the slot's abstention; a partial slot raises the field's own verdict to `added` when specialized unless it is contradicted / asserted_unsupported / abstained. Every non-abstain carries a content-hashed witness listing the chart `elements` it accounts for. Only the stored chart counts as shown (D1); value-based `realized_*` require `computed` lineage (`literal` → `asserted_unsupported`, `unknown` → `abstain(lineage_unknown)`); ref.value / comparator are exempt (a threshold comes from the hypothesis), but for an ordered two-arm contrast a claim only counts once the chart's operand order is established extensionally (the root matched plotted contrast cells of one orientation); otherwise `abstain(orientation_unknown)`. v6: without a claim the comparator is `realized_recoverable` when every reference cell is plotted under the reference analysis set (`ctx.root_cells`) and every operand is in the chart — among cells (ref.value ᚦ / NA or the contrast's neutral 0 / 1) the cells suffice, against a threshold it must be drawn (reference rule) or stated; `holds` is recorded in the witness, not judged; a neutral ref.value (0 / 1) is then `realized_recoverable` too. An association / slope recovered from plotted points (no matched cells) is readable only with a line of best fit (Vega-Lite `regression` transform or a line of traced model predictions; not loess) or a reference line in the chart (`verifier.trend_lines`); a bare point cloud stays `unencoded`. v7 (`verifier.check_types`) verifies `qty.type`, `ref.type` and `event.partition` from the evidence the other checks collect: qty.type from the kind of cells the root matched (a contrast reference: its difference / ratio cell plotted → `realized_asserted`, all operands only → `realized_recoverable`, only the other kind → `contradicted`; a level reference with contrasts between its cells plotted instead → `contradicted`; an association from points needs a trend line); ref.type from referent elements (reference rules, stated inequality claims; rules at the quantity's own values excluded, computed rules held back when the root is not realized; elements at a numeric ref.value — k, −k, 1/k — are the referent when present, the rest is context) by lineage, literal = threshold, computed = computed, swapped → `contradicted`, a referent where the reference has none → `added(chart)`; event.partition: single realized by the reference cells, omnibus / pairwise / stratified need every partition cell plotted, pooled groups → `contradicted`, a finer chart partition → `added(chart)`. A plotted value accounts for at most as many reference cells as it occurs in the pool (text numbers once per distinct value). Chart content no witness accounts for → `additions.jsonl` (closed classes, never drift); elements an `added` verdict lists are linked and leave that inventory. Modules: `reference.py` (strict loader; ᚦ / `underspecified` / `[]` / `NA` markers, `open_slots()`), `executor.py` (polars, full data, durations in seconds), `facts.py` (VisFacts v3 `results/<run>/verification/facts/<cond>/<hyp>.json` + `<hyp>.computed.npz`, hashed against script / spec / dataset; shown pools from the stored spec, computed pool from the trace, `pool_lineage`, `shown` views/texts, `table_alias` for sampled traces), `verifier.py`, `specialize.py`, `additions.py`, `run.py`, `derivability.py` (whether qty.type / event.partition follow from the other fields; untestable on the 36 references), `mutate.py` (phase 7: mutation / metamorphic suite), `pipeline.py` (phase 5: verdict display strings, VIS comparison rows — a field without a verdict reads `not checked` — contradicted → `NL_VIS_MISMATCH` / `IR_VIS_MISMATCH` violations (ERROR), `added` in the chart → `NL_VIS_ADDED` / `IR_VIS_ADDED` (WARN), the `vis_verdicts.json` record, `verify_in_memory` for the widget), `report.py` (phase 6: derived from the stored verdicts / additions plus the references, never re-runs scripts: per-artifact verdict table in SI shape, coverage with abstain reasons per field, rates as bounds over decided cells (`added` is decided, split into chart / code only, with its own bound over chart additions) with `not_applicable` (reference NA) counted apart from abstentions (composed slot fields are decided cells), c1 vs c2 outcome profiles, NL→IR in codebook vocabulary with structurally different roots compared extensionally and the ᚦ diff, c1 drift attribution (NL→IR × VIS-vs-IR × VIS-vs-NL; unlisted combinations stay `other:<a>/<b>/<c>`), specialization stages, silent vs visible commitments, additions), `compat.py` (phase 5 LLM compatibility tier, opt-in via `--llm-compat-tier`: one closed question per abstained field, compatible / incompatible / cannot_tell, sees only the chart; cached in `<art>/vis_compat.json`, reported in a separate `compat` section, never changes a verdict). `verify.run.Session` is shared by `verify.run` and `extract.run`; `facts.facts_in_memory` builds facts without the store. Conditions use CB-11 syntax (`EACH(attr) [AS $a]`; filters as full predicates incl. `attr IN TOP(k, BY agg)` / `NONMISSING(attr) = True`; contrast arms as a list of two predicates; LOP `^` / `v`): `values.cb11_condition` converts legacy values in the reference loader, `to_canonical` and `normalize`, and `executor.compile_condition` compiles them (arm labels stay the legacy items via `cb11_arm_label`). CB-12: `qty.model` `params.alternative` is checked against the traced call in `check_model` (`_sidedness`; greater vs less only for symmetric families). F17 and legacy sidedness in `qty.uncertainty.value` abstain as `pending_codebook:<id>`. `verify/lint.py` holds the NL lint (incl. the CB-11 / CB-12 rules) shared by `apply_review.py` and the loader. Any run touching a test-split hypothesis requires a clean tree and a `verify-test-*` tag.

```bash
python -m campsite.campsite_lib.extract.verify.run results/<run> [--split dev|test|all] [--hyp H05 ...] [--reference nl|ir|both] [--retrace]
# → verification/verdicts.jsonl, witnesses.jsonl, additions.jsonl, coverage.json (deterministic; polars results cached in verification/cache/exec)
python -m campsite.campsite_lib.extract.verify.report results/<run> [--no-nl-ir]
# → phase 6 outputs (also written by verify.run; mutate refreshes them): verdict_table.csv/.json, nl_ir.jsonl, drift.jsonl, report.json, report.md
python -m campsite.campsite_lib.extract.verify.mutate results/<run> [--split dev] [--ops median_mean ...] [--no-code]
# → verification/mutations.jsonl, mutations.json (sensitivity per operator, false-alarm rate, by c1/c2; merged into coverage.json)
```
- Phase 7 suite (`mutate.py`): reference-side mutations (median_mean, drop_filter, complement, reverse_arms, time_grain, pool_partition, swap_family, open_slot, swap_contrast_kind, swap_ref_type) and code-side ones (hardcode_literal, drop_from_chart, print_not_plot; the script is re-traced and its executed spec becomes the chart, `build_facts(spec_from_trace=True)`, under `verification/cache/mutations/`), plus metamorphic transforms (proportion_spelling, log1p_rank, filter_stratify, unrelated_element, unit_rescale). Mutants that execute to the same cells, or whose values the chart shows anyway / cannot distinguish at its precision, are `equivalent` and excluded. Code-side variants skip sampled datasets (GPU Node). `tests_real/test_verify_mutation.py` runs the suite end to end on synthetic data (no project datasets).
- Verdict viewer: `python frontend/app.py` → `http://localhost:5001/verify` (`frontend/verify.html`, API in `frontend/verify_api.py`, kept free of campsite / pandas imports). Read-only over stored outputs of runs that have `vis_verdicts.json`: per field the NL / IR reference next to the verdict, the witness (matched cells computed vs plotted, elements resolved against the spec, cited code lines), slot rows, additions (from the run's or its `extraction.json` source run's `verification/`, flagged when that run's verdicts differ), facts. The chart shown is the judged spec (`facts.hashes.spec_file`, hash-checked) when ≤ 25 MB, else the sampled `vega_lite_baked.json` with a warning. Reviewer rulings (confirm / override with outcome + required note) go to `<run>/<ir|no_ir>/<hyp>/vis_verdict_review.json` (S3 when configured; tracked in git in every run through a `.gitignore` exception, the rest of a derived run stays ignored) with a snapshot of the machine verdict, shown as stale when a later run changes it; the verifier's files are never edited. A worktree at a `verify-test-*` tag lacks the gitignored `vega_lite.json` files; copy them in before re-running, or facts are silently rebuilt against the baked spec. `tests_real/test_verify_viewer.py`.
- LLM results are cached next to artifacts (`ir_comment_si.json`, `vis_coder.json`); `CAMPSITE_OFFLINE=1` / `--offline` uses caches only. Datasets are cached as parquet in `data/cache/`; GPU Node is traced on a 5M-row sample.

## Environment Variables

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Required when `LLM_PROVIDER=anthropic` (default) |
| `OPENAI_API_KEY` | Required when `LLM_PROVIDER=openai` |
| `LLM_PROVIDER` | `"anthropic"` (default, uses `claude-sonnet-5`) or `"openai"` (uses `gpt-5-nano`) |

The LLM is lazily initialized on first use via `LLMProxy` in `utils.py`, so importing without an API key set is safe.

## Architecture

### Widget ↔ Server ↔ Frontend

`Campsite` (`campsite.py`) is an `anywidget.AnyWidget` subclass. On instantiation it starts a `CampsiteServer` singleton (Werkzeug, daemon thread, random free port) and syncs `_node_server_endpoint` and `_session_id` traitlets to the frontend.

The TypeScript frontend (`src/campsite.ts`) reads those traitlets from the widget model and makes direct `fetch()` POST calls to Flask routes (`/analyze`, `/direct_analyze`, `/ping`). All analysis responses come back in-band on the same HTTP call — there is no reverse push. The only Python-to-frontend channel beyond traitlets is a fallback `widgetModel.send({ type: "create_cells" })` when the JupyterLab shared model API is unavailable.

`_summary_stats` (computed in `load_data()`) is the main traitlet used to pass DataFrame metadata to the frontend.

### Analysis Data Flow

**Conversational path** (`/analyze`):
1. Frontend POSTs `{sessionId, question, dataSummary}`.
2. Server looks up or creates `AnalysisState` in the in-memory `sessions` dict.
3. `analysis_assistant.ainvoke(state)` runs the LangGraph graph (via `asyncio.get_event_loop().run_until_complete()`).
4. If the graph needs clarification: `{waiting: true, userPrompt}` is returned and the user is prompted again.
5. On completion: `{hypothesis, vega_lite_spec, code, explanation}` is returned.
6. Frontend inserts a markdown cell (hypothesis) and code cell (Altair Python) into the notebook via the JupyterLab shared model API.

**Direct path** (`/direct_analyze`): skips the conversation manager, runs `hypothesis_node → artifact_gen_node` directly via `direct_analysis()`.

**Validation path** (`Campsite.check_pipeline`, server `/parse`): runs the direct path, then `extract.check.check_artifacts` — NL values via `NLExtractor`, the IR extractor and the structural comparator (NL→IR), then VIS verification in memory on the widget's loaded DataFrame against the NL fields and / or the IR (`verify.pipeline.verify_in_memory`). `out["vis"]` carries verdict display strings plus the raw verdict rows; contradicted fields are failures. `legacy_vis=True` restores the tracer + rules path.

**Experiment pipeline** (`pipeline/`): `PipelineRunner` only generates artifacts (IR, code, Vega-Lite spec) and writes the NL ground truth (`si_nl.json`) and costs. IR SI extraction, VIS verification (`vis_verdicts.json`; the review UI in `frontend/` shows it), comparisons, violations and `campsite.db` are produced post-hoc by `python -m campsite.campsite_lib.extract.run <run>` into a new run directory. `pipeline/si_comparators.py` only holds the shared comparison record types.

### LangGraph State Machine (`analysis_graph.py`)

```
START → conversation_manager ──(hypothesis)──► hypothesis_manager → artifact_gen_manager → END
                              ──(pause/break)─► END
```

- **`conversation_manager`**: rates question vagueness 0–4; asks for clarification if `< 2` (max 2 turns). Also handles the underspecification refinement loop (currently disabled: `UNDERSPECIFICATION_CHECK_ENABLED = False`).
- **`hypothesis_manager`**: currently bound to `no_grammar_node` from `hypothesis_translators.py`. To switch grammar level, change the import at the top of `analysis_graph.py` to `v1_grammar_node`, `v2_grammar_node`, or `v3_grammar_node`. These correspond to `grammar_specs/grammar_v{1,2,3}_revised.txt`.
- **`artifact_gen_manager`**: calls `generate_artifact()` (`artifact_gen.py`) to produce a Vega-Lite spec + Altair Python code.

State travels as `AnalysisState` (Pydantic `BaseModel` with `extra="allow"`).

### Hypothesis IR Pipeline (`campsite_lib/`)

The library validates that a natural-language hypothesis → formal IR → Vega-Lite artifact pipeline preserves a set of **canonical fields** (comparator, referent, quantity, uncertainty, conditions, scope, partition, frame).

- **`ir_ast.py`**: Dataclass AST for the formal hypothesis language. A `Hypothesis(event, across_partition?, within_partition?)` where `event` is a `Comparison(quantity, comparator, referent)`. Quantities can be raw `Expr`, `Estimand` (`Expectation`/`Contrast`), or `RV` (estimand with uncertainty distribution). The token `ᚦ` (Thorn, U+16A6) represents an intentionally unspecified value.
- **`ir_parser.py`**: Lark Earley parser that converts formal hypothesis strings to the IR AST. On parse failure, attempts partial recovery by splitting at the top-level comparator and parsing each segment independently.
- **`nl_extractors.py`**: One `NLFieldExtractor` subclass per canonical field. `NLExtractor.extract_all(nl)` runs all extractors and returns `dict[str, ExtractedValue]`. These use LLM calls to extract structured field values from natural language.
- **`extract/`**: IR and VIS extraction, the codebook and the structural comparator (see "SI extraction v2" above).
- **`contracts.py`**: Allowed Vega-Lite marks and encoding channels (used by `artifact_gen`) and the NL extractors' vocabularies.

### Frontend (`src/campsite.ts`)

Built with D3 (DOM/SVG), anime.js (loading animation), and marked (markdown rendering). Bundled by esbuild (`esbuild.config.js`) into `static/campsite.js`. The `render` export is the AnyWidget entry point. Zod and highlight.js are in `package.json` but unused in the current code.

## Conventions

- `@dataclass` for IR AST nodes (with `type: Literal[...]` discriminator fields); Pydantic `BaseModel` for API/state models.
- ABC + Strategy for checkers (`CanonicalFieldChecker`) and extractors (`NLFieldExtractor`).
- `CampsiteServer` uses a thread-safe `__new__` singleton so all widget instances in a kernel share one Flask server.
- Runtime log output goes to `./log.txt` (relative to the Jupyter kernel CWD) via `log()` in `utils.py`.
- `load_data()` writes a `hpc_data_summary.json` file to CWD on every call — this is debug scaffolding, not user-facing output.
- Tests are class-based (`TestIRParser`, `TestSICheckers`, etc.) in `tests/test_campsite_lib.py`.
