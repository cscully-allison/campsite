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

## Environment Variables

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Required when `LLM_PROVIDER=anthropic` (default) |
| `OPENAI_API_KEY` | Required when `LLM_PROVIDER=openai` |
| `LLM_PROVIDER` | `"anthropic"` (default, uses `claude-opus-5`) or `"openai"` (uses `gpt-5-nano`) |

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

**Validation path** (`/check_pipeline`): runs the direct path then threads the result through `NLExtractor` + `SICheckRunner` to verify semantic invariants across representations.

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
- **`si_checkers.py`**: One `CanonicalFieldChecker` subclass per canonical field. Each checker receives the NL-extracted value and independently extracts the same field from the IR AST and the Vega-Lite artifact, then runs existence and cross-representation pairwise checks. `SICheckRunner.run_all()` orchestrates all checkers; `run_ir_only()` skips NL extraction for speed.
- **`contracts.py`**: Allowed Vega-Lite marks and encoding channels (used by checkers).
- **`vega_utils.py`**: Stateless helpers for traversing Vega-Lite specs.

### Frontend (`src/campsite.ts`)

Built with D3 (DOM/SVG), anime.js (loading animation), and marked (markdown rendering). Bundled by esbuild (`esbuild.config.js`) into `static/campsite.js`. The `render` export is the AnyWidget entry point. Zod and highlight.js are in `package.json` but unused in the current code.

## Conventions

- `@dataclass` for IR AST nodes (with `type: Literal[...]` discriminator fields); Pydantic `BaseModel` for API/state models.
- ABC + Strategy for checkers (`CanonicalFieldChecker`) and extractors (`NLFieldExtractor`).
- `CampsiteServer` uses a thread-safe `__new__` singleton so all widget instances in a kernel share one Flask server.
- Runtime log output goes to `./log.txt` (relative to the Jupyter kernel CWD) via `log()` in `utils.py`.
- `load_data()` writes a `hpc_data_summary.json` file to CWD on every call — this is debug scaffolding, not user-facing output.
- Tests are class-based (`TestIRParser`, `TestSICheckers`, etc.) in `tests/test_campsite_lib.py`.
