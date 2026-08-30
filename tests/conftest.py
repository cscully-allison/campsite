"""Pytest configuration for the Campsite test suite.

Stubs out heavy dependencies (numpy, pandas, anywidget, traitlets, langchain)
so campsite_lib unit tests run in a plain Python environment without a full
Jupyter/ML stack.
"""

import sys
import types


def _stub(name: str, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def _install_stubs() -> None:
    stubs: dict[str, types.ModuleType] = {}

    # ── numpy ─────────────────────────────────────────────────────────────────
    if "numpy" not in sys.modules:
        np = _stub("numpy")
        np.nan = float("nan")
        np.inf = float("inf")
        np.ndarray = list
        np.array = lambda *a, **k: list(*a) if a else []
        np.zeros = lambda *a, **k: []
        np.ones = lambda *a, **k: []
        np.float64 = float
        np.random = _stub("numpy.random",
                          seed=lambda *a: None,
                          choice=lambda *a, **k: [],
                          normal=lambda *a, **k: 0.0)
        stubs["numpy"] = np

    # ── pandas ────────────────────────────────────────────────────────────────
    if "pandas" not in sys.modules:
        pd = _stub("pandas")
        class _DataFrame:
            def __init__(self, *a, **k): self._data = {}
            def reset_index(self, **k): return self
            def iterrows(self): return iter([])
            def to_csv(self, *a, **k): pass
            def __getitem__(self, k): return None
        pd.DataFrame = _DataFrame
        pd.read_csv = lambda *a, **k: _DataFrame()
        pd.concat = lambda *a, **k: _DataFrame()
        pd.isna = lambda v: False
        pd.NA = None
        pd.Series = list
        _api_types = _stub("pandas.api.types", is_numeric_dtype=lambda *a: False)
        pd.api = _stub("pandas.api", types=_api_types)
        stubs["pandas"] = pd
        stubs["pandas.api"] = pd.api
        stubs["pandas.api.types"] = _api_types

    # ── anywidget ─────────────────────────────────────────────────────────────
    if "anywidget" not in sys.modules:
        aw = _stub("anywidget")
        aw.AnyWidget = type("AnyWidget", (), {
            "__init_subclass__": classmethod(lambda cls, **k: None),
            "__init__": lambda s, *a, **k: None,
        })
        stubs["anywidget"] = aw

    # ── traitlets ─────────────────────────────────────────────────────────────
    if "traitlets" not in sys.modules:
        class _Trait:
            def __set_name__(self, owner, name): pass
            def __get__(self, obj, t=None): return None
            def __set__(self, obj, val): pass
            def tag(self, **kwargs): return self

        def _make_trait(*a, **k): return _Trait()

        tr = _stub("traitlets")
        for tname in ("Unicode", "Dict", "Int", "Float", "Bool", "List", "Set", "Any"):
            setattr(tr, tname, _make_trait)
        tr.observe = lambda *a, **k: (lambda fn: fn)
        tr.HasTraits = type("HasTraits", (), {"__init__": lambda s, *a, **k: None})
        stubs["traitlets"] = tr

    # ── IPython ───────────────────────────────────────────────────────────────
    if "IPython" not in sys.modules:
        ipy = _stub("IPython")
        ipy_display = _stub("IPython.display", display=lambda *a, **k: None)
        ipy.display = ipy_display
        stubs["IPython"] = ipy
        stubs["IPython.display"] = ipy_display

    # ── LangChain / Anthropic / OpenAI ────────────────────────────────────────
    class _FakeLLM:
        def invoke(self, prompt, *a, **k):
            return _FakeResponse('{"value": null}')
        def with_structured_output(self, schema):
            return self
        async def ainvoke(self, prompt, *a, **k):
            return _FakeResponse('{"value": null}')

    class _FakeResponse:
        def __init__(self, content: str):
            self.content = content

    _fake_llm_instance = _FakeLLM()

    for pkg in ("langchain_openai", "langchain_anthropic",
                "langchain_core", "langchain_core.messages",
                "langchain_core.language_models",
                "langchain_core.runnables"):
        if pkg not in sys.modules:
            m = _stub(pkg)
            m.ChatOpenAI = _FakeLLM
            m.ChatAnthropic = _FakeLLM
            m.HumanMessage = str
            m.AIMessage = str
            stubs[pkg] = m

    for mod_name in stubs:
        sys.modules[mod_name] = stubs[mod_name]

    # ── Patch campsite_lib.utils.llm singleton ─────────────────────────────────
    # Pre-inject so campsite_lib/utils.py module-level llm = get_llm() doesn't fail
    import importlib, os
    os.environ.setdefault("LLM_PROVIDER", "anthropic")
    os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-real")
    os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")


_install_stubs()
