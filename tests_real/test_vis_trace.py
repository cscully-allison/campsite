"""Tests that need the real numpy / pandas / altair / scipy / statsmodels stack.

``tests/conftest.py`` stubs numpy and pandas for the unit suite, so these live in a
separate directory:  pytest tests_real -v
"""

import pytest
class TestVisTracer:
    """Runtime tracer + value-provenance matching on synthetic visualization scripts."""

    @staticmethod
    def _df():
        import numpy as np
        import pandas as pd
        rng = np.random.default_rng(1)
        n = 600
        return pd.DataFrame({"Q": rng.choice(["a", "b", "c"], n), "W": rng.exponential(10, n).round(3),
                             "N": rng.integers(1, 40, n)})

    def _facts(self, code):
        from campsite.campsite_lib.extract.vis_facts import build_vis_facts
        return build_vis_facts(code, self._df())

    def _plotted(self, facts, field):
        rec = next(p for p in facts["plotted"] if p["field"] == field)
        return rec["lineage"]["lineage"] if rec["lineage"] else None

    def test_rows_append_groupby_loop_and_bootstrap_helper(self):
        f = self._facts('''
import numpy as np, pandas as pd, altair as alt
def boot_ci(v, rng, B=200):
    idx = rng.integers(0, len(v), size=(B, len(v)))
    b = np.median(v[idx], axis=1)
    return np.percentile(b, [2.5, 97.5])
rng = np.random.default_rng(0)
d = df[df["Q"].isin(["a", "b"])]
rows = []
for q, g in d.groupby("Q"):
    v = g["W"].to_numpy()
    lo, hi = boot_ci(v, rng)
    rows.append({"Q": q, "med": float(np.median(v)), "lo": float(lo), "hi": float(hi)})
s = pd.DataFrame(rows)
base = alt.Chart(s)
chart = base.mark_point().encode(x="med:Q", y="Q:N") + base.mark_rule().encode(x="lo:Q", x2="hi:Q", y="Q:N")
''')
        assert not f["render_failed"], f["error"]
        med = self._plotted(f, "med")
        assert med["agg"] == "MEDIAN" and med["columns"] == ["W"] and "Q IN {a, b}" in med["filters"][0]
        lo = self._plotted(f, "lo")
        assert lo["agg"] == "PERCENTILE" and lo["resampled"] and lo["inner"]["agg"] == "MEDIAN"
        assert f["resampling"]

    def test_groupby_agg_named(self):
        f = self._facts('''
import altair as alt
s = df.groupby("Q").agg(m=("W", "median"), n=("W", "size")).reset_index()
chart = alt.Chart(s).mark_bar().encode(x="Q:N", y="m:Q")
''')
        m = self._plotted(f, "m")
        assert m["agg"] == "MEDIAN" and m["columns"] == ["W"]

    def test_tests_and_text_panel(self):
        f = self._facts('''
import pandas as pd, altair as alt
from scipy import stats
groups = [g["W"].to_numpy() for _, g in df.groupby("Q")]
H, p = stats.kruskal(*groups)
s = df.groupby("Q")["W"].median().reset_index()
bars = alt.Chart(s).mark_bar().encode(x="Q:N", y="W:Q")
txt = alt.Chart(pd.DataFrame({"t": [f"Kruskal-Wallis p = {p:.3g}"]})).mark_text().encode(text="t:N")
chart = bars | txt
''')
        t = next(e for e in f["tests"] if e["kind"] == "test")
        assert t["name"] == "kruskal" and "pvalue" in t["outputs"]
        assert t["columns"] == ["W"] and t["groups"] == ["Q"]       # kruskal(*groups) over W by Q
        roles = [v["role"] for v in f["views"]["views"]]
        assert roles[1] == "T"
        assert any("Kruskal" in x["text"] for x in f["views"]["texts"])

    def test_statsmodels_formula_and_rename(self):
        f = self._facts('''
import statsmodels.formula.api as smf, altair as alt
d = df.rename(columns={"W": "wait"})
m = smf.ols("wait ~ N", data=d).fit()
s = d.groupby("Q")["wait"].mean().reset_index()
chart = alt.Chart(s).mark_bar().encode(x="Q:N", y="wait:Q")
''')
        assert any(e["kind"] == "model_fit" and e["name"] == "ols" for e in f["tests"])
        assert self._plotted(f, "wait")["columns"] == ["W"]

    def test_failure_is_recorded_not_raised(self):
        f = self._facts("chart = undefined_name")
        assert f["render_failed"] and "NameError" in f["error"]

    def test_patches_are_restored(self):
        import pandas as pd
        before = pd.DataFrame.__getitem__
        self._facts("import altair as alt\nchart = alt.Chart(df).mark_point().encode(x='W:Q')")
        assert pd.DataFrame.__getitem__ is before

