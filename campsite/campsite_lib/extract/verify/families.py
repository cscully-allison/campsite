"""Model families: the Families sheet, and the one table mapping traced calls to families.

``families.json`` is generated from the review workbook's Families sheet
(``python -m campsite.campsite_lib.extract.verify.families``) and checked in; families
outside the CB-07 closed list (seen only in generated code) get their structure from
``codebook.MODEL_FAMILIES``' kind.

``CALL_FAMILY`` is the single mapping from a traced scipy / statsmodels / sklearn call
(the tracer's ``name``, optionally ``module.name``) to a family id. Calls that only
produce an interval or a helper (``proportion_confint``, ``add_constant``) map to
``None`` and are listed in ``INTERVAL_CALLS`` / ``HELPER_CALLS``.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

from ..codebook import MODEL_FAMILIES

FAMILIES_JSON = Path(__file__).resolve().parent / "families.json"
WORKBOOK = Path(__file__).resolve().parents[4] / "normalized_ground_truth_docs" / "NL_Extractions_Vocabulary_Review_v3.xlsx"

_KIND_STRUCTURE = {"group": "group comparison", "symmetric": "symmetric", "one-sample": "one-sample",
                   "comparison": "model comparison", "model": "regression", "latent": "latent structure"}

CALL_FAMILY: dict[str, Optional[str]] = {
    # group comparisons
    "kruskal": "kruskal_wallis",
    "mannwhitneyu": "mann_whitney_u", "ranksums": "mann_whitney_u", "rank_compare_2indep": "mann_whitney_u",
    "brunnermunzel": "mann_whitney_u",
    "chi2_contingency": "chi_square_gof", "chisquare": "chi_square_gof",
    "Table.test_nominal_association": "chi_square_gof", "Table.test_ordinal_association": "chi_square_gof",
    "ttest_ind": "t_test", "ttest_rel": "t_test", "f_oneway": "anova", "anova_lm": "anova",
    "ks_2samp": "kolmogorov_smirnov", "proportions_ztest": "two_proportion_z",
    # symmetric
    "spearmanr": "spearman_rank", "corr_spearman": "spearman_rank",
    "pearsonr": "pearson", "corr_pearson": "pearson", "kendalltau": "kendall_tau", "corr_kendall": "kendall_tau",
    # one-sample
    "wilcoxon": "wilcoxon_signed_rank", "sign_test": "sign_test", "binomtest": "binomial_test",
    "ttest_1samp": "t_test", "ztest": "z_test", "diptest": "hartigan_dip", "dip": "hartigan_dip",
    # regression / models
    "OLS": "linear_model", "ols": "linear_model", "linregress": "linear_model", "WLS": "linear_model",
    "Logit": "logistic_regression", "logit": "logistic_regression",
    "RLM": "robust_regression", "rlm": "robust_regression", "theilslopes": "robust_regression",
    "GLM": "generalized_linear_model", "glm": "generalized_linear_model",
    "GLMGam": "gam", "BinomialBayesMixedGLM": "bayesian_binomial",
    "MixedLM": "mixed_effects_model", "mixedlm": "mixed_effects_model",
    # latent structure
    "MarkovRegression": "hidden_markov_model", "MarkovAutoregression": "hidden_markov_model",
    "GaussianMixture": "mixture", "BayesianGaussianMixture": "mixture",
}
INTERVAL_CALLS = {"proportion_confint", "tconfint_mean", "DescrStatsW.tconfint_mean", "conf_int",
                  "confidence_interval", "bootstrap"}
HELPER_CALLS = {"add_constant", "DescrStatsW", "Table"}


def call_family(name: str, module: Optional[str] = None) -> Optional[str]:
    """Family of a traced call, or None (helper, interval producer or unknown)."""
    for key in (f"{module}.{name}" if module else None, name, name.split(".")[-1] if name else None):
        if key and key in CALL_FAMILY:
            return CALL_FAMILY[key]
    return None


def build_families_json(workbook: Path = WORKBOOK, out: Path = FAMILIES_JSON) -> dict:
    import openpyxl
    ws = openpyxl.load_workbook(workbook, read_only=True)["Families"]
    rows = ws.iter_rows(values_only=True)
    header = [str(h) for h in next(rows)]
    fams: dict = {}
    for r in rows:
        d = dict(zip(header, r))
        name = d.get("family")
        if not name or not d.get("kind"):
            continue
        fams[name] = {"kind": d["kind"], "structure": d["structure"], "variables": d["variables"],
                      "order_matters": str(d.get("variable order matters") or "").lower().startswith("yes"),
                      "closed": True}
    for name, kind in MODEL_FAMILIES.items():
        fams.setdefault(name, {"kind": "test" if kind != "model" and kind != "latent" else "model",
                               "structure": _KIND_STRUCTURE[kind], "variables": None,
                               "order_matters": kind == "model", "closed": False})
    out.write_text(json.dumps(fams, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return fams


@lru_cache(maxsize=1)
def families() -> dict:
    return json.loads(FAMILIES_JSON.read_text(encoding="utf-8"))


def family_info(name: str) -> Optional[dict]:
    return families().get(name)


def structure(name: str) -> Optional[str]:
    info = family_info(name)
    return info["structure"] if info else None


if __name__ == "__main__":
    fams = build_families_json()
    print(f"{len(fams)} families → {FAMILIES_JSON}")
    sys.exit(0)
