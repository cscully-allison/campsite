"""Static facts from visualization source: comments, test names in strings, IR leakage.

These complement the runtime trace with things that are only written, not computed:
a comment naming the test (``# Wilcoxon signed-rank test``), a label string
(``"Kruskal-Wallis H test: ..."``), or hand-rolled statistics. In the IR condition the
LLM sometimes copies the IR into comments and titles; such text is flagged as
*leaked* so it can be scored separately rather than counted as evidence of what the
code does.
"""

from __future__ import annotations

import io
import re
import tokenize

_TEST_WORDS = re.compile(
    r"kruskal|wilcoxon|mann[-\s]?whitney|chi[-\s]?squared?|chi2|spearman|pearson|anova|t[-\s]?test|"
    r"z[-\s]?test|dip test|hartigan|bootstrap|mixture|\bbic\b|\baic\b|\bwaic\b|hidden markov|\bhmm\b|"
    r"regression|logit|logistic|\bols\b|\brlm\b|huber|segmented|piecewise|likelihood[-\s]ratio|"
    r"\bgam\b|generalized additive|hill|pareto|permutation|signed[-\s]rank|rank[-\s]sum|binomial|poisson",
    re.I)
_IR_MARKERS = re.compile(r"ᚦ|\bACROSS\b|\bWITHIN\b|\bEACH\(|@[spe]\.\w+|p_value\(|\bLET\b.*\bIN\b")


def _ir_ngrams(ir_text: str, n: int = 4) -> set:
    toks = re.findall(r"[A-Za-z_]\w*|[<>=!]=?|\S", ir_text)
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _leaked(text: str, ir_grams: set) -> bool:
    if _IR_MARKERS.search(text):
        return True
    if not ir_grams:
        return False
    toks = re.findall(r"[A-Za-z_]\w*|[<>=!]=?|\S", text)
    grams = {" ".join(toks[i:i + 4]) for i in range(len(toks) - 3)}
    return len(grams & ir_grams) >= 2


def static_facts(code: str, ir_text: str = "") -> dict:
    grams = _ir_ngrams(ir_text) if ir_text else set()
    comments, strings = [], []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                comments.append({"line": tok.start[0], "text": tok.string.lstrip("# ").strip()})
            elif tok.type == tokenize.STRING:
                s = tok.string
                body = re.sub(r"^[rbfuRBFU]*('''|\"\"\"|'|\")|('''|\"\"\"|'|\")$", "", s)
                if body.strip():
                    strings.append({"line": tok.start[0], "text": body})
    except (tokenize.TokenError, IndentationError):
        pass
    for item in comments + strings:
        item["tests"] = sorted({m.group().lower() for m in _TEST_WORDS.finditer(item["text"])})
        item["leaked"] = _leaked(item["text"], grams)
    return {
        "comments": comments,
        "test_mentions": [x for x in comments + strings if x["tests"]],
        "leaked_lines": sorted({x["line"] for x in comments + strings if x["leaked"]}),
    }
