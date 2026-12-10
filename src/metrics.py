"""Answer-in-context, SQuAD EM/F1, bootstrap intervals and McNemar test."""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import binomtest

from common import SEED, normalize_answer


# Adjacent chunks are joined, so an answer split across two neighbours counts only if both are present.
def context_runs(ids: Sequence[str], chunks: Mapping[str, dict]) -> list[str]:
    items = sorted((chunks[i]["article_id"], chunks[i]["idx"], chunks[i]["text"]) for i in set(ids))
    runs: list[str] = []
    prev = None
    for art, idx, text in items:
        if prev is not None and prev == (art, idx - 1):
            runs[-1] += " " + text
        else:
            runs.append(text)
        prev = (art, idx)
    return runs


def answer_in_context(answers: Sequence[str], ids: Sequence[str], chunks: Mapping[str, dict]) -> bool:
    golds = [g for g in (normalize_answer(a) for a in answers) if g]
    runs = [normalize_answer(r) for r in context_runs(ids, chunks)]
    return any(g in r for g in golds for r in runs)


def exact_match(prediction: str, answers: Sequence[str]) -> float:
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(a) for a in answers))


def _f1(prediction: str, truth: str) -> float:
    p, t = normalize_answer(prediction).split(), normalize_answer(truth).split()
    common = Counter(p) & Counter(t)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(t)
    return 2 * precision * recall / (precision + recall)


def f1_score(prediction: str, answers: Sequence[str]) -> float:
    return max(_f1(prediction, a) for a in answers)


def bootstrap_ci(values: Sequence[float], n: int = 1000, seed: int = SEED) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n: int = 1000, seed: int = SEED) -> dict:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    lo, hi = bootstrap_ci(d, n, seed)
    return {"diff": float(d.mean()), "ci_low": lo, "ci_high": hi}


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict:
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = a_only + b_only
    p = 1.0 if n == 0 else binomtest(a_only, n, 0.5).pvalue
    return {"a_only": a_only, "b_only": b_only, "p_value": float(p)}
