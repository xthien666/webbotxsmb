"""Evaluation metrics and statistical significance tests (paired t-test, binomial, permutation)."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, ttest_rel


def hit_at_k(p_pred: np.ndarray, y_true: np.ndarray, k: int) -> float:
    """Fraction of top-k predicted numbers that actually appeared on day t."""
    top_idx = np.argpartition(p_pred, -k)[-k:]
    return float(y_true[top_idx].mean())


def lift_at_k(hit_rate: float, prior_prob: float) -> float:
    """Relative lift of empirical hit rate over theoretical uniform baseline."""
    return float(hit_rate / max(1e-9, prior_prob))


def brier_score_day(p_pred: np.ndarray, y_true: np.ndarray) -> float:
    return float(np.mean((p_pred - y_true) ** 2))


def paired_logloss_pvalue(loss_ens: np.ndarray, loss_baseline: np.ndarray) -> float:
    """One-sided paired t-test: H1 = mean(loss_ens) < mean(loss_baseline)."""
    if len(loss_ens) < 5 or np.allclose(loss_ens, loss_baseline):
        return 1.0
    res = ttest_rel(loss_ens, loss_baseline, alternative="less")
    return float(res.pvalue) if np.isfinite(res.pvalue) else 1.0


def permutation_logloss_pvalue(
    loss_ens: np.ndarray,
    loss_baseline: np.ndarray,
    n_permutations: int = 2000,
    seed: int = 42,
) -> float:
    """One-sided paired sign-flip permutation test: H1 = mean(loss_ens - loss_baseline) < 0."""
    diffs = np.asarray(loss_ens, dtype=np.float64) - np.asarray(loss_baseline, dtype=np.float64)
    if len(diffs) < 5 or np.allclose(diffs, 0.0):
        return 1.0
    obs = float(diffs.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, len(diffs)))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    # Phipson-Smyth exact Monte Carlo p-value
    p = (1 + int(np.sum(perm_means <= obs))) / (n_permutations + 1)
    return float(p)


def hit_binomial_pvalue(hits_total: int, trials_total: int, p0: float) -> float:
    """One-sided binomial test: H1 = empirical hit rate > theoretical p0."""
    if trials_total <= 0:
        return 1.0
    return float(binomtest(hits_total, trials_total, p=p0, alternative="greater").pvalue)
