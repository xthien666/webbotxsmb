"""Exact analytical XSMB within-tier without-replacement (Tier-WOR) combinatorics & Monte Carlo validator."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Each XSMB prize tier draws k distinct numbers without replacement from 0 .. space_size - 1
# (verified 0 within-tier full duplicates across 6,851 historical draws <= 2023-12-31).
XSMB_TIERS: tuple[tuple[str, int, int], ...] = (
    ("g7", 100, 4),
    ("g6", 1_000, 3),
    ("g5", 10_000, 6),
    ("g4", 10_000, 4),
    ("g3", 100_000, 6),
    ("g2", 100_000, 2),
    ("g1", 100_000, 1),
    ("gdb", 100_000, 1),
)


def _hypergeom_pmf(space_size: int, n_success: int, k_draws: int) -> np.ndarray:
    """Exact PMF for c = 0..min(n_success, k_draws) drawn without replacement."""
    max_c = min(n_success, k_draws)
    denom = math.comb(space_size, k_draws)
    pmf = np.zeros(max_c + 1, dtype=np.float64)
    for c in range(max_c + 1):
        if k_draws - c <= space_size - n_success:
            pmf[c] = (math.comb(n_success, c) * math.comb(space_size - n_success, k_draws - c)) / denom
    return pmf


def exact_lo2_count_pmf() -> np.ndarray:
    """Exact PMF of multiplicity C in {0..27} for a single 2-digit number across all 27 prizes."""
    pmf = np.array([1.0], dtype=np.float64)
    for _, space_size, k_draws in XSMB_TIERS:
        r_match = space_size // 100
        tier_pmf = _hypergeom_pmf(space_size, r_match, k_draws)
        pmf = np.convolve(pmf, tier_pmf)
    return pmf / pmf.sum()


def exact_lo3_count_pmf() -> np.ndarray:
    """Exact PMF of multiplicity C in {0..23} for a single 3-digit number across the 23 upper prizes."""
    pmf = np.array([1.0], dtype=np.float64)
    for _, space_size, k_draws in XSMB_TIERS:
        if space_size < 1_000:
            continue
        r_match = space_size // 1_000
        tier_pmf = _hypergeom_pmf(space_size, r_match, k_draws)
        pmf = np.convolve(pmf, tier_pmf)
    return pmf / pmf.sum()


def exact_xien2_probability() -> float:
    """Exact probability P(a present AND b present) for two distinct 2-digit numbers a != b under Tier-WOR."""
    lo2_pmf = exact_lo2_count_pmf()
    p_not_a = float(lo2_pmf[0])
    p_not_ab = 1.0
    for _, space_size, k_draws in XSMB_TIERS:
        r_match = space_size // 100
        p_not_ab *= math.comb(space_size - 2 * r_match, k_draws) / math.comb(space_size, k_draws)
    return float(1.0 - 2.0 * p_not_a + p_not_ab)


def exact_wor_moments() -> dict[str, Any]:
    """Return exact analytical Tier-WOR moments for Lô 2 số nháy, Lô 27 binary, Xiên 2, Đề 2/3, 3 càng Lô."""
    pmf2 = exact_lo2_count_pmf()
    c2 = np.arange(len(pmf2), dtype=np.float64)
    mean2 = float(np.sum(c2 * pmf2))
    var2 = float(np.sum(((c2 - mean2) ** 2) * pmf2))
    p_any2 = float(1.0 - pmf2[0])

    pmf3 = exact_lo3_count_pmf()
    c3 = np.arange(len(pmf3), dtype=np.float64)
    mean3 = float(np.sum(c3 * pmf3))
    var3 = float(np.sum(((c3 - mean3) ** 2) * pmf3))
    p_any3 = float(1.0 - pmf3[0])

    p_xien2 = exact_xien2_probability()
    p_xien2_indep = p_any2 * p_any2

    return {
        "lo2_expected_count": mean2,
        "lo2_count_variance": var2,
        "lo2_any_prob": p_any2,
        "lo2_count_pmf_0_to_5": [float(x) for x in pmf2[:6]],
        "xien2_prob_exact_wor": p_xien2,
        "xien2_prob_naive_indep": p_xien2_indep,
        "xien2_wor_minus_indep": float(p_xien2 - p_xien2_indep),
        "de2_prob": 0.01,
        "de3_prob": 0.001,
        "lo3_expected_count": mean3,
        "lo3_count_variance": var3,
        "lo3_any_prob": p_any3,
        "lo3_count_pmf_0_to_3": [float(x) for x in pmf3[:4]],
    }


EXACT_XIEN2_PRIOR: float = exact_xien2_probability()
EXACT_LO2_COUNT_MEAN: float = 0.27
EXACT_LO2_COUNT_VAR: float = exact_wor_moments()["lo2_count_variance"]
EXACT_LO3_COUNT_MEAN: float = 0.023
EXACT_LO3_COUNT_VAR: float = exact_wor_moments()["lo3_count_variance"]
EXACT_LO3_ANY_PRIOR: float = exact_wor_moments()["lo3_any_prob"]


def slot_probs_to_xien2_wor(p_any_100: np.ndarray) -> np.ndarray:
    """
    Map marginal 2-digit presence probabilities p_any (100,) to (4950,) Xiên 2 pair probabilities
    preserving the exact Tier-WOR correlation ratio at uniform.
    """
    from src.targets.definitions import XIEN2_PAIRS

    p = np.clip(np.asarray(p_any_100, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    p0 = exact_wor_moments()["lo2_any_prob"]
    wor_ratio = EXACT_XIEN2_PRIOR / (p0 * p0)
    raw = p[XIEN2_PAIRS[:, 0]] * p[XIEN2_PAIRS[:, 1]] * wor_ratio
    return np.clip(raw, 1e-6, 1.0 - 1e-6)


def simulate_wor_null_moments(n_days: int = 1_000_000, seed: int = 42, batch_size: int = 100_000) -> dict[str, float]:
    """
    Fast vectorized Monte Carlo simulator drawing exact Tier-WOR XSMB draws for `n_days`
    to empirically verify analytical lo2_count, lo2_any, xien2, and lo3_count moments.
    Tracks numbers 00 and 01 (and 000 for 3-digit) using exact without-replacement sampling per tier.
    """
    rng = np.random.default_rng(seed)
    sum_c2 = 0.0
    sum_c2_sq = 0.0
    sum_any2 = 0.0
    sum_xien2 = 0.0
    sum_c3 = 0.0
    sum_c3_sq = 0.0
    sum_any3 = 0.0
    done = 0

    while done < n_days:
        b = min(batch_size, n_days - done)
        c2_a = np.zeros(b, dtype=np.int32)
        c2_b = np.zeros(b, dtype=np.int32)
        c3_0 = np.zeros(b, dtype=np.int32)

        for _, space_size, k_draws in XSMB_TIERS:
            if k_draws == 1:
                draws = rng.integers(0, space_size, size=(b, 1), dtype=np.int32)
            else:
                # Sample k distinct integers per row via rejection on collisions (collisions are rare for M>=100)
                draws = rng.integers(0, space_size, size=(b, k_draws), dtype=np.int32)
                # Fix any intra-row duplicates cleanly
                for col_j in range(1, k_draws):
                    dup = np.any(draws[:, :col_j] == draws[:, col_j : col_j + 1], axis=1)
                    while np.any(dup):
                        idx = np.where(dup)[0]
                        draws[idx, col_j] = rng.integers(0, space_size, size=len(idx), dtype=np.int32)
                        dup = np.any(draws[:, :col_j] == draws[:, col_j : col_j + 1], axis=1)

            mod2 = draws % 100
            c2_a += (mod2 == 0).sum(axis=1)
            c2_b += (mod2 == 1).sum(axis=1)
            if space_size >= 1_000:
                mod3 = draws % 1000
                c3_0 += (mod3 == 0).sum(axis=1)

        sum_c2 += float(c2_a.sum())
        sum_c2_sq += float((c2_a.astype(np.float64) ** 2).sum())
        any_a = c2_a > 0
        any_b = c2_b > 0
        sum_any2 += float(any_a.sum())
        sum_xien2 += float((any_a & any_b).sum())

        sum_c3 += float(c3_0.sum())
        sum_c3_sq += float((c3_0.astype(np.float64) ** 2).sum())
        sum_any3 += float((c3_0 > 0).sum())
        done += b

    mean_c2 = sum_c2 / n_days
    var_c2 = (sum_c2_sq / n_days) - mean_c2 * mean_c2
    mean_c3 = sum_c3 / n_days
    var_c3 = (sum_c3_sq / n_days) - mean_c3 * mean_c3
    return {
        "n_days": float(n_days),
        "lo2_expected_count": mean_c2,
        "lo2_count_variance": var_c2,
        "lo2_any_prob": sum_any2 / n_days,
        "xien2_prob_exact_wor": sum_xien2 / n_days,
        "lo3_expected_count": mean_c3,
        "lo3_count_variance": var_c3,
        "lo3_any_prob": sum_any3 / n_days,
    }
