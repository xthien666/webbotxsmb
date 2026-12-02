"""E9: Three-Digit (000..999) Factorized 3-Cage + Sparse Empirical Bayes Expert for de3 and lo3_nhay."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

from src.analysis.multiplicity_wor import EXACT_LO3_COUNT_MEAN, EXACT_LO3_COUNT_VAR
from src.experts.base import BaseExpert
from src.experts.e1_bayesian import _james_stein_shrink


def _exact_poisson_sparse_shrink(
    obs_counts: np.ndarray,
    expected_counts: np.ndarray,
    n_eff: float,
    z_threshold: float = 3.55,
    pseudo_n: float = 800.0,
) -> np.ndarray:
    """
    Exact Poisson-tail Spike-and-Slab Empirical Bayes shrinkage for rare events (p = 0.001 / 0.023).
    Zeroes noise cells below exact Poisson tail threshold, and uses regularized Gamma-Poisson
    posterior mean for cells that genuinely pass the threshold.
    """
    prior_rate = expected_counts / max(n_eff, 1e-12)
    if n_eff < 120.0:
        return prior_rate.copy()
    above = obs_counts > expected_counts
    p_tail = np.ones_like(obs_counts, dtype=np.float64)
    if np.any(above):
        k_up = np.maximum(1.0, obs_counts[above])
        p_tail[above] = poisson.sf(k_up - 1.0, np.maximum(expected_counts[above], 1e-9))
    below = ~above
    if np.any(below):
        p_tail[below] = poisson.cdf(obs_counts[below], np.maximum(expected_counts[below], 1e-9))

    p_tail = np.clip(p_tail, 1e-15, 0.5)
    z_exact = norm.isf(p_tail)
    gate = np.clip((z_exact - z_threshold) / 0.5 + 0.5, 0.0, 1.0)
    gate = np.where(z_exact >= z_threshold, gate, 0.0)
    bayes_post = (obs_counts + pseudo_n * prior_rate) / (n_eff + pseudo_n)
    return prior_rate + gate * (bayes_post - prior_rate)


class E9ThreeDigitBayesExpert(BaseExpert):
    """
    Causal Empirical Bayes expert on 1,000 three-digit outcomes (000..999) for:
      - target='de3': G.DB last 3 digits (binary, baseline 0.001)
      - target='lo3_nhay': 23 upper prizes last 3 digits multiplicity (count, baseline 0.023)

    Combines:
      1. Factorized 3-cage James-Stein Empirical Bayes across Hundreds × Tens × Units cages
         (globally + per station, using all 23 daily 3-digit drops when available for 23x SNR).
      2. Sparse extreme-value soft-thresholded Empirical Bayes over all 1,000 direct cells
         so genuine single-number 3-digit biases (e.g., 3x boost) are rapidly detected without
         introducing variance waste across 1,000 classes on NULL data.
    """

    name = "e9_three_digit_bayes"

    def __init__(
        self,
        target: str = "de3",
        half_life_days: float = 1095.0,
        safety_factor: float = 1.80,
        z_threshold: float = 3.70,
    ) -> None:
        if target not in ("de3", "lo3_nhay"):
            raise ValueError(f"E9ThreeDigitBayesExpert supports 'de3' or 'lo3_nhay', got {target}")
        super().__init__(target=target)
        self.decay = math.exp(-math.log(2.0) / max(1.0, float(half_life_days)))
        self.safety_factor = float(safety_factor)
        self.z_threshold = float(z_threshold)
        self._h_idx = np.arange(1000) // 100
        self._t_idx = (np.arange(1000) // 10) % 10
        self._u_idx = np.arange(1000) % 10
        self.reset()

    def reset(self) -> None:
        self.g_h = np.zeros(10, dtype=np.float64)
        self.g_t = np.zeros(10, dtype=np.float64)
        self.g_u = np.zeros(10, dtype=np.float64)
        self.g_drops = 0.0
        self.g_cell = np.zeros(1000, dtype=np.float64)
        self.g_days = 0.0
        self.st_h: dict[str, np.ndarray] = {}
        self.st_t: dict[str, np.ndarray] = {}
        self.st_u: dict[str, np.ndarray] = {}
        self.st_drops: dict[str, float] = {}

    def warmup(self, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, end_idx: int) -> None:
        self.reset()
        for t in range(end_idx):
            self.update_day(y[t], meta.iloc[t], t)

    def predict_day(
        self,
        X_day: np.ndarray,
        meta_row: pd.Series,
        day_idx: int,
        X_hist: np.ndarray | None = None,
        y_hist: np.ndarray | None = None,
        meta_hist: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if self.g_days < 120.0:
            return np.full(1000, self.prior_prob, dtype=np.float64)

        # 1. Factorized 3-cage prior (global -> station)
        p_h_g = _james_stein_shrink(self.g_h, self.g_drops, 0.10, min_trials=300.0, safety_factor=self.safety_factor)
        p_h_g /= p_h_g.sum()
        p_t_g = _james_stein_shrink(self.g_t, self.g_drops, 0.10, min_trials=300.0, safety_factor=self.safety_factor)
        p_t_g /= p_t_g.sum()
        p_u_g = _james_stein_shrink(self.g_u, self.g_drops, 0.10, min_trials=300.0, safety_factor=self.safety_factor)
        p_u_g /= p_u_g.sum()

        st = str(meta_row["station"])
        st_dr = self.st_drops.get(st, 0.0)
        if st_dr >= 250.0:
            p_h = _james_stein_shrink(self.st_h[st], st_dr, p_h_g, min_trials=250.0, safety_factor=self.safety_factor)
            p_h /= p_h.sum()
            p_t = _james_stein_shrink(self.st_t[st], st_dr, p_t_g, min_trials=250.0, safety_factor=self.safety_factor)
            p_t /= p_t.sum()
            p_u = _james_stein_shrink(self.st_u[st], st_dr, p_u_g, min_trials=250.0, safety_factor=self.safety_factor)
            p_u /= p_u.sum()
        else:
            p_h, p_t, p_u = p_h_g, p_t_g, p_u_g

        p_slot = p_h[self._h_idx] * p_t[self._t_idx] * p_u[self._u_idx]
        p_slot /= p_slot.sum()
        total_scale = 23.0 if self.target == "lo3_nhay" else 1.0
        cage_prior = total_scale * p_slot

        # 2. Exact Poisson-tail Spike-and-Slab direct 1,000-cell Empirical Bayes
        # Expected cell count scales with total observed drops (23x higher SNR when lo3_23 is used)
        expected_cell = p_slot * self.g_drops
        slot_post = _exact_poisson_sparse_shrink(
            obs_counts=self.g_cell,
            expected_counts=expected_cell,
            n_eff=self.g_drops,
            z_threshold=self.z_threshold,
            pseudo_n=800.0 * (23.0 if self.g_drops > 2.0 * self.g_days else 1.0),
        )
        slot_post = np.clip(slot_post, 1e-6, 0.99)
        slot_post /= slot_post.sum()
        return np.clip(total_scale * slot_post, 1e-6, 0.99 if self.target == "de3" else 5.0)

    def update_day(self, y_day: np.ndarray, meta_row: pd.Series, day_idx: int) -> None:
        # Read all 23 daily 3-digit drops from meta_row['lo3_23'] AFTER predicting day_idx (23x SNR)
        lo3_str = meta_row.get("lo3_23") if isinstance(meta_row, pd.Series) else None
        if isinstance(lo3_str, str) and len(lo3_str) > 0:
            cell_day = np.zeros(1000, dtype=np.float64)
            for tok in lo3_str.split(","):
                if len(tok) == 3 and tok.isdigit():
                    cell_day[int(tok)] += 1.0
        else:
            cell_day = np.asarray(y_day, dtype=np.float64)

        cube = cell_day.reshape(10, 10, 10)
        h_cnt = cube.sum(axis=(1, 2))
        t_cnt = cube.sum(axis=(0, 2))
        u_cnt = cube.sum(axis=(0, 1))
        drops = float(cell_day.sum())
        if drops <= 0.0:
            return

        self.g_h = self.g_h * self.decay + h_cnt
        self.g_t = self.g_t * self.decay + t_cnt
        self.g_u = self.g_u * self.decay + u_cnt
        self.g_drops = self.g_drops * self.decay + drops
        self.g_cell = self.g_cell * self.decay + cell_day
        self.g_days = self.g_days * self.decay + 1.0

        st = str(meta_row["station"])
        if st not in self.st_h:
            self.st_h[st] = np.zeros(10, dtype=np.float64)
            self.st_t[st] = np.zeros(10, dtype=np.float64)
            self.st_u[st] = np.zeros(10, dtype=np.float64)
            self.st_drops[st] = 0.0
        self.st_h[st] = self.st_h[st] * self.decay + h_cnt
        self.st_t[st] = self.st_t[st] * self.decay + t_cnt
        self.st_u[st] = self.st_u[st] * self.decay + u_cnt
        self.st_drops[st] = self.st_drops[st] * self.decay + drops
