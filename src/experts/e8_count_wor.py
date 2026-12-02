"""E8: Exact Tier-WOR Multiplicity Expert (lo2_nhay) & Sparse Empirical Bayes Pair Expert (xien2)."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from src.analysis.multiplicity_wor import (
    EXACT_LO2_COUNT_MEAN,
    EXACT_LO2_COUNT_VAR,
    EXACT_XIEN2_PRIOR,
    slot_probs_to_xien2_wor,
)
from src.data.schema import EXACT_LOTO27_PRIOR
from src.experts.base import BaseExpert
from src.experts.e1_bayesian import _james_stein_shrink
from src.targets.definitions import XIEN2_PAIRS


def _sparse_soft_shrink(
    rates: np.ndarray,
    prior: np.ndarray | float,
    var_per_trial: np.ndarray | float,
    n_eff: float,
    z_threshold: float,
    pseudo_n: float = 300.0,
) -> np.ndarray:
    """
    Spike-and-Slab Empirical Bayes for high-dimensional sparse signals (K=4950 pairs).
    Sets any cell with |z| < z_threshold cleanly to `prior` (zero NULL variance), while
    cells passing the extreme-value threshold smoothly transition to their regularized
    Beta-Binomial posterior mean (avoiding the heavy downward bias of L2 soft-thresholding).
    """
    prior_arr = np.broadcast_to(np.asarray(prior, dtype=np.float64), rates.shape)
    if n_eff < 60.0:
        return prior_arr.copy()
    se = np.sqrt(np.maximum(1e-12, np.asarray(var_per_trial, dtype=np.float64) / n_eff))
    diff = rates - prior_arr
    z_abs = np.abs(diff) / se
    # Smooth slab gate: 0 below z_threshold, ramps smoothly to 1 over [z_threshold, z_threshold + 0.5]
    gate = np.clip((z_abs - z_threshold) / 0.5 + 0.5, 0.0, 1.0)
    gate = np.where(z_abs >= z_threshold, gate, 0.0)
    bayes_post = (rates * n_eff + pseudo_n * prior_arr) / (n_eff + pseudo_n)
    return prior_arr + gate * (bayes_post - prior_arr)


class E8CountWORExpert(BaseExpert):
    """
    Causal Empirical Bayes expert for Lô 2 số expected multiplicity (`lo2_nhay`, baseline 0.27/day).
    Combines James-Stein shrinkage on:
      (a) 10-slot Tens & Units cages (27 ball drops/day, globally + per station), and
      (b) direct 100-number multiplicity counts (globally + per station) using exact Tier-WOR variance.
    """

    name = "e8_count_wor"

    def __init__(
        self,
        target: str = "lo2_nhay",
        half_life_days: float = 730.0,
        safety_factor: float = 1.25,
        cage_blend: float = 0.55,
    ) -> None:
        if target != "lo2_nhay":
            raise ValueError(f"E8CountWORExpert supports only target='lo2_nhay', got {target}")
        super().__init__(target=target)
        self.decay = math.exp(-math.log(2.0) / max(1.0, float(half_life_days)))
        self.safety_factor = float(safety_factor)
        self.cage_blend = float(cage_blend)
        self.reset()

    def reset(self) -> None:
        self.g_cnt = np.zeros(100, dtype=np.float64)
        self.g_days = 0.0
        self.g_tens = np.zeros(10, dtype=np.float64)
        self.g_units = np.zeros(10, dtype=np.float64)
        self.g_drops = 0.0
        self.st_cnt: dict[str, np.ndarray] = {}
        self.st_days: dict[str, float] = {}
        self.st_tens: dict[str, np.ndarray] = {}
        self.st_units: dict[str, np.ndarray] = {}
        self.st_drops: dict[str, float] = {}

    def warmup(self, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, end_idx: int) -> None:
        self.reset()
        for t in range(end_idx):
            self.update_day(y[t], meta.iloc[t], t)

    @staticmethod
    def _js_count_shrink(
        counts: np.ndarray,
        n_eff: float,
        prior: np.ndarray | float,
        unit_var: float,
        min_trials: float = 120.0,
        safety_factor: float = 1.25,
    ) -> np.ndarray:
        prior_arr = np.broadcast_to(np.asarray(prior, dtype=np.float64), counts.shape)
        if n_eff < min_trials:
            return prior_arr.copy()
        emp = counts / n_eff
        k = float(len(counts))
        obs_var = float(np.mean((emp - prior_arr) ** 2))
        noise_var = (unit_var / n_eff) * ((k - 1.0) / k) * safety_factor
        if obs_var <= noise_var or obs_var <= 1e-12:
            return prior_arr.copy()
        shrink = max(0.0, min(1.0, 1.0 - noise_var / obs_var))
        return prior_arr + shrink * (emp - prior_arr)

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
            return np.full(100, EXACT_LO2_COUNT_MEAN, dtype=np.float64)

        # 1. Global & station-specific Tens × Units cage estimates (27 drops/day)
        p_t_g = _james_stein_shrink(self.g_tens, self.g_drops, 0.10, min_trials=500.0, safety_factor=self.safety_factor)
        p_t_g /= p_t_g.sum()
        p_u_g = _james_stein_shrink(self.g_units, self.g_drops, 0.10, min_trials=500.0, safety_factor=self.safety_factor)
        p_u_g /= p_u_g.sum()

        st = str(meta_row["station"])
        st_dr = self.st_drops.get(st, 0.0)
        if st_dr >= 300.0:
            p_t = _james_stein_shrink(self.st_tens[st], st_dr, p_t_g, min_trials=300.0, safety_factor=self.safety_factor)
            p_t /= p_t.sum()
            p_u = _james_stein_shrink(self.st_units[st], st_dr, p_u_g, min_trials=300.0, safety_factor=self.safety_factor)
            p_u /= p_u.sum()
        else:
            p_t, p_u = p_t_g, p_u_g

        mu_cage = 27.0 * (p_t[:, None] * p_u[None, :]).reshape(100)

        # 2. Hierarchical Bayes: use 10-slot cage estimate as prior for direct 100-number shrinkage
        # (preserves full cage-level bias without attenuation, while adding any single-number residual)
        mu_dir_g = self._js_count_shrink(
            self.g_cnt, self.g_days, mu_cage, EXACT_LO2_COUNT_VAR, min_trials=120.0, safety_factor=self.safety_factor
        )
        st_d = self.st_days.get(st, 0.0)
        if st_d >= 90.0:
            mu = self._js_count_shrink(
                self.st_cnt[st], st_d, mu_dir_g, EXACT_LO2_COUNT_VAR, min_trials=90.0, safety_factor=self.safety_factor
            )
        else:
            mu = mu_dir_g

        mu = np.clip(mu, 1e-4, 5.0)
        # Preserve exact total expected drops per day (27.0)
        return mu * (27.0 / mu.sum())

    def update_day(self, y_day: np.ndarray, meta_row: pd.Series, day_idx: int) -> None:
        cnt = np.asarray(y_day, dtype=np.float64)
        mat = cnt.reshape(10, 10)
        tens = mat.sum(axis=1)
        units = mat.sum(axis=0)
        drops = float(cnt.sum())
        if drops <= 0.0:
            return

        self.g_cnt = self.g_cnt * self.decay + cnt
        self.g_days = self.g_days * self.decay + 1.0
        self.g_tens = self.g_tens * self.decay + tens
        self.g_units = self.g_units * self.decay + units
        self.g_drops = self.g_drops * self.decay + drops

        st = str(meta_row["station"])
        if st not in self.st_cnt:
            self.st_cnt[st] = np.zeros(100, dtype=np.float64)
            self.st_days[st] = 0.0
            self.st_tens[st] = np.zeros(10, dtype=np.float64)
            self.st_units[st] = np.zeros(10, dtype=np.float64)
            self.st_drops[st] = 0.0
        self.st_cnt[st] = self.st_cnt[st] * self.decay + cnt
        self.st_days[st] = self.st_days[st] * self.decay + 1.0
        self.st_tens[st] = self.st_tens[st] * self.decay + tens
        self.st_units[st] = self.st_units[st] * self.decay + units
        self.st_drops[st] = self.st_drops[st] * self.decay + drops


class E8Xien2BayesExpert(BaseExpert):
    """
    Causal Empirical Bayes expert for Lô Xiên 2 (`xien2`, 4,950 pairs, exact Tier-WOR prior 0.0551206).
    Combines:
      (a) Tier-WOR marginal pair probabilities derived from James-Stein shrunk marginal presence rates, and
      (b) Extreme-value soft-thresholded sparse Empirical Bayes on all 4,950 direct pair co-occurrences
          (eliminates NULL noise across 4,950 pairs while rapidly detecting true pair attraction).
    """

    name = "e8_xien2_bayes"

    def __init__(
        self,
        target: str = "xien2",
        half_life_days: float = 1095.0,
        z_threshold: float = 3.85,
        safety_factor: float = 1.25,
    ) -> None:
        if target != "xien2":
            raise ValueError(f"E8Xien2BayesExpert supports only target='xien2', got {target}")
        super().__init__(target=target)
        self.decay = math.exp(-math.log(2.0) / max(1.0, float(half_life_days)))
        self.z_threshold = float(z_threshold)
        self.safety_factor = float(safety_factor)
        self.reset()

    def reset(self) -> None:
        self.pair_hits = np.zeros(4950, dtype=np.float64)
        self.n_eff = 0.0
        self.marginal_hits = np.zeros(100, dtype=np.float64)
        self._pair_a = XIEN2_PAIRS[:, 0]
        self._pair_b = XIEN2_PAIRS[:, 1]

    def warmup(self, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, end_idx: int) -> None:
        self.reset()
        # Vectorized warmup for speed over thousands of days × 4,950 pairs
        if end_idx <= 0:
            return
        exponents = np.arange(end_idx - 1, -1, -1, dtype=np.float64)
        w = np.power(self.decay, exponents)  # (end_idx,)
        self.n_eff = float(w.sum())
        y_sub = np.asarray(y[:end_idx], dtype=np.float64)
        self.pair_hits = w @ y_sub  # (4950,)
        # Reconstruct approximate marginal presence rates from pair totals or meta if present
        # Each present number in a day with U present numbers participates in (U-1) hit pairs;
        # use clean exact marginal estimate if available in y_sub via degree sum / (expected U - 1)
        deg = np.zeros(100, dtype=np.float64)
        np.add.at(deg, self._pair_a, self.pair_hits)
        np.add.at(deg, self._pair_b, self.pair_hits)
        # Under uniform, E[deg(a)] = 99 * EXACT_XIEN2_PRIOR = 5.4569; scale to marginal hits
        scale = EXACT_LOTO27_PRIOR / (99.0 * EXACT_XIEN2_PRIOR)
        self.marginal_hits = np.clip(deg * scale, 0.0, self.n_eff)

    def predict_day(
        self,
        X_day: np.ndarray,
        meta_row: pd.Series,
        day_idx: int,
        X_hist: np.ndarray | None = None,
        y_hist: np.ndarray | None = None,
        meta_hist: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if self.n_eff < 120.0:
            return np.full(4950, EXACT_XIEN2_PRIOR, dtype=np.float64)

        p_marg = _james_stein_shrink(
            self.marginal_hits,
            self.n_eff,
            EXACT_LOTO27_PRIOR,
            min_trials=120.0,
            safety_factor=self.safety_factor,
        )
        p_prior_pairs = slot_probs_to_xien2_wor(p_marg)
        emp_rates = self.pair_hits / self.n_eff
        var_unit = p_prior_pairs * (1.0 - p_prior_pairs)
        p_post = _sparse_soft_shrink(
            emp_rates,
            prior=p_prior_pairs,
            var_per_trial=var_unit,
            n_eff=self.n_eff,
            z_threshold=self.z_threshold,
        )
        return np.clip(p_post, 1e-5, 1.0 - 1e-5)

    def update_day(self, y_day: np.ndarray, meta_row: pd.Series, day_idx: int) -> None:
        y_arr = np.asarray(y_day, dtype=np.float64)
        self.pair_hits = self.pair_hits * self.decay + y_arr
        self.n_eff = self.n_eff * self.decay + 1.0
        deg_day = np.zeros(100, dtype=np.float64)
        np.add.at(deg_day, self._pair_a, y_arr)
        np.add.at(deg_day, self._pair_b, y_arr)
        present_day = (deg_day > 0.5).astype(np.float64)
        self.marginal_hits = self.marginal_hits * self.decay + present_day
