"""E1 v3: Empirical Bayes (James-Stein) adaptive shrinkage expert by station & digit position."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from src.experts.base import BaseExpert


def _james_stein_shrink(
    hits: np.ndarray,
    trials: float,
    prior_vec: np.ndarray | float,
    min_trials: float = 30.0,
    safety_factor: float = 1.25,
) -> np.ndarray:
    """
    Adaptive Empirical Bayes / James-Stein shrinkage toward prior_vec.
    Estimates true between-category excess variance tau^2 = max(0, Var(p_hat) - safety_factor * v_noise).
    - Under pure binomial noise: tau^2 == 0 -> returns prior_vec (near-zero excess Log-Loss waste).
    - Under genuine physical bias: tau^2 > 0 -> shrinks optimally by lambda = tau^2 / (tau^2 + v_noise).
    """
    p0 = np.broadcast_to(np.asarray(prior_vec, dtype=np.float64), hits.shape)
    if trials < min_trials:
        return p0.copy()

    p_hat = np.clip(hits / trials, 1e-6, 1.0 - 1e-6)
    p_bar = float(np.mean(p0))
    v_noise = (p_bar * (1.0 - p_bar)) / trials
    v_obs = float(np.mean((p_hat - p0) ** 2))
    tau2 = max(0.0, v_obs - safety_factor * v_noise)
    if tau2 <= 0.0:
        return p0.copy()

    lam = tau2 / (tau2 + v_noise)
    # Soft cap avoids aggressive steps on small sample sizes
    lam = min(lam, trials / (trials + 150.0))
    return np.clip((1.0 - lam) * p0 + lam * p_hat, 1e-5, 1.0 - 1e-5)


class E1BayesianExpert(BaseExpert):
    """
    v3 Empirical Bayes (James-Stein) hierarchical posterior per station:
    automatically collapses to exact prior when variance is indistinguishable from binomial noise,
    and opens full posterior weight whenever real station or digit bias exceeds sampling noise.
    """

    name = "e1_bayesian"

    def __init__(
        self,
        target: str = "loto27",
        prior_strength: float = 1200.0,
        half_life_days: float = 730.0,
        by_station: bool = True,
        digit_blend: float = 0.5,
        safety_factor: float = 1.25,
    ) -> None:
        super().__init__(target=target)
        self.prior_strength = float(prior_strength)
        self.decay = math.exp(-math.log(2.0) / max(1.0, float(half_life_days)))
        self.by_station = by_station
        self.digit_blend = float(digit_blend)
        self.safety_factor = float(safety_factor)
        self._heads_idx = np.arange(100) // 10
        self._tails_idx = np.arange(100) % 10
        self.reset()

    def reset(self) -> None:
        self.station_hits: dict[str, np.ndarray] = {}
        self.station_trials: dict[str, float] = {}
        self.station_head_hits: dict[str, np.ndarray] = {}
        self.station_tail_hits: dict[str, np.ndarray] = {}
        self.global_hits = np.zeros(100, dtype=np.float64)
        self.global_trials = 0.0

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
        p_global = _james_stein_shrink(
            self.global_hits,
            self.global_trials,
            self.prior_prob,
            min_trials=60.0,
            safety_factor=self.safety_factor,
        )
        if not self.by_station:
            return p_global

        st = str(meta_row["station"])
        st_hits = self.station_hits.get(st)
        st_trials = self.station_trials.get(st, 0.0)
        if st_hits is None or st_trials < 30.0:
            return p_global

        # 1) Station × 100-number shrunk adaptively toward global posterior
        p_num = _james_stein_shrink(
            st_hits,
            st_trials,
            p_global,
            min_trials=30.0,
            safety_factor=self.safety_factor,
        )

        # 2) Station × head/tail digit position (10x effective trials)
        eff_digit_trials = 10.0 * st_trials
        p_head = _james_stein_shrink(
            self.station_head_hits[st],
            eff_digit_trials,
            self.prior_prob,
            min_trials=150.0,
            safety_factor=self.safety_factor,
        )
        p_tail = _james_stein_shrink(
            self.station_tail_hits[st],
            eff_digit_trials,
            self.prior_prob,
            min_trials=150.0,
            safety_factor=self.safety_factor,
        )
        p_digit = np.clip(
            (p_head[self._heads_idx] * p_tail[self._tails_idx]) / max(1e-6, self.prior_prob),
            1e-5,
            1.0 - 1e-5,
        )

        p_combined = (1.0 - self.digit_blend) * p_num + self.digit_blend * p_digit
        return np.clip(p_combined, 1e-5, 1.0 - 1e-5)

    def update_day(self, y_day: np.ndarray, meta_row: pd.Series, day_idx: int) -> None:
        self.global_hits = self.global_hits * self.decay + y_day
        self.global_trials = self.global_trials * self.decay + 1.0

        st = str(meta_row["station"])
        if st not in self.station_hits:
            self.station_hits[st] = np.zeros(100, dtype=np.float64)
            self.station_trials[st] = 0.0
            self.station_head_hits[st] = np.zeros(10, dtype=np.float64)
            self.station_tail_hits[st] = np.zeros(10, dtype=np.float64)

        mat = y_day.reshape(10, 10)
        self.station_hits[st] = self.station_hits[st] * self.decay + y_day
        self.station_head_hits[st] = self.station_head_hits[st] * self.decay + mat.sum(axis=1)
        self.station_tail_hits[st] = self.station_tail_hits[st] * self.decay + mat.sum(axis=0)
        self.station_trials[st] = self.station_trials[st] * self.decay + 1.0
