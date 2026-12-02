"""E3 v3: Empirical Bayes Factorized Digit Expert P(d1) * P(d2 | d1) with exact XSMB Tier-WOR physics."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from src.data.schema import slot_prob_to_loto27_wor
from src.experts.base import BaseExpert
from src.experts.e1_bayesian import _james_stein_shrink


class E3FactorizedDigitExpert(BaseExpert):
    """
    Factorizes 2-digit probabilities into P(d1) * P(d2 | d1) using Empirical Bayes (James-Stein)
    shrinkage toward uniform 0.1 and exact XSMB without-replacement G7 combinatorics.
    """

    name = "e3_factorized"

    def __init__(
        self,
        target: str = "loto27",
        smoothing_head: float = 800.0,
        smoothing_tail: float = 800.0,
        half_life_days: float = 730.0,
        safety_factor: float = 1.25,
    ) -> None:
        super().__init__(target=target)
        self.smoothing_head = float(smoothing_head)
        self.smoothing_tail = float(smoothing_tail)
        self.decay = math.exp(-math.log(2.0) / max(1.0, float(half_life_days)))
        self.safety_factor = float(safety_factor)
        self.joint_counts = np.zeros((10, 10), dtype=np.float64)

    def reset(self) -> None:
        self.joint_counts = np.zeros((10, 10), dtype=np.float64)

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
        total = float(self.joint_counts.sum())
        if total < 100.0:
            return np.full(100, self.prior_prob, dtype=np.float64)

        head_counts = self.joint_counts.sum(axis=1)  # (10,)
        p_head = _james_stein_shrink(
            head_counts,
            total,
            0.10,
            min_trials=100.0,
            safety_factor=self.safety_factor,
        )
        p_head = p_head / p_head.sum()

        # Conditional P(d2 | d1) shrunk adaptively toward marginal tail distribution
        tail_counts = self.joint_counts.sum(axis=0)
        p_tail_marg = _james_stein_shrink(
            tail_counts,
            total,
            0.10,
            min_trials=100.0,
            safety_factor=self.safety_factor,
        )
        p_tail_marg = p_tail_marg / p_tail_marg.sum()

        p_tail_given_head = np.zeros((10, 10), dtype=np.float64)
        for h in range(10):
            hc = float(head_counts[h])
            row_p = _james_stein_shrink(
                self.joint_counts[h],
                hc,
                p_tail_marg,
                min_trials=50.0,
                safety_factor=self.safety_factor,
            )
            p_tail_given_head[h] = row_p / row_p.sum()

        p_slot = (p_head[:, None] * p_tail_given_head).reshape(100)
        p_slot = p_slot / p_slot.sum()

        if self.target == "gdb_last2":
            return np.clip(p_slot, 1e-5, 1.0 - 1e-5)

        return slot_prob_to_loto27_wor(p_slot)

    def update_day(self, y_day: np.ndarray, meta_row: pd.Series, day_idx: int) -> None:
        mat = y_day.reshape(10, 10)
        self.joint_counts = self.joint_counts * self.decay + mat
