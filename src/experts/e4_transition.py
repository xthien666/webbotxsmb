"""E4 (Candidate): Shrinkage Lag-1 Transition & Co-occurrence Expert (strictly causal)."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from src.experts.base import BaseExpert


class E4TransitionExpert(BaseExpert):
    """
    Causal Lag-1 transition expert:
    Estimates P(k appears at day t | numbers active at day t-1) via decayed transition counts
    shrunk strongly toward prior_prob (Empirical Bayes), combining 100x100 number transitions
    and 10x10 head/tail digit transitions.
    """

    name = "e4_transition"

    def __init__(
        self,
        target: str = "loto27",
        prior_strength: float = 600.0,
        half_life_days: float = 730.0,
        digit_blend: float = 0.4,
    ) -> None:
        super().__init__(target=target)
        self.prior_strength = float(prior_strength)
        self.decay = math.exp(-math.log(2.0) / max(1.0, float(half_life_days)))
        self.digit_blend = float(digit_blend)
        self._heads_idx = np.arange(100) // 10
        self._tails_idx = np.arange(100) % 10
        self.reset()

    def reset(self) -> None:
        self.trans_hits = np.zeros((100, 100), dtype=np.float64)
        self.src_counts = np.zeros(100, dtype=np.float64)
        self.head_trans = np.zeros((10, 10), dtype=np.float64)
        self.head_src = np.zeros(10, dtype=np.float64)
        self.tail_trans = np.zeros((10, 10), dtype=np.float64)
        self.tail_src = np.zeros(10, dtype=np.float64)
        self.prev_y: np.ndarray | None = None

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
        if self.prev_y is None or self.prev_y.sum() <= 0:
            return np.full(100, self.prior_prob, dtype=np.float64)

        active_prev = np.where(self.prev_y > 0)[0]
        if len(active_prev) == 0:
            return np.full(100, self.prior_prob, dtype=np.float64)

        # 1) 100x100 conditional transition averaged over active numbers at t-1
        a0 = self.prior_strength * self.prior_prob
        # Sum hits & exposures across active predecessors for variance reduction
        hits_sum = self.trans_hits[active_prev].sum(axis=0)  # (100,)
        trials_sum = float(self.src_counts[active_prev].sum())
        p_num = (a0 + hits_sum) / (self.prior_strength + trials_sum)

        # 2) 10x10 head & tail transitions
        prev_mat = self.prev_y.reshape(10, 10)
        prev_heads = np.where(prev_mat.sum(axis=1) > 0)[0]
        prev_tails = np.where(prev_mat.sum(axis=0) > 0)[0]

        d_strength = self.prior_strength * 0.5
        if len(prev_heads) > 0 and self.head_src[prev_heads].sum() > 0:
            h_hits = self.head_trans[prev_heads].sum(axis=0)  # (10,)
            h_trials = float(self.head_src[prev_heads].sum()) * 10.0
            p_head = (d_strength * self.prior_prob + h_hits) / (d_strength + h_trials)
        else:
            p_head = np.full(10, self.prior_prob)

        if len(prev_tails) > 0 and self.tail_src[prev_tails].sum() > 0:
            t_hits = self.tail_trans[prev_tails].sum(axis=0)  # (10,)
            t_trials = float(self.tail_src[prev_tails].sum()) * 10.0
            p_tail = (d_strength * self.prior_prob + t_hits) / (d_strength + t_trials)
        else:
            p_tail = np.full(10, self.prior_prob)

        p_digit = np.clip(
            (p_head[self._heads_idx] * p_tail[self._tails_idx]) / max(1e-6, self.prior_prob),
            1e-5,
            1.0 - 1e-5,
        )

        p_out = (1.0 - self.digit_blend) * p_num + self.digit_blend * p_digit
        return np.clip(p_out, 1e-5, 1.0 - 1e-5)

    def update_day(self, y_day: np.ndarray, meta_row: pd.Series, day_idx: int) -> None:
        y_vec = np.asarray(y_day, dtype=np.float64)
        if self.prev_y is not None:
            self.trans_hits *= self.decay
            self.src_counts *= self.decay
            self.head_trans *= self.decay
            self.head_src *= self.decay
            self.tail_trans *= self.decay
            self.tail_src *= self.decay

            active_prev = np.where(self.prev_y > 0)[0]
            if len(active_prev) > 0:
                self.trans_hits[active_prev] += y_vec[None, :]
                self.src_counts[active_prev] += 1.0

            prev_mat = self.prev_y.reshape(10, 10)
            cur_mat = y_vec.reshape(10, 10)
            prev_heads = np.where(prev_mat.sum(axis=1) > 0)[0]
            prev_tails = np.where(prev_mat.sum(axis=0) > 0)[0]
            if len(prev_heads) > 0:
                self.head_trans[prev_heads] += cur_mat.sum(axis=1)[None, :]
                self.head_src[prev_heads] += 1.0
            if len(prev_tails) > 0:
                self.tail_trans[prev_tails] += cur_mat.sum(axis=0)[None, :]
                self.tail_src[prev_tails] += 1.0

        self.prev_y = y_vec.copy()
