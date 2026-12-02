"""E0: Uniform distribution anchor expert."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.experts.base import BaseExpert


class E0UniformExpert(BaseExpert):
    """Constant theoretical uniform baseline (anchor for Hedge)."""

    name = "e0_uniform"

    def reset(self) -> None:
        return None

    def warmup(self, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, end_idx: int) -> None:
        return None

    def predict_day(
        self,
        X_day: np.ndarray,
        meta_row: pd.Series,
        day_idx: int,
        X_hist: np.ndarray | None = None,
        y_hist: np.ndarray | None = None,
        meta_hist: pd.DataFrame | None = None,
    ) -> np.ndarray:
        return np.full(self.n_classes, self.prior_prob, dtype=np.float64)
