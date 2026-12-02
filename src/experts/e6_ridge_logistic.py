"""E6 (Candidate): Low-variance L2-regularized Logistic Regression expert with causal window scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.experts.base import BaseExpert


class E6RidgeLogisticExpert(BaseExpert):
    """
    Strictly causal L2-regularized Logistic Regression on rolling tabular panel.
    Includes an internal temporal validation gate: if linear predictions do not beat
    the training base rate on the internal validation tail, shrinks smoothly back to prior_prob.
    """

    name = "e6_logistic"

    def __init__(
        self,
        target: str = "loto27",
        rolling_window_days: int = 730,
        retrain_every_days: int = 30,
        C: float = 0.002,
        val_fraction: float = 0.15,
    ) -> None:
        super().__init__(target=target)
        self.rolling_window_days = int(rolling_window_days)
        self.retrain_every_days = int(retrain_every_days)
        self.C = float(C)
        self.val_fraction = float(val_fraction)
        self.scaler: StandardScaler | None = None
        self.model: LogisticRegression | None = None
        self.last_train_idx: int = -10_000

    def reset(self) -> None:
        self.scaler = None
        self.model = None
        self.last_train_idx = -10_000

    def _fit_window(self, X: np.ndarray, y: np.ndarray, end_idx: int) -> None:
        start_idx = max(0, end_idx - self.rolling_window_days)
        win_days = end_idx - start_idx
        if win_days < 90:
            self.model = None
            return

        val_days = max(20, int(round(win_days * self.val_fraction)))
        split_idx = end_idx - val_days

        X_tr = X[start_idx:split_idx].reshape(-1, X.shape[-1])
        y_tr = y[start_idx:split_idx].reshape(-1)
        X_va = X[split_idx:end_idx].reshape(-1, X.shape[-1])
        y_va = y[split_idx:end_idx].reshape(-1)

        if y_tr.sum() < 10 or y_va.sum() < 3:
            self.model = None
            return

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)

        clf = LogisticRegression(C=self.C, solver="lbfgs", max_iter=200)
        clf.fit(X_tr_s, y_tr)

        p_va = np.clip(clf.predict_proba(X_va_s)[:, 1], 1e-5, 1.0 - 1e-5)
        va_loss = float(-(y_va * np.log(p_va) + (1.0 - y_va) * np.log(1.0 - p_va)).mean())
        p_base = float(np.clip(y_tr.mean(), 1e-5, 1.0 - 1e-5))
        base_loss = float(-(y_va * np.log(p_base) + (1.0 - y_va) * np.log(1.0 - p_base)).mean())
        prior_loss = float(-(y_va * np.log(self.prior_prob) + (1.0 - y_va) * np.log(1.0 - self.prior_prob)).mean())
        ref_loss = min(base_loss, prior_loss)

        if va_loss >= ref_loss - 5e-5:
            self.scaler = None
            self.model = None
        else:
            self.scaler = scaler
            self.model = clf
        self.last_train_idx = end_idx

    def warmup(self, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, end_idx: int) -> None:
        self.reset()
        self._fit_window(X, y, end_idx)

    def predict_day(
        self,
        X_day: np.ndarray,
        meta_row: pd.Series,
        day_idx: int,
        X_hist: np.ndarray | None = None,
        y_hist: np.ndarray | None = None,
        meta_hist: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if (
            X_hist is not None
            and y_hist is not None
            and (day_idx - self.last_train_idx) >= self.retrain_every_days
        ):
            self._fit_window(X_hist, y_hist, day_idx)

        if self.model is None or self.scaler is None:
            return np.full(100, self.prior_prob, dtype=np.float64)

        probs = self.model.predict_proba(self.scaler.transform(X_day))[:, 1]
        return np.clip(probs, 1e-4, 1.0 - 1e-4)
