"""Causal rolling probability calibration (Platt Scaling) and ECE metric."""

from __future__ import annotations

from collections import deque
import numpy as np
from sklearn.linear_model import LogisticRegression


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability predictions and binary targets."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(targets, dtype=np.float64).ravel()
    if len(p) == 0:
        return 0.0

    # Quantile-adaptive bins work better than uniform [0,1] bins when probabilities cluster near 0.238 or 0.01
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        mask = (p > edges[i]) & (p <= edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


class CausalPlattCalibrator:
    """
    Strictly causal rolling Platt calibrator:
    - Fits regularized logistic calibration on past (logit(p_raw), y) strictly before day t.
    - Refits periodically every `refit_every` days once `min_days` have accumulated.
    """

    def __init__(self, window_days: int = 180, min_days: int = 60, refit_every: int = 14) -> None:
        self.window_days = window_days
        self.min_days = min_days
        self.refit_every = refit_every
        self._p_buf: deque[np.ndarray] = deque(maxlen=window_days)
        self._y_buf: deque[np.ndarray] = deque(maxlen=window_days)
        self._clf: LogisticRegression | None = None
        self._days_seen = 0

    def reset(self) -> None:
        self._p_buf.clear()
        self._y_buf.clear()
        self._clf = None
        self._days_seen = 0

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc)).reshape(-1, 1)

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        if self._clf is None:
            return np.clip(p_raw, 1e-6, 1.0 - 1e-6)
        logits = self._to_logit(p_raw)
        cal = self._clf.predict_proba(logits)[:, 1]
        return np.clip(cal, 1e-6, 1.0 - 1e-6)

    def update(self, p_raw: np.ndarray, y_day: np.ndarray) -> None:
        self._p_buf.append(np.asarray(p_raw, dtype=np.float64))
        self._y_buf.append(np.asarray(y_day, dtype=np.float64))
        self._days_seen += 1

        if len(self._p_buf) >= self.min_days and (self._clf is None or self._days_seen % self.refit_every == 0):
            p_all = np.concatenate(list(self._p_buf))
            y_all = np.concatenate(list(self._y_buf))
            if len(np.unique(y_all)) < 2 or float(np.std(p_all)) < 1e-7:
                self._clf = None
                return
            clf = LogisticRegression(C=0.5, solver="lbfgs", max_iter=200)
            clf.fit(self._to_logit(p_all), y_all)
            # Only accept monotonic positive slope calibrator
            if float(clf.coef_[0, 0]) > 0.0:
                self._clf = clf
            else:
                self._clf = None
