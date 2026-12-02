"""E2 v3: Multi-seed bagged LightGBM expert with strictly causal temporal early stopping."""

from __future__ import annotations

from typing import Any
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.experts.base import BaseExpert


class E2LightGBMExpert(BaseExpert):
    """
    Tabular multi-seed bagged LightGBM binary classifier retrained periodically on a rolling causal window.
    Uses a strictly temporal internal validation tail (last 15% of the rolling window)
    with early stopping + out-of-sample gate: only retains bagged models whose blended validation
    log-loss beats the training base rate, otherwise anchors cleanly at prior_prob.
    """

    name = "e2_lgbm"

    def __init__(
        self,
        target: str = "loto27",
        rolling_window_days: int = 730,
        retrain_every_days: int = 30,
        lgb_params: dict[str, Any] | None = None,
        early_stopping_rounds: int = 15,
        val_fraction: float = 0.15,
        bag_seeds: tuple[int, ...] = (42, 101, 2026),
    ) -> None:
        super().__init__(target=target)
        self.rolling_window_days = int(rolling_window_days)
        self.retrain_every_days = int(retrain_every_days)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.val_fraction = float(val_fraction)
        self.bag_seeds = tuple(int(s) for s in bag_seeds)

        default_params: dict[str, Any] = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.02,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 500,
            "subsample": 0.7,
            "subsample_freq": 1,
            "colsample_bytree": 0.5,
            "reg_alpha": 5.0,
            "reg_lambda": 25.0,
            "n_estimators": 250,
            "random_state": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
        if lgb_params:
            default_params.update(lgb_params)
        default_params.setdefault("metric", "binary_logloss")
        default_params.setdefault("verbose", -1)
        default_params.setdefault("n_jobs", 4)
        self.lgb_params = default_params
        self.models: list[lgb.LGBMClassifier] = []
        self.best_iteration_: int = 0
        self.last_train_idx: int = -10_000
        self._gain_accum: np.ndarray | None = None
        self._fit_count: int = 0
        self._best_iters: list[int] = []

    def reset(self) -> None:
        self.models = []
        self.best_iteration_ = 0
        self.last_train_idx = -10_000
        self._gain_accum = None
        self._fit_count = 0
        self._best_iters = []

    def _fit_window(self, X: np.ndarray, y: np.ndarray, end_idx: int) -> None:
        start_idx = max(0, end_idx - self.rolling_window_days)
        win_days = end_idx - start_idx
        if win_days < 90:
            self.models = []
            return

        val_days = max(20, int(round(win_days * self.val_fraction)))
        split_idx = end_idx - val_days

        X_tr = X[start_idx:split_idx].reshape(-1, X.shape[-1])
        y_tr = y[start_idx:split_idx].reshape(-1)
        X_va = X[split_idx:end_idx].reshape(-1, X.shape[-1])
        y_va = y[split_idx:end_idx].reshape(-1)

        if y_tr.sum() < 10 or y_va.sum() < 3:
            self.models = []
            return

        p_base = float(np.clip(y_tr.mean(), 1e-5, 1.0 - 1e-5))
        base_va_loss = float(-(y_va * np.log(p_base) + (1.0 - y_va) * np.log(1.0 - p_base)).mean())

        cand_models: list[lgb.LGBMClassifier] = []
        va_preds = np.zeros(len(y_va), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for seed in self.bag_seeds:
                params = dict(self.lgb_params)
                params["random_state"] = seed
                clf = lgb.LGBMClassifier(**params)
                clf.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                )
                cand_models.append(clf)
                va_preds += clf.predict_proba(X_va)[:, 1]

        va_preds = np.clip(va_preds / len(cand_models), 1e-5, 1.0 - 1e-5)
        bag_va_loss = float(-(y_va * np.log(va_preds) + (1.0 - y_va) * np.log(1.0 - va_preds)).mean())

        if bag_va_loss >= base_va_loss - 1e-6:
            self.models = []
            self.best_iteration_ = 0
        else:
            self.models = cand_models
            self.best_iteration_ = int(round(np.mean([int(getattr(m, "best_iteration_", 0) or 0) for m in cand_models])))
            avg_gains = np.mean(
                [m.booster_.feature_importance(importance_type="gain").astype(np.float64) for m in cand_models],
                axis=0,
            )
            if self._gain_accum is None:
                self._gain_accum = avg_gains
            else:
                self._gain_accum += avg_gains
            self._fit_count += 1

        self._best_iters.append(self.best_iteration_)
        self.last_train_idx = end_idx

    def top_feature_importances(self, feat_names: list[str], top_n: int = 15) -> list[dict[str, float | str]]:
        if self._gain_accum is None or self._fit_count == 0:
            return []
        avg_gain = self._gain_accum / self._fit_count
        total = float(avg_gain.sum()) or 1.0
        order = np.argsort(avg_gain)[::-1][:top_n]
        return [
            {
                "feature": feat_names[int(i)],
                "avg_gain": float(avg_gain[int(i)]),
                "share": float(avg_gain[int(i)] / total),
            }
            for i in order
        ]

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

        if not self.models:
            return np.full(100, self.prior_prob, dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probs = np.mean([m.predict_proba(X_day)[:, 1] for m in self.models], axis=0)
        return np.clip(probs, 1e-4, 1.0 - 1e-4)
