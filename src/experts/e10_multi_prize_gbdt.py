"""E10: Multi-Target Bagged LightGBM Expert (lo2_nhay Poisson, de2/loto27 Binary, de3 3-Cage Factorized)."""

from __future__ import annotations

from typing import Any
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.experts.base import BaseExpert
from src.meta.fixed_share import binary_log_loss_mean, poisson_log_loss_mean


class E10MultiPrizeGBDTExpert(BaseExpert):
    """
    Strictly causal bagged 3-seed LightGBM expert consuming the extended tabular + A2 bridge panel:
      - target='lo2_nhay': Poisson regressor predicting expected multiplicity (gated vs constant 0.27)
      - target in ('de2', 'gdb_last2', 'loto27'): Binary classifier (gated vs base/prior)
      - target='de3': Factorized 3-cage binary classifiers on 10-digit cages (gated vs uniform 0.10)
    If bagged predictions fail to beat the baseline on the internal 15% temporal validation tail,
    cleanly outputs exact `prior_prob`.
    """

    name = "e10_multi_prize_gbdt"

    def __init__(
        self,
        target: str = "lo2_nhay",
        rolling_window_days: int = 730,
        retrain_every_days: int = 45,
        early_stopping_rounds: int = 15,
        val_fraction: float = 0.15,
        bag_seeds: tuple[int, ...] = (42, 101, 2026),
        gate_margin: float = 1e-5,
    ) -> None:
        if target not in ("lo2_nhay", "de2", "gdb_last2", "loto27", "de3"):
            raise ValueError(f"E10MultiPrizeGBDTExpert does not support target={target}")
        super().__init__(target=target)
        self.rolling_window_days = int(rolling_window_days)
        self.retrain_every_days = int(retrain_every_days)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.val_fraction = float(val_fraction)
        self.bag_seeds = tuple(int(s) for s in bag_seeds)
        self.gate_margin = float(gate_margin)
        self.models: list[Any] = []
        self.cage_models: dict[str, list[Any]] = {}
        self.last_train_idx = -10_000

    def reset(self) -> None:
        self.models = []
        self.cage_models = {}
        self.last_train_idx = -10_000

    def _base_params(self, objective: str, metric: str) -> dict[str, Any]:
        return {
            "objective": objective,
            "metric": metric,
            "learning_rate": 0.02,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 500,
            "subsample": 0.7,
            "subsample_freq": 1,
            "colsample_bytree": 0.5,
            "reg_alpha": 5.0,
            "reg_lambda": 25.0,
            "n_estimators": 200,
            "n_jobs": 4,
            "verbose": -1,
        }

    def _fit_100(self, X: np.ndarray, y: np.ndarray, end_idx: int) -> None:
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

        if float(y_tr.sum()) < 10.0 or float(y_va.sum()) < 3.0:
            self.models = []
            return

        is_count = self.output_kind == "count"
        cand_models: list[Any] = []
        va_preds = np.zeros(len(y_va), dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for seed in self.bag_seeds:
                if is_count:
                    params = self._base_params("poisson", "poisson")
                    params["random_state"] = seed
                    mdl = lgb.LGBMRegressor(**params)
                    mdl.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                    )
                    va_preds += np.clip(mdl.predict(X_va), 1e-5, 5.0)
                else:
                    params = self._base_params("binary", "binary_logloss")
                    params["random_state"] = seed
                    mdl = lgb.LGBMClassifier(**params)
                    mdl.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                    )
                    va_preds += np.clip(mdl.predict_proba(X_va)[:, 1], 1e-5, 1.0 - 1e-5)
                cand_models.append(mdl)

        va_preds /= len(cand_models)
        if is_count:
            va_loss = poisson_log_loss_mean(va_preds, y_va)
            base_loss = min(
                poisson_log_loss_mean(np.full_like(y_va, float(y_tr.mean()), dtype=np.float64), y_va),
                poisson_log_loss_mean(np.full_like(y_va, self.prior_prob, dtype=np.float64), y_va),
            )
        else:
            va_loss = binary_log_loss_mean(va_preds, y_va)
            p_base = float(np.clip(y_tr.mean(), 1e-5, 1.0 - 1e-5))
            base_loss = min(
                binary_log_loss_mean(np.full_like(y_va, p_base, dtype=np.float64), y_va),
                binary_log_loss_mean(np.full_like(y_va, self.prior_prob, dtype=np.float64), y_va),
            )

        self.models = cand_models if va_loss < base_loss - self.gate_margin else []
        self.last_train_idx = end_idx

    def _build_digit_features(self, X: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
        """Aggregate (D, 100, F) into (D, 10, F) digit-level causal features by averaging over matching head/tail."""
        # Take the 10-slot summary by averaging X over each digit 0..9 in head position -> shape (D, 10, F)
        sub = X[start_idx:end_idx]  # (D, 100, F)
        return sub.reshape(len(sub), 10, 10, sub.shape[-1]).mean(axis=2)

    def _fit_de3(self, X: np.ndarray, y: np.ndarray, end_idx: int) -> None:
        """Fit 3 factorized 10-class binary cage GBDTs (hundreds, tens, units) with strict validation gating."""
        start_idx = max(0, end_idx - self.rolling_window_days)
        win_days = end_idx - start_idx
        if win_days < 180:
            self.cage_models = {}
            return

        val_days = max(30, int(round(win_days * self.val_fraction)))
        split_rel = win_days - val_days

        Xd = self._build_digit_features(X, start_idx, end_idx)  # (W, 10, F)
        y_cube = y[start_idx:end_idx].reshape(win_days, 10, 10, 10)
        cage_targets = {
            "h": y_cube.sum(axis=(2, 3)),  # (W, 10)
            "t": y_cube.sum(axis=(1, 3)),  # (W, 10)
            "u": y_cube.sum(axis=(1, 2)),  # (W, 10)
        }

        X_tr = Xd[:split_rel].reshape(-1, Xd.shape[-1])
        X_va = Xd[split_rel:].reshape(-1, Xd.shape[-1])
        new_cage_models: dict[str, list[Any]] = {}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for cname, yc in cage_targets.items():
                y_tr = (yc[:split_rel].reshape(-1) > 0.5).astype(np.float32)
                y_va = (yc[split_rel:].reshape(-1) > 0.5).astype(np.float32)
                if y_tr.sum() < 10 or y_va.sum() < 3:
                    new_cage_models[cname] = []
                    continue
                cands: list[Any] = []
                va_p = np.zeros(len(y_va), dtype=np.float64)
                for seed in self.bag_seeds:
                    params = self._base_params("binary", "binary_logloss")
                    params["min_child_samples"] = 120
                    params["random_state"] = seed
                    clf = lgb.LGBMClassifier(**params)
                    clf.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                    )
                    cands.append(clf)
                    va_p += np.clip(clf.predict_proba(X_va)[:, 1], 1e-5, 1.0 - 1e-5)
                va_p /= len(cands)
                va_loss = binary_log_loss_mean(va_p, y_va)
                base_loss = binary_log_loss_mean(np.full_like(y_va, 0.10, dtype=np.float64), y_va)
                new_cage_models[cname] = cands if va_loss < base_loss - self.gate_margin else []

        self.cage_models = new_cage_models
        self.last_train_idx = end_idx

    def warmup(self, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, end_idx: int) -> None:
        self.reset()
        if self.target == "de3":
            self._fit_de3(X, y, end_idx)
        else:
            self._fit_100(X, y, end_idx)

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
            if self.target == "de3":
                self._fit_de3(X_hist, y_hist, day_idx)
            else:
                self._fit_100(X_hist, y_hist, day_idx)

        if self.target == "de3":
            if not self.cage_models or not any(self.cage_models.values()):
                return np.full(1000, self.prior_prob, dtype=np.float64)
            Xd_day = X_day.reshape(10, 10, X_day.shape[-1]).mean(axis=1)  # (10, F)
            c_probs: dict[str, np.ndarray] = {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for cname in ("h", "t", "u"):
                    mdls = self.cage_models.get(cname, [])
                    if not mdls:
                        c_probs[cname] = np.full(10, 0.10, dtype=np.float64)
                    else:
                        p = np.mean([m.predict_proba(Xd_day)[:, 1] for m in mdls], axis=0)
                        p = np.clip(p, 1e-4, 0.99)
                        c_probs[cname] = p / p.sum()
            p3 = (c_probs["h"][:, None, None] * c_probs["t"][None, :, None] * c_probs["u"][None, None, :]).reshape(1000)
            p3 /= p3.sum()
            return np.clip(p3, 1e-6, 0.99)

        if not self.models:
            return np.full(100, self.prior_prob, dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.output_kind == "count":
                mu = np.mean([np.clip(m.predict(X_day), 1e-5, 5.0) for m in self.models], axis=0)
                return mu * (27.0 / mu.sum())
            probs = np.mean([m.predict_proba(X_day)[:, 1] for m in self.models], axis=0)
            return np.clip(probs, 1e-4, 1.0 - 1e-4)
