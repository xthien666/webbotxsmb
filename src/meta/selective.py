"""Causal Selective Prediction gate using pre-registered confidence thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_daily_confidence(p_ens: np.ndarray, w0_weight: float, prior_prob: float, top_k: int = 10) -> float:
    """
    Strictly causal confidence score computed BEFORE observing day t:
    combines non-uniform expert trust (1 - w0) with mean Top-K probability lift above prior.
    """
    top_mean = float(np.sort(p_ens)[-top_k:].mean())
    lift = max(0.0, top_mean - prior_prob)
    return float((1.0 - w0_weight) * lift)


def fit_selective_thresholds(
    val_daily_df: pd.DataFrame,
    coverages: tuple[float, ...] = (1.0, 0.5, 0.2),
    max_w0_weight: float = 0.65,
) -> dict[str, float]:
    """
    Fit fixed confidence thresholds on Validation (e.g. 2022-2023) so they can be
    pre-registered and applied strictly causally day-by-day on Lockbox.
    """
    eligible = val_daily_df[val_daily_df["w_e0_uniform"] <= max_w0_weight]
    source_conf = eligible["confidence"] if len(eligible) >= 10 else val_daily_df["confidence"]
    thresholds: dict[str, float] = {}
    for cov in coverages:
        key = f"cov_{int(round(cov * 100))}"
        if cov >= 0.999:
            thresholds[key] = -1.0
        else:
            q = max(0.0, min(1.0, 1.0 - cov))
            thresholds[key] = float(np.quantile(source_conf.to_numpy(dtype=np.float64), q))
    return thresholds


def evaluate_coverage_curve(
    daily_df: pd.DataFrame,
    coverages: tuple[float, ...] = (1.0, 0.5, 0.2),
    max_w0_weight: float = 0.65,
    preregistered_thresholds: dict[str, float] | None = None,
) -> list[dict[str, float | str]]:
    """
    Evaluate selective prediction strictly causally using pre-registered thresholds.
    If preregistered_thresholds is None (e.g. during Validation fitting), fit thresholds on daily_df
    and mark mode='in_sample_val_fit'; on Lockbox pass thresholds from Validation for mode='causal_fixed_threshold'.
    """
    mode = "causal_fixed_threshold" if preregistered_thresholds is not None else "in_sample_val_fit"
    thresholds = preregistered_thresholds or fit_selective_thresholds(
        daily_df, coverages=coverages, max_w0_weight=max_w0_weight
    )

    rows: list[dict[str, float | str]] = []
    n_total = max(1, len(daily_df))
    for cov in coverages:
        key = f"cov_{int(round(cov * 100))}"
        thr = float(thresholds.get(key, -1.0))
        if cov >= 0.999 or thr < 0.0:
            sub = daily_df
        else:
            sub = daily_df[(daily_df["w_e0_uniform"] <= max_w0_weight) & (daily_df["confidence"] >= thr)]

        if len(sub) == 0:
            rows.append(
                {
                    "mode": mode,
                    "target_coverage": float(cov),
                    "confidence_threshold": thr,
                    "actual_days": 0,
                    "actual_coverage": 0.0,
                    "ens_logloss": float("nan"),
                    "e0_logloss": float("nan"),
                    "hit_at_5": float("nan"),
                    "hit_at_10": float("nan"),
                }
            )
        else:
            rows.append(
                {
                    "mode": mode,
                    "target_coverage": float(cov),
                    "confidence_threshold": thr,
                    "actual_days": int(len(sub)),
                    "actual_coverage": float(len(sub) / n_total),
                    "ens_logloss": float(sub["loss_ens"].mean()),
                    "e0_logloss": float(sub["loss_e0_uniform"].mean()),
                    "hit_at_5": float(sub["hit_at_5"].mean()),
                    "hit_at_10": float(sub["hit_at_10"].mean()),
                }
            )
    return rows
