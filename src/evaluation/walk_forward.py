"""Walk-forward backtest engine for E0-E3 + Fixed-Share Hedge + Causal Calibration."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from src.data.schema import NAIVE_IID_LOTO27_PRIOR
from src.evaluation.metrics import (
    brier_score_day,
    hit_at_k,
    hit_binomial_pvalue,
    lift_at_k,
    paired_logloss_pvalue,
    permutation_logloss_pvalue,
)
from src.experts.base import BaseExpert
from src.experts.e0_uniform import E0UniformExpert
from src.experts.e1_bayesian import E1BayesianExpert
from src.experts.e2_lgbm import E2LightGBMExpert
from src.experts.e3_factorized import E3FactorizedDigitExpert
from src.experts.e4_transition import E4TransitionExpert
from src.experts.e5_sequence_gpu import E5SequenceGPUExpert, HAS_TORCH
from src.experts.e6_ridge_logistic import E6RidgeLogisticExpert
from src.experts.e7_cage_bayes import E7FullCageBayesExpert
from src.experts.e8_count_wor import E8CountWORExpert, E8Xien2BayesExpert
from src.experts.e9_three_digit_bayes import E9ThreeDigitBayesExpert
from src.experts.e10_multi_prize_gbdt import E10MultiPrizeGBDTExpert
from src.meta.calibration import CausalPlattCalibrator, expected_calibration_error
from src.meta.fixed_share import FixedShareHedge, binary_log_loss_mean, poisson_log_loss_mean
from src.meta.selective import compute_daily_confidence, evaluate_coverage_curve, fit_selective_thresholds


def build_default_experts(
    target: str = "loto27",
    experts_cfg: dict[str, Any] | None = None,
    include_e2: bool = True,
    rolling_window_days: int | None = None,
    retrain_every_days: int | None = None,
    candidates: list[str] | None = None,
) -> list[BaseExpert]:
    """Instantiate E0-E3 (plus optional candidate experts e4, e5) from configs/experts.yaml."""
    cfg = experts_cfg or {}
    e1_cfg = cfg.get("e1_bayesian", {})
    e2_cfg = cfg.get("e2_lgbm", {})
    e3_cfg = cfg.get("e3_factorized", {})
    e4_cfg = cfg.get("e4_transition", {})
    e5_cfg = cfg.get("e5_seq_gru", {})
    e6_cfg = cfg.get("e6_logistic", {})
    e7_cfg = cfg.get("e7_cage_bayes", {})

    experts: list[BaseExpert] = [
        E0UniformExpert(target=target),
        E1BayesianExpert(
            target=target,
            prior_strength=float(e1_cfg.get("prior_strength", 1200.0)),
            half_life_days=float(e1_cfg.get("half_life_days", 730.0)),
            by_station=bool(e1_cfg.get("by_station", True)),
            digit_blend=float(e1_cfg.get("digit_blend", 0.5)),
            safety_factor=float(e1_cfg.get("safety_factor", 1.25)),
        ),
    ]
    if include_e2:
        experts.append(
            E2LightGBMExpert(
                target=target,
                rolling_window_days=int(rolling_window_days or e2_cfg.get("rolling_window_days", 730)),
                retrain_every_days=int(retrain_every_days or e2_cfg.get("retrain_every_days", 30)),
                lgb_params=e2_cfg.get("params"),
                early_stopping_rounds=int(e2_cfg.get("early_stopping_rounds", 15)),
                val_fraction=float(e2_cfg.get("val_fraction", 0.15)),
                bag_seeds=tuple(e2_cfg.get("bag_seeds", [42, 101, 2026])),
            )
        )
    experts.append(
        E3FactorizedDigitExpert(
            target=target,
            smoothing_head=float(e3_cfg.get("smoothing_head", 800.0)),
            smoothing_tail=float(e3_cfg.get("smoothing_tail", 800.0)),
            half_life_days=float(e3_cfg.get("half_life_days", 730.0)),
            safety_factor=float(e3_cfg.get("safety_factor", 1.25)),
        )
    )

    cand_set = {c.strip().lower() for c in (candidates or []) if c.strip()}
    if "e4" in cand_set:
        experts.append(
            E4TransitionExpert(
                target=target,
                prior_strength=float(e4_cfg.get("prior_strength", 900.0)),
                half_life_days=float(e4_cfg.get("half_life_days", 730.0)),
                digit_blend=float(e4_cfg.get("digit_blend", 0.4)),
            )
        )
    if "e5" in cand_set:
        if not HAS_TORCH:
            raise RuntimeError("Candidate e5 (E5SequenceGPUExpert) requires PyTorch (`pip install torch`).")
        experts.append(
            E5SequenceGPUExpert(
                target=target,
                seq_len=int(e5_cfg.get("seq_len", 30)),
                rolling_window_days=int(e5_cfg.get("rolling_window_days", 1095)),
                retrain_every_days=int(e5_cfg.get("retrain_every_days", 60)),
                hidden_dim=int(e5_cfg.get("hidden_dim", 64)),
                dropout=float(e5_cfg.get("dropout", 0.4)),
                epochs=int(e5_cfg.get("epochs", 12)),
                batch_size=int(e5_cfg.get("batch_size", 64)),
                lr=float(e5_cfg.get("lr", 1e-3)),
                weight_decay=float(e5_cfg.get("weight_decay", 1e-2)),
            )
        )
    if "e6" in cand_set:
        experts.append(
            E6RidgeLogisticExpert(
                target=target,
                rolling_window_days=int(rolling_window_days or e6_cfg.get("rolling_window_days", 730)),
                retrain_every_days=int(retrain_every_days or e6_cfg.get("retrain_every_days", 30)),
                C=float(e6_cfg.get("C", 0.002)),
                val_fraction=float(e6_cfg.get("val_fraction", 0.15)),
            )
        )
    if "e7" in cand_set:
        experts.append(
            E7FullCageBayesExpert(
                target=target,
                half_life_days=float(e7_cfg.get("half_life_days", 730.0)),
                safety_factor=float(e7_cfg.get("safety_factor", 1.25)),
            )
        )
    return experts


def build_experts_for_target(
    target: str,
    experts_cfg: dict[str, Any] | None = None,
    include_gbdt: bool = True,
    candidates: list[str] | None = None,
) -> list[BaseExpert]:
    """Instantiate the appropriate causal expert ensemble for any supported XSMB target."""
    if target in ("loto27", "gdb_last2"):
        return build_default_experts(
            target=target,
            experts_cfg=experts_cfg,
            include_e2=include_gbdt,
            candidates=candidates,
        )
    if target == "de2":
        experts: list[BaseExpert] = build_default_experts(
            target="gdb_last2",
            experts_cfg=experts_cfg,
            include_e2=include_gbdt,
            candidates=candidates or ["e6", "e7"],
        )
        if include_gbdt:
            experts.append(E10MultiPrizeGBDTExpert(target="de2"))
        return experts
    if target == "lo2_nhay":
        experts = [
            E0UniformExpert(target="lo2_nhay"),
            E8CountWORExpert(target="lo2_nhay"),
        ]
        if include_gbdt:
            experts.append(E10MultiPrizeGBDTExpert(target="lo2_nhay"))
        return experts
    if target == "de3":
        experts = [
            E0UniformExpert(target="de3"),
            E9ThreeDigitBayesExpert(target="de3"),
        ]
        if include_gbdt:
            experts.append(E10MultiPrizeGBDTExpert(target="de3"))
        return experts
    if target == "lo3_nhay":
        return [
            E0UniformExpert(target="lo3_nhay"),
            E9ThreeDigitBayesExpert(target="lo3_nhay"),
        ]
    if target == "xien2":
        return [
            E0UniformExpert(target="xien2"),
            E8Xien2BayesExpert(target="xien2"),
        ]
    raise ValueError(f"Unsupported target: {target}")


def run_walk_forward(
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    eval_start_date: str,
    eval_end_date: str,
    target: str = "loto27",
    experts: list[BaseExpert] | None = None,
    feat_names: list[str] | None = None,
    eta: float = 10.0,
    alpha_share: float = 0.005,
    meta_mode: str = "hedge",
    history_start_date: str | None = None,
    use_calibration: bool = True,
    preregistered_thresholds: dict[str, float] | None = None,
    max_w0_weight: float = 0.65,
    return_predictions: bool = False,
) -> dict[str, Any]:
    """
    Strictly causal walk-forward simulation supporting both binary and count targets.
    """
    if history_start_date is not None:
        mask = meta["draw_date"] >= history_start_date
        X = X[mask.to_numpy()]
        y = y[mask.to_numpy()]
        meta = meta[mask].reset_index(drop=True)

    dates = meta["draw_date"].to_numpy()
    start_indices = np.where(dates >= eval_start_date)[0]
    end_indices = np.where(dates <= eval_end_date)[0]
    if len(start_indices) == 0 or len(end_indices) == 0:
        raise ValueError(f"Empty evaluation range {eval_start_date}..{eval_end_date}")

    eval_start_idx = int(start_indices[0])
    eval_end_idx = int(end_indices[-1])

    if experts is None:
        experts = build_experts_for_target(target=target)

    for exp in experts:
        exp.warmup(X, y, meta, eval_start_idx)

    expert_names = [e.name for e in experts]
    output_kind = experts[0].output_kind
    n_classes = experts[0].n_classes
    loss_kind = "poisson" if output_kind == "count" else "binary"
    loss_fn = poisson_log_loss_mean if loss_kind == "poisson" else binary_log_loss_mean

    # Scale learning rate eta proportionally to n_classes/100 so per-event weight updates
    # stay invariant across 100-class (Lô/Đề), 1,000-class (3 càng), and 4,950-class (Xiên 2).
    eta_eff = float(eta) * (float(n_classes) / 100.0)
    hedge = FixedShareHedge(
        expert_names=expert_names,
        eta=eta_eff,
        alpha_share=alpha_share,
        mode=meta_mode,
        loss_kind=loss_kind,
    )
    calibrator = (
        CausalPlattCalibrator(window_days=180, min_days=60, refit_every=14)
        if (use_calibration and loss_kind == "binary" and n_classes == 100)
        else None
    )
    prior_prob = experts[0].prior_prob

    daily_records: list[dict[str, Any]] = []
    all_p_ens: list[np.ndarray] = []
    all_y_true: list[np.ndarray] = []
    hits_5_sum = 0
    hits_10_sum = 0

    for t in range(eval_start_idx, eval_end_idx + 1):
        meta_row = meta.iloc[t]
        X_day = X[t]
        y_day = y[t]

        probs_list = [
            exp.predict_day(X_day, meta_row, t, X_hist=X, y_hist=y, meta_hist=meta)
            for exp in experts
        ]
        expert_probs = np.vstack(probs_list)  # (M, K)
        p_raw = hedge.combine(expert_probs)
        p_ens = calibrator.transform(p_raw) if calibrator is not None else p_raw

        all_p_ens.append(p_ens)
        all_y_true.append(y_day)

        loss_ens = loss_fn(p_ens, y_day)
        loss_ens_raw = loss_fn(p_raw, y_day)
        naive_p = NAIVE_IID_LOTO27_PRIOR if target == "loto27" else prior_prob
        loss_naive = loss_fn(np.full(n_classes, naive_p, dtype=np.float64), y_day)
        h5 = hit_at_k(p_ens, y_day, 5)
        h10 = hit_at_k(p_ens, y_day, 10)
        if loss_kind == "binary":
            hits_5_sum += int(round(h5 * 5))
            hits_10_sum += int(round(h10 * 10))
        brier_ens = brier_score_day(p_ens, y_day)
        conf = compute_daily_confidence(p_ens, float(hedge.weights[0]), prior_prob, top_k=10)

        rec: dict[str, Any] = {
            "draw_date": str(meta_row["draw_date"]),
            "station": str(meta_row["station"]),
            "loss_ens": loss_ens,
            "loss_ens_raw": loss_ens_raw,
            "loss_e0_naive_iid": loss_naive,
            "brier_ens": brier_ens,
            "hit_at_5": h5,
            "hit_at_10": h10,
            "confidence": conf,
        }
        for i, ename in enumerate(expert_names):
            rec[f"w_{ename}"] = float(hedge.weights[i])
            rec[f"loss_{ename}"] = loss_fn(expert_probs[i], y_day)

        daily_records.append(rec)

        # Observe true outcome AFTER evaluation
        if calibrator is not None:
            calibrator.update(p_raw, y_day)
        hedge.update(expert_probs, y_day)
        for exp in experts:
            exp.update_day(y_day, meta_row, t)

    daily_df = pd.DataFrame(daily_records)
    n_days = len(daily_df)

    mean_losses = {
        "ensemble": float(daily_df["loss_ens"].mean()),
        "ensemble_raw": float(daily_df["loss_ens_raw"].mean()),
        "e0_naive_iid": float(daily_df["loss_e0_naive_iid"].mean()),
    }
    for ename in expert_names:
        mean_losses[ename] = float(daily_df[f"loss_{ename}"].mean())

    loss_ens_arr = daily_df["loss_ens"].to_numpy()
    loss_e0_arr = daily_df["loss_e0_uniform"].to_numpy()
    loss_naive_arr = daily_df["loss_e0_naive_iid"].to_numpy()
    p_val_loss = paired_logloss_pvalue(loss_ens_arr, loss_e0_arr)
    p_val_perm = permutation_logloss_pvalue(loss_ens_arr, loss_e0_arr, n_permutations=2000, seed=42)
    p_val_vs_naive = permutation_logloss_pvalue(loss_ens_arr, loss_naive_arr, n_permutations=2000, seed=42)

    p_mat = np.vstack(all_p_ens)
    y_mat = np.vstack(all_y_true)
    if loss_kind == "binary":
        p_val_hit10 = hit_binomial_pvalue(hits_10_sum, n_days * 10, prior_prob)
        p_val_hit5 = hit_binomial_pvalue(hits_5_sum, n_days * 5, prior_prob)
        ece = expected_calibration_error(p_mat, y_mat, n_bins=10)
    else:
        p_val_hit10 = float("nan")
        p_val_hit5 = float("nan")
        ece = float(abs(p_mat.mean() - y_mat.mean()))

    h5_mean = float(daily_df["hit_at_5"].mean())
    h10_mean = float(daily_df["hit_at_10"].mean())

    final_weights = {ename: float(daily_df[f"w_{ename}"].iloc[-1]) for ename in expert_names}
    avg_weights = {ename: float(daily_df[f"w_{ename}"].mean()) for ename in expert_names}

    fitted_thresholds = fit_selective_thresholds(daily_df, max_w0_weight=max_w0_weight)
    coverage_curve = evaluate_coverage_curve(
        daily_df,
        max_w0_weight=max_w0_weight,
        preregistered_thresholds=preregistered_thresholds,
    )

    e2_importances: list[dict[str, float | str]] = []
    if feat_names:
        for exp in experts:
            if isinstance(exp, E2LightGBMExpert):
                e2_importances = exp.top_feature_importances(feat_names, top_n=15)

    out: dict[str, Any] = {
        "target": target,
        "output_kind": output_kind,
        "n_classes": n_classes,
        "history_start_date": history_start_date or str(meta["draw_date"].iloc[0]),
        "eval_start_date": eval_start_date,
        "eval_end_date": eval_end_date,
        "eval_days": n_days,
        "prior_prob": float(prior_prob),
        "mean_logloss": mean_losses,
        "logloss_delta_vs_e0": float(mean_losses["ensemble"] - mean_losses["e0_uniform"]),
        "logloss_delta_vs_naive_iid": float(mean_losses["ensemble"] - mean_losses["e0_naive_iid"]),
        "paired_logloss_pvalue": p_val_loss,
        "permutation_logloss_pvalue": p_val_perm,
        "perm_pvalue_vs_naive_iid": p_val_vs_naive,
        "mean_brier_ens": float(daily_df["brier_ens"].mean()),
        "ece": ece,
        "hit_at_5": h5_mean,
        "lift_at_5": lift_at_k(h5_mean, prior_prob),
        "hit_at_5_pvalue": p_val_hit5,
        "hit_at_10": h10_mean,
        "lift_at_10": lift_at_k(h10_mean, prior_prob),
        "hit_at_10_pvalue": p_val_hit10,
        "avg_weights": avg_weights,
        "final_weights": final_weights,
        "fitted_selective_thresholds": fitted_thresholds,
        "coverage_curve": coverage_curve,
        "e2_top_features": e2_importances,
        "daily_df": daily_df,
    }
    if return_predictions:
        out["p_ens_mat"] = p_mat
        out["y_true_mat"] = y_mat
        out["draw_dates"] = daily_df["draw_date"].tolist()
    return out
