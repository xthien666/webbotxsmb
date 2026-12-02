"""Multi-year (6-year 2018-2023) expanding walk-forward cross-validation strictly <= 2023-12-31."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.analysis.pair_bridge_scan import build_extended_bridge_features
from src.evaluation.walk_forward import build_experts_for_target, run_walk_forward
from src.features.builder import build_feature_panel
from src.targets.definitions import build_targets


def load_panel_and_target(
    root: Path,
    target: str,
    include_bridge_features: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """Load strictly causal feature panel (optionally augmented with A2 bridge features) and target matrix."""
    draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet")
    events = pd.read_parquet(root / "data" / "processed" / "events.parquet")
    X, y_loto, y_gdb, feat_names, meta = build_feature_panel(draws, events)
    if include_bridge_features:
        X_ext, ext_names = build_extended_bridge_features(draws)
        X = np.concatenate([X, X_ext], axis=-1)
        feat_names = feat_names + ext_names

    if target == "loto27":
        return X, y_loto, feat_names, meta
    if target in ("gdb_last2", "de2"):
        return X, y_gdb, feat_names, meta

    t_dict = build_targets(draws, include_xien2=(target == "xien2"))
    mapping = {
        "lo2_nhay": "lo2_count",
        "de3": "de3_onehot",
        "lo3_nhay": "lo3_count",
        "xien2": "xien2_hit",
    }
    if target not in mapping:
        raise ValueError(f"Unsupported target: {target}")
    return X, t_dict[mapping[target]], feat_names, meta


def run_multiyear_cv(
    root: Path,
    target: str = "loto27",
    candidates: list[str] | None = None,
    meta_mode: str = "eg",
    history_start_date: str = "2005-01-01",
    years: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023),
    include_gbdt: bool = True,
    return_predictions: bool = False,
) -> dict[str, Any]:
    """Run strictly causal expanding walk-forward across 6 independent years (2018-2023)."""
    exp_cfg = yaml.safe_load((root / "configs" / "experts.yaml").read_text(encoding="utf-8"))
    X, y_target, feat_names, meta = load_panel_and_target(
        root, target=target, include_bridge_features=(target not in ("loto27", "gdb_last2"))
    )

    experts = build_experts_for_target(
        target=target,
        experts_cfg=exp_cfg["experts"],
        include_gbdt=include_gbdt,
        candidates=candidates,
    )
    res = run_walk_forward(
        X,
        y_target,
        meta,
        eval_start_date=f"{years[0]}-01-01",
        eval_end_date=f"{years[-1]}-12-31",
        target=target,
        experts=experts,
        feat_names=feat_names,
        eta=float(exp_cfg["meta_learner"]["eta"]),
        alpha_share=float(exp_cfg["meta_learner"]["alpha_share"]),
        meta_mode=meta_mode,
        history_start_date=history_start_date,
        use_calibration=False,
        return_predictions=return_predictions,
    )

    daily = res["daily_df"].copy()
    daily["year"] = daily["draw_date"].str[:4].astype(int)
    per_year: list[dict[str, Any]] = []
    for y in years:
        sub = daily[daily["year"] == y]
        if sub.empty:
            continue
        per_year.append(
            {
                "year": y,
                "days": int(len(sub)),
                "e0_naive_iid": float(sub["loss_e0_naive_iid"].mean()),
                "e0_exact_wor": float(sub["loss_e0_uniform"].mean()),
                "ensemble": float(sub["loss_ens"].mean()),
                "delta_vs_exact": float(sub["loss_ens"].mean() - sub["loss_e0_uniform"].mean()),
                "delta_vs_naive": float(sub["loss_ens"].mean() - sub["loss_e0_naive_iid"].mean()),
                "hit_at_10": float(sub["hit_at_10"].mean()),
            }
        )

    out: dict[str, Any] = {
        "target": target,
        "output_kind": res["output_kind"],
        "candidates": candidates or [],
        "meta_mode": meta_mode,
        "history_start_date": history_start_date,
        "eval_span": f"{years[0]}-01-01..{years[-1]}-12-31",
        "eval_days": res["eval_days"],
        "prior_prob": res["prior_prob"],
        "mean_logloss": res["mean_logloss"],
        "delta_vs_exact_wor": res["logloss_delta_vs_e0"],
        "delta_vs_naive_iid": res["logloss_delta_vs_naive_iid"],
        "perm_pvalue_vs_exact": res["permutation_logloss_pvalue"],
        "perm_pvalue_vs_naive": res["perm_pvalue_vs_naive_iid"],
        "ece": res["ece"],
        "hit_at_5": res["hit_at_5"],
        "lift_at_5": res["lift_at_5"],
        "hit_at_10": res["hit_at_10"],
        "lift_at_10": res["lift_at_10"],
        "avg_weights": res["avg_weights"],
        "final_weights": res["final_weights"],
        "per_year": per_year,
    }
    if return_predictions:
        out["p_ens_mat"] = res["p_ens_mat"]
        out["y_true_mat"] = res["y_true_mat"]
        out["draw_dates"] = res["draw_dates"]
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        choices=["loto27", "gdb_last2", "de2", "lo2_nhay", "de3", "lo3_nhay", "xien2"],
        default="loto27",
    )
    parser.add_argument("--candidates", default="e6,e7")
    parser.add_argument("--history-start", default="2005-01-01")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    cands = [c.strip() for c in args.candidates.split(",") if c.strip()]
    out = run_multiyear_cv(root, target=args.target, candidates=cands, history_start_date=args.history_start)
    suffix = f"_{'_'.join(cands)}" if cands else ""
    out_path = root / "experiments" / "reports" / f"v4_6year_cv_{args.target}{suffix}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
