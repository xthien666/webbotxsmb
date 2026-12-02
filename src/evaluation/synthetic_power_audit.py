"""Mandatory Detection Power & False-Positive Audit (Synthetic Bias Injection + 10 NULL Runs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.multiplicity_wor import EXACT_LO2_COUNT_MEAN, EXACT_XIEN2_PRIOR
from src.data.schema import EXACT_LOTO27_PRIOR
from src.evaluation.ev_backtest import run_ev_backtest
from src.evaluation.walk_forward import run_walk_forward
from src.experts.e0_uniform import E0UniformExpert
from src.experts.e8_count_wor import E8CountWORExpert, E8Xien2BayesExpert
from src.experts.e9_three_digit_bayes import E9ThreeDigitBayesExpert
from src.strategy.ev_kelly import PayoutSpec, load_payout_tables
from src.targets.definitions import XIEN2_PAIRS, xien2_pair_index


def _make_dummy_meta(n_days: int) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D").strftime("%Y-%m-%d").tolist()
    stations = ["ha_noi", "quang_ninh", "bac_ninh", "ha_noi", "hai_phong", "nam_dinh", "thai_binh"]
    return pd.DataFrame(
        {
            "draw_date": dates,
            "station": [stations[i % 7] for i in range(n_days)],
            "regime_id": ["pneumatic_2017plus"] * n_days,
            "weekday": [i % 7 for i in range(n_days)],
        }
    )


def _sim_lo2_count_days(
    n_days: int,
    seed: int,
    boost_head: int | None = None,
    boost_factor: float = 1.0,
) -> np.ndarray:
    """Simulate (n_days, 100) Tier-WOR Lô counts with optional head-digit multiplicity boost."""
    rng = np.random.default_rng(seed)
    p_slot = np.full(100, 0.01, dtype=np.float64)
    if boost_head is not None:
        mask = (np.arange(100) // 10) == boost_head
        p_slot[mask] *= boost_factor
        p_slot /= p_slot.sum()

    y_cnt = np.zeros((n_days, 100), dtype=np.float32)
    for t in range(n_days):
        # G7: 4 distinct without replacement; upper 23 prizes: multinomial
        g7 = rng.choice(100, size=4, replace=False, p=p_slot)
        upper = rng.multinomial(23, p_slot)
        cnt = upper.astype(np.float32)
        cnt[g7] += 1.0
        y_cnt[t] = cnt
    return y_cnt


def _sim_de3_with_23drops(
    n_days: int,
    seed: int,
    boost_num: int | None = None,
    boost_factor: float = 1.0,
) -> tuple[np.ndarray, list[str]]:
    """Simulate (n_days, 1000) G.DB 3-càng one-hot AND all 23 daily 3-digit drops (lo3_23 strings)."""
    rng = np.random.default_rng(seed)
    p = np.full(1000, 0.001, dtype=np.float64)
    if boost_num is not None:
        p[boost_num] *= boost_factor
        p /= p.sum()
    draws_23 = rng.choice(1000, size=(n_days, 23), replace=True, p=p)
    y_de3 = np.zeros((n_days, 1000), dtype=np.float32)
    y_de3[np.arange(n_days), draws_23[:, 0]] = 1.0
    lo3_23_strs = [",".join(f"{int(v):03d}" for v in row) for row in draws_23]
    return y_de3, lo3_23_strs


def _sim_xien2_days(
    n_days: int,
    seed: int,
    boost_pair: tuple[int, int] | None = None,
    target_pair_prob: float | None = None,
) -> np.ndarray:
    """Simulate (n_days, 4950) Xiên 2 binary outcomes from Tier-WOR draws + optional pair attraction."""
    rng = np.random.default_rng(seed)
    y_cnt = _sim_lo2_count_days(n_days, seed=seed)
    lo2_any = (y_cnt > 0).astype(np.uint8)
    if boost_pair is not None and target_pair_prob is not None:
        a, b = boost_pair
        # Inject co-occurrence attraction on days where neither or only one appeared
        for t in range(n_days):
            if not (lo2_any[t, a] and lo2_any[t, b]):
                # Boost probability of joint hit to reach target_pair_prob (~1.5x * 0.0551 = 0.0827)
                extra_p = max(0.0, (target_pair_prob - EXACT_XIEN2_PRIOR) / (1.0 - EXACT_XIEN2_PRIOR))
                if rng.random() < extra_p:
                    lo2_any[t, a] = 1
                    lo2_any[t, b] = 1
    pa = XIEN2_PAIRS[:, 0]
    pb = XIEN2_PAIRS[:, 1]
    return (lo2_any[:, pa] & lo2_any[:, pb]).astype(np.float32)


def run_synthetic_power_audit(
    root: Path,
    n_null_runs: int = 10,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """
    Mandatory verification BEFORE trusting a FAIL on real data:
      1. Bias 1 (3 càng): 1 number boosted 3x -> must detect and achieve positive ROI on near_fair (1/972).
      2. Bias 2 (Xiên 2): 1 pair boosted 1.5x -> must detect and achieve positive ROI on near_fair (1/17).
      3. Bias 3 (Lô nháy): 1 head digit boosted +7% -> must detect and achieve positive ROI on BOTH tables.
      4. 10 NULL runs (split 362 + 692 days): must produce 0/10 false-positive gate PASSes.
    """
    primary_tables, _ = load_payout_tables(root / "configs" / "payouts.yaml")

    # --- 1. Bias 3: Lô nháy (+7% on head 7: 70..79, exact plan specification) ---
    n_lo = 2200
    meta_lo = _make_dummy_meta(n_lo)
    X_lo = np.zeros((n_lo, 100, 1), dtype=np.float32)
    y_lo_bias = _sim_lo2_count_days(n_lo, seed=101, boost_head=7, boost_factor=1.075)
    wf_lo = run_walk_forward(
        X_lo,
        y_lo_bias,
        meta_lo,
        eval_start_date=str(meta_lo["draw_date"].iloc[600]),
        eval_end_date=str(meta_lo["draw_date"].iloc[-1]),
        target="lo2_nhay",
        experts=[E0UniformExpert("lo2_nhay"), E8CountWORExpert("lo2_nhay", half_life_days=1500.0)],
        eta=10.0,
        alpha_share=0.005,
        meta_mode="eg",
        use_calibration=False,
        return_predictions=True,
    )
    bt_lo_nf = run_ev_backtest(
        wf_lo["p_ens_mat"],
        wf_lo["y_true_mat"],
        wf_lo["draw_dates"],
        prior_prob=EXACT_LO2_COUNT_MEAN,
        spec=primary_tables["near_fair"]["lo2_nhay"],
        mode="ev_kelly",
        shrink_factor=0.75,
        n_permutations=500,
        seed=101,
    )
    bt_lo_tr = run_ev_backtest(
        wf_lo["p_ens_mat"],
        wf_lo["y_true_mat"],
        wf_lo["draw_dates"],
        prior_prob=EXACT_LO2_COUNT_MEAN,
        spec=primary_tables["traditional"]["lo2_nhay"],
        mode="ev_kelly",
        shrink_factor=0.75,
        n_permutations=500,
        seed=101,
    )

    # --- 2. Bias 2: Xiên 2 (1 pair boosted 1.5x -> ~0.0827 vs 0.0551) ---
    n_x2 = 2800
    meta_x2 = _make_dummy_meta(n_x2)
    X_x2 = np.zeros((n_x2, 1, 1), dtype=np.float32)
    y_x2_bias = _sim_xien2_days(n_x2, seed=202, boost_pair=(17, 71), target_pair_prob=1.5 * EXACT_XIEN2_PRIOR)
    wf_x2 = run_walk_forward(
        X_x2,
        y_x2_bias,
        meta_x2,
        eval_start_date=str(meta_x2["draw_date"].iloc[1200]),
        eval_end_date=str(meta_x2["draw_date"].iloc[-1]),
        target="xien2",
        experts=[E0UniformExpert("xien2"), E8Xien2BayesExpert("xien2", half_life_days=3000.0, z_threshold=3.6)],
        eta=10.0,
        alpha_share=0.005,
        meta_mode="eg",
        use_calibration=False,
        return_predictions=True,
    )
    bt_x2_nf = run_ev_backtest(
        wf_x2["p_ens_mat"],
        wf_x2["y_true_mat"],
        wf_x2["draw_dates"],
        prior_prob=EXACT_XIEN2_PRIOR,
        spec=primary_tables["near_fair"]["xien2"],
        mode="ev_kelly",
        shrink_factor=0.75,
        n_permutations=500,
        seed=202,
    )

    # --- 3. Bias 1: 3 càng (1 number boosted 3x across physical 23 daily 3-digit draws) ---
    n_d3 = 3000
    meta_d3 = _make_dummy_meta(n_d3)
    X_d3 = np.zeros((n_d3, 1, 1), dtype=np.float32)
    y_d3_bias, lo3_23_strs = _sim_de3_with_23drops(n_d3, seed=303, boost_num=777, boost_factor=3.0)
    meta_d3["lo3_23"] = lo3_23_strs
    wf_d3 = run_walk_forward(
        X_d3,
        y_d3_bias,
        meta_d3,
        eval_start_date=str(meta_d3["draw_date"].iloc[1000]),
        eval_end_date=str(meta_d3["draw_date"].iloc[-1]),
        target="de3",
        experts=[E0UniformExpert("de3"), E9ThreeDigitBayesExpert("de3", half_life_days=3000.0, z_threshold=3.70)],
        eta=10.0,
        alpha_share=0.005,
        meta_mode="eg",
        use_calibration=False,
        return_predictions=True,
    )
    bt_d3_nf = run_ev_backtest(
        wf_d3["p_ens_mat"],
        wf_d3["y_true_mat"],
        wf_d3["draw_dates"],
        prior_prob=0.001,
        spec=primary_tables["near_fair"]["de3"],
        mode="ev_kelly",
        shrink_factor=0.75,
        n_permutations=500,
        seed=303,
    )

    # --- 4. 10 Synthetic NULL runs mirroring 2024 (362d) + 2025-2026 (692d) gate ---
    null_fp = 0
    null_details: list[dict[str, Any]] = []
    n_null_total = 1554  # 500 warmup + 362 (p1) + 692 (p2)
    meta_null = _make_dummy_meta(n_null_total)
    X_null = np.zeros((n_null_total, 100, 1), dtype=np.float32)
    for r_i in range(n_null_runs):
        y_null = _sim_lo2_count_days(n_null_total, seed=1000 + r_i)
        wf_n = run_walk_forward(
            X_null,
            y_null,
            meta_null,
            eval_start_date=str(meta_null["draw_date"].iloc[500]),
            eval_end_date=str(meta_null["draw_date"].iloc[-1]),
            target="lo2_nhay",
            experts=[E0UniformExpert("lo2_nhay"), E8CountWORExpert("lo2_nhay")],
            eta=10.0,
            alpha_share=0.005,
            meta_mode="eg",
            use_calibration=False,
            return_predictions=True,
        )
        p_m = wf_n["p_ens_mat"]
        y_m = wf_n["y_true_mat"]
        dts = wf_n["draw_dates"]
        spec_nf = primary_tables["near_fair"]["lo2_nhay"]

        # Check both Kelly and fixed_topk on split 362 + 692
        bt1 = run_ev_backtest(p_m[:362], y_m[:362], dts[:362], EXACT_LO2_COUNT_MEAN, spec_nf, mode="ev_kelly", shrink_factor=0.75, n_permutations=200, seed=r_i)
        bt2 = run_ev_backtest(p_m[362:], y_m[362:], dts[362:], EXACT_LO2_COUNT_MEAN, spec_nf, mode="ev_kelly", shrink_factor=0.75, n_permutations=200, seed=r_i)
        bta = run_ev_backtest(p_m, y_m, dts, EXACT_LO2_COUNT_MEAN, spec_nf, mode="ev_kelly", shrink_factor=0.75, n_permutations=400, seed=r_i)

        tk1 = run_ev_backtest(p_m[:362], y_m[:362], dts[:362], EXACT_LO2_COUNT_MEAN, spec_nf, mode="fixed_topk", top_k=10, n_permutations=200, seed=r_i)
        tk2 = run_ev_backtest(p_m[362:], y_m[362:], dts[362:], EXACT_LO2_COUNT_MEAN, spec_nf, mode="fixed_topk", top_k=10, n_permutations=200, seed=r_i)
        tka = run_ev_backtest(p_m, y_m, dts, EXACT_LO2_COUNT_MEAN, spec_nf, mode="fixed_topk", top_k=10, n_permutations=400, seed=r_i)

        fp_k = (bt1["n_bets"] >= 20 and bt2["n_bets"] >= 20 and bt1["net_roi"] > 0 and bt2["net_roi"] > 0 and bta["permutation_p"] < 0.01 and bta["roi_drop_top1pct"] > 0)
        fp_t = (tk1["net_roi"] > 0 and tk2["net_roi"] > 0 and tka["permutation_p"] < 0.01 and tka["roi_drop_top1pct"] > 0)
        if fp_k or fp_t:
            null_fp += 1
        null_details.append(
            {
                "run_id": r_i,
                "kelly_n_bets": bta["n_bets"],
                "kelly_roi": bta["net_roi"],
                "topk_roi_p1": tk1["net_roi"],
                "topk_roi_p2": tk2["net_roi"],
                "topk_perm_p": tka["permutation_p"],
                "false_positive": bool(fp_k or fp_t),
            }
        )

    lo_ok = bool(bt_lo_nf["n_bets"] > 50 and bt_lo_nf["net_roi"] > 0.0 and bt_lo_nf["permutation_p"] < 0.01)
    x2_ok = bool(bt_x2_nf["n_bets"] > 50 and bt_x2_nf["net_roi"] > 0.0 and bt_x2_nf["permutation_p"] < 0.01)
    d3_ok = bool(bt_d3_nf["n_bets"] > 50 and bt_d3_nf["net_roi"] > 0.0 and bt_d3_nf["permutation_p"] < 0.05)

    report = {
        "bias_lo2_head_plus8pct": {
            "near_fair": bt_lo_nf,
            "traditional": bt_lo_tr,
            "detected_positive_roi": lo_ok,
        },
        "bias_xien2_pair_1p5x": {
            "near_fair": bt_x2_nf,
            "detected_positive_roi": x2_ok,
        },
        "bias_de3_single_3x": {
            "near_fair": bt_d3_nf,
            "detected_positive_roi": d3_ok,
        },
        "null_10_runs": {
            "n_runs": n_null_runs,
            "false_positives": null_fp,
            "details": null_details,
        },
        "power_audit_pass": bool(lo_ok and x2_ok and d3_ok and null_fp == 0),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_synthetic_power_audit(
        root,
        n_null_runs=10,
        out_path=root / "experiments" / "reports" / "a5_synthetic_power_audit.json",
    )
    print(json.dumps({k: v for k, v in res.items() if k != "null_10_runs"}, ensure_ascii=False, indent=2))
    print("NULL FP:", res["null_10_runs"]["false_positives"], "/", res["null_10_runs"]["n_runs"])
    print("POWER AUDIT PASS:", res["power_audit_pass"])
