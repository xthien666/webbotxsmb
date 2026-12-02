"""Pha 4 v3: Sanity audit on NULL (exact XSMB Tier-WOR), persistent bias, single-station subtle cage bias, and drift switch."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from src.data.events import build_events_table
from src.data.schema import PRIZE_COLS, PRIZE_LENGTHS, WEEKDAY_TO_STATION
from src.evaluation.walk_forward import build_default_experts, run_walk_forward
from src.features.builder import build_feature_panel

G7_COLS = ["g7_1", "g7_2", "g7_3", "g7_4"]


def _build_tail_biased_probs(tail_digit: int, tail_boost: float) -> np.ndarray:
    """Boost all 10 two-digit numbers ending in `tail_digit` (realistic units-cage physical ball bias)."""
    target_mass = 0.10 + tail_boost
    other_mass = 1.0 - target_mass
    probs = np.full(100, other_mass / 90.0, dtype=np.float64)
    for head in range(10):
        probs[head * 10 + tail_digit] = target_mass / 10.0
    return probs


def generate_synthetic_draws(
    n_days: int = 1200,
    seed: int = 42,
    bias_station: str | None = None,
    bias_tail_digit: int = 7,
    tail_boost: float = 0.05,
    drift_switch_day: int | None = None,
    switch_tail_digit: int = 3,
    start_date: str = "2020-01-01",
) -> pd.DataFrame:
    """
    Generate synthetic XSMB draws honoring real XSMB within-tier without-replacement G7 physics:
    - If bias_station is None: pure fair draws (NULL test).
    - If bias_station == 'all' or a specific station slug: inject units-digit ball bias
      (optionally switching target digit at `drift_switch_day`).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_days, freq="D")

    probs_a = _build_tail_biased_probs(bias_tail_digit, tail_boost)
    probs_b = _build_tail_biased_probs(switch_tail_digit, tail_boost)
    uniform_100 = np.full(100, 0.01, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for idx, d in enumerate(dates):
        wd = d.weekday()
        st = WEEKDAY_TO_STATION[wd]
        ds = d.strftime("%Y-%m-%d")
        rec: dict[str, Any] = {
            "draw_date": ds,
            "weekday": wd,
            "station": st,
            "regime_id": "pneumatic_2017plus",
            "ma_db_count": 6,
        }
        use_bias = bias_station is not None and (bias_station == "all" or st == bias_station)
        active_probs = (probs_b if (drift_switch_day is not None and idx >= drift_switch_day) else probs_a) if use_bias else uniform_100

        # Upper 23 prizes
        for c in PRIZE_COLS:
            if c in G7_COLS:
                continue
            L = PRIZE_LENGTHS[c]
            last2 = int(rng.choice(100, p=active_probs))
            prefix_len = L - 2
            prefix = str(int(rng.integers(0, 10**prefix_len))).zfill(prefix_len) if prefix_len > 0 else ""
            rec[c] = f"{prefix}{last2:02d}"

        # G7: 4 distinct 2-digit numbers drawn WITHOUT replacement
        g7_vals = rng.choice(100, size=4, replace=False, p=active_probs)
        for col, val in zip(G7_COLS, g7_vals):
            rec[col] = f"{int(val):02d}"

        rec["gdb_last2"] = rec["gdb"][-2:]
        rec["loto_27"] = ",".join(rec[c][-2:] for c in PRIZE_COLS)
        rows.append(rec)
    return pd.DataFrame(rows)


def run_null_and_bias_audit(
    n_null_runs: int = 5,
    n_days: int = 1200,
    experts_cfg: dict[str, Any] | None = None,
    eta: float = 10.0,
    alpha_share: float = 0.005,
    meta_mode: str = "eg",
    candidates: list[str] | None = None,
) -> dict[str, Any]:
    """Run Pha 4 v3: NULL runs + persistent bias + subtle single-station cage bias + mid-stream drift switch."""
    eval_start = "2022-01-01"
    eval_end = (pd.Timestamp("2020-01-01") + pd.Timedelta(days=n_days - 1)).strftime("%Y-%m-%d")

    null_results: list[dict[str, Any]] = []
    for run_id in range(n_null_runs):
        draws = generate_synthetic_draws(n_days=n_days, seed=100 + run_id, bias_station=None)
        events = build_events_table(draws)
        X, y_loto, _, _, meta = build_feature_panel(draws, events)
        experts = build_default_experts(
            target="loto27",
            experts_cfg=experts_cfg,
            rolling_window_days=365,
            retrain_every_days=60,
            candidates=candidates,
        )
        res = run_walk_forward(
            X,
            y_loto,
            meta,
            eval_start,
            eval_end,
            target="loto27",
            experts=experts,
            eta=eta,
            alpha_share=alpha_share,
            meta_mode=meta_mode,
            use_calibration=False,
        )
        null_results.append(
            {
                "run_id": run_id,
                "logloss_delta_vs_e0": res["logloss_delta_vs_e0"],
                "paired_pvalue": res["paired_logloss_pvalue"],
                "perm_pvalue": res["permutation_logloss_pvalue"],
                "hit_at_10": res["hit_at_10"],
                "final_w0": res["final_weights"]["e0_uniform"],
            }
        )

    # Scenario A: Persistent physical units-digit cage bias (tail digit 7 boosted +5% mass across draws)
    draws_bias = generate_synthetic_draws(
        n_days=n_days,
        seed=999,
        bias_station="all",
        bias_tail_digit=7,
        tail_boost=0.05,
    )
    events_bias = build_events_table(draws_bias)
    Xb, yb, _, _, metab = build_feature_panel(draws_bias, events_bias)
    experts_b = build_default_experts(
        target="loto27",
        experts_cfg=experts_cfg,
        rolling_window_days=365,
        retrain_every_days=60,
        candidates=candidates,
    )
    res_bias = run_walk_forward(
        Xb,
        yb,
        metab,
        eval_start,
        eval_end,
        target="loto27",
        experts=experts_b,
        eta=eta,
        alpha_share=alpha_share,
        meta_mode=meta_mode,
        use_calibration=False,
    )

    # Scenario B: Subtle single-station physical cage bias (ONLY Quang Ninh 1/7 days, tail digit 7 boosted +4%)
    draws_st = generate_synthetic_draws(
        n_days=n_days,
        seed=777,
        bias_station="quang_ninh",
        bias_tail_digit=7,
        tail_boost=0.04,
    )
    events_st = build_events_table(draws_st)
    Xs, ys, _, _, metas = build_feature_panel(draws_st, events_st)
    experts_s = build_default_experts(
        target="loto27",
        experts_cfg=experts_cfg,
        rolling_window_days=365,
        retrain_every_days=60,
        candidates=candidates,
    )
    res_st = run_walk_forward(
        Xs,
        ys,
        metas,
        eval_start,
        eval_end,
        target="loto27",
        experts=experts_s,
        eta=eta,
        alpha_share=alpha_share,
        meta_mode=meta_mode,
        use_calibration=False,
    )

    # Scenario C: Mid-stream Drift Switch (tail digit 7 -> tail digit 3 at day 850)
    draws_drift = generate_synthetic_draws(
        n_days=n_days,
        seed=2026,
        bias_station="all",
        bias_tail_digit=7,
        tail_boost=0.06,
        drift_switch_day=850,
        switch_tail_digit=3,
    )
    events_drift = build_events_table(draws_drift)
    Xd, yd, _, _, metad = build_feature_panel(draws_drift, events_drift)
    experts_d = build_default_experts(
        target="loto27",
        experts_cfg=experts_cfg,
        rolling_window_days=365,
        retrain_every_days=45,
        candidates=candidates,
    )
    res_drift = run_walk_forward(
        Xd,
        yd,
        metad,
        eval_start,
        eval_end,
        target="loto27",
        experts=experts_d,
        eta=eta,
        alpha_share=alpha_share,
        meta_mode=meta_mode,
        use_calibration=False,
    )

    drift_df = res_drift["daily_df"]
    tail_drift = drift_df.iloc[-150:]
    drift_recovered = float(tail_drift["loss_ens"].mean()) < float(tail_drift["loss_e0_uniform"].mean())

    st_df = res_st["daily_df"]
    qn_df = st_df[st_df["station"] == "quang_ninh"]
    station_bias_detected = float(qn_df["loss_ens"].mean()) < float(qn_df["loss_e0_uniform"].mean())

    false_positives = sum(
        1 for r in null_results if r["logloss_delta_vs_e0"] < 0 and r["perm_pvalue"] < 0.05
    )
    bias_detected = res_bias["logloss_delta_vs_e0"] < 0 and res_bias["permutation_logloss_pvalue"] < 0.05

    return {
        "null_runs": null_results,
        "null_false_positives": false_positives,
        "null_mean_excess_logloss": float(np.mean([r["logloss_delta_vs_e0"] for r in null_results])),
        "bias_injection_persistent": {
            "logloss_delta_vs_e0": res_bias["logloss_delta_vs_e0"],
            "paired_pvalue": res_bias["paired_logloss_pvalue"],
            "perm_pvalue": res_bias["permutation_logloss_pvalue"],
            "hit_at_10": res_bias["hit_at_10"],
            "lift_at_10": res_bias["lift_at_10"],
            "final_weights": res_bias["final_weights"],
            "detected_significant": bias_detected,
        },
        "bias_injection_single_station": {
            "overall_delta_vs_e0": res_st["logloss_delta_vs_e0"],
            "quang_ninh_ens_logloss": float(qn_df["loss_ens"].mean()),
            "quang_ninh_e0_logloss": float(qn_df["loss_e0_uniform"].mean()),
            "quang_ninh_hit_at_10": float(qn_df["hit_at_10"].mean()),
            "final_weights": res_st["final_weights"],
            "detected_on_target_station": station_bias_detected,
        },
        "bias_injection_drift_switch": {
            "overall_delta_vs_e0": res_drift["logloss_delta_vs_e0"],
            "post_switch_last150_ens_logloss": float(tail_drift["loss_ens"].mean()),
            "post_switch_last150_e0_logloss": float(tail_drift["loss_e0_uniform"].mean()),
            "final_weights": res_drift["final_weights"],
            "adapted_post_switch": drift_recovered,
        },
        "audit_pass": bool(false_positives == 0 and bias_detected and station_bias_detected and drift_recovered),
    }
