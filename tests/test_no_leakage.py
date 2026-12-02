"""Automated zero-leakage tests verifying features at day t are invariant to changes at >= t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.pair_bridge_scan import build_extended_bridge_features
from src.data.events import build_events_table
from src.data.schema import PRIZE_COLS, PRIZE_LENGTHS
from src.features.builder import build_feature_panel


def _make_synthetic_draws(n_days: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    rows = []
    for d in dates:
        rec = {
            "draw_date": d.strftime("%Y-%m-%d"),
            "weekday": d.weekday(),
            "station": "ha_noi",
            "regime_id": "pneumatic_2017plus",
            "ma_db_count": 6,
        }
        for c in PRIZE_COLS:
            L = PRIZE_LENGTHS[c]
            rec[c] = str(int(rng.integers(0, 10**L))).zfill(L)
        rec["gdb_last2"] = rec["gdb"][-2:]
        rows.append(rec)
    return pd.DataFrame(rows)


def test_strict_causal_feature_invariance() -> None:
    draws = _make_synthetic_draws(n_days=80, seed=123)
    events = build_events_table(draws)
    X1, _, _, feat_names, _ = build_feature_panel(draws, events)

    # Perturb ALL outcomes from cutoff_idx onward
    cutoff_idx = 50
    rng = np.random.default_rng(999)
    draws_perturbed = draws.copy()
    for i in range(cutoff_idx, len(draws_perturbed)):
        for c in PRIZE_COLS:
            L = PRIZE_LENGTHS[c]
            draws_perturbed.loc[i, c] = str(int(rng.integers(0, 10**L))).zfill(L)
        draws_perturbed.loc[i, "gdb_last2"] = draws_perturbed.loc[i, "gdb"][-2:]

    events_perturbed = build_events_table(draws_perturbed)
    X2, _, _, _, _ = build_feature_panel(draws_perturbed, events_perturbed)

    # Features up to and including cutoff_idx MUST be bit-for-bit identical
    np.testing.assert_array_equal(
        X1[: cutoff_idx + 1],
        X2[: cutoff_idx + 1],
        err_msg=f"Future leakage detected in features: {feat_names}",
    )

    # Also verify A2 extended bridge / tổng / chạm / bóng features have zero future leakage
    Xb1, br_names = build_extended_bridge_features(draws)
    Xb2, _ = build_extended_bridge_features(draws_perturbed)
    np.testing.assert_array_equal(
        Xb1[: cutoff_idx + 1],
        Xb2[: cutoff_idx + 1],
        err_msg=f"Future leakage detected in extended bridge features: {br_names}",
    )
