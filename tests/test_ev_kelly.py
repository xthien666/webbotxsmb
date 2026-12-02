"""Unit tests for EV math, baseline abstinence, and Fractional Kelly daily risk caps."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.analysis.multiplicity_wor import EXACT_LO2_COUNT_MEAN, EXACT_XIEN2_PRIOR
from src.strategy.ev_kelly import load_payout_tables, size_kelly_day


def test_baseline_ev_values_and_no_bet_at_prior() -> None:
    root = Path(__file__).resolve().parents[1]
    primary, sensitivity = load_payout_tables(root / "configs" / "payouts.yaml")

    # Near-fair baseline EV checks: Lô 27->99 = -1.0%, Đề 1->99 = -1.0%, 3 càng 1->972 = -2.8%
    assert abs(primary["near_fair"]["lo2_nhay"].baseline_ev_fraction(EXACT_LO2_COUNT_MEAN) - (-0.01)) < 1e-6
    assert abs(primary["near_fair"]["de2"].baseline_ev_fraction(0.01) - (-0.01)) < 1e-6
    assert abs(primary["near_fair"]["de3"].baseline_ev_fraction(0.001) - (-0.028)) < 1e-6

    # Sensitivity-only variants loaded cleanly
    assert "de2_trad_phe_075" in sensitivity
    assert abs(sensitivity["de2_trad_phe_075"].baseline_ev_fraction(0.01) - (0.70 / 0.75 - 1.0)) < 1e-6

    # When p_hat == prior_prob, Kelly MUST place 0 bets on every target/table
    for tname in ("traditional", "near_fair"):
        for target, prior, k in [
            ("lo2_nhay", EXACT_LO2_COUNT_MEAN, 100),
            ("de2", 0.01, 100),
            ("de3", 0.001, 1000),
            ("xien2", EXACT_XIEN2_PRIOR, 4950),
        ]:
            idx, stakes = size_kelly_day(
                np.full(k, prior),
                prior_prob=prior,
                spec=primary[tname][target],
                bankroll=1.0,
            )
            assert len(idx) == 0 and len(stakes) == 0


def test_kelly_respects_daily_and_single_bet_caps() -> None:
    root = Path(__file__).resolve().parents[1]
    primary, _ = load_payout_tables(root / "configs" / "payouts.yaml")
    spec = primary["near_fair"]["lo2_nhay"]

    # Inject huge positive edge across 20 numbers
    p_hat = np.full(100, EXACT_LO2_COUNT_MEAN, dtype=np.float64)
    p_hat[:20] = 0.60
    idx, stakes = size_kelly_day(
        p_hat,
        prior_prob=EXACT_LO2_COUNT_MEAN,
        spec=spec,
        bankroll=1000.0,
        kelly_fraction=0.25,
        max_daily_risk=0.02,
        max_single_bet=0.01,
        max_bets_per_day=10,
        shrink_factor=0.50,
    )
    assert len(idx) == 10
    assert float(stakes.max()) <= 1000.0 * 0.01 + 1e-9
    assert float(stakes.sum()) <= 1000.0 * 0.02 + 1e-9
