"""Unit tests for E0-E3 experts and Fixed-Share Hedge."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import EXACT_LOTO27_PRIOR, NAIVE_IID_LOTO27_PRIOR, slot_prob_to_loto27_wor
from src.evaluation.metrics import permutation_logloss_pvalue
from src.experts.e0_uniform import E0UniformExpert
from src.experts.e1_bayesian import E1BayesianExpert, _james_stein_shrink
from src.experts.e3_factorized import E3FactorizedDigitExpert
from src.experts.e4_transition import E4TransitionExpert
from src.experts.e6_ridge_logistic import E6RidgeLogisticExpert
from src.experts.e7_cage_bayes import E7FullCageBayesExpert
from src.meta.calibration import CausalPlattCalibrator, expected_calibration_error
from src.meta.fixed_share import FixedShareHedge
from src.meta.selective import evaluate_coverage_curve, fit_selective_thresholds


def test_fixed_share_hedge_recovers_after_regime_shift() -> None:
    hedge = FixedShareHedge(["e0_uniform", "e1_bayesian"], eta=0.5, alpha_share=0.05)

    # Phase 1: e0 is right, e1 is noisy/wrong
    y_true = np.zeros(100, dtype=np.float64)
    y_true[:24] = 1.0
    p0 = np.full(100, 0.24)
    p1_bad = np.full(100, 0.70)
    for _ in range(40):
        hedge.update(np.vstack([p0, p1_bad]), y_true)
    assert hedge.weights[0] > 0.85
    assert hedge.weights[1] >= 0.025  # never locked at 0

    # Phase 2: e1 becomes accurate, e0 is worse; Fixed-Share must recover e1 weight
    p1_good = np.where(y_true == 1.0, 0.85, 0.05)
    for _ in range(40):
        hedge.update(np.vstack([p0, p1_good]), y_true)
    assert hedge.weights[1] > hedge.weights[0]


def test_experts_output_valid_probabilities() -> None:
    meta = pd.DataFrame({"draw_date": ["2022-01-01", "2022-01-02"], "station": ["ha_noi", "quang_ninh"]})
    y = np.zeros((2, 100), dtype=np.float32)
    y[0, [1, 12, 39]] = 1.0
    y[1, [5, 19, 88]] = 1.0
    X = np.zeros((2, 100, 4), dtype=np.float32)

    for exp in [
        E0UniformExpert("loto27"),
        E1BayesianExpert("loto27"),
        E3FactorizedDigitExpert("loto27"),
        E4TransitionExpert("loto27"),
        E6RidgeLogisticExpert("loto27"),
        E7FullCageBayesExpert("loto27"),
    ]:
        exp.warmup(X, y, meta, 1)
        p = exp.predict_day(X[1], meta.iloc[1], 1)
        assert p.shape == (100,)
        assert np.all((p > 0.0) & (p < 1.0))

    # Verify exact XSMB Tier-WOR combinatorics & James-Stein shrinkage
    assert EXACT_LOTO27_PRIOR > NAIVE_IID_LOTO27_PRIOR
    assert np.isclose(slot_prob_to_loto27_wor(np.full(100, 0.01)).mean(), EXACT_LOTO27_PRIOR, atol=1e-6)
    # Under zero excess variance, James-Stein collapses cleanly to prior
    js_clean = _james_stein_shrink(np.full(10, 100.0), 1000.0, 0.10)
    assert np.allclose(js_clean, 0.10)
    # Under strong physical bias (digit 7 at 20% vs 10%), James-Stein captures it
    biased_hits = np.array([90.0] * 7 + [200.0] + [85.0, 85.0])
    js_bias = _james_stein_shrink(biased_hits, 1000.0, 0.10)
    assert js_bias[7] > 0.16

    # Verify Exponentiated Gradient mode updates cleanly without lock-in
    eg = FixedShareHedge(["e0_uniform", "e1_bayesian"], eta=1.0, alpha_share=0.05, mode="eg")
    y_bin = np.zeros(100, dtype=np.float64)
    y_bin[:24] = 1.0
    for _ in range(30):
        eg.update(np.vstack([np.full(100, 0.24), np.where(y_bin == 1.0, 0.80, 0.08)]), y_bin)
    assert eg.weights[1] > eg.weights[0]
    assert np.isclose(eg.weights.sum(), 1.0)


def test_causal_calibrator_and_selective_thresholds() -> None:
    rng = np.random.default_rng(11)
    cal = CausalPlattCalibrator(window_days=60, min_days=20, refit_every=10)
    for _ in range(30):
        p_raw = np.clip(rng.uniform(0.15, 0.35, size=100), 1e-4, 1 - 1e-4)
        y = (rng.uniform(0, 1, size=100) < p_raw).astype(np.float64)
        p_cal = cal.transform(p_raw)
        assert p_cal.shape == (100,)
        assert np.all((p_cal > 0.0) & (p_cal < 1.0))
        cal.update(p_raw, y)

    ece = expected_calibration_error(np.full(100, 0.24), np.array([1.0] * 24 + [0.0] * 76))
    assert ece < 1e-6

    df = pd.DataFrame(
        {
            "w_e0_uniform": np.linspace(0.2, 0.6, 50),
            "confidence": np.linspace(0.0, 0.01, 50),
            "loss_ens": np.full(50, 0.548),
            "loss_e0_uniform": np.full(50, 0.549),
            "hit_at_5": np.full(50, 0.25),
            "hit_at_10": np.full(50, 0.24),
        }
    )
    thr = fit_selective_thresholds(df, coverages=(1.0, 0.5, 0.2), max_w0_weight=0.65)
    curve = evaluate_coverage_curve(df, preregistered_thresholds=thr, max_w0_weight=0.65)
    assert curve[0]["mode"] == "causal_fixed_threshold"
    assert curve[1]["actual_days"] == 25
    assert permutation_logloss_pvalue(np.full(50, 0.50), np.full(50, 0.55), n_permutations=200) < 0.05
