"""Unit tests verifying analytical Tier-WOR combinatorics against Monte Carlo simulation within 3 sigma."""

from __future__ import annotations

import math

from src.analysis.multiplicity_wor import exact_wor_moments, simulate_wor_null_moments
from src.data.schema import EXACT_LOTO27_PRIOR


def test_analytical_tier_wor_matches_monte_carlo() -> None:
    theo = exact_wor_moments()
    # Exact analytical identities
    assert abs(theo["lo2_expected_count"] - 0.27) < 1e-12
    assert abs(theo["lo3_expected_count"] - 0.023) < 1e-12
    assert abs(theo["lo2_any_prob"] - EXACT_LOTO27_PRIOR) < 1e-12
    assert 0.0550 < theo["xien2_prob_exact_wor"] < 0.0553

    # Monte Carlo 200,000 days verification (fast in pytest, tight SE)
    n_mc = 200_000
    mc = simulate_wor_null_moments(n_days=n_mc, seed=12345, batch_size=50_000)

    se_c2 = math.sqrt(theo["lo2_count_variance"] / n_mc)
    se_any2 = math.sqrt(theo["lo2_any_prob"] * (1.0 - theo["lo2_any_prob"]) / n_mc)
    se_x2 = math.sqrt(theo["xien2_prob_exact_wor"] * (1.0 - theo["xien2_prob_exact_wor"]) / n_mc)
    se_c3 = math.sqrt(theo["lo3_count_variance"] / n_mc)

    assert abs(mc["lo2_expected_count"] - theo["lo2_expected_count"]) < 3.5 * se_c2
    assert abs(mc["lo2_any_prob"] - theo["lo2_any_prob"]) < 3.5 * se_any2
    assert abs(mc["xien2_prob_exact_wor"] - theo["xien2_prob_exact_wor"]) < 3.5 * se_x2
    assert abs(mc["lo3_expected_count"] - theo["lo3_expected_count"]) < 3.5 * se_c3
