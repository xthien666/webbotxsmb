"""Conservative EV calculation and Fractional Kelly stake sizing with hard daily risk & drawdown caps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.analysis.multiplicity_wor import EXACT_LO2_COUNT_VAR


@dataclass(frozen=True)
class PayoutSpec:
    target: str
    cost: float
    payout_per_hit: float
    kind: str  # "binary" or "count"
    label: str = ""

    @property
    def break_even_rate(self) -> float:
        return self.cost / self.payout_per_hit

    def baseline_ev_fraction(self, prior_prob: float) -> float:
        """Expected net return per 1 unit staked at exact uniform baseline."""
        return (prior_prob * self.payout_per_hit - self.cost) / self.cost


def load_payout_tables(payouts_path: Path) -> tuple[dict[str, dict[str, PayoutSpec]], dict[str, PayoutSpec]]:
    """Load primary payout tables (`traditional`, `near_fair`) and `sensitivity_only` variants."""
    raw = yaml.safe_load(payouts_path.read_text(encoding="utf-8"))
    primary: dict[str, dict[str, PayoutSpec]] = {}
    for table_name, specs in raw["tables"].items():
        primary[table_name] = {}
        for tname, cfg in specs.items():
            if not isinstance(cfg, dict):
                continue
            if cfg.get("cost") is None or cfg.get("payout_per_hit") is None:
                continue
            primary[table_name][tname] = PayoutSpec(
                target=tname,
                cost=float(cfg["cost"]),
                payout_per_hit=float(cfg["payout_per_hit"]),
                kind=str(cfg["kind"]),
                label=f"{table_name}:{tname}",
            )

    sensitivity: dict[str, PayoutSpec] = {}
    for vname, cfg in raw.get("sensitivity_only", {}).get("variants", {}).items():
        sensitivity[vname] = PayoutSpec(
            target=str(cfg["target"]),
            cost=float(cfg["cost"]),
            payout_per_hit=float(cfg["payout_per_hit"]),
            kind=str(cfg["kind"]),
            label=vname,
        )
    return primary, sensitivity


def conservative_rate_lcb(
    p_hat: np.ndarray,
    prior_prob: float,
    shrink_factor: float = 0.50,
) -> np.ndarray:
    """
    Conservative lower confidence bound by shrinking estimated excess above exact Tier-WOR baseline
    toward `prior_prob`. Guarantees that when p_hat == prior_prob, p_lcb == prior_prob exactly.
    """
    p = np.asarray(p_hat, dtype=np.float64)
    excess = p - float(prior_prob)
    return float(prior_prob) + float(shrink_factor) * excess


def expected_ev_fraction(p_est: np.ndarray, spec: PayoutSpec) -> np.ndarray:
    """Expected net return per 1 unit of capital staked: (p_est * payout - cost) / cost."""
    return (np.asarray(p_est, dtype=np.float64) * spec.payout_per_hit - spec.cost) / spec.cost


def size_kelly_day(
    p_hat: np.ndarray,
    prior_prob: float,
    spec: PayoutSpec,
    bankroll: float,
    kelly_fraction: float = 0.20,
    max_daily_risk: float = 0.02,
    max_single_bet: float = 0.01,
    max_bets_per_day: int = 10,
    shrink_factor: float = 0.50,
    min_ev_edge: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute causal daily bet indices and stake sizes in bankroll units using Fractional Kelly.
    Strictly enters ONLY when conservative EV_LCB > min_ev_edge, with hard single-bet and daily risk caps.
    Never uses Martingale or loss-chasing.
    """
    if bankroll <= 0.0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)

    p_lcb = conservative_rate_lcb(p_hat, prior_prob=prior_prob, shrink_factor=shrink_factor)
    ev_frac = expected_ev_fraction(p_lcb, spec)
    pos_idx = np.where(ev_frac > min_ev_edge)[0]
    if len(pos_idx) == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)

    # Sort descending by conservative EV edge and take at most max_bets_per_day
    order = pos_idx[np.argsort(ev_frac[pos_idx])[::-1][:max_bets_per_day]]
    p_sel = p_lcb[order]
    ev_sel = ev_frac[order]

    if spec.kind == "binary":
        # Exact binary Kelly: f* = (p * payout - cost) / (payout - cost) = ev_frac / b
        b = (spec.payout_per_hit - spec.cost) / spec.cost
        f_star = np.clip(ev_sel / max(b, 1e-6), 0.0, 1.0)
    else:
        # Variance-adjusted Kelly for count target (lo2_nhay): f* = E[R] / Var(R)
        # Return R = (C * payout - cost) / cost -> Var(R) = (payout / cost)^2 * Var(C)
        var_c = EXACT_LO2_COUNT_VAR * np.maximum(1.0, p_sel / max(prior_prob, 1e-6))
        var_r = ((spec.payout_per_hit / spec.cost) ** 2) * var_c
        f_star = np.clip(ev_sel / np.maximum(var_r, 1e-6), 0.0, 1.0)

    fracs = np.minimum(kelly_fraction * f_star, max_single_bet)
    total_frac = float(fracs.sum())
    if total_frac > max_daily_risk and total_frac > 0.0:
        fracs = fracs * (max_daily_risk / total_frac)

    stakes = fracs * bankroll
    keep = stakes > 1e-12
    return order[keep].astype(np.int32), stakes[keep].astype(np.float64)


def size_fixed_topk_day(
    p_hat: np.ndarray,
    bankroll: float,
    top_k: int = 5,
    daily_risk_fraction: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fixed-fraction Top-K diagnostic sizing (equal stake split across top-K ranked numbers).
    Used strictly as a transparent ranking ROI diagnostic alongside EV-gated Fractional Kelly.
    """
    if bankroll <= 0.0 or top_k <= 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
    k = min(int(top_k), len(p_hat))
    idx = np.argsort(p_hat)[::-1][:k].astype(np.int32)
    per_bet = (daily_risk_fraction * bankroll) / k
    stakes = np.full(k, per_bet, dtype=np.float64)
    return idx, stakes
