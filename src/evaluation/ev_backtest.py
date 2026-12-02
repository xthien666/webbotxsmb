"""EV & Fractional Kelly backtest engine with day-level permutation p-value, trimmed ROI & statistical power."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm

from src.analysis.multiplicity_wor import EXACT_LO2_COUNT_VAR
from src.strategy.ev_kelly import PayoutSpec, size_fixed_topk_day, size_kelly_day


def compute_min_detectable_lift(
    prior_prob: float,
    kind: str,
    n_days: int,
    bets_per_day: float,
    alpha: float = 0.01,
    power: float = 0.80,
) -> dict[str, float]:
    """
    Compute approximate minimum detectable lift over `prior_prob` (one-sided alpha, power)
    given `n_days` evaluation days and average `bets_per_day`.
    """
    total_bets = max(1.0, float(n_days) * max(1.0, float(bets_per_day)))
    z_a = float(norm.isf(alpha))
    z_b = float(norm.isf(1.0 - power))
    unit_var = EXACT_LO2_COUNT_VAR if kind == "count" else prior_prob * (1.0 - prior_prob)
    se = math.sqrt(unit_var / total_bets)
    min_delta = (z_a + z_b) * se
    min_lift = (prior_prob + min_delta) / max(prior_prob, 1e-12)
    return {
        "total_bets_ref": total_bets,
        "min_detectable_abs_edge": min_delta,
        "min_detectable_lift": min_lift,
    }


def run_ev_backtest(
    p_mat: np.ndarray,
    y_mat: np.ndarray,
    draw_dates: list[str],
    prior_prob: float,
    spec: PayoutSpec,
    mode: str = "ev_kelly",
    kelly_fraction: float = 0.20,
    max_daily_risk: float = 0.02,
    max_single_bet: float = 0.01,
    max_bets_per_day: int = 10,
    shrink_factor: float = 0.50,
    top_k: int = 5,
    stop_loss_drawdown: float = 0.30,
    n_permutations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Run strictly causal EV backtest over T evaluation days.
    For each day t:
      - Selects bets using ONLY p_mat[t] (already strictly causal) and current bankroll.
      - Computes realized net profit = stake * (y[t, idx] * payout / cost - 1).
      - Enforces hard stop-loss if drawdown >= stop_loss_drawdown.
    Also runs day-level permutation test (shuffling outcome days relative to selected bet slots)
    and computes trimmed ROI after dropping the top 1% largest winning individual bets.
    """
    t_days, n_classes = p_mat.shape
    bankroll = 1.0
    peak_bankroll = 1.0
    max_dd = 0.0
    stopped = False

    bet_days_idx: list[int] = []
    bet_item_indices: list[np.ndarray] = []
    bet_stakes_list: list[np.ndarray] = []
    indiv_stakes: list[float] = []
    indiv_profits: list[float] = []
    daily_staked = np.zeros(t_days, dtype=np.float64)
    daily_profit = np.zeros(t_days, dtype=np.float64)
    equity_curve = np.ones(t_days + 1, dtype=np.float64)

    mult = spec.payout_per_hit / spec.cost
    total_hits = 0.0

    for t in range(t_days):
        if not stopped:
            if mode == "ev_kelly":
                idx, stakes = size_kelly_day(
                    p_mat[t],
                    prior_prob=prior_prob,
                    spec=spec,
                    bankroll=bankroll,
                    kelly_fraction=kelly_fraction,
                    max_daily_risk=max_daily_risk,
                    max_single_bet=max_single_bet,
                    max_bets_per_day=max_bets_per_day,
                    shrink_factor=shrink_factor,
                )
            elif mode == "fixed_topk":
                idx, stakes = size_fixed_topk_day(
                    p_mat[t],
                    bankroll=bankroll,
                    top_k=top_k,
                    daily_risk_fraction=min(max_daily_risk, 0.01),
                )
            else:
                raise ValueError(f"Unsupported backtest mode: {mode}")

            if len(idx) > 0:
                y_sel = y_mat[t, idx].astype(np.float64)
                profits = stakes * (y_sel * mult - 1.0)
                st_sum = float(stakes.sum())
                pr_sum = float(profits.sum())
                daily_staked[t] = st_sum
                daily_profit[t] = pr_sum
                bankroll = max(0.0, bankroll + pr_sum)
                total_hits += float(y_sel.sum())

                bet_days_idx.append(t)
                bet_item_indices.append(idx)
                bet_stakes_list.append(stakes)
                indiv_stakes.extend(stakes.tolist())
                indiv_profits.extend(profits.tolist())

                if bankroll > peak_bankroll:
                    peak_bankroll = bankroll
                dd = (peak_bankroll - bankroll) / max(peak_bankroll, 1e-12)
                if dd > max_dd:
                    max_dd = dd
                if dd >= stop_loss_drawdown:
                    stopped = True

        equity_curve[t + 1] = bankroll

    n_bets = len(indiv_stakes)
    n_bet_days = len(bet_days_idx)
    total_staked = float(daily_staked.sum())
    total_profit = float(daily_profit.sum())
    net_roi = (total_profit / total_staked) if total_staked > 0.0 else 0.0
    avg_hits_per_bet = (total_hits / n_bets) if n_bets > 0 else 0.0
    obs_lift = (avg_hits_per_bet / prior_prob) if (n_bets > 0 and prior_prob > 0.0) else 0.0

    # Trimmed ROI: remove top 1% (at least 1) largest winning bets to detect single-jackpot luck
    if n_bets > 1 and total_staked > 0.0:
        prof_arr = np.asarray(indiv_profits, dtype=np.float64)
        st_arr = np.asarray(indiv_stakes, dtype=np.float64)
        pos_count = int((prof_arr > 0.0).sum())
        n_drop = max(1, int(math.ceil(0.01 * max(1, pos_count)))) if pos_count > 0 else 0
        if n_drop > 0 and n_drop < n_bets:
            order_p = np.argsort(prof_arr)  # ascending
            keep_idx = order_p[: n_bets - n_drop]
            rem_staked = float(st_arr[keep_idx].sum())
            roi_drop_top1pct = float(prof_arr[keep_idx].sum() / rem_staked) if rem_staked > 0.0 else 0.0
        else:
            roi_drop_top1pct = net_roi
    else:
        roi_drop_top1pct = 0.0

    # Joint class-label + day-level permutation test (2,000 replicates):
    # Tests H0: fair exchangeable outcomes (no persistent class bias AND no temporal predictability)
    # AND conservative H0: true Net ROI <= 0 using the permutation standard error.
    if n_bets == 0 or total_staked <= 0.0 or net_roi <= 0.0:
        perm_p = 1.0
    else:
        rng = np.random.default_rng(seed)
        norm_stakes = [s / total_staked for s in bet_stakes_list]
        exceed_null = 0
        perm_rois = np.empty(n_permutations, dtype=np.float64)
        for b_i in range(n_permutations):
            perm_days = rng.integers(0, t_days, size=n_bet_days)
            perm_cls = rng.permutation(n_classes)
            roi_b = 0.0
            for k_d, d_rand in enumerate(perm_days):
                mapped_idx = perm_cls[bet_item_indices[k_d]]
                y_r = y_mat[d_rand, mapped_idx]
                roi_b += float(np.dot(norm_stakes[k_d], y_r * mult - 1.0))
            perm_rois[b_i] = roi_b
            if roi_b >= net_roi:
                exceed_null += 1
        p_vs_null = (exceed_null + 1.0) / (n_permutations + 1.0)
        # Also test strictly H0: true ROI <= 0 using null standard error centered at 0.0
        null_std = float(np.std(perm_rois, ddof=1))
        if null_std > 1e-12:
            p_gt_zero = float(norm.sf(net_roi / null_std))
            perm_p = float(max(p_vs_null, p_gt_zero))
        else:
            perm_p = float(p_vs_null)

    avg_bets_per_day = float(n_bets / max(1, t_days))
    power_info = compute_min_detectable_lift(
        prior_prob=prior_prob,
        kind=spec.kind,
        n_days=t_days,
        bets_per_day=max(1.0, avg_bets_per_day if n_bets > 0 else float(top_k)),
        alpha=0.01,
        power=0.80,
    )

    return {
        "target": spec.target,
        "payout_label": spec.label,
        "mode": mode,
        "eval_start": draw_dates[0] if draw_dates else "",
        "eval_end": draw_dates[-1] if draw_dates else "",
        "eval_days": int(t_days),
        "n_bet_days": int(n_bet_days),
        "n_bets": int(n_bets),
        "total_staked": round(total_staked, 6),
        "total_profit": round(total_profit, 6),
        "net_roi": float(net_roi),
        "roi_drop_top1pct": float(roi_drop_top1pct),
        "baseline_ev_fraction": float(spec.baseline_ev_fraction(prior_prob)),
        "avg_hits_per_bet": float(avg_hits_per_bet),
        "observed_lift": float(obs_lift),
        "break_even_lift": float(spec.break_even_rate / max(prior_prob, 1e-12)),
        "permutation_p": float(perm_p),
        "max_drawdown": float(max_dd),
        "final_bankroll": float(bankroll),
        "stop_loss_triggered": bool(stopped),
        "power_alpha01_power80": power_info,
    }
