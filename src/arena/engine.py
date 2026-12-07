"""Arena Engine: Historical 365-day causal replay, 17:00 SHA-256 Commit Lock, 18:35 Settlement & v3 Referee."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from src.analysis.multiplicity_wor import EXACT_LO2_COUNT_MEAN
from src.analysis.pair_bridge_scan import build_extended_bridge_features
from src.arena.agents import (
    AGENT_CATALOG,
    ARENA_DE2_UNIT_CB,
    ARENA_DE2_WIN_PER_UNIT_CB,
    ARENA_DE3_UNIT_CB,
    ARENA_DE3_WIN_PER_UNIT_CB,
    ARENA_DE_DAN_UNIT_CB,
    ARENA_DE_DAN_WIN_PER_UNIT_CB,
    ARENA_LO2_POINT_CB,
    ARENA_LO2_WIN_PER_POINT_CB,
    ARENA_XIEN2_WIN_PER_UNIT_CB,
    ARENA_XIEN3_WIN_PER_UNIT_CB,
    ARENA_XIEN_UNIT_CB,
    ArenaBotCouncil,
    _is_big_win_day,
    advance_runtime_state_on_settle,
    compute_de2_stake,
    compute_de3_stake,
    compute_de_dan_stake,
    compute_xien_stake,
    synthesize_consensus_board,
    synthesize_predicted_27_board,
)
from src.arena.commit_reveal import build_commitment_payload, generate_nonce, verify_commitment
from src.arena.db import (
    connect_db,
    ensure_schema,
    fetch_daily_events,
    fetch_leaderboard,
    get_db_path,
    init_db,
    load_bot_runtime_states,
    save_bot_runtime_states,
)
from src.arena.events_detector import (
    DetectedEvent,
    detect_indata_events_for_day,
    fetch_external_daily_events,
    find_causal_bridge_streaks,
)
from src.arena.llm_service import GeminiRouter, generate_daily_commentary_llm
from src.arena.rule_dsl import build_next_day_panel_fast, get_cached_full_panel, invalidate_panel_cache
from src.data.events import build_events_table
from src.data.schema import EXACT_LOTO27_PRIOR, WEEKDAY_TO_STATION, WEEKDAY_VI
from src.evaluation.metrics import hit_at_k, lift_at_k, paired_logloss_pvalue
from src.features.builder import build_feature_panel
from src.meta.fixed_share import FixedShareHedge, binary_log_loss_mean
from src.strategy.ev_kelly import PayoutSpec
from src.targets.definitions import build_targets


ALL_TARGET_KINDS: tuple[str, ...] = ("lo2_nhay", "de2", "de3", "de_dan", "xien")


def _apportion_xien_stakes(total_cb: float, tickets: list[dict[str, Any]]) -> list[float]:
    """Split `total_cb` across Xiên 2/3 tickets as exact integer multiples of 1.000 cb."""
    if not tickets:
        return []
    total_units = max(len(tickets), int(total_cb // ARENA_XIEN_UNIT_CB))
    wts = np.array([max(0.05, float(t.get("weight", 1.0))) for t in tickets], dtype=np.float64)
    wts /= float(wts.sum())
    raw = total_units * wts
    units = np.maximum(1, np.floor(raw).astype(np.int64))
    diff = total_units - int(units.sum())
    if diff > 0:
        order = np.argsort(-(raw - units))
        for pos in order[:diff]:
            units[int(pos)] += 1
    elif diff < 0:
        order = np.argsort(-units)
        for pos in order:
            if diff >= 0:
                break
            if units[int(pos)] > 1:
                units[int(pos)] -= 1
                diff += 1
    return [float(int(u) * ARENA_XIEN_UNIT_CB) for u in units]


def _score_xien_ticket(ticket_str: str, y_any: np.ndarray) -> tuple[int, float]:
    """Return (hit_binary, payout_multiplier) for a Xiên 2 ('AA-BB') or Xiên 3 ('AA-BB-CC') ticket."""
    parts = [p.strip() for p in str(ticket_str).split("-") if p.strip().isdigit()]
    if len(parts) < 2:
        return 0, 0.0
    hit = 1 if all(y_any[int(p)] > 0.5 for p in parts) else 0
    mult = (
        (ARENA_XIEN2_WIN_PER_UNIT_CB / ARENA_XIEN_UNIT_CB)
        if len(parts) == 2
        else (ARENA_XIEN3_WIN_PER_UNIT_CB / ARENA_XIEN_UNIT_CB)
    )
    return hit, mult


def _classify_referee_label(
    agent_id: str,
    status: str,
    cumulative_roi: float,
    paired_p: float,
    delta_ll_30d: float,
    total_bets: int,
    ending_cb: float = 10_000_000.0,
) -> str:
    if status == "DEBT" or ending_cb < 0.0:
        return f"Đang vay âm ({ending_cb:,.0f} cb)"
    if agent_id == "bot_e0_random":
        return "Chuẩn đối chiếu (E0 Tier-WOR)"
    if total_bets == 0:
        return "Chờ phiên đầu tiên"
    if paired_p < 0.05 and delta_ll_30d < 0:
        return f"Có tín hiệu thống kê (p={paired_p:.3f})"
    if cumulative_roi > 0.0:
        return f"Đang ăn may ngắn hạn (p={paired_p:.2f})"
    if delta_ll_30d > 0.0005:
        return "Kém hơn chọn ngẫu nhiên"
    return "Ngang ngẫu nhiên (Không lợi thế)"


def _fetch_loss_streaks(conn: Any, target_kind: str, agent_ids: list[str]) -> dict[str, int]:
    """Compute trailing consecutive loss days strictly for `target_kind` from daily_portfolio."""
    streaks: dict[str, int] = {}
    for aid in agent_ids:
        rows = conn.execute(
            "SELECT daily_pnl_cb FROM daily_portfolio WHERE agent_id = ? AND target_kind = ? ORDER BY draw_date DESC LIMIT 200",
            (aid, target_kind),
        ).fetchall()
        cnt = 0
        for r in rows:
            pnl = float(r["daily_pnl_cb"] or 0.0)
            if pnl < 0.0:
                cnt += 1
            elif pnl > 0.0:
                break
        streaks[aid] = cnt
    return streaks


def _event_vs_normal_pvalue(ev_hits: int, ev_trials: int, norm_hits: int, norm_trials: int) -> float:
    if ev_trials < 5 or norm_trials < 5:
        return 1.0
    table = [
        [ev_hits, max(0, ev_trials - ev_hits)],
        [norm_hits, max(0, norm_trials - norm_hits)],
    ]
    try:
        _, pval = fisher_exact(table, alternative="two-sided")
        return float(pval)
    except Exception:
        return 1.0


def seed_historical_arena(
    root: Path,
    n_days: int = 365,
    initial_cb: float = 10_000_000.0,
    db_path: Path | None = None,
    use_llm_commentary: bool = False,
) -> dict[str, Any]:
    """
    Initialize data/arena.db and run strictly causal Historical Replay across the most recent `n_days`
    draws so the Arena immediately displays authentic Equity Curves, Martingale bankruptcy, Event vs
    Normal hit rates, and v3 Fixed-Share EG referee weights from day 1.
    """
    panel = get_cached_full_panel(root)
    draws: pd.DataFrame = panel["draws"]
    X: np.ndarray = panel["X"]
    feat_idx: dict[str, int] = panel["feat_idx"]
    meta: pd.DataFrame = panel["meta"]
    lo2_count: np.ndarray = panel["lo2_count"]
    lo2_any: np.ndarray = panel["lo2_any"]
    de2_onehot: np.ndarray = panel["de2_onehot"]
    de3_onehot: np.ndarray = panel["de3_onehot"]

    n_total = len(draws)
    start_idx = max(180, n_total - int(n_days))

    target_db = db_path or get_db_path(root)
    conn = init_db(target_db, reset=True)

    # Seed agents table
    for am in AGENT_CATALOG:
        conn.execute(
            """
            INSERT INTO agents (
                agent_id, display_name, category, sizing_rule, event_trigger_code,
                initial_cb, current_cb, peak_cb, max_drawdown, status, bankrupt_date, description, weakness_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.0, 'ACTIVE', NULL, ?, ?)
            """,
            (
                am.agent_id,
                am.display_name,
                am.category,
                am.sizing_rule,
                am.event_trigger_code,
                initial_cb,
                initial_cb,
                initial_cb,
                am.description,
                am.weakness_note,
            ),
        )
    conn.commit()

    agent_ids = [am.agent_id for am in AGENT_CATALOG]
    payout_lo2 = PayoutSpec("lo2_nhay", ARENA_LO2_POINT_CB, ARENA_LO2_WIN_PER_POINT_CB, "count", "arena:lo2_27k_99k")
    mult_lo2 = ARENA_LO2_WIN_PER_POINT_CB / ARENA_LO2_POINT_CB
    mult_de2 = ARENA_DE2_WIN_PER_UNIT_CB / ARENA_DE2_UNIT_CB           # 95.0 (1.000 cb ăn 95.000 cb)
    mult_de3 = ARENA_DE3_WIN_PER_UNIT_CB / ARENA_DE3_UNIT_CB           # 900.0 (1.000 cb ăn 900.000 cb)
    mult_de_dan = ARENA_DE_DAN_WIN_PER_UNIT_CB / ARENA_DE_DAN_UNIT_CB  # 95.0 (1.000 cb ăn 95.000 cb)

    council = ArenaBotCouncil(initial_cb=initial_cb, payout_spec_lo2=payout_lo2, root=root)
    council.warmup(X, lo2_any, lo2_count, de3_onehot, meta, start_idx)

    # Active referee Fixed-Share EG across ALL 19 Bots
    referee = FixedShareHedge(expert_names=agent_ids, eta=10.0, alpha_share=0.005, mode="eg", loss_kind="binary")

    # Per-agent running state across ALL 5 independent wallets (lo2_nhay / de2 / de3 / de_dan / xien)
    bankrolls = {aid: float(initial_cb) for aid in agent_ids}
    peaks = {aid: float(initial_cb) for aid in agent_ids}
    max_dds = {aid: 0.0 for aid in agent_ids}
    statuses = {aid: "ACTIVE" for aid in agent_ids}
    bankrupt_dates: dict[str, str | None] = {aid: None for aid in agent_ids}

    lo2_streaks = {aid: 0 for aid in agent_ids}
    de2_cb = {aid: float(initial_cb) for aid in agent_ids}
    de2_peak = {aid: float(initial_cb) for aid in agent_ids}
    de2_dd = {aid: 0.0 for aid in agent_ids}
    de2_streaks = {aid: 0 for aid in agent_ids}
    de3_cb = {aid: float(initial_cb) for aid in agent_ids}
    de3_peak = {aid: float(initial_cb) for aid in agent_ids}
    de3_dd = {aid: 0.0 for aid in agent_ids}
    de3_streaks = {aid: 0 for aid in agent_ids}
    dedan_cb = {aid: float(initial_cb) for aid in agent_ids}
    dedan_peak = {aid: float(initial_cb) for aid in agent_ids}
    dedan_dd = {aid: 0.0 for aid in agent_ids}
    dedan_streaks = {aid: 0 for aid in agent_ids}
    xien_cb = {aid: float(initial_cb) for aid in agent_ids}
    xien_peak = {aid: float(initial_cb) for aid in agent_ids}
    xien_dd = {aid: 0.0 for aid in agent_ids}
    xien_streaks = {aid: 0 for aid in agent_ids}

    # Rolling histories for v3 referee metrics
    ll_hist: dict[str, list[float]] = {aid: [] for aid in agent_ids}
    h10_hist: dict[str, list[float]] = {aid: [] for aid in agent_ids}
    pick_hits_hist: dict[str, list[tuple[int, int, bool]]] = {aid: [] for aid in agent_ids}
    de2_hits_hist: dict[str, list[int]] = {aid: [] for aid in agent_ids}
    de3_hits_hist: dict[str, list[int]] = {aid: [] for aid in agent_ids}
    dedan_hits_hist: dict[str, list[int]] = {aid: [] for aid in agent_ids}
    xien_hits_hist: dict[str, list[tuple[int, int]]] = {aid: [] for aid in agent_ids}

    alloc_rows: list[tuple[Any, ...]] = []
    event_rows: list[tuple[Any, ...]] = []
    commit_rows: list[tuple[Any, ...]] = []
    port_rows: list[tuple[Any, ...]] = []
    board_rows: list[tuple[Any, ...]] = []
    prob_rows: list[tuple[Any, ...]] = []
    win_journal_rows: list[tuple[Any, ...]] = []
    win_gap_counter: dict[tuple[str, str], int] = {
        (aid, tk): 0 for aid in agent_ids for tk in ALL_TARGET_KINDS
    }

    # Pre-check bridge streaks only on the last 45 days for ultra-fast seeding (< 3 seconds total!)
    bridge_start = max(start_idx, n_total - 45)

    for t in range(start_idx, n_total):
        meta_row = meta.iloc[t]
        d_str = str(meta_row["draw_date"])
        X_day = X[t]

        streaks = find_causal_bridge_streaks(draws, t, lookback=45, min_streak=3) if t >= bridge_start else []
        events_t = detect_indata_events_for_day(X_day, feat_idx, meta_row, t, bridge_streak_numbers=streaks)

        decisions = council.decide_all_bots(
            X_day=X_day,
            feat_idx=feat_idx,
            meta_row=meta_row,
            day_idx=t,
            bankrolls=bankrolls,
            statuses=statuses,
            events=events_t,
            bridge_streaks=streaks,
            include_live_llm_bot=False,
            lo2_loss_streaks=lo2_streaks,
        )

        # Store events (keep last 90 days in DB to keep SQLite snappy, plus always latest)
        if t >= n_total - 90:
            for ev in events_t:
                event_rows.append(
                    (
                        d_str,
                        ev.event_code,
                        ev.source_kind,
                        ev.title,
                        ev.detail,
                        json.dumps(ev.affected_numbers, ensure_ascii=False),
                        ev.severity,
                    )
                )

        # Commit payload for the last 60 days (proving historical SHA-256 reveal format)
        if t >= n_total - 60:
            st_str = str(meta_row["station"])
            if t >= n_total - 15:
                for aid in agent_ids:
                    dec_b = decisions[aid]
                    pb = synthesize_predicted_27_board(
                        agent_id=aid,
                        draw_date=d_str,
                        station=st_str,
                        probs_loto27=dec_b["probs_loto27"],
                        allocations=dec_b["allocations"],
                        de2_pick=dec_b["de2_pick"],
                        de3_pick=dec_b["de3_pick"],
                        status=statuses[aid],
                    )
                    board_rows.append(
                        (
                            d_str,
                            aid,
                            st_str,
                            json.dumps(pb["prizes"], ensure_ascii=False),
                            json.dumps(pb["heads_table"], ensure_ascii=False),
                            json.dumps(pb["highlighted_lo2"], ensure_ascii=False),
                            pb["summary_note"],
                        )
                    )
                cb_cons = synthesize_consensus_board(d_str, st_str, decisions, bankrolls, statuses)
                board_rows.append(
                    (
                        d_str,
                        "consensus_top_ai",
                        st_str,
                        json.dumps(cb_cons["prizes"], ensure_ascii=False),
                        json.dumps(cb_cons["heads_table"], ensure_ascii=False),
                        json.dumps(cb_cons["highlighted_lo2"], ensure_ascii=False),
                        cb_cons["summary_note"],
                    )
                )

            entries_for_hash = [
                {
                    "agent_id": aid,
                    "allocations": decisions[aid]["allocations"],
                    "de2_pick": decisions[aid]["de2_pick"],
                    "de3_pick": decisions[aid]["de3_pick"],
                }
                for aid in agent_ids
            ]
            nonce = f"hist_{d_str.replace('-', '')}"
            canonical, sha_hex = build_commitment_payload(d_str, nonce, entries_for_hash)
            commit_rows.append((d_str, f"{d_str}T17:00:00", sha_hex, nonce, "REVEALED", f"{d_str}T18:35:00", canonical))

        # Evaluate against true day t outcome
        y_any_t = lo2_any[t]
        y_cnt_t = lo2_count[t]
        y_de2_t = de2_onehot[t]
        y_de3_t = de3_onehot[t]

        expert_probs = np.vstack([decisions[aid]["probs_loto27"] for aid in agent_ids])
        day_losses = [binary_log_loss_mean(decisions[aid]["probs_loto27"], y_any_t) for aid in agent_ids]
        for idx_a, aid in enumerate(agent_ids):
            ll_val = float(day_losses[idx_a])
            h10_val = float(hit_at_k(decisions[aid]["probs_loto27"], y_any_t, 10))
            ll_hist[aid].append(ll_val)
            h10_hist[aid].append(h10_val)
            # Store exact logloss & hit@10 for all 365 days (and compact probs for last 5 days) for exact live settle_draw v3 audit
            p_str = (
                json.dumps([round(float(v), 5) for v in decisions[aid]["probs_loto27"]])
                if t >= n_total - 5
                else ""
            )
            prob_rows.append((d_str, aid, p_str, round(ll_val, 7), round(h10_val, 5)))
        e0_ll = np.asarray(ll_hist["bot_e0_random"], dtype=np.float64)

        mart_pnl: float | None = None
        actual_gdb_t = str(draws["gdb"].iloc[t])
        ev_compact_t = [
            {"code": ev.event_code, "title": ev.title, "detail": ev.detail[:140]}
            for ev in events_t
        ]
        ev_compact_json_t = json.dumps(ev_compact_t, ensure_ascii=False)
        peer_target_outcomes_day: dict[str, dict[str, dict[str, Any]]] = {tk: {} for tk in ALL_TARGET_KINDS}

        for idx_a, aid in enumerate(agent_ids):
            dec = decisions[aid]

            day_pnl = 0.0
            day_stake_lo = 0.0
            day_gross_lo = 0.0
            day_hits_bin = 0
            day_trials = len(dec["allocations"])
            lo_win_picks: list[str] = []
            lo_all_picks: list[str] = []
            lo_win_reasons: list[str] = []
            for al in dec["allocations"]:
                num_i = int(al["number_str"])
                hc = int(round(float(y_cnt_t[num_i])))
                al_cb = float(al["alloc_cb"])
                gross = al_cb * hc * mult_lo2
                pnl = gross - al_cb
                day_stake_lo += al_cb
                day_gross_lo += gross
                day_pnl += pnl
                lo_all_picks.append(str(al["number_str"]))
                if hc > 0:
                    day_hits_bin += 1
                    lo_win_picks.append(f"{al['number_str']} (×{hc})")
                    if len(lo_win_reasons) < 2 and al.get("reasoning"):
                        lo_win_reasons.append(str(al["reasoning"]))
                if t >= n_total - 60:
                    alloc_rows.append(
                        (
                            d_str,
                            aid,
                            "lo2_nhay",
                            al["number_str"],
                            al_cb,
                            hc,
                            round(gross, 0),
                            round(pnl, 0),
                            float(al["prob_est"]),
                            int(al["is_event_surge"]),
                            str(al["event_tags"]),
                            str(al["reasoning"]),
                        )
                    )

            if day_trials > 0:
                pick_hits_hist[aid].append((day_hits_bin, day_trials, bool(dec["is_event_surge"])))
            if aid == "bot_martingale" and day_trials > 0:
                mart_pnl = day_pnl

            # Lô 2 số wallet: NEVER clamps to 0 — allows negative credit borrowing & chases losses
            bankrolls[aid] = bankrolls[aid] + day_pnl
            if day_pnl < 0.0:
                lo2_streaks[aid] += 1
            elif day_pnl > 0.0:
                lo2_streaks[aid] = 0
            if bankrolls[aid] > peaks[aid]:
                peaks[aid] = bankrolls[aid]
            dd = (peaks[aid] - bankrolls[aid]) / max(peaks[aid], initial_cb, 1e-9)
            if dd > max_dds[aid]:
                max_dds[aid] = dd
            if bankrolls[aid] < 0.0:
                statuses[aid] = "DEBT"
                if bankrupt_dates[aid] is None:
                    bankrupt_dates[aid] = d_str
            else:
                statuses[aid] = "ACTIVE"

            # Separate Đề 2 số wallet (00-99, 1k ăn 95k) — ALL 11 bots always bet, borrow negative credit & chase losses
            de2_num = int(dec["de2_pick"])
            de2_hit = int(y_de2_t[de2_num] > 0.5)
            de2_stake, de2_mult_used = compute_de2_stake(de2_cb[aid], initial_cb, de2_streaks[aid])
            de2_gross = de2_stake * de2_hit * mult_de2
            de2_pnl = de2_gross - de2_stake
            de2_debt_note = f" [Đang vay âm {de2_cb[aid]:,.0f} cb · gỡ ×{de2_mult_used:.2f}]" if de2_cb[aid] < 0.0 else (f" [Tăng cược gỡ ×{de2_mult_used:.2f}]" if de2_mult_used > 1.05 else "")
            de2_cb[aid] = de2_cb[aid] + de2_pnl
            de2_streaks[aid] = 0 if de2_hit > 0 else (de2_streaks[aid] + 1)
            de2_peak[aid] = max(de2_peak[aid], de2_cb[aid])
            de2_dd[aid] = max(de2_dd[aid], (de2_peak[aid] - de2_cb[aid]) / max(de2_peak[aid], initial_cb, 1e-9))
            de2_hits_hist[aid].append(de2_hit)
            if t >= n_total - 60:
                alloc_rows.append(
                    (
                        d_str,
                        aid,
                        "de2",
                        dec["de2_pick"],
                        round(de2_stake, 0),
                        de2_hit,
                        round(de2_gross, 0),
                        round(de2_pnl, 0),
                        0.01,
                        int(dec["is_event_surge"]),
                        str(dec["event_tags"]),
                        f"Bạch thủ Đề 2 số (2 số cuối G.ĐB, 1k ăn 95k) theo {AGENT_CATALOG[idx_a].category}.{de2_debt_note}",
                    )
                )

            # Separate 3 càng Đề wallet (000-999, 1k ăn 900k) — ALL 11 bots always bet, borrow negative credit & chase losses
            de3_num = int(dec["de3_pick"])
            de3_hit = int(y_de3_t[de3_num] > 0.5)
            de3_stake, de3_mult_used = compute_de3_stake(de3_cb[aid], initial_cb, de3_streaks[aid])
            de3_gross = de3_stake * de3_hit * mult_de3
            de3_pnl = de3_gross - de3_stake
            de3_debt_note = f" [Đang vay âm {de3_cb[aid]:,.0f} cb · gỡ ×{de3_mult_used:.2f}]" if de3_cb[aid] < 0.0 else (f" [Tăng cược gỡ ×{de3_mult_used:.2f}]" if de3_mult_used > 1.05 else "")
            de3_cb[aid] = de3_cb[aid] + de3_pnl
            de3_streaks[aid] = 0 if de3_hit > 0 else (de3_streaks[aid] + 1)
            de3_peak[aid] = max(de3_peak[aid], de3_cb[aid])
            de3_dd[aid] = max(de3_dd[aid], (de3_peak[aid] - de3_cb[aid]) / max(de3_peak[aid], initial_cb, 1e-9))
            de3_hits_hist[aid].append(de3_hit)
            if t >= n_total - 60:
                alloc_rows.append(
                    (
                        d_str,
                        aid,
                        "de3",
                        dec["de3_pick"],
                        round(de3_stake, 0),
                        de3_hit,
                        round(de3_gross, 0),
                        round(de3_pnl, 0),
                        0.001,
                        int(dec["is_event_surge"]),
                        str(dec["event_tags"]),
                        f"Bạch thủ 3 càng Đề (3 số cuối G.ĐB, 1k ăn 900k) ghép lồng trăm + Đề {dec['de2_pick']}.{de3_debt_note}",
                    )
                )

            # Compute v3 referee metrics
            my_ll = np.asarray(ll_hist[aid], dtype=np.float64)
            delta_ll_30 = float(np.mean(my_ll[-30:] - e0_ll[-30:]))
            p_all = 1.0 if aid == "bot_e0_random" else paired_logloss_pvalue(my_ll, e0_ll)
            lift10_30 = lift_at_k(float(np.mean(h10_hist[aid][-30:])), EXACT_LOTO27_PRIOR)

            hist_p = pick_hits_hist[aid]
            tot_h = sum(h for h, _, _ in hist_p)
            tot_tr = sum(tr for _, tr, _ in hist_p)
            h30 = sum(h for h, _, _ in hist_p[-30:])
            tr30 = sum(tr for _, tr, _ in hist_p[-30:])
            ev_h = sum(h for h, _, is_ev in hist_p if is_ev)
            ev_tr = sum(tr for _, tr, is_ev in hist_p if is_ev)
            ev_days = sum(1 for _, _, is_ev in hist_p if is_ev)
            nm_h = sum(h for h, _, is_ev in hist_p if not is_ev)
            nm_tr = sum(tr for _, tr, is_ev in hist_p if not is_ev)

            hr_all = (tot_h / tot_tr) if tot_tr > 0 else 0.0
            hr_30 = (h30 / tr30) if tr30 > 0 else 0.0
            hr_ev = (ev_h / ev_tr) if ev_tr > 0 else 0.0
            hr_nm = (nm_h / nm_tr) if nm_tr > 0 else 0.0
            ev_p = _event_vs_normal_pvalue(ev_h, ev_tr, nm_h, nm_tr)
            cum_roi = (bankrolls[aid] - initial_cb) / initial_cb
            ref_lbl = _classify_referee_label(
                aid, statuses[aid], cum_roi, p_all, delta_ll_30, tot_tr, ending_cb=bankrolls[aid]
            )

            port_rows.append(
                (
                    d_str,
                    aid,
                    "lo2_nhay",
                    round(bankrolls[aid], 0),
                    round(day_pnl, 0),
                    round(cum_roi, 6),
                    round(max_dds[aid], 6),
                    round(float(referee.weights[idx_a]), 6),
                    round(delta_ll_30, 7),
                    round(float(p_all), 5),
                    round(float(lift10_30), 4),
                    round(hr_30, 5),
                    round(hr_all, 5),
                    round(hr_nm, 5),
                    round(hr_ev, 5),
                    int(ev_days),
                    round(ev_p, 5),
                    ref_lbl,
                )
            )

            # Separate Dàn Đề 8–20 số wallet (1k/số, trúng ăn 95k) — independent balance & recovery
            dan_nums: list[str] = dec.get("de_dan_picks") or [dec["de2_pick"]]
            dan_label: str = str(dec.get("de_dan_label") or f"Dàn Đề {len(dan_nums)} số")
            per_dan_cb, total_dan_cb, dan_mult_used = compute_de_dan_stake(
                dedan_cb[aid], initial_cb, dedan_streaks[aid], len(dan_nums)
            )
            dan_hit_any = 0
            dan_gross_tot = 0.0
            dan_debt_note = (
                f" [Đang vay âm {dedan_cb[aid]:,.0f} cb · gỡ ×{dan_mult_used:.2f}]"
                if dedan_cb[aid] < 0.0
                else (f" [Tăng cược gỡ ×{dan_mult_used:.2f}]" if dan_mult_used > 1.05 else "")
            )
            for d_ns in dan_nums:
                dh = int(y_de2_t[int(d_ns)] > 0.5)
                dg = per_dan_cb * dh * mult_de_dan
                dp = dg - per_dan_cb
                if dh > 0:
                    dan_hit_any = 1
                dan_gross_tot += dg
                if t >= n_total - 30:
                    alloc_rows.append(
                        (
                            d_str,
                            aid,
                            "de_dan",
                            d_ns,
                            round(per_dan_cb, 0),
                            dh,
                            round(dg, 0),
                            round(dp, 0),
                            0.01,
                            int(dec["is_event_surge"]),
                            str(dec["event_tags"]),
                            f"{dan_label} — đặt {per_dan_cb:,.0f} cb/số (1k ăn 95k).{dan_debt_note}",
                        )
                    )
            dan_pnl = dan_gross_tot - total_dan_cb
            dedan_cb[aid] = dedan_cb[aid] + dan_pnl
            dedan_streaks[aid] = 0 if dan_hit_any > 0 else (dedan_streaks[aid] + 1)
            dedan_peak[aid] = max(dedan_peak[aid], dedan_cb[aid])
            dedan_dd[aid] = max(
                dedan_dd[aid], (dedan_peak[aid] - dedan_cb[aid]) / max(dedan_peak[aid], initial_cb, 1e-9)
            )
            dedan_hits_hist[aid].append(dan_hit_any)

            # Separate Xiên 2 (1k ăn 17k) & Xiên 3 (1k ăn 65k) wallet — independent balance & recovery
            x_tickets: list[dict[str, Any]] = dec.get("xien_picks") or []
            x_budget, x_mult_used = compute_xien_stake(xien_cb[aid], initial_cb, xien_streaks[aid], max(1, len(x_tickets)))
            x_stakes = _apportion_xien_stakes(x_budget, x_tickets)
            x_pnl_tot = 0.0
            x_gross_tot = 0.0
            x_stake_tot = 0.0
            x_hits_day = 0
            x_win_picks: list[str] = []
            x_all_picks: list[str] = []
            x_win_reasons: list[str] = []
            x_debt_note = (
                f" [Đang vay âm {xien_cb[aid]:,.0f} cb · gỡ ×{x_mult_used:.2f}]"
                if xien_cb[aid] < 0.0
                else (f" [Tăng cược gỡ ×{x_mult_used:.2f}]" if x_mult_used > 1.05 else "")
            )
            for tk_obj, tk_stake in zip(x_tickets, x_stakes):
                t_str = str(tk_obj["ticket"])
                xh, x_pay_mult = _score_xien_ticket(t_str, y_any_t)
                xg = tk_stake * xh * x_pay_mult
                xp = xg - tk_stake
                x_stake_tot += tk_stake
                x_gross_tot += xg
                x_pnl_tot += xp
                x_all_picks.append(t_str)
                if xh > 0:
                    x_hits_day += 1
                    x_win_picks.append(f"{t_str} (×{int(x_pay_mult)})")
                    if len(x_win_reasons) < 2 and tk_obj.get("reason"):
                        x_win_reasons.append(str(tk_obj["reason"]))
                if t >= n_total - 30:
                    alloc_rows.append(
                        (
                            d_str,
                            aid,
                            "xien",
                            t_str,
                            round(tk_stake, 0),
                            xh,
                            round(xg, 0),
                            round(xp, 0),
                            0.056 if tk_obj.get("kind") == "xien2" else 0.013,
                            int(dec["is_event_surge"]),
                            str(dec["event_tags"]),
                            f"{tk_obj.get('reason', 'Xiên 2/3')} (đặt {tk_stake:,.0f} cb).{x_debt_note}",
                        )
                    )
            xien_cb[aid] = xien_cb[aid] + x_pnl_tot
            xien_streaks[aid] = 0 if x_hits_day > 0 else (xien_streaks[aid] + 1)
            xien_peak[aid] = max(xien_peak[aid], xien_cb[aid])
            xien_dd[aid] = max(xien_dd[aid], (xien_peak[aid] - xien_cb[aid]) / max(xien_peak[aid], initial_cb, 1e-9))
            xien_hits_hist[aid].append((x_hits_day, max(1, len(x_tickets))))

            # Record 5-target outcomes for Bot #20 (v2All) & mark EVERY winning day across 365d in win_day_journal!
            lo_reason_s = " | ".join(lo_win_reasons) if lo_win_reasons else (
                str(dec["allocations"][0].get("reasoning", "")) if dec["allocations"] else AGENT_CATALOG[idx_a].category
            )
            de2_reason_s = str(
                dec.get("de2_reason")
                or f"Bạch thủ Đề 2 số ({dec['de2_pick']}) theo {AGENT_CATALOG[idx_a].category}."
            )
            de3_reason_s = str(
                dec.get("de3_reason")
                or f"3 càng Đề ({dec['de3_pick']}) ghép lồng trăm + Đề {dec['de2_pick']} theo {AGENT_CATALOG[idx_a].category}."
            )
            dan_win_picks = [f"{d_ns} (Đề)" for d_ns in dan_nums if int(y_de2_t[int(d_ns)] > 0.5) > 0]
            x_reason_s = " | ".join(x_win_reasons) if x_win_reasons else (
                str(x_tickets[0].get("reason", "Xiên 2/3")) if x_tickets else "Xiên 2/3"
            )

            target_day_records = (
                ("lo2_nhay", day_stake_lo, day_gross_lo, day_pnl, lo_win_picks, lo_all_picks, lo_reason_s),
                ("de2", de2_stake, de2_gross, de2_pnl, [f"{dec['de2_pick']} (1 ăn 95)"] if de2_hit > 0 else [], [dec["de2_pick"]], de2_reason_s),
                ("de3", de3_stake, de3_gross, de3_pnl, [f"{dec['de3_pick']} (1 ăn 900)"] if de3_hit > 0 else [], [dec["de3_pick"]], de3_reason_s),
                ("de_dan", total_dan_cb, dan_gross_tot, dan_pnl, dan_win_picks, list(dan_nums), dan_label),
                ("xien", x_stake_tot, x_gross_tot, x_pnl_tot, x_win_picks, x_all_picks, x_reason_s),
            )
            for tk_rec, st_c, gr_c, pn_c, wp_list, ap_list, r_sum in target_day_records:
                roi_d = (pn_c / max(st_c, 1.0)) * 100.0
                won_d = (pn_c > 0.0) and (len(wp_list) > 0)
                peer_target_outcomes_day[tk_rec][aid] = {
                    "stake_cb": round(st_c, 0),
                    "pnl_cb": round(pn_c, 0),
                    "won": won_d,
                    "roi_pct": round(roi_d, 1),
                    "winning_picks": wp_list,
                    "reasoning": r_sum[:180],
                }
                if won_d:
                    is_bw = 1 if _is_big_win_day(tk_rec, pn_c, st_c, True) else 0
                    win_journal_rows.append(
                        (
                            d_str,
                            aid,
                            tk_rec,
                            round(st_c, 0),
                            round(gr_c, 0),
                            round(pn_c, 0),
                            round(roi_d, 1),
                            is_bw,
                            actual_gdb_t,
                            json.dumps(wp_list, ensure_ascii=False),
                            json.dumps(ap_list, ensure_ascii=False),
                            r_sum[:260],
                            ev_compact_json_t,
                            int(win_gap_counter[(aid, tk_rec)]),
                        )
                    )
                    win_gap_counter[(aid, tk_rec)] = 0
                else:
                    win_gap_counter[(aid, tk_rec)] += 1

            # Save daily de2, de3, de_dan & xien snapshots for last 30 days + weekly earlier
            if t >= n_total - 30 or (t - start_idx) % 7 == 0:
                d2_hr = float(np.mean(de2_hits_hist[aid])) if de2_hits_hist[aid] else 0.0
                d2_hr30 = float(np.mean(de2_hits_hist[aid][-30:])) if de2_hits_hist[aid] else 0.0
                d2_roi = (de2_cb[aid] - initial_cb) / initial_cb
                d2_lbl = (
                    f"Vay âm Đề ({de2_cb[aid]:,.0f} cb)"
                    if de2_cb[aid] < 0.0
                    else "Đề 2 số (00–99 · 1k ăn 95k)"
                )
                port_rows.append(
                    (
                        d_str,
                        aid,
                        "de2",
                        round(de2_cb[aid], 0),
                        round(de2_pnl, 0),
                        round(d2_roi, 6),
                        round(de2_dd[aid], 6),
                        round(float(referee.weights[idx_a]), 6),
                        0.0,
                        1.0,
                        round(d2_hr / 0.01, 4) if de2_hits_hist[aid] else 1.0,
                        round(d2_hr30, 5),
                        round(d2_hr, 5),
                        round(d2_hr, 5),
                        0.0,
                        0,
                        1.0,
                        d2_lbl,
                    )
                )

                d3_hr = float(np.mean(de3_hits_hist[aid])) if de3_hits_hist[aid] else 0.0
                d3_hr30 = float(np.mean(de3_hits_hist[aid][-30:])) if de3_hits_hist[aid] else 0.0
                d3_roi = (de3_cb[aid] - initial_cb) / initial_cb
                d3_lbl = (
                    f"Vay âm 3 càng ({de3_cb[aid]:,.0f} cb)"
                    if de3_cb[aid] < 0.0
                    else "3 càng Đề (000–999 · 1k ăn 900k)"
                )
                port_rows.append(
                    (
                        d_str,
                        aid,
                        "de3",
                        round(de3_cb[aid], 0),
                        round(de3_pnl, 0),
                        round(d3_roi, 6),
                        round(de3_dd[aid], 6),
                        round(float(referee.weights[idx_a]), 6),
                        0.0,
                        1.0,
                        round(d3_hr / 0.001, 4) if de3_hits_hist[aid] else 1.0,
                        round(d3_hr30, 5),
                        round(d3_hr, 5),
                        round(d3_hr, 5),
                        0,
                        0,
                        1.0,
                        d3_lbl,
                    )
                )

                dd_hr = float(np.mean(dedan_hits_hist[aid])) if dedan_hits_hist[aid] else 0.0
                dd_hr30 = float(np.mean(dedan_hits_hist[aid][-30:])) if dedan_hits_hist[aid] else 0.0
                dd_roi = (dedan_cb[aid] - initial_cb) / initial_cb
                dd_lbl = (
                    f"Vay âm Dàn Đề ({dedan_cb[aid]:,.0f} cb)"
                    if dedan_cb[aid] < 0.0
                    else f"Dàn Đề {len(dan_nums)} số (1k ăn 95k)"
                )
                port_rows.append(
                    (
                        d_str,
                        aid,
                        "de_dan",
                        round(dedan_cb[aid], 0),
                        round(dan_pnl, 0),
                        round(dd_roi, 6),
                        round(dedan_dd[aid], 6),
                        round(float(referee.weights[idx_a]), 6),
                        0.0,
                        1.0,
                        round(dd_hr / max(0.01 * len(dan_nums), 0.01), 4) if dedan_hits_hist[aid] else 1.0,
                        round(dd_hr30, 5),
                        round(dd_hr, 5),
                        round(dd_hr, 5),
                        0.0,
                        0,
                        1.0,
                        dd_lbl,
                    )
                )

                xh_all = sum(h for h, _ in xien_hits_hist[aid])
                xtr_all = sum(tr for _, tr in xien_hits_hist[aid])
                xh_30 = sum(h for h, _ in xien_hits_hist[aid][-30:])
                xtr_30 = sum(tr for _, tr in xien_hits_hist[aid][-30:])
                x_hr = (xh_all / xtr_all) if xtr_all > 0 else 0.0
                x_hr30 = (xh_30 / xtr_30) if xtr_30 > 0 else 0.0
                x_roi = (xien_cb[aid] - initial_cb) / initial_cb
                x_lbl = (
                    f"Vay âm Xiên ({xien_cb[aid]:,.0f} cb)"
                    if xien_cb[aid] < 0.0
                    else "Xiên 2 (1 ăn 17) & Xiên 3 (1 ăn 65)"
                )
                port_rows.append(
                    (
                        d_str,
                        aid,
                        "xien",
                        round(xien_cb[aid], 0),
                        round(x_pnl_tot, 0),
                        round(x_roi, 6),
                        round(xien_dd[aid], 6),
                        round(float(referee.weights[idx_a]), 6),
                        0.0,
                        1.0,
                        round(x_hr / 0.055, 4) if xtr_all > 0 else 1.0,
                        round(x_hr30, 5),
                        round(x_hr, 5),
                        round(x_hr, 5),
                        0.0,
                        0,
                        1.0,
                        x_lbl,
                    )
                )

        # Update referee & council AFTER observing day t outcome (incl. Bot #19 v1 & Bot #20 v2All)
        referee.update(expert_probs, y_any_t)
        council.update_after_draw(
            y_any_t,
            y_cnt_t,
            y_de3_t,
            meta_row,
            t,
            martingale_pnl_cb=mart_pnl,
            decisions_day=decisions,
            active_event_codes=[e.event_code for e in events_t],
            peer_target_outcomes=peer_target_outcomes_day,
        )

    # Bulk write to SQLite
    conn.executemany(
        "INSERT INTO daily_events (draw_date, event_code, source_kind, title, detail, affected_numbers_json, severity) VALUES (?, ?, ?, ?, ?, ?, ?)",
        event_rows,
    )
    conn.executemany(
        "INSERT OR REPLACE INTO daily_commitments (draw_date, committed_at, sha256_hash, nonce, status, revealed_at, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        commit_rows,
    )
    conn.executemany(
        """
        INSERT INTO daily_allocations (
            draw_date, agent_id, target_kind, number_str, alloc_cb, hit_count,
            gross_return_cb, net_pnl_cb, prob_est, is_event_surge, event_tags, reasoning
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        alloc_rows,
    )
    conn.executemany(
        """
        INSERT OR REPLACE INTO daily_portfolio (
            draw_date, agent_id, target_kind, ending_cb, daily_pnl_cb, cumulative_roi,
            max_drawdown, v3_weight, delta_logloss_30d, paired_pvalue_all, lift_at_10_30d,
            hit_rate_30d, hit_rate_all, normal_hit_rate, event_hit_rate,
            event_days_count, event_vs_normal_p, referee_label
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        port_rows,
    )
    conn.executemany(
        """
        INSERT OR REPLACE INTO daily_predicted_boards (
            draw_date, agent_id, station, prizes_json, heads_json, highlighted_json, summary_note
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        board_rows,
    )
    conn.executemany(
        """
        INSERT OR REPLACE INTO daily_bot_probs (
            draw_date, agent_id, probs_json, logloss, hit_at_10
        ) VALUES (?, ?, ?, ?, ?)
        """,
        prob_rows,
    )
    conn.executemany(
        """
        INSERT OR REPLACE INTO win_day_journal (
            draw_date, agent_id, target_kind, stake_cb, gross_return_cb, net_pnl_cb,
            roi_day_pct, is_big_win, actual_gdb, winning_picks_json, all_picks_json,
            reasoning_summary, active_events_json, days_gap_before_win
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        win_journal_rows,
    )
    for aid in agent_ids:
        conn.execute(
            """
            UPDATE agents SET current_cb = ?, peak_cb = ?, max_drawdown = ?, status = ?, bankrupt_date = ?
            WHERE agent_id = ?
            """,
            (round(bankrolls[aid], 0), round(peaks[aid], 0), round(max_dds[aid], 6), statuses[aid], bankrupt_dates[aid], aid),
        )
    last_date = str(draws["draw_date"].iloc[-1])
    save_bot_runtime_states(conn, last_date, council.export_runtime_state())
    conn.commit()

    # Generate daily commentary for latest settled draw
    last_gdb = str(draws["gdb"].iloc[-1])
    lb = fetch_leaderboard(conn, target_kind="lo2_nhay")
    evs_last = fetch_daily_events(conn, last_date)
    router = GeminiRouter(root) if use_llm_commentary else GeminiRouter(root=None)
    if not use_llm_commentary:
        router.api_key = ""
    comm = generate_daily_commentary_llm(router, last_date, lb, evs_last, draw_gdb=last_gdb)
    conn.execute(
        """
        INSERT OR REPLACE INTO daily_commentaries (draw_date, created_at, provider, model_used, headline, summary_md, highlights_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            last_date,
            datetime.now().isoformat(timespec="seconds"),
            comm["provider"],
            comm["model_used"],
            comm["headline"],
            comm["summary_md"],
            json.dumps(comm["highlights"], ensure_ascii=False),
        ),
    )
    conn.commit()
    conn.close()

    return {
        "db_path": str(target_db),
        "replayed_days": int(n_total - start_idx),
        "start_date": str(draws["draw_date"].iloc[start_idx]),
        "end_date": last_date,
        "debt_agents_lo2": [aid for aid, bal in bankrolls.items() if bal < 0.0],
        "debt_agents_de2": [aid for aid, bal in de2_cb.items() if bal < 0.0],
        "debt_agents_de3": [aid for aid, bal in de3_cb.items() if bal < 0.0],
        "debt_agents_de_dan": [aid for aid, bal in dedan_cb.items() if bal < 0.0],
        "debt_agents_xien": [aid for aid, bal in xien_cb.items() if bal < 0.0],
        "top3": [{"rank": r["rank"], "agent_id": r["agent_id"], "ending_cb": r["ending_cb"], "roi_pct": round(r["cumulative_roi"] * 100, 2)} for r in lb[:3]],
    }


def commit_next_draw(
    root: Path,
    for_date: str | None = None,
    fetch_external: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """
    Generate strictly causal allocations for the upcoming draw (17:00 Commit Lock):
      - Reuses disk-cached feature panel + fast incremental 1-day extension (<0.4s prep)
      - Loads exact persistent `bot_runtime_state` from SQLite (YouTube multi-day frames, Martingale, Bot #19 memory)
      - Runs all 19 Bots across ALL 5 targets (Lô / Đề / 3 càng / Dàn Đề / Xiên 2-3) with parallel live Gemini RAG
      - Persists `daily_bot_probs` for exact v3 settlement & locks SHA-256 commitment
    """
    target_db = db_path or get_db_path(root)
    if not target_db.exists():
        seed_historical_arena(root, n_days=365, db_path=target_db)

    base_panel = get_cached_full_panel(root)
    draws = base_panel["draws"]
    last_date_str = str(draws["draw_date"].iloc[-1])
    next_dt = datetime.strptime(last_date_str, "%Y-%m-%d").date() + timedelta(days=1)
    target_date = for_date or next_dt.strftime("%Y-%m-%d")
    wd = datetime.strptime(target_date, "%Y-%m-%d").date().weekday()

    # Fast incremental 1-day extension from disk-cached feature panel
    ext = build_next_day_panel_fast(root, target_date)
    draws_ext = ext["draws_ext"]
    X_ext = ext["X_ext"]
    y_loto_any = ext["y_loto_any"]
    lo2_count_ext = ext["lo2_count"]
    de3_onehot_ext = ext["de3_onehot"]
    feat_idx = ext["feat_idx"]
    meta_ext = ext["meta_ext"]
    next_idx = ext["next_idx"]
    meta_row = meta_ext.iloc[next_idx]

    conn = connect_db(target_db)
    ensure_schema(conn)
    ag_rows = conn.execute("SELECT agent_id, current_cb, status, initial_cb FROM agents").fetchall()
    bankrolls = {r["agent_id"]: float(r["current_cb"]) for r in ag_rows}
    statuses = {r["agent_id"]: str(r["status"]) for r in ag_rows}
    initial_cb = float(ag_rows[0]["initial_cb"]) if ag_rows else 10_000_000.0

    custom_rows = conn.execute(
        "SELECT title, detail FROM custom_user_events WHERE draw_date = ? ORDER BY id DESC",
        (target_date,),
    ).fetchall()

    streaks = find_causal_bridge_streaks(draws_ext, next_idx, lookback=60, min_streak=3)
    in_events = detect_indata_events_for_day(X_ext[next_idx], feat_idx, meta_row, next_idx, bridge_streak_numbers=streaks)
    ext_events = fetch_external_daily_events(target_date) if fetch_external else []
    user_events = [
        DetectedEvent(
            event_code="USER_CUSTOM_EVENT",
            source_kind="user_custom",
            title=f"Sự kiện người dùng: {r['title']}",
            detail=str(r["detail"]),
            affected_numbers=[],
            severity=1.5,
        )
        for r in custom_rows
    ]
    all_events = user_events + in_events + ext_events

    agent_ids = [am.agent_id for am in AGENT_CATALOG]
    lo2_streaks = _fetch_loss_streaks(conn, "lo2_nhay", agent_ids)
    de2_streaks = _fetch_loss_streaks(conn, "de2", agent_ids)
    de3_streaks = _fetch_loss_streaks(conn, "de3", agent_ids)
    dedan_streaks = _fetch_loss_streaks(conn, "de_dan", agent_ids)
    xien_streaks = _fetch_loss_streaks(conn, "xien", agent_ids)

    # Restore exact persistent runtime state (multi-day YouTube frames, Martingale, Meta-Bot #19 memory) from SQLite!
    saved_runtime = load_bot_runtime_states(conn)
    council = ArenaBotCouncil(initial_cb=initial_cb, root=root)
    council.load_runtime_state(saved_runtime)
    council.warmup(X_ext, y_loto_any, lo2_count_ext, de3_onehot_ext, meta_ext, next_idx)

    router = GeminiRouter(root)
    decisions = council.decide_all_bots(
        X_day=X_ext[next_idx],
        feat_idx=feat_idx,
        meta_row=meta_row,
        day_idx=next_idx,
        bankrolls=bankrolls,
        statuses=statuses,
        events=all_events,
        bridge_streaks=streaks,
        include_live_llm_bot=True,
        router=router,
        lo2_loss_streaks=lo2_streaks,
    )

    st_target = WEEKDAY_TO_STATION[wd]
    predicted_boards: dict[str, dict[str, Any]] = {}
    for aid in agent_ids:
        dec = decisions[aid]
        predicted_boards[aid] = synthesize_predicted_27_board(
            agent_id=aid,
            draw_date=target_date,
            station=st_target,
            probs_loto27=dec["probs_loto27"],
            allocations=dec["allocations"],
            de2_pick=dec["de2_pick"],
            de3_pick=dec["de3_pick"],
            status=statuses.get(aid, "ACTIVE"),
        )
    consensus_board = synthesize_consensus_board(target_date, st_target, decisions, bankrolls, statuses)

    entries_for_hash = [
        {
            "agent_id": aid,
            "allocations": decisions[aid]["allocations"],
            "de2_pick": decisions[aid]["de2_pick"],
            "de3_pick": decisions[aid]["de3_pick"],
            "de_dan_picks": decisions[aid].get("de_dan_picks", []),
            "xien_picks": [t["ticket"] for t in decisions[aid].get("xien_picks", [])],
            "predicted_prizes": predicted_boards[aid]["prizes"],
        }
        for aid in agent_ids
    ]
    nonce = generate_nonce()
    canonical, sha_hex = build_commitment_payload(target_date, nonce, entries_for_hash)
    now_iso = datetime.now().isoformat(timespec="seconds")

    existing = conn.execute("SELECT status FROM daily_commitments WHERE draw_date = ?", (target_date,)).fetchone()
    if existing and existing["status"] == "REVEALED":
        conn.close()
        raise RuntimeError(f"Commitment for {target_date} is already REVEALED and immutable.")

    conn.execute("DELETE FROM daily_events WHERE draw_date = ?", (target_date,))
    conn.execute("DELETE FROM daily_allocations WHERE draw_date = ?", (target_date,))
    conn.execute("DELETE FROM daily_predicted_boards WHERE draw_date = ?", (target_date,))
    conn.execute("DELETE FROM daily_bot_probs WHERE draw_date = ?", (target_date,))

    for ev in all_events:
        conn.execute(
            "INSERT INTO daily_events (draw_date, event_code, source_kind, title, detail, affected_numbers_json, severity) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (target_date, ev.event_code, ev.source_kind, ev.title, ev.detail, json.dumps(ev.affected_numbers, ensure_ascii=False), ev.severity),
        )

    # Separate bankrolls across ALL 5 targets
    de2_lb_map = {r["agent_id"]: float(r["ending_cb"]) for r in fetch_leaderboard(conn, target_kind="de2")}
    de3_lb_map = {r["agent_id"]: float(r["ending_cb"]) for r in fetch_leaderboard(conn, target_kind="de3")}
    dedan_lb_map = {r["agent_id"]: float(r["ending_cb"]) for r in fetch_leaderboard(conn, target_kind="de_dan")}
    xien_lb_map = {r["agent_id"]: float(r["ending_cb"]) for r in fetch_leaderboard(conn, target_kind="xien")}
    cat_map = {am.agent_id: am.category for am in AGENT_CATALOG}

    for aid in agent_ids:
        dec = decisions[aid]
        # Persist causal probs_loto27 for exact Trọng tài v3 settlement
        conn.execute(
            "INSERT OR REPLACE INTO daily_bot_probs (draw_date, agent_id, probs_json, logloss, hit_at_10) VALUES (?, ?, ?, NULL, NULL)",
            (target_date, aid, json.dumps([round(float(v), 5) for v in dec["probs_loto27"]])),
        )
        # 1. Lô 2 số
        for al in dec["allocations"]:
            conn.execute(
                """
                INSERT INTO daily_allocations (
                    draw_date, agent_id, target_kind, number_str, alloc_cb, hit_count,
                    gross_return_cb, net_pnl_cb, prob_est, is_event_surge, event_tags, reasoning
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?)
                """,
                (
                    target_date,
                    aid,
                    "lo2_nhay",
                    al["number_str"],
                    float(al["alloc_cb"]),
                    float(al["prob_est"]),
                    int(al["is_event_surge"]),
                    str(al["event_tags"]),
                    str(al["reasoning"]),
                ),
            )
        # 2. Đề 2 số (1k ăn 95k)
        d2_nav = de2_lb_map.get(aid, initial_cb)
        d2_st = de2_streaks.get(aid, 0)
        d2_stake, d2_mult_used = compute_de2_stake(d2_nav, initial_cb, d2_st)
        d2_extra = (
            f" · đang vay âm quỹ Đề ({d2_nav:,.0f} cb), tăng cược gỡ ×{d2_mult_used:.2f} (trượt {d2_st} kỳ)"
            if d2_nav < 0.0
            else (f" · tăng cược gỡ ×{d2_mult_used:.2f} (trượt {d2_st} kỳ)" if d2_mult_used > 1.05 else "")
        )
        d2_base_r = str(dec.get("de2_reason") or f"Bạch thủ Đề 2 số (2 số cuối G.ĐB, 00–99) theo {cat_map[aid]}")
        d2_reason = f"{d2_base_r} — đặt {d2_stake:,.0f} cb (1k ăn 95k){d2_extra}."
        conn.execute(
            """
            INSERT INTO daily_allocations (
                draw_date, agent_id, target_kind, number_str, alloc_cb, hit_count,
                gross_return_cb, net_pnl_cb, prob_est, is_event_surge, event_tags, reasoning
            ) VALUES (?, ?, 'de2', ?, ?, NULL, NULL, NULL, 0.01, ?, ?, ?)
            """,
            (target_date, aid, dec["de2_pick"], d2_stake, int(dec["is_event_surge"]), str(dec["event_tags"]), d2_reason),
        )
        # 3. 3 càng Đề (1k ăn 900k)
        d3_nav = de3_lb_map.get(aid, initial_cb)
        d3_st = de3_streaks.get(aid, 0)
        d3_stake, d3_mult_used = compute_de3_stake(d3_nav, initial_cb, d3_st)
        d3_extra = (
            f" · đang vay âm quỹ 3 càng ({d3_nav:,.0f} cb), tăng cược gỡ ×{d3_mult_used:.2f} (trượt {d3_st} kỳ)"
            if d3_nav < 0.0
            else (f" · tăng cược gỡ ×{d3_mult_used:.2f} (trượt {d3_st} kỳ)" if d3_mult_used > 1.05 else "")
        )
        d3_base_r = str(dec.get("de3_reason") or f"Bạch thủ 3 càng Đề (3 số cuối G.ĐB, 000–999) ghép lồng trăm + Đề {dec['de2_pick']}")
        d3_reason = f"{d3_base_r} — đặt {d3_stake:,.0f} cb (1k ăn 900k){d3_extra}."
        conn.execute(
            """
            INSERT INTO daily_allocations (
                draw_date, agent_id, target_kind, number_str, alloc_cb, hit_count,
                gross_return_cb, net_pnl_cb, prob_est, is_event_surge, event_tags, reasoning
            ) VALUES (?, ?, 'de3', ?, ?, NULL, NULL, NULL, 0.001, ?, ?, ?)
            """,
            (target_date, aid, dec["de3_pick"], d3_stake, int(dec["is_event_surge"]), str(dec["event_tags"]), d3_reason),
        )
        # 4. Dàn Đề 8–20 số (1k/số, ăn 95k)
        dan_nums = dec.get("de_dan_picks") or [dec["de2_pick"]]
        dan_label = str(dec.get("de_dan_label") or f"Dàn Đề {len(dan_nums)} số")
        dd_nav = dedan_lb_map.get(aid, initial_cb)
        dd_st = dedan_streaks.get(aid, 0)
        per_dan_cb, _, dd_mult_used = compute_de_dan_stake(dd_nav, initial_cb, dd_st, len(dan_nums))
        dd_extra = (
            f" · đang vay âm quỹ Dàn Đề ({dd_nav:,.0f} cb), gỡ ×{dd_mult_used:.2f}"
            if dd_nav < 0.0
            else (f" · tăng cược gỡ ×{dd_mult_used:.2f}" if dd_mult_used > 1.05 else "")
        )
        for d_ns in dan_nums:
            conn.execute(
                """
                INSERT INTO daily_allocations (
                    draw_date, agent_id, target_kind, number_str, alloc_cb, hit_count,
                    gross_return_cb, net_pnl_cb, prob_est, is_event_surge, event_tags, reasoning
                ) VALUES (?, ?, 'de_dan', ?, ?, NULL, NULL, NULL, 0.01, ?, ?, ?)
                """,
                (
                    target_date,
                    aid,
                    d_ns,
                    round(per_dan_cb, 0),
                    int(dec["is_event_surge"]),
                    str(dec["event_tags"]),
                    f"{dan_label} — đặt {per_dan_cb:,.0f} cb/số (1k ăn 95k){dd_extra}.",
                ),
            )
        # 5. Xiên 2 (1 ăn 17) & Xiên 3 (1 ăn 65)
        x_tickets = dec.get("xien_picks") or []
        x_nav = xien_lb_map.get(aid, initial_cb)
        x_st = xien_streaks.get(aid, 0)
        x_budget, x_mult_used = compute_xien_stake(x_nav, initial_cb, x_st, max(1, len(x_tickets)))
        x_stakes = _apportion_xien_stakes(x_budget, x_tickets)
        x_extra = (
            f" · đang vay âm quỹ Xiên ({x_nav:,.0f} cb), gỡ ×{x_mult_used:.2f}"
            if x_nav < 0.0
            else (f" · tăng cược gỡ ×{x_mult_used:.2f}" if x_mult_used > 1.05 else "")
        )
        for tk_obj, tk_stake in zip(x_tickets, x_stakes):
            conn.execute(
                """
                INSERT INTO daily_allocations (
                    draw_date, agent_id, target_kind, number_str, alloc_cb, hit_count,
                    gross_return_cb, net_pnl_cb, prob_est, is_event_surge, event_tags, reasoning
                ) VALUES (?, ?, 'xien', ?, ?, NULL, NULL, NULL, ?, ?, ?, ?)
                """,
                (
                    target_date,
                    aid,
                    str(tk_obj["ticket"]),
                    round(tk_stake, 0),
                    0.056 if tk_obj.get("kind") == "xien2" else 0.013,
                    int(dec["is_event_surge"]),
                    str(dec["event_tags"]),
                    f"{tk_obj.get('reason', 'Xiên 2/3')} — đặt {tk_stake:,.0f} cb{x_extra}.",
                ),
            )

    for aid in agent_ids:
        pb = predicted_boards[aid]
        conn.execute(
            """
            INSERT OR REPLACE INTO daily_predicted_boards (
                draw_date, agent_id, station, prizes_json, heads_json, highlighted_json, summary_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                target_date,
                aid,
                st_target,
                json.dumps(pb["prizes"], ensure_ascii=False),
                json.dumps(pb["heads_table"], ensure_ascii=False),
                json.dumps(pb["highlighted_lo2"], ensure_ascii=False),
                pb["summary_note"],
            ),
        )
    conn.execute(
        """
        INSERT OR REPLACE INTO daily_predicted_boards (
            draw_date, agent_id, station, prizes_json, heads_json, highlighted_json, summary_note
        ) VALUES (?, 'consensus_top_ai', ?, ?, ?, ?, ?)
        """,
        (
            target_date,
            st_target,
            json.dumps(consensus_board["prizes"], ensure_ascii=False),
            json.dumps(consensus_board["heads_table"], ensure_ascii=False),
            json.dumps(consensus_board["highlighted_lo2"], ensure_ascii=False),
            consensus_board["summary_note"],
        ),
    )

    # Save any newly opened Day-1 YouTube frame states cleanly to SQLite so settle_draw knows the exact frame number
    save_bot_runtime_states(conn, target_date, council.export_runtime_state())

    conn.execute(
        """
        INSERT OR REPLACE INTO daily_commitments (draw_date, committed_at, sha256_hash, nonce, status, revealed_at, payload_json)
        VALUES (?, ?, ?, ?, 'LOCKED', NULL, ?)
        """,
        (target_date, now_iso, sha_hex, nonce, canonical),
    )
    conn.commit()
    conn.close()

    return {
        "draw_date": target_date,
        "station": WEEKDAY_TO_STATION[wd],
        "committed_at": now_iso,
        "status": "LOCKED",
        "sha256_hash": sha_hex,
        "n_events": len(all_events),
        "n_agents_committed": len(agent_ids),
    }


def settle_draw(root: Path, draw_date: str, db_path: Path | None = None) -> dict[str, Any]:
    """
    18:35 Settlement:
      - Verifies SHA-256 commitment against actual XSMB draw in draws.parquet
      - Settles ALL 5 independent wallets (lo2_nhay / de2 / de3 / de_dan / xien) with negative credit borrowing
      - Recomputes EXACT Trọng tài v3 metrics (Fixed-Share EG weight update, delta_logloss_30d, paired_pvalue_all,
        lift_at_10_30d, rolling hit_rate_30d/all, and Event vs Normal Fisher p-value) from `daily_bot_probs` & `daily_allocations`
      - Advances persistent `bot_runtime_state` (YouTube frames, Martingale streak, Meta-Bot #19 self-learning memory)
    """
    invalidate_panel_cache()
    draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet").sort_values("draw_date").reset_index(drop=True)
    match = draws[draws["draw_date"] == draw_date]
    if match.empty:
        raise ValueError(f"Chưa có kết quả XSMB cho ngày {draw_date} trong draws.parquet. Hãy chạy update-daily trước.")

    t_dict = build_targets(match, include_xien2=False)
    y_cnt = t_dict["lo2_count"][0]
    y_any = (y_cnt > 0.5).astype(np.float64)
    y_de2 = t_dict["de2_onehot"][0]
    y_de3 = t_dict["de3_onehot"][0]
    gdb_str = str(match["gdb"].iloc[0])

    target_db = db_path or get_db_path(root)
    conn = connect_db(target_db)
    ensure_schema(conn)
    c_row = conn.execute("SELECT * FROM daily_commitments WHERE draw_date = ?", (draw_date,)).fetchone()
    if not c_row:
        conn.close()
        raise ValueError(f"Không tìm thấy phiên commitment đã khóa cho ngày {draw_date}.")
    if c_row["status"] == "REVEALED":
        conn.close()
        return {"draw_date": draw_date, "status": "ALREADY_REVEALED", "sha256_hash": c_row["sha256_hash"]}

    if not verify_commitment(c_row["payload_json"], c_row["sha256_hash"]):
        conn.close()
        raise RuntimeError(f"SHA-256 verification FAILED for {draw_date}! Commitment tampered.")

    mult_lo2 = ARENA_LO2_WIN_PER_POINT_CB / ARENA_LO2_POINT_CB          # 99k / 27k
    mult_de2 = ARENA_DE2_WIN_PER_UNIT_CB / ARENA_DE2_UNIT_CB            # 95
    mult_de3 = ARENA_DE3_WIN_PER_UNIT_CB / ARENA_DE3_UNIT_CB            # 900
    mult_de_dan = ARENA_DE_DAN_WIN_PER_UNIT_CB / ARENA_DE_DAN_UNIT_CB   # 95

    allocs = conn.execute("SELECT * FROM daily_allocations WHERE draw_date = ?", (draw_date,)).fetchall()
    pnl_by_target: dict[str, dict[str, float]] = {tk: {} for tk in ALL_TARGET_KINDS}
    stake_by_target: dict[str, dict[str, float]] = {tk: {} for tk in ALL_TARGET_KINDS}
    gross_by_target: dict[str, dict[str, float]] = {tk: {} for tk in ALL_TARGET_KINDS}
    hits_by_target: dict[str, dict[str, list[int]]] = {tk: {} for tk in ALL_TARGET_KINDS}
    win_picks_by_target: dict[str, dict[str, list[str]]] = {tk: {} for tk in ALL_TARGET_KINDS}
    all_picks_by_target: dict[str, dict[str, list[str]]] = {tk: {} for tk in ALL_TARGET_KINDS}
    reasons_by_target: dict[str, dict[str, list[str]]] = {tk: {} for tk in ALL_TARGET_KINDS}
    peer_lo2_picks: dict[str, list[str]] = {}

    for al in allocs:
        tk = str(al["target_kind"])
        aid_row = str(al["agent_id"])
        ns = str(al["number_str"])
        al_cb = float(al["alloc_cb"])
        al_reason = str(al["reasoning"] or "")
        win_tag = ""
        if tk == "lo2_nhay":
            num_i = int(ns)
            hc = int(round(float(y_cnt[num_i])))
            gross = al_cb * hc * mult_lo2
            peer_lo2_picks.setdefault(aid_row, []).append(ns.zfill(2)[-2:])
            if hc > 0:
                win_tag = f"{ns} (×{hc})"
        elif tk == "de2":
            num_i = int(ns)
            hc = int(y_de2[num_i] > 0.5)
            gross = al_cb * hc * mult_de2
            if hc > 0:
                win_tag = f"{ns} (1 ăn 95)"
        elif tk == "de3":
            num_i = int(ns)
            hc = int(y_de3[num_i] > 0.5)
            gross = al_cb * hc * mult_de3
            if hc > 0:
                win_tag = f"{ns} (1 ăn 900)"
        elif tk == "de_dan":
            num_i = int(ns)
            hc = int(y_de2[num_i] > 0.5)
            gross = al_cb * hc * mult_de_dan
            if hc > 0:
                win_tag = f"{ns} (Đề)"
        elif tk == "xien":
            hc, x_pay_mult = _score_xien_ticket(ns, y_any)
            gross = al_cb * hc * x_pay_mult
            if hc > 0:
                win_tag = f"{ns} (×{int(x_pay_mult)})"
        else:
            continue
        net = gross - al_cb
        conn.execute(
            "UPDATE daily_allocations SET hit_count = ?, gross_return_cb = ?, net_pnl_cb = ? WHERE id = ?",
            (hc, round(gross, 0), round(net, 0), al["id"]),
        )
        pnl_by_target[tk][aid_row] = pnl_by_target[tk].get(aid_row, 0.0) + net
        stake_by_target[tk][aid_row] = stake_by_target[tk].get(aid_row, 0.0) + al_cb
        gross_by_target[tk][aid_row] = gross_by_target[tk].get(aid_row, 0.0) + gross
        hits_by_target[tk].setdefault(aid_row, []).append(1 if hc > 0 else 0)
        all_picks_by_target[tk].setdefault(aid_row, []).append(ns)
        if win_tag:
            win_picks_by_target[tk].setdefault(aid_row, []).append(win_tag)
            if al_reason and len(reasons_by_target[tk].get(aid_row, [])) < 2:
                reasons_by_target[tk].setdefault(aid_row, []).append(al_reason)
        elif al_reason and not reasons_by_target[tk].get(aid_row):
            reasons_by_target[tk].setdefault(aid_row, []).append(al_reason)

    # --- EXACT Trọng tài v3 update from `daily_bot_probs` ---
    agent_ids = [am.agent_id for am in AGENT_CATALOG]
    prev_lbs = {
        tk: {r["agent_id"]: r for r in fetch_leaderboard(conn, target_kind=tk)}
        for tk in ALL_TARGET_KINDS
    }
    prob_rows_day = {
        str(r["agent_id"]): r["probs_json"]
        for r in conn.execute("SELECT agent_id, probs_json FROM daily_bot_probs WHERE draw_date = ?", (draw_date,)).fetchall()
    }
    expert_probs_list: list[np.ndarray] = []
    for aid in agent_ids:
        raw_p = prob_rows_day.get(aid)
        if raw_p:
            try:
                p_arr = np.asarray(json.loads(raw_p), dtype=np.float64)
                if p_arr.shape != (100,):
                    p_arr = np.full(100, EXACT_LOTO27_PRIOR, dtype=np.float64)
            except Exception:
                p_arr = np.full(100, EXACT_LOTO27_PRIOR, dtype=np.float64)
        else:
            p_arr = np.full(100, EXACT_LOTO27_PRIOR, dtype=np.float64)
        p_arr = np.clip(p_arr, 1e-4, 1.0 - 1e-4)
        expert_probs_list.append(p_arr)
        ll_val = float(binary_log_loss_mean(p_arr, y_any))
        h10_val = float(hit_at_k(p_arr, y_any, 10))
        conn.execute(
            "INSERT OR REPLACE INTO daily_bot_probs (draw_date, agent_id, probs_json, logloss, hit_at_10) VALUES (?, ?, ?, ?, ?)",
            (draw_date, aid, raw_p or json.dumps([round(float(v), 5) for v in p_arr]), round(ll_val, 7), round(h10_val, 5)),
        )

    # Restore Fixed-Share EG weights from previous settled day & step 1 exact day forward
    referee = FixedShareHedge(expert_names=agent_ids, eta=10.0, alpha_share=0.005, mode="eg", loss_kind="binary")
    prev_w = np.array(
        [max(1e-6, float(prev_lbs["lo2_nhay"].get(aid, {}).get("v3_weight", 1.0 / len(agent_ids)))) for aid in agent_ids],
        dtype=np.float64,
    )
    if float(prev_w.sum()) > 0.0:
        referee.weights = prev_w / float(prev_w.sum())
    referee.update(np.vstack(expert_probs_list), y_any)
    new_v3_weights = {aid: float(referee.weights[i]) for i, aid in enumerate(agent_ids)}

    # Load full settled logloss & hit@10 history per bot from `daily_bot_probs` (strictly <= draw_date)
    ll_hist_db: dict[str, list[float]] = {aid: [] for aid in agent_ids}
    h10_hist_db: dict[str, list[float]] = {aid: [] for aid in agent_ids}
    for r in conn.execute(
        "SELECT draw_date, agent_id, logloss, hit_at_10 FROM daily_bot_probs WHERE logloss IS NOT NULL AND draw_date <= ? ORDER BY draw_date ASC",
        (draw_date,),
    ).fetchall():
        aid_p = str(r["agent_id"])
        if aid_p in ll_hist_db:
            ll_hist_db[aid_p].append(float(r["logloss"]))
            h10_hist_db[aid_p].append(float(r["hit_at_10"] or 0.0))
    e0_ll_arr = np.asarray(ll_hist_db.get("bot_e0_random") or [0.55], dtype=np.float64)

    # Compute exact rolling 30d/all & Event-vs-Normal hit rates from settled `daily_allocations`
    for am in AGENT_CATALOG:
        aid = am.agent_id
        my_ll_arr = np.asarray(ll_hist_db.get(aid) or e0_ll_arr, dtype=np.float64)
        min_len = min(len(my_ll_arr), len(e0_ll_arr))
        if min_len >= 2:
            delta_ll_30 = float(np.mean(my_ll_arr[-min(30, min_len) :] - e0_ll_arr[-min(30, min_len) :]))
            p_all = 1.0 if aid == "bot_e0_random" else paired_logloss_pvalue(my_ll_arr[-min_len:], e0_ll_arr[-min_len:])
        else:
            delta_ll_30 = 0.0
            p_all = 1.0
        my_h10 = h10_hist_db.get(aid) or []
        lift10_30 = lift_at_k(float(np.mean(my_h10[-30:])), EXACT_LOTO27_PRIOR) if my_h10 else 1.0

        # Exact Lô 2 số rolling stats from daily_allocations (strictly settled <= draw_date)
        lo_rows = conn.execute(
            """
            SELECT draw_date, hit_count, is_event_surge
            FROM daily_allocations
            WHERE agent_id = ? AND target_kind = 'lo2_nhay' AND hit_count IS NOT NULL AND draw_date <= ?
            ORDER BY draw_date ASC
            """,
            (aid, draw_date),
        ).fetchall()
        by_day_lo: dict[str, list[tuple[int, int]]] = {}
        for lr in lo_rows:
            by_day_lo.setdefault(str(lr["draw_date"]), []).append((1 if int(lr["hit_count"]) > 0 else 0, int(lr["is_event_surge"] or 0)))
        lo_days_sorted = sorted(by_day_lo.keys())
        tot_h = sum(h for d in lo_days_sorted for h, _ in by_day_lo[d])
        tot_tr = sum(len(by_day_lo[d]) for d in lo_days_sorted)
        last30_d = lo_days_sorted[-30:]
        h30 = sum(h for d in last30_d for h, _ in by_day_lo[d])
        tr30 = sum(len(by_day_lo[d]) for d in last30_d)
        ev_h = sum(h for d in lo_days_sorted for h, is_s in by_day_lo[d] if is_s)
        ev_tr = sum(1 for d in lo_days_sorted for _, is_s in by_day_lo[d] if is_s)
        ev_days = sum(1 for d in lo_days_sorted if any(is_s for _, is_s in by_day_lo[d]))
        nm_h = sum(h for d in lo_days_sorted for h, is_s in by_day_lo[d] if not is_s)
        nm_tr = sum(1 for d in lo_days_sorted for _, is_s in by_day_lo[d] if not is_s)

        hr_all_lo = (tot_h / tot_tr) if tot_tr > 0 else float(prev_lbs["lo2_nhay"].get(aid, {}).get("hit_rate_all", 0.0))
        hr_30_lo = (h30 / tr30) if tr30 > 0 else hr_all_lo
        hr_ev_lo = (ev_h / ev_tr) if ev_tr > 0 else 0.0
        hr_nm_lo = (nm_h / nm_tr) if nm_tr > 0 else hr_all_lo
        ev_p_lo = _event_vs_normal_pvalue(ev_h, ev_tr, nm_h, nm_tr)

        for tk in ALL_TARGET_KINDS:
            prev = prev_lbs[tk].get(aid, {})
            cur_cb = float(prev.get("ending_cb", 10_000_000.0))
            init_cb = float(prev.get("initial_cb", 10_000_000.0))
            if tk == "lo2_nhay":
                peak_cb = max(init_cb, float(prev.get("peak_cb", init_cb)), cur_cb)
            else:
                pk_row = conn.execute(
                    "SELECT MAX(ending_cb) AS mx FROM daily_portfolio WHERE agent_id = ? AND target_kind = ? AND draw_date < ?",
                    (aid, tk, draw_date),
                ).fetchone()
                hist_peak = float(pk_row["mx"]) if pk_row and pk_row["mx"] is not None else init_cb
                peak_cb = max(init_cb, hist_peak, cur_cb)
            max_dd = float(prev.get("max_drawdown", 0.0))
            b_date = prev.get("bankrupt_date")

            d_pnl = pnl_by_target[tk].get(aid, 0.0)
            new_cb = cur_cb + d_pnl  # allows negative credit borrowing
            peak_cb = max(peak_cb, new_cb)
            dd = (peak_cb - new_cb) / max(peak_cb, init_cb, 1e-9)
            max_dd = max(max_dd, dd)
            st = "DEBT" if new_cb < 0.0 else "ACTIVE"
            if new_cb < 0.0 and b_date is None:
                b_date = draw_date
            cum_roi = (new_cb - init_cb) / max(init_cb, 1.0)

            if tk == "lo2_nhay":
                ref_lbl = _classify_referee_label(
                    aid, st, cum_roi, p_all, delta_ll_30, max(tot_tr, 30), ending_cb=new_cb
                )
                conn.execute(
                    "UPDATE agents SET current_cb = ?, peak_cb = ?, max_drawdown = ?, status = ?, bankrupt_date = ? WHERE agent_id = ?",
                    (round(new_cb, 0), round(peak_cb, 0), round(max_dd, 6), st, b_date, aid),
                )
                w_val = new_v3_weights[aid]
                d_ll_val, p_val, lift_val = delta_ll_30, p_all, lift10_30
                h30_val, hall_val, hnm_val, hev_val, evd_val, evp_val = (
                    hr_30_lo, hr_all_lo, hr_nm_lo, hr_ev_lo, ev_days, ev_p_lo
                )
            else:
                # Secondary wallets: compute exact 30d hit rate from daily_allocations
                tk_rows = conn.execute(
                    """
                    SELECT draw_date, MAX(CASE WHEN hit_count > 0 THEN 1 ELSE 0 END) AS day_hit,
                           SUM(CASE WHEN hit_count > 0 THEN 1 ELSE 0 END) AS sum_hit, COUNT(*) AS cnt_tr
                    FROM daily_allocations
                    WHERE agent_id = ? AND target_kind = ? AND hit_count IS NOT NULL AND draw_date <= ?
                    GROUP BY draw_date ORDER BY draw_date ASC
                    """,
                    (aid, tk, draw_date),
                ).fetchall()
                if tk == "xien":
                    th = sum(int(r["sum_hit"]) for r in tk_rows)
                    ttr = sum(int(r["cnt_tr"]) for r in tk_rows)
                    th30 = sum(int(r["sum_hit"]) for r in tk_rows[-30:])
                    ttr30 = sum(int(r["cnt_tr"]) for r in tk_rows[-30:])
                    hall_val = (th / ttr) if ttr > 0 else 0.0
                    h30_val = (th30 / ttr30) if ttr30 > 0 else hall_val
                else:
                    hall_val = float(np.mean([int(r["day_hit"]) for r in tk_rows])) if tk_rows else 0.0
                    h30_val = float(np.mean([int(r["day_hit"]) for r in tk_rows[-30:]])) if tk_rows else hall_val

                w_val = new_v3_weights[aid]
                d_ll_val, p_val = 0.0, 1.0
                hnm_val, hev_val, evd_val, evp_val = hall_val, 0.0, 0, 1.0
                if tk == "de2":
                    lift_val = round(hall_val / 0.01, 4) if tk_rows else 1.0
                    ref_lbl = f"Vay âm Đề ({new_cb:,.0f} cb)" if new_cb < 0.0 else "Đề 2 số (00–99 · 1k ăn 95k)"
                elif tk == "de3":
                    lift_val = round(hall_val / 0.001, 4) if tk_rows else 1.0
                    ref_lbl = f"Vay âm 3 càng ({new_cb:,.0f} cb)" if new_cb < 0.0 else "3 càng Đề (000–999 · 1k ăn 900k)"
                elif tk == "de_dan":
                    lift_val = round(hall_val / 0.12, 4) if tk_rows else 1.0
                    ref_lbl = f"Vay âm Dàn Đề ({new_cb:,.0f} cb)" if new_cb < 0.0 else "Dàn Đề 8–20 số (1k ăn 95k)"
                else:
                    lift_val = round(hall_val / 0.055, 4) if tk_rows else 1.0
                    ref_lbl = f"Vay âm Xiên ({new_cb:,.0f} cb)" if new_cb < 0.0 else "Xiên 2 (1 ăn 17) & Xiên 3 (1 ăn 65)"

            conn.execute(
                """
                INSERT OR REPLACE INTO daily_portfolio (
                    draw_date, agent_id, target_kind, ending_cb, daily_pnl_cb, cumulative_roi,
                    max_drawdown, v3_weight, delta_logloss_30d, paired_pvalue_all, lift_at_10_30d,
                    hit_rate_30d, hit_rate_all, normal_hit_rate, event_hit_rate,
                    event_days_count, event_vs_normal_p, referee_label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draw_date,
                    aid,
                    tk,
                    round(new_cb, 0),
                    round(d_pnl, 0),
                    round(cum_roi, 6),
                    round(max_dd, 6),
                    round(w_val, 6),
                    round(d_ll_val, 7),
                    round(float(p_val), 5),
                    round(float(lift_val), 4),
                    round(h30_val, 5),
                    round(hall_val, 5),
                    round(hnm_val, 5),
                    round(hev_val, 5),
                    int(evd_val),
                    round(evp_val, 5),
                    ref_lbl,
                ),
            )

    # Record winning days into `win_day_journal` & build 5-target peer outcomes for Bot #20 (v2All)
    evs_day = fetch_daily_events(conn, draw_date)
    active_ev_day = [str(e["event_code"]) for e in evs_day]
    ev_compact_day = [
        {"code": str(e["event_code"]), "title": str(e["title"]), "detail": str(e.get("detail", ""))[:140]}
        for e in evs_day
    ]
    ev_compact_json_day = json.dumps(ev_compact_day, ensure_ascii=False)
    conn.execute("DELETE FROM win_day_journal WHERE draw_date = ?", (draw_date,))
    peer_target_outcomes_live: dict[str, dict[str, dict[str, Any]]] = {tk: {} for tk in ALL_TARGET_KINDS}

    for tk in ALL_TARGET_KINDS:
        for aid in agent_ids:
            st_c = stake_by_target[tk].get(aid, 0.0)
            gr_c = gross_by_target[tk].get(aid, 0.0)
            pn_c = pnl_by_target[tk].get(aid, 0.0)
            wp_list = win_picks_by_target[tk].get(aid, [])
            ap_list = all_picks_by_target[tk].get(aid, [])
            r_sum = " | ".join(reasons_by_target[tk].get(aid, []))[:260]
            roi_d = (pn_c / max(st_c, 1.0)) * 100.0
            won_d = (pn_c > 0.0) and (len(wp_list) > 0)
            peer_target_outcomes_live[tk][aid] = {
                "stake_cb": round(st_c, 0),
                "pnl_cb": round(pn_c, 0),
                "won": won_d,
                "roi_pct": round(roi_d, 1),
                "winning_picks": wp_list,
                "reasoning": r_sum[:180],
            }
            if won_d:
                prev_w = conn.execute(
                    "SELECT MAX(draw_date) AS prev_d FROM win_day_journal WHERE agent_id = ? AND target_kind = ? AND draw_date < ?",
                    (aid, tk, draw_date),
                ).fetchone()
                if prev_w and prev_w["prev_d"]:
                    gap_row = conn.execute(
                        "SELECT COUNT(DISTINCT draw_date) AS c FROM daily_portfolio WHERE target_kind = 'lo2_nhay' AND draw_date > ? AND draw_date < ?",
                        (str(prev_w["prev_d"]), draw_date),
                    ).fetchone()
                    gap_before = int(gap_row["c"]) if gap_row else 0
                else:
                    gap_row = conn.execute(
                        "SELECT COUNT(DISTINCT draw_date) AS c FROM daily_portfolio WHERE target_kind = 'lo2_nhay' AND draw_date < ?",
                        (draw_date,),
                    ).fetchone()
                    gap_before = int(gap_row["c"]) if gap_row else 0
                is_bw = 1 if _is_big_win_day(tk, pn_c, st_c, True) else 0
                conn.execute(
                    """
                    INSERT OR REPLACE INTO win_day_journal (
                        draw_date, agent_id, target_kind, stake_cb, gross_return_cb, net_pnl_cb,
                        roi_day_pct, is_big_win, actual_gdb, winning_picks_json, all_picks_json,
                        reasoning_summary, active_events_json, days_gap_before_win
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        draw_date,
                        aid,
                        tk,
                        round(st_c, 0),
                        round(gr_c, 0),
                        round(pn_c, 0),
                        round(roi_d, 1),
                        is_bw,
                        gdb_str,
                        json.dumps(wp_list, ensure_ascii=False),
                        json.dumps(ap_list, ensure_ascii=False),
                        r_sum,
                        ev_compact_json_day,
                        gap_before,
                    ),
                )

    # Advance persistent `bot_runtime_state` (YouTube frames, Martingale, Bot #19 v1 & Bot #20 v2All)
    cur_runtime = load_bot_runtime_states(conn)
    next_runtime = advance_runtime_state_on_settle(
        db_states=cur_runtime,
        draw_date=draw_date,
        y_loto_any_day=y_any,
        peer_picks_by_agent=peer_lo2_picks,
        active_event_codes=active_ev_day,
        martingale_pnl_cb=pnl_by_target["lo2_nhay"].get("bot_martingale"),
        peer_target_outcomes=peer_target_outcomes_live,
    )
    save_bot_runtime_states(conn, draw_date, next_runtime)

    now_iso = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        "UPDATE daily_commitments SET status = 'REVEALED', revealed_at = ? WHERE draw_date = ?",
        (now_iso, draw_date),
    )
    conn.commit()

    lb_new = fetch_leaderboard(conn, target_kind="lo2_nhay")
    router = GeminiRouter(root)
    comm = generate_daily_commentary_llm(router, draw_date, lb_new, evs_day, draw_gdb=gdb_str)
    conn.execute(
        """
        INSERT OR REPLACE INTO daily_commentaries (draw_date, created_at, provider, model_used, headline, summary_md, highlights_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            draw_date,
            now_iso,
            comm["provider"],
            comm["model_used"],
            comm["headline"],
            comm["summary_md"],
            json.dumps(comm["highlights"], ensure_ascii=False),
        ),
    )
    conn.commit()
    conn.close()

    return {
        "draw_date": draw_date,
        "status": "REVEALED",
        "sha256_verified": True,
        "gdb": gdb_str,
        "v3_weights_updated": True,
        "runtime_state_updated": True,
        "targets_settled": list(ALL_TARGET_KINDS),
        "commentary_headline": comm["headline"],
        "model_used": comm["model_used"],
    }
