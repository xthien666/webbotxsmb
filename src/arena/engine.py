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
    ARENA_LO2_POINT_CB,
    ARENA_LO2_WIN_PER_POINT_CB,
    ArenaBotCouncil,
    compute_de2_stake,
    compute_de3_stake,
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
)
from src.arena.events_detector import (
    DetectedEvent,
    detect_indata_events_for_day,
    fetch_external_daily_events,
    find_causal_bridge_streaks,
)
from src.arena.llm_service import GeminiRouter, generate_daily_commentary_llm
from src.arena.rule_dsl import get_cached_full_panel, invalidate_panel_cache
from src.data.events import build_events_table
from src.data.schema import EXACT_LOTO27_PRIOR, WEEKDAY_TO_STATION, WEEKDAY_VI
from src.evaluation.metrics import hit_at_k, lift_at_k, paired_logloss_pvalue
from src.features.builder import build_feature_panel
from src.meta.fixed_share import FixedShareHedge, binary_log_loss_mean
from src.strategy.ev_kelly import PayoutSpec
from src.targets.definitions import build_targets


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
    mult_de2 = ARENA_DE2_WIN_PER_UNIT_CB / ARENA_DE2_UNIT_CB   # 95.0 (1.000 cb ăn 95.000 cb)
    mult_de3 = ARENA_DE3_WIN_PER_UNIT_CB / ARENA_DE3_UNIT_CB   # 900.0 (1.000 cb ăn 900.000 cb)

    council = ArenaBotCouncil(initial_cb=initial_cb, payout_spec_lo2=payout_lo2, root=root)
    council.warmup(X, lo2_any, lo2_count, de3_onehot, meta, start_idx)

    # Active referee Fixed-Share EG across all 10 deterministic bots + E0
    referee = FixedShareHedge(expert_names=agent_ids, eta=10.0, alpha_share=0.005, mode="eg", loss_kind="binary")

    # Per-agent running state across primary lo2_nhay and secondary de2 / de3
    bankrolls = {aid: float(initial_cb) for aid in agent_ids}
    peaks = {aid: float(initial_cb) for aid in agent_ids}
    max_dds = {aid: 0.0 for aid in agent_ids}
    statuses = {aid: "ACTIVE" for aid in agent_ids}
    bankrupt_dates: dict[str, str | None] = {aid: None for aid in agent_ids}

    # Separate independent wallets & loss streaks across all 3 targets (lo2_nhay / de2 / de3)
    lo2_streaks = {aid: 0 for aid in agent_ids}
    de2_cb = {aid: float(initial_cb) for aid in agent_ids}
    de2_peak = {aid: float(initial_cb) for aid in agent_ids}
    de2_dd = {aid: 0.0 for aid in agent_ids}
    de2_streaks = {aid: 0 for aid in agent_ids}
    de3_cb = {aid: float(initial_cb) for aid in agent_ids}
    de3_peak = {aid: float(initial_cb) for aid in agent_ids}
    de3_dd = {aid: 0.0 for aid in agent_ids}
    de3_streaks = {aid: 0 for aid in agent_ids}

    # Rolling histories for v3 referee metrics
    ll_hist: dict[str, list[float]] = {aid: [] for aid in agent_ids}
    h10_hist: dict[str, list[float]] = {aid: [] for aid in agent_ids}
    pick_hits_hist: dict[str, list[tuple[int, int, bool]]] = {aid: [] for aid in agent_ids}  # (hits, trials, is_surge)
    de2_hits_hist: dict[str, list[int]] = {aid: [] for aid in agent_ids}
    de3_hits_hist: dict[str, list[int]] = {aid: [] for aid in agent_ids}

    alloc_rows: list[tuple[Any, ...]] = []
    event_rows: list[tuple[Any, ...]] = []
    commit_rows: list[tuple[Any, ...]] = []
    port_rows: list[tuple[Any, ...]] = []
    board_rows: list[tuple[Any, ...]] = []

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
            ll_hist[aid].append(day_losses[idx_a])
            h10_hist[aid].append(hit_at_k(decisions[aid]["probs_loto27"], y_any_t, 10))
        e0_ll = np.asarray(ll_hist["bot_e0_random"], dtype=np.float64)

        mart_pnl: float | None = None
        for idx_a, aid in enumerate(agent_ids):
            dec = decisions[aid]

            day_pnl = 0.0
            day_hits_bin = 0
            day_trials = len(dec["allocations"])
            for al in dec["allocations"]:
                num_i = int(al["number_str"])
                hc = int(round(float(y_cnt_t[num_i])))
                gross = float(al["alloc_cb"]) * hc * mult_lo2
                pnl = gross - float(al["alloc_cb"])
                day_pnl += pnl
                if hc > 0:
                    day_hits_bin += 1
                if t >= n_total - 60:
                    alloc_rows.append(
                        (
                            d_str,
                            aid,
                            "lo2_nhay",
                            al["number_str"],
                            float(al["alloc_cb"]),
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

            # Save daily de2 & de3 snapshots for last 30 days (for clean 15-day history) + weekly earlier (for equity curve)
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

        # Update referee & council AFTER observing day t outcome
        referee.update(expert_probs, y_any_t)
        council.update_after_draw(y_any_t, y_cnt_t, y_de3_t, meta_row, t, martingale_pnl_cb=mart_pnl)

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
    for aid in agent_ids:
        conn.execute(
            """
            UPDATE agents SET current_cb = ?, peak_cb = ?, max_drawdown = ?, status = ?, bankrupt_date = ?
            WHERE agent_id = ?
            """,
            (round(bankrolls[aid], 0), round(peaks[aid], 0), round(max_dds[aid], 6), statuses[aid], bankrupt_dates[aid], aid),
        )
    conn.commit()

    # Generate daily commentary for latest settled draw
    last_date = str(draws["draw_date"].iloc[-1])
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
      - Detects all 8 in-data events (<= last draw) + causal bridge streaks
      - Fetches public RSS + Open-Meteo Hanoi weather + lunar date + any custom user events
      - Runs all 11 Bots (including live bot_event_llm via Gemini lite tier)
      - Computes SHA-256 commitment hash and stores as status='LOCKED'
    """
    target_db = db_path or get_db_path(root)
    if not target_db.exists():
        seed_historical_arena(root, n_days=365, db_path=target_db)

    draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet").sort_values("draw_date").reset_index(drop=True)
    last_date_str = str(draws["draw_date"].iloc[-1])
    next_dt = datetime.strptime(last_date_str, "%Y-%m-%d").date() + timedelta(days=1)
    target_date = for_date or next_dt.strftime("%Y-%m-%d")
    wd = datetime.strptime(target_date, "%Y-%m-%d").date().weekday()

    # Build strictly causal extended panel by appending a placeholder row for target_date
    placeholder = draws.iloc[-1].copy()
    placeholder["draw_date"] = target_date
    placeholder["weekday"] = wd
    placeholder["weekday_vi"] = WEEKDAY_VI[wd]
    placeholder["station"] = WEEKDAY_TO_STATION[wd]
    placeholder["regime_id"] = "pneumatic_2017plus"
    draws_ext = pd.concat([draws, pd.DataFrame([placeholder])], ignore_index=True)
    events_ext = build_events_table(draws_ext)

    X_base, y_loto_any, _, base_names, meta_ext = build_feature_panel(draws_ext, events_ext)
    X_br, br_names = build_extended_bridge_features(draws_ext)
    X_ext = np.concatenate([X_base, X_br], axis=-1)
    feat_names = base_names + br_names
    feat_idx = {nm: i for i, nm in enumerate(feat_names)}
    t_dict = build_targets(draws_ext, include_xien2=False)

    next_idx = len(draws_ext) - 1
    meta_row = meta_ext.iloc[next_idx]

    conn = connect_db(target_db)
    # Read current bankrolls & statuses from DB
    ag_rows = conn.execute("SELECT agent_id, current_cb, status, initial_cb FROM agents").fetchall()
    bankrolls = {r["agent_id"]: float(r["current_cb"]) for r in ag_rows}
    statuses = {r["agent_id"]: str(r["status"]) for r in ag_rows}
    initial_cb = float(ag_rows[0]["initial_cb"]) if ag_rows else 10_000_000.0

    # Read any custom user events injected for target_date
    custom_rows = conn.execute(
        "SELECT title, detail FROM custom_user_events WHERE draw_date = ? ORDER BY id DESC",
        (target_date,),
    ).fetchall()

    # Detect all events strictly <= t-1 + external live events + custom events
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

    council = ArenaBotCouncil(initial_cb=initial_cb, root=root)
    council.warmup(X_ext, y_loto_any, t_dict["lo2_count"], t_dict["de3_onehot"], meta_ext, next_idx)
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
            "predicted_prizes": predicted_boards[aid]["prizes"],
        }
        for aid in agent_ids
    ]
    nonce = generate_nonce()
    canonical, sha_hex = build_commitment_payload(target_date, nonce, entries_for_hash)
    now_iso = datetime.now().isoformat(timespec="seconds")

    ensure_schema(conn)
    # Replace any existing LOCKED commitment for target_date (never overwrite REVEALED!)
    existing = conn.execute("SELECT status FROM daily_commitments WHERE draw_date = ?", (target_date,)).fetchone()
    if existing and existing["status"] == "REVEALED":
        conn.close()
        raise RuntimeError(f"Commitment for {target_date} is already REVEALED and immutable.")

    conn.execute("DELETE FROM daily_events WHERE draw_date = ?", (target_date,))
    conn.execute("DELETE FROM daily_allocations WHERE draw_date = ?", (target_date,))
    conn.execute("DELETE FROM daily_predicted_boards WHERE draw_date = ?", (target_date,))

    for ev in all_events:
        conn.execute(
            "INSERT INTO daily_events (draw_date, event_code, source_kind, title, detail, affected_numbers_json, severity) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (target_date, ev.event_code, ev.source_kind, ev.title, ev.detail, json.dumps(ev.affected_numbers, ensure_ascii=False), ev.severity),
        )

    # Separate de2 & de3 bankrolls so each category allocates from its own portfolio
    de2_lb_map = {r["agent_id"]: float(r["ending_cb"]) for r in fetch_leaderboard(conn, target_kind="de2")}
    de3_lb_map = {r["agent_id"]: float(r["ending_cb"]) for r in fetch_leaderboard(conn, target_kind="de3")}
    cat_map = {am.agent_id: am.category for am in AGENT_CATALOG}

    for aid in agent_ids:
        dec = decisions[aid]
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
        # Separate Đề 2 số (00-99, 1.000 cb ăn 95.000 cb) — always active, borrows negative credit & scales up to recover
        d2_nav = de2_lb_map.get(aid, initial_cb)
        d2_st = de2_streaks.get(aid, 0)
        d2_stake, d2_mult_used = compute_de2_stake(d2_nav, initial_cb, d2_st)
        d2_extra = (
            f" · đang vay âm quỹ Đề ({d2_nav:,.0f} cb), tăng cược gỡ ×{d2_mult_used:.2f} (trượt {d2_st} kỳ)"
            if d2_nav < 0.0
            else (f" · tăng cược gỡ ×{d2_mult_used:.2f} (trượt {d2_st} kỳ)" if d2_mult_used > 1.05 else "")
        )
        d2_reason = (
            f"Bạch thủ Đề 2 số (2 số cuối G.ĐB, 00–99) theo {cat_map[aid]} — đặt {d2_stake:,.0f} cb (1k ăn 95k){d2_extra}."
        )
        conn.execute(
            """
            INSERT INTO daily_allocations (
                draw_date, agent_id, target_kind, number_str, alloc_cb, hit_count,
                gross_return_cb, net_pnl_cb, prob_est, is_event_surge, event_tags, reasoning
            ) VALUES (?, ?, 'de2', ?, ?, NULL, NULL, NULL, 0.01, ?, ?, ?)
            """,
            (target_date, aid, dec["de2_pick"], d2_stake, int(dec["is_event_surge"]), str(dec["event_tags"]), d2_reason),
        )
        # Separate 3 càng Đề (000-999, 1.000 cb ăn 900.000 cb) — always active, borrows negative credit & scales up to recover
        d3_nav = de3_lb_map.get(aid, initial_cb)
        d3_st = de3_streaks.get(aid, 0)
        d3_stake, d3_mult_used = compute_de3_stake(d3_nav, initial_cb, d3_st)
        d3_extra = (
            f" · đang vay âm quỹ 3 càng ({d3_nav:,.0f} cb), tăng cược gỡ ×{d3_mult_used:.2f} (trượt {d3_st} kỳ)"
            if d3_nav < 0.0
            else (f" · tăng cược gỡ ×{d3_mult_used:.2f} (trượt {d3_st} kỳ)" if d3_mult_used > 1.05 else "")
        )
        d3_reason = (
            f"Bạch thủ 3 càng Đề (3 số cuối G.ĐB, 000–999) ghép lồng trăm + Đề {dec['de2_pick']} — đặt {d3_stake:,.0f} cb (1k ăn 900k){d3_extra}."
        )
        conn.execute(
            """
            INSERT INTO daily_allocations (
                draw_date, agent_id, target_kind, number_str, alloc_cb, hit_count,
                gross_return_cb, net_pnl_cb, prob_est, is_event_surge, event_tags, reasoning
            ) VALUES (?, ?, 'de3', ?, ?, NULL, NULL, NULL, 0.001, ?, ?, ?)
            """,
            (target_date, aid, dec["de3_pick"], d3_stake, int(dec["is_event_surge"]), str(dec["event_tags"]), d3_reason),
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
    18:35 Settlement: verify SHA-256 commitment against actual XSMB draw in draws.parquet,
    mark commitment REVEALED, settle cb PnL, check bankruptcy, and write daily commentary.
    """
    invalidate_panel_cache()
    draws = pd.read_parquet(root / "data" / "processed" / "draws.parquet").sort_values("draw_date").reset_index(drop=True)
    match = draws[draws["draw_date"] == draw_date]
    if match.empty:
        raise ValueError(f"Chưa có kết quả XSMB cho ngày {draw_date} trong draws.parquet. Hãy chạy update-daily trước.")

    t_dict = build_targets(match, include_xien2=False)
    y_cnt = t_dict["lo2_count"][0]
    y_de2 = t_dict["de2_onehot"][0]
    y_de3 = t_dict["de3_onehot"][0]
    gdb_str = str(match["gdb"].iloc[0])

    target_db = db_path or get_db_path(root)
    conn = connect_db(target_db)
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

    mult_lo2 = ARENA_LO2_WIN_PER_POINT_CB / ARENA_LO2_POINT_CB  # 99.000 / 27.000
    mult_de2 = ARENA_DE2_WIN_PER_UNIT_CB / ARENA_DE2_UNIT_CB    # 95.000 / 1.000 = 95
    mult_de3 = ARENA_DE3_WIN_PER_UNIT_CB / ARENA_DE3_UNIT_CB    # 900.000 / 1.000 = 900
    allocs = conn.execute("SELECT * FROM daily_allocations WHERE draw_date = ?", (draw_date,)).fetchall()
    pnl_by_target: dict[str, dict[str, float]] = {"lo2_nhay": {}, "de2": {}, "de3": {}}
    hits_by_target: dict[str, dict[str, list[int]]] = {"lo2_nhay": {}, "de2": {}, "de3": {}}

    for al in allocs:
        tk = str(al["target_kind"])
        num_i = int(al["number_str"])
        if tk == "lo2_nhay":
            hc = int(round(float(y_cnt[num_i])))
            gross = float(al["alloc_cb"]) * hc * mult_lo2
        elif tk == "de2":
            hc = int(y_de2[num_i] > 0.5)
            gross = float(al["alloc_cb"]) * hc * mult_de2
        else:
            hc = int(y_de3[num_i] > 0.5)
            gross = float(al["alloc_cb"]) * hc * mult_de3
        net = gross - float(al["alloc_cb"])
        conn.execute(
            "UPDATE daily_allocations SET hit_count = ?, gross_return_cb = ?, net_pnl_cb = ? WHERE id = ?",
            (hc, round(gross, 0), round(net, 0), al["id"]),
        )
        if tk in pnl_by_target:
            aid_row = str(al["agent_id"])
            pnl_by_target[tk][aid_row] = pnl_by_target[tk].get(aid_row, 0.0) + net
            hits_by_target[tk].setdefault(aid_row, []).append(1 if hc > 0 else 0)

    # Settle ALL 3 independent wallets (lo2_nhay / de2 / de3) allowing negative credit borrowing (no 0 clamp!)
    prev_lbs = {
        tk: {r["agent_id"]: r for r in fetch_leaderboard(conn, target_kind=tk)}
        for tk in ("lo2_nhay", "de2", "de3")
    }
    for am in AGENT_CATALOG:
        aid = am.agent_id
        for tk in ("lo2_nhay", "de2", "de3"):
            prev = prev_lbs[tk].get(aid, {})
            cur_cb = float(prev.get("ending_cb", 10_000_000.0))
            init_cb = float(prev.get("initial_cb", 10_000_000.0))
            peak_cb = max(init_cb, float(prev.get("peak_cb", init_cb)), cur_cb)
            max_dd = float(prev.get("max_drawdown", 0.0))
            b_date = prev.get("bankrupt_date")

            d_pnl = pnl_by_target[tk].get(aid, 0.0)
            new_cb = cur_cb + d_pnl  # allows negative balance (credit borrowing!)
            peak_cb = max(peak_cb, new_cb)
            dd = (peak_cb - new_cb) / max(peak_cb, init_cb, 1e-9)
            max_dd = max(max_dd, dd)
            st = "DEBT" if new_cb < 0.0 else "ACTIVE"
            if new_cb < 0.0 and b_date is None:
                b_date = draw_date

            cum_roi = (new_cb - init_cb) / max(init_cb, 1.0)
            day_hr = (
                float(np.mean(hits_by_target[tk][aid]))
                if aid in hits_by_target[tk]
                else float(prev.get("hit_rate_30d", 0.0))
            )
            if tk == "lo2_nhay":
                ref_lbl = _classify_referee_label(
                    aid,
                    st,
                    cum_roi,
                    float(prev.get("paired_pvalue_all", 1.0)),
                    float(prev.get("delta_logloss_30d", 0.0)),
                    30,
                    ending_cb=new_cb,
                )
                conn.execute(
                    "UPDATE agents SET current_cb = ?, peak_cb = ?, max_drawdown = ?, status = ?, bankrupt_date = ? WHERE agent_id = ?",
                    (round(new_cb, 0), round(peak_cb, 0), round(max_dd, 6), st, b_date, aid),
                )
            elif tk == "de2":
                ref_lbl = f"Vay âm Đề ({new_cb:,.0f} cb)" if new_cb < 0.0 else "Đề 2 số (00–99 · 1k ăn 95k)"
            else:
                ref_lbl = f"Vay âm 3 càng ({new_cb:,.0f} cb)" if new_cb < 0.0 else "3 càng Đề (000–999 · 1k ăn 900k)"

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
                    float(prev.get("v3_weight", 1.0 / len(AGENT_CATALOG))),
                    float(prev.get("delta_logloss_30d", 0.0)),
                    float(prev.get("paired_pvalue_all", 1.0)),
                    float(prev.get("lift_at_10_30d", 1.0)),
                    round(day_hr, 5),
                    float(prev.get("hit_rate_all", day_hr)),
                    float(prev.get("normal_hit_rate", day_hr)),
                    float(prev.get("event_hit_rate", 0.0)),
                    int(prev.get("event_days_count", 0)),
                    float(prev.get("event_vs_normal_p", 1.0)),
                    ref_lbl,
                ),
            )

    now_iso = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        "UPDATE daily_commitments SET status = 'REVEALED', revealed_at = ? WHERE draw_date = ?",
        (now_iso, draw_date),
    )
    conn.commit()

    lb_new = fetch_leaderboard(conn, target_kind="lo2_nhay")
    evs_day = fetch_daily_events(conn, draw_date)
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
        "commentary_headline": comm["headline"],
        "model_used": comm["model_used"],
    }
