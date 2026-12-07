"""Unit tests for causal 8 in-data events, 19 Arena Bots (11 Core + 7 YouTube Hybrid + 1 Meta-Adaptive), 5 wallets, and persistent state."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.arena.agents import (
    AGENT_CATALOG,
    ArenaBotCouncil,
    advance_runtime_state_on_settle,
    compute_de2_stake,
    compute_de3_stake,
    compute_de_dan_stake,
    compute_xien_stake,
)
from src.arena.events_detector import detect_indata_events_for_day, find_causal_bridge_streaks
from src.arena.rule_dsl import get_cached_full_panel


def test_19_agents_produce_valid_probs_5_wallets_and_causal_events() -> None:
    root = Path(__file__).resolve().parents[1]
    panel = get_cached_full_panel(root)
    X = panel["X"]
    feat_idx = panel["feat_idx"]
    meta = panel["meta"]
    draws = panel["draws"]
    idx = len(draws) - 5

    streaks = find_causal_bridge_streaks(draws, idx, lookback=45, min_streak=3)
    events = detect_indata_events_for_day(X[idx], feat_idx, meta.iloc[idx], idx, bridge_streak_numbers=streaks)
    assert isinstance(events, list)

    council = ArenaBotCouncil(initial_cb=10_000_000.0, root=root)
    council.warmup(X, panel["lo2_any"], panel["lo2_count"], panel["de3_onehot"], meta, idx)
    bankrolls = {a.agent_id: 10_000_000.0 for a in AGENT_CATALOG}
    statuses = {a.agent_id: "ACTIVE" for a in AGENT_CATALOG}

    decs = council.decide_all_bots(
        X[idx], feat_idx, meta.iloc[idx], idx, bankrolls, statuses, events, streaks, include_live_llm_bot=False
    )
    assert len(AGENT_CATALOG) == 20
    assert len(decs) == 20
    yt_ids = [a.agent_id for a in AGENT_CATALOG if a.agent_id.startswith("bot_yt_")]
    assert len(yt_ids) == 7
    assert "bot_meta_adaptive" in decs
    assert "bot_meta_v2all" in decs

    for am in AGENT_CATALOG:
        dec = decs[am.agent_id]
        p = dec["probs_loto27"]
        assert p.shape == (100,)
        assert np.all(np.isfinite(p))
        assert np.all((p > 0.0) & (p < 1.0))
        assert len(dec["allocations"]) >= 3  # NO bot ever stands aside!
        assert sum(a["alloc_cb"] for a in dec["allocations"]) >= 81_000.0
        assert len(dec["de2_pick"]) == 2
        assert len(dec["de3_pick"]) == 3
        assert dec["de3_pick"].endswith(dec["de2_pick"])
        # Wallet 4: Dàn Đề 8-20 số
        dan = dec["de_dan_picks"]
        assert 8 <= len(dan) <= 20
        assert len(set(dan)) == len(dan)
        assert all(len(s) == 2 and s.isdigit() for s in dan)
        # Wallet 5: Xiên 2 & Xiên 3
        xien = dec["xien_picks"]
        assert len(xien) >= 2
        kinds = {t["kind"] for t in xien}
        assert "xien2" in kinds and "xien3" in kinds
        for t in xien:
            parts = str(t["ticket"]).split("-")
            assert len(parts) in (2, 3) and len(set(parts)) == len(parts)

    # Verify @SCHUYNHDUC1 Layer-1 rule avoids bad cluster {49, 53, 13, 31, 29, 92} AND never pairs mirror AB-BA in Xiên
    hd_nums = {a["number_str"] for a in decs["bot_yt_huynhduc"]["allocations"]}
    assert hd_nums.isdisjoint({"49", "53", "13", "31", "29", "92"})
    for t in decs["bot_yt_huynhduc"]["xien_picks"]:
        parts = str(t["ticket"]).split("-")
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                assert parts[i] != parts[j][::-1], f"Huỳnh Đức Xiên should not pair mirror {parts[i]}-{parts[j]}"

    # Verify negative-credit borrowing & loss-chasing scales UP stakes across all 5 separate wallets
    debt_bankrolls = {a.agent_id: -5_000_000.0 for a in AGENT_CATALOG}
    debt_statuses = {a.agent_id: "DEBT" for a in AGENT_CATALOG}
    debt_streaks = {a.agent_id: 3 for a in AGENT_CATALOG}
    decs_debt = council.decide_all_bots(
        X[idx],
        feat_idx,
        meta.iloc[idx],
        idx,
        debt_bankrolls,
        debt_statuses,
        events,
        streaks,
        include_live_llm_bot=False,
        lo2_loss_streaks=debt_streaks,
    )
    for am in AGENT_CATALOG:
        norm_sum = sum(a["alloc_cb"] for a in decs[am.agent_id]["allocations"])
        debt_sum = sum(a["alloc_cb"] for a in decs_debt[am.agent_id]["allocations"])
        assert debt_sum > norm_sum, f"{am.agent_id} should increase Lô stake when in negative debt & losing streak"

    d2_norm, _ = compute_de2_stake(10_000_000.0, 10_000_000.0, 0)
    d2_debt, m2 = compute_de2_stake(-4_000_000.0, 10_000_000.0, 35)
    assert d2_debt > d2_norm and m2 > 1.5 and d2_debt % 1_000.0 == 0.0

    d3_norm, _ = compute_de3_stake(10_000_000.0, 10_000_000.0, 0)
    d3_debt, m3 = compute_de3_stake(-6_000_000.0, 10_000_000.0, 95)
    assert d3_debt > d3_norm and m3 > 1.5 and d3_debt % 1_000.0 == 0.0

    _, dan_norm_tot, _ = compute_de_dan_stake(10_000_000.0, 10_000_000.0, 0, 12)
    per_dan_debt, dan_debt_tot, m_dan = compute_de_dan_stake(-4_000_000.0, 10_000_000.0, 6, 12)
    assert dan_debt_tot > dan_norm_tot and m_dan > 1.4 and per_dan_debt % 1_000.0 == 0.0

    x_norm, _ = compute_xien_stake(10_000_000.0, 10_000_000.0, 0, 4)
    x_debt, m_x = compute_xien_stake(-4_000_000.0, 10_000_000.0, 8, 4)
    assert x_debt > x_norm and m_x > 1.4 and x_debt % 1_000.0 == 0.0


def test_runtime_state_persistence_and_meta_bot_learning() -> None:
    root = Path(__file__).resolve().parents[1]
    council = ArenaBotCouncil(initial_cb=10_000_000.0, root=root)
    council.yt_frames["hoang_minh_bac"] = {
        "num": 14,
        "day": 1,
        "max_days": 3,
        "started_date": "2026-12-05",
    }
    exported = council.export_runtime_state()
    assert "bot_yt_hoangminhbac" in exported
    assert "bot_meta_adaptive" in exported
    assert "bot_meta_v2all" in exported

    # Reload into a fresh council & confirm state survives intact
    council2 = ArenaBotCouncil(initial_cb=10_000_000.0, root=root)
    council2.load_runtime_state(exported)
    assert council2.yt_frames["hoang_minh_bac"]["num"] == 14
    assert council2.yt_frames["hoang_minh_bac"]["day"] == 1

    # Simulate a MISS day on 14 -> frame MUST advance day 1 -> day 2!
    y_miss = np.zeros(100, dtype=np.float64)
    y_miss[[0, 1, 2, 3, 4]] = 1.0
    peer_picks = {a.agent_id: ["01", "02", "14"] for a in AGENT_CATALOG}
    peer_outcomes = {
        "xien": {
            "bot_lo_gan": {
                "stake_cb": 160_000.0,
                "pnl_cb": 1_840_000.0,
                "won": True,
                "roi_pct": 1150.0,
                "winning_picks": ["01-02 (×17)"],
                "reasoning": "Xiên 2 lô gan",
            }
        }
    }
    next_st = advance_runtime_state_on_settle(
        db_states=exported,
        draw_date="2026-12-06",
        y_loto_any_day=y_miss,
        peer_picks_by_agent=peer_picks,
        active_event_codes=["EVT_HEAD_TAIL_MUTE"],
        martingale_pnl_cb=-270_000.0,
        peer_target_outcomes=peer_outcomes,
    )
    assert next_st["bot_yt_hoangminhbac"]["frame"]["day"] == 2
    assert next_st["bot_yt_hoangminhbac"]["frame"]["num"] == 14
    assert next_st["bot_martingale"]["martingale_streak"] == 1
    assert next_st["bot_meta_adaptive"]["days_observed"] == 1
    assert len(next_st["bot_meta_adaptive"]["recent_lessons"]) == 1
    assert next_st["bot_meta_v2all"]["days_observed"] == 1
    assert len(next_st["bot_meta_v2all"]["high_profit_playbooks"]["xien"]) == 1

    # Simulate a HIT day on 14 -> frame MUST close & log HIT in frame_history!
    y_hit = np.zeros(100, dtype=np.float64)
    y_hit[14] = 1.0
    next_st2 = advance_runtime_state_on_settle(
        db_states=next_st,
        draw_date="2026-12-07",
        y_loto_any_day=y_hit,
        peer_picks_by_agent=peer_picks,
        active_event_codes=[],
        martingale_pnl_cb=500_000.0,
    )
    assert next_st2["bot_yt_hoangminhbac"]["frame"] is None
    assert next_st2["bot_yt_hoangminhbac"]["frame_history"][0]["result"] == "HIT"
    assert next_st2["bot_yt_hoangminhbac"]["frame_history"][0]["days_held"] == 2
    assert next_st2["bot_martingale"]["martingale_streak"] == 0
    assert next_st2["bot_meta_adaptive"]["days_observed"] == 2
