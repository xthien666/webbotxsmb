"""Unit tests for causal 8 in-data events and 18 Arena Bots (11 Core + 7 YouTube Hybrid)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.arena.agents import (
    AGENT_CATALOG,
    ArenaBotCouncil,
    compute_de2_stake,
    compute_de3_stake,
)
from src.arena.events_detector import detect_indata_events_for_day, find_causal_bridge_streaks
from src.arena.rule_dsl import get_cached_full_panel


def test_18_agents_produce_valid_probs_and_causal_events() -> None:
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
    assert len(AGENT_CATALOG) == 18
    assert len(decs) == 18
    yt_ids = [a.agent_id for a in AGENT_CATALOG if a.agent_id.startswith("bot_yt_")]
    assert len(yt_ids) == 7

    for am in AGENT_CATALOG:
        p = decs[am.agent_id]["probs_loto27"]
        assert p.shape == (100,)
        assert np.all(np.isfinite(p))
        assert np.all((p > 0.0) & (p < 1.0))
        assert len(decs[am.agent_id]["allocations"]) >= 3  # NO bot ever stands aside!
        assert sum(a["alloc_cb"] for a in decs[am.agent_id]["allocations"]) >= 81_000.0
        assert len(decs[am.agent_id]["de2_pick"]) == 2
        assert len(decs[am.agent_id]["de3_pick"]) == 3
        assert decs[am.agent_id]["de3_pick"].endswith(decs[am.agent_id]["de2_pick"])

    # Verify @SCHUYNHDUC1 Layer-1 rule avoids bad cluster {49, 53, 13, 31, 29, 92}
    hd_nums = {a["number_str"] for a in decs["bot_yt_huynhduc"]["allocations"]}
    assert hd_nums.isdisjoint({"49", "53", "13", "31", "29", "92"})

    # Verify negative-credit borrowing & loss-chasing scales UP stakes across all 3 separate wallets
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
