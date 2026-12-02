"""Unit tests for causal 8 in-data events and 11 Arena Bots."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.arena.agents import AGENT_CATALOG, ArenaBotCouncil
from src.arena.events_detector import detect_indata_events_for_day, find_causal_bridge_streaks
from src.arena.rule_dsl import get_cached_full_panel


def test_11_agents_produce_valid_probs_and_causal_events() -> None:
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

    council = ArenaBotCouncil(initial_cb=10_000_000.0)
    council.warmup(X, panel["lo2_any"], panel["lo2_count"], panel["de3_onehot"], meta, idx)
    bankrolls = {a.agent_id: 10_000_000.0 for a in AGENT_CATALOG}
    statuses = {a.agent_id: "ACTIVE" for a in AGENT_CATALOG}

    decs = council.decide_all_bots(
        X[idx], feat_idx, meta.iloc[idx], idx, bankrolls, statuses, events, streaks, include_live_llm_bot=False
    )
    assert len(decs) == 11
    for am in AGENT_CATALOG:
        p = decs[am.agent_id]["probs_loto27"]
        assert p.shape == (100,)
        assert np.all(np.isfinite(p))
        assert np.all((p > 0.0) & (p < 1.0))
        assert len(decs[am.agent_id]["de2_pick"]) == 2
        assert len(decs[am.agent_id]["de3_pick"]) == 3
