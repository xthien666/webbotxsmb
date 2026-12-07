"""Unit tests for Arena historical replay, 5 independent cb wallets, exact v3 settle_draw, persistent state, and zero-touch automation."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.arena.agents import AGENT_CATALOG
from src.arena.automation import run_auto_commit
from src.arena.db import connect_db, fetch_leaderboard, fetch_pipeline_runs, fetch_win_day_journal, fetch_win_drought_map, load_bot_runtime_states
from src.arena.engine import ALL_TARGET_KINDS, commit_next_draw, seed_historical_arena, settle_draw


def test_seed_historical_arena_5_wallets_and_commit_next(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    root = Path(__file__).resolve().parents[1]
    n_bots = len(AGENT_CATALOG)
    assert n_bots == 20
    db_file = tmp_path / "test_arena.db"
    res = seed_historical_arena(root, n_days=45, initial_cb=10_000_000.0, db_path=db_file, use_llm_commentary=False)
    assert res["replayed_days"] == 45

    conn = connect_db(db_file)
    for tk in ALL_TARGET_KINDS:
        lb = fetch_leaderboard(conn, target_kind=tk)
        assert len(lb) == n_bots, f"Leaderboard for {tk} must have all {n_bots} bots"
        for a in lb:
            assert a["max_drawdown"] >= 0.0
            assert a["status"] in ("ACTIVE", "DEBT")

    # Verify exact official Arena payout ratios & unit lot sizes across ALL 5 wallets:
    #   Lô 2 số: 27k -> 99k/nháy | Đề 2 số: 1k -> 95k | 3 càng: 1k -> 900k
    #   Dàn Đề 8-20 số: 1k/số -> 95k | Xiên 2: 1k -> 17k, Xiên 3: 1k -> 65k
    rows_lo = conn.execute(
        "SELECT alloc_cb, hit_count, gross_return_cb, net_pnl_cb FROM daily_allocations WHERE target_kind = 'lo2_nhay'"
    ).fetchall()
    assert len(rows_lo) > 0
    for r in rows_lo:
        assert r["alloc_cb"] % 27_000.0 == 0.0
        if r["hit_count"] is not None:
            pts = r["alloc_cb"] / 27_000.0
            assert r["gross_return_cb"] == round(pts * 99_000.0 * r["hit_count"], 0)
            assert r["net_pnl_cb"] == round(r["gross_return_cb"] - r["alloc_cb"], 0)

    for tk, mult in (("de2", 95.0), ("de3", 900.0), ("de_dan", 95.0)):
        rows_tk = conn.execute(
            "SELECT alloc_cb, hit_count, gross_return_cb FROM daily_allocations WHERE target_kind = ?",
            (tk,),
        ).fetchall()
        assert len(rows_tk) > 0
        for r in rows_tk:
            assert r["alloc_cb"] % 1_000.0 == 0.0
            if r["hit_count"] is not None:
                assert r["gross_return_cb"] == round(r["alloc_cb"] * mult * r["hit_count"], 0)

    rows_x = conn.execute(
        "SELECT number_str, alloc_cb, hit_count, gross_return_cb FROM daily_allocations WHERE target_kind = 'xien'"
    ).fetchall()
    assert len(rows_x) > 0
    for r in rows_x:
        assert r["alloc_cb"] % 1_000.0 == 0.0
        parts = str(r["number_str"]).split("-")
        x_mult = 65.0 if len(parts) == 3 else 17.0
        if r["hit_count"] is not None:
            assert r["gross_return_cb"] == round(r["alloc_cb"] * x_mult * r["hit_count"], 0)

    # Verify persistent bot_runtime_state (incl. Bot #19 v1 & Bot #20 v2All), daily_bot_probs & win_day_journal
    rt = load_bot_runtime_states(conn)
    assert "bot_yt_hoangminhbac" in rt
    assert "bot_meta_adaptive" in rt
    assert "bot_meta_v2all" in rt
    assert rt["bot_meta_adaptive"]["days_observed"] == 45
    assert rt["bot_meta_v2all"]["days_observed"] == 45
    assert len(rt["bot_meta_adaptive"]["recent_lessons"]) >= 1
    assert len(rt["bot_meta_v2all"]["recent_lessons"]) >= 1
    n_probs = conn.execute("SELECT COUNT(*) AS c FROM daily_bot_probs WHERE logloss IS NOT NULL").fetchone()["c"]
    assert n_probs == 45 * n_bots
    wins_lo = fetch_win_day_journal(conn, target_kind="lo2_nhay", limit=20)
    assert len(wins_lo) >= 5
    drought = fetch_win_drought_map(conn, target_kind="de_dan")
    assert len(drought) == n_bots
    assert all("days_since_last_win" in v and "total_win_days" in v for v in drought.values())
    conn.close()

    # Commit next draw strictly without network external fetch
    c_res = commit_next_draw(root, fetch_external=False, db_path=db_file)
    assert c_res["status"] == "LOCKED"
    assert len(c_res["sha256_hash"]) == 64
    assert c_res["n_agents_committed"] == n_bots

    # Verify ALL 19 bots ALWAYS deploy > 0 cb in ALL 5 targets
    conn2 = connect_db(db_file)
    for tk, unit in (("lo2_nhay", 27_000.0), ("de2", 1_000.0), ("de3", 1_000.0), ("de_dan", 1_000.0), ("xien", 1_000.0)):
        by_ag = conn2.execute(
            "SELECT agent_id, SUM(alloc_cb) AS s FROM daily_allocations WHERE draw_date = ? AND target_kind = ? GROUP BY agent_id",
            (c_res["draw_date"], tk),
        ).fetchall()
        assert len(by_ag) == n_bots, f"All {n_bots} bots must actively bet in {tk}"
        for row in by_ag:
            assert float(row["s"]) >= unit
            assert float(row["s"]) % unit == 0.0
    # Verify daily_bot_probs saved for the locked draw (ready for exact live v3 settle_draw)
    n_locked_p = conn2.execute(
        "SELECT COUNT(*) AS c FROM daily_bot_probs WHERE draw_date = ? AND logloss IS NULL",
        (c_res["draw_date"],),
    ).fetchone()["c"]
    assert n_locked_p == n_bots
    conn2.close()

    # Verify Zero-Touch run_auto_commit is idempotent (skips already LOCKED draw when force=False)
    auto_res = run_auto_commit(root, for_date=c_res["draw_date"], fetch_external=False, force=False, db_path=db_file)
    assert auto_res["status"] == "SKIPPED_ALREADY_LOCKED"
    conn3 = connect_db(db_file)
    runs = fetch_pipeline_runs(conn3, limit=5)
    assert len(runs) >= 1 and runs[0]["job_name"] == "auto_commit"
    conn3.close()


def test_settle_draw_exact_v3_metrics_and_state_transition(tmp_path: Path, monkeypatch) -> None:
    """Re-open the final historical draw as LOCKED, call live settle_draw, and verify exact v3 math + state updates."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    root = Path(__file__).resolve().parents[1]
    n_bots = len(AGENT_CATALOG)
    db_file = tmp_path / "settle_v3.db"
    res = seed_historical_arena(root, n_days=35, initial_cb=10_000_000.0, db_path=db_file, use_llm_commentary=False)
    last_date = res["end_date"]

    conn = connect_db(db_file)
    # Revert ONLY the last draw to LOCKED (preserving exact causal commitment, allocations, and probs_json)
    conn.execute("UPDATE daily_commitments SET status = 'LOCKED', revealed_at = NULL WHERE draw_date = ?", (last_date,))
    conn.execute(
        "UPDATE daily_allocations SET hit_count = NULL, gross_return_cb = NULL, net_pnl_cb = NULL WHERE draw_date = ?",
        (last_date,),
    )
    conn.execute("UPDATE daily_bot_probs SET logloss = NULL, hit_at_10 = NULL WHERE draw_date = ?", (last_date,))
    conn.execute("DELETE FROM daily_portfolio WHERE draw_date = ?", (last_date,))
    prev_days_obs = load_bot_runtime_states(conn)["bot_meta_adaptive"]["days_observed"]
    conn.commit()
    conn.close()

    s_res = settle_draw(root, last_date, db_path=db_file)
    assert s_res["status"] == "REVEALED"
    assert s_res["sha256_verified"] is True
    assert s_res["v3_weights_updated"] is True
    assert s_res["runtime_state_updated"] is True
    assert set(s_res["targets_settled"]) == set(ALL_TARGET_KINDS)

    conn2 = connect_db(db_file)
    # 1. Exact daily_bot_probs logloss & hit_at_10 filled
    settled_p = conn2.execute(
        "SELECT logloss, hit_at_10 FROM daily_bot_probs WHERE draw_date = ? AND logloss IS NOT NULL",
        (last_date,),
    ).fetchall()
    assert len(settled_p) == n_bots
    assert all(0.0 < float(r["logloss"]) < 2.0 for r in settled_p)

    # 2. All 5 leaderboards updated for last_date and Fixed-Share EG weights sum to ~1.0
    lb_lo = fetch_leaderboard(conn2, target_kind="lo2_nhay")
    assert len(lb_lo) == n_bots
    assert all(r["draw_date"] == last_date for r in lb_lo)
    w_sum = sum(float(r["v3_weight"]) for r in lb_lo)
    assert np.isclose(w_sum, 1.0, atol=1e-3), f"v3_weights must sum to 1.0, got {w_sum}"
    for tk in ("de2", "de3", "de_dan", "xien"):
        lb_sec = fetch_leaderboard(conn2, target_kind=tk)
        assert len(lb_sec) == n_bots
        assert all(r["draw_date"] == last_date for r in lb_sec)

    # 3. Persistent runtime state advanced cleanly
    rt_after = load_bot_runtime_states(conn2)
    assert rt_after["bot_meta_adaptive"]["days_observed"] == prev_days_obs + 1
    conn2.close()
