"""Unit tests for Arena historical replay, cb settlement, bankruptcy, and Event vs Normal tracking."""

from __future__ import annotations

from pathlib import Path

from src.arena.agents import AGENT_CATALOG
from src.arena.db import connect_db, fetch_leaderboard
from src.arena.engine import commit_next_draw, seed_historical_arena


def test_seed_historical_arena_and_commit_next(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    root = Path(__file__).resolve().parents[1]
    n_bots = len(AGENT_CATALOG)
    assert n_bots == 18
    db_file = tmp_path / "test_arena.db"
    res = seed_historical_arena(root, n_days=45, initial_cb=10_000_000.0, db_path=db_file, use_llm_commentary=False)
    assert res["replayed_days"] == 45

    conn = connect_db(db_file)
    lb = fetch_leaderboard(conn, target_kind="lo2_nhay")
    assert len(lb) == n_bots
    for a in lb:
        assert a["max_drawdown"] >= 0.0
        assert a["status"] in ("ACTIVE", "DEBT")
    # Verify secondary de2 and de3 leaderboards exist too
    lb_de2 = fetch_leaderboard(conn, target_kind="de2")
    lb_de3 = fetch_leaderboard(conn, target_kind="de3")
    assert len(lb_de2) == n_bots and len(lb_de3) == n_bots
    # Verify exact official Arena payout ratios & unit lot sizes:
    #   Lô 2 số: 1 điểm = 27.000 cb ăn 99.000 cb/nháy
    #   Đề 2 số: 1.000 cb ăn 95.000 cb (1 ăn 95)
    #   3 càng Đề: 1.000 cb ăn 900.000 cb (1 ăn 900)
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

    rows_d2 = conn.execute(
        "SELECT alloc_cb, hit_count, gross_return_cb FROM daily_allocations WHERE target_kind = 'de2'"
    ).fetchall()
    assert len(rows_d2) > 0
    for r in rows_d2:
        assert r["alloc_cb"] % 1_000.0 == 0.0
        if r["hit_count"] is not None:
            assert r["gross_return_cb"] == round(r["alloc_cb"] * 95.0 * r["hit_count"], 0)

    rows_d3 = conn.execute(
        "SELECT alloc_cb, hit_count, gross_return_cb FROM daily_allocations WHERE target_kind = 'de3'"
    ).fetchall()
    assert len(rows_d3) > 0
    for r in rows_d3:
        assert r["alloc_cb"] % 1_000.0 == 0.0
        if r["hit_count"] is not None:
            assert r["gross_return_cb"] == round(r["alloc_cb"] * 900.0 * r["hit_count"], 0)
    conn.close()

    # Commit next draw strictly without network external fetch
    c_res = commit_next_draw(root, fetch_external=False, db_path=db_file)
    assert c_res["status"] == "LOCKED"
    assert len(c_res["sha256_hash"]) == 64
    assert c_res["n_agents_committed"] == n_bots

    # Verify ALL 18 bots (including 7 YouTube Hybrid bots, bot_v4_kelly & bots in negative debt) ALWAYS deploy > 0 cb in ALL 3 targets
    conn2 = connect_db(db_file)
    for tk, unit in (("lo2_nhay", 27_000.0), ("de2", 1_000.0), ("de3", 1_000.0)):
        by_ag = conn2.execute(
            "SELECT agent_id, SUM(alloc_cb) AS s FROM daily_allocations WHERE draw_date = ? AND target_kind = ? GROUP BY agent_id",
            (c_res["draw_date"], tk),
        ).fetchall()
        assert len(by_ag) == n_bots, f"All {n_bots} bots must actively bet in {tk}"
        for row in by_ag:
            assert float(row["s"]) >= unit
            assert float(row["s"]) % unit == 0.0
    conn2.close()
