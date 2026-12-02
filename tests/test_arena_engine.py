"""Unit tests for Arena historical replay, cb settlement, bankruptcy, and Event vs Normal tracking."""

from __future__ import annotations

from pathlib import Path

from src.arena.db import connect_db, fetch_leaderboard
from src.arena.engine import commit_next_draw, seed_historical_arena


def test_seed_historical_arena_and_commit_next(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    db_file = tmp_path / "test_arena.db"
    res = seed_historical_arena(root, n_days=45, initial_cb=10_000_000.0, db_path=db_file, use_llm_commentary=False)
    assert res["replayed_days"] == 45

    conn = connect_db(db_file)
    lb = fetch_leaderboard(conn, target_kind="lo2_nhay")
    assert len(lb) == 11
    for a in lb:
        assert a["ending_cb"] >= 0.0
        assert 0.0 <= a["max_drawdown"] <= 1.0
        assert a["status"] in ("ACTIVE", "BANKRUPT")
    # Verify secondary de2 and de3 leaderboards exist too
    lb_de2 = fetch_leaderboard(conn, target_kind="de2")
    lb_de3 = fetch_leaderboard(conn, target_kind="de3")
    assert len(lb_de2) == 11 and len(lb_de3) == 11
    conn.close()

    # Commit next draw strictly without network external fetch
    c_res = commit_next_draw(root, fetch_external=False, db_path=db_file)
    assert c_res["status"] == "LOCKED"
    assert len(c_res["sha256_hash"]) == 64
    assert c_res["n_agents_committed"] == 11
