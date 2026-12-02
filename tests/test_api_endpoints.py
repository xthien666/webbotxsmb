"""FastAPI endpoint integration tests using TestClient (both LIVE_PREVIEW and COMMIT_REVEAL)."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.arena.engine import commit_next_draw, seed_historical_arena


def test_all_arena_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    root = Path(__file__).resolve().parents[1]
    db_file = tmp_path / "api_arena.db"
    seed_historical_arena(root, n_days=30, db_path=db_file, use_llm_commentary=False)
    c_res = commit_next_draw(root, fetch_external=False, db_path=db_file)

    # 1. LIVE_PREVIEW client
    app_live = create_app(root=root, db_path=db_file, visibility_mode="LIVE_PREVIEW")
    client = TestClient(app_live)

    r_h = client.get("/api/v1/health")
    assert r_h.status_code == 200 and r_h.json()["visibility_mode"] == "LIVE_PREVIEW"

    r_res = client.get("/api/v1/results/latest")
    assert r_res.status_code == 200
    assert len(r_res.json()["loto_27"]) == 27
    assert len(r_res.json()["heads_table"]) == 10

    r_lb = client.get("/api/v1/arena/leaderboard?target=lo2_nhay")
    assert r_lb.status_code == 200 and len(r_lb.json()["agents"]) == 11

    r_eq = client.get("/api/v1/arena/equity-curve?days=30")
    assert r_eq.status_code == 200 and len(r_eq.json()["series"]) >= 10

    r_td = client.get("/api/v1/arena/today")
    assert r_td.status_code == 200
    assert r_td.json()["commitment"]["picks_hidden"] is False
    assert len(r_td.json()["bots"]) == 11

    # Predicted 27-prize boards for next draw (Consensus + 11 individual bots)
    r_pb = client.get("/api/v1/arena/predicted-boards")
    assert r_pb.status_code == 200
    pb_data = r_pb.json()
    assert pb_data["consensus_board"] is not None
    assert len(pb_data["boards"]) == 11
    seen_gdbs = set()
    for b in pb_data["boards"]:
        pr = b["prizes"]
        assert len(pr["gdb"]) == 1 and len(pr["gdb"][0]) == 5
        assert len(pr["g1"]) == 1 and len(pr["g1"][0]) == 5
        assert len(pr["g2"]) == 2 and all(len(x) == 5 for x in pr["g2"])
        assert len(pr["g3"]) == 6 and all(len(x) == 5 for x in pr["g3"])
        assert len(pr["g4"]) == 4 and all(len(x) == 4 for x in pr["g4"])
        assert len(pr["g5"]) == 6 and all(len(x) == 4 for x in pr["g5"])
        assert len(pr["g6"]) == 3 and all(len(x) == 3 for x in pr["g6"])
        assert len(pr["g7"]) == 4 and len(set(pr["g7"])) == 4  # Tier-WOR inside G.7
        assert sum(len(v) for v in b["heads_table"].values()) == 27
        if b["de2_pick"]:
            assert pr["gdb"][0].endswith(b["de2_pick"])
        seen_gdbs.add(pr["gdb"][0])
    assert len(seen_gdbs) >= 5  # Multiple distinct bots predict genuinely different boards

    # Bot detail profile (clicking an AI Bot in Leaderboard)
    r_bot = client.get("/api/v1/arena/bot/bot_lo_gan?history_days=10")
    assert r_bot.status_code == 200
    bd = r_bot.json()
    assert bd["profile"]["agent_id"] == "bot_lo_gan"
    assert bd["today"]["predicted_board"] is not None
    assert len(bd["today"]["how_it_bets_today"]) > 10
    assert len(bd["recent_history"]) >= 5
    assert client.get("/api/v1/arena/bot/nonexistent_bot").status_code == 404

    r_lk = client.get("/api/v1/arena/number-lookup/27")
    assert r_lk.status_code == 200 and r_lk.json()["matches_2d"][0]["number"] == "27"

    r_ch = client.post("/api/v1/chat/ask", json={"message": "Nay tôi chọn 27, bot nào trùng?"})
    assert r_ch.status_code == 200 and "reply_md" in r_ch.json()

    r_bt = client.post(
        "/api/v1/lab/backtest",
        json={"name": "Test", "conditions": [{"field": "gap_loto", "op": "gte", "value": 10}], "start_year": 2022, "end_year": 2024},
    )
    assert r_bt.status_code == 200 and r_bt.json()["n_bets"] > 0

    r_cg = client.get("/api/v1/monitor/cages")
    assert r_cg.status_code == 200

    # 2. COMMIT_REVEAL client MUST hide today's locked picks & predicted boards behind SHA-256
    app_cr = create_app(root=root, db_path=db_file, visibility_mode="COMMIT_REVEAL")
    client_cr = TestClient(app_cr)
    r_td_cr = client_cr.get(f"/api/v1/arena/today?draw_date={c_res['draw_date']}")
    assert r_td_cr.status_code == 200
    assert r_td_cr.json()["commitment"]["picks_hidden"] is True
    assert r_td_cr.json()["bots"] is None

    r_pb_cr = client_cr.get(f"/api/v1/arena/predicted-boards?draw_date={c_res['draw_date']}")
    assert r_pb_cr.status_code == 200
    assert r_pb_cr.json()["commitment"]["picks_hidden"] is True
    assert r_pb_cr.json()["boards"] is None
    assert r_pb_cr.json()["consensus_board"] is None
