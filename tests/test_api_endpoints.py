"""FastAPI v6 endpoint integration tests using TestClient (both LIVE_PREVIEW and COMMIT_REVEAL, 19 bots × 5 wallets)."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.arena.agents import AGENT_CATALOG
from src.arena.engine import ALL_TARGET_KINDS, commit_next_draw, seed_historical_arena


def test_all_arena_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    root = Path(__file__).resolve().parents[1]
    n_bots = len(AGENT_CATALOG)
    assert n_bots == 20
    db_file = tmp_path / "api_arena.db"
    seed_historical_arena(root, n_days=30, db_path=db_file, use_llm_commentary=False)
    c_res = commit_next_draw(root, fetch_external=False, db_path=db_file)

    # 1. LIVE_PREVIEW client
    app_live = create_app(root=root, db_path=db_file, visibility_mode="LIVE_PREVIEW")
    client = TestClient(app_live)

    r_h = client.get("/api/v1/health")
    assert r_h.status_code == 200
    h_json = r_h.json()
    assert h_json["visibility_mode"] == "LIVE_PREVIEW"
    assert h_json["total_bots"] == n_bots
    assert h_json["youtube_bots_count"] == 7
    assert h_json["youtube_corpus_records"] >= 14
    assert set(h_json["targets"]) == set(ALL_TARGET_KINDS)

    r_res = client.get("/api/v1/results/latest")
    assert r_res.status_code == 200
    assert len(r_res.json()["loto_27"]) == 27
    assert len(r_res.json()["heads_table"]) == 10

    for tk in ALL_TARGET_KINDS:
        r_lb = client.get(f"/api/v1/arena/leaderboard?target={tk}")
        assert r_lb.status_code == 200 and len(r_lb.json()["agents"]) == n_bots

    r_eq = client.get("/api/v1/arena/equity-curve?days=30")
    assert r_eq.status_code == 200 and len(r_eq.json()["series"]) >= 10

    r_td = client.get("/api/v1/arena/today")
    assert r_td.status_code == 200
    assert r_td.json()["commitment"]["picks_hidden"] is False
    assert len(r_td.json()["bots"]) == n_bots
    # Verify de_dan and xien today views
    r_td_dan = client.get("/api/v1/arena/today?target=de_dan")
    assert r_td_dan.status_code == 200 and len(r_td_dan.json()["bots"]) == n_bots
    assert all(len(b["active_picks"]) >= 8 for b in r_td_dan.json()["bots"])
    r_td_xien = client.get("/api/v1/arena/today?target=xien")
    assert r_td_xien.status_code == 200 and len(r_td_xien.json()["bots"]) == n_bots
    assert all(len(b["active_picks"]) >= 2 for b in r_td_xien.json()["bots"])

    # Predicted 27-prize boards for next draw (Consensus + 19 individual bots)
    r_pb = client.get("/api/v1/arena/predicted-boards")
    assert r_pb.status_code == 200
    pb_data = r_pb.json()
    assert pb_data["consensus_board"] is not None
    assert len(pb_data["boards"]) == n_bots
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

    # Bot detail profile strictly separated across ALL 5 targets (lo2_nhay / de2 / de3 / de_dan / xien)
    r_bot = client.get("/api/v1/arena/bot/bot_lo_gan?target=lo2_nhay&history_days=10")
    assert r_bot.status_code == 200
    bd = r_bot.json()
    assert bd["active_target"] == "lo2_nhay"
    assert bd["profile"]["agent_id"] == "bot_lo_gan"
    assert bd["today"]["predicted_board"]["highlight_mode"] == "lo2"
    assert len(bd["today"]["how_it_bets_today"]) > 10
    assert len(bd["recent_history"]) >= 5
    assert set(bd["targets_summary"].keys()) == set(ALL_TARGET_KINDS)

    r_bot_de2 = client.get("/api/v1/arena/bot/bot_lo_gan?target=de2&history_days=10")
    assert r_bot_de2.status_code == 200
    bd2 = r_bot_de2.json()
    assert bd2["active_target"] == "de2"
    assert bd2["today"]["target_kind"] == "de2"
    assert "Đề 2 số" in bd2["today"]["how_it_bets_today"]
    assert "Lô 2 số" not in bd2["today"]["how_it_bets_today"]
    assert len(bd2["today"]["picks"]) == 1 and len(bd2["today"]["picks"][0]["number"]) == 2
    assert bd2["today"]["predicted_board"]["highlight_mode"] == "de2_gdb"

    r_bot_de3 = client.get("/api/v1/arena/bot/bot_lo_gan?target=de3&history_days=10")
    assert r_bot_de3.status_code == 200
    bd3 = r_bot_de3.json()
    assert bd3["active_target"] == "de3"
    assert "3 càng Đề" in bd3["today"]["how_it_bets_today"]
    assert len(bd3["today"]["picks"]) == 1 and len(bd3["today"]["picks"][0]["number"]) == 3
    assert bd3["today"]["predicted_board"]["highlight_mode"] == "de3_gdb"

    r_bot_dan = client.get("/api/v1/arena/bot/bot_lo_gan?target=de_dan&history_days=10")
    assert r_bot_dan.status_code == 200
    bddan = r_bot_dan.json()
    assert bddan["active_target"] == "de_dan"
    assert "Dàn Đề" in bddan["today"]["how_it_bets_today"]
    assert len(bddan["today"]["picks"]) >= 8

    r_bot_xien = client.get("/api/v1/arena/bot/bot_lo_gan?target=xien&history_days=10")
    assert r_bot_xien.status_code == 200
    bdx = r_bot_xien.json()
    assert bdx["active_target"] == "xien"
    assert "Xiên" in bdx["today"]["how_it_bets_today"]
    assert len(bdx["today"]["picks"]) >= 2

    assert client.get("/api/v1/arena/bot/nonexistent_bot").status_code == 404

    # Verify persistent runtime_state on YouTube Hybrid bot AND Meta-Bot #19
    r_yt_bot = client.get("/api/v1/arena/bot/bot_yt_hoangminhbac?target=lo2_nhay&history_days=10")
    assert r_yt_bot.status_code == 200
    assert r_yt_bot.json()["profile"]["agent_id"] == "bot_yt_hoangminhbac"
    assert isinstance(r_yt_bot.json()["profile"]["runtime_state"], dict)

    r_meta_bot = client.get("/api/v1/arena/bot/bot_meta_adaptive?target=lo2_nhay&history_days=10")
    assert r_meta_bot.status_code == 200
    meta_rt = r_meta_bot.json()["profile"]["runtime_state"]
    assert meta_rt.get("days_observed", 0) >= 30
    assert len(meta_rt.get("recent_lessons", [])) >= 1
    assert len(meta_rt.get("top_learned_peers", [])) >= 3

    # Verify Bot #20 (v2All) 5-target profit & event learning + win_tracker + /api/v1/arena/win-days
    r_v2_bot = client.get("/api/v1/arena/bot/bot_meta_v2all?target=xien&history_days=10")
    assert r_v2_bot.status_code == 200
    v2_json = r_v2_bot.json()
    v2_rt = v2_json["profile"]["runtime_state"]
    assert v2_rt.get("mode") == "v2all"
    assert v2_rt.get("days_observed", 0) >= 30
    assert set(v2_rt.get("target_top_peers", {}).keys()) == set(ALL_TARGET_KINDS)
    assert "days_since_last_win" in v2_json["win_tracker"]
    assert isinstance(v2_json["win_days_archive"], list)

    r_wd = client.get("/api/v1/arena/win-days?target=lo2_nhay&limit=20")
    assert r_wd.status_code == 200
    wdj = r_wd.json()
    assert len(wdj["summary_by_bot"]) == n_bots
    assert len(wdj["win_days"]) >= 1
    assert isinstance(wdj["event_win_breakdown"], list)

    # Zero-Touch Pipeline status endpoint
    r_pipe = client.get("/api/v1/arena/pipeline-status")
    assert r_pipe.status_code == 200
    pj = r_pipe.json()
    assert "latest_settled_date" in pj and "schedule_hint" in pj and "runs" in pj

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
