"""FastAPI REST Backend for XSMB Results Board, 11-Bot Randomness Arena, Commit-Reveal, Rule Lab & Agent Chatbot."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.arena.chatbot import handle_chat_message, tool_lookup_number_picks
from src.arena.commit_reveal import format_public_commitment, get_visibility_mode
from src.arena.db import (
    connect_db,
    ensure_schema,
    fetch_daily_events,
    fetch_leaderboard,
    get_db_path,
    get_latest_commitment_date,
    get_latest_settled_date,
)
from src.arena.engine import commit_next_draw, seed_historical_arena
from src.arena.llm_service import GeminiRouter, load_env_config
from src.arena.rule_dsl import (
    ALLOWED_FIELDS,
    RuleSpec,
    get_cached_full_panel,
    run_rule_backtest,
    translate_vietnamese_to_rule,
)
from src.data.schema import PRIZE_COLS, WEEKDAY_TO_STATION, WEEKDAY_VI


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1200)
    draw_date: str | None = None


class TextToRuleRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=500)


class CustomEventRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=140)
    detail: str = Field(..., min_length=2, max_length=600)
    draw_date: str | None = None


def _format_xsmb_draw_row(row: Any) -> dict[str, Any]:
    """Format a single canonical XSMB draw into clean 27-prize table + Đầu/Đuôi 0-9 lookup."""
    loto2_list = [str(row[c]).zfill(2)[-2:] for c in PRIZE_COLS]
    heads: dict[str, list[str]] = {str(d): [] for d in range(10)}
    tails: dict[str, list[str]] = {str(d): [] for d in range(10)}
    for num in loto2_list:
        heads[num[0]].append(num[1])
        tails[num[1]].append(num[0])
    for d in range(10):
        heads[str(d)].sort()
        tails[str(d)].sort()

    wd = int(row.get("weekday", 0))
    return {
        "draw_date": str(row["draw_date"]),
        "station": str(row["station"]),
        "weekday": wd,
        "weekday_vi": str(row.get("weekday_vi") or WEEKDAY_VI.get(wd, "")),
        "regime_id": str(row.get("regime_id", "")),
        "prizes": {
            "gdb": [str(row["gdb"])],
            "g1": [str(row["g1"])],
            "g2": [str(row["g2_1"]), str(row["g2_2"])],
            "g3": [str(row[f"g3_{i}"]) for i in range(1, 7)],
            "g4": [str(row[f"g4_{i}"]) for i in range(1, 5)],
            "g5": [str(row[f"g5_{i}"]) for i in range(1, 7)],
            "g6": [str(row[f"g6_{i}"]) for i in range(1, 4)],
            "g7": [str(row[f"g7_{i}"]) for i in range(1, 5)],
        },
        "loto_27": loto2_list,
        "heads_table": heads,
        "tails_table": tails,
    }


def create_app(root: Path | None = None, db_path: Path | None = None, visibility_mode: str | None = None) -> FastAPI:
    project_root = (root or Path(__file__).resolve().parents[2]).resolve()
    load_env_config(project_root)
    target_db = db_path or get_db_path(project_root)

    app = FastAPI(
        title="XSMB AI Randomness Arena API",
        version="5.1.0",
        description="Minimalist XSMB results board + 11-Bot Randomness Arena (cb) + SHA-256 Commit-Reveal + 21y Rule Lab + Quant Agent Chatbot",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _vis_mode() -> str:
        return get_visibility_mode(visibility_mode)

    def _ensure_db() -> Path:
        if not target_db.exists():
            seed_historical_arena(project_root, n_days=180, db_path=target_db)
        return target_db

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        panel = get_cached_full_panel(project_root)
        draws = panel["draws"]
        router = GeminiRouter(project_root)
        return {
            "status": "ok",
            "total_draws_21y": int(len(draws)),
            "latest_draw_date": str(draws["draw_date"].iloc[-1]),
            "visibility_mode": _vis_mode(),
            "llm_configured": router.is_configured(),
            "llm_primary_model": router.primary_model,
            "llm_lite_model": router.lite_model,
        }

    # --- 1. Authentic XSMB Results Board endpoints ---
    @app.get("/api/v1/results/recent-dates")
    def results_recent_dates(limit: int = Query(default=60, ge=1, le=500)) -> dict[str, Any]:
        draws = get_cached_full_panel(project_root)["draws"]
        sub = draws.tail(limit).iloc[::-1]
        return {
            "dates": [
                {
                    "draw_date": str(r["draw_date"]),
                    "station": str(r["station"]),
                    "weekday_vi": str(r.get("weekday_vi") or WEEKDAY_VI.get(int(r["weekday"]), "")),
                    "gdb": str(r["gdb"]),
                }
                for _, r in sub.iterrows()
            ]
        }

    @app.get("/api/v1/results/latest")
    def results_latest() -> dict[str, Any]:
        draws = get_cached_full_panel(project_root)["draws"]
        return _format_xsmb_draw_row(draws.iloc[-1])

    @app.get("/api/v1/results/{draw_date}")
    def results_by_date(draw_date: str) -> dict[str, Any]:
        draws = get_cached_full_panel(project_root)["draws"]
        match = draws[draws["draw_date"] == draw_date]
        if match.empty:
            raise HTTPException(status_code=404, detail=f"Không có kết quả XSMB ngày {draw_date}.")
        return _format_xsmb_draw_row(match.iloc[0])

    # --- 2. Arena Leaderboard & Equity Curve ---
    @app.get("/api/v1/arena/leaderboard")
    def arena_leaderboard(target: str = Query(default="lo2_nhay", pattern="^(lo2_nhay|de2|de3)$")) -> dict[str, Any]:
        conn = connect_db(_ensure_db())
        lb = fetch_leaderboard(conn, target_kind=target)
        latest_settled = get_latest_settled_date(conn, target_kind=target)
        latest_commit = get_latest_commitment_date(conn)
        conn.close()
        return {
            "target": target,
            "unit": "cb",
            "latest_settled_date": latest_settled,
            "latest_commitment_date": latest_commit,
            "visibility_mode": _vis_mode(),
            "agents": lb,
        }

    @app.get("/api/v1/arena/equity-curve")
    def arena_equity_curve(
        days: int = Query(default=180, ge=14, le=1000),
        target: str = Query(default="lo2_nhay", pattern="^(lo2_nhay|de2|de3)$"),
    ) -> dict[str, Any]:
        conn = connect_db(_ensure_db())
        rows = conn.execute(
            """
            SELECT draw_date, agent_id, ending_cb, v3_weight
            FROM daily_portfolio
            WHERE target_kind = ?
            ORDER BY draw_date ASC
            """,
            (target,),
        ).fetchall()
        conn.close()

        by_date: dict[str, dict[str, Any]] = {}
        weights_by_date: dict[str, dict[str, Any]] = {}
        for r in rows:
            d = r["draw_date"]
            by_date.setdefault(d, {"draw_date": d})[r["agent_id"]] = float(r["ending_cb"])
            weights_by_date.setdefault(d, {"draw_date": d})[r["agent_id"]] = round(float(r["v3_weight"]), 4)

        all_dates = sorted(by_date.keys())[-days:]
        step = max(1, len(all_dates) // 180)
        sampled = [d for i, d in enumerate(all_dates) if i % step == 0 or i == len(all_dates) - 1]
        return {
            "target": target,
            "unit": "cb",
            "series": [by_date[d] for d in sampled],
            "v3_weights": [weights_by_date[d] for d in sampled],
        }

    # --- 3. Today's Picks, Active Events & Commit-Reveal ---
    @app.get("/api/v1/arena/today")
    def arena_today(
        draw_date: str | None = None,
        target: str = Query(default="lo2_nhay", pattern="^(lo2_nhay|de2|de3)$"),
    ) -> dict[str, Any]:
        conn = connect_db(_ensure_db())
        target_date = draw_date or get_latest_commitment_date(conn)
        if not target_date:
            conn.close()
            raise HTTPException(status_code=404, detail="Chưa có phiên dự đoán nào.")

        c_row = conn.execute("SELECT * FROM daily_commitments WHERE draw_date = ?", (target_date,)).fetchone()
        if not c_row:
            conn.close()
            raise HTTPException(status_code=404, detail=f"Không có phiên commitment cho {target_date}.")

        pub = format_public_commitment(dict(c_row), visibility_mode=_vis_mode())
        events = fetch_daily_events(conn, target_date)
        lb = fetch_leaderboard(conn, target_kind=target)

        bots_view: list[dict[str, Any]] = []
        if not pub["picks_hidden"]:
            allocs = conn.execute(
                "SELECT * FROM daily_allocations WHERE draw_date = ? ORDER BY alloc_cb DESC",
                (target_date,),
            ).fetchall()
            grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
            for a in allocs:
                grouped.setdefault(a["agent_id"], {"lo2_nhay": [], "de2": [], "de3": []})[a["target_kind"]].append(
                    {
                        "number": a["number_str"],
                        "alloc_cb": float(a["alloc_cb"]),
                        "points": int(round(float(a["alloc_cb"]) / 27_000.0)) if a["target_kind"] == "lo2_nhay" else 0,
                        "hit_count": a["hit_count"],
                        "net_pnl_cb": a["net_pnl_cb"],
                        "prob_est": float(a["prob_est"]),
                        "is_event_surge": bool(a["is_event_surge"]),
                        "event_tags": a["event_tags"],
                        "reasoning": a["reasoning"],
                    }
                )
            for agent in lb:
                aid = agent["agent_id"]
                g = grouped.get(aid, {"lo2_nhay": [], "de2": [], "de3": []})
                target_picks = g.get(target, [])
                bots_view.append(
                    {
                        "rank": agent["rank"],
                        "agent_id": aid,
                        "display_name": agent["display_name"],
                        "category": agent["category"],
                        "sizing_rule": agent["sizing_rule"],
                        "status": agent["status"],
                        "ending_cb": agent["ending_cb"],
                        "cumulative_roi_pct": round(agent["cumulative_roi"] * 100.0, 2),
                        "hit_rate_30d_pct": round(agent["hit_rate_30d"] * 100.0, 2),
                        "normal_hit_rate_pct": round(agent["normal_hit_rate"] * 100.0, 2),
                        "event_hit_rate_pct": round(agent["event_hit_rate"] * 100.0, 2),
                        "v3_pvalue": agent["paired_pvalue_all"],
                        "v3_weight": agent["v3_weight"],
                        "referee_label": agent["referee_label"],
                        "active_picks": target_picks,
                        "lo2_picks": g["lo2_nhay"],
                        "de2_picks": g["de2"],
                        "de3_picks": g["de3"],
                        "de2_pick": g["de2"][0]["number"] if g["de2"] else None,
                        "de3_pick": g["de3"][0]["number"] if g["de3"] else None,
                    }
                )
        conn.close()
        return {
            "draw_date": target_date,
            "target": target,
            "commitment": {k: v for k, v in pub.items() if k != "entries"},
            "events": events,
            "bots": bots_view if not pub["picks_hidden"] else None,
        }

    @app.get("/api/v1/arena/predicted-boards")
    def arena_predicted_boards(draw_date: str | None = None) -> dict[str, Any]:
        """Return full 27-prize predicted XSMB boards for the next draw across all 11 AI Bots + Consensus."""
        conn = connect_db(_ensure_db())
        ensure_schema(conn)
        target_date = draw_date or get_latest_commitment_date(conn)
        if not target_date:
            conn.close()
            raise HTTPException(status_code=404, detail="Chưa có phiên dự đoán nào.")

        c_row = conn.execute("SELECT * FROM daily_commitments WHERE draw_date = ?", (target_date,)).fetchone()
        if not c_row:
            conn.close()
            raise HTTPException(status_code=404, detail=f"Không có phiên commitment cho {target_date}.")

        pub = format_public_commitment(dict(c_row), visibility_mode=_vis_mode())
        wd = datetime.strptime(target_date, "%Y-%m-%d").date().weekday()
        station = WEEKDAY_TO_STATION[wd]
        weekday_vi = WEEKDAY_VI[wd]

        if pub["picks_hidden"]:
            conn.close()
            return {
                "draw_date": target_date,
                "station": station,
                "weekday_vi": weekday_vi,
                "commitment": {k: v for k, v in pub.items() if k != "entries"},
                "consensus_board": None,
                "boards": None,
            }

        board_rows = conn.execute(
            "SELECT * FROM daily_predicted_boards WHERE draw_date = ?",
            (target_date,),
        ).fetchall()
        bmap = {r["agent_id"]: dict(r) for r in board_rows}

        allocs = conn.execute(
            "SELECT * FROM daily_allocations WHERE draw_date = ? ORDER BY alloc_cb DESC",
            (target_date,),
        ).fetchall()
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for a in allocs:
            grouped.setdefault(a["agent_id"], {"lo2_nhay": [], "de2": [], "de3": []})[a["target_kind"]].append(
                {
                    "number": a["number_str"],
                    "alloc_cb": float(a["alloc_cb"]),
                    "prob_est": float(a["prob_est"]),
                    "is_event_surge": bool(a["is_event_surge"]),
                    "event_tags": a["event_tags"],
                    "reasoning": a["reasoning"],
                }
            )

        lb = fetch_leaderboard(conn, target_kind="lo2_nhay")
        consensus_raw = bmap.get("consensus_top_ai")
        consensus_board = (
            {
                "agent_id": "consensus_top_ai",
                "display_name": "Hội Đồng AI Tổng Hợp",
                "station": consensus_raw["station"],
                "prizes": json.loads(consensus_raw["prizes_json"]),
                "heads_table": json.loads(consensus_raw["heads_json"]),
                "highlighted_lo2": json.loads(consensus_raw["highlighted_json"]),
                "summary_note": consensus_raw["summary_note"],
            }
            if consensus_raw
            else None
        )

        boards_out: list[dict[str, Any]] = []
        for agent in lb:
            aid = agent["agent_id"]
            raw_b = bmap.get(aid)
            if not raw_b:
                continue
            g = grouped.get(aid, {"lo2_nhay": [], "de2": [], "de3": []})
            total_cb = sum(p["alloc_cb"] for p in g["lo2_nhay"])
            nav_cb = float(agent["ending_cb"])
            boards_out.append(
                {
                    "rank": agent["rank"],
                    "agent_id": aid,
                    "display_name": agent["display_name"],
                    "category": agent["category"],
                    "sizing_rule": agent["sizing_rule"],
                    "status": agent["status"],
                    "ending_cb": nav_cb,
                    "cumulative_roi_pct": round(agent["cumulative_roi"] * 100.0, 2),
                    "hit_rate_30d_pct": round(agent["hit_rate_30d"] * 100.0, 2),
                    "v3_pvalue": agent["paired_pvalue_all"],
                    "referee_label": agent["referee_label"],
                    "total_alloc_cb": total_cb,
                    "alloc_pct_of_nav": round((total_cb / nav_cb * 100.0) if nav_cb > 0 else 0.0, 2),
                    "is_event_surge": any(p["is_event_surge"] for p in g["lo2_nhay"]),
                    "event_tags": g["lo2_nhay"][0]["event_tags"] if g["lo2_nhay"] else "",
                    "lo2_picks": g["lo2_nhay"],
                    "de2_pick": g["de2"][0]["number"] if g["de2"] else None,
                    "de3_pick": g["de3"][0]["number"] if g["de3"] else None,
                    "prizes": json.loads(raw_b["prizes_json"]),
                    "heads_table": json.loads(raw_b["heads_json"]),
                    "highlighted_lo2": json.loads(raw_b["highlighted_json"]),
                    "summary_note": raw_b["summary_note"],
                }
            )
        conn.close()
        return {
            "draw_date": target_date,
            "station": station,
            "weekday_vi": weekday_vi,
            "commitment": {k: v for k, v in pub.items() if k != "entries"},
            "consensus_board": consensus_board,
            "boards": boards_out,
        }

    @app.get("/api/v1/arena/bot/{agent_id}")
    def arena_bot_detail(
        agent_id: str,
        target: str = Query(default="lo2_nhay", pattern="^(lo2_nhay|de2|de3)$"),
        history_days: int = Query(default=15, ge=1, le=60),
    ) -> dict[str, Any]:
        """Complete profile of one AI Bot strictly separated by target (lo2_nhay | de2 | de3)."""
        conn = connect_db(_ensure_db())
        ensure_schema(conn)

        target_meta_map = {
            "lo2_nhay": {
                "short_name": "Lô 2 số",
                "title": "Lô 2 số (00–99 · 27k ăn 99k)",
                "payout_label": "1 điểm = 27.000 cb ăn 99.000 cb/nháy (đủ 27 giải, 00–99)",
                "number_col_label": "Số Lô (00–99)",
                "baseline_prob_pct": 23.82,
                "baseline_note": "Chuẩn nền Tier-WOR: 23,82%",
                "asset_label": "Tài sản Lô 2 số (từ 10M cb)",
                "sizing_note": None,  # uses agent's own sizing_rule
            },
            "de2": {
                "short_name": "Đề 2 số",
                "title": "Đề 2 số G.ĐB (00–99 · 1k ăn 95k)",
                "payout_label": "1.000 cb ăn 95.000 cb (2 số cuối G.ĐB, 00–99)",
                "number_col_label": "Số Đề G.ĐB (00–99)",
                "baseline_prob_pct": 1.00,
                "baseline_note": "Chuẩn nền Đề 2 số: 1,00% (1/100)",
                "asset_label": "Tài sản Đề 2 số (từ 10M cb)",
                "sizing_note": "Đánh đều 1% vốn gốc (100.000 cb/kỳ) vào bạch thủ Đề 2 số (1.000 ăn 95.000 cb)",
            },
            "de3": {
                "short_name": "3 càng Đề",
                "title": "3 càng Đề G.ĐB (000–999 · 1k ăn 900k)",
                "payout_label": "1.000 cb ăn 900.000 cb (3 số cuối G.ĐB, 000–999)",
                "number_col_label": "Số 3 càng G.ĐB (000–999)",
                "baseline_prob_pct": 0.10,
                "baseline_note": "Chuẩn nền 3 càng Đề: 0,10% (1/1.000)",
                "asset_label": "Tài sản 3 càng Đề (từ 10M cb)",
                "sizing_note": "Đánh đều 0,5% vốn gốc (50.000 cb/kỳ) vào bạch thủ 3 càng G.ĐB (1.000 ăn 900.000 cb)",
            },
        }
        tmeta = target_meta_map[target]

        lb_all_targets = {
            tk: {r["agent_id"]: r for r in fetch_leaderboard(conn, target_kind=tk)}
            for tk in ("lo2_nhay", "de2", "de3")
        }
        agent = lb_all_targets[target].get(agent_id)
        if not agent:
            conn.close()
            raise HTTPException(status_code=404, detail=f"Không tìm thấy AI Bot `{agent_id}`.")

        targets_summary: dict[str, dict[str, Any]] = {}
        for tk in ("lo2_nhay", "de2", "de3"):
            r_tk = lb_all_targets[tk][agent_id]
            targets_summary[tk] = {
                "target": tk,
                "short_name": target_meta_map[tk]["short_name"],
                "title": target_meta_map[tk]["title"],
                "rank": int(r_tk["rank"]),
                "ending_cb": float(r_tk["ending_cb"]),
                "cumulative_roi_pct": round(float(r_tk["cumulative_roi"]) * 100.0, 2),
                "max_drawdown_pct": round(float(r_tk["max_drawdown"]) * 100.0, 2),
                "hit_rate_30d_pct": round(float(r_tk["hit_rate_30d"]) * 100.0, 2),
                "hit_rate_all_pct": round(float(r_tk["hit_rate_all"]) * 100.0, 2),
                "referee_label": r_tk["referee_label"],
            }

        target_date = get_latest_commitment_date(conn)
        c_row = (
            conn.execute("SELECT * FROM daily_commitments WHERE draw_date = ?", (target_date,)).fetchone()
            if target_date
            else None
        )
        pub = format_public_commitment(dict(c_row), visibility_mode=_vis_mode()) if c_row else {"picks_hidden": False}

        today_info: dict[str, Any] = {
            "draw_date": target_date,
            "station": WEEKDAY_TO_STATION[datetime.strptime(target_date, "%Y-%m-%d").date().weekday()] if target_date else None,
            "weekday_vi": WEEKDAY_VI[datetime.strptime(target_date, "%Y-%m-%d").date().weekday()] if target_date else None,
            "target_kind": target,
            "target_short_name": tmeta["short_name"],
            "target_title": tmeta["title"],
            "payout_label": tmeta["payout_label"],
            "number_col_label": tmeta["number_col_label"],
            "picks_hidden": bool(pub.get("picks_hidden")),
            "commitment_status": pub.get("status"),
            "sha256_hash": pub.get("sha256_hash"),
            "total_alloc_cb": 0.0,
            "alloc_pct_of_nav": 0.0,
            "is_event_surge": False,
            "event_tags": "",
            "how_it_bets_today": "",
            "picks": [],
            "lo2_picks": [],
            "de2_pick": None,
            "de3_pick": None,
            "predicted_board": None,
        }

        if target_date and not pub.get("picks_hidden"):
            a_rows = conn.execute(
                "SELECT * FROM daily_allocations WHERE draw_date = ? AND agent_id = ? ORDER BY alloc_cb DESC",
                (target_date, agent_id),
            ).fetchall()
            nav_cb = float(agent["ending_cb"])
            by_kind: dict[str, list[dict[str, Any]]] = {"lo2_nhay": [], "de2": [], "de3": []}
            for a in a_rows:
                tk_row = str(a["target_kind"])
                nav_for_kind = float(lb_all_targets.get(tk_row, {}).get(agent_id, {}).get("ending_cb", nav_cb))
                by_kind.setdefault(tk_row, []).append(
                    {
                        "number": a["number_str"],
                        "alloc_cb": float(a["alloc_cb"]),
                        "points": int(round(float(a["alloc_cb"]) / 27_000.0)) if tk_row == "lo2_nhay" else 0,
                        "pct_of_nav": round((float(a["alloc_cb"]) / nav_for_kind * 100.0) if nav_for_kind > 0 else 0.0, 2),
                        "prob_est": float(a["prob_est"]),
                        "is_event_surge": bool(a["is_event_surge"]),
                        "event_tags": a["event_tags"],
                        "reasoning": a["reasoning"],
                    }
                )

            active_picks = by_kind.get(target, [])
            tot_cb = sum(x["alloc_cb"] for x in active_picks)
            tot_pts = sum(int(x.get("points", 0)) for x in active_picks)
            pct_nav = round((tot_cb / nav_cb * 100.0) if nav_cb > 0 else 0.0, 2)
            is_surge = any(x["is_event_surge"] for x in active_picks) and target == "lo2_nhay"
            ev_tags = active_picks[0]["event_tags"] if (active_picks and target == "lo2_nhay") else ""

            if target == "lo2_nhay":
                if agent["status"] == "BANKRUPT":
                    how_text = (
                        f"Quỹ Lô 2 số đã CHÁY TÀI KHOẢN (0 cb) từ ngày {agent.get('bankrupt_date') or 'trước đó'} "
                        "nên không giải ngân thêm ở mục Lô 2 số."
                    )
                elif not active_picks:
                    how_text = (
                        f"Kỳ {target_date}, ở mục Lô 2 số (00–99 · 1 điểm = 27.000 cb ăn 99.000 cb/nháy), Bot áp dụng luật `{agent['sizing_rule']}` "
                        "và quyết định ĐỨNG NGOÀI (0 cb) vì không tìm thấy cơ hội vượt ngưỡng EV dương."
                    )
                else:
                    surge_note = (
                        f" Đang KÍCH HOẠT SỰ KIỆN ({ev_tags}) nên hệ thống tăng phân bổ vốn theo luật sự kiện."
                        if is_surge
                        else " Chạy ở chế độ ngày thường (không có sự kiện bùng nổ riêng)."
                    )
                    how_text = (
                        f"Kỳ {target_date}, ở mục Lô 2 số (00–99 · 1 điểm = 27.000 cb ăn 99.000 cb/nháy), Bot giải ngân tổng cộng "
                        f"{tot_pts} điểm = {tot_cb:,.0f} cb ({pct_nav:.2f}% vốn Lô NAV hiện tại) vào {len(active_picks)} số Lô theo luật: "
                        f"{agent['sizing_rule']}.{surge_note}"
                    )
            elif target == "de2":
                if tot_cb <= 0:
                    how_text = (
                        f"Kỳ {target_date}, quỹ Đề 2 số (00–99 · 1.000 cb ăn 95.000 cb) hiện còn {nav_cb:,.0f} cb — "
                        "không giải ngân thêm, chỉ hiển thị số dự đoán G.ĐB tham chiếu."
                    )
                else:
                    num_str = active_picks[0]["number"] if active_picks else "—"
                    how_text = (
                        f"Kỳ {target_date}, ở mục Đề 2 số G.ĐB (00–99 · 1.000 cb ăn 95.000 cb), Bot đánh bạch thủ số {num_str} "
                        f"với mức vốn cố định {tot_cb:,.0f} cb ({pct_nav:.2f}% quỹ Đề hiện tại; trúng ăn 95× = {tot_cb * 95:,.0f} cb)."
                    )
            else:
                if tot_cb <= 0:
                    how_text = (
                        f"Kỳ {target_date}, quỹ 3 càng Đề (000–999 · 1.000 cb ăn 900.000 cb) đã cạn vốn ({nav_cb:,.0f} cb) — "
                        "không giải ngân thêm, chỉ lưu số 3 càng G.ĐB tham chiếu."
                    )
                else:
                    num_str = active_picks[0]["number"] if active_picks else "—"
                    how_text = (
                        f"Kỳ {target_date}, ở mục 3 càng Đề G.ĐB (000–999 · 1.000 cb ăn 900.000 cb), Bot đánh bạch thủ số {num_str} "
                        f"với mức vốn cố định {tot_cb:,.0f} cb ({pct_nav:.2f}% quỹ 3 càng hiện tại; trúng ăn 900× = {tot_cb * 900:,.0f} cb)."
                    )

            pb_row = conn.execute(
                "SELECT * FROM daily_predicted_boards WHERE draw_date = ? AND agent_id = ?",
                (target_date, agent_id),
            ).fetchone()
            pb_obj = None
            if pb_row:
                hl_mode = "lo2" if target == "lo2_nhay" else ("de2_gdb" if target == "de2" else "de3_gdb")
                pb_obj = {
                    "prizes": json.loads(pb_row["prizes_json"]),
                    "heads_table": json.loads(pb_row["heads_json"]),
                    "highlighted_lo2": json.loads(pb_row["highlighted_json"]) if target == "lo2_nhay" else [],
                    "highlight_mode": hl_mode,
                    "highlight_target_number": active_picks[0]["number"] if (active_picks and target != "lo2_nhay") else None,
                    "summary_note": pb_row["summary_note"],
                }

            today_info.update(
                {
                    "total_alloc_cb": tot_cb,
                    "alloc_pct_of_nav": pct_nav,
                    "is_event_surge": is_surge,
                    "event_tags": ev_tags,
                    "how_it_bets_today": how_text,
                    "picks": active_picks,
                    "lo2_picks": by_kind["lo2_nhay"],
                    "de2_pick": by_kind["de2"][0]["number"] if by_kind["de2"] else None,
                    "de3_pick": by_kind["de3"][0]["number"] if by_kind["de3"] else None,
                    "predicted_board": pb_obj,
                }
            )

        # Recent settled daily performance STRICTLY for selected target (lo2_nhay | de2 | de3)
        port_rows = conn.execute(
            """
            SELECT draw_date, ending_cb, daily_pnl_cb, cumulative_roi, max_drawdown, hit_rate_30d, v3_weight
            FROM daily_portfolio
            WHERE agent_id = ? AND target_kind = ?
            ORDER BY draw_date DESC
            LIMIT ?
            """,
            (agent_id, target, history_days),
        ).fetchall()
        hist_dates = [r["draw_date"] for r in port_rows]
        hist_allocs_by_date: dict[str, list[dict[str, Any]]] = {}
        if hist_dates:
            placeholders = ",".join("?" for _ in hist_dates)
            ha_rows = conn.execute(
                f"""
                SELECT draw_date, number_str, alloc_cb, hit_count, gross_return_cb, net_pnl_cb, is_event_surge, event_tags, reasoning
                FROM daily_allocations
                WHERE agent_id = ? AND target_kind = ? AND draw_date IN ({placeholders})
                ORDER BY draw_date DESC, alloc_cb DESC
                """,
                [agent_id, target, *hist_dates],
            ).fetchall()
            for r in ha_rows:
                hist_allocs_by_date.setdefault(r["draw_date"], []).append(
                    {
                        "number": r["number_str"],
                        "alloc_cb": float(r["alloc_cb"]),
                        "hit_count": int(r["hit_count"]) if r["hit_count"] is not None else 0,
                        "gross_return_cb": float(r["gross_return_cb"] or 0.0),
                        "net_pnl_cb": float(r["net_pnl_cb"] or 0.0),
                        "is_event_surge": bool(r["is_event_surge"]),
                        "event_tags": r["event_tags"],
                        "reasoning": r["reasoning"],
                    }
                )

        recent_history: list[dict[str, Any]] = []
        for pr in port_rows:
            d_str = pr["draw_date"]
            picks_d = hist_allocs_by_date.get(d_str, [])
            recent_history.append(
                {
                    "draw_date": d_str,
                    "ending_cb": float(pr["ending_cb"]),
                    "daily_pnl_cb": float(pr["daily_pnl_cb"]),
                    "cumulative_roi_pct": round(float(pr["cumulative_roi"]) * 100.0, 2),
                    "total_staked_cb": sum(p["alloc_cb"] for p in picks_d),
                    "hits_total": sum(p["hit_count"] for p in picks_d),
                    "n_picks": len(picks_d),
                    "is_event_surge": any(p["is_event_surge"] for p in picks_d),
                    "picks": picks_d,
                }
            )
        conn.close()

        d2_row = lb_all_targets["de2"][agent_id]
        d3_row = lb_all_targets["de3"][agent_id]
        return {
            "active_target": target,
            "targets_summary": targets_summary,
            "profile": {
                "rank": int(agent["rank"]),
                "agent_id": agent["agent_id"],
                "display_name": agent["display_name"],
                "category": agent["category"],
                "sizing_rule": tmeta["sizing_note"] or agent["sizing_rule"],
                "event_trigger_code": agent["event_trigger_code"],
                "status": "BANKRUPT" if float(agent["ending_cb"]) < 1_000.0 else agent["status"],
                "bankrupt_date": agent.get("bankrupt_date") if target == "lo2_nhay" else None,
                "description": agent["description"],
                "weakness_note": agent["weakness_note"],
                "target_kind": target,
                "target_short_name": tmeta["short_name"],
                "target_title": tmeta["title"],
                "asset_label": tmeta["asset_label"],
                "payout_label": tmeta["payout_label"],
                "baseline_note": tmeta["baseline_note"],
                "initial_cb": float(agent["initial_cb"]),
                "ending_cb": float(agent["ending_cb"]),
                "cumulative_roi_pct": round(float(agent["cumulative_roi"]) * 100.0, 2),
                "max_drawdown_pct": round(float(agent["max_drawdown"]) * 100.0, 2),
                "hit_rate_30d_pct": round(float(agent["hit_rate_30d"]) * 100.0, 2),
                "hit_rate_all_pct": round(float(agent["hit_rate_all"]) * 100.0, 2),
                "normal_hit_rate_pct": round(float(agent["normal_hit_rate"]) * 100.0, 2),
                "event_hit_rate_pct": round(float(agent["event_hit_rate"]) * 100.0, 2),
                "event_days_count": int(agent["event_days_count"]),
                "event_vs_normal_p": float(agent["event_vs_normal_p"]),
                "v3_weight": float(agent["v3_weight"]),
                "paired_pvalue_all": float(agent["paired_pvalue_all"]),
                "referee_label": agent["referee_label"],
                "de2_ending_cb": float(d2_row.get("ending_cb", agent["initial_cb"])),
                "de2_roi_pct": round(float(d2_row.get("cumulative_roi", 0.0)) * 100.0, 2),
                "de3_ending_cb": float(d3_row.get("ending_cb", agent["initial_cb"])),
                "de3_roi_pct": round(float(d3_row.get("cumulative_roi", 0.0)) * 100.0, 2),
            },
            "today": today_info,
            "recent_history": recent_history,
        }

    @app.get("/api/v1/arena/commitments")
    def arena_commitments(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        conn = connect_db(_ensure_db())
        rows = conn.execute(
            "SELECT draw_date, committed_at, sha256_hash, status, revealed_at FROM daily_commitments ORDER BY draw_date DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return {"visibility_mode": _vis_mode(), "commitments": [dict(r) for r in rows]}

    @app.get("/api/v1/arena/commitments/{draw_date}")
    def arena_commitment_detail(draw_date: str) -> dict[str, Any]:
        conn = connect_db(_ensure_db())
        row = conn.execute("SELECT * FROM daily_commitments WHERE draw_date = ?", (draw_date,)).fetchone()
        conn.close()
        if not row:
            raise HTTPException(status_code=404, detail=f"Không có bản ghi SHA-256 ngày {draw_date}.")
        return format_public_commitment(dict(row), visibility_mode=_vis_mode())

    @app.post("/api/v1/arena/custom-event")
    def add_custom_event(req: CustomEventRequest) -> dict[str, Any]:
        conn = connect_db(_ensure_db())
        target_date = req.draw_date or get_latest_commitment_date(conn)
        if not target_date:
            conn.close()
            raise HTTPException(status_code=400, detail="Chưa có kỳ sắp quay để gắn sự kiện.")
        c_row = conn.execute("SELECT status FROM daily_commitments WHERE draw_date = ?", (target_date,)).fetchone()
        if c_row and c_row["status"] == "REVEALED":
            conn.close()
            raise HTTPException(status_code=400, detail=f"Kỳ {target_date} đã mở khóa kết quả, không thể thêm sự kiện.")
        conn.execute(
            "INSERT INTO custom_user_events (draw_date, created_at, title, detail) VALUES (?, ?, ?, ?)",
            (target_date, datetime.now().isoformat(timespec="seconds"), req.title.strip(), req.detail.strip()),
        )
        conn.commit()
        conn.close()
        # Re-run commit for target_date so bot_event_llm immediately incorporates the new event
        res = commit_next_draw(project_root, for_date=target_date, fetch_external=False, db_path=target_db)
        return {"status": "re_committed", "event_added": req.title, "commitment": res}

    # --- 4. Number Lookup & Agent Chatbot ---
    @app.get("/api/v1/arena/number-lookup/{number}")
    def number_lookup(number: str, draw_date: str | None = None) -> dict[str, Any]:
        digits = "".join(ch for ch in number if ch.isdigit())
        if len(digits) == 2:
            return tool_lookup_number_picks(
                project_root, numbers_2=[digits], draw_date=draw_date, visibility_mode=_vis_mode(), db_path=target_db
            )
        if len(digits) == 3:
            return tool_lookup_number_picks(
                project_root,
                numbers_2=[digits[-2:]],
                numbers_3=[digits],
                draw_date=draw_date,
                visibility_mode=_vis_mode(),
                db_path=target_db,
            )
        raise HTTPException(status_code=400, detail="Hãy nhập số 2 chữ số (00-99) hoặc 3 càng (000-999).")

    @app.post("/api/v1/chat/ask")
    def chat_ask(req: ChatRequest) -> dict[str, Any]:
        _ensure_db()
        return handle_chat_message(
            project_root,
            message=req.message,
            draw_date=req.draw_date,
            visibility_mode=_vis_mode(),
            db_path=target_db,
        )

    # --- 5. Safe 21-Year Rule Lab ---
    @app.get("/api/v1/lab/fields")
    def lab_fields() -> dict[str, Any]:
        return {"fields": [{"name": k, "label": v} for k, v in ALLOWED_FIELDS.items()]}

    @app.post("/api/v1/lab/backtest")
    def lab_backtest(spec: RuleSpec) -> dict[str, Any]:
        try:
            return run_rule_backtest(project_root, spec)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/lab/text-to-rule")
    def lab_text_to_rule(req: TextToRuleRequest) -> dict[str, Any]:
        router = GeminiRouter(project_root)
        spec, parser_used = translate_vietnamese_to_rule(req.text, router=router)
        return {"rule": spec.model_dump(), "parser_used": parser_used}

    # --- 6. Daily Commentary & 5-Cage Anomaly Monitor ---
    @app.get("/api/v1/arena/commentary/latest")
    def commentary_latest() -> dict[str, Any]:
        conn = connect_db(_ensure_db())
        row = conn.execute("SELECT * FROM daily_commentaries ORDER BY draw_date DESC LIMIT 1").fetchone()
        conn.close()
        if not row:
            return {"draw_date": None, "headline": "Chưa có bản tin tổng kết", "summary_md": ""}
        d = dict(row)
        d["highlights"] = json.loads(d.pop("highlights_json") or "{}")
        return d

    @app.get("/api/v1/monitor/cages")
    def monitor_cages() -> dict[str, Any]:
        rep_dir = project_root / "experiments" / "reports"
        out: dict[str, Any] = {}
        for key, fname in [
            ("a2_extended_scan", "a2_extended_scan_summary.json"),
            ("gate_verdict", "gate_verdict.json"),
            ("deep_107_md", "deep_107digit_signal_scan.md"),
        ]:
            p = rep_dir / fname
            if p.exists():
                if fname.endswith(".json"):
                    out[key] = json.loads(p.read_text(encoding="utf-8"))
                else:
                    out[key] = p.read_text(encoding="utf-8")
        return out

    # Serve built React static files if web/dist exists
    dist_dir = project_root / "web" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="static")

    return app


app = create_app()
