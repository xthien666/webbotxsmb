"""Tool-Calling Arena Chatbot: User Number Lookup, 21y Dossier, Leaderboard, Text-to-Backtest & Stat Explainer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.multiplicity_wor import EXACT_LO2_COUNT_MEAN, EXACT_XIEN2_PRIOR
from src.arena.commit_reveal import format_public_commitment, get_visibility_mode
from src.arena.db import (
    connect_db,
    fetch_daily_events,
    fetch_leaderboard,
    get_db_path,
    get_latest_commitment_date,
)
from src.arena.llm_service import GeminiRouter, synthesize_chat_response_llm
from src.arena.rule_dsl import get_cached_full_panel, run_rule_backtest, translate_vietnamese_to_rule
from src.data.schema import EXACT_LOTO27_PRIOR


def extract_user_numbers(text: str) -> tuple[list[str], list[str]]:
    """
    Extract 2-digit (00..99) and 3-digit (000..999) lottery numbers from Vietnamese user message,
    ignoring obvious non-lottery tokens like years (2005..2026), percentages, or day counts ('10 ngày').
    """
    cleaned = re.sub(r"\b(19|20)\d{2}\b", " ", text)
    cleaned = re.sub(r"\b\d+\s*(%|ngày|kỳ|năm|nháy|điểm|cb|lần|bot|top|hạng)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(top|hạng|bot|cầu|lag|g\.?)\s*\d+\b", " ", cleaned, flags=re.IGNORECASE)

    nums_2: list[str] = []
    nums_3: list[str] = []
    for tok in re.findall(r"\b\d{2,3}\b", cleaned):
        if len(tok) == 2 and tok not in nums_2:
            nums_2.append(tok)
        elif len(tok) == 3 and tok not in nums_3:
            nums_3.append(tok)
    return nums_2[:6], nums_3[:4]


def tool_number_dossier(root: Path, number_str: str, station_override: str | None = None) -> dict[str, Any]:
    """Tool 2: 21-year factual statistical dossier for a single 2-digit number (00..99)."""
    num_s = str(number_str).zfill(2)[-2:]
    k = int(num_s)
    panel = get_cached_full_panel(root)
    draws: pd.DataFrame = panel["draws"]
    lo2_cnt = panel["lo2_count"][:, k]  # (N,)
    lo2_any = panel["lo2_any"][:, k]    # (N,)
    de2 = panel["de2_onehot"][:, k]     # (N,)
    n = len(draws)

    hit_idx = np.where(lo2_any > 0.5)[0]
    current_gap = int((n - 1) - hit_idx[-1]) if len(hit_idx) > 0 else n
    gaps = np.diff(hit_idx) if len(hit_idx) > 1 else np.array([4.2])
    mean_gap = float(gaps.mean())
    max_gap = int(gaps.max())

    gdb_idx = np.where(de2 > 0.5)[0]
    gap_gdb = int((n - 1) - gdb_idx[-1]) if len(gdb_idx) > 0 else n
    last_gdb_date = str(draws["draw_date"].iloc[gdb_idx[-1]]) if len(gdb_idx) > 0 else None

    st_name = station_override or str(draws["station"].iloc[-1])
    st_mask = (draws["station"] == st_name).to_numpy()
    st_sub = lo2_any[st_mask][-100:]
    st_rate_100 = float(st_sub.mean()) if len(st_sub) > 0 else EXACT_LOTO27_PRIOR

    last_date = str(draws["draw_date"].iloc[-1])
    return {
        "number": num_s,
        "as_of_draw": last_date,
        "total_draws_21y": int(n),
        "current_gap_days": current_gap,
        "mean_gap_days": round(mean_gap, 2),
        "max_gap_21y": max_gap,
        "gap_ratio": round(current_gap / max(mean_gap, 0.1), 2),
        "hits_last_7d": int(round(float(lo2_cnt[-7:].sum()))),
        "hits_last_30d": int(round(float(lo2_cnt[-30:].sum()))),
        "hits_last_100d": int(round(float(lo2_cnt[-100:].sum()))),
        "avg_nhay_365d": round(float(lo2_cnt[-365:].mean()), 4),
        "avg_nhay_21y": round(float(lo2_cnt.mean()), 4),
        "exact_wor_nhay_baseline": EXACT_LO2_COUNT_MEAN,
        "exact_wor_binary_baseline": round(EXACT_LOTO27_PRIOR, 6),
        "station": st_name,
        "station_hit_rate_100": round(st_rate_100, 4),
        "gap_gdb_days": gap_gdb,
        "last_gdb_date": last_gdb_date,
        "prev_day_hits": int(round(float(lo2_cnt[-1]))),
    }


def tool_lookup_number_picks(
    root: Path,
    numbers_2: list[str],
    numbers_3: list[str] | None = None,
    draw_date: str | None = None,
    visibility_mode: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """
    Tool 1: Match user-chosen numbers against ALL 11 Arena AI Bots for the active draw date,
    returning each matching bot's current rank, NAV cb, ROI %, 30d & all-time hit rate,
    cb allocation on that number, event tags, reasoning, and Trọng tài v3 verdict.
    Respects ARENA_VISIBILITY_MODE (LIVE_PREVIEW vs COMMIT_REVEAL).
    """
    mode = get_visibility_mode(visibility_mode)
    conn = connect_db(db_path or get_db_path(root))
    target_date = draw_date or get_latest_commitment_date(conn)
    lb = fetch_leaderboard(conn, target_kind="lo2_nhay")
    lb_map = {r["agent_id"]: r for r in lb}

    if not target_date:
        conn.close()
        return {"error": "Chưa có phiên dự đoán nào trong cơ sở dữ liệu.", "matches": []}

    c_row = conn.execute("SELECT * FROM daily_commitments WHERE draw_date = ?", (target_date,)).fetchone()
    if not c_row:
        conn.close()
        return {"error": f"Không tìm thấy dữ liệu kỳ {target_date}.", "matches": []}

    pub = format_public_commitment(dict(c_row), visibility_mode=mode)
    events_today = fetch_daily_events(conn, target_date)

    # If COMMIT_REVEAL hides locked picks, return commitment hash + 21y dossiers only!
    if pub["picks_hidden"]:
        conn.close()
        return {
            "draw_date": target_date,
            "status": pub["status"],
            "visibility_mode": mode,
            "picks_hidden": True,
            "sha256_hash": pub["sha256_hash"],
            "notice": pub["notice"],
            "dossiers": [tool_number_dossier(root, n) for n in numbers_2],
        }

    # Query exact allocations for target_date
    alloc_rows = conn.execute(
        "SELECT * FROM daily_allocations WHERE draw_date = ? ORDER BY alloc_cb DESC",
        (target_date,),
    ).fetchall()
    conn.close()

    total_active_bots = len(lb)
    results_per_number: list[dict[str, Any]] = []

    for num_s in numbers_2:
        ns = str(num_s).zfill(2)[-2:]
        matching_lo2: list[dict[str, Any]] = []
        matching_de2: list[dict[str, Any]] = []
        for al in alloc_rows:
            if al["number_str"] != ns:
                continue
            aid = al["agent_id"]
            info = lb_map.get(aid, {})
            entry = {
                "agent_id": aid,
                "display_name": info.get("display_name", aid),
                "rank": int(info.get("rank", 99)),
                "status": info.get("status", "ACTIVE"),
                "ending_cb": float(info.get("ending_cb", 10_000_000.0)),
                "cumulative_roi_pct": round(float(info.get("cumulative_roi", 0.0)) * 100.0, 2),
                "hit_rate_30d_pct": round(float(info.get("hit_rate_30d", 0.0)) * 100.0, 2),
                "hit_rate_all_pct": round(float(info.get("hit_rate_all", 0.0)) * 100.0, 2),
                "event_hit_rate_pct": round(float(info.get("event_hit_rate", 0.0)) * 100.0, 2),
                "normal_hit_rate_pct": round(float(info.get("normal_hit_rate", 0.0)) * 100.0, 2),
                "alloc_cb": float(al["alloc_cb"]),
                "prob_est": float(al["prob_est"]),
                "is_event_surge": bool(al["is_event_surge"]),
                "event_tags": str(al["event_tags"] or ""),
                "reasoning": str(al["reasoning"] or ""),
                "v3_weight": round(float(info.get("v3_weight", 0.0)), 4),
                "v3_pvalue": round(float(info.get("paired_pvalue_all", 1.0)), 4),
                "referee_label": str(info.get("referee_label", "")),
            }
            if al["target_kind"] == "lo2_nhay":
                matching_lo2.append(entry)
            elif al["target_kind"] == "de2":
                matching_de2.append(entry)

        matching_lo2.sort(key=lambda x: x["rank"])
        matching_de2.sort(key=lambda x: x["rank"])
        triggered_events = [
            {"event_code": e["event_code"], "title": e["title"], "detail": e["detail"]}
            for e in events_today
            if ns in e.get("affected_numbers", [])
        ]
        results_per_number.append(
            {
                "number": ns,
                "consensus_lo2_count": len(matching_lo2),
                "total_bots": total_active_bots,
                "matching_bots_lo2": matching_lo2,
                "matching_bots_de2": matching_de2,
                "active_events_on_number": triggered_events,
                "dossier_21y": tool_number_dossier(root, ns),
                "v3_reality_check": (
                    f"Xác suất nền chính xác Exact Tier-WOR cho số {ns} là {EXACT_LOTO27_PRIOR*100:.2f}% "
                    f"(0.270 nháy/kỳ). Ngay cả khi nhiều Bot Top đầu trùng số, hãy luôn kiểm tra p-value của Trọng tài v3."
                ),
            }
        )

    results_3d: list[dict[str, Any]] = []
    for num3 in (numbers_3 or []):
        n3 = str(num3).zfill(3)[-3:]
        m3 = []
        for al in alloc_rows:
            if al["target_kind"] == "de3" and al["number_str"] == n3:
                info = lb_map.get(al["agent_id"], {})
                m3.append(
                    {
                        "agent_id": al["agent_id"],
                        "display_name": info.get("display_name", al["agent_id"]),
                        "rank": int(info.get("rank", 99)),
                        "alloc_cb": float(al["alloc_cb"]),
                    }
                )
        results_3d.append({"number_3d": n3, "matching_bots_de3": sorted(m3, key=lambda x: x["rank"])})

    return {
        "draw_date": target_date,
        "status": pub["status"],
        "visibility_mode": mode,
        "picks_hidden": False,
        "sha256_hash": pub["sha256_hash"],
        "matches_2d": results_per_number,
        "matches_3d": results_3d,
    }


def tool_explain_stats(topic_text: str, lb: list[dict[str, Any]]) -> dict[str, Any]:
    """Tool 5: Grounded quantitative explanations anchored to live Arena leaderboard data."""
    low = topic_text.lower()
    leader = lb[0] if lb else {}
    mart = next((a for a in lb if a["agent_id"] == "bot_martingale"), None)
    kelly = next((a for a in lb if a["agent_id"] == "bot_v4_kelly"), None)
    glossary = {
        "p_value": (
            f"p-value đo xác suất chuỗi thắng hiện tại chỉ do ngẫu nhiên. Ví dụ Bot #1 ({leader.get('display_name', 'N/A')}) "
            f"có p = {leader.get('paired_pvalue_all', 1.0):.3f}: nếu p > 0.05 thì lợi nhuận cb đang có chưa chứng minh được kỹ năng vượt chọn bừa."
        ),
        "tier_wor": (
            f"Exact Tier-WOR là quy luật không hoàn lại nội hạng của XSMB (G.7 gồm 4 số khác nhau → xác suất nền Lô 27 chính xác là "
            f"{EXACT_LOTO27_PRIOR*100:.4f}%, kỳ vọng 0.2700 nháy/số/kỳ, Xiên 2 là {EXACT_XIEN2_PRIOR*100:.4f}%)."
        ),
        "martingale": (
            f"Gấp thếp (Martingale) nhân đôi cược sau mỗi kỳ lỗ. Trên dữ liệu thật, {mart['display_name'] if mart else 'Bot Gấp Thếp'} "
            f"hiện có trạng thái {mart['status'] if mart else 'N/A'} (NAV {mart['ending_cb']:,.0f} cb) — minh chứng rủi ro phá sản."
        ),
        "kelly": (
            f"Fractional Kelly chỉ giải ngân cb khi cận dưới kỳ vọng EV_LCB > 0. Hiện {kelly['display_name'] if kelly else 'Bot v4 Kelly'} "
            f"giữ {kelly['ending_cb']:,.0f} cb (ROI {kelly['cumulative_roi']*100:+.2f}%) nhờ kỷ luật đứng ngoài khi không có lợi thế."
        ),
        "log_loss": "Log-Loss phạt nặng các dự đoán tự tin sai. Trọng tài v3 dùng Fixed-Share EG cập nhật trọng số từng Bot dựa trên Log-Loss hàng ngày.",
        "regression": "Hồi quy về trung bình (Regression to the Mean): bot vừa có chuỗi thắng 30 ngày nhờ may mắn sẽ dần tụt về tỷ lệ nền 23.82% ở các kỳ tiếp theo.",
    }
    selected = []
    for k, desc in glossary.items():
        if k.replace("_", " ") in low or k in low or (k == "p_value" and ("ăn may" in low or "p-value" in low or "pvalue" in low)):
            selected.append(desc)
    if not selected:
        selected = [glossary["p_value"], glossary["tier_wor"], glossary["regression"]]
    return {"explanations": selected, "leader_snapshot": leader}


def handle_chat_message(
    root: Path,
    message: str,
    draw_date: str | None = None,
    visibility_mode: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """
    Main Agent Chatbot entrypoint:
      1. Routes intent cleanly to the 5 deterministic backend tools.
      2. Synthesizes crisp Vietnamese answer via Gemini primary tier (gemini-3-flash-preview)
         with automatic lite + deterministic fallback.
      3. Returns both `reply_md` and structured `cards` for UI rendering.
    """
    msg = (message or "").strip()
    low = msg.lower()
    router = GeminiRouter(root)
    conn = connect_db(db_path or get_db_path(root))
    lb = fetch_leaderboard(conn, target_kind="lo2_nhay")
    conn.close()

    nums_2, nums_3 = extract_user_numbers(msg)
    is_backtest = any(kw in low for kw in ("backtest", "kiểm chứng", "chạy thử", "21 năm", "nếu đánh", "quy tắc"))
    is_debate = any(kw in low for kw in ("tranh luận", "phản biện", "đối chất"))
    is_explain = any(kw in low for kw in ("p-value", "pvalue", "log-loss", "logloss", "ece", "tier-wor", "tại sao", "giải thích", "gấp thếp", "kelly", "hồi quy"))
    is_leaderboard = any(kw in low for kw in ("bảng xếp hạng", "top", "đứng đầu", "ai thắng", "hạng 1", "cháy tài khoản"))

    tool_data: dict[str, Any] = {}
    cards: list[dict[str, Any]] = []
    fallback_lines: list[str] = []

    # Intent 1: User entered numbers -> lookup matching bots + 21y dossier!
    if nums_2 or nums_3:
        lookup = tool_lookup_number_picks(
            root,
            numbers_2=nums_2,
            numbers_3=nums_3,
            draw_date=draw_date,
            visibility_mode=visibility_mode,
            db_path=db_path,
        )
        tool_data["number_lookup"] = lookup
        cards.append({"type": "number_lookup", "data": lookup})

        if lookup.get("picks_hidden"):
            fallback_lines.append(f"**Kỳ {lookup['draw_date']}** đang ở chế độ `COMMIT_REVEAL` (SHA-256: `{lookup['sha256_hash'][:16]}...`). Dưới đây là hồ sơ 21 năm của các số bạn nhập:")
            for dos in lookup.get("dossiers", []):
                fallback_lines.append(
                    f"- Số **`{dos['number']}`**: gan hiện tại **{dos['current_gap_days']} ngày** (TB `{dos['mean_gap_days']}`, max `{dos['max_gap_21y']}`), "
                    f"30 ngày qua về `{dos['hits_last_30d']}` nháy, đài `{dos['station']}` đạt `{dos['station_hit_rate_100']*100:.1f}%`."
                )
        else:
            fallback_lines.append(f"### Đối chiếu số bạn chọn cho kỳ **{lookup.get('draw_date')}** *(SHA-256: `{str(lookup.get('sha256_hash', ''))[:12]}...`)*")
            for item in lookup.get("matches_2d", []):
                ns = item["number"]
                bots = item["matching_bots_lo2"]
                dos = item["dossier_21y"]
                if bots:
                    fallback_lines.append(f"\n**Số `{ns}` — Có `{len(bots)}/{item['total_bots']}` AI Bot hôm nay cùng chọn (Lô 2 số):**")
                    for b in bots:
                        surge_txt = f" · Sự kiện `{b['event_tags']}`" if b["event_tags"] else ""
                        fallback_lines.append(
                            f"- **#{b['rank']} {b['display_name']}** (`{b['ending_cb']:,.0f} cb`, ROI `{b['cumulative_roi_pct']:+.1f}%`): "
                            f"phân bổ **`{b['alloc_cb']:,.0f} cb`**, tỷ lệ trúng 30d **`{b['hit_rate_30d_pct']:.1f}%`** (tổng `{b['hit_rate_all_pct']:.1f}%`){surge_txt} "
                            f"— Trọng tài v3: *{b['referee_label']}* (`p={b['v3_pvalue']:.3f}`)."
                        )
                else:
                    fallback_lines.append(f"\n**Số `{ns}` — Chưa có AI Bot nào chọn trong danh sách Lô hôm nay** (`0/{item['total_bots']}` bot).")
                fallback_lines.append(
                    f"  - *Hồ sơ 21 năm:* Gan hiện tại **{dos['current_gap_days']} ngày** (TB `{dos['mean_gap_days']}`, max `{dos['max_gap_21y']}`), "
                    f"7 ngày qua `{dos['hits_last_7d']}` nháy, 30 ngày `{dos['hits_last_30d']}` nháy, G.ĐB vắng `{dos['gap_gdb_days']}` kỳ."
                )
                if item["active_events_on_number"]:
                    ev_str = "; ".join(e["title"] for e in item["active_events_on_number"])
                    fallback_lines.append(f"  - *Sự kiện hôm nay gắn với `{ns}`:* {ev_str}.")
                fallback_lines.append(f"  - *Nhắc nhở Trọng tài v3:* {item['v3_reality_check']}")

            for item3 in lookup.get("matches_3d", []):
                b3 = item3["matching_bots_de3"]
                if b3:
                    b3_txt = ", ".join(f"#{x['rank']} {x['display_name']}" for x in b3)
                    fallback_lines.append(f"\n**3 càng `{item3['number_3d']}`:** trùng dự đoán phụ với {b3_txt}.")
                else:
                    fallback_lines.append(f"\n**3 càng `{item3['number_3d']}`:** chưa trùng với bot nào hôm nay.")

    # Intent 2: Text-to-Backtest (safe JSON DSL, no eval!)
    if is_backtest:
        spec, parser_used = translate_vietnamese_to_rule(msg, router=router)
        bt = run_rule_backtest(root, spec)
        tool_data["backtest"] = {k: v for k, v in bt.items() if k != "equity_curve"}
        cards.append({"type": "backtest", "data": bt, "parser_used": parser_used})
        fallback_lines.append(
            f"\n### Kết quả Backtest 21 năm (`{spec.start_year}–{spec.end_year}`, bảng `{spec.payout_table}`):\n"
            f"- Số lệnh: **`{bt['n_bets']:,}`** ({bt['n_bet_days']} ngày) | Vốn cuối: **`{bt['ending_cb']:,.0f} cb`** (khởi điểm `10,000,000 cb`)\n"
            f"- **Net ROI:** `{bt['net_roi']*100:+.2f}%` | **ROI bỏ top 1%:** `{bt['roi_drop_top1pct']*100:+.2f}%` | **Max Drawdown:** `{bt['max_drawdown']*100:.1f}%`\n"
            f"- **Permutation p-value:** `{bt['permutation_p']:.4f}` — *{bt['referee_verdict']}*"
        )

    # Intent 3: Leaderboard / Debate / Metric explanation
    if is_leaderboard or is_debate or (not tool_data and not is_explain):
        top5_lb = lb[:5]
        tool_data["leaderboard_top5"] = [
            {
                "rank": r["rank"],
                "display_name": r["display_name"],
                "ending_cb": r["ending_cb"],
                "roi_pct": round(r["cumulative_roi"] * 100.0, 2),
                "hit_rate_30d_pct": round(r["hit_rate_30d"] * 100.0, 2),
                "event_hit_rate_pct": round(r["event_hit_rate"] * 100.0, 2),
                "normal_hit_rate_pct": round(r["normal_hit_rate"] * 100.0, 2),
                "status": r["status"],
                "referee_label": r["referee_label"],
                "v3_pvalue": r["paired_pvalue_all"],
            }
            for r in top5_lb
        ]
        if not fallback_lines:
            fallback_lines.append("### Top 5 AI Bot hiện tại trên Sàn vốn ảo (`cb`):")
            for r in top5_lb:
                fallback_lines.append(
                    f"- **#{r['rank']} {r['display_name']}**: `{r['ending_cb']:,.0f} cb` (ROI `{r['cumulative_roi']*100:+.1f}%`, trúng 30d `{r['hit_rate_30d']*100:.1f}%`) — *{r['referee_label']}*."
                )

    if is_explain or is_debate:
        exp = tool_explain_stats(msg, lb)
        tool_data["stat_explanations"] = exp
        for line in exp["explanations"]:
            fallback_lines.append(f"- {line}")

    fallback_md = "\n".join(fallback_lines).strip() or "Bạn có thể nhập trực tiếp các số bạn quan tâm (ví dụ: `27, 68`), yêu cầu `backtest số gan > 12 ngày đuôi chẵn`, hoặc hỏi về bảng xếp hạng và chỉ số của Trọng tài v3."
    reply_md, model_used = synthesize_chat_response_llm(router, msg, tool_data, fallback_md)

    return {
        "reply_md": reply_md,
        "model_used": model_used,
        "detected_numbers_2d": nums_2,
        "detected_numbers_3d": nums_3,
        "cards": cards,
    }
