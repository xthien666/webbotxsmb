"""Two-tier Gemini LLM Service (gemini-3-flash-preview + gemini-3.1-flash-lite) with deterministic fallback."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


def load_env_config(root: Path | None = None) -> dict[str, str]:
    """Load .env cleanly from project root without ever logging the raw API key."""
    if root is not None:
        env_path = root / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)
    return {
        "api_key": os.environ.get("GEMINI_API_KEY", "").strip(),
        "primary_model": os.environ.get("GEMINI_PRIMARY_MODEL", "gemini-3-flash-preview").strip(),
        "lite_model": os.environ.get("GEMINI_LITE_MODEL", "gemini-3.1-flash-lite").strip(),
    }


class GeminiRouter:
    """
    Two-tier Gemini REST router:
      - tier='primary': tries GEMINI_PRIMARY_MODEL (gemini-3-flash-preview), falls back to lite on 429/503/error.
      - tier='lite': uses GEMINI_LITE_MODEL (gemini-3.1-flash-lite) directly.
      - Always fails softly returning (None, 'local_fallback') if key missing or quota exhausted.
    """

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, root: Path | None = None, timeout: float = 20.0) -> None:
        cfg = load_env_config(root)
        self.api_key = cfg["api_key"]
        self.primary_model = cfg["primary_model"]
        self.lite_model = cfg["lite_model"]
        self.timeout = float(timeout)

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key != "your_gemini_api_key_here")

    def generate(
        self,
        prompt: str,
        system_instruction: str = "",
        tier: str = "primary",
        json_mode: bool = False,
        temperature: float = 0.3,
        max_output_tokens: int = 900,
    ) -> tuple[str | None, str]:
        if not self.is_configured():
            return None, "local_fallback"

        if self.primary_model != self.lite_model:
            models_to_try = (
                [self.primary_model, self.lite_model]
                if tier == "primary"
                else [self.lite_model, self.primary_model]
            )
        else:
            models_to_try = [self.lite_model]

        for model_name in models_to_try:
            gen_cfg: dict[str, Any] = {
                "temperature": temperature,
                "maxOutputTokens": max(max_output_tokens, 2048) if "gemini-3" in model_name else max_output_tokens,
            }
            if json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            if "gemini-3-flash" in model_name:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}

            body: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
            if system_instruction:
                body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

            url = f"{self.BASE_URL}/{model_name}:generateContent?key={self.api_key}"
            for attempt in range(2):
                try:
                    resp = requests.post(url, json=body, timeout=self.timeout)
                    if resp.status_code == 200:
                        data = resp.json()
                        cands = data.get("candidates") or []
                        if cands:
                            parts = cands[0].get("content", {}).get("parts") or []
                            text = "".join(
                                str(p.get("text", "")) for p in parts if not p.get("thought")
                            ).strip()
                            if text:
                                return text, model_name
                        break
                    if resp.status_code == 429 and attempt == 0:
                        time.sleep(2.0)
                        continue
                    break
                except Exception:
                    break

        return None, "local_fallback"


def generate_event_bot_picks_llm(
    router: GeminiRouter,
    draw_date: str,
    station: str,
    events: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """
    Use lite Gemini tier to translate today's public RSS/weather/lunar/user events into
    5 simulated 2-digit picks (00..99) with concise Vietnamese reasoning.
    Falls back deterministically if API is unavailable.
    """
    ev_summary = "\n".join(
        f"- [{e.get('event_code')}] {e.get('title')}: {e.get('detail')}" for e in events[:10]
    )
    sys_prompt = (
        "Bạn là AI Sự Kiện (bot_event_llm) trong một sàn mô phỏng nghiên cứu thống kê XSMB bằng đơn vị ảo cb. "
        "Từ các sự kiện thời sự/thời tiết/lịch âm công khai trong ngày, hãy chọn đúng 5 số 2 chữ số (00 đến 99, giữ số 0 ở đầu) "
        "kèm lý do vui vẻ, ngắn gọn kiểu dân gian. Trả về JSON hợp lệ theo dạng: "
        '{"picks": [{"number": "07", "weight": 0.2, "reason": "..."}], "headline": "..."}. '
        "Không thêm markdown ngoài JSON."
    )
    user_prompt = f"Ngày quay: {draw_date} (đài {station}). Các sự kiện ghi nhận hôm nay:\n{ev_summary}"

    raw, model_used = router.generate(
        user_prompt,
        system_instruction=sys_prompt,
        tier="lite",
        json_mode=True,
        temperature=0.5,
        max_output_tokens=500,
    )

    if raw:
        try:
            parsed = json.loads(raw)
            picks = parsed.get("picks", [])
            cleaned: list[dict[str, Any]] = []
            seen: set[str] = set()
            for item in picks:
                num_str = "".join(ch for ch in str(item.get("number", "")) if ch.isdigit())
                if not num_str:
                    continue
                num_str = num_str[-2:].zfill(2)
                if num_str in seen:
                    continue
                seen.add(num_str)
                cleaned.append(
                    {
                        "number": num_str,
                        "weight": max(0.05, float(item.get("weight", 0.2))),
                        "reason": str(item.get("reason", "Liên hệ từ sự kiện ngày"))[:180],
                    }
                )
            if len(cleaned) >= 3:
                cleaned = cleaned[:5]
                w_sum = sum(p["weight"] for p in cleaned)
                for p in cleaned:
                    p["weight"] /= w_sum
                return cleaned, model_used
        except Exception:
            pass

    # Deterministic fallback extracting numbers from events + date
    cand_nums: list[tuple[str, str]] = []
    seen_fb: set[str] = set()
    for e in events:
        for n in e.get("affected_numbers", []):
            ns = str(n).zfill(2)[-2:]
            if ns.isdigit() and ns not in seen_fb:
                seen_fb.add(ns)
                cand_nums.append((ns, f"Gắn với sự kiện: {e.get('title', '')}"))
        for m in re.findall(r"\b(\d{2})\b", str(e.get("detail", ""))):
            if m not in seen_fb:
                seen_fb.add(m)
                cand_nums.append((m, f"Trích xuất từ tin: {e.get('title', '')}"))
    # Pad deterministically from date digits if fewer than 5
    d_digits = [int(ch) for ch in draw_date if ch.isdigit()]
    seed_val = sum((i + 1) * d for i, d in enumerate(d_digits))
    while len(cand_nums) < 5:
        ns = f"{(seed_val * 17 + len(cand_nums) * 23) % 100:02d}"
        if ns not in seen_fb:
            seen_fb.add(ns)
            cand_nums.append((ns, "Ghép theo lịch ngày & sự kiện công khai"))
    top5 = cand_nums[:5]
    return ([{"number": n, "weight": 0.2, "reason": r} for n, r in top5], "local_fallback")


def generate_daily_commentary_llm(
    router: GeminiRouter,
    draw_date: str,
    leaderboard: list[dict[str, Any]],
    events: list[dict[str, Any]],
    draw_gdb: str | None = None,
) -> dict[str, Any]:
    """Generate factual Vietnamese daily post-mortem grounded strictly in settled leaderboard numbers."""
    top3 = leaderboard[:3]
    in_debt = [a for a in leaderboard if float(a.get("ending_cb", 0.0)) < 0.0]
    e0 = next((a for a in leaderboard if a["agent_id"] == "bot_e0_random"), None)
    kelly = next((a for a in leaderboard if a["agent_id"] == "bot_v4_kelly"), None)

    facts = {
        "draw_date": draw_date,
        "gdb": draw_gdb,
        "top3": [
            {
                "rank": a["rank"],
                "name": a["display_name"],
                "ending_cb": round(a["ending_cb"], 0),
                "roi_pct": round(a["cumulative_roi"] * 100.0, 2),
                "daily_pnl_cb": round(a["daily_pnl_cb"], 0),
                "v3_pvalue": round(a["paired_pvalue_all"], 4),
                "referee_label": a["referee_label"],
            }
            for a in top3
        ],
        "e0_benchmark": {
            "ending_cb": round(e0["ending_cb"], 0) if e0 else None,
            "roi_pct": round(e0["cumulative_roi"] * 100.0, 2) if e0 else None,
        },
        "v4_bayes": {
            "ending_cb": round(kelly["ending_cb"], 0) if kelly else None,
            "roi_pct": round(kelly["cumulative_roi"] * 100.0, 2) if kelly else None,
        },
        "in_debt_bots": [
            {"name": a["display_name"], "ending_cb": round(a["ending_cb"], 0)} for a in in_debt
        ],
        "active_events_count": len(events),
    }

    sys_prompt = (
        "Bạn là Bình luận viên Khoa học Dữ liệu của XSMB AI Randomness Arena. "
        "Hãy viết bản tin tổng kết ngắn gọn (3–4 câu tiếng Việt, rõ ràng, khách quan, hơi hóm hỉnh) "
        "CHỈ sử dụng các con số có trong JSON sự thật được cung cấp (tuyệt đối không bịa số, không dùng từ VND, chỉ dùng đơn vị cb). "
        "Nhấn mạnh góc nhìn của Trọng tài v3 về kỹ năng vs ăn may ngắn hạn."
    )
    raw, model_used = router.generate(
        f"Dữ liệu thật sau kỳ quay:\n{json.dumps(facts, ensure_ascii=False)}",
        system_instruction=sys_prompt,
        tier="lite",
        temperature=0.35,
        max_output_tokens=360,
    )

    leader = top3[0] if top3 else None
    headline = (
        f"Kỳ {draw_date}: {leader['display_name']} dẫn đầu ({leader['ending_cb']:,.0f} cb, ROI {leader['cumulative_roi']*100:+.1f}%)"
        if leader
        else f"Tổng kết kỳ {draw_date}"
    )

    if raw:
        return {
            "provider": "gemini",
            "model_used": model_used,
            "headline": headline,
            "summary_md": raw,
            "highlights": facts,
        }

    # Deterministic factual Vietnamese fallback
    parts = []
    if draw_gdb:
        parts.append(f"Kết thúc kỳ quay **{draw_date}** (G.ĐB: `{draw_gdb}`).")
    if leader:
        parts.append(
            f"**{leader['display_name']}** đang tạm giữ hạng #1 với **{leader['ending_cb']:,.0f} cb** "
            f"(ROI `{leader['cumulative_roi']*100:+.2f}%`), nhưng Trọng tài v3 ghi nhận trạng thái: "
            f"*{leader['referee_label']}* (`p = {leader['paired_pvalue_all']:.3f}`)."
        )
    if kelly:
        parts.append(
            f"**{kelly['display_name']}** duy trì **{kelly['ending_cb']:,.0f} cb** (`{kelly['cumulative_roi']*100:+.2f}%`) "
            f"nhờ kỷ luật không giải ngân khi EV âm."
        )
    if in_debt:
        names = ", ".join(f"{b['display_name']} ({b['ending_cb']:,.0f} cb)" for b in in_debt[:4])
        parts.append(f"Các bot đang vay vốn âm để gỡ lỗ: **{names}**.")
    return {
        "provider": "deterministic",
        "model_used": "local_template",
        "headline": headline,
        "summary_md": " ".join(parts),
        "highlights": facts,
    }


def synthesize_chat_response_llm(
    router: GeminiRouter,
    user_message: str,
    tool_payload: dict[str, Any],
    fallback_md: str,
) -> tuple[str, str]:
    """Use primary Gemini tier (gemini-3-flash-preview) to write natural Vietnamese grounded strictly in tool data."""
    sys_prompt = (
        "Bạn là Trợ lý Định lượng của hệ thống XSMB AI Randomness Arena. "
        "Hãy trả lời ngắn gọn, dễ hiểu, trung thực khoa học bằng tiếng Việt, CHỈ dựa trên số liệu thật trong TOOL_DATA. "
        "Quy tắc cứng:\n"
        "1. Tuyệt đối KHÔNG bịa số, KHÔNG thay đổi xếp hạng, tỷ lệ trúng, p-value hay số cb trong TOOL_DATA.\n"
        "2. Luôn dùng đơn vị mô phỏng `cb` (không dùng VND), và không khuyến khích đặt cược tiền thật.\n"
        "3. Nếu người dùng hỏi về số họ chọn, nêu rõ bot nào hôm nay cùng chọn số đó, hạng hiện tại, tỷ lệ trúng, phân bổ cb và phán quyết Trọng tài v3 (nhắc rõ nếu p > 0.05 là chuỗi ăn may ngắn hạn).\n"
        "4. Trình bày gọn gàng bằng gạch đầu dòng Markdown."
    )
    compact = json.dumps(tool_payload, ensure_ascii=False)
    if len(compact) > 9000:
        compact = compact[:9000] + "...}"
    prompt = f"Câu hỏi người dùng: {user_message}\n\nTOOL_DATA (số liệu thật từ cơ sở dữ liệu):\n{compact}"
    raw, model_used = router.generate(
        prompt,
        system_instruction=sys_prompt,
        tier="primary",
        temperature=0.25,
        max_output_tokens=750,
    )
    if raw:
        return raw, model_used
    return fallback_md, "local_fallback"
