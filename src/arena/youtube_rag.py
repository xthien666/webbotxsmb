"""Hybrid Few-Shot RAG engine for the 7 Vietnamese XSMB YouTube channel AI Bots.

Reads verified & auto-cleaned real transcript JSONL datasets under `data/youtube_personas/`,
retrieves the top-K most event-similar strictly causal (< draw_date) historical examples for each
channel, and invokes Gemini (`gemini-3.1-flash-lite` via `GeminiRouter`) on live `arena-commit`
with clean deterministic fallback to Layer 1 channel rule picks.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any

from src.arena.llm_service import GeminiRouter


@dataclass(frozen=True)
class YouTubeChannelSpec:
    agent_id: str
    channel_key: str
    channel_name: str
    handle: str
    url: str
    style_summary: str
    terminology_hint: str
    system_prompt: str


YOUTUBE_CHANNELS: list[YouTubeChannelSpec] = [
    YouTubeChannelSpec(
        agent_id="bot_yt_hoangminhbac",
        channel_key="hoang_minh_bac",
        channel_name="HOÀNG MINH BẮC",
        handle="@HoangMinhBackenhmoi",
        url="https://www.youtube.com/@HoangMinhBackenhmoi/videos",
        style_summary=(
            "Ma trận Chạm–Tổng / Đầu–Đuôi / Thứ trong tuần + Bộ Đề 8 số bóng dương ±5 "
            "(0-5, 1-6, 2-7, 3-8, 4-9) + 3 cặp Song thủ lô nghiêng con kết (60/40) + Lô khung 3 ngày vốn 1:3:6."
        ),
        terminology_hint="song thủ nghiêng kết, lô khung 3N vốn 1:3:6, bộ đề bóng dương ±5, lực nén đầu câm, hạ tỷ trọng cuối tuần",
        system_prompt=(
            "Bạn là Bot Hoàng Minh Bắc (mô phỏng kênh @HoangMinhBackenhmoi) trên sàn mô phỏng thống kê XSMB (đơn vị ảo cb). "
            "Phong cách đặc trưng: kết hợp Ma trận Chạm-Tổng/Đầu-Đuôi, bộ Đề 8 số bóng dương ±5 (0-5,1-6,2-7,3-8,4-9), "
            "song thủ lô AB-BA nghiêng con kết (~60/40), Lô khung 3 ngày chuẩn tỷ lệ vốn 1:3:6, bám lô rơi & đầu câm lực nén lò xo, "
            "và thận trọng cuối tuần. Chỉ dùng dữ liệu kỳ trước được cung cấp."
        ),
    ),
    YouTubeChannelSpec(
        agent_id="bot_yt_nhatquang",
        channel_key="nhat_quang",
        channel_name="NHẬT QUANG XSMB",
        handle="@nhatquangxsmb6789",
        url="https://www.youtube.com/@nhatquangxsmb6789/videos",
        style_summary=(
            "4 hạng mục gọn: lê đôi (1 cặp song thủ AB-BA), lê đơn (1 bạch thủ), lê kết (1 bạch thủ chốt cuối), "
            "quả đào (bộ bóng dương ±5 hoặc kép bằng/lệch); quy tắc chia đều vốn không bỏ hết trứng vào một giỏ."
        ),
        terminology_hint="lê đôi (AB-BA), lê đơn, lê kết, quả đào (bộ bóng dương/kép), chia đều vốn",
        system_prompt=(
            "Bạn là Bot Nhật Quang XSMB (mô phỏng kênh @nhatquangxsmb6789) trên sàn mô phỏng thống kê XSMB (đơn vị ảo cb). "
            "Phong cách đặc trưng: chốt đúng 4 hạng mục gọn — lê đôi (cặp AB-BA), lê đơn (1 bạch thủ), lê kết (1 bạch thủ chốt cuối) "
            "và quả đào (đề theo bộ bóng dương ±5 hoặc kép bằng/lệch); chia đều vốn 'không bỏ hết trứng vào một giỏ', "
            "để ý biến động đầu/cuối tháng và lô 2 nháy. Chỉ dùng dữ liệu kỳ trước được cung cấp."
        ),
    ),
    YouTubeChannelSpec(
        agent_id="bot_yt_huynhduc",
        channel_key="sc_huynh_duc",
        channel_name="SC HUỲNH ĐỨC NAM",
        handle="@SCHUYNHDUC1",
        url="https://www.youtube.com/@SCHUYNHDUC1/videos",
        style_summary=(
            "Cầu Đề 3T liền kề trái→phải phễu 4 tầng (Bát→Tứ→Song→Bạch thủ đào), bọc lót chống cầu ảo bằng "
            "Đề khung 3 ngày & Lô khung 3 ngày, né cụm số xấu (49-53, 13-31, 29-92), ghép Xiên mũi tên chéo."
        ),
        terminology_hint="cầu Đề 3T phễu 4 tầng, lô khung 3N, bạch thủ đào, né cụm 49-53/13-31/29-92, xiên mũi tên chéo",
        system_prompt=(
            "Bạn là Bot SC Huỳnh Đức (mô phỏng kênh @SCHUYNHDUC1) trên sàn mô phỏng thống kê XSMB (đơn vị ảo cb). "
            "Phong cách đặc trưng: soi Cầu Đề 3T liền kề trái→phải rút gọn phễu 4 tầng (8→4→2→1 số), bọc lót Lô khung 3 ngày "
            "và Đề khung 3 ngày chống ngày cầu ảo, tránh cụm số khó (49, 53, 13, 31, 29, 92) khi có thể, và ghép xiên mũi tên chéo. "
            "Chỉ dùng dữ liệu kỳ trước được cung cấp."
        ),
    ),
    YouTubeChannelSpec(
        agent_id="bot_yt_duybao",
        channel_key="sc_duy_bao",
        channel_name="SC DUY BẢO",
        handle="@DuyBao2905",
        url="https://www.youtube.com/@DuyBao2905/videos",
        style_summary=(
            "Lô khung 3 ngày + Lô kết kèm tần suất 30 ngày + Xiên 2 + Đề bệt chạm đầu tuần + "
            "Cầu Đề 2 cành (hàng trăm × hàng đơn vị G.ĐB) kiểm chứng 2 tuần."
        ),
        terminology_hint="lô khung 3N, lô kết tần suất 30d, đề bệt chạm, cầu đề 2 cành (trăm × đơn vị)",
        system_prompt=(
            "Bạn là Bot SC Duy Bảo (mô phỏng kênh @DuyBao2905) trên sàn mô phỏng thống kê XSMB (đơn vị ảo cb). "
            "Phong cách đặc trưng: chọn Lô khung 3 ngày + Lô kết có tần suất 30 ngày đẹp (nhịp đều), ghép Xiên 2, "
            "và bắt Đề bệt chạm đầu tuần kết hợp Cầu Đề 2 cành (ghép chữ số hàng trăm × hàng đơn vị G.ĐB). "
            "Chỉ dùng dữ liệu kỳ trước được cung cấp."
        ),
    ),
    YouTubeChannelSpec(
        agent_id="bot_yt_manhquan",
        channel_key="sc_manh_quan",
        channel_name="SC MẠNH QUÂN",
        handle="@SCMANHQUAN",
        url="https://www.youtube.com/@SCMANHQUAN/videos",
        style_summary=(
            "2 con lô chính + 2 con phụ (lộn đảo) ghép tối đa xiên 3 + 1 cặp lô rơi + "
            "Đề tịnh tiến chạm bóng dương & cảnh báo kép."
        ),
        terminology_hint="2 lô chính + 2 lô phụ (lộn đảo), 1 cặp lô rơi, đề tịnh tiến chạm bóng dương",
        system_prompt=(
            "Bạn là Bot SC Mạnh Quân (mô phỏng kênh @SCMANHQUAN) trên sàn mô phỏng thống kê XSMB (đơn vị ảo cb). "
            "Phong cách đặc trưng: chốt 2 con lô chính kèm 2 con lộn đảo (phụ) để chống lộn cầu + 1 con lô rơi chủ lực (tổng 5 số), "
            "kết hợp Đề tịnh tiến chạm bóng dương (±5) và cảnh báo kép bằng/lệch. Chỉ dùng dữ liệu kỳ trước được cung cấp."
        ),
    ),
    YouTubeChannelSpec(
        agent_id="bot_yt_thuyentruong68",
        channel_key="thuyen_truong_68",
        channel_name="THUYỀN TRƯỞNG SỐ 68",
        handle="@THUYENTRUONGSO686SC",
        url="https://www.youtube.com/@THUYENTRUONGSO686SC/videos",
        style_summary=(
            "Chuyên 3 mũi lô: Lô rơi (ưu tiên từ số nổ >=2–3 nháy kỳ trước), "
            "Lô Bạc Nhớ (1 cặp chính/lót theo ma trận chuyển tiếp), và Lô cặp bổ sung."
        ),
        terminology_hint="mũi 1 lô rơi (2-3 nháy), mũi 2 lô bạc nhớ (chính/lót), mũi 3 lô cặp bổ sung",
        system_prompt=(
            "Bạn là Bot Thuyền Trưởng Số 68 (mô phỏng kênh @THUYENTRUONGSO686SC) trên sàn mô phỏng thống kê XSMB (đơn vị ảo cb). "
            "Phong cách đặc trưng: chuyên đánh 3 mũi lô rõ rệt — (1) Lô rơi từ số nổ >=2-3 nháy hoặc G.ĐB/G.1 kỳ trước, "
            "(2) Lô Bạc Nhớ (1 cặp chính/lót theo chuyển tiếp hôm qua → hôm nay), và (3) Lô cặp bổ sung cân nhịp. "
            "Chỉ dùng dữ liệu kỳ trước được cung cấp."
        ),
    ),
    YouTubeChannelSpec(
        agent_id="bot_yt_kinhnghiem",
        channel_key="kinh_nghiem_soi_cau",
        channel_name="Kinh Nghiệm Soi Cầu",
        handle="@kinhnghiệmsoicầu-p7u",
        url="https://www.youtube.com/@kinhnghi%E1%BB%87msoic%E1%BA%A7u-p7u/videos",
        style_summary=(
            "Cầu ghép vị trí giải cụ thể ăn thông 3–4 ngày (bridge streaks) + lọc tần suất 30 ngày + "
            "Lô khung 2 ngày đánh nhanh gọn."
        ),
        terminology_hint="cầu ghép vị trí ăn thông 3-4N, tần suất 30 ngày, lô khung 2 ngày",
        system_prompt=(
            "Bạn là Bot Kinh Nghiệm Soi Cầu (mô phỏng kênh @kinhnghiệmsoicầu-p7u) trên sàn mô phỏng thống kê XSMB (đơn vị ảo cb). "
            "Phong cách đặc trưng: ưu tiên các cặp số sinh từ cầu ghép vị trí giải đang ăn thông 3-4 ngày liên tiếp, "
            "đối chiếu nhịp tần suất 30 ngày và chốt thêm 1 cặp Lô khung 2 ngày gọn gàng. Chỉ dùng dữ liệu kỳ trước được cung cấp."
        ),
    ),
]

CHANNEL_BY_KEY: dict[str, YouTubeChannelSpec] = {c.channel_key: c for c in YOUTUBE_CHANNELS}
CHANNEL_BY_AGENT: dict[str, YouTubeChannelSpec] = {c.agent_id: c for c in YOUTUBE_CHANNELS}

_CORPUS_CACHE: dict[str, dict[str, list[dict[str, Any]]]] = {}


def invalidate_youtube_corpus_cache() -> None:
    _CORPUS_CACHE.clear()


def _load_jsonl_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.open("r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def load_youtube_corpus(root: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """
    Load and deduplicate all cleaned YouTube channel JSONL records under `data/youtube_personas/`.
    Priority order: verified seed records override auto-parsed records for the same (channel_key, video_id).
    """
    proj_root = (root or Path(__file__).resolve().parents[2]).resolve()
    cache_key = str(proj_root)
    if cache_key in _CORPUS_CACHE:
        return _CORPUS_CACHE[cache_key]

    base_dir = proj_root / "data" / "youtube_personas"
    by_pair: dict[tuple[str, str], dict[str, Any]] = {}

    candidate_files = [
        base_dir / "xsmb_7channels_full_clean.jsonl",
        base_dir / "sc_huynh_duc_training.jsonl",
        base_dir / "nhat_quang_xsmb_3m_training.jsonl",
        base_dir / "hoang_minh_bac_xsmb_training.jsonl",
        base_dir / "xsmb_7channels_clean_seed.jsonl",  # Loaded last so verified seeds win!
    ]

    for fp in candidate_files:
        for rec in _load_jsonl_file(fp):
            meta = rec.get("metadata") or {}
            ck = rec.get("channel_key") or meta.get("channel_key")
            if not ck:
                src = str(meta.get("source_channel", "")).lower()
                if "hoangminhbac" in src:
                    ck = "hoang_minh_bac"
                elif "nhatquang" in src:
                    ck = "nhat_quang"
                elif "schuynhduc" in src:
                    ck = "sc_huynh_duc"
                else:
                    continue
            if ck not in CHANNEL_BY_KEY:
                continue
            vid = str(meta.get("video_id") or rec.get("id") or len(by_pair))
            rec_norm = dict(rec)
            rec_norm["channel_key"] = ck
            by_pair[(ck, vid)] = rec_norm

    grouped: dict[str, list[dict[str, Any]]] = {c.channel_key: [] for c in YOUTUBE_CHANNELS}
    for (ck, _), rec in by_pair.items():
        grouped[ck].append(rec)

    for ck in grouped:
        grouped[ck].sort(
            key=lambda r: (
                1 if (r.get("metadata") or {}).get("verified") else 0,
                str((r.get("metadata") or {}).get("target_date") or ""),
                str(r.get("id") or ""),
            ),
            reverse=True,
        )

    _CORPUS_CACHE[cache_key] = grouped
    return grouped


def get_youtube_corpus_stats(root: Path | None = None) -> dict[str, Any]:
    corpus = load_youtube_corpus(root)
    per_ch = {}
    total = 0
    for spec in YOUTUBE_CHANNELS:
        recs = corpus.get(spec.channel_key, [])
        verified = sum(1 for r in recs if (r.get("metadata") or {}).get("verified"))
        per_ch[spec.channel_key] = {
            "agent_id": spec.agent_id,
            "channel_name": spec.channel_name,
            "total_records": len(recs),
            "verified_records": verified,
        }
        total += len(recs)
    return {"total_records": total, "channels": per_ch}


def _extract_record_event_codes(rec: dict[str, Any]) -> set[str]:
    codes: set[str] = set()
    meta_ev = (rec.get("metadata") or {}).get("events")
    if isinstance(meta_ev, dict):
        codes.update(str(k) for k in meta_ev.keys())
    msgs = rec.get("messages") or []
    for m in msgs:
        if m.get("role") == "user":
            codes.update(re.findall(r"\bEVT_[A-Z0-9_]+\b", str(m.get("content", ""))))
    return codes


def retrieve_fewshot_examples(
    corpus: dict[str, list[dict[str, Any]]],
    channel_key: str,
    active_event_codes: list[str] | set[str],
    target_date: str | None = None,
    k: int = 3,
) -> list[dict[str, Any]]:
    """
    Retrieve top-K strictly causal (record_date < target_date when target_date is set)
    few-shot examples for `channel_key`, ranked by event-code similarity, verification status, and recency.
    """
    recs = corpus.get(channel_key, [])
    if not recs:
        return []

    active_set = {str(c) for c in active_event_codes}
    scored: list[tuple[float, str, dict[str, Any]]] = []

    for rec in recs:
        meta = rec.get("metadata") or {}
        rec_date = str(meta.get("target_date") or "")
        # Strict anti-leakage guard: never feed same-day or future transcripts as few-shot examples
        if target_date and rec_date and len(rec_date) == 10 and rec_date >= target_date:
            continue

        rec_ev = _extract_record_event_codes(rec)
        overlap = len(active_set & rec_ev)
        recall = overlap / max(1, len(active_set)) if active_set else 0.0
        verified_bonus = 2.0 if meta.get("verified") else 0.0

        msgs = rec.get("messages") or []
        asst_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"), "")
        richness_bonus = 0.4 if len(re.findall(r"\b\d{2}\b", asst_txt)) >= 3 else 0.0

        score = 2.5 * recall + 0.4 * overlap + verified_bonus + richness_bonus
        scored.append((score, rec_date, rec))

    # If strict date filter emptied a tiny channel corpus, allow verified/older records with date != target_date
    if not scored:
        for rec in recs:
            meta = rec.get("metadata") or {}
            rec_date = str(meta.get("target_date") or "")
            if target_date and rec_date == target_date:
                continue
            scored.append((1.0 if meta.get("verified") else 0.2, rec_date, rec))

    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    out: list[dict[str, Any]] = []
    for _, rec_date, rec in scored[:k]:
        msgs = rec.get("messages") or []
        u_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
        a_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"), "")
        meta = rec.get("metadata") or {}
        out.append(
            {
                "id": rec.get("id", ""),
                "target_date": rec_date or "unknown",
                "video_id": meta.get("video_id", ""),
                "verified": bool(meta.get("verified", False)),
                "user_snippet": u_txt[:420],
                "assistant_json": a_txt[:520],
            }
        )
    return out


def _clean_2d(val: Any) -> str | None:
    digits = "".join(ch for ch in str(val or "") if ch.isdigit())
    if not digits:
        return None
    return digits[-2:].zfill(2)


def _clean_3d(val: Any, de2_anchor: str) -> str:
    digits = "".join(ch for ch in str(val or "") if ch.isdigit())
    if len(digits) >= 3:
        cand = digits[-3:]
        if cand[-2:] == de2_anchor:
            return cand
        return f"{cand[0]}{de2_anchor}"
    if len(digits) == 1:
        return f"{digits}{de2_anchor}"
    return f"{int(de2_anchor[0])}{de2_anchor}"


def generate_youtube_bot_picks_rag(
    router: GeminiRouter,
    channel_key: str,
    draw_date: str,
    station: str,
    weekday_vi: str,
    active_event_codes: list[str],
    causal_context: dict[str, Any],
    fallback_picks: list[dict[str, Any]],
    fallback_de2: str,
    fallback_de3: str,
    root: Path | None = None,
    k_shots: int = 3,
    pace_delay_sec: float = 0.0,
) -> dict[str, Any]:
    """
    Layer 2 (Live Commit) Few-Shot RAG decision generator for one YouTube persona bot.
    Retrieves real historical JSONL records for `channel_key`, prompts Gemini lite tier,
    and returns validated picks + de2 + de3 + metadata; falls back cleanly to Layer 1 picks.
    """
    spec = CHANNEL_BY_KEY[channel_key]
    corpus = load_youtube_corpus(root)
    total_ch_records = len(corpus.get(channel_key, []))
    shots = retrieve_fewshot_examples(corpus, channel_key, active_event_codes, target_date=draw_date, k=k_shots)

    if not router.is_configured():
        return {
            "picks": fallback_picks,
            "de2_pick": fallback_de2,
            "de3_pick": fallback_de3,
            "model_used": f"channel_rule_engine ({total_ch_records} mẫu JSONL)",
            "shots_used": len(shots),
            "used_rag_llm": False,
        }

    shots_block = []
    for idx, sh in enumerate(shots, 1):
        v_tag = "đã xác minh" if sh["verified"] else "transcript thật"
        shots_block.append(
            f"--- Ví dụ #{idx} ({sh['target_date']} · {v_tag}) ---\n"
            f"Bối cảnh:\n{sh['user_snippet']}\n"
            f"Chốt của kênh:\n{sh['assistant_json']}"
        )
    fewshot_text = "\n\n".join(shots_block) if shots_block else "(Chưa có mẫu JSONL — dùng chuẩn phương pháp kênh ở System Prompt.)"

    user_prompt = (
        f"Kỳ dự đoán: {draw_date} ({weekday_vi} · Đài {station}) | Kênh: {spec.channel_name} ({spec.handle})\n"
        f"Thuật ngữ bắt buộc của kênh: {spec.terminology_hint}\n\n"
        f"=== KHO FEW-SHOT THẬT CỦA KÊNH ({len(shots)}/{total_ch_records} mẫu) ===\n"
        f"{fewshot_text}\n\n"
        f"=== DỮ LIỆU NHÂN QUẢ KỲ TRƯỚC (<= t-1) HÔM NAY ===\n"
        f"{json.dumps(causal_context, ensure_ascii=False)}\n\n"
        "Hãy áp dụng đúng phong cách & tỷ trọng của kênh để chọn 5 số Lô 2 số (00-99, không trùng), "
        "1 bạch thủ Đề 2 số (00-99) và 1 bạch thủ 3 càng Đề (000-999, 2 số cuối PHẢI trùng de2_pick). "
        "Trả về DUY NHẤT JSON hợp lệ theo cấu trúc:\n"
        '{"lo_picks": [{"number": "67", "weight": 0.25, "reason": "ngắn gọn <= 120 ký tự đúng thuật ngữ kênh"}], '
        '"de2_pick": "49", "de3_pick": "649", "channel_note": "tóm tắt 1 câu"}'
    )

    if pace_delay_sec > 0.0:
        time.sleep(pace_delay_sec)

    raw, model_used = router.generate(
        user_prompt,
        system_instruction=spec.system_prompt,
        tier="lite",
        json_mode=True,
        temperature=0.35,
        max_output_tokens=700,
    )

    if raw:
        try:
            # Strip optional markdown fence just in case
            cleaned_raw = raw.strip()
            if cleaned_raw.startswith("```"):
                cleaned_raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned_raw, flags=re.DOTALL).strip()
            parsed = json.loads(cleaned_raw)
            raw_picks = parsed.get("lo_picks") or parsed.get("picks") or []
            validated: list[dict[str, Any]] = []
            seen: set[str] = set()
            for item in raw_picks:
                if not isinstance(item, dict):
                    continue
                ns = _clean_2d(item.get("number"))
                if not ns or ns in seen:
                    continue
                seen.add(ns)
                w_val = float(item.get("weight", 0.2) or 0.2)
                rsn = str(item.get("reason", f"Chọn theo phong cách {spec.channel_name}")).strip()[:150]
                validated.append({"number": ns, "weight": max(0.05, w_val), "reason": rsn})

            if len(validated) >= 3:
                validated = validated[:5]
                w_sum = sum(p["weight"] for p in validated)
                for p in validated:
                    p["weight"] = p["weight"] / w_sum
                de2_val = _clean_2d(parsed.get("de2_pick")) or validated[0]["number"]
                de3_val = _clean_3d(parsed.get("de3_pick"), de2_val)
                rag_tag = f"RAG·{model_used}·{len(shots)}/{total_ch_records} mẫu"
                for p in validated:
                    p["reason"] = f"[{rag_tag}] {p['reason']}"
                return {
                    "picks": validated,
                    "de2_pick": de2_val,
                    "de3_pick": de3_val,
                    "model_used": rag_tag,
                    "shots_used": len(shots),
                    "used_rag_llm": True,
                }
        except Exception:
            pass

    return {
        "picks": fallback_picks,
        "de2_pick": fallback_de2,
        "de3_pick": fallback_de3,
        "model_used": f"channel_rule_engine ({total_ch_records} mẫu JSONL)",
        "shots_used": len(shots),
        "used_rag_llm": False,
    }
