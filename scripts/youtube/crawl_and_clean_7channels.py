#!/usr/bin/env python3
"""
Pipeline hợp nhất & làm sạch dữ liệu huấn luyện (>= 3 tháng, ~470-500 video)
từ 7 kênh soi cầu XSMB KHÔNG cần OCR (thuần transcript tiếng Việt),
sẵn sàng nạp cho Few-Shot RAG / SFT Bot LLM trong XSMB AI Randomness Arena.

7 kênh được hỗ trợ (đã loại bỏ Tuấn Sơn XSMB & SC Mạnh Đạt do cần OCR hình ảnh):
  1. hoang_minh_bac      — https://www.youtube.com/@HoangMinhBackenhmoi/videos
  2. nhat_quang          — https://www.youtube.com/@nhatquangxsmb6789/videos
  3. sc_huynh_duc        — https://www.youtube.com/@SCHUYNHDUC1/videos
  4. sc_duy_bao          — https://www.youtube.com/@DuyBao2905/videos
  5. sc_manh_quan        — https://www.youtube.com/@SCMANHQUAN/videos
  6. thuyen_truong_68    — https://www.youtube.com/@THUYENTRUONGSO686SC/videos
  7. kinh_nghiem_soi_cau — https://www.youtube.com/@kinhnghi%E1%BB%87msoic%E1%BA%A7u-p7u/videos

Cài đặt (1 lần):
    pip install yt-dlp youtube-transcript-api

Chạy (tự động gộp + ưu tiên giữ lại các mẫu chuẩn đã xác minh trong seed):
    python scripts/youtube/crawl_and_clean_7channels.py --months 3
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BONG_DUONG = {str(i): str((i + 5) % 10) for i in range(10)}

CHANNELS = [
    {
        "key": "hoang_minh_bac",
        "name": "HOÀNG MINH BẮC",
        "url": "https://www.youtube.com/@HoangMinhBackenhmoi/videos",
        "style": "Ma trận 3 tọa độ mod 10 (Đề Chạm-Tổng / Đầu-Đuôi, Lô khung 3 ngày theo thứ/chu kỳ 12 ngày), bóng dương ±5 sinh bộ 8 số, quản trị vốn 1:3:6.",
    },
    {
        "key": "nhat_quang",
        "name": "NHẬT QUANG XSMB",
        "url": "https://www.youtube.com/@nhatquangxsmb6789/videos",
        "style": "4 hạng mục gọn: lê đôi (song thủ), lê đơn (bạch thủ), lê kết (chốt cuối), quả đào (bộ bóng dương/kép); chia đều vốn không bỏ trứng một giỏ.",
    },
    {
        "key": "sc_huynh_duc",
        "name": "SC HUỲNH ĐỨC NAM",
        "url": "https://www.youtube.com/@SCHUYNHDUC1/videos",
        "style": "Cầu Đề 3T liền kề trái->phải (3-4 ngày thông) lọc phễu Bát/Tứ/Song/Bạch thủ; bọc lót khung 3 ngày (tối chốt Đề khung, trưa chốt Lô khung); xiên mũi tên chéo cấm ghép đảo cùng cặp.",
    },
    {
        "key": "sc_duy_bao",
        "name": "SC DUY BẢO",
        "url": "https://www.youtube.com/@DuyBao2905/videos",
        "style": "Lô khung + Lô kết (kèm tần suất) + Xiên 2 + Đề bệt chạm đầu tuần + Cầu Đề 2 cành (hàng trăm x hàng đơn vị) kiểm chứng 2 tuần.",
    },
    {
        "key": "sc_manh_quan",
        "name": "SC MẠNH QUÂN",
        "url": "https://www.youtube.com/@SCMANHQUAN/videos",
        "style": "2 con lô chính + 2 con phụ (lộn) ghép tối đa xiên 3 + 1 cặp lô rơi + Đề tịnh tiến chạm bóng dương & cảnh báo kép.",
    },
    {
        "key": "thuyen_truong_68",
        "name": "THUYỀN TRƯỞNG SỐ 68",
        "url": "https://www.youtube.com/@THUYENTRUONGSO686SC/videos",
        "style": "Chuyên 3 mũi lô: Lô rơi (từ số nổ 3 nháy kỳ trước), Lô Bạc Nhớ (1 cặp chính/lót), Lô cặp bổ sung.",
    },
    {
        "key": "kinh_nghiem_soi_cau",
        "name": "kinh nghiệm soi cầu",
        "url": "https://www.youtube.com/@kinhnghi%E1%BB%87msoic%E1%BA%A7u-p7u/videos",
        "style": "Cầu ghép vị trí giải cụ thể (đầu G3.3 + cuối G5.5; số 2 G2.1 + đầu G3.6) kiểm chứng 3-4 ngày + tần suất 30 ngày + lô khung 2 ngày.",
    },
]


def expand_bo_de(pair_str: str) -> List[str]:
    if len(pair_str) != 2 or not pair_str.isdigit():
        return []
    a, b = pair_str[0], pair_str[1]
    ab, bb = BONG_DUONG[a], BONG_DUONG[b]
    return sorted({a + b, b + a, a + bb, bb + a, ab + b, b + ab, ab + bb, bb + ab})


def clean_2digit_list(items: List[str]) -> List[str]:
    """Chuẩn hóa về danh sách số 2 chữ số '00'-'99', bỏ trùng, giữ nguyên thứ tự."""
    out, seen = [], set()
    for raw in items:
        for num in re.findall(r"\d{2}", str(raw)):
            if num not in seen:
                seen.add(num)
                out.append(num)
    return out


def fetch_channel_videos(channel_url: str, cutoff_date: datetime, limit: int = 250) -> List[Dict[str, Any]]:
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--flat-playlist",
        "--dump-json",
        "--playlist-end",
        str(limit),
        channel_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()[:240]
        print(f"    [WARN] yt-dlp lỗi trên {channel_url}: {err_msg}")
        return []

    videos: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        vid = item.get("id")
        title = item.get("title", "")
        if not vid:
            continue
        target_date = None
        m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", title)
        if m:
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            try:
                dt = datetime(y, mo, d)
                if dt < cutoff_date:
                    continue
                target_date = dt.strftime("%Y-%m-%d")
            except ValueError:
                pass
        videos.append(
            {
                "video_id": vid,
                "title": title,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "target_date": target_date,
            }
        )
    return videos


def fetch_transcript_vi(video_id: str) -> Tuple[Optional[str], bool]:
    """Lấy phụ đề tiếng Việt. Trả về (text | None, is_rate_limited)."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        sys.exit("Thiếu thư viện youtube-transcript-api. Cài bằng: pip install youtube-transcript-api")

    try:
        api = YouTubeTranscriptApi()
        if hasattr(api, "fetch"):
            segs = api.fetch(video_id, languages=["vi"])
            text = " ".join(getattr(s, "text", s.get("text", "") if isinstance(s, dict) else "") for s in segs).strip()
        else:
            segs = YouTubeTranscriptApi.get_transcript(video_id, languages=["vi"])
            text = " ".join(s.get("text", "") for s in segs).strip()
        return (text or None), False
    except Exception as exc:
        ename = type(exc).__name__.lower()
        emsg = str(exc).lower()
        if any(tok in ename or tok in emsg for tok in ("ipblocked", "requestblocked", "429", "too many requests")):
            return None, True
        return None, False


def parse_channel(ch_key: str, text: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    low = text.lower()
    events: Dict[str, Any] = {}
    if "câm" in low:
        events["EVT_HEAD_TAIL_MUTE"] = "Kỳ trước có đầu câm / cận câm"
    if "hai nháy" in low or "ba nháy" in low or "hai đèn" in low or "2 nháy" in low or "3 nháy" in low:
        events["EVT_MULTI_HIT_YESTERDAY"] = "Kỳ trước có số nổ nhiều nháy (2-3 nháy)"
    if "cặp đảo" in low or "cặp lộn" in low:
        events["EVT_MIRROR_PAIR_YESTERDAY"] = "Kỳ trước có cặp đảo AB-BA cùng nổ"
    if "rơi" in low:
        events["EVT_FALLING_NUMBERS"] = "Kỳ trước / xu hướng hiện tại có lô rơi"
    if "kép" in low:
        events["EVT_DOUBLE_NUMBERS"] = "Xuất hiện tín hiệu kép bằng / kép lệch"
    if "cuối tuần" in low:
        events["EVT_WEEKEND_REGIME"] = "Giai đoạn cuối tuần — khuyến nghị hạ tỷ trọng"

    preds: Dict[str, Any] = {}
    if ch_key == "hoang_minh_bac":
        cham = sorted(set(int(x) for x in re.findall(r"(?:chạm|trạm)\s*(\d)", low)))[:3]
        tong = sorted(set(int(x) for x in re.findall(r"tổng\s*(\d)", low)))[:2]
        st = clean_2digit_list(re.findall(r"(?:lê kết|lô kết|cặp thứ hai|cặp thứ ba|song thủ)[^0-9]{0,50}(\d{4}|\d{2}\s*[-,và]+\s*\d{2})", low))[:6]
        lk = clean_2digit_list(re.findall(r"(?:lê khung|lô khung)[^0-9]{0,60}(\d{2})", low))[:1]
        preds = {
            "de_tra_da": {"cham": cham, "tong": tong},
            "lo_song_thu_so": st,
            "lo_khung_3n": lk[0] if lk else None,
            "quan_tri_von": "Tỷ lệ 1:3:6 cho khung 3 ngày; đều tay cho đề trà đá.",
        }
    elif ch_key == "nhat_quang":
        m_doi = re.search(r"(?:lê đôi|lê hai sọt|song thủ)[^0-9]{0,60}(\d{2})\s*(?:và|với|-|,)?\s*(\d{2})", low)
        m_don = re.search(r"(?:lê đơn|bạch thủ)[^0-9]{0,50}(\d{2})", low)
        ket_all = re.findall(r"(?:lê kết|lô kết)[^0-9]{0,50}(\d{2})", low)
        m_bo = re.search(r"(?:quả đào|về đào|đề)[^0-9]{0,60}(?:bộ|b)\s*(\d{2})", low)
        bo = m_bo.group(1) if m_bo else None
        preds = {
            "le_doi": [m_doi.group(1), m_doi.group(2)] if m_doi else [],
            "le_don": m_don.group(1) if m_don else None,
            "le_ket": ket_all[-1] if ket_all else None,
            "dao": {"bo_goc": bo, "so": expand_bo_de(bo) if bo else []},
        }
    elif ch_key == "sc_huynh_duc":
        bo = clean_2digit_list(re.findall(r"bộ\s*(\d{2,4})", low))[:4]
        lk = clean_2digit_list(re.findall(r"(?:lê khung|lê khum|lô khung)[^0-9]{0,50}(\d{2})", low))[:1]
        bt_dao = clean_2digit_list(re.findall(r"bạch th[ủù] (?:đào|đề)[^0-9]{0,50}(\d{2})", low))[-1:]
        le_ket = clean_2digit_list(re.findall(r"(?:quả lê duy nhất|bạch thủ lê|bạch thủ lô|lê kết)[^0-9]{0,40}(\d{2})", low))[:3]
        preds = {
            "de_bo_ngay": bo,
            "de_bach_thu": bt_dao[0] if bt_dao else None,
            "lo_duy_nhat_ket": le_ket,
            "lo_khung_3n": lk[0] if lk else None,
        }
    elif ch_key == "sc_duy_bao":
        lk = clean_2digit_list(re.findall(r"(?:lê khung|lô khung)[^0-9]{0,50}(\d{2,4})", low))[:2]
        lket = clean_2digit_list(re.findall(r"(?:lê kết|lô kết|bạch thủ)[^0-9]{0,50}(\d{2,4})", low))[:2]
        bo = clean_2digit_list(re.findall(r"(?:bộ đào|bộ đề|bộ)\s*(\d{2})", low))[:2]
        preds = {"lo_khung": lk, "lo_ket": lket, "de_cau_2_canh_bo": bo}
    elif ch_key == "sc_manh_quan":
        lo_roi = clean_2digit_list(re.findall(r"(?:lê rơi|lô rơi)[^0-9]{0,50}(\d{2,4})", low))[:2]
        lo_chinh = clean_2digit_list(re.findall(r"(?:lô chính|lê chính|song thủ|bạch thủ)[^0-9]{0,50}(\d{2,4})", low))[:4]
        cham = sorted(set(int(x) for x in re.findall(r"(?:chạm|trạm)\s*(\d)", low)))[:4]
        preds = {"lo_chinh_phu": lo_chinh, "lo_roi": lo_roi, "de_cham_bong": cham}
    elif ch_key == "thuyen_truong_68":
        lo_roi = clean_2digit_list(re.findall(r"(?:lê rơi|lô rơi|laser)[^0-9]{0,50}(\d{2})", low))[:2]
        bac_nho = clean_2digit_list(re.findall(r"bạc nhớ[^0-9]{0,70}(\d{2,4})", low))[:2]
        lo_cap = clean_2digit_list(re.findall(r"(?:lê cặp|lô cặp|l cặp|song thủ)[^0-9]{0,50}(\d{2}\s*(?:và|với|-)?\s*\d{2})", low))[:2]
        preds = {"lo_roi": lo_roi, "lo_bac_nho": bac_nho, "lo_cap": lo_cap}
    elif ch_key == "kinh_nghiem_soi_cau":
        pairs = clean_2digit_list(re.findall(r"\b(\d{4})\b", low))[:6]
        if not pairs:
            pairs = clean_2digit_list(re.findall(r"(?:cặp|cầu|song thủ|bạch thủ)[^0-9]{0,40}(\d{2}\s*[-,và]?\s*\d{2})", low))[:6]
        khung2 = clean_2digit_list(re.findall(r"khung\s*2\s*ngày[^0-9]{0,60}(\d{2,4})", low))[:2]
        preds = {"lo_cau_vi_tri": pairs, "lo_khung_2n": khung2}

    return events, preds


def has_valid_numbers(preds: Dict[str, Any]) -> bool:
    """Bộ lọc chất lượng: loại bỏ các mẫu rỗng không trích được con số dự đoán nào."""
    return bool(re.search(r"\d{2}", json.dumps(preds, ensure_ascii=False)))


def save_outputs(records: Dict[Tuple[str, str], Dict[str, Any]], out_full: Path, out_sft: Path) -> List[Dict[str, Any]]:
    out_full.parent.mkdir(parents=True, exist_ok=True)
    out_sft.parent.mkdir(parents=True, exist_ok=True)
    final_list = sorted(
        records.values(),
        key=lambda x: (x["channel_key"], x["metadata"].get("target_date") or "", x["id"]),
    )
    with out_full.open("w", encoding="utf-8") as f_full, out_sft.open("w", encoding="utf-8") as f_sft:
        for r in final_list:
            f_full.write(json.dumps(r, ensure_ascii=False) + "\n")
            f_sft.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    return final_list


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    default_dir = Path(__file__).resolve().parents[2] / "data" / "youtube_personas"
    parser = argparse.ArgumentParser(description="Gom & làm sạch dữ liệu 7 kênh XSMB không cần OCR")
    parser.add_argument("--months", type=int, default=3, help="Số tháng gần nhất cần kéo (mặc định: 3)")
    parser.add_argument("--max-videos", type=int, default=120, help="Giới hạn video/kênh (mặc định: 120)")
    parser.add_argument("--delay", type=float, default=0.35, help="Độ trễ (giây) giữa mỗi lần gọi phụ đề")
    parser.add_argument("--channels", default="", help="Lọc danh sách channel_key phân tách dấu phẩy (rỗng = cả 7 kênh)")
    parser.add_argument("--seed", type=Path, default=default_dir / "xsmb_7channels_clean_seed.jsonl", help="Tệp seed đã xác minh")
    parser.add_argument("--out-full", type=Path, default=default_dir / "xsmb_7channels_full_clean.jsonl", help="Tệp đầu ra đầy đủ (messages + metadata)")
    parser.add_argument("--out-sft", type=Path, default=default_dir / "xsmb_7channels_sft_only.jsonl", help="Tệp đầu ra thuần SFT (chỉ có trường messages)")
    args = parser.parse_args()

    records: Dict[Tuple[str, str], Dict[str, Any]] = {}

    # 1. Nạp trước tệp cũ (nếu có) để chạy cộng dồn không mất dữ liệu
    if args.out_full.exists():
        for line in args.out_full.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            ck = r.get("channel_key") or r.get("metadata", {}).get("channel_key", "unknown")
            vid = r.get("metadata", {}).get("video_id", r.get("id", ""))
            r["channel_key"] = ck
            records[(ck, vid)] = r
        print(f"[Resume] Đã nạp {len(records)} mẫu có sẵn từ {args.out_full}")

    # 2. Nạp tệp seed đã xác minh (ưu tiên cao nhất, luôn ghi đè bản auto_parsed)
    if args.seed.exists():
        seed_cnt = 0
        for line in args.seed.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            ck = r.get("channel_key") or r.get("metadata", {}).get("channel_key", "hoang_minh_bac")
            vid = r.get("metadata", {}).get("video_id", r.get("id", ""))
            r["channel_key"] = ck
            records[(ck, vid)] = r
            seed_cnt += 1
        print(f"[Seed] Đã nạp {seed_cnt} mẫu chuẩn đã xác minh từ {args.seed}")

    # 3. Quét & làm sạch các kênh được chọn
    wanted = {c.strip() for c in args.channels.split(",") if c.strip()} if args.channels else None
    active_channels = [ch for ch in CHANNELS if (wanted is None or ch["key"] in wanted)]

    cutoff = datetime.now() - timedelta(days=args.months * 31)
    dropped_empty = 0
    dropped_no_sub = 0
    rate_limited = False

    for ch in active_channels:
        if rate_limited:
            print(f"[STOP] Bị YouTube giới hạn tốc độ (429/IP Block) — dừng sớm để bảo toàn dữ liệu đã tải.")
            break
        print(f"\n=== [{ch['name']}] Đang quét {ch['url']} (tối đa {args.max_videos} video) ===")
        videos = fetch_channel_videos(ch["url"], cutoff, limit=args.max_videos)
        print(f"    Tìm thấy {len(videos)} video từ {cutoff:%Y-%m-%d}.")
        sys_prompt = (
            f"[CHANNEL={ch['key']}] Bạn là Bot LLM phân tích dữ liệu XSMB mô phỏng phương pháp của kênh {ch['name']}. "
            f"Đặc trưng cốt lõi: {ch['style']} "
            "Luôn xuất JSON hợp lệ theo đúng cấu trúc của kênh được chỉ định. Chỉ phục vụ phân tích thống kê tham khảo."
        )
        added_ch = 0
        for v in videos:
            k = (ch["key"], v["video_id"])
            if k in records:
                continue
            transcript, is_blocked = fetch_transcript_vi(v["video_id"])
            if is_blocked:
                rate_limited = True
                print(f"    [WARN] YouTube rate-limit tại video {v['video_id']} — lưu toàn bộ dữ liệu đã lấy.")
                break
            if args.delay > 0:
                time.sleep(args.delay)
            if not transcript:
                dropped_no_sub += 1
                continue
            events, preds = parse_channel(ch["key"], transcript)
            if not has_valid_numbers(preds):
                dropped_empty += 1
                continue
            target = v["target_date"] or "unknown"
            ev_lines = [f"- {ek}: {ev}" for ek, ev in events.items()] or ["- EVT_CONTEXT: Tổng hợp từ bảng kết quả kỳ trước"]
            user_prompt = (
                f"[CHANNEL={ch['key']}]\n"
                f"Kỳ dự đoán: {target} | Kênh: {ch['name']}\n"
                "Sự kiện kích hoạt:\n" + "\n".join(ev_lines) + "\nHãy xuất JSON dự đoán theo đúng phong cách kênh."
            )
            records[k] = {
                "id": f"{ch['key']}_{target.replace('-', '')}_{v['video_id']}",
                "channel_key": ch["key"],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": json.dumps(preds, ensure_ascii=False)},
                ],
                "metadata": {
                    "channel_key": ch["key"],
                    "channel_name": ch["name"],
                    "video_id": v["video_id"],
                    "video_url": v["url"],
                    "video_title": v["title"],
                    "target_date": v["target_date"],
                    "session_type": "auto_parsed",
                    "events": events,
                    "predictions": preds,
                    "verified": False,
                },
            }
            added_ch += 1
        print(f"    -> Đã trích thêm {added_ch} mẫu sạch cho [{ch['name']}].")
        save_outputs(records, args.out_full, args.out_sft)

    final_list = save_outputs(records, args.out_full, args.out_sft)
    counts = Counter(r["channel_key"] for r in final_list)
    print("\n=== HOÀN TẤT LÀM SẠCH ===")
    print(f"Tổng mẫu sạch: {len(final_list)} (bỏ qua không phụ đề: {dropped_no_sub}, bỏ qua không có số hợp lệ: {dropped_empty})")
    for ch_key, cnt in sorted(counts.items()):
        print(f"  - {ch_key:22s}: {cnt} mẫu")
    print(f"Đã xuất:\n  1. {args.out_full.resolve()}\n  2. {args.out_sft.resolve()}")


if __name__ == "__main__":
    main()
