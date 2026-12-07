#!/usr/bin/env python3
"""
Pipeline tự động tổng hợp toàn bộ dữ liệu thật (80+ video, từ 29/10/2026 đến hiện tại)
của kênh YouTube SC HUỲNH ĐỨC NAM (https://www.youtube.com/@SCHUYNHDUC1/videos)
thành tệp JSONL chuẩn huấn luyện Bot LLM (SFT / Few-shot).

Cài đặt thư viện (chạy 1 lần trên máy có internet):
    pip install yt-dlp youtube-transcript-api

Chạy script:
    python scripts/youtube/build_schuynhduc_dataset.py --months 3
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

CHANNEL_VIDEOS_URL = "https://www.youtube.com/@SCHUYNHDUC1/videos"
CHANNEL_ID = "UCA4L4WcyA1v5PgrbVuL3jog"

SYSTEM_PROMPT = (
    "Bạn là Bot LLM phân tích dữ liệu XSMB mô phỏng phương pháp soi cầu của kênh "
    "SC HUỲNH ĐỨC NAM (@SCHUYNHDUC1). Đặc trưng cốt lõi của kênh gồm: "
    "(1) Cầu Đề 3T liền kề từ trái sang phải (kiểm chứng 3 ngày liên tiếp / 4 ngày thẳng thông), "
    "rút gọn theo phễu 4 tầng: Bát thủ đào (8 số) -> Tứ thủ đào (4 số) -> Song thủ đào (2 số) -> Bạch thủ đào (1 số); "
    "(2) Bọc lót chống ngày cầu ảo bằng Đề khung 3 ngày (thường chốt buổi tối) và Lô khung 3 ngày (thường chốt buổi trưa); "
    "(3) Ghép Xiên 2/3/4 ('lê hai trùm / ba trùm / bốn trùm') theo mũi tên chéo giữa các cặp song thủ "
    "(không ghép 2 số đảo trong cùng 1 cặp), dùng 1 cặp trung gian + lô khung 3 ngày để mở rộng lên xiên 3/4. "
    "Chỉ phục vụ mục đích phân tích thống kê tham khảo."
)


def fetch_channel_videos(channel_url: str, cutoff_date: datetime, limit: int = 250) -> List[Dict[str, Any]]:
    """Lấy toàn bộ danh sách video trên kênh bằng yt-dlp --flat-playlist."""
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
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    videos: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        vid = item.get("id")
        title = item.get("title", "")
        if not vid:
            continue

        m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", title)
        target_date = None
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


def fetch_transcript_vi(video_id: str) -> Optional[str]:
    """Lấy phụ đề tiếng Việt bằng youtube-transcript-api."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        sys.exit("Thiếu thư viện youtube-transcript-api. Chạy: pip install youtube-transcript-api")

    try:
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id, languages=["vi"])
        return " ".join(seg.text for seg in transcript).strip()
    except Exception:
        return None


def parse_schuynhduc(text: str) -> Dict[str, Any]:
    """Trích xuất sự kiện, phương pháp cầu và số chốt từ transcript của SC HUỲNH ĐỨC."""
    low = text.lower()
    session_type = "buoi_trua_cau_3t" if ("buổi trưa" in low or "ba chu kỳ" in low or "3t" in low) else "buoi_toi_tong_ket"

    events: Dict[str, Any] = {}
    if "cầu ảo" in low or "đảo cầu" in low:
        events["EVT_VIRTUAL_BRIDGE_WARNING"] = "Cảnh báo ngày cầu ảo / đảo cầu — ưu tiên bọc lót khung 3 ngày"
    if "4953" in low or ("49" in low and "53" in low):
        events["EVT_BAD_NUMBER_CLUSTER"] = "Xuất hiện cụm số khó (49-53 / 13-31 / 29-92)"
    if "câm" in low:
        events["EVT_HEAD_TAIL_MUTE"] = "Kỳ trước có đầu câm / cận câm"
    if "kép lệch" in low or "kép bằng" in low:
        events["EVT_DE_DOUBLE_STREAK"] = "Kỳ trước xuất hiện tín hiệu đề kép bằng / kép lệch"
    if "ba chu kỳ" in low or "3t" in low or "từ trái sang phải" in low:
        events["EVT_BRIDGE_3T"] = "Áp dụng cầu Đề 3T liền kề từ trái sang phải (3 ngày liên tiếp / 4 ngày thẳng thông)"

    def find_pairs(pattern: str) -> List[str]:
        return re.findall(pattern, low)

    bo_dao = find_pairs(r"bộ\s*(\d{2,4})")
    le_duy_nhat = find_pairs(r"(?:quả lê duy nhất|bạch thủ lê|lê kết)[^0-9]{0,40}(\d{2})")
    le_khung = find_pairs(r"(?:lê khung|lê khum)[^0-9]{0,50}(\d{2})")
    dao_khung = find_pairs(r"đào khung[^0-9]{0,60}(?:bộ\s*)?(\d{2,4})")
    bach_thu_dao = find_pairs(r"bạch th[ủù] đào[^0-9]{0,50}(\d{2})")
    tu_thu_dao = find_pairs(r"tứ thủ đào[^0-9]{0,60}(\d{4})[^0-9]{0,20}(\d{4})")

    predictions = {
        "session_type": session_type,
        "de_bo_ngay": sorted(set(bo_dao))[:4],
        "de_tu_thu": [list(x) for x in tu_thu_dao],
        "de_bach_thu": bach_thu_dao[-1] if bach_thu_dao else None,
        "de_khung_3n": dao_khung[:2],
        "lo_duy_nhat_ket": le_duy_nhat[:3],
        "lo_khung_3n": le_khung[0] if le_khung else None,
        "quy_tac_xien": "Ghép mũi tên chéo giữa các cặp song thủ (cấm ghép 2 số đảo cùng cặp); nối thêm lô khung 3 ngày cho xiên 3/4.",
    }
    return {"session_type": session_type, "events": events, "predictions": predictions}


def build_entry(video: Dict[str, Any], parsed: Dict[str, Any], raw_transcript: str) -> Dict[str, Any]:
    target = video["target_date"] or "unknown"
    ev_lines = [f"- {k}: {v}" for k, v in parsed["events"].items()] or [
        "- EVT_CONTEXT: Phân tích dữ liệu bảng kết quả kỳ trước"
    ]
    user_prompt = (
        f"Kỳ dự đoán: {target} | Phiên: {parsed['session_type']} | Kênh mẫu: SC HUỲNH ĐỨC NAM\n"
        "Sự kiện kích hoạt:\n"
        + "\n".join(ev_lines)
        + "\nHãy xuất JSON dự đoán theo đúng phương pháp của SC HUỲNH ĐỨC NAM."
    )
    return {
        "id": f"hd_{target.replace('-', '')}_{video['video_id']}",
        "channel_key": "sc_huynh_duc",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(parsed["predictions"], ensure_ascii=False)},
        ],
        "metadata": {
            "channel_key": "sc_huynh_duc",
            "channel_name": "SC HUỲNH ĐỨC NAM",
            "source_channel": CHANNEL_VIDEOS_URL,
            "channel_id": CHANNEL_ID,
            "video_id": video["video_id"],
            "video_url": video["url"],
            "video_title": video["title"],
            "target_date": video["target_date"],
            "session_type": parsed["session_type"],
            "events": parsed["events"],
            "predictions": parsed["predictions"],
            "transcript_chars": len(raw_transcript),
        },
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    default_out = Path(__file__).resolve().parents[2] / "data" / "youtube_personas" / "sc_huynh_duc_training.jsonl"
    parser = argparse.ArgumentParser(description="Tổng hợp dữ liệu huấn luyện từ @SCHUYNHDUC1")
    parser.add_argument("--months", type=int, default=3, help="Số tháng gần nhất cần lấy (mặc định: 3)")
    parser.add_argument("--max-videos", type=int, default=120, help="Giới hạn số video tối đa")
    parser.add_argument("--output", type=Path, default=default_out, help="Đường dẫn tệp JSONL đầu ra")
    args = parser.parse_args()

    cutoff = datetime.now() - timedelta(days=args.months * 31)
    print(f"[1/3] Đang lấy danh sách video từ {CHANNEL_VIDEOS_URL} (từ {cutoff:%Y-%m-%d})...")
    videos = fetch_channel_videos(CHANNEL_VIDEOS_URL, cutoff, limit=args.max_videos)
    print(f"      Tìm thấy {len(videos)} video.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    with args.output.open("w", encoding="utf-8") as fout:
        for idx, vid in enumerate(videos, 1):
            transcript = fetch_transcript_vi(vid["video_id"])
            time.sleep(0.3)
            if not transcript:
                skipped += 1
                continue
            parsed = parse_schuynhduc(transcript)
            entry = build_entry(vid, parsed, transcript)
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            written += 1
            if idx % 10 == 0 or idx == len(videos):
                print(f"[2/3] Tiến độ: {idx}/{len(videos)} (đã ghi: {written}, bỏ qua không phụ đề: {skipped})")

    print(f"[3/3] Hoàn tất! Đã lưu {written} mẫu vào: {args.output.resolve()}")


if __name__ == "__main__":
    main()
