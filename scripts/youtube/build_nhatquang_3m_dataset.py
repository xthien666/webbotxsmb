#!/usr/bin/env python3
"""
Pipeline tự động tổng hợp dữ liệu huấn luyện (>= 3 tháng gần nhất)
từ kênh YouTube NHẬT QUANG XSMB (https://www.youtube.com/@nhatquangxsmb6789/videos)
và xuất tệp JSONL chuẩn fine-tune / Few-shot cho Bot LLM.

Cài đặt thư viện (chạy 1 lần trên máy có internet):
    pip install yt-dlp youtube-transcript-api requests

Chạy script:
    python scripts/youtube/build_nhatquang_3m_dataset.py --months 3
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

CHANNEL_VIDEOS_URL = "https://www.youtube.com/@nhatquangxsmb6789/videos"
CHANNEL_ID = "UCB_9psR6zqsSHNeW2E4cryw"

SYSTEM_PROMPT = (
    "Bạn là Bot LLM phân tích dữ liệu XSMB mô phỏng phương pháp soi cầu của kênh "
    "NHẬT QUANG XSMB (@nhatquangxsmb6789). Nhiệm vụ của bạn là đọc bối cảnh kỳ trước "
    "và xuất JSON dự đoán theo đúng 4 hạng mục đặc trưng của kênh: "
    "le_doi (lê đôi / lê hai sọt - 1 cặp song thủ AB-BA), "
    "le_don (lê đơn - 1 số bạch thủ), "
    "le_ket (lê kết - 1 số bạch thủ chốt cuối), "
    "dao (quả đào - bộ đề 8 số theo bóng dương ±5 hoặc kép bằng / kép lệch). "
    "Quy tắc phân bổ vốn: không bỏ hết trứng vào một giỏ, chia đều giữa các hướng. "
    "Chỉ phục vụ mục đích phân tích thống kê tham khảo."
)

BONG_DUONG = {str(i): str((i + 5) % 10) for i in range(10)}


def expand_bo_de(pair_str: str) -> List[str]:
    """Từ số gốc 2 chữ số (vd: '19'), sinh đủ bộ đề (4 hoặc 8 số) theo bóng dương."""
    if len(pair_str) != 2 or not pair_str.isdigit():
        return []
    a, b = pair_str[0], pair_str[1]
    a_b, b_b = BONG_DUONG[a], BONG_DUONG[b]
    candidates = {
        a + b, b + a,
        a + b_b, b_b + a,
        a_b + b, b + a_b,
        a_b + b_b, b_b + a_b,
    }
    return sorted(candidates)


def fetch_channel_videos(channel_url: str, cutoff_date: datetime, limit: int = 250) -> List[Dict[str, Any]]:
    """Dùng yt-dlp --flat-playlist lấy danh sách video (ID, tiêu đề, ngày) cực nhanh."""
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


def parse_nhatquang_predictions(text: str) -> Dict[str, Any]:
    """Trích xuất 4 hạng mục dự đoán đặc trưng của NHẬT QUANG XSMB từ transcript tiếng Việt."""
    low = text.lower()

    le_doi: List[str] = []
    m_doi = re.search(r"(?:lê đôi|lê hai sọt)[^0-9]{0,60}(\d{2})\s*(?:và|với|-|,)?\s*(\d{2})", low)
    if m_doi:
        le_doi = [m_doi.group(1), m_doi.group(2)]

    le_don: Optional[str] = None
    m_don = re.search(r"lê đơn[^0-9]{0,50}(\d{2})", low)
    if m_don:
        le_don = m_don.group(1)

    le_ket: Optional[str] = None
    ket_matches = re.findall(r"lê kết[^0-9]{0,50}(\d{2})", low)
    if ket_matches:
        le_ket = ket_matches[-1]

    dao: Dict[str, Any] = {"bo_goc": None, "so": [], "dang_dac_biet": []}
    m_bo = re.search(r"(?:quả đào|về đào)[^0-9]{0,60}(?:bộ|b)\s*(\d{2})", low)
    if m_bo:
        bo = m_bo.group(1)
        dao["bo_goc"] = bo
        dao["so"] = expand_bo_de(bo)
    if "kép bằng" in low or "ké bằng" in low:
        dao["dang_dac_biet"].append("kep_bang")
    if "kép lệch" in low:
        dao["dang_dac_biet"].append("kep_lech")

    events: Dict[str, Any] = {}
    if "cuối tháng" in low:
        events["EVT_MONTH_BOUNDARY"] = "Giai đoạn cuối tháng — dữ liệu đào biến động ảo"
    if "đầu tháng" in low:
        events["EVT_MONTH_BOUNDARY"] = "Giai đoạn đầu tháng mới"
    if "hai đèn" in low or "2 nháy" in low:
        events["EVT_MULTI_HIT_YESTERDAY"] = "Kỳ trước có lô nổ 2 nháy"
    if "kép" in low:
        events["EVT_DE_PATTERN"] = "Kỳ trước / chuỗi gần đây xuất hiện tín hiệu kép"

    return {
        "events": events,
        "predictions": {
            "le_doi": le_doi,
            "le_don": le_don,
            "le_ket": le_ket,
            "dao": dao,
            "quan_tri_von": "Không bỏ hết trứng vào một giỏ; chia đều vốn giữa lê đôi, lê đơn, lê kết và đào.",
        },
    }


def build_training_entry(video: Dict[str, Any], parsed: Dict[str, Any], raw_transcript: str) -> Dict[str, Any]:
    target = video["target_date"] or "unknown"
    events = parsed["events"]
    event_lines = [f"- {k}: {v}" for k, v in events.items()] or [
        "- EVT_CONTEXT: Tổng hợp tín hiệu từ bảng kết quả kỳ trước"
    ]
    user_prompt = (
        f"Kỳ dự đoán: {target} | Kênh mẫu: NHẬT QUANG XSMB\n"
        "Sự kiện kích hoạt từ kỳ trước:\n"
        + "\n".join(event_lines)
        + "\nHãy xuất JSON dự đoán theo đúng phong cách kênh NHẬT QUANG XSMB."
    )
    return {
        "id": f"nq_{target.replace('-', '')}_{video['video_id']}",
        "channel_key": "nhat_quang",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(parsed["predictions"], ensure_ascii=False)},
        ],
        "metadata": {
            "channel_key": "nhat_quang",
            "channel_name": "NHẬT QUANG XSMB",
            "source_channel": CHANNEL_VIDEOS_URL,
            "channel_id": CHANNEL_ID,
            "video_id": video["video_id"],
            "video_url": video["url"],
            "video_title": video["title"],
            "target_date": video["target_date"],
            "events": events,
            "predictions": parsed["predictions"],
            "transcript_chars": len(raw_transcript),
        },
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    default_out = Path(__file__).resolve().parents[2] / "data" / "youtube_personas" / "nhat_quang_xsmb_3m_training.jsonl"
    parser = argparse.ArgumentParser(description="Tổng hợp dữ liệu huấn luyện >= 3 tháng từ @nhatquangxsmb6789")
    parser.add_argument("--months", type=int, default=3, help="Số tháng gần nhất cần lấy (mặc định: 3)")
    parser.add_argument("--max-videos", type=int, default=120, help="Giới hạn số video tối đa")
    parser.add_argument("--output", type=Path, default=default_out, help="Đường dẫn tệp JSONL đầu ra")
    args = parser.parse_args()

    cutoff = datetime.now() - timedelta(days=args.months * 31)
    print(f"[1/3] Đang lấy danh sách video từ {CHANNEL_VIDEOS_URL} (từ {cutoff:%Y-%m-%d})...")
    videos = fetch_channel_videos(CHANNEL_VIDEOS_URL, cutoff, limit=args.max_videos)
    print(f"      Tìm thấy {len(videos)} video trong khoảng thời gian yêu cầu.")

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
            parsed = parse_nhatquang_predictions(transcript)
            entry = build_training_entry(vid, parsed, transcript)
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            written += 1
            if idx % 10 == 0 or idx == len(videos):
                print(f"[2/3] Tiến độ: {idx}/{len(videos)} (đã ghi: {written}, bỏ qua không phụ đề: {skipped})")

    print(f"[3/3] Hoàn tất! Đã lưu {written} mẫu huấn luyện vào: {args.output.resolve()}")


if __name__ == "__main__":
    main()
