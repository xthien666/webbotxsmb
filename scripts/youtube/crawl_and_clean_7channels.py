#!/usr/bin/env python3
"""
Pipeline v3 (Thuần Python — KHÔNG cần LLM / KHÔNG cần API key):
Gom, vượt lỗi 429 YouTube & tự động làm sạch sâu phụ đề tiếng Việt
cho 7 kênh soi cầu XSMB không cần OCR (tối thiểu 3 tháng, ~470-500 video).

Cơ chế làm sạch thuần Python (3 tầng):
  1. Chống lỗi 429 & lấy phụ đề 3 tầng:
     - Cache cục bộ (data/youtube_personas/transcript_cache/) + resume & checkpoint mỗi 10 video.
     - Trễ ngẫu nhiên (--delay-min 2.0 --delay-max 5.0) + hỗ trợ --cookies / --cookies-from-browser.
     - Dự phòng tự động sang `python -m yt_dlp --skip-download --write-auto-sub --sub-lang vi` kèm bộ làm sạch `.vtt`.
  2. Chuẩn hóa lỗi auto-caption & từ lóng vùng miền trước khi tách số:
     - Giải mã "lê/ly/laser" -> lô/lô rơi, "đào/down" -> đề, "trạm" -> chạm, "bằng nhớ" -> bạc nhớ,
       "hai đèn/hai trái" -> 2 nháy, "bass đào" -> bát thủ đề, tách cặp dính 4 số đối xứng ("1441" -> "14 41").
  3. Tách riêng nửa đầu (tổng kết sự kiện EVT_*) với nửa sau (chốt số kỳ mới) + bộ tách chuyên biệt 7 kênh.

Cài đặt (1 lần):
    pip install yt-dlp youtube-transcript-api requests

Ví dụ chạy bù riêng 4 kênh bị 429 trước đó (không cần bất kỳ API key nào):
    python scripts/youtube/crawl_and_clean_7channels.py \
        --channels sc_duy_bao,sc_manh_quan,thuyen_truong_68,kinh_nghiem_soi_cau \
        --prefer-ytdlp \
        --delay-min 2.5 --delay-max 5.0
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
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
        "style": (
            "Ma trận 3 tọa độ mod 10 (Đề Chạm-Tổng / Đầu-Đuôi, Lô khung 3 ngày theo thứ/chu kỳ 12 ngày), "
            "bóng dương ±5 sinh bộ 8 số, quản trị vốn 1:3:6."
        ),
    },
    {
        "key": "nhat_quang",
        "name": "NHẬT QUANG XSMB",
        "url": "https://www.youtube.com/@nhatquangxsmb6789/videos",
        "style": (
            "4 hạng mục gọn: lê đôi (song thủ), lê đơn (bạch thủ), lê kết (chốt cuối), "
            "quả đào (bộ bóng dương/kép); chia đều vốn không bỏ trứng một giỏ."
        ),
    },
    {
        "key": "sc_huynh_duc",
        "name": "SC HUỲNH ĐỨC NAM",
        "url": "https://www.youtube.com/@SCHUYNHDUC1/videos",
        "style": (
            "Cầu Đề 3T liền kề trái->phải (3-4 ngày thông) lọc phễu Bát/Tứ/Song/Bạch thủ; "
            "bọc lót khung 3 ngày (tối chốt Đề khung, trưa chốt Lô khung); xiên mũi tên chéo cấm ghép đảo cùng cặp."
        ),
    },
    {
        "key": "sc_duy_bao",
        "name": "SC DUY BẢO",
        "url": "https://www.youtube.com/@DuyBao2905/videos",
        "style": (
            "Lô khung + Lô kết (kèm tần suất) + Xiên 2 + Đề bệt chạm đầu tuần + "
            "Cầu Đề 2 cành (hàng trăm x hàng đơn vị) kiểm chứng 2 tuần."
        ),
    },
    {
        "key": "sc_manh_quan",
        "name": "SC MẠNH QUÂN",
        "url": "https://www.youtube.com/@SCMANHQUAN/videos",
        "style": (
            "2 con lô chính + 2 con phụ (lộn) ghép tối đa xiên 3 + 1 cặp lô rơi + "
            "Đề tịnh tiến chạm bóng dương & cảnh báo kép."
        ),
    },
    {
        "key": "thuyen_truong_68",
        "name": "THUYỀN TRƯỞNG SỐ 68",
        "url": "https://www.youtube.com/@THUYENTRUONGSO686SC/videos",
        "style": (
            "Chuyên 3 mũi lô: Lô rơi (từ số nổ 3 nháy kỳ trước), "
            "Lô Bạc Nhớ (1 cặp chính/lót), Lô cặp bổ sung."
        ),
    },
    {
        "key": "kinh_nghiem_soi_cau",
        "name": "kinh nghiệm soi cầu",
        "url": "https://www.youtube.com/@kinhnghi%E1%BB%87msoic%E1%BA%A7u-p7u/videos",
        "style": (
            "Cầu ghép vị trí giải cụ thể (đầu G3.3 + cuối G5.5; số 2 G2.1 + đầu G3.6) "
            "kiểm chứng 3-4 ngày + tần suất 30 ngày + lô khung 2 ngày."
        ),
    },
]

CHANNEL_MAP = {c["key"]: c for c in CHANNELS}

# Từ điển chuẩn hóa từ lóng & lỗi auto-caption tiếng Việt (áp dụng tuần tự)
SLANG_REPLACEMENTS: List[Tuple[str, str]] = [
    (r"\blaser\b|\blê\s*rơ[i]?\b|\bly\s*rơi\b", "lô rơi"),
    (r"\blê\s*đôi\b|\blê\s*hai\s*sọt\b|\blê\s*cặp\b|\bl\s*cặp\b", "song thủ lô"),
    (r"\blê\s*đơn\b|\bquả\s*lê\s*duy\s*nhất\b|\bbạch\s*thủ\s*lê\b", "bạch thủ lô"),
    (r"\blê\s*kết\b|\bliên\s*kết\b", "lô kết"),
    (r"\blê\s*khung\b|\blê\s*khum\b|\bly\s*khung\b", "lô khung"),
    (r"\blê\s*hai\s*trùm\b|\btrùm\s*hai\s*quả\b|\bcn2\b|\bx2\b|\bxiên\s*hai\b|\bxên\s*2\b|\bxin\s*2\b", "xiên 2"),
    (r"\blê\s*ba\s*trùm\b|\btrùm\s*ba\s*quả\b|\bcn3\b|\bx3\b|\bxiên\s*ba\b|\bxên\s*3\b|\bxin\s*3\b", "xiên 3"),
    (r"\bbass\s*đào\b|\bbát\s*đào\b|\bbát\s*thủ\s*đào\b", "bát thủ đề"),
    (r"\btứ\s*thủ\s*đào\b", "tứ thủ đề"),
    (r"\bsong\s*thủ\s*đào\b|\bsong\s*đào\b", "song thủ đề"),
    (r"\bbạch\s*th[ủù]\s*đào\b|\bđộc\s*thủ\s*đào\b|\bđộc\s*đào\b", "bạch thủ đề"),
    (r"\bđào\s*khung\b|\bđào\s*c\s*ba\s*ngày\b", "đề khung"),
    (r"\bđào\s*tr[àả]\s*đá\b|\btrào\s*đà\b", "đề trà đá"),
    (r"\bbộ\s*đào\b|\bquả\s*đào\b|\btrái\s*đào\b|\bvề\s*đào\b|\bgiàn\s*đào\b|\bdàn\s*đào\b", "bộ đề"),
    (r"\bquả\s*lê\b|\btrái\s*lê\b|\bcặp\s*lê\b", "lô"),
    (r"\btrạm\b", "chạm"),
    (r"\bbằng\s*nhớ\b|\bbạc\s*nhơ\b", "bạc nhớ"),
    (r"\bhai\s*đèn\b|\bhai\s*trái\b|\bhai\s*nháy\b", "2 nháy"),
    (r"\bba\s*đèn\b|\bba\s*trái\b|\bba\s*nháy\b", "3 nháy"),
    (r"\bkhung\s*ba\s*ngày\b", "khung 3 ngày"),
    (r"\bkhung\s*hai\s*ngày\b", "khung 2 ngày"),
    (r"\bk[ée]\s*bằng\b", "kép bằng"),
    (r"\b80\s*(?:quả|cặp)\s*đề\b", "8 số đề"),
]

# Các cụm từ đánh dấu chuyển từ phần "điểm lại kỳ cũ" sang phần "chốt số kỳ mới"
PREDICTION_START_CUES = [
    r"giải pháp đầu tiên",
    r"phương án lô rơi",
    r"đối với ngày hôm nay.{0,40}chia sẻ",
    r"vậy thì ngày hôm nay chúng ta sẽ có",
    r"cặp đầu tiên anh em tham khảo",
    r"cặp lô đầu tiên anh em tham khảo",
    r"bắt đầu tiên đó là",
    r"ngày mai.{0,30}tham khảo",
    r"áp dụng thực chiến tính toán",
    r"chốt cho ngày",
    r"vị trí mở thưởng đầu tiên",
]


def expand_bo_de(pair_str: str) -> List[str]:
    if len(pair_str) != 2 or not pair_str.isdigit():
        return []
    a, b = pair_str[0], pair_str[1]
    ab, bb = BONG_DUONG[a], BONG_DUONG[b]
    return sorted({a + b, b + a, a + bb, bb + a, ab + b, b + ab, ab + bb, bb + ab})


def split_glued_mirror_pairs(text: str) -> str:
    """Tách các cặp số đối xứng bị auto-caption dính liền 4 chữ số (vd: '1441' -> '14 41', '0440' -> '04 40')."""
    def _repl(match: re.Match[str]) -> str:
        s = match.group(1)
        if s[0] == s[3] and s[1] == s[2]:
            return f"{s[:2]} {s[2:]}"
        return s
    return re.sub(r"\b(\d{4})\b", _repl, text)


def normalize_vietnamese_transcript(raw_text: str) -> str:
    """Chuẩn hóa toàn diện lỗi auto-caption, từ lóng vùng miền và số dính liền."""
    t = raw_text.lower()
    t = re.sub(r"\s+", " ", t).strip()
    for pat, repl in SLANG_REPLACEMENTS:
        t = re.sub(pat, repl, t)
    t = split_glued_mirror_pairs(t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def split_review_vs_prediction(norm_text: str) -> Tuple[str, str]:
    """Tách transcript chuẩn hóa thành (nửa_tổng_kết_kỳ_cũ, nửa_chốt_số_kỳ_mới)."""
    best_idx = None
    for cue in PREDICTION_START_CUES:
        m = re.search(cue, norm_text)
        if m and m.start() > len(norm_text) * 0.12:
            if best_idx is None or m.start() < best_idx:
                best_idx = m.start()
    if best_idx is None:
        best_idx = int(len(norm_text) * 0.35)
    return norm_text[:best_idx], norm_text[best_idx:]


def clean_2digit_list(items: Any) -> List[str]:
    """Chuẩn hóa về danh sách số 2 chữ số '00'-'99', bỏ trùng, giữ thứ tự."""
    if not items:
        return []
    if isinstance(items, str):
        items = [items]
    out, seen = [], set()
    for raw in items:
        for num in re.findall(r"\b\d{2}\b", str(raw)):
            if num not in seen:
                seen.add(num)
                out.append(num)
    return out


def sleep_jitter(delay_min: float, delay_max: float) -> None:
    if delay_max > 0:
        time.sleep(random.uniform(max(0.0, delay_min), max(delay_min, delay_max)))


def build_ytdlp_cookie_args(cookies_file: Optional[Path], cookies_from_browser: Optional[str]) -> List[str]:
    args: List[str] = []
    if cookies_file and cookies_file.exists():
        args += ["--cookies", str(cookies_file)]
    elif cookies_from_browser:
        args += ["--cookies-from-browser", cookies_from_browser]
    return args


def fetch_channel_videos(
    channel_url: str,
    cutoff_date: datetime,
    cookies_file: Optional[Path] = None,
    cookies_from_browser: Optional[str] = None,
    limit: int = 250,
) -> List[Dict[str, Any]]:
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--flat-playlist",
        "--dump-json",
        "--playlist-end",
        str(limit),
        *build_ytdlp_cookie_args(cookies_file, cookies_from_browser),
        channel_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "yt-dlp failed")[:260])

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


def parse_vtt_to_text(vtt_content: str) -> str:
    """Làm sạch file phụ đề .vtt (bỏ header, timestamp, thẻ <c>, dòng lặp cuộn)."""
    lines: List[str] = []
    prev = ""
    for raw in vtt_content.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE")):
            continue
        if "-->" in line or re.fullmatch(r"\d+", line):
            continue
        line = re.sub(r"<[^>]+>", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        if not line or line == prev:
            continue
        if prev and line.startswith(prev):
            lines[-1] = line
        else:
            lines.append(line)
        prev = line
    return " ".join(lines).strip()


def fetch_transcript_via_ytdlp(
    video_id: str,
    cookies_file: Optional[Path] = None,
    cookies_from_browser: Optional[str] = None,
) -> Tuple[Optional[str], bool]:
    """Dự phòng lấy phụ đề tiếng Việt bằng python -m yt_dlp --write-auto-sub. Trả về (text, is_429)."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    js_args = ["--js-runtimes", "node"] if shutil.which("node") else []
    with tempfile.TemporaryDirectory(prefix="yt_sub_") as tmpdir:
        out_tmpl = str(Path(tmpdir) / "%(id)s.%(ext)s")
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            *js_args,
            "--skip-download",
            "--write-auto-sub",
            "--write-sub",
            "--sub-lang",
            "vi-orig,vi",
            "--sub-format",
            "vtt",
            "--retries",
            "2",
            "--quiet",
            "--no-warnings",
            *build_ytdlp_cookie_args(cookies_file, cookies_from_browser),
            "-o",
            out_tmpl,
            url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
        except Exception:
            return None, False

        err_low = (proc.stderr or "").lower()
        is_429 = "429" in err_low or "too many requests" in err_low
        vtt_files = list(Path(tmpdir).glob(f"{video_id}*.vtt"))
        if not vtt_files:
            return None, is_429
        raw_vtt = vtt_files[0].read_text(encoding="utf-8", errors="ignore")
        text = parse_vtt_to_text(raw_vtt)
        return (text if len(text) > 50 else None), is_429


def fetch_transcript_resilient(
    video_id: str,
    cache_dir: Path,
    delay_min: float,
    delay_max: float,
    cookies_file: Optional[Path] = None,
    cookies_from_browser: Optional[str] = None,
    prefer_ytdlp: bool = False,
) -> Tuple[Optional[str], str, bool]:
    """Lấy phụ đề 3 tầng: cache cục bộ -> youtube-transcript-api (kèm backoff 429) -> yt-dlp --write-auto-sub."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{video_id}.txt"
    if cache_file.exists():
        cached = cache_file.read_text(encoding="utf-8").strip()
        if cached:
            return cached, "cache", False

    sleep_jitter(delay_min, delay_max)
    saw_429 = False

    if not prefer_ytdlp:
        try:
            import requests
            from youtube_transcript_api import YouTubeTranscriptApi

            http_client = None
            if cookies_file and cookies_file.exists():
                sess = requests.Session()
                jar = http.cookiejar.MozillaCookieJar(str(cookies_file))
                jar.load(ignore_discard=True, ignore_expires=True)
                sess.cookies = jar
                http_client = sess

            api = YouTubeTranscriptApi(http_client=http_client) if http_client else YouTubeTranscriptApi()
            for attempt in range(2):
                try:
                    segs = api.fetch(video_id, languages=["vi"])
                    text = " ".join(getattr(s, "text", s.get("text", "") if isinstance(s, dict) else "") for s in segs).strip()
                    if len(text) > 50:
                        cache_file.write_text(text, encoding="utf-8")
                        return text, "transcript_api", False
                    break
                except Exception as exc:
                    err_str = f"{type(exc).__name__} {exc}".lower()
                    if "429" in err_str or "too many" in err_str or "blocked" in err_str:
                        saw_429 = True
                        backoff = (attempt + 1) * random.uniform(3.5, 6.0)
                        print(f"      [429] {video_id} dính rate-limit -> chờ {backoff:.1f}s rồi chuyển yt-dlp...")
                        time.sleep(backoff)
                        break
                    break
        except ImportError:
            pass

    text, ytdlp_429 = fetch_transcript_via_ytdlp(video_id, cookies_file, cookies_from_browser)
    if text:
        cache_file.write_text(text, encoding="utf-8")
        return text, "yt_dlp_vtt", False

    return None, "missing", (saw_429 or ytdlp_429)


def extract_events_from_review(review_text: str) -> Dict[str, Any]:
    """Trích các sự kiện EVT_* chi tiết từ nửa đầu (tổng kết kỳ trước)."""
    events: Dict[str, Any] = {}
    mute_heads = sorted(set(re.findall(r"đầu\s*(\d)\s*(?:câm|không có|cận câm)", review_text)))
    if mute_heads:
        events["EVT_HEAD_TAIL_MUTE"] = f"Đầu câm / cận câm kỳ trước: {', '.join(mute_heads)}"
    elif "câm" in review_text:
        events["EVT_HEAD_TAIL_MUTE"] = "Kỳ trước có đầu câm / cận câm"

    multi_2 = clean_2digit_list(re.findall(r"(\d{2})\s*(?:về|nổ|trả về|xuất hiện)?\s*(?:chúng ta|là)?\s*2 nháy", review_text))
    multi_3 = clean_2digit_list(re.findall(r"(\d{2})\s*(?:về|nổ|trả về|xuất hiện)?\s*(?:chúng ta|là)?\s*3 nháy", review_text))
    if multi_2 or multi_3:
        parts = []
        if multi_3:
            parts.append(f"3 nháy: {', '.join(multi_3[:4])}")
        if multi_2:
            parts.append(f"2 nháy: {', '.join(multi_2[:6])}")
        events["EVT_MULTI_HIT_YESTERDAY"] = "; ".join(parts)
    elif "2 nháy" in review_text or "3 nháy" in review_text:
        events["EVT_MULTI_HIT_YESTERDAY"] = "Kỳ trước có lô nổ nhiều nháy (2-3 nháy)"

    if "cặp đảo" in review_text or "cặp lộn" in review_text:
        events["EVT_MIRROR_PAIR_YESTERDAY"] = "Kỳ trước có cặp đảo AB-BA cùng nổ"
    if "lô rơi" in review_text or "rơi lại" in review_text:
        events["EVT_FALLING_NUMBERS"] = "Kỳ trước có nhiều lô rơi lại"
    if "kép lệch" in review_text or "kép bằng" in review_text:
        events["EVT_DE_PATTERN"] = "Kỳ trước xuất hiện tín hiệu đề kép bằng / kép lệch"
    if "cuối tuần" in review_text:
        events["EVT_WEEKEND_REGIME"] = "Ngày cuối tuần — khuyến nghị đánh nhẹ tay"
    if "cầu ảo" in review_text or "đảo cầu" in review_text:
        events["EVT_VIRTUAL_BRIDGE_WARNING"] = "Cảnh báo ngày cầu ảo / đảo cầu"
    return events


def extract_pairs_near(text: str, keyword_pattern: str, window: int = 55) -> List[List[str]]:
    """Tìm các cặp số AB BA đứng sau từ khóa trong cửa sổ ký tự."""
    pairs: List[List[str]] = []
    seen = set()
    for m in re.finditer(keyword_pattern, text):
        seg = text[m.end() : m.end() + window]
        nums = re.findall(r"\b(\d{2})\b", seg)
        for i in range(len(nums) - 1):
            a, b = nums[i], nums[i + 1]
            if a == b[::-1] or (BONG_DUONG[a[0]] == b[0] and BONG_DUONG[a[1]] == b[1]):
                key = tuple(sorted([a, b]))
                if key not in seen:
                    seen.add(key)
                    pairs.append([a, b])
                    break
    return pairs


def extract_clean_deterministic(ch_key: str, raw_transcript: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Làm sạch thuần Python: chuẩn hóa slang -> tách review/prediction -> trích xuất JSON sạch."""
    norm = normalize_vietnamese_transcript(raw_transcript)
    review_part, pred_part = split_review_vs_prediction(norm)

    session_type = (
        "buoi_trua" if "buổi trưa" in norm else "buoi_toi" if "buổi tối" in norm else "standard"
    )
    events = extract_events_from_review(review_part)

    de_cham = sorted({int(x) for x in re.findall(r"chạm\s*(?:sẽ là\s*chạm\s*)?(\d)\b", pred_part)})[:4]
    de_tong = sorted({int(x) for x in re.findall(r"tổng\s*(?:sẽ là\s*tổng\s*)?(\d)\b", pred_part)})[:2]
    de_bo = clean_2digit_list(re.findall(r"bộ\s*(?:đề\s*)?(?:đó là\s*)?(\d{2})\b", pred_part))[:3]
    de_doc = clean_2digit_list(re.findall(r"bạch thủ đề[^0-9]{0,35}(\d{2})\b", pred_part))[-2:]
    de_khung = clean_2digit_list(re.findall(r"đề khung[^0-9]{0,60}(?:bộ\s*)?(\d{2})\b", pred_part))[:2]

    lo_st = extract_pairs_near(
        pred_part,
        r"(?:song thủ lô|lô kết|cặp thứ hai|cặp thứ ba|cầu báo|bạc nhớ|tham khảo cho tôi)",
        window=65,
    )[:4]
    lo_ket = clean_2digit_list(
        re.findall(r"(?:đánh giá cao|lô kết|bạch thủ lô)[^0-9]{0,40}(\d{2})\b", pred_part)
    )[:4]
    lo_roi = clean_2digit_list(re.findall(r"lô rơi[^0-9]{0,45}(\d{2})\b", pred_part))[:2]
    lk_nums = clean_2digit_list(re.findall(r"(?:lô khung|khung\s*[23]\s*ngày)[^0-9]{0,55}(\d{2})\b", pred_part))[:1]

    if ch_key == "kinh_nghiem_soi_cau":
        extra = extract_pairs_near(pred_part, r"(?:đường cầu|ghép|khung 2 ngày)", window=55)
        for p in extra:
            if p not in lo_st:
                lo_st.append(p)
        lo_st = lo_st[:4]
    elif ch_key == "thuyen_truong_68":
        de_cham, de_tong, de_bo, de_doc, de_khung = [], [], [], [], []
    elif ch_key == "sc_duy_bao":
        if "bệt" in pred_part and "chạm" in pred_part:
            events["EVT_DE_WEEK_START_REPEAT"] = "Tín hiệu đề bệt chạm đầu tuần"
        if "cành" in pred_part:
            events["EVT_BRIDGE_2_BRANCHES"] = "Áp dụng cầu Đề 2 cành (hàng trăm x hàng đơn vị)"

    lo_khung = (
        {"so": lk_nums[0], "so_ngay": 2 if ch_key == "kinh_nghiem_soi_cau" else 3}
        if lk_nums
        else None
    )

    preds: Dict[str, Any] = {
        "de_cham": de_cham,
        "de_tong": de_tong,
        "de_bo_ngay": de_bo,
        "de_bo_ngay_full": {b: expand_bo_de(b) for b in de_bo},
        "de_doc_thu": de_doc,
        "de_khung_3n": de_khung,
        "lo_song_thu": lo_st,
        "lo_bach_thu_ket": lo_ket,
        "lo_roi": lo_roi,
        "lo_khung": lo_khung,
    }
    return session_type, events, preds


def has_valid_numbers(preds: Dict[str, Any]) -> bool:
    check_fields = [
        preds.get("de_bo_ngay"),
        preds.get("de_doc_thu"),
        preds.get("de_khung_3n"),
        preds.get("lo_song_thu"),
        preds.get("lo_bach_thu_ket"),
        preds.get("lo_roi"),
        preds.get("lo_khung"),
    ]
    if re.search(r"\d{2}", json.dumps(check_fields, ensure_ascii=False)):
        return True
    return bool(preds.get("de_cham") or preds.get("de_tong"))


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


def run_self_test() -> None:
    """Kiểm thử nội bộ bộ chuẩn hóa slang + tách review/prediction + VTT parser không cần mạng."""
    sample_vtt = """WEBVTT
Kind: captions
Language: vi

00:00:01.000 --> 00:00:04.000
Hôm qua đầu 6 câm hoàn toàn 97 nổ ba đèn 43 về hai trái
00:00:04.000 --> 00:00:08.000
<c>phương án lê rơi buổi chiều ngày hôm nay bắt lại 97</c>
00:00:08.000 --> 00:00:12.000
lê bạc nhớ 6446 tập trung 64 lót 46 và lê cặp 23 và 32
"""
    txt = parse_vtt_to_text(sample_vtt)
    _, ev, pr = extract_clean_deterministic("thuyen_truong_68", txt)
    assert "EVT_HEAD_TAIL_MUTE" in ev and "EVT_MULTI_HIT_YESTERDAY" in ev
    assert "97" in pr["lo_roi"] and ["64", "46"] in pr["lo_song_thu"] and ["23", "32"] in pr["lo_song_thu"]

    sample_db = (
        "Hôm qua 31 hai trái 49 hai trái đầu 5 câm. "
        "Giải pháp đầu tiên lê khung 3553 và lê kết 5775. "
        "Đào bệt lại trạm 2 và trạm 7. Bộ đào 19 gồm 1441 1991."
    )
    _, _, pr2 = extract_clean_deterministic("sc_duy_bao", sample_db)
    assert "19" in pr2["de_bo_ngay"] and 2 in pr2["de_cham"] and 7 in pr2["de_cham"]
    assert pr2["lo_khung"] and pr2["lo_khung"]["so"] == "35"
    print("SELF_TEST_PASSED:", json.dumps({"tt68": pr, "duy_bao": pr2}, ensure_ascii=False))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    default_dir = Path(__file__).resolve().parents[2] / "data" / "youtube_personas"
    parser = argparse.ArgumentParser(description="Pipeline v3 thuần Python: Chống 429 + làm sạch sâu 7 kênh XSMB")
    parser.add_argument("--months", type=int, default=3, help="Số tháng gần nhất cần kéo (mặc định: 3)")
    parser.add_argument("--max-videos", type=int, default=120, help="Giới hạn tối đa video/kênh (mặc định: 120)")
    parser.add_argument(
        "--channels",
        type=str,
        default="all",
        help="Danh sách channel_key ngăn cách bằng dấu phẩy hoặc 'all'",
    )
    parser.add_argument("--seed", type=Path, default=default_dir / "xsmb_7channels_clean_seed.jsonl", help="Tệp seed đã xác minh")
    parser.add_argument("--out-full", type=Path, default=default_dir / "xsmb_7channels_full_clean.jsonl", help="Tệp đầu ra đầy đủ")
    parser.add_argument("--out-sft", type=Path, default=default_dir / "xsmb_7channels_sft_only.jsonl", help="Tệp đầu ra thuần SFT")
    parser.add_argument("--cache-dir", type=Path, default=default_dir / "transcript_cache", help="Thư mục cache phụ đề để resume")
    parser.add_argument("--cookies", type=Path, default=None, help="Đường dẫn file cookies.txt (Netscape format)")
    parser.add_argument("--cookies-from-browser", type=str, default=None, help="Lấy cookie từ trình duyệt (chrome, edge, firefox...)")
    parser.add_argument("--delay-min", type=float, default=2.0, help="Độ trễ tối thiểu giữa các video (giây)")
    parser.add_argument("--delay-max", type=float, default=5.0, help="Độ trễ tối đa giữa các video (giây)")
    parser.add_argument("--prefer-ytdlp", action="store_true", help="Ưu tiên đọc phụ đề trực tiếp qua yt-dlp --write-auto-sub")
    parser.add_argument("--max-consecutive-429", type=int, default=3, help="Tự dừng sớm nếu dính 429 liên tiếp N lần để bảo toàn dữ liệu")
    parser.add_argument("--self-test", action="store_true", help="Chạy kiểm thử nội bộ không cần mạng")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for preload_path, label in ((args.out_full, "Resume"), (args.seed, "Seed")):
        if preload_path.exists():
            loaded = 0
            for line in preload_path.open("r", encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                ck = r.get("channel_key") or r.get("metadata", {}).get("channel_key", "hoang_minh_bac")
                vid = r.get("metadata", {}).get("video_id", r.get("id", ""))
                r["channel_key"] = ck
                records[(ck, vid)] = r
                loaded += 1
            print(f"[{label}] Đã nạp {loaded} mẫu từ {preload_path}")

    selected_keys = (
        [c["key"] for c in CHANNELS]
        if args.channels.strip().lower() in ("all", "")
        else [k.strip() for k in args.channels.split(",") if k.strip() in CHANNEL_MAP]
    )

    cutoff = datetime.now() - timedelta(days=args.months * 31)
    stats: Counter[str] = Counter()
    consec_429 = 0
    aborted_429 = False

    for ch_key in selected_keys:
        if aborted_429:
            break
        ch = CHANNEL_MAP[ch_key]
        print(f"\n=== [{ch['name']}] Đang quét {ch['url']} (tối đa {args.max_videos} video) ===")
        try:
            videos = fetch_channel_videos(ch["url"], cutoff, args.cookies, args.cookies_from_browser, limit=args.max_videos)
        except Exception as exc:
            print(f"    [Lỗi lấy danh sách] {ch['name']}: {exc}")
            continue
        print(f"    Tìm thấy {len(videos)} video từ {cutoff:%Y-%m-%d}.")

        sys_prompt = (
            f"[CHANNEL={ch['key']}] Bạn là Bot LLM phân tích dữ liệu XSMB mô phỏng phương pháp của kênh {ch['name']}. "
            f"Đặc trưng cốt lõi: {ch['style']} "
            "Luôn xuất JSON hợp lệ theo đúng cấu trúc của kênh được chỉ định. Chỉ phục vụ phân tích thống kê tham khảo."
        )

        for idx, v in enumerate(videos, 1):
            k = (ch["key"], v["video_id"])
            if k in records:
                stats["skipped_existing"] += 1
                continue

            transcript, sub_src, got_429 = fetch_transcript_resilient(
                video_id=v["video_id"],
                cache_dir=args.cache_dir,
                delay_min=args.delay_min,
                delay_max=args.delay_max,
                cookies_file=args.cookies,
                cookies_from_browser=args.cookies_from_browser,
                prefer_ytdlp=args.prefer_ytdlp,
            )
            if got_429 and not transcript:
                consec_429 += 1
                if consec_429 >= args.max_consecutive_429:
                    print(f"    [STOP] Dính 429 liên tiếp {consec_429} lần — dừng sớm để bảo toàn dữ liệu đã tải.")
                    aborted_429 = True
                    break
            else:
                consec_429 = 0

            if not transcript:
                stats["dropped_no_sub"] += 1
                continue

            session_type, events, preds = extract_clean_deterministic(ch["key"], transcript)
            if not has_valid_numbers(preds):
                stats["dropped_empty"] += 1
                continue

            target = v["target_date"] or "unknown"
            ev_lines = [f"- {ek}: {ev}" for ek, ev in events.items()] or [
                "- EVT_CONTEXT: Tổng hợp từ bảng kết quả kỳ trước"
            ]
            user_prompt = (
                f"[CHANNEL={ch['key']}]\n"
                f"Kỳ dự đoán: {target} | Phiên: {session_type} | Kênh: {ch['name']}\n"
                "Sự kiện kích hoạt:\n"
                + "\n".join(ev_lines)
                + "\nHãy xuất JSON dự đoán theo đúng phong cách kênh."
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
                    "session_type": session_type,
                    "subtitle_source": sub_src,
                    "extractor": "deterministic_clean_v3",
                    "events": events,
                    "predictions": preds,
                    "verified": False,
                },
            }
            stats["added"] += 1

            if idx % 10 == 0 or idx == len(videos):
                save_outputs(records, args.out_full, args.out_sft)
                print(
                    f"    Tiến độ {ch['key']}: {idx}/{len(videos)} | thêm mới: {stats['added']} | "
                    f"không sub: {stats['dropped_no_sub']} | rỗng: {stats['dropped_empty']}"
                )

        save_outputs(records, args.out_full, args.out_sft)

    final_list = save_outputs(records, args.out_full, args.out_sft)
    counts = Counter(r["channel_key"] for r in final_list)
    print("\n=== HOÀN TẤT PIPELINE V3 (THUẦN PYTHON) ===")
    print(f"Tổng mẫu sạch: {len(final_list)} | Chi tiết: {dict(stats)}")
    for ch_key, cnt in sorted(counts.items()):
        print(f"  - {ch_key:22s}: {cnt} mẫu")
    print(f"Đã xuất:\n  1. {args.out_full.resolve()}\n  2. {args.out_sft.resolve()}")


if __name__ == "__main__":
    main()
