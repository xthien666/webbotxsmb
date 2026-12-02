"""Causal Event Trigger Detector (8 in-data events <= t-1 + live public RSS/weather/lunar events)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import pandas as pd
import requests
from lunardate import LunarDate

from src.analysis.pair_bridge_scan import BONG_AM, BONG_DUONG, extract_107_digit_matrix
from src.data.schema import PRIZE_COLS


@dataclass
class DetectedEvent:
    event_code: str
    source_kind: str  # "in_data" | "external_rss" | "external_weather" | "user_custom"
    title: str
    detail: str
    affected_numbers: list[str] = field(default_factory=list)
    severity: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_code": self.event_code,
            "source_kind": self.source_kind,
            "title": self.title,
            "detail": self.detail,
            "affected_numbers": list(self.affected_numbers),
            "severity": float(self.severity),
        }


def detect_indata_events_for_day(
    X_day: np.ndarray,
    feat_idx: dict[str, int],
    meta_row: pd.Series,
    day_idx: int,
    lo2_counts_hist: np.ndarray | None = None,
    bridge_streak_numbers: list[tuple[str, str, int]] | None = None,
) -> list[DetectedEvent]:
    """
    Detect all 8 pre-registered in-data trigger events strictly from causal features X_day (<= t-1)
    and known draw-date calendar metadata meta_row.
    """
    events: list[DetectedEvent] = []
    nums = [f"{k:02d}" for k in range(100)]

    # 1. EVT_EXTREME_GAP: numbers approaching historical max gap or z-score >= 2.2
    gap_loto = X_day[:, feat_idx["gap_loto"]]
    gap_max_r = X_day[:, feat_idx["gap_max_ratio"]]
    gap_z = X_day[:, feat_idx["gap_zscore"]]
    ext_mask = (gap_max_r >= 0.85) | (gap_z >= 2.2)
    ext_idx = np.where(ext_mask)[0]
    if len(ext_idx) > 0:
        order = ext_idx[np.argsort(gap_loto[ext_idx])[::-1][:8]]
        top_str = ", ".join(f"{int(k):02d} ({int(gap_loto[k])}d)" for k in order[:5])
        events.append(
            DetectedEvent(
                event_code="EVT_EXTREME_GAP",
                source_kind="in_data",
                title="Sự kiện Lô Gan chạm đỉnh lịch sử",
                detail=f"{len(ext_idx)} số có chuỗi vắng >=85% kỷ lục hoặc z>=2.2. Nổi bật: {top_str}.",
                affected_numbers=[nums[int(k)] for k in order],
                severity=1.4,
            )
        )

    # 2. EVT_HOT_STREAK: numbers appearing >= 4 times in last 7 days
    cnt7 = X_day[:, feat_idx["cnt_loto_7"]] * 7.0
    hot_idx = np.where(cnt7 >= 3.9)[0]
    if len(hot_idx) > 0:
        order = hot_idx[np.argsort(cnt7[hot_idx])[::-1][:8]]
        top_str = ", ".join(f"{int(k):02d} ({int(round(cnt7[k]))} nháy/7d)" for k in order[:5])
        events.append(
            DetectedEvent(
                event_code="EVT_HOT_STREAK",
                source_kind="in_data",
                title="Sự kiện Chuỗi Nóng (Hot-Hand 7 ngày)",
                detail=f"{len(hot_idx)} số xuất hiện dày >=4 nháy trong 7 kỳ qua: {top_str}.",
                affected_numbers=[nums[int(k)] for k in order],
                severity=1.2,
            )
        )

    # 3. EVT_MULTI_HIT_YESTERDAY: numbers with >= 2 hits yesterday (especially >= 3)
    prev_cnt = X_day[:, feat_idx["prev_day_hit_count"]]
    multi_idx = np.where(prev_cnt >= 2.0)[0]
    if len(multi_idx) > 0:
        order = multi_idx[np.argsort(prev_cnt[multi_idx])[::-1]]
        max_c = int(round(prev_cnt[order[0]]))
        aff: list[str] = []
        for k in order[:6]:
            aff.append(f"{int(k):02d}")
            mir = (int(k) % 10) * 10 + (int(k) // 10)
            if f"{mir:02d}" not in aff:
                aff.append(f"{mir:02d}")
        top_str = ", ".join(f"{int(k):02d} ({int(round(prev_cnt[k]))} nháy)" for k in order[:5])
        events.append(
            DetectedEvent(
                event_code="EVT_MULTI_HIT_YESTERDAY",
                source_kind="in_data",
                title="Sự kiện Nháy Kép / Nháy Ba hôm qua",
                detail=f"Kỳ trước có {len(multi_idx)} số nổ nhiều nháy (cao nhất {max_c} nháy): {top_str}.",
                affected_numbers=aff[:10],
                severity=1.6 if max_c >= 3 else 1.2,
            )
        )

    # 4. EVT_GDB_DOUBLE: yesterday's G.DB last 2 digits was a double (00, 11, ..., 99)
    prev_gdb_mask = X_day[:, feat_idx["is_prev_gdb_hit"]] > 0.5
    prev_gdb_idx = np.where(prev_gdb_mask)[0]
    if len(prev_gdb_idx) > 0:
        pg = int(prev_gdb_idx[0])
        ph, pt = pg // 10, pg % 10
        if ph == pt:
            bd = int(BONG_DUONG[ph] * 10 + BONG_DUONG[pt])
            ba = int(BONG_AM[ph] * 10 + BONG_AM[pt])
            doubles = [f"{d}{d}" for d in range(10)]
            aff = [f"{pg:02d}", f"{bd:02d}", f"{ba:02d}"] + [x for x in doubles if x not in {f"{pg:02d}", f"{bd:02d}", f"{ba:02d}"}]
            events.append(
                DetectedEvent(
                    event_code="EVT_GDB_DOUBLE",
                    source_kind="in_data",
                    title=f"Sự kiện G.ĐB kỳ trước về Kép Bằng ({pg:02d})",
                    detail=f"Kỳ trước G.ĐB về kép {pg:02d}; bộ bóng dương {bd:02d}, bóng âm {ba:02d} và dàn kép kích hoạt.",
                    affected_numbers=aff[:10],
                    severity=1.5,
                )
            )

    # 5. EVT_HEAD_TAIL_MUTE: any head (0..9) or tail (0..9) muted yesterday (mute_days >= 2)
    h_mute = X_day[:, feat_idx["head_mute_days"]].reshape(10, 10)[:, 0]
    t_mute = X_day[:, feat_idx["tail_mute_days"]].reshape(10, 10)[0, :]
    muted_heads = [int(d) for d in range(10) if h_mute[d] >= 2.0]
    muted_tails = [int(d) for d in range(10) if t_mute[d] >= 2.0]
    if muted_heads or muted_tails:
        aff_mute: list[str] = []
        for h in muted_heads:
            aff_mute.extend([f"{h}{h}", f"{h}0", f"{h}5"])
        for t in muted_tails:
            aff_mute.extend([f"{t}{t}", f"0{t}", f"5{t}"])
        # Add cross combinations of muted head + muted tail first
        cross = [f"{h}{t}" for h in muted_heads for t in muted_tails]
        dedup: list[str] = []
        for s in cross + aff_mute:
            if s not in dedup:
                dedup.append(s)
        parts = []
        if muted_heads:
            parts.append("Đầu câm: " + ",".join(str(d) for d in muted_heads))
        if muted_tails:
            parts.append("Đuôi câm: " + ",".join(str(d) for d in muted_tails))
        events.append(
            DetectedEvent(
                event_code="EVT_HEAD_TAIL_MUTE",
                source_kind="in_data",
                title="Sự kiện Câm Đầu / Câm Đuôi kỳ trước",
                detail="; ".join(parts) + ".",
                affected_numbers=dedup[:12],
                severity=1.5,
            )
        )

    # 6. EVT_BRIDGE_STREAK_3D: dynamic causal bridge running >= 3 consecutive days
    if bridge_streak_numbers:
        aff_br = [num for _, num, _ in bridge_streak_numbers[:6]]
        desc = ", ".join(f"{name}→{num} (thông {st}d)" for name, num, st in bridge_streak_numbers[:3])
        events.append(
            DetectedEvent(
                event_code="EVT_BRIDGE_STREAK_3D",
                source_kind="in_data",
                title="Sự kiện Cầu Ghép Vị Trí ăn thông >= 3 kỳ",
                detail=f"Phát hiện {len(bridge_streak_numbers)} cặp cầu đang thông liên tiếp: {desc}.",
                affected_numbers=aff_br,
                severity=1.4,
            )
        )

    # 7. EVT_LUNAR_SPECIAL: Mùng 1, Rằm âm lịch, cửa sổ Tết hoặc kỳ sau nghỉ dài
    draw_date_str = str(meta_row["draw_date"])
    dt = datetime.strptime(draw_date_str, "%Y-%m-%d").date()
    lunar = LunarDate.from_solar_date(dt.year, dt.month, dt.day)
    is_tet = float(X_day[0, feat_idx["is_tet_window"]]) > 0.5
    is_post_break = float(X_day[0, feat_idx["is_post_break"]]) > 0.5
    lunar_tags = []
    if lunar.day == 1:
        lunar_tags.append(f"Mùng 1 tháng {lunar.month} ÂL")
    elif lunar.day == 15:
        lunar_tags.append(f"Rằm tháng {lunar.month} ÂL")
    if is_tet:
        lunar_tags.append("Cửa sổ Tết Âm lịch")
    if is_post_break:
        lunar_tags.append("Kỳ mở lại sau nghỉ dài")
    if lunar_tags:
        st_freq = X_day[:, feat_idx["station_freq_loto_100"]]
        top_st = np.argsort(st_freq)[::-1][:6]
        events.append(
            DetectedEvent(
                event_code="EVT_LUNAR_SPECIAL",
                source_kind="in_data",
                title="Sự kiện Lịch Âm & Chu kỳ đặc biệt",
                detail=f"{', '.join(lunar_tags)} (đài {meta_row['station']}).",
                affected_numbers=[nums[int(k)] for k in top_st],
                severity=1.3,
            )
        )

    # 8. EVT_STATION_ANOMALY: station-specific frequency spike (> 2.5 sigma above baseline over last 100 station draws)
    if day_idx >= 250:
        st_f100 = X_day[:, feat_idx["station_freq_loto_100"]]
        # Approximate binomial SE over ~100 station draws at p=0.2382 is ~0.0426 -> > 2.5 sigma ~ 0.345
        anom_idx = np.where(st_f100 >= 0.35)[0]
        if len(anom_idx) > 0:
            order = anom_idx[np.argsort(st_f100[anom_idx])[::-1][:5]]
            top_str = ", ".join(f"{int(k):02d} ({st_f100[k]*100:.1f}%)" for k in order)
            events.append(
                DetectedEvent(
                    event_code="EVT_STATION_ANOMALY",
                    source_kind="in_data",
                    title=f"Cảnh báo lệch tần suất cục bộ đài {meta_row['station']}",
                    detail=f"Có {len(anom_idx)} số vượt ngưỡng >2.5σ trên 100 kỳ đài {meta_row['station']}: {top_str}.",
                    affected_numbers=[nums[int(k)] for k in order],
                    severity=1.3,
                )
            )

    return events


def find_causal_bridge_streaks(
    draws_df: pd.DataFrame,
    day_idx: int,
    lookback: int = 60,
    min_streak: int = 3,
) -> list[tuple[str, str, int]]:
    """
    Strictly causal (uses ONLY draws[0..day_idx-1]) search for positional bridges from curated
    high-visibility slots (G.DB, G.1, G.7) currently on a >= min_streak consecutive hit streak.
    Returns list of (bridge_name, predicted_2digit_for_day_idx, streak_len).
    """
    if day_idx < max(lookback, min_streak + 2):
        return []
    sub = draws_df.iloc[day_idx - lookback : day_idx].reset_index(drop=True)
    D, names = extract_107_digit_matrix(sub)
    # Focus on 18 iconic positions (G.DB[0..4], G.1[0..4], G.7[0..7]) -> 324 fast pairs
    focus_idx = [i for i, nm in enumerate(names) if nm.startswith(("gdb[", "g1[", "g7_"))]

    # Build presence matrix strictly for sub[0..lookback-1]
    n_sub = len(sub)
    present = np.zeros((n_sub, 100), dtype=np.uint8)
    for col in PRIZE_COLS:
        vals = sub[col].astype(str).str[-2:].astype(int).to_numpy()
        present[np.arange(n_sub), vals] = 1

    # Check consecutive hits ending at sub[-1] (which is day_idx - 1), then project using sub[-1] for day_idx
    streaks: list[tuple[str, str, int]] = []
    for i in focus_idx:
        for j in focus_idx:
            # Count consecutive days ending at k = n_sub - 1 where pair (D[k-1, i], D[k-1, j]) hit present[k]
            st = 0
            for k in range(n_sub - 1, 0, -1):
                num_k = int(D[k - 1, i] * 10 + D[k - 1, j])
                if present[k, num_k]:
                    st += 1
                else:
                    break
            if st >= min_streak:
                pred_num = int(D[-1, i] * 10 + D[-1, j])
                streaks.append((f"{names[i]}+{names[j]}", f"{pred_num:02d}", st))

    streaks.sort(key=lambda x: (-x[2], x[0]))
    # Deduplicate by predicted number while keeping strongest bridge name
    seen: set[str] = set()
    uniq: list[tuple[str, str, int]] = []
    for item in streaks:
        if item[1] not in seen:
            seen.add(item[1])
            uniq.append(item)
    return uniq[:6]


def fetch_external_daily_events(draw_date: str, timeout: float = 6.0) -> list[DetectedEvent]:
    """
    Best-effort public external context fetcher for bot_event_llm:
      - Public Vietnamese news RSS (VnExpress Trang chủ / Thời sự)
      - Open-Meteo Hanoi weather (no API key required)
      - Vietnamese lunar calendar date
    Fails softly with zero crash if offline.
    """
    out: list[DetectedEvent] = []
    dt = datetime.strptime(draw_date, "%Y-%m-%d").date()
    lunar = LunarDate.from_solar_date(dt.year, dt.month, dt.day)
    out.append(
        DetectedEvent(
            event_code="EXT_LUNAR_DATE",
            source_kind="external_calendar",
            title=f"Lịch Âm hôm nay: {lunar.day:02d}/{lunar.month:02d} ÂL",
            detail=f"Dương lịch {dt.strftime('%d/%m/%Y')} — Âm lịch ngày {lunar.day} tháng {lunar.month} năm {lunar.year}.",
            affected_numbers=[f"{lunar.day:02d}", f"{lunar.month:02d}", f"{dt.day:02d}"],
            severity=1.0,
        )
    )

    # Open-Meteo Hanoi temperature
    try:
        r_w = requests.get(
            "https://api.open-meteo.com/v1/forecast?latitude=21.0285&longitude=105.8542&current=temperature_2m,relative_humidity_2m",
            timeout=timeout,
        )
        if r_w.status_code == 200:
            cur = r_w.json().get("current", {})
            temp = cur.get("temperature_2m")
            hum = cur.get("relative_humidity_2m")
            if temp is not None:
                t_int = max(0, min(99, int(round(float(temp)))))
                h_int = max(0, min(99, int(round(float(hum or 50)))))
                out.append(
                    DetectedEvent(
                        event_code="EXT_WEATHER_HN",
                        source_kind="external_weather",
                        title=f"Thời tiết Hà Nội: {temp}°C, độ ẩm {hum}%",
                        detail=f"Nhiệt độ hiện tại tại Hà Nội (Open-Meteo): {temp}°C, độ ẩm {hum}%.",
                        affected_numbers=[f"{t_int:02d}", f"{h_int:02d}"],
                        severity=1.0,
                    )
                )
    except Exception:
        pass

    # Public RSS headlines (VnExpress + Tuổi Trẻ)
    rss_feeds = [
        ("VnExpress", "https://vnexpress.net/rss/tin-moi-nhat.rss"),
        ("TuoiTre", "https://tuoitre.vn/rss/tin-moi-nhat.rss"),
    ]
    headlines: list[str] = []
    for src_name, url in rss_feeds:
        try:
            r = requests.get(url, headers={"User-Agent": "XSMBArenaResearchBot/1.0"}, timeout=timeout)
            if r.status_code == 200 and r.text:
                root = ET.fromstring(r.content)
                for item in root.findall(".//item")[:4]:
                    title_el = item.find("title")
                    if title_el is not None and title_el.text:
                        headlines.append(f"[{src_name}] {title_el.text.strip()}")
        except Exception:
            continue

    if headlines:
        out.append(
            DetectedEvent(
                event_code="EXT_NEWS_RSS",
                source_kind="external_rss",
                title=f"Điểm tin RSS công khai ({len(headlines)} tiêu đề)",
                detail=" | ".join(headlines[:6]),
                affected_numbers=[],
                severity=1.1,
            )
        )
    return out
