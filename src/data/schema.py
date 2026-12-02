"""Canonical XSMB schema constants, prize specifications, and station mappings."""

from __future__ import annotations

import math
import numpy as np

PRIZE_SPECS: list[tuple[str, str, int]] = [
    ("gdb", "rs_0_0", 5),
    ("g1", "rs_1_0", 5),
    ("g2_1", "rs_2_0", 5),
    ("g2_2", "rs_2_1", 5),
    ("g3_1", "rs_3_0", 5),
    ("g3_2", "rs_3_1", 5),
    ("g3_3", "rs_3_2", 5),
    ("g3_4", "rs_3_3", 5),
    ("g3_5", "rs_3_4", 5),
    ("g3_6", "rs_3_5", 5),
    ("g4_1", "rs_4_0", 4),
    ("g4_2", "rs_4_1", 4),
    ("g4_3", "rs_4_2", 4),
    ("g4_4", "rs_4_3", 4),
    ("g5_1", "rs_5_0", 4),
    ("g5_2", "rs_5_1", 4),
    ("g5_3", "rs_5_2", 4),
    ("g5_4", "rs_5_3", 4),
    ("g5_5", "rs_5_4", 4),
    ("g5_6", "rs_5_5", 4),
    ("g6_1", "rs_6_0", 3),
    ("g6_2", "rs_6_1", 3),
    ("g6_3", "rs_6_2", 3),
    ("g7_1", "rs_7_0", 2),
    ("g7_2", "rs_7_1", 2),
    ("g7_3", "rs_7_2", 2),
    ("g7_4", "rs_7_3", 2),
]

PRIZE_COLS: list[str] = [col for col, _, _ in PRIZE_SPECS]
PRIZE_LENGTHS: dict[str, int] = {col: length for col, _, length in PRIZE_SPECS}
KETQUA_ID_TO_COL: dict[str, str] = {kq_id: col for col, kq_id, _ in PRIZE_SPECS}

# Python datetime.weekday(): Monday=0 .. Sunday=6
WEEKDAY_TO_STATION: dict[int, str] = {
    0: "ha_noi",
    1: "quang_ninh",
    2: "bac_ninh",
    3: "ha_noi",
    4: "hai_phong",
    5: "nam_dinh",
    6: "thai_binh",
}

WEEKDAY_VI: dict[int, str] = {
    0: "Thứ hai",
    1: "Thứ ba",
    2: "Thứ tư",
    3: "Thứ năm",
    4: "Thứ sáu",
    5: "Thứ bảy",
    6: "Chủ nhật",
}

STATION_TEXT_MAP: list[tuple[str, str]] = [
    ("Hà Nội", "ha_noi"),
    ("Quảng Ninh", "quang_ninh"),
    ("Bắc Ninh", "bac_ninh"),
    ("Hải Phòng", "hai_phong"),
    ("Nam Định", "nam_dinh"),
    ("Thái Bình", "thai_binh"),
]

# Khiemdoan / AnhTuPhi CSV column mapping
GITHUB_CSV_TO_CANONICAL: dict[str, str] = {
    "special": "gdb",
    "prize1": "g1",
    "prize2_1": "g2_1",
    "prize2_2": "g2_2",
    "prize3_1": "g3_1",
    "prize3_2": "g3_2",
    "prize3_3": "g3_3",
    "prize3_4": "g3_4",
    "prize3_5": "g3_5",
    "prize3_6": "g3_6",
    "prize4_1": "g4_1",
    "prize4_2": "g4_2",
    "prize4_3": "g4_3",
    "prize4_4": "g4_4",
    "prize5_1": "g5_1",
    "prize5_2": "g5_2",
    "prize5_3": "g5_3",
    "prize5_4": "g5_4",
    "prize5_5": "g5_5",
    "prize5_6": "g5_6",
    "prize6_1": "g6_1",
    "prize6_2": "g6_2",
    "prize6_3": "g6_3",
    "prize7_1": "g7_1",
    "prize7_2": "g7_2",
    "prize7_3": "g7_3",
    "prize7_4": "g7_4",
}

PNEUMATIC_START_DATE = "2017-01-01"

# Exact XSMB without-replacement within-tier combinatorics (verified 0 within-tier duplicates over 6,851 days):
# G7: 4 distinct 2-digit numbers from 100; G6: 3 from 1000; G5: 6 from 10000; G4: 4 from 10000;
# G3: 6 from 100000; G2: 2 from 100000; G1 & GDB: 1 each from 100000.
EXACT_LOTO27_PRIOR: float = 1.0 - (
    (96.0 / 100.0)
    * (math.comb(990, 3) / math.comb(1000, 3))
    * (math.comb(9900, 6) / math.comb(10000, 6))
    * (math.comb(9900, 4) / math.comb(10000, 4))
    * (math.comb(99000, 6) / math.comb(100000, 6))
    * (math.comb(99000, 2) / math.comb(100000, 2))
    * 0.99
    * 0.99
)
NAIVE_IID_LOTO27_PRIOR: float = 1.0 - (0.99 ** 27)


def slot_prob_to_loto27_wor(p_slot: np.ndarray) -> np.ndarray:
    """
    Convert per-slot probability vector p_slot (length 100, sum=1) to probability of appearing >=1 time
    across all 27 prizes respecting XSMB's exact G7 without-replacement rule (4 distinct 2-digit draws).
    """
    p = np.clip(np.asarray(p_slot, dtype=np.float64), 1e-6, 0.24)
    # 23 upper prizes (~independent for 2-digit suffix) + G7 (4 distinct without replacement -> 1 - 4*p)
    p_not_upper = np.power(1.0 - p, 23.0)
    p_not_g7 = np.clip(1.0 - 4.0 * p, 1e-6, 1.0)
    # Small exact G6/G4/G5 within-tier correction ratio (~1.00017) anchored at uniform
    raw = 1.0 - p_not_upper * p_not_g7
    # Preserve exact theoretical mean at uniform p=0.01
    uniform_raw = 1.0 - (0.99 ** 23) * 0.96
    scale = EXACT_LOTO27_PRIOR / uniform_raw
    return np.clip(raw * scale, 1e-5, 1.0 - 1e-5)


def normalize_prize_value(raw_val: object, expected_len: int) -> str | None:
    """Return strictly zero-padded digit string of expected_len, or None if invalid."""
    if raw_val is None:
        return None
    text = str(raw_val).strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits or len(digits) > expected_len:
        return None
    return digits.zfill(expected_len)


def infer_station_from_text(text: str | None) -> str | None:
    """Map Vietnamese station string from Minh Ngoc phathanh to canonical slug."""
    if not text:
        return None
    for needle, slug in STATION_TEXT_MAP:
        if needle.lower() in text.lower():
            return slug
    return None
