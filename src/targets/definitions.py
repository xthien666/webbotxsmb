"""Canonical target definitions for Lô 2 số (số nháy), Đề 2 số, 3 càng Đề/Lô, and Lô xiên 2."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import PRIZE_COLS, PRIZE_LENGTHS

PRIZE_COLS_3DIGIT: list[str] = [col for col in PRIZE_COLS if PRIZE_LENGTHS[col] >= 3]
assert len(PRIZE_COLS_3DIGIT) == 23, f"Expected 23 3-digit prizes, got {len(PRIZE_COLS_3DIGIT)}"


def get_xien2_pairs() -> np.ndarray:
    """Return canonical (4950, 2) array of unordered pairs (a, b) with 0 <= a < b < 100."""
    i_idx, j_idx = np.triu_indices(100, k=1)
    return np.stack([i_idx, j_idx], axis=1).astype(np.int32)


XIEN2_PAIRS: np.ndarray = get_xien2_pairs()
XIEN2_PAIR_TO_IDX: dict[tuple[int, int], int] = {
    (int(a), int(b)): idx for idx, (a, b) in enumerate(XIEN2_PAIRS)
}


def xien2_pair_index(a: int, b: int) -> int:
    """Return canonical index in [0, 4950) for pair {a, b} (symmetric in a, b)."""
    if a == b or not (0 <= a < 100 and 0 <= b < 100):
        raise ValueError(f"Invalid Xiên 2 pair: ({a}, {b})")
    lo, hi = (a, b) if a < b else (b, a)
    return XIEN2_PAIR_TO_IDX[(lo, hi)]


def compute_xien2_hits(lo2_any: np.ndarray) -> np.ndarray:
    """Compute (N, 4950) binary co-occurrence matrix from (N, 100) binary lo2_any matrix."""
    present = (lo2_any > 0).astype(np.uint8)
    a = XIEN2_PAIRS[:, 0]
    b = XIEN2_PAIRS[:, 1]
    return (present[:, a] & present[:, b]).astype(np.float32)


def build_targets(draws_df: pd.DataFrame, include_xien2: bool = True) -> dict[str, np.ndarray]:
    """
    Build strictly same-day target matrices aligned to draws_df (sorted by draw_date).
    Preserves leading zeros by parsing fixed-width digit strings directly.

    Returns dict with keys:
      - lo2_count: (N, 100) float32 multiplicity across all 27 prizes (row sum == 27)
      - lo2_any:   (N, 100) float32 binary indicator (lo2_count > 0)
      - de2_onehot:(N, 100) float32 last 2 digits of G.DB (row sum == 1)
      - de3_onehot:(N, 1000) float32 last 3 digits of G.DB (row sum == 1)
      - lo3_count: (N, 1000) float32 multiplicity across 23 prizes >=3 digits (row sum == 23)
      - lo3_any:   (N, 1000) float32 binary indicator (lo3_count > 0)
      - xien2_hit: (N, 4950) float32 binary indicator if include_xien2=True
    """
    df = draws_df.sort_values("draw_date").reset_index(drop=True)
    n = len(df)
    row_idx = np.arange(n)

    lo2_count = np.zeros((n, 100), dtype=np.float32)
    for col in PRIZE_COLS:
        vals = df[col].astype(str).str.zfill(PRIZE_LENGTHS[col]).str[-2:].astype(int).to_numpy()
        np.add.at(lo2_count, (row_idx, vals), 1.0)
    lo2_any = (lo2_count > 0).astype(np.float32)

    de2_onehot = np.zeros((n, 100), dtype=np.float32)
    de2_nums = df["gdb"].astype(str).str.zfill(5).str[-2:].astype(int).to_numpy()
    de2_onehot[row_idx, de2_nums] = 1.0

    de3_onehot = np.zeros((n, 1000), dtype=np.float32)
    de3_nums = df["gdb"].astype(str).str.zfill(5).str[-3:].astype(int).to_numpy()
    de3_onehot[row_idx, de3_nums] = 1.0

    lo3_count = np.zeros((n, 1000), dtype=np.float32)
    for col in PRIZE_COLS_3DIGIT:
        vals3 = df[col].astype(str).str.zfill(PRIZE_LENGTHS[col]).str[-3:].astype(int).to_numpy()
        np.add.at(lo3_count, (row_idx, vals3), 1.0)
    lo3_any = (lo3_count > 0).astype(np.float32)

    out: dict[str, np.ndarray] = {
        "lo2_count": lo2_count,
        "lo2_any": lo2_any,
        "de2_onehot": de2_onehot,
        "de3_onehot": de3_onehot,
        "lo3_count": lo3_count,
        "lo3_any": lo3_any,
    }
    if include_xien2:
        out["xien2_hit"] = compute_xien2_hits(lo2_any)
    return out
