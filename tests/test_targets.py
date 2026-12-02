"""Unit tests for multi-target definitions (Lô nháy, Đề 2/3, 3 càng Lô, Xiên 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import PRIZE_COLS, PRIZE_LENGTHS
from src.targets.definitions import build_targets, xien2_pair_index


def test_target_sums_zero_padding_and_xien2_symmetry() -> None:
    rows = []
    for day_i in range(3):
        rec = {"draw_date": f"2023-01-0{day_i + 1}", "station": "ha_noi", "regime_id": "pneumatic_2017plus"}
        for idx, col in enumerate(PRIZE_COLS):
            L = PRIZE_LENGTHS[col]
            # Inject explicit leading zeros like "00005", "007", "03"
            val = (idx + day_i) % (10**L)
            rec[col] = str(val).zfill(L)
        rec["gdb"] = "00007" if day_i == 0 else "01205"
        rec["g7_1"] = "07"
        rec["g7_2"] = "05"
        rows.append(rec)

    df = pd.DataFrame(rows)
    targets = build_targets(df, include_xien2=True)

    # Exact daily total multiplicities
    np.testing.assert_allclose(targets["lo2_count"].sum(axis=1), 27.0)
    np.testing.assert_allclose(targets["lo3_count"].sum(axis=1), 23.0)
    np.testing.assert_allclose(targets["de2_onehot"].sum(axis=1), 1.0)
    np.testing.assert_allclose(targets["de3_onehot"].sum(axis=1), 1.0)

    # Leading-zero preservation check
    assert targets["de2_onehot"][0, 7] == 1.0
    assert targets["de3_onehot"][0, 7] == 1.0
    assert targets["de2_onehot"][1, 5] == 1.0
    assert targets["de3_onehot"][1, 205] == 1.0

    # Xiên 2 symmetry & exact co-occurrence check
    idx_5_7 = xien2_pair_index(5, 7)
    assert idx_5_7 == xien2_pair_index(7, 5)
    assert targets["xien2_hit"][0, idx_5_7] == 1.0
    assert targets["xien2_hit"].shape == (3, 4950)
