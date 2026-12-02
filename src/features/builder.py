"""Leak-free vectorized feature builder for (draw_date, number 00..99)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import PRIZE_COLS

HIGH_PRIZE_COLS = ["gdb", "g1", "g2_1", "g2_2"]
STATION_TO_ID = {
    "ha_noi": 0,
    "quang_ninh": 1,
    "bac_ninh": 2,
    "hai_phong": 3,
    "nam_dinh": 4,
    "thai_binh": 5,
}


def build_presence_matrices(draws_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build (N, 100) daily occurrence matrices aligned to sorted draws_df."""
    n = len(draws_df)
    loto_counts = np.zeros((n, 100), dtype=np.float32)
    high_any = np.zeros((n, 100), dtype=np.float32)
    gdb_any = np.zeros((n, 100), dtype=np.float32)

    for col in PRIZE_COLS:
        nums = draws_df[col].str[-2:].astype(int).to_numpy()
        np.add.at(loto_counts, (np.arange(n), nums), 1.0)

    for col in HIGH_PRIZE_COLS:
        nums = draws_df[col].str[-2:].astype(int).to_numpy()
        high_any[np.arange(n), nums] = 1.0

    gdb_nums = draws_df["gdb"].str[-2:].astype(int).to_numpy()
    gdb_any[np.arange(n), gdb_nums] = 1.0

    loto_any = (loto_counts > 0).astype(np.float32)
    return {
        "loto_counts": loto_counts,
        "loto_any": loto_any,
        "high_any": high_any,
        "gdb_any": gdb_any,
    }


def _shifted_rolling_mean(mat: np.ndarray, window: int) -> np.ndarray:
    """Mean over [max(0, t-window), t-1] for each t, strictly excluding t."""
    n, k = mat.shape
    csum = np.vstack([np.zeros((1, k), dtype=np.float64), np.cumsum(mat, axis=0, dtype=np.float64)])
    idx = np.arange(n)
    starts = np.maximum(0, idx - window)
    lengths = np.maximum(1, idx - starts)[:, None]
    out = (csum[idx] - csum[starts]) / lengths
    out[0, :] = 0.0
    return out.astype(np.float32)


def build_feature_panel(
    draws_df: pd.DataFrame,
    events_df: pd.DataFrame,
    windows: tuple[int, ...] = (7, 14, 30, 60, 100, 365),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """
    Build strictly causal feature tensor X of shape (N, 100, F),
    targets y_loto (N, 100) and y_gdb (N, 100), feature names, and aligned metadata.
    Every feature at day index t depends ONLY on draws[0..t-1] and events[t].
    """
    draws_sorted = draws_df.sort_values("draw_date").reset_index(drop=True)
    events_sorted = events_df.sort_values("draw_date").reset_index(drop=True)
    assert (draws_sorted["draw_date"] == events_sorted["draw_date"]).all()

    mats = build_presence_matrices(draws_sorted)
    loto_any = mats["loto_any"]
    loto_counts = mats["loto_counts"]
    high_any = mats["high_any"]
    gdb_any = mats["gdb_any"]

    n = len(draws_sorted)
    feat_list: list[np.ndarray] = []
    feat_names: list[str] = []

    # 1. Rolling frequencies (loto_any, loto_counts, high_any, gdb_any)
    for w in windows:
        feat_list.append(_shifted_rolling_mean(loto_any, w))
        feat_names.append(f"freq_loto_{w}")
        feat_list.append(_shifted_rolling_mean(loto_counts, w))
        feat_names.append(f"cnt_loto_{w}")
    for w in (30, 100, 365):
        feat_list.append(_shifted_rolling_mean(high_any, w))
        feat_names.append(f"freq_high_{w}")
        feat_list.append(_shifted_rolling_mean(gdb_any, w))
        feat_names.append(f"freq_gdb_{w}")

    # 1b. Direct previous-day hit / lô rơi + mirror (số lộn) + lag-7 (same weekday last week)
    is_prev_hit = np.vstack([np.zeros((1, 100), dtype=np.float32), loto_any[:-1]])
    prev_hit_cnt = np.vstack([np.zeros((1, 100), dtype=np.float32), loto_counts[:-1]])
    prev_gdb_hit = np.vstack([np.zeros((1, 100), dtype=np.float32), gdb_any[:-1]])
    mirror_idx = np.array([(k % 10) * 10 + (k // 10) for k in range(100)], dtype=np.int32)
    mirror_prev_hit = is_prev_hit[:, mirror_idx]
    lag7_hit = np.vstack([np.zeros((min(7, n), 100), dtype=np.float32), loto_any[:-7]]) if n > 7 else np.zeros((n, 100), dtype=np.float32)
    feat_list.extend([is_prev_hit, prev_hit_cnt, prev_gdb_hit, mirror_prev_hit, lag7_hit])
    feat_names.extend(["is_prev_day_hit", "prev_day_hit_count", "is_prev_gdb_hit", "mirror_prev_hit", "lag7_hit"])

    # 1c. Causal station-specific rolling frequencies (same draw station only, strictly <= t-1)
    station_arr = events_sorted["station"].astype(str).to_numpy()
    st_freq_30 = np.full((n, 100), 0.2377052, dtype=np.float32)
    st_freq_100 = np.full((n, 100), 0.2377052, dtype=np.float32)
    for st_name in np.unique(station_arr):
        st_idx = np.where(station_arr == st_name)[0]
        if len(st_idx) <= 1:
            continue
        st_sub = loto_any[st_idx]
        st_freq_30[st_idx] = _shifted_rolling_mean(st_sub, 30)
        st_freq_100[st_idx] = _shifted_rolling_mean(st_sub, 100)
        # First draw of each station defaults cleanly to theoretical prior
        st_freq_30[st_idx[0], :] = 0.2377052
        st_freq_100[st_idx[0], :] = 0.2377052
    feat_list.extend([st_freq_30, st_freq_100])
    feat_names.extend(["station_freq_loto_30", "station_freq_loto_100"])

    # 2. Causal EWMA (alpha = 0.05 and 0.015)
    for alpha, tag in [(0.05, "fast"), (0.015, "slow")]:
        ewma = np.zeros((n, 100), dtype=np.float32)
        state = np.full(100, 0.2377052, dtype=np.float64)
        for t in range(n):
            ewma[t] = state
            state = (1.0 - alpha) * state + alpha * loto_any[t]
        feat_list.append(ewma)
        feat_names.append(f"ewma_loto_{tag}")

    # 3. Causal Recency / Gap features (days_since_last, gap/mean, gap/max, gap_zscore)
    gap_loto = np.zeros((n, 100), dtype=np.float32)
    gap_ratio = np.zeros((n, 100), dtype=np.float32)
    gap_max_ratio = np.zeros((n, 100), dtype=np.float32)
    gap_zscore = np.zeros((n, 100), dtype=np.float32)
    gap_gdb = np.zeros((n, 100), dtype=np.float32)

    last_seen = np.full(100, -1, dtype=np.int32)
    last_gdb = np.full(100, -1, dtype=np.int32)
    cnt_gaps = np.zeros(100, dtype=np.float64)
    mean_gaps = np.full(100, 4.2069, dtype=np.float64)
    m2_gaps = np.zeros(100, dtype=np.float64)
    max_gaps = np.full(100, 10.0, dtype=np.float64)

    for t in range(n):
        cur_gap = np.where(last_seen >= 0, t - last_seen, t + 1).astype(np.float64)
        eff_mean = np.where(cnt_gaps > 0, mean_gaps, 4.2069)
        eff_std = np.where(cnt_gaps > 1, np.sqrt(m2_gaps / np.maximum(1.0, cnt_gaps - 1.0)), 3.67)
        gap_loto[t] = cur_gap
        gap_ratio[t] = cur_gap / np.maximum(1.0, eff_mean)
        gap_max_ratio[t] = cur_gap / np.maximum(1.0, max_gaps)
        gap_zscore[t] = (cur_gap - eff_mean) / np.maximum(0.5, eff_std)
        gap_gdb[t] = np.where(last_gdb >= 0, t - last_gdb, t + 1).astype(np.float32)

        hit_idx = np.where(loto_any[t] > 0)[0]
        for k in hit_idx:
            if last_seen[k] >= 0:
                g = float(t - last_seen[k])
                cnt_gaps[k] += 1.0
                if cnt_gaps[k] == 1.0:
                    mean_gaps[k] = g
                    m2_gaps[k] = 0.0
                    max_gaps[k] = max(1.0, g)
                else:
                    delta = g - mean_gaps[k]
                    mean_gaps[k] += delta / cnt_gaps[k]
                    delta2 = g - mean_gaps[k]
                    m2_gaps[k] += delta * delta2
                    if g > max_gaps[k]:
                        max_gaps[k] = g
            last_seen[k] = t

        g_idx = int(draws_sorted["gdb_last2"].iloc[t])
        last_gdb[g_idx] = t

    feat_list.extend([gap_loto, gap_ratio, gap_max_ratio, gap_zscore, gap_gdb])
    feat_names.extend(["gap_loto", "gap_ratio", "gap_max_ratio", "gap_zscore", "gap_gdb"])

    # 4. Head (0-9) and Tail (0-9) rolling density + mute days
    heads_idx = np.arange(100) // 10
    tails_idx = np.arange(100) % 10
    head_daily = np.zeros((n, 10), dtype=np.float32)
    tail_daily = np.zeros((n, 10), dtype=np.float32)
    for d_val in range(10):
        head_daily[:, d_val] = loto_counts[:, heads_idx == d_val].sum(axis=1)
        tail_daily[:, d_val] = loto_counts[:, tails_idx == d_val].sum(axis=1)

    for w in (1, 3, 7, 14):
        hm = _shifted_rolling_mean(head_daily, w)[:, heads_idx]
        tm = _shifted_rolling_mean(tail_daily, w)[:, tails_idx]
        feat_list.extend([hm, tm])
        feat_names.extend([f"head_cnt_{w}", f"tail_cnt_{w}"])

    head_mute = np.zeros((n, 100), dtype=np.float32)
    tail_mute = np.zeros((n, 100), dtype=np.float32)
    h_last = np.full(10, -1, dtype=np.int32)
    t_last = np.full(10, -1, dtype=np.int32)
    for t in range(n):
        hg = np.where(h_last >= 0, t - h_last, t + 1).astype(np.float32)
        tg = np.where(t_last >= 0, t - t_last, t + 1).astype(np.float32)
        head_mute[t] = hg[heads_idx]
        tail_mute[t] = tg[tails_idx]
        for d_val in range(10):
            if head_daily[t, d_val] > 0:
                h_last[d_val] = t
            if tail_daily[t, d_val] > 0:
                t_last[d_val] = t
    feat_list.extend([head_mute, tail_mute])
    feat_names.extend(["head_mute_days", "tail_mute_days"])

    # 5. Static number structural features broadcast across days
    nums = np.arange(100, dtype=np.float32)
    h_static = np.broadcast_to((nums // 10)[None, :], (n, 100))
    t_static = np.broadcast_to((nums % 10)[None, :], (n, 100))
    sum_static = h_static + t_static
    is_double = (h_static == t_static).astype(np.float32)
    is_even = (t_static % 2 == 0).astype(np.float32)
    feat_list.extend([h_static, t_static, sum_static, is_double, is_even])
    feat_names.extend(["head_digit", "tail_digit", "digit_sum", "is_double", "is_even"])

    # 6. Causal Event & Context features from events_sorted
    ctx_cols: list[tuple[str, np.ndarray]] = [
        ("weekday", events_sorted["weekday"].to_numpy(dtype=np.float32)),
        ("station_id", events_sorted["station"].map(STATION_TO_ID).fillna(0).to_numpy(dtype=np.float32)),
        ("regime_pneumatic", (events_sorted["regime_id"] == "pneumatic_2017plus").to_numpy(dtype=np.float32)),
        ("ma_db_count", events_sorted["ma_db_count"].to_numpy(dtype=np.float32)),
        ("solar_month", events_sorted["solar_month"].to_numpy(dtype=np.float32)),
        ("lunar_month", events_sorted["lunar_month"].to_numpy(dtype=np.float32)),
        ("is_tet_window", events_sorted["is_tet_window"].astype(np.float32).to_numpy()),
        ("days_since_prev_draw", events_sorted["days_since_prev_draw"].to_numpy(dtype=np.float32)),
        ("is_post_break", events_sorted["is_post_break"].astype(np.float32).to_numpy()),
        ("prev_head_mute_count", events_sorted["prev_head_mute_count"].to_numpy(dtype=np.float32)),
        ("prev_tail_mute_count", events_sorted["prev_tail_mute_count"].to_numpy(dtype=np.float32)),
        ("prev_multi_hit_count", events_sorted["prev_multi_hit_count"].to_numpy(dtype=np.float32)),
    ]
    for cname, vec in ctx_cols:
        feat_list.append(np.broadcast_to(vec[:, None], (n, 100)).astype(np.float32))
        feat_names.append(cname)

    X = np.stack(feat_list, axis=-1)
    meta_cols = [c for c in ["draw_date", "station", "regime_id", "weekday", "gdb_last2", "loto_27"] if c in draws_sorted.columns]
    meta_df = draws_sorted[meta_cols].copy()
    # Attach 23-prize 3-digit string strictly for post-prediction update_day() in E9 (never used in X)
    from src.targets.definitions import PRIZE_COLS_3DIGIT
    if all(c in draws_sorted.columns for c in PRIZE_COLS_3DIGIT):
        lo3_strs = [draws_sorted[c].astype(str).str[-3:].str.zfill(3) for c in PRIZE_COLS_3DIGIT]
        meta_df["lo3_23"] = pd.concat(lo3_strs, axis=1).agg(",".join, axis=1)
    return X, loto_any, gdb_any, feat_names, meta_df
