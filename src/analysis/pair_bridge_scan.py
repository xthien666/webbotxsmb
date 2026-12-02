"""A2: Xiên 2 pair co-occurrence (4,950 pairs), 107x107 positional bridges (11,449), and Tổng/Chạm/Bóng scan (<= 2023-12-31)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

from src.analysis.deep_signal_scan import benjamini_hochberg, bh_adjusted_qvalues
from src.analysis.multiplicity_wor import (
    EXACT_LO2_COUNT_MEAN,
    EXACT_LO2_COUNT_VAR,
    EXACT_XIEN2_PRIOR,
)
from src.data.schema import EXACT_LOTO27_PRIOR, PRIZE_COLS, PRIZE_LENGTHS
from src.targets.definitions import XIEN2_PAIRS, build_targets

# Vietnamese folk lottery digit mappings (Bóng dương & Bóng âm)
BONG_DUONG = np.array([5, 6, 7, 8, 9, 0, 1, 2, 3, 4], dtype=np.int32)
BONG_AM = np.array([7, 4, 9, 6, 1, 8, 3, 0, 5, 2], dtype=np.int32)


def extract_107_digit_matrix(draws_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Extract (N, 107) integer digit matrix across all 27 prizes in canonical order."""
    cols_arr: list[np.ndarray] = []
    names: list[str] = []
    for c in PRIZE_COLS:
        L = PRIZE_LENGTHS[c]
        s = draws_df[c].astype(str).str.zfill(L)
        for pos in range(L):
            cols_arr.append(s.str[pos].astype(int).to_numpy())
            names.append(f"{c}[{pos}]")
    return np.stack(cols_arr, axis=1).astype(np.int16), names


def build_extended_bridge_features(draws_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """
    Build strictly causal (N, 100, F_ext) features from day t-1's draw structure:
      - matches_prev_gdb_sum: whether number k's digit sum mod 10 equals prev G.DB's digit sum mod 10
      - matches_prev_gdb_touch: whether k shares a head or tail digit with prev G.DB last 2
      - is_prev_gdb_bong_duong: whether k is Bóng dương of prev G.DB last 2 (or its mirror)
      - is_prev_gdb_bong_am: whether k is Bóng âm of prev G.DB last 2 (or its mirror)
      - is_prev_g1_hit: whether k appeared as last 2 digits of prev G.1
      - is_prev_g7_hit: whether k appeared in prev G.7 (4 numbers)
      - prev_lo2_multi_hit: whether k appeared >= 2 times (nháy kép) on day t-1
    Every entry at row t depends ONLY on draws[t-1] (row 0 is all zeros).
    """
    df = draws_df.sort_values("draw_date").reset_index(drop=True)
    n = len(df)
    targets = build_targets(df, include_xien2=False)
    lo2_count = targets["lo2_count"]

    nums = np.arange(100, dtype=np.int32)
    h_k = nums // 10
    t_k = nums % 10
    sum_k = (h_k + t_k) % 10

    gdb_l2 = df["gdb"].astype(str).str.zfill(5).str[-2:].astype(int).to_numpy()
    g1_l2 = df["g1"].astype(str).str.zfill(5).str[-2:].astype(int).to_numpy()
    g7_cols = [df[c].astype(str).str.zfill(2).astype(int).to_numpy() for c in ["g7_1", "g7_2", "g7_3", "g7_4"]]

    f_sum = np.zeros((n, 100), dtype=np.float32)
    f_touch = np.zeros((n, 100), dtype=np.float32)
    f_bduong = np.zeros((n, 100), dtype=np.float32)
    f_bam = np.zeros((n, 100), dtype=np.float32)
    f_g1 = np.zeros((n, 100), dtype=np.float32)
    f_g7 = np.zeros((n, 100), dtype=np.float32)
    f_multi = np.zeros((n, 100), dtype=np.float32)

    for t in range(1, n):
        pg = int(gdb_l2[t - 1])
        ph, pt = pg // 10, pg % 10
        psum = (ph + pt) % 10
        f_sum[t] = (sum_k == psum).astype(np.float32)
        f_touch[t] = ((h_k == ph) | (h_k == pt) | (t_k == ph) | (t_k == pt)).astype(np.float32)

        bd1 = int(BONG_DUONG[ph] * 10 + BONG_DUONG[pt])
        bd2 = int(BONG_DUONG[pt] * 10 + BONG_DUONG[ph])
        f_bduong[t, bd1] = 1.0
        f_bduong[t, bd2] = 1.0

        ba1 = int(BONG_AM[ph] * 10 + BONG_AM[pt])
        ba2 = int(BONG_AM[pt] * 10 + BONG_AM[ph])
        f_bam[t, ba1] = 1.0
        f_bam[t, ba2] = 1.0

        f_g1[t, int(g1_l2[t - 1])] = 1.0
        for g7_arr in g7_cols:
            f_g7[t, int(g7_arr[t - 1])] = 1.0
        f_multi[t] = (lo2_count[t - 1] >= 2.0).astype(np.float32)

    X_ext = np.stack([f_sum, f_touch, f_bduong, f_bam, f_g1, f_g7, f_multi], axis=-1)
    names = [
        "matches_prev_gdb_sum",
        "matches_prev_gdb_touch",
        "is_prev_gdb_bong_duong",
        "is_prev_gdb_bong_am",
        "is_prev_g1_hit",
        "is_prev_g7_hit",
        "prev_lo2_multi_hit",
    ]
    return X_ext, names


def run_pair_and_bridge_scan(
    draws_path: Path,
    out_report_path: Path | None = None,
    max_date: str = "2023-12-31",
    regime: str = "pneumatic_2017plus",
    fdr_alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Run Families F3 (4,950 Xiên 2 pairs), F4 (11,449 positional bridges 107x107),
    and F5 (Tổng/Chạm/Bóng rules) strictly on draws <= max_date, with BH-FDR control.
    """
    draws_all = pd.read_parquet(draws_path)
    draws_all = draws_all[draws_all["draw_date"] <= max_date].sort_values("draw_date").reset_index(drop=True)
    draws = draws_all[draws_all["regime_id"] == regime].reset_index(drop=True) if regime != "all" else draws_all

    n = len(draws)
    targets = build_targets(draws, include_xien2=True)
    lo2_count = targets["lo2_count"].astype(np.float64)  # (N, 100)
    lo2_any = targets["lo2_any"].astype(np.float64)      # (N, 100)
    de2 = targets["de2_onehot"].astype(np.float64)       # (N, 100)
    xien2_hit = targets["xien2_hit"].astype(np.float64)  # (N, 4950)

    # --- Family F3: 4,950 Xiên 2 pair co-occurrence vs EXACT_XIEN2_PRIOR ---
    pair_hits = xien2_hit.sum(axis=0)  # (4950,)
    pair_rates = pair_hits / n
    p0_x2 = EXACT_XIEN2_PRIOR
    se_x2 = math.sqrt(p0_x2 * (1.0 - p0_x2) / n)
    z_x2 = (pair_rates - p0_x2) / se_x2
    p_x2 = 2.0 * norm.sf(np.abs(z_x2))
    q_x2 = bh_adjusted_qvalues(p_x2)
    sig_x2 = benjamini_hochberg(p_x2, alpha=fdr_alpha)

    top_x2_idx = np.argsort(p_x2)[:10]
    top_x2 = [
        {
            "pair": f"{int(XIEN2_PAIRS[i, 0]):02d}-{int(XIEN2_PAIRS[i, 1]):02d}",
            "hits": int(round(pair_hits[i])),
            "rate": float(pair_rates[i]),
            "lift_vs_wor": float(pair_rates[i] / p0_x2),
            "z_score": float(z_x2[i]),
            "p_value": float(p_x2[i]),
            "q_value": float(q_x2[i]),
            "bh_fdr_sig": bool(sig_x2[i]),
        }
        for i in top_x2_idx
    ]

    # --- Family F4: All 107 x 107 = 11,449 positional bridges (day t-1 -> day t) ---
    D_mat, d_names = extract_107_digit_matrix(draws)  # (N, 107)
    D_prev = D_mat[:-1]  # (N-1, 107)
    lo2_cnt_next = lo2_count[1:]  # (N-1, 100)
    lo2_any_next = lo2_any[1:]    # (N-1, 100)
    de2_next = de2[1:]            # (N-1, 100)
    n_tr = n - 1
    row_arange = np.arange(n_tr)[:, None]

    n_pos = D_mat.shape[1]
    bridge_cnt_sum = np.zeros((n_pos, n_pos), dtype=np.float64)
    bridge_any_sum = np.zeros((n_pos, n_pos), dtype=np.float64)
    bridge_de2_sum = np.zeros((n_pos, n_pos), dtype=np.float64)

    # Vectorized over j (107 columns at a time) -> 107 iterations total, < 1 second!
    for i in range(n_pos):
        nums_ij = D_prev[:, i : i + 1] * 10 + D_prev  # (N-1, 107) values in 0..99
        bridge_cnt_sum[i] = lo2_cnt_next[row_arange, nums_ij].sum(axis=0)
        bridge_any_sum[i] = lo2_any_next[row_arange, nums_ij].sum(axis=0)
        bridge_de2_sum[i] = de2_next[row_arange, nums_ij].sum(axis=0)

    flat_cnt_mean = (bridge_cnt_sum / n_tr).ravel()
    flat_any_rate = (bridge_any_sum / n_tr).ravel()
    flat_de2_rate = (bridge_de2_sum / n_tr).ravel()

    # Two-sided z-tests vs exact Tier-WOR baselines
    z_br_cnt = (flat_cnt_mean - EXACT_LO2_COUNT_MEAN) / math.sqrt(EXACT_LO2_COUNT_VAR / n_tr)
    p_br_cnt = 2.0 * norm.sf(np.abs(z_br_cnt))
    q_br_cnt = bh_adjusted_qvalues(p_br_cnt)
    sig_br_cnt = benjamini_hochberg(p_br_cnt, alpha=fdr_alpha)

    z_br_any = (flat_any_rate - EXACT_LOTO27_PRIOR) / math.sqrt(EXACT_LOTO27_PRIOR * (1.0 - EXACT_LOTO27_PRIOR) / n_tr)
    p_br_any = 2.0 * norm.sf(np.abs(z_br_any))
    q_br_any = bh_adjusted_qvalues(p_br_any)
    sig_br_any = benjamini_hochberg(p_br_any, alpha=fdr_alpha)

    # Exact two-sided binomial p-value for rare de2 (p=0.01) to avoid right-tail Gaussian inflation
    flat_de2_hits = np.round(bridge_de2_sum.ravel()).astype(np.int64)
    p_upper_de2 = binom.sf(np.maximum(flat_de2_hits - 1, 0), n_tr, 0.01)
    p_lower_de2 = binom.cdf(flat_de2_hits, n_tr, 0.01)
    p_br_de2 = np.clip(2.0 * np.minimum(p_upper_de2, p_lower_de2), 0.0, 1.0)
    q_br_de2 = bh_adjusted_qvalues(p_br_de2)
    sig_br_de2 = benjamini_hochberg(p_br_de2, alpha=fdr_alpha)

    top_br_idx = np.argsort(p_br_cnt)[:10]
    top_bridges = []
    for flat_i in top_br_idx:
        pi, pj = divmod(int(flat_i), n_pos)
        top_bridges.append(
            {
                "bridge": f"{d_names[pi]} + {d_names[pj]}",
                "lo2_nhay_mean": float(flat_cnt_mean[flat_i]),
                "lift_nhay": float(flat_cnt_mean[flat_i] / EXACT_LO2_COUNT_MEAN),
                "lo2_any_rate": float(flat_any_rate[flat_i]),
                "de2_rate": float(flat_de2_rate[flat_i]),
                "z_nhay": float(z_br_cnt[flat_i]),
                "p_value": float(p_br_cnt[flat_i]),
                "q_value": float(q_br_cnt[flat_i]),
                "bh_fdr_sig": bool(sig_br_cnt[flat_i]),
            }
        )

    # --- Family F5: Tổng / Chạm / Bóng Dương / Bóng Âm / G.1 / G.7 / Nháy kép rules ---
    X_ext, ext_names = build_extended_bridge_features(draws)  # (N, 100, 7)
    rule_records: list[dict[str, Any]] = []
    for f_idx, fname in enumerate(ext_names):
        mask_mat = X_ext[1:, :, f_idx] > 0.5  # (N-1, 100)
        n_sel = int(mask_mat.sum())
        if n_sel < 50:
            continue
        # Test against lo2_nhay (mean count vs 0.27) and de2 (hit rate vs 0.01)
        obs_cnt = float(lo2_cnt_next[mask_mat].mean())
        z_c = (obs_cnt - EXACT_LO2_COUNT_MEAN) / math.sqrt(EXACT_LO2_COUNT_VAR / n_sel)
        p_c = float(2.0 * norm.sf(abs(z_c)))
        rule_records.append(
            {
                "rule": fname,
                "target": "lo2_nhay",
                "n_selected_slots": n_sel,
                "observed": obs_cnt,
                "baseline": EXACT_LO2_COUNT_MEAN,
                "lift": obs_cnt / EXACT_LO2_COUNT_MEAN,
                "z_score": float(z_c),
                "p_value": p_c,
            }
        )
        obs_de2 = float(de2_next[mask_mat].mean())
        z_d = (obs_de2 - 0.01) / math.sqrt(0.01 * 0.99 / n_sel)
        p_d = float(2.0 * norm.sf(abs(z_d)))
        rule_records.append(
            {
                "rule": fname,
                "target": "de2",
                "n_selected_slots": n_sel,
                "observed": obs_de2,
                "baseline": 0.01,
                "lift": obs_de2 / 0.01,
                "z_score": float(z_d),
                "p_value": p_d,
            }
        )

    rule_df = pd.DataFrame(rule_records)
    if not rule_df.empty:
        rule_df["q_value"] = bh_adjusted_qvalues(rule_df["p_value"].to_numpy())
        rule_df["bh_fdr_sig"] = benjamini_hochberg(rule_df["p_value"].to_numpy(), alpha=fdr_alpha)

    result: dict[str, Any] = {
        "max_date": max_date,
        "regime": regime,
        "n_draws": int(n),
        "emp_xien2_mean": float(pair_rates.mean()),
        "theo_xien2_wor": p0_x2,
        "f3_xien2_tests": 4950,
        "f3_xien2_p_lt_005": int((p_x2 < 0.05).sum()),
        "f3_xien2_bh_fdr_sig": int(sig_x2.sum()),
        "f3_xien2_top10": top_x2,
        "f4_bridge_tests": int(n_pos * n_pos),
        "f4_bridge_nhay_p_lt_005": int((p_br_cnt < 0.05).sum()),
        "f4_bridge_nhay_bh_fdr_sig": int(sig_br_cnt.sum()),
        "f4_bridge_any_bh_fdr_sig": int(sig_br_any.sum()),
        "f4_bridge_de2_bh_fdr_sig": int(sig_br_de2.sum()),
        "f4_bridge_top10": top_bridges,
        "f5_rule_tests": int(len(rule_df)),
        "f5_rule_p_lt_005": int((rule_df["p_value"] < 0.05).sum()) if not rule_df.empty else 0,
        "f5_rule_bh_fdr_sig": int(rule_df["bh_fdr_sig"].sum()) if not rule_df.empty else 0,
        "f5_rules": rule_df.sort_values("p_value").to_dict(orient="records") if not rule_df.empty else [],
    }

    if out_report_path is not None:
        out_report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# A2 — Báo cáo Quét Cặp Xiên 2, Cầu Ghép 107×107 và Tổng/Chạm/Bóng (`{regime}`, `<= {max_date}`)",
            "",
            f"- Số kỳ phân tích: **`{n:,}`** | Tỷ lệ Xiên 2 thực nghiệm trung bình: **`{result['emp_xien2_mean']:.6f}`** vs Tier-WOR **`{p0_x2:.6f}`**.",
            "",
            "## 1. Họ F3 — 4.950 cặp Lô Xiên 2 vs Tier-WOR",
            f"- `p < 0.05`: **`{result['f3_xien2_p_lt_005']}`** (kỳ vọng ~`247.5`) | **Vượt BH-FDR (q < {fdr_alpha}): `{result['f3_xien2_bh_fdr_sig']}`**",
            "",
            "| Cặp Xiên 2 | Số lần cùng về | Tỷ lệ | Lift vs WOR | Z-score | p-value | q-value | BH-FDR |",
            "| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for r in top_x2[:8]:
            lines.append(
                f"| `{r['pair']}` | {r['hits']} | {r['rate']*100:.2f}% | ×{r['lift_vs_wor']:.3f} | {r['z_score']:+.2f} | {r['p_value']:.5f} | {r['q_value']:.4f} | {'YES' if r['bh_fdr_sig'] else 'no'} |"
            )

        lines.extend(
            [
                "",
                "## 2. Họ F4 — Toàn bộ 11.449 Cầu ghép vị trí `107×107` (`t-1 → t`)",
                f"- Lô nháy: `p < 0.05`: **`{result['f4_bridge_nhay_p_lt_005']}`** (kỳ vọng ~`572.5`) | **Vượt BH-FDR: `{result['f4_bridge_nhay_bh_fdr_sig']}`**",
                f"- Lô nhị phân vượt BH-FDR: **`{result['f4_bridge_any_bh_fdr_sig']}`** | Đề 2 số vượt BH-FDR: **`{result['f4_bridge_de2_bh_fdr_sig']}`**",
                "",
                "| Cặp cầu vị trí (t-1) | TB Số nháy | Lift nháy | Tỷ lệ Lô | Tỷ lệ Đề | Z-nháy | p-value | q-value | BH-FDR |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in top_bridges[:8]:
            lines.append(
                f"| `{r['bridge']}` | {r['lo2_nhay_mean']:.4f} | ×{r['lift_nhay']:.3f} | {r['lo2_any_rate']*100:.2f}% | {r['de2_rate']*100:.2f}% | {r['z_nhay']:+.2f} | {r['p_value']:.5f} | {r['q_value']:.4f} | {'YES' if r['bh_fdr_sig'] else 'no'} |"
            )

        lines.extend(
            [
                "",
                "## 3. Họ F5 — Tổng / Chạm / Bóng Dương / Bóng Âm / G.1 / G.7 / Nháy kép",
                f"- Số phép thử: **`{result['f5_rule_tests']}`** | `p < 0.05`: **`{result['f5_rule_p_lt_005']}`** | **Vượt BH-FDR: `{result['f5_rule_bh_fdr_sig']}`**",
                "",
                "| Quy tắc | Mục tiêu | Số ô chọn | Thực nghiệm | Nền | Lift | Z | p-value | q-value | BH-FDR |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in result["f5_rules"][:10]:
            lines.append(
                f"| `{r['rule']}` | `{r['target']}` | {r['n_selected_slots']:,} | {r['observed']:.5f} | {r['baseline']:.5f} | ×{r['lift']:.3f} | {r['z_score']:+.2f} | {r['p_value']:.5f} | {r['q_value']:.4f} | {'YES' if r['bh_fdr_sig'] else 'no'} |"
            )

        out_report_path.write_text("\n".join(lines), encoding="utf-8")
        result["report_path"] = str(out_report_path)

    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_pair_and_bridge_scan(
        root / "data" / "processed" / "draws.parquet",
        root / "experiments" / "reports" / "a2_pair_bridge_scan.md",
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
