"""Deep 107-digit physical cage, intra-day independence, cross-prize 'cau' & event signal scan (<= 2023-12-31)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, chisquare

from src.data.schema import PRIZE_COLS, PRIZE_LENGTHS


def benjamini_hochberg(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Return boolean mask of hypotheses rejected under BH-FDR at level alpha."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = (np.arange(1, m + 1) / m) * alpha
    below = np.where(ranked <= thresholds)[0]
    rejected = np.zeros(m, dtype=bool)
    if len(below) > 0:
        cutoff = below[-1]
        rejected[order[: cutoff + 1]] = True
    return rejected


def bh_adjusted_qvalues(pvals: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg FDR adjusted q-values aligned to pvals."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = ranked * m / np.arange(1, m + 1)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty(m, dtype=np.float64)
    q[order] = q_ranked
    return q


_benjamini_hochberg = benjamini_hochberg


def run_deep_signal_scan(
    draws_path: Path,
    events_path: Path,
    out_report_path: Path,
    max_date: str = "2023-12-31",
) -> dict[str, Any]:
    """Run exhaustive FDR-controlled signal scan across all 107 digit positions, cages, and events."""
    draws = pd.read_parquet(draws_path)
    events = pd.read_parquet(events_path)
    mask = draws["draw_date"] <= max_date
    draws = draws[mask].sort_values("draw_date").reset_index(drop=True)
    events = events[events["draw_date"] <= max_date].sort_values("draw_date").reset_index(drop=True)

    n = len(draws)
    # 1. Exact empirical Loto 27 unique presence probability vs theoretical 1 - 0.99^27
    loto_any = np.zeros((n, 100), dtype=np.int8)
    for col in PRIZE_COLS:
        nums = draws[col].str[-2:].astype(int).to_numpy()
        loto_any[np.arange(n), nums] = 1
    emp_loto_p = float(loto_any.mean())
    theo_loto_p = 1.0 - (0.99 ** 27)

    # Check intra-day collision distribution (mean unique numbers per day vs theoretical 100*(1-0.99^27))
    unique_per_day = loto_any.sum(axis=1)
    emp_unique_mean = float(unique_per_day.mean())
    emp_unique_std = float(unique_per_day.std())

    # 2. All 5 physical ball cages across ALL 27 prizes by regime & station
    # Cage index from right: 1=units (27 prizes), 2=tens (27), 3=hundreds (23), 4=thousands (20), 5=10k (10)
    cage_cols = {
        "cage_1_units": [c for c in PRIZE_COLS if PRIZE_LENGTHS[c] >= 1],
        "cage_2_tens": [c for c in PRIZE_COLS if PRIZE_LENGTHS[c] >= 2],
        "cage_3_hundreds": [c for c in PRIZE_COLS if PRIZE_LENGTHS[c] >= 3],
        "cage_4_thousands": [c for c in PRIZE_COLS if PRIZE_LENGTHS[c] >= 4],
        "cage_5_10k": [c for c in PRIZE_COLS if PRIZE_LENGTHS[c] >= 5],
    }

    cage_records: list[dict[str, Any]] = []
    for regime in ["mechanical_pre2017", "pneumatic_2017plus"]:
        sub_r = draws[draws["regime_id"] == regime]
        for station in ["all"] + sorted(sub_r["station"].unique().tolist()):
            sub = sub_r if station == "all" else sub_r[sub_r["station"] == station]
            for cage_name, cols in cage_cols.items():
                offset = int(cage_name.split("_")[1])
                all_digits = np.concatenate([sub[c].str[-offset].astype(int).to_numpy() for c in cols])
                counts = np.bincount(all_digits, minlength=10)
                chi2, pval = chisquare(counts)
                max_dev = float(np.max(np.abs(counts / counts.sum() - 0.10)))
                cage_records.append(
                    {
                        "regime": regime,
                        "station": station,
                        "cage": cage_name,
                        "n_drops": int(len(all_digits)),
                        "max_abs_dev": max_dev,
                        "chi2": float(chi2),
                        "p_value": float(pval),
                    }
                )
    cage_df = pd.DataFrame(cage_records)
    cage_df["bh_fdr_sig"] = _benjamini_hochberg(cage_df["p_value"].to_numpy(), alpha=0.05)

    # 3. Exhaustive 107-digit Lag-1 "Cầu" Scan on Regime B (2017-2023)
    # Build (N_b, 107) matrix of all individual digits on day t
    sub_b = draws[draws["regime_id"] == "pneumatic_2017plus"].reset_index(drop=True)
    digit_cols_list: list[np.ndarray] = []
    digit_names: list[str] = []
    for c in PRIZE_COLS:
        L = PRIZE_LENGTHS[c]
        for pos in range(L):
            digit_cols_list.append(sub_b[c].str[pos].astype(int).to_numpy())
            digit_names.append(f"{c}[{pos}]")
    D_mat = np.stack(digit_cols_list, axis=1)  # (N_b, 107)

    # Targets on day t: gdb_head (0..9), gdb_tail (0..9), and most-frequent loto tail (0..9)
    y_gdb_head = sub_b["gdb_head"].astype(int).to_numpy()[1:]
    y_gdb_tail = sub_b["gdb_tail"].astype(int).to_numpy()[1:]
    # For loto27: count occurrences of each tail digit 0..9 across all 27 prizes on day t -> check if digit_i(t-1) shifts distribution
    loto_tail_counts = np.zeros((len(sub_b), 10), dtype=np.int32)
    for c in PRIZE_COLS:
        td = sub_b[c].str[-1].astype(int).to_numpy()
        np.add.at(loto_tail_counts, (np.arange(len(sub_b)), td), 1)
    loto_tail_next = loto_tail_counts[1:]  # (N_b-1, 10)

    cau_records: list[dict[str, Any]] = []
    for j, dname in enumerate(digit_names):
        x_prev = D_mat[:-1, j]
        # 10x10 contingency against gdb_head(t) and gdb_tail(t)
        for tname, y_t in [("gdb_head", y_gdb_head), ("gdb_tail", y_gdb_tail)]:
            ct = np.zeros((10, 10), dtype=np.int64)
            np.add.at(ct, (x_prev, y_t), 1)
            chi2, pval, _, _ = chi2_contingency(ct)
            cau_records.append({"source": dname, "target": tname, "chi2": float(chi2), "p_value": float(pval)})

        # 10x10 contingency against all 27 loto tails on day t (27x sample size!)
        ct_loto = np.zeros((10, 10), dtype=np.int64)
        for d_val in range(10):
            ct_loto[d_val] = loto_tail_next[x_prev == d_val].sum(axis=0)
        chi2_l, pval_l, _, _ = chi2_contingency(ct_loto)
        cau_records.append({"source": dname, "target": "loto27_all_tails", "chi2": float(chi2_l), "p_value": float(pval_l)})

    cau_df = pd.DataFrame(cau_records)
    cau_df["bh_fdr_sig"] = _benjamini_hochberg(cau_df["p_value"].to_numpy(), alpha=0.05)

    # 4. Event / Context conditional shift scan on Regime B (2017-2023)
    ev_b = events[events["regime_id"] == "pneumatic_2017plus"].reset_index(drop=True)
    event_records: list[dict[str, Any]] = []
    for ev_col in ["weekday", "solar_month", "lunar_month", "is_tet_window", "is_post_break"]:
        groups = ev_b[ev_col].to_numpy()
        uniq = sorted(pd.unique(groups).tolist())
        if len(uniq) < 2:
            continue
        ct_ev = np.zeros((len(uniq), 10), dtype=np.int64)
        for idx_g, gval in enumerate(uniq):
            ct_ev[idx_g] = loto_tail_counts[groups == gval].sum(axis=0)
        if (ct_ev.sum(axis=1) > 0).sum() >= 2:
            chi2_e, pval_e, _, _ = chi2_contingency(ct_ev)
            event_records.append(
                {
                    "event_feature": ev_col,
                    "n_groups": len(uniq),
                    "chi2": float(chi2_e),
                    "p_value": float(pval_e),
                }
            )
    ev_df = pd.DataFrame(event_records)

    # 5. Same-day pairwise prize correlation check (e.g., does gdb_last2 == g1_last2 happen at rate 1/100?)
    gdb_l2 = sub_b["gdb"].str[-2:].astype(int).to_numpy()
    g1_l2 = sub_b["g1"].str[-2:].astype(int).to_numpy()
    g7_1_l2 = sub_b["g7_1"].astype(int).to_numpy()
    g7_4_l2 = sub_b["g7_4"].astype(int).to_numpy()
    match_gdb_g1 = float((gdb_l2 == g1_l2).mean())
    match_g7 = float((g7_1_l2 == g7_4_l2).mean())

    # Build Markdown report
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Báo cáo Quét Tín Hiệu Chuyên Sâu 107 Vị Trí & Cầu Lô (`<= {max_date}`)",
        "",
        "## 1. Xác suất nền thực nghiệm Loto 27 (Toàn bộ 2005–2023)",
        f"- Xác suất thực nghiệm xuất hiện >=1 lần trong 27 giải: **`{emp_loto_p:.7f}`** vs lý thuyết $1 - 0.99^{{27}} =$ **`{theo_loto_p:.7f}`** (chênh lệch `{emp_loto_p - theo_loto_p:+.7f}`)",
        f"- Số lượng số loto phân biệt trung bình/ngày: **`{emp_unique_mean:.3f}`** ± `{emp_unique_std:.3f}` (lý thuyết `23.766`)",
        f"- Tỷ lệ trùng nội ngày `G.ĐB == G.1`: `{match_gdb_g1:.4f}` | `G7_1 == G7_4`: `{match_g7:.4f}` (lý thuyết `0.0100`)",
        "",
        "## 2. Quét 5 Lồng Cầu Vật Lý trên TOÀN BỘ 27 Giải theo Đài (gấp 27x mẫu so với chỉ G.ĐB)",
        f"- Tổng số phép thử (2 giai đoạn × 7 nhóm đài × 5 lồng): **`{len(cage_df)}`**",
        f"- Số ô có p < 0.05 (chưa hiệu chỉnh): **`{int((cage_df['p_value'] < 0.05).sum())}`** (kỳ vọng ngẫu nhiên ~`{0.05 * len(cage_df):.1f}`)",
        f"- Số ô vượt ngưỡng **Benjamini-Hochberg FDR (q < 0.05)**: **`{int(cage_df['bh_fdr_sig'].sum())}`**",
        "",
        "### Top 8 ô Lồng Cầu có p-value nhỏ nhất",
        "| Giai đoạn | Đài | Lồng cầu | Số lượt rơi bóng | Độ lệch max vs 10% | Chi2 | p-value | BH-FDR |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for _, r in cage_df.sort_values("p_value").head(8).iterrows():
        lines.append(
            f"| {r['regime']} | {r['station']} | {r['cage']} | {r['n_drops']:,} | {r['max_abs_dev']*100:.3f}% | {r['chi2']:.2f} | {r['p_value']:.5f} | {'YES' if r['bh_fdr_sig'] else 'no'} |"
        )

    lines.extend(
        [
            "",
            "## 3. Quét Toàn Bộ 107 Vị Trí Chữ Số 'Cầu' Lag-1 (`Regime B 2017–2023`)",
            f"- Tổng số cặp cầu kiểm định (`107` vị trí × `3` mục tiêu): **`{len(cau_df)}`**",
            f"- Số cặp có p < 0.05 (chưa hiệu chỉnh): **`{int((cau_df['p_value'] < 0.05).sum())}`** (kỳ vọng ngẫu nhiên ~`{0.05 * len(cau_df):.1f}`)",
            f"- Số cặp vượt ngưỡng **BH-FDR (q < 0.05)**: **`{int(cau_df['bh_fdr_sig'].sum())}`**",
            "",
            "### Top 8 cặp Cầu có p-value nhỏ nhất",
            "| Vị trí nguồn (t-1) | Mục tiêu (t) | Chi2 | p-value | BH-FDR |",
            "| :--- | :--- | ---: | ---: | :---: |",
        ]
    )
    for _, r in cau_df.sort_values("p_value").head(8).iterrows():
        lines.append(
            f"| `{r['source']}` | `{r['target']}` | {r['chi2']:.2f} | {r['p_value']:.5f} | {'YES' if r['bh_fdr_sig'] else 'no'} |"
        )

    lines.extend(
        [
            "",
            "## 4. Quét Nhãn Sự Kiện & Lịch (`Regime B 2017–2023`)",
            "| Nhãn sự kiện | Số nhóm | Chi2 | p-value |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for _, r in ev_df.iterrows():
        lines.append(f"| `{r['event_feature']}` | {int(r['n_groups'])} | {r['chi2']:.2f} | {r['p_value']:.4f} |")

    out_report_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "emp_loto_p": emp_loto_p,
        "theo_loto_p": theo_loto_p,
        "cage_tests_total": int(len(cage_df)),
        "cage_p_lt_005": int((cage_df["p_value"] < 0.05).sum()),
        "cage_bh_fdr_sig": int(cage_df["bh_fdr_sig"].sum()),
        "cau_tests_total": int(len(cau_df)),
        "cau_p_lt_005": int((cau_df["p_value"] < 0.05).sum()),
        "cau_bh_fdr_sig": int(cau_df["bh_fdr_sig"].sum()),
        "event_tests": event_records,
        "report_path": str(out_report_path),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_deep_signal_scan(
        root / "data" / "processed" / "draws.parquet",
        root / "data" / "processed" / "events.parquet",
        root / "experiments" / "reports" / "deep_107digit_signal_scan.md",
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
