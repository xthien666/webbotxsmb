"""Pha 1 statistical randomness tests: Chi-square, Geometric gap, Runs, Autocorrelation, Regime A vs B."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, chisquare, norm

from src.data.schema import PRIZE_COLS


def _shannon_entropy_bits(counts: np.ndarray) -> float:
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def _runs_test(binary_seq: np.ndarray) -> tuple[float, float]:
    """Wald-Wolfowitz runs test for a binary 0/1 sequence. Returns (z_stat, two_sided_p)."""
    seq = binary_seq.astype(int)
    n1 = int((seq == 1).sum())
    n0 = int((seq == 0).sum())
    n = n0 + n1
    if n0 == 0 or n1 == 0 or n < 10:
        return 0.0, 1.0
    runs = 1 + int(np.sum(seq[1:] != seq[:-1]))
    mean_r = 1.0 + (2.0 * n0 * n1) / n
    var_r = (2.0 * n0 * n1 * (2.0 * n0 * n1 - n)) / (n * n * (n - 1))
    if var_r <= 0:
        return 0.0, 1.0
    z = (runs - mean_r) / np.sqrt(var_r)
    pval = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return float(z), pval


def _geometric_gap_test(df: pd.DataFrame) -> dict[str, Any]:
    """Compare empirical Loto 27 gap lengths against theoretical Geometric(p = 1 - 0.99^27)."""
    p_hit = 1.0 - (0.99 ** 27)
    n = len(df)
    loto_any = np.zeros((n, 100), dtype=np.int8)
    for col in PRIZE_COLS:
        nums = df[col].str[-2:].astype(int).to_numpy()
        loto_any[np.arange(n), nums] = 1

    gaps: list[int] = []
    for k in range(100):
        idx = np.where(loto_any[:, k] == 1)[0]
        if len(idx) >= 2:
            gaps.extend(np.diff(idx).tolist())
    gaps_arr = np.array(gaps, dtype=np.int32)

    # Bin gaps into 1..14 and >=15 (tail)
    max_bin = 15
    obs = np.zeros(max_bin, dtype=np.float64)
    for g in range(1, max_bin):
        obs[g - 1] = float((gaps_arr == g).sum())
    obs[max_bin - 1] = float((gaps_arr >= max_bin).sum())

    total = float(len(gaps_arr))
    probs = np.array([((1.0 - p_hit) ** (g - 1)) * p_hit for g in range(1, max_bin)] + [(1.0 - p_hit) ** (max_bin - 1)])
    exp = total * probs
    chi2, pval = chisquare(obs, f_exp=exp)
    return {
        "n_gaps": int(total),
        "empirical_mean_gap": float(gaps_arr.mean()),
        "theoretical_mean_gap": float(1.0 / p_hit),
        "empirical_max_gap": int(gaps_arr.max()),
        "chi2": float(chi2),
        "p_value": float(pval),
    }


def audit_randomness(
    draws_path: Path,
    out_report_path: Path,
    max_date: str = "2023-12-31",
) -> dict[str, Any]:
    """Run comprehensive Phase 1 statistical audits strictly on <= max_date (no Lockbox peeking)."""
    df = pd.read_parquet(draws_path)
    df = df[df["draw_date"] <= max_date].sort_values("draw_date").reset_index(drop=True)

    # 1. Chi-square uniformity on G.DB positions & Loto 27 by regime/station
    records: list[dict[str, Any]] = []
    regime_loto_counts: dict[str, np.ndarray] = {}
    regime_gdb_counts: dict[str, np.ndarray] = {}

    for regime in ["all", "mechanical_pre2017", "pneumatic_2017plus"]:
        sub_r = df if regime == "all" else df[df["regime_id"] == regime]
        if sub_r.empty:
            continue
        for station in ["all"] + sorted(sub_r["station"].unique().tolist()):
            sub = sub_r if station == "all" else sub_r[sub_r["station"] == station]
            if len(sub) < 50:
                continue
            for pos in range(5):
                digits = sub["gdb"].str[pos].astype(int)
                counts = np.bincount(digits, minlength=10)
                chi2, pval = chisquare(counts)
                records.append(
                    {
                        "regime": regime,
                        "station": station,
                        "target": f"gdb_pos_{pos}",
                        "n": int(len(sub)),
                        "chi2": float(chi2),
                        "p_value": float(pval),
                    }
                )

        last2 = sub_r["gdb_last2"].astype(int)
        counts_100 = np.bincount(last2, minlength=100)
        chi2_100, pval_100 = chisquare(counts_100)
        regime_gdb_counts[regime] = counts_100
        records.append(
            {
                "regime": regime,
                "station": "all",
                "target": "gdb_last2_00_99",
                "n": int(len(sub_r)),
                "chi2": float(chi2_100),
                "p_value": float(pval_100),
            }
        )

        all_loto = np.concatenate([sub_r[c].str[-2:].astype(int).to_numpy() for c in PRIZE_COLS])
        counts_loto = np.bincount(all_loto, minlength=100)
        chi2_loto, pval_loto = chisquare(counts_loto)
        regime_loto_counts[regime] = counts_loto
        records.append(
            {
                "regime": regime,
                "station": "all",
                "target": "loto27_00_99",
                "n": int(len(all_loto)),
                "chi2": float(chi2_loto),
                "p_value": float(pval_loto),
            }
        )

    res_df = pd.DataFrame(records)
    n_tests = len(res_df)
    bonferroni_alpha = 0.05 / max(1, n_tests)
    sig_bonf = res_df[res_df["p_value"] < bonferroni_alpha]
    sig_raw = res_df[res_df["p_value"] < 0.05]

    # 2. Geometric gap test
    gap_test = _geometric_gap_test(df)

    # 3. Runs tests & Autocorrelation (lags 1..7)
    gdb_vals = df["gdb_last2"].astype(int).to_numpy()
    runs_even_z, runs_even_p = _runs_test((gdb_vals % 2 == 0).astype(int))
    runs_high_z, runs_high_p = _runs_test((gdb_vals >= 50).astype(int))

    # Daily loto repeat count from previous day
    loto_sets = [set(df[c].iloc[i][-2:] for c in PRIZE_COLS) for i in range(len(df))]
    repeat_counts = np.array([len(loto_sets[i] & loto_sets[i - 1]) for i in range(1, len(df))], dtype=np.float64)
    runs_rep_z, runs_rep_p = _runs_test((repeat_counts >= np.median(repeat_counts)).astype(int))

    gdb_series = pd.Series(gdb_vals.astype(np.float64))
    rep_series = pd.Series(repeat_counts)
    autocorr = {
        f"lag_{lag}": {
            "gdb_last2": float(gdb_series.autocorr(lag=lag)),
            "loto_repeat_cnt": float(rep_series.autocorr(lag=lag)),
        }
        for lag in range(1, 8)
    }

    # 4. Direct Regime A vs Regime B two-sample contingency test + Shannon Entropy
    regime_comparison: dict[str, Any] = {}
    if "mechanical_pre2017" in regime_loto_counts and "pneumatic_2017plus" in regime_loto_counts:
        c2_loto, p_loto, _, _ = chi2_contingency(
            np.vstack([regime_loto_counts["mechanical_pre2017"], regime_loto_counts["pneumatic_2017plus"]])
        )
        c2_gdb, p_gdb, _, _ = chi2_contingency(
            np.vstack([regime_gdb_counts["mechanical_pre2017"], regime_gdb_counts["pneumatic_2017plus"]])
        )
        regime_comparison = {
            "loto27_two_sample_chi2": float(c2_loto),
            "loto27_two_sample_pvalue": float(p_loto),
            "gdb_two_sample_chi2": float(c2_gdb),
            "gdb_two_sample_pvalue": float(p_gdb),
            "entropy_bits_max": float(np.log2(100)),
            "entropy_loto_pre2017": _shannon_entropy_bits(regime_loto_counts["mechanical_pre2017"]),
            "entropy_loto_2017plus": _shannon_entropy_bits(regime_loto_counts["pneumatic_2017plus"]),
            "entropy_gdb_pre2017": _shannon_entropy_bits(regime_gdb_counts["mechanical_pre2017"]),
            "entropy_gdb_2017plus": _shannon_entropy_bits(regime_gdb_counts["pneumatic_2017plus"]),
        }

    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Báo cáo Kiểm định Tính Ngẫu Nhiên Pha 1 (Dữ liệu <= `{max_date}`)",
        "",
        f"- **Số kỳ kiểm định:** `{len(df):,}` (`{df['draw_date'].min()}` → `{df['draw_date'].max()}`)",
        f"- **Tổng số phép thử Chi-square:** `{n_tests}`",
        f"- **Số phép thử có p < 0.05 (chưa hiệu chỉnh):** `{len(sig_raw)}` (kỳ vọng ngẫu nhiên ~`{0.05 * n_tests:.1f}`)",
        f"- **Số phép thử vượt ngưỡng Bonferroni (p < {bonferroni_alpha:.6f}):** `{len(sig_bonf)}`",
        "",
        "## 1. Tổng hợp Chi-square G.ĐB & Loto 27 theo giai đoạn",
        "",
        "| Giai đoạn | Đài | Mục tiêu | Số mẫu | Chi2 | p-value |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    summary_rows = res_df[(res_df["station"] == "all") & (res_df["target"].isin(["gdb_last2_00_99", "loto27_00_99"]))]
    for _, r in summary_rows.iterrows():
        lines.append(f"| {r['regime']} | {r['station']} | {r['target']} | {r['n']:,} | {r['chi2']:.2f} | {r['p_value']:.4f} |")

    lines.extend(
        [
            "",
            "## 2. Kiểm định Độ Gan Loto 27 so với Phân phối Hình học Lý thuyết",
            f"- Tổng số khoảng gan quan sát: `{gap_test['n_gaps']:,}`",
            f"- Gan trung bình thực nghiệm: **`{gap_test['empirical_mean_gap']:.4f}`** ngày vs lý thuyết **`{gap_test['theoretical_mean_gap']:.4f}`** ngày (max gan: `{gap_test['empirical_max_gap']}` kỳ)",
            f"- Goodness-of-fit Chi2 = `{gap_test['chi2']:.2f}`, **p-value = `{gap_test['p_value']:.4f}`**",
            "",
            "## 3. Runs Test & Tự tương quan (Autocorrelation Lag 1–7)",
            f"- Runs Test G.ĐB Chẵn/Lẻ: `z = {runs_even_z:.3f}`, `p = {runs_even_p:.4f}`",
            f"- Runs Test G.ĐB Tài/Xỉu (>=50): `z = {runs_high_z:.3f}`, `p = {runs_high_p:.4f}`",
            f"- Runs Test Số lượng lô rơi hằng ngày: `z = {runs_rep_z:.3f}`, `p = {runs_rep_p:.4f}`",
            "",
            "| Lag | Autocorrelation G.ĐB (2 số) | Autocorrelation Lô rơi |",
            "| :---: | ---: | ---: |",
        ]
    )
    for lag in range(1, 8):
        ac = autocorr[f"lag_{lag}"]
        lines.append(f"| {lag} | {ac['gdb_last2']:+.4f} | {ac['loto_repeat_cnt']:+.4f} |")

    if regime_comparison:
        lines.extend(
            [
                "",
                "## 4. So sánh trực tiếp Regime A (`2005–2016`) vs Regime B (`2017–2023`)",
                f"- Two-sample Chi2 Loto 27: `chi2 = {regime_comparison['loto27_two_sample_chi2']:.2f}`, **p-value = `{regime_comparison['loto27_two_sample_pvalue']:.4f}`**",
                f"- Two-sample Chi2 G.ĐB: `chi2 = {regime_comparison['gdb_two_sample_chi2']:.2f}`, **p-value = `{regime_comparison['gdb_two_sample_pvalue']:.4f}`**",
                f"- Shannon Entropy Loto 27 (tối đa `{regime_comparison['entropy_bits_max']:.4f}` bit): Pre-2017 = `{regime_comparison['entropy_loto_pre2017']:.5f}` | 2017+ = `{regime_comparison['entropy_loto_2017plus']:.5f}`",
                f"- Shannon Entropy G.ĐB: Pre-2017 = `{regime_comparison['entropy_gdb_pre2017']:.5f}` | 2017+ = `{regime_comparison['entropy_gdb_2017plus']:.5f}`",
            ]
        )

    if not sig_raw.empty:
        lines.extend(
            [
                "",
                "## 5. Các ô Chi-square có p < 0.05 (so với ngưỡng Bonferroni)",
                "",
                "| Giai đoạn | Đài | Mục tiêu | Số mẫu | Chi2 | p-value |",
                "| :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for _, r in sig_raw.sort_values("p_value").iterrows():
            lines.append(
                f"| {r['regime']} | {r['station']} | {r['target']} | {r['n']:,} | {r['chi2']:.2f} | {r['p_value']:.5f} |"
            )

    out_report_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "total_draws_audited": int(len(df)),
        "total_tests": int(n_tests),
        "raw_p_lt_0_05": int(len(sig_raw)),
        "bonferroni_significant": int(len(sig_bonf)),
        "geometric_gap_test": gap_test,
        "runs_tests": {
            "gdb_even_p": runs_even_p,
            "gdb_high_p": runs_high_p,
            "loto_repeat_p": runs_rep_p,
        },
        "autocorrelation": autocorr,
        "regime_comparison": regime_comparison,
        "report_path": str(out_report_path),
    }
