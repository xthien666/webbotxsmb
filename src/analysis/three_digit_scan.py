"""A2: Three-digit (3 càng Đề & 3 càng Lô 23 prizes) uniformity, 3-cage interaction & lag scan (<= 2023-12-31)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2_contingency, chisquare

from src.analysis.deep_signal_scan import benjamini_hochberg, bh_adjusted_qvalues
from src.analysis.multiplicity_wor import exact_wor_moments
from src.targets.definitions import PRIZE_COLS_3DIGIT, build_targets


def run_three_digit_scan(
    draws_path: Path,
    out_report_path: Path | None = None,
    max_date: str = "2023-12-31",
    fdr_alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Scan 3-digit (000..999) uniformity, 3-cage pairwise interactions, and lag-1..7 autocorrelation
    strictly on draws <= max_date, with family-wise BH-FDR control.
    """
    draws = pd.read_parquet(draws_path)
    draws = draws[draws["draw_date"] <= max_date].sort_values("draw_date").reset_index(drop=True)
    targets = build_targets(draws, include_xien2=False)
    de3_onehot = targets["de3_onehot"]  # (N, 1000)
    lo3_count = targets["lo3_count"]    # (N, 1000)

    # Family 1: 1,000-cell uniformity across regimes & stations for de3 and lo3 (23 prizes/day)
    unif_records: list[dict[str, Any]] = []
    for regime in ["mechanical_pre2017", "pneumatic_2017plus"]:
        reg_mask = (draws["regime_id"] == regime).to_numpy()
        stations = ["all"] + sorted(draws.loc[reg_mask, "station"].unique().tolist())
        for st in stations:
            mask = reg_mask if st == "all" else (reg_mask & (draws["station"] == st).to_numpy())
            n_days = int(mask.sum())
            if n_days < 30:
                continue
            for tname, mat in [("de3", de3_onehot), ("lo3_23prizes", lo3_count)]:
                counts = mat[mask].sum(axis=0).astype(np.float64)
                total = float(counts.sum())
                expected = total / 1000.0
                # Chi-square valid when expected >= 1; also report max-cell binomial p-value for sparse de3
                chi2_val, p_chi2 = chisquare(counts)
                max_idx = int(np.argmax(counts))
                max_cnt = int(round(counts[max_idx]))
                p_max_cell = float(binomtest(max_cnt, int(round(total)), 0.001, alternative="greater").pvalue)
                # Use chi2 when expected >= 5, else conservative chi2 still reported alongside max-cell test
                unif_records.append(
                    {
                        "regime": regime,
                        "station": st,
                        "target": tname,
                        "n_days": n_days,
                        "total_drops": int(round(total)),
                        "expected_per_cell": round(expected, 3),
                        "chi2": float(chi2_val),
                        "p_value": float(p_chi2),
                        "max_number": f"{max_idx:03d}",
                        "max_count": max_cnt,
                        "max_cell_p": p_max_cell,
                    }
                )

    unif_df = pd.DataFrame(unif_records)
    if not unif_df.empty:
        unif_df["q_value"] = bh_adjusted_qvalues(unif_df["p_value"].to_numpy())
        unif_df["bh_fdr_sig"] = benjamini_hochberg(unif_df["p_value"].to_numpy(), alpha=fdr_alpha)

    # Family 2: 3-cage pairwise interactions (hundreds×tens, hundreds×units, tens×units) + lag 1..7 repeat & autocorr
    inter_records: list[dict[str, Any]] = []
    for regime in ["mechanical_pre2017", "pneumatic_2017plus"]:
        sub = draws[draws["regime_id"] == regime].reset_index(drop=True)
        # Concatenate all 23 three-digit drops across the regime
        vals_all = np.concatenate([sub[c].astype(str).str[-3:].astype(int).to_numpy() for c in PRIZE_COLS_3DIGIT])
        h_dig = vals_all // 100
        t_dig = (vals_all // 10) % 10
        u_dig = vals_all % 10

        for pair_name, d1, d2 in [
            ("hundreds_x_tens", h_dig, t_dig),
            ("hundreds_x_units", h_dig, u_dig),
            ("tens_x_units", t_dig, u_dig),
        ]:
            ct = np.zeros((10, 10), dtype=np.int64)
            np.add.at(ct, (d1, d2), 1)
            chi2_v, p_v, _, _ = chi2_contingency(ct)
            inter_records.append(
                {
                    "regime": regime,
                    "test": f"cage_interaction_{pair_name}",
                    "n_samples": int(len(vals_all)),
                    "stat": float(chi2_v),
                    "p_value": float(p_v),
                }
            )

        # Lag 1..7 tests on Regime B & A: (a) hundreds digit of G.DB lag k autocorr/repeat, (b) lo3_23prizes repeat rate
        sub_mask = (draws["regime_id"] == regime).to_numpy()
        sub_lo3_any = (lo3_count[sub_mask] > 0).astype(np.float64)
        sub_de3_num = np.argmax(de3_onehot[sub_mask], axis=1)
        sub_h_gdb = sub_de3_num // 100
        wor_p_lo3_any = exact_wor_moments()["lo3_any_prob"]

        for lag in range(1, 8):
            # Test 1: G.DB hundreds digit lag-k repeat (baseline 0.10)
            rep_h = int((sub_h_gdb[lag:] == sub_h_gdb[:-lag]).sum())
            n_h = int(len(sub_h_gdb) - lag)
            p_h = float(binomtest(rep_h, n_h, 0.10, alternative="two-sided").pvalue)
            inter_records.append(
                {
                    "regime": regime,
                    "test": f"gdb_hundreds_repeat_lag{lag}",
                    "n_samples": n_h,
                    "stat": float(rep_h / n_h),
                    "p_value": p_h,
                }
            )
            # Test 2: 3-càng Lô (23 prizes) lag-k repeat rate (given number appeared at t-lag, prob at t vs wor_p_lo3_any)
            prev_hit = sub_lo3_any[:-lag] > 0
            next_hit = sub_lo3_any[lag:] > 0
            trials = int(prev_hit.sum())
            hits = int((prev_hit & next_hit).sum())
            p_rep3 = float(binomtest(hits, trials, wor_p_lo3_any, alternative="two-sided").pvalue)
            inter_records.append(
                {
                    "regime": regime,
                    "test": f"lo3_23prizes_repeat_lag{lag}",
                    "n_samples": trials,
                    "stat": float(hits / max(1, trials)),
                    "p_value": p_rep3,
                }
            )

    inter_df = pd.DataFrame(inter_records)
    if not inter_df.empty:
        inter_df["q_value"] = bh_adjusted_qvalues(inter_df["p_value"].to_numpy())
        inter_df["bh_fdr_sig"] = benjamini_hochberg(inter_df["p_value"].to_numpy(), alpha=fdr_alpha)

    # Empirical 3-càng summary vs exact Tier-WOR
    wor = exact_wor_moments()
    reg_b_mask = (draws["regime_id"] == "pneumatic_2017plus").to_numpy()
    emp_lo3_mean_b = float(lo3_count[reg_b_mask].mean())
    emp_lo3_any_b = float((lo3_count[reg_b_mask] > 0).mean())

    result: dict[str, Any] = {
        "max_date": max_date,
        "n_draws_total": int(len(draws)),
        "n_draws_regime_b": int(reg_b_mask.sum()),
        "total_3digit_drops_regime_b": int(reg_b_mask.sum() * 23),
        "emp_lo3_mean_regime_b": emp_lo3_mean_b,
        "theo_lo3_mean": wor["lo3_expected_count"],
        "emp_lo3_any_regime_b": emp_lo3_any_b,
        "theo_lo3_any_wor": wor["lo3_any_prob"],
        "uniformity_tests_total": int(len(unif_df)),
        "uniformity_p_lt_005": int((unif_df["p_value"] < 0.05).sum()) if not unif_df.empty else 0,
        "uniformity_bh_fdr_sig": int(unif_df["bh_fdr_sig"].sum()) if not unif_df.empty else 0,
        "uniformity_top8": unif_df.sort_values("p_value").head(8).to_dict(orient="records") if not unif_df.empty else [],
        "interaction_lag_tests_total": int(len(inter_df)),
        "interaction_lag_p_lt_005": int((inter_df["p_value"] < 0.05).sum()) if not inter_df.empty else 0,
        "interaction_lag_bh_fdr_sig": int(inter_df["bh_fdr_sig"].sum()) if not inter_df.empty else 0,
        "interaction_lag_top8": inter_df.sort_values("p_value").head(8).to_dict(orient="records") if not inter_df.empty else [],
    }

    if out_report_path is not None:
        out_report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# A2 — Báo cáo Quét Thống Kê 3 Càng (`000–999`, `<= {max_date}`)",
            "",
            f"- Tổng số kỳ quét: **`{result['n_draws_total']:,}`** (Regime B 2017–2023: **`{result['n_draws_regime_b']:,}`** kỳ × 23 giải = **`{result['total_3digit_drops_regime_b']:,}`** lượt rơi 3 càng).",
            f"- 3 càng Lô thực nghiệm Regime B: trung bình `{emp_lo3_mean_b:.6f}` (lý thuyết `0.023000`), xác suất xuất hiện `>=1` lần: `{emp_lo3_any_b:.6f}` vs Tier-WOR `{wor['lo3_any_prob']:.6f}`.",
            "",
            "## 1. Họ F1 — Phân phối đều 1.000 ô (3 càng Đề & 3 càng Lô 23 giải)",
            f"- Số phép thử: **`{result['uniformity_tests_total']}`** | `p < 0.05`: **`{result['uniformity_p_lt_005']}`** | **Vượt BH-FDR (q < {fdr_alpha}): `{result['uniformity_bh_fdr_sig']}`**",
            "",
            "| Chế độ | Đài | Mục tiêu | Tổng lượt rơi | Chi2 | p-value | q-value | Max số (lần) | BH-FDR |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
        for r in result["uniformity_top8"]:
            lines.append(
                f"| {r['regime']} | {r['station']} | {r['target']} | {r['total_drops']:,} | {r['chi2']:.2f} | {r['p_value']:.5f} | {r['q_value']:.4f} | `{r['max_number']}` ({r['max_count']}) | {'YES' if r['bh_fdr_sig'] else 'no'} |"
            )
        lines.extend(
            [
                "",
                "## 2. Họ F2 — Tương tác 3 lồng cầu & Tự tương quan Lag 1..7",
                f"- Số phép thử: **`{result['interaction_lag_tests_total']}`** | `p < 0.05`: **`{result['interaction_lag_p_lt_005']}`** | **Vượt BH-FDR (q < {fdr_alpha}): `{result['interaction_lag_bh_fdr_sig']}`**",
                "",
                "| Chế độ | Phép thử | Mẫu | Thống kê | p-value | q-value | BH-FDR |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in result["interaction_lag_top8"]:
            lines.append(
                f"| {r['regime']} | `{r['test']}` | {r['n_samples']:,} | {r['stat']:.5f} | {r['p_value']:.5f} | {r['q_value']:.4f} | {'YES' if r['bh_fdr_sig'] else 'no'} |"
            )
        out_report_path.write_text("\n".join(lines), encoding="utf-8")
        result["report_path"] = str(out_report_path)

    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_three_digit_scan(
        root / "data" / "processed" / "draws.parquet",
        root / "experiments" / "reports" / "a2_three_digit_scan.md",
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
