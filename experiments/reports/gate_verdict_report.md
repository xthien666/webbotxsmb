# Phán quyết Cổng cứng A5 (2024 & 2025–2026): **FAIL**

- **Nhánh tiếp theo:** `Phase_B_Product_Proposal`
- **Mã băm đăng ký trước (`preregistration.yaml`):** `6d61842c863e56d1`
- **Mã băm chiến lược đã khóa (`frozen_strategies.json`):** `547a61bb72da063b`
- **Số chiến lược vượt đồng thời mọi điều kiện cổng:** **`0 / 16`**

## 1. Kết quả từng chiến lược trên 2 bảng tỷ lệ chính (`traditional` & `near_fair`)
| Chiến lược | Mục tiêu | Bảng | Số lệnh (24 / 25–26) | ROI 2024 | ROI 2025–26 | ROI tổng | ROI bỏ top 1% | perm p (gốc / adj) | Min lift phát hiện (power 80%) | Cổng |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `lo2_nhay_traditional_topk_diag` | `lo2_nhay` | `traditional` | 3620 / 3690 | +1.33% | -9.44% | -2.61% | -5.25% | 1.0000 / 1.0000 | ×1.077 | **FAIL** |
| `lo2_nhay_traditional_kelly_strict` | `lo2_nhay` | `traditional` | 0 / 0 | +0.00% | +0.00% | +0.00% | +0.00% | 1.0000 / 1.0000 | ×1.059 | **FAIL** |
| `lo2_nhay_near_fair_topk_diag` | `lo2_nhay` | `near_fair` | 3620 / 6920 | +6.55% | -2.34% | +0.81% | -1.70% | 0.3359 / 1.0000 | ×1.059 | **FAIL** |
| `lo2_nhay_near_fair_kelly_moderate` | `lo2_nhay` | `near_fair` | 82 / 40 | +8.22% | +50.26% | +23.37% | +16.74% | 0.1476 / 1.0000 | ×1.186 | **FAIL** |
| `de2_traditional_topk_diag` | `de2` | `traditional` | 260 / 375 | -45.55% | -47.43% | -45.55% | -72.92% | 1.0000 / 1.0000 | ×1.971 | **FAIL** |
| `de2_traditional_kelly_strict` | `de2` | `traditional` | 0 / 0 | +0.00% | +0.00% | +0.00% | +0.00% | 1.0000 / 1.0000 | ×1.434 | **FAIL** |
| `de2_near_fair_topk_diag` | `de2` | `near_fair` | 270 / 380 | -29.26% | -28.18% | -29.26% | -65.06% | 1.0000 / 1.0000 | ×1.971 | **FAIL** |
| `de2_near_fair_kelly_moderate` | `de2` | `near_fair` | 324 / 1235 | -64.03% | -31.29% | -38.21% | -56.68% | 1.0000 / 1.0000 | ×1.798 | **FAIL** |
| `de3_traditional_topk_diag` | `de3` | `traditional` | 36 / 36 | -100.00% | -100.00% | -100.00% | -100.00% | 1.0000 / 1.0000 | ×4.084 | **FAIL** |
| `de3_traditional_kelly_strict` | `de3` | `traditional` | 0 / 0 | +0.00% | +0.00% | +0.00% | +0.00% | 1.0000 / 1.0000 | ×4.084 | **FAIL** |
| `de3_near_fair_topk_diag` | `de3` | `near_fair` | 36 / 36 | -100.00% | -100.00% | -100.00% | -100.00% | 1.0000 / 1.0000 | ×4.084 | **FAIL** |
| `de3_near_fair_kelly_strict` | `de3` | `near_fair` | 544 / 387 | -100.00% | -100.00% | -100.00% | -100.00% | 1.0000 / 1.0000 | ×4.084 | **FAIL** |
| `xien2_traditional_topk_diag` | `xien2` | `traditional` | 325 / 390 | -53.63% | -45.78% | -53.63% | -57.07% | 1.0000 / 1.0000 | ×1.404 | **FAIL** |
| `xien2_traditional_kelly_strict` | `xien2` | `traditional` | 0 / 0 | +0.00% | +0.00% | +0.00% | +0.00% | 1.0000 / 1.0000 | ×1.181 | **FAIL** |
| `xien2_near_fair_topk_diag` | `xien2` | `near_fair` | 1810 / 1035 | +10.22% | -13.95% | +0.25% | -1.20% | 0.4887 / 1.0000 | ×1.246 | **FAIL** |
| `xien2_near_fair_kelly_strict` | `xien2` | `near_fair` | 0 / 0 | +0.00% | +0.00% | +0.00% | +0.00% | 1.0000 / 1.0000 | ×1.181 | **FAIL** |

## 2. Báo cáo độ nhạy (`sensitivity_only` — không dùng chấm cổng)
| Chiến lược | Biến thể tỷ lệ | Nền EV | Số lệnh | Net ROI | ROI bỏ top 1% | raw perm p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `lo2_nhay_traditional_topk_diag` | `lo2_nhay_high_995` (27.0/99.5) | -0.50% | 10540 | +1.27% | -1.24% | 0.2551 |
| `lo2_nhay_near_fair_topk_diag` | `lo2_nhay_high_995` (27.0/99.5) | -0.50% | 10540 | +1.27% | -1.24% | 0.2551 |
| `lo2_nhay_near_fair_kelly_moderate` | `lo2_nhay_high_995` (27.0/99.5) | -0.50% | 2619 | +1.49% | -4.43% | 0.3823 |
| `de2_traditional_topk_diag` | `de2_trad_phe_075` (0.75/70.0) | -6.67% | 270 | -32.61% | -66.55% | 1.0000 |
| `de2_traditional_topk_diag` | `de2_trad_phe_080` (0.8/70.0) | -12.50% | 270 | -36.13% | -68.14% | 1.0000 |
| `de2_near_fair_topk_diag` | `de2_trad_phe_075` (0.75/70.0) | -6.67% | 270 | -32.61% | -66.55% | 1.0000 |
| `de2_near_fair_topk_diag` | `de2_trad_phe_080` (0.8/70.0) | -12.50% | 270 | -36.13% | -68.14% | 1.0000 |
| `de2_near_fair_kelly_moderate` | `de2_trad_phe_075` (0.75/70.0) | -6.67% | 12 | -100.00% | -100.00% | 1.0000 |
| `de2_near_fair_kelly_moderate` | `de2_trad_phe_080` (0.8/70.0) | -12.50% | 0 | +0.00% | +0.00% | 1.0000 |
| `de3_traditional_topk_diag` | `de3_high_960` (1.0/960.0) | -4.00% | 36 | -100.00% | -100.00% | 1.0000 |
| `de3_traditional_topk_diag` | `de3_high_980` (1.0/980.0) | -2.00% | 36 | -100.00% | -100.00% | 1.0000 |
| `de3_near_fair_topk_diag` | `de3_high_960` (1.0/960.0) | -4.00% | 36 | -100.00% | -100.00% | 1.0000 |
| `de3_near_fair_topk_diag` | `de3_high_980` (1.0/980.0) | -2.00% | 36 | -100.00% | -100.00% | 1.0000 |
| `de3_near_fair_kelly_strict` | `de3_high_960` (1.0/960.0) | -4.00% | 467 | -100.00% | -100.00% | 1.0000 |
| `de3_near_fair_kelly_strict` | `de3_high_980` (1.0/980.0) | -2.00% | 2006 | -100.00% | -100.00% | 1.0000 |
| `xien2_traditional_topk_diag` | `xien2_trad_11` (1.0/11.0) | -39.37% | 340 | -50.96% | -54.56% | 1.0000 |
| `xien2_traditional_topk_diag` | `xien2_trad_12` (1.0/12.0) | -33.86% | 350 | -47.91% | -51.69% | 1.0000 |
| `xien2_traditional_topk_diag` | `xien2_high_165` (1.0/16.5) | -9.05% | 2805 | -1.70% | -3.09% | 1.0000 |
| `xien2_near_fair_topk_diag` | `xien2_trad_11` (1.0/11.0) | -39.37% | 340 | -50.96% | -54.56% | 1.0000 |
| `xien2_near_fair_topk_diag` | `xien2_trad_12` (1.0/12.0) | -33.86% | 350 | -47.91% | -51.69% | 1.0000 |
| `xien2_near_fair_topk_diag` | `xien2_high_165` (1.0/16.5) | -9.05% | 2805 | -1.70% | -3.09% | 1.0000 |
| `xien2_near_fair_kelly_strict` | `xien2_trad_11` (1.0/11.0) | -39.37% | 0 | +0.00% | +0.00% | 1.0000 |
| `xien2_near_fair_kelly_strict` | `xien2_trad_12` (1.0/12.0) | -33.86% | 0 | +0.00% | +0.00% | 1.0000 |
| `xien2_near_fair_kelly_strict` | `xien2_high_165` (1.0/16.5) | -9.05% | 0 | +0.00% | +0.00% | 1.0000 |