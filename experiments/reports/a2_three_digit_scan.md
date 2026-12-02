# A2 — Báo cáo Quét Thống Kê 3 Càng (`000–999`, `<= 2023-12-31`)

- Tổng số kỳ quét: **`6,851`** (Regime B 2017–2023: **`2,506`** kỳ × 23 giải = **`57,638`** lượt rơi 3 càng).
- 3 càng Lô thực nghiệm Regime B: trung bình `0.023000` (lý thuyết `0.023000`), xác suất xuất hiện `>=1` lần: `0.022752` vs Tier-WOR `0.022754`.

## 1. Họ F1 — Phân phối đều 1.000 ô (3 càng Đề & 3 càng Lô 23 giải)
- Số phép thử: **`28`** | `p < 0.05`: **`5`** | **Vượt BH-FDR (q < 0.05): `0`**

| Chế độ | Đài | Mục tiêu | Tổng lượt rơi | Chi2 | p-value | q-value | Max số (lần) | BH-FDR |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| pneumatic_2017plus | bac_ninh | de3 | 359 | 1114.54 | 0.00610 | 0.1709 | `716` (5) | no |
| pneumatic_2017plus | all | de3 | 2,506 | 1098.95 | 0.01462 | 0.1712 | `188` (10) | no |
| mechanical_pre2017 | nam_dinh | de3 | 620 | 1092.90 | 0.02003 | 0.1712 | `066` (4) | no |
| pneumatic_2017plus | thai_binh | de3 | 358 | 1088.93 | 0.02446 | 0.1712 | `886` (4) | no |
| pneumatic_2017plus | ha_noi | de3 | 715 | 1076.61 | 0.04381 | 0.2454 | `019` (4) | no |
| pneumatic_2017plus | quang_ninh | de3 | 359 | 1069.97 | 0.05862 | 0.2601 | `631` (4) | no |
| mechanical_pre2017 | thai_binh | lo3_23prizes | 14,237 | 1065.73 | 0.07000 | 0.2601 | `739` (29) | no |
| mechanical_pre2017 | quang_ninh | lo3_23prizes | 14,283 | 1064.27 | 0.07432 | 0.2601 | `514` (28) | no |

## 2. Họ F2 — Tương tác 3 lồng cầu & Tự tương quan Lag 1..7
- Số phép thử: **`34`** | `p < 0.05`: **`1`** | **Vượt BH-FDR (q < 0.05): `0`**

| Chế độ | Phép thử | Mẫu | Thống kê | p-value | q-value | BH-FDR |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| pneumatic_2017plus | `lo3_23prizes_repeat_lag7` | 56,859 | 0.02424 | 0.01885 | 0.5621 | no |
| mechanical_pre2017 | `gdb_hundreds_repeat_lag4` | 4,341 | 0.09145 | 0.06119 | 0.5621 | no |
| mechanical_pre2017 | `gdb_hundreds_repeat_lag3` | 4,342 | 0.10755 | 0.10010 | 0.5621 | no |
| mechanical_pre2017 | `lo3_23prizes_repeat_lag5` | 98,734 | 0.02201 | 0.11922 | 0.5621 | no |
| pneumatic_2017plus | `cage_interaction_hundreds_x_tens` | 57,638 | 95.44903 | 0.13016 | 0.5621 | no |
| pneumatic_2017plus | `gdb_hundreds_repeat_lag5` | 2,501 | 0.10916 | 0.13355 | 0.5621 | no |
| pneumatic_2017plus | `gdb_hundreds_repeat_lag3` | 2,503 | 0.10907 | 0.13374 | 0.5621 | no |
| pneumatic_2017plus | `gdb_hundreds_repeat_lag7` | 2,499 | 0.09124 | 0.15158 | 0.5621 | no |