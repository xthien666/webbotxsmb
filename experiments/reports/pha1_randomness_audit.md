# Báo cáo Kiểm định Tính Ngẫu Nhiên Pha 1 (Dữ liệu <= `2023-12-31`)

- **Số kỳ kiểm định:** `6,851` (`2005-01-01` → `2023-12-31`)
- **Tổng số phép thử Chi-square:** `111`
- **Số phép thử có p < 0.05 (chưa hiệu chỉnh):** `3` (kỳ vọng ngẫu nhiên ~`5.6`)
- **Số phép thử vượt ngưỡng Bonferroni (p < 0.000450):** `0`

## 1. Tổng hợp Chi-square G.ĐB & Loto 27 theo giai đoạn

| Giai đoạn | Đài | Mục tiêu | Số mẫu | Chi2 | p-value |
| :--- | :--- | :--- | ---: | ---: | ---: |
| all | all | gdb_last2_00_99 | 6,851 | 103.44 | 0.3600 |
| all | all | loto27_00_99 | 184,977 | 101.79 | 0.4036 |
| mechanical_pre2017 | all | gdb_last2_00_99 | 4,345 | 114.68 | 0.1341 |
| mechanical_pre2017 | all | loto27_00_99 | 117,315 | 103.52 | 0.3582 |
| pneumatic_2017plus | all | gdb_last2_00_99 | 2,506 | 99.51 | 0.4668 |
| pneumatic_2017plus | all | loto27_00_99 | 67,662 | 88.69 | 0.7618 |

## 2. Kiểm định Độ Gan Loto 27 so với Phân phối Hình học Lý thuyết
- Tổng số khoảng gan quan sát: `163,271`
- Gan trung bình thực nghiệm: **`4.1914`** ngày vs lý thuyết **`4.2077`** ngày (max gan: `44` kỳ)
- Goodness-of-fit Chi2 = `18.79`, **p-value = `0.1731`**

## 3. Runs Test & Tự tương quan (Autocorrelation Lag 1–7)
- Runs Test G.ĐB Chẵn/Lẻ: `z = -0.150`, `p = 0.8811`
- Runs Test G.ĐB Tài/Xỉu (>=50): `z = -0.374`, `p = 0.7081`
- Runs Test Số lượng lô rơi hằng ngày: `z = -1.266`, `p = 0.2054`

| Lag | Autocorrelation G.ĐB (2 số) | Autocorrelation Lô rơi |
| :---: | ---: | ---: |
| 1 | +0.0087 | +0.0292 |
| 2 | +0.0085 | -0.0325 |
| 3 | +0.0134 | +0.0125 |
| 4 | +0.0174 | -0.0070 |
| 5 | +0.0075 | +0.0049 |
| 6 | +0.0056 | -0.0054 |
| 7 | -0.0077 | +0.0074 |

## 4. So sánh trực tiếp Regime A (`2005–2016`) vs Regime B (`2017–2023`)
- Two-sample Chi2 Loto 27: `chi2 = 90.13`, **p-value = `0.7266`**
- Two-sample Chi2 G.ĐB: `chi2 = 111.55`, **p-value = `0.1831`**
- Shannon Entropy Loto 27 (tối đa `6.6439` bit): Pre-2017 = `6.64322` | 2017+ = `6.64291`
- Shannon Entropy G.ĐB: Pre-2017 = `6.62481` | 2017+ = `6.61458`

## 5. Các ô Chi-square có p < 0.05 (so với ngưỡng Bonferroni)

| Giai đoạn | Đài | Mục tiêu | Số mẫu | Chi2 | p-value |
| :--- | :--- | :--- | ---: | ---: | ---: |
| pneumatic_2017plus | thai_binh | gdb_pos_1 | 358 | 23.01 | 0.00618 |
| mechanical_pre2017 | ha_noi | gdb_pos_4 | 1,243 | 21.29 | 0.01143 |
| mechanical_pre2017 | quang_ninh | gdb_pos_4 | 621 | 19.27 | 0.02296 |