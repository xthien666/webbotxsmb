# Báo cáo Quét Tín Hiệu Chuyên Sâu 107 Vị Trí & Cầu Lô (`<= 2023-12-31`)

## 1. Xác suất nền thực nghiệm Loto 27 (Toàn bộ 2005–2023)
- Xác suất thực nghiệm xuất hiện >=1 lần trong 27 giải: **`0.2384630`** vs lý thuyết $1 - 0.99^{27} =$ **`0.2376573`** (chênh lệch `+0.0008057`)
- Số lượng số loto phân biệt trung bình/ngày: **`23.846`** ± `1.494` (lý thuyết `23.766`)
- Tỷ lệ trùng nội ngày `G.ĐB == G.1`: `0.0072` | `G7_1 == G7_4`: `0.0000` (lý thuyết `0.0100`)

## 2. Quét 5 Lồng Cầu Vật Lý trên TOÀN BỘ 27 Giải theo Đài (gấp 27x mẫu so với chỉ G.ĐB)
- Tổng số phép thử (2 giai đoạn × 7 nhóm đài × 5 lồng): **`70`**
- Số ô có p < 0.05 (chưa hiệu chỉnh): **`5`** (kỳ vọng ngẫu nhiên ~`3.5`)
- Số ô vượt ngưỡng **Benjamini-Hochberg FDR (q < 0.05)**: **`0`**

### Top 8 ô Lồng Cầu có p-value nhỏ nhất
| Giai đoạn | Đài | Lồng cầu | Số lượt rơi bóng | Độ lệch max vs 10% | Chi2 | p-value | BH-FDR |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| mechanical_pre2017 | all | cage_3_hundreds | 99,935 | 0.357% | 25.96 | 0.00207 | no |
| pneumatic_2017plus | quang_ninh | cage_4_thousands | 7,180 | 1.058% | 24.22 | 0.00397 | no |
| pneumatic_2017plus | all | cage_4_thousands | 50,120 | 0.405% | 18.15 | 0.03344 | no |
| pneumatic_2017plus | nam_dinh | cage_2_tens | 9,639 | 0.704% | 17.31 | 0.04408 | no |
| mechanical_pre2017 | bac_ninh | cage_3_hundreds | 14,260 | 0.715% | 16.96 | 0.04938 | no |
| pneumatic_2017plus | quang_ninh | cage_5_10k | 3,590 | 1.170% | 16.56 | 0.05602 | no |
| mechanical_pre2017 | hai_phong | cage_5_10k | 6,220 | 1.093% | 16.41 | 0.05871 | no |
| pneumatic_2017plus | hai_phong | cage_3_hundreds | 8,234 | 1.086% | 16.22 | 0.06241 | no |

## 3. Quét Toàn Bộ 107 Vị Trí Chữ Số 'Cầu' Lag-1 (`Regime B 2017–2023`)
- Tổng số cặp cầu kiểm định (`107` vị trí × `3` mục tiêu): **`321`**
- Số cặp có p < 0.05 (chưa hiệu chỉnh): **`11`** (kỳ vọng ngẫu nhiên ~`16.1`)
- Số cặp vượt ngưỡng **BH-FDR (q < 0.05)**: **`0`**

### Top 8 cặp Cầu có p-value nhỏ nhất
| Vị trí nguồn (t-1) | Mục tiêu (t) | Chi2 | p-value | BH-FDR |
| :--- | :--- | ---: | ---: | :---: |
| `g3_5[3]` | `gdb_head` | 121.12 | 0.00260 | no |
| `g3_6[3]` | `loto27_all_tails` | 115.80 | 0.00677 | no |
| `g3_5[4]` | `gdb_tail` | 110.70 | 0.01585 | no |
| `g3_6[2]` | `gdb_head` | 108.80 | 0.02138 | no |
| `g3_4[4]` | `loto27_all_tails` | 107.59 | 0.02573 | no |
| `g4_1[3]` | `loto27_all_tails` | 107.06 | 0.02787 | no |
| `g4_1[3]` | `gdb_tail` | 105.71 | 0.03405 | no |
| `g3_3[1]` | `gdb_head` | 104.63 | 0.03982 | no |

## 4. Quét Nhãn Sự Kiện & Lịch (`Regime B 2017–2023`)
| Nhãn sự kiện | Số nhóm | Chi2 | p-value |
| :--- | ---: | ---: | ---: |
| `weekday` | 7 | 76.93 | 0.0219 |
| `solar_month` | 12 | 101.27 | 0.4178 |
| `lunar_month` | 12 | 107.75 | 0.2573 |
| `is_tet_window` | 2 | 6.52 | 0.6869 |
| `is_post_break` | 2 | 4.21 | 0.8974 |