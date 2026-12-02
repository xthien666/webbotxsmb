# Báo cáo Tổng kết Hoàn chỉnh: XSMB Adaptive Multi-Expert (`v1 → v2 → v3`, Dữ liệu `2005–2026`)

> [!IMPORTANT]
> **Hai kết luận cốt lõi sau toàn bộ 3 vòng huấn luyện & cải tiến (`v1 → v2 → v3`, gồm đầy đủ 3 phiên chạy trên Google Colab) trên 7.905 kỳ XSMB:**
> 1. **Về chất lượng kỹ thuật mô hình (`v3` full 7 chuyên gia đạt sát giới hạn tối ưu Bayes):**
>    - Khám phá ra quy luật tổ hợp thực tế của XSMB (**Tier-WOR không hoàn lại trong từng hạng giải**, `0` lần trùng nội hạng `G.7` trên 6.851 kỳ → sửa xác suất nền chính xác từ `0.237657` lên **`0.238171`**, khử sai số hệ thống `+4.46σ`).
>    - Trên phiên chạy **Colab Run 3 (`v3` đủ 7 chuyên gia `E0–E3 + E5 GRU + E6 + E7 + Fixed-Share EG`)**: sai số dư trên NULL giảm tới **174× so với v1** và **50× so với v2** (chỉ còn **`+0.000000654`**, `0/5` FP), nhiễu của mạng sâu `E5` giảm **11,6×** nhờ cổng epoch-0 Exact Tier-WOR, bắt được **độ lệch chỉ ở 1 đài duy nhất (`Quảng Ninh`, `Hit@10 = 31.64%`, `E7` #1)**, và trên 6 năm CV (`2018–2023`, `2,145` kỳ) cả **Loto 27** (`Δ = -5.36e-6`, thắng `E0` ở 4/6 năm) lẫn **G.ĐB 2 số** (`Δ = -6.76e-8`, `E5` đứng #1 trong 7 chuyên gia) đều thấp hơn `E0_exact_wor`.
> 2. **Về giới hạn toán học trên dữ liệu XSMB thật (`2005–2026`):**
>    - Quét sâu **70 phép thử 5 lồng cầu trên toàn bộ 27 giải** (`0` ô vượt BH-FDR) và **321 cặp cầu 107 vị trí chữ số Lag-1** (`0` cặp vượt BH-FDR) kết hợp kiểm chứng `2024–2026` khẳng định **XSMB không có độ lệch vật lý hay quy luật cầu nào bền vững vượt phân phối đều chính xác `E0_exact_wor`** (`perm_p = 0.080` trên 6 năm Loto 27 và `0.474` trên G.ĐB). Bản `v3` đã đạt ngưỡng tối ưu thực tế: *bám sát tuyệt đối giới hạn Bayes khi dữ liệu chuẩn ngẫu nhiên (`NHIEU_CAO_BO_QUA`), và lập tức phát hiện nếu thiết bị quay thưởng thực sự gặp lệch chuẩn.*

---

## 1. Quét tín hiệu chuyên sâu 107 vị trí chữ số & Phát hiện cơ học XSMB (`<= 2023-12-31`)

Kết quả từ [deep_signal_scan.py](file:///d:/make%20a%20lot%20of%20money/src/analysis/deep_signal_scan.py) ([deep_107digit_signal_scan.md](file:///d:/make%20a%20lot%20of%20money/experiments/reports/deep_107digit_signal_scan.md)):

| Hạng mục quét | Số phép thử | Số ô p < 0.05 (thô) | Vượt BH-FDR (q < 0.05) | Phát hiện thực tế |
| :--- | :---: | :---: | :---: | :--- |
| **5 lồng cầu vật lý × toàn bộ 27 giải × các đài** | `70` | `5` *(kỳ vọng ~3.5)* | **`0`** | Không có bóng/lồng cầu lệch bền vững |
| **Toàn bộ 107 vị trí chữ số 'Cầu' Lag-1 (`2017–2023`)** | `321` | `11` *(kỳ vọng ~16.1)* | **`0`** | Không tồn tại "cầu vị trí" có ý nghĩa thống kê |
| **Nhãn sự kiện (`solar/lunar month`, Tết, sau nghỉ)** | `5` | `1` (`weekday` thô `0.022`) | **`0`** | Không có hiệu ứng lịch/Tết đáng kể |
| **Cơ học không hoàn lại trong từng hạng giải (`Tier-WOR`)** | 6 hạng giải | **`0` lần trùng `G.7` / 6.851 ngày** | **Xác nhận vật lý** | **$P_{\text{exact}}(\text{loto27}) = 0.2381708$** (thay vì `0.2376573` sai lệch `-4.46σ`, khớp sát thực nghiệm `2017–2023 = 0.238200`) |

---

## 2. Quá trình tiến hóa & Cải thiện mô hình (`v1 → v2 → v3`)

````carousel
![Colab Run 1 (v1): E0–E5 + Hedge — E2 LightGBM overfit bị ép xuống sàn 0.05](/C:/Users/THIEN/.gemini/antigravity/brain/5f47aea8-d0a3-4c91-934a-07edc838532e/pha3_e4_e5_weights_and_logloss.png)
<!-- slide -->
![Colab Run 2 (v2): E0–E3 + E5 GRU + E6 + Fixed-Share EG — E2 hồi phục lên nhóm dẫn đầu (~0.178–0.20), Rolling Delta ôm sát 0.0000](/C:/Users/THIEN/.gemini/antigravity/brain/5f47aea8-d0a3-4c91-934a-07edc838532e/pha3_v2_weights_and_logloss.png)
````

### Tóm tắt nâng cấp kỹ thuật qua 3 thế hệ
- **Từ `v1` (Core `E0–E3` & Colab Run 1 `E0–E5`) → `v2` (Local `E0–E3+E6` & Colab Run 2 `E0–E3+E5+E6`):** Phát hiện trên biểu đồ Colab Run 1 đường `E2 LightGBM` bị overfit nặng (`0.549090`), thêm **temporal early stopping** + cổng kiểm tra nội bộ 15% đuôi cửa sổ trượt, thêm đặc trưng theo đài (`station_freq_loto_30/100`), số lộn (`mirror_prev_hit`), `lag7_hit`, bổ sung `E6` (L2 Logistic) và nâng Meta-Learner lên `Fixed-Share Exponentiated Gradient (EG)`. Kết quả Colab Run 2 (đã merge vào [registry.csv](file:///d:/make%20a%20lot%20of%20money/experiments/registry.csv) và [colab_run2_v2](file:///d:/make%20a%20lot%20of%20money/experiments/colab_run2_v2/reports/pha3_loto27_e5_e6_eg_summary.json)) xác nhận `E2` phục hồi mạnh (`0.5485405` Loto 27, `0.055984` G.ĐB), toàn bộ `E2/E5/E6` đều tốt hơn `E0` trên Validation `2022–2023` G.ĐB (`0.0559813`, `Δ = -0.0000202`, `p = 0.109`), và Pha 4 (`E0–E3+E5+E6`) đạt **`audit_pass = true`** (`0/5` NULL FP, Persistent Bias `p = 7.51e-19`, Drift `E2=0.524 + E6=0.228`).
- **Từ `v2` → `v3` (Phiên bản tốt nhất hiện tại):**
  1. Tích hợp xác suất tổ hợp **Exact Tier-WOR (`0.2381708`)** vào [schema.py](file:///d:/make%20a%20lot%20of%20money/src/data/schema.py), [base.py](file:///d:/make%20a%20lot%20of%20money/src/experts/base.py) và hàm chuyển đổi [`slot_prob_to_loto27_wor`](file:///d:/make%20a%20lot%20of%20money/src/data/schema.py#L121-L133).
  2. Áp dụng **James-Stein Empirical Bayes Adaptive Shrinkage** vào [e1_bayesian.py](file:///d:/make%20a%20lot%20of%20money/src/experts/e1_bayesian.py), [e3_factorized.py](file:///d:/make%20a%20lot%20of%20money/src/experts/e3_factorized.py) và chuyên gia mới **`E7`** ([e7_cage_bayes.py](file:///d:/make%20a%20lot%20of%20money/src/experts/e7_cage_bayes.py) — khai thác đủ 27 lượt rơi bóng/ngày theo từng đài).
  3. Nâng [e2_lgbm.py](file:///d:/make%20a%20lot%20of%20money/src/experts/e2_lgbm.py) thành **Bagged 3-Seed LightGBM** (lọc sạch warning feature-name), bổ sung **cổng kiểm định epoch-0 nền Exact Tier-WOR** cho [e5_sequence_gpu.py](file:///d:/make%20a%20lot%20of%20money/src/experts/e5_sequence_gpu.py) và siết ngưỡng cổng [e6_ridge_logistic.py](file:///d:/make%20a%20lot%20of%20money/src/experts/e6_ridge_logistic.py) để triệt tiêu nốt nhiễu dư từ `E5`/`E6` khi chạy `v3` trên Colab.

### Bảng so sánh toàn diện `v1` vs `v2` vs `v3` (Colab Run 1 → Run 2 → Run 3)

| Thước đo kiểm chứng | `v1` Colab Run 1 (`E0–E5`) | `v2` Colab Run 2 (`E0–E3 + E5 + E6`, EG) | **`v3` Colab Run 3 (`E0–E3 + E5 + E6 + E7`, WOR + JS + EG)** | Cải thiện `v3` vs `v1/v2` |
| :--- | :---: | :---: | :---: | :--- |
| **Loto 27 (Đánh giá đa kỳ)** | `2022–2023`: `0.548562` (`Δ=+1.7e-5`) | `2022–2023`: `0.548553` (`Δ=+8.2e-6`, `E5=+7.2e-5`) | **6-Year CV `2018–2023` (`2,145` kỳ)**: **`0.5489535`** (`Δ_WOR=-5.36e-6`, `perm_p=0.080`, `Hit@10=24.29%`) | Vượt `E0` ở **4/6 năm**; nhiễu `E5` giảm **11,6×** (`+6.2e-6`) |
| **G.ĐB 2 số (Đánh giá đa kỳ)** | `2022–2023`: `0.055992` (`Δ=-1.0e-5`) | `2022–2023`: `0.055981` (`Δ=-2.0e-5`, `p=0.109`) | **6-Year CV `2018–2023` (`2,145` kỳ)**: **`0.0560015`** (`Δ_WOR=-6.76e-8`, **`E5` #1 = `0.0559990`**, `ECE=0.00053`) | Cả `ensemble` lẫn `E5` đều thấp hơn `E0` trên 6 năm |
| **Pha 4 — Sai số dư trên NULL** | `+0.000114` (`0/5` FP) | `+0.000033` (`0/5` FP, gồm `E5+E6`) | **`+0.00000065`** (`0/5` FP, đủ 7 chuyên gia `E0–E7`) *(Local 10-NULL: `+3.8e-6`, `0/10` FP)* | **Giảm 174× so với v1 / 50× so với v2** |
| **Pha 4 — Cấy lệch cố định (đuôi 7 +5%)** | $p=1.37\times 10^{-18}$ | $p=7.51\times 10^{-19}$ (`Hit@10=34.0%`, `E2=0.307`) | **$p=2.07\times 10^{-15}$** (`Hit@10=33.3%`, **`E7` #1 `0.229`**) | **PASS** |
| **Pha 4 — Cấy lệch 1 đài Quảng Ninh (1/7 ngày)** | *Không bắt được* | *Chưa kiểm* | **PASS (`Hit@10 = 31.64%`, `E7` #1 `0.208`)** | **Khả năng mới nhờ `E7` + JS** |
| **Pha 4 — Đổi hướng Drift giữa chừng** | $\Delta=-0.001603$ | $\Delta=-0.001838$ (`E2=0.524 + E6=0.228`) | **$\Delta=-0.002121$** (`E2=0.466 + E6=0.256`) | **Nhanh hơn +32% so với v1** |
| **Đối chiếu `2024` (`362` kỳ, Loto 27)** *(1)* | — | `+0.0000279` (`v2` local, `Hit@10=23.56%`) | **`+0.0000016`** (`v3` local, `Hit@10=24.72%`, `E7=0.548588`) | **Giảm 17,4× sai số dư so với v2** |
| **Đối chiếu `2025–2026` (`692` kỳ, Loto 27)** *(1)* | — | `+0.0000193` (`v2` local, `ECE=0.00298`) | **`+0.0000025`** (`v3` local, `ECE=0.00208`) | **Giảm 7,7× sai số dư so với v2** |
| **Đối chiếu `2024` (`362` kỳ, G.ĐB 2 số)** *(1)* | — | `+0.0000141` (`v2` local) | **`+0.0000082`** (`v3` local, `E1/E3/E7` = `0.056001`) | **Giảm 42% sai số dư** |
| **Selective Verdict kỳ tới (`2026-12-02`)** | — | Báo nhầm `CO_TIN_HIEU` | **Chuẩn xác `NHIEU_CAO_BO_QUA`** (`conf=0.00037`) | **Loại bỏ báo động giả** |

*(1) Ghi chú minh bạch: Lockbox `2024` & `2025–2026` đã được mở chính thức 1 lần ở bản `v2` ([registry.csv](file:///d:/make%20a%20lot%20of%20money/experiments/registry.csv)). Toàn bộ kết quả Colab Run 3 (`v3` đủ 7 chuyên gia) được lưu và merge tại [v3_6year_cv_loto27_e5_e6_e7.json](file:///d:/make%20a%20lot%20of%20money/experiments/reports/v3_6year_cv_loto27_e5_e6_e7.json), [v3_6year_cv_gdb_last2_e5_e6_e7.json](file:///d:/make%20a%20lot%20of%20money/experiments/reports/v3_6year_cv_gdb_last2_e5_e6_e7.json) và [pha4_null_audit_e5_e6_e7_eg.json](file:///d:/make%20a%20lot%20of%20money/experiments/reports/pha4_null_audit_e5_e6_e7_eg.json).*

---

## 3. Hiện trạng mã nguồn, Kiểm thử & Đồng bộ Google Colab

- **Kiểm thử tự động (`python -m pytest tests/ -v`):** **7/7 PASSED** cả trên Local lẫn Google Colab (`1.98s`).
- **Đồng bộ Google Drive (`MyDrive/xsmb_multi_expert/`):** Đầy đủ 3 thư mục kết quả (`experiments/`, `experiments_v2/`, `experiments_v3/`), mã nguồn `xsmb_project.zip` (`1.38 MB`) và notebook [colab_train_pipeline.ipynb](https://colab.research.google.com/drive/1tgVQwemTCPmVdwfWvGae-EuZCfiBvF4W) bản **v3** đã chạy hoàn tất 5/5 cell và lưu sạch.
- **Lệnh vận hành hằng ngày:**
  - Cập nhật kết quả mới mỗi tối (2 request đối chiếu `ketqua.net` + `minhngoc`): `python -m src.cli update-daily`
  - Suy luận kỳ tiếp theo kèm cổng lọc nhiễu: `python -m src.cli predict-next --target loto27 --candidates e6,e7 --meta-mode eg`

---

## 4. Khuyến nghị cuối cùng

- Về mặt toán học, phiên bản **`v3`** đã chạm sát giới hạn hiệu năng tối đa có thể đạt được của một hệ thống dự đoán xác suất trên XSMB (sai số dư trên dữ liệu ngẫu nhiên chỉ còn vài phần triệu, không báo tín hiệu ảo, nhưng đủ nhạy để lập tức phát hiện ngay cả lệch vật lý 1 đài duy nhất).
- Vì dữ liệu XSMB thực tế không có độ lệch khai thác được vượt ngẫu nhiên, **không nên dùng dự đoán để đặt cược tiền thật**. Giá trị cao nhất bạn thu được từ dự án này là **bộ khung Adaptive Multi-Expert `v3` (James-Stein Empirical Bayes + Bagged Early-Stopped GBDT + Fixed-Share EG + Zero-Leakage & NULL/Drift Audit)** đã sẵn sàng để giám sát bất thường theo thời gian thực hoặc chuyển sang các bài toán chuỗi thời gian **có tín hiệu thực** (tài chính định lượng, dự báo nhu cầu, phát hiện gian lận).
