# webbotxsmb — XSMB AI Randomness Arena (`v5.2`) & Adaptive Multi-Expert System (`v3/v4`)

Hệ thống thu thập, đối chiếu đa nguồn dữ liệu XSMB (`2005-01-01` → `2026-12-01`, `7,905` kỳ) và dự đoán xác suất thích ứng thời gian thực với đầy đủ kiểm định chống rò rỉ dữ liệu, NULL/Bias/Drift audit và đồng bộ Google Colab/Drive.

## Nâng cấp cốt lõi ở phiên bản `v3`
- **Cơ học tổ hợp XSMB chính xác (`Exact Tier-WOR`, [schema.py](src/data/schema.py)):** Phát hiện từ `6,851` kỳ lịch sử rằng `G.7` (4 giải 2 chữ số) và `G.6..G.2` có **0 lần trùng nội hạng giải**, cho xác suất nền chính xác $P_{\text{exact}} = 0.2381708$ (sửa độ lệch $-4.46\sigma$ của công thức độc lập thô $1-0.99^{27}=0.2376573$).
- **Co rút James-Stein Empirical Bayes ([e1_bayesian.py](src/experts/e1_bayesian.py), [e3_factorized.py](src/experts/e3_factorized.py), [e7_cage_bayes.py](src/experts/e7_cage_bayes.py)):** Tự động co về nền khi phương sai bằng nhiễu nhị thức (giảm **30x** nhiễu NULL so với v1, chỉ còn `+0.0000038`), đồng thời bắt nhạy ngay cả lệch vật lý 1 đài duy nhất (`quang_ninh`, 1/7 ngày).
- **Chuyên gia Lồng cầu toàn phần `E7` ([e7_cage_bayes.py](src/experts/e7_cage_bayes.py)):** Theo dõi đủ 27 lượt rơi bóng/ngày ở lồng hàng chục & hàng đơn vị theo từng đài quay.
- **Bagged 3-Seed Temporal Early-Stopped LightGBM (`E2`, [e2_lgbm.py](src/experts/e2_lgbm.py)) + L2 Logistic (`E6`, [e6_ridge_logistic.py](src/experts/e6_ridge_logistic.py)) + PyTorch 1D-CNN+GRU (`E5`, [e5_sequence_gpu.py](src/experts/e5_sequence_gpu.py)) + Fixed-Share EG ([fixed_share.py](src/meta/fixed_share.py))**.

## Lệnh chạy chuẩn

```bash
# Pha 0: Tải đa nguồn & QA
python -m src.cli pha0 --sources github,ketqua,minhngoc,rongbachkim

# Cập nhật tăng dần kỳ mới nhất hằng ngày (2 request ketqua.net + minhngoc)
python -m src.cli update-daily

# Pha 1 + Quét sâu 107 vị trí chữ số & 5 lồng cầu (<= 2023-12-31)
python -m src.cli pha1
python -m src.analysis.deep_signal_scan

# Kiểm chứng mở rộng 6 năm liên tiếp (2018-2023)
python -m src.evaluation.multiyear_cv --target loto27 --candidates e6,e7 --history-start 2005-01-01
python -m src.evaluation.multiyear_cv --target gdb_last2 --candidates e6,e7 --history-start 2005-01-01

# Pha 4 Audit mở rộng (10 NULL + Lệch cố định + Lệch 1 đài Quảng Ninh + Đổi hướng Drift)
python -m src.cli pha4 --null-runs 10 --n-days 1200 --candidates e6,e7 --meta-mode eg

# Dự đoán kỳ kế tiếp (kèm đồng hồ w0 và cổng Selective Prediction)
python -m src.cli predict-next --target loto27 --candidates e6,e7 --meta-mode eg
python -m src.cli predict-next --target gdb_last2 --candidates e6,e7 --meta-mode eg

# Chạy toàn bộ unit tests (schema, zero-leakage, WOR physics, James-Stein, EG, Arena v5.1)
python -m pytest tests/ -v
```

## XSMB AI Randomness Arena (`v5.1` — Web & Agent Chatbot)

Giao diện xem kết quả XSMB tối giản tích hợp đấu trường **11 AI Bot** mô phỏng bằng đơn vị ảo `cb` (vốn khởi điểm `10.000.000 cb`), khóa mật mã `SHA-256`, **Agent Chatbot** (`gemini-3-flash-preview` / `gemini-3.1-flash-lite`) tra cứu số & đối chiếu bot trùng, và phòng **Backtest 21 năm** dùng Safe JSON Rule DSL.

```bash
# 1. Tạo file .env từ mẫu và cấu hình GEMINI_API_KEY (không commit .env)
copy .env.example .env

# 2. Khởi tạo cơ sở dữ liệu Arena từ 365 kỳ XSMB gần nhất + bình luận Gemini
python -m src.cli arena-seed --days 365 --llm-commentary

# 3. Khóa dự đoán 11 AI Bot trước giờ quay (17:00) kèm sự kiện thực tế + SHA-256
python -m src.cli arena-commit

# 4. Sau 18:35: cập nhật kết quả mới và mở khóa chấm điểm SHA-256
python -m src.cli update-daily
python -m src.cli arena-settle

# 5. Build giao diện React tối giản (lần đầu hoặc khi sửa frontend)
cd web && npm install && npm run build && cd ..

# 6. Khởi chạy Web + API tại http://127.0.0.1:8000
python -m src.cli arena-serve --host 127.0.0.1 --port 8000
```
