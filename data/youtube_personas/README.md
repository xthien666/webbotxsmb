# Kho Dữ Liệu 7 Kênh Soi Cầu XSMB (YouTube Personas — Thuần Transcript Tiếng Việt)

Thư mục này chứa tập mẫu chuẩn hóa JSONL (dùng cho **Few-Shot RAG** với Gemini ở phiên live và sẵn sàng cho Fine-tuning/SFT) của 7 kênh soi cầu XSMB không cần OCR:

1. `hoang_minh_bac` — **HOÀNG MINH BẮC** (`@HoangMinhBackenhmoi`): Ma trận Chạm–Tổng / Đầu–Đuôi / Thứ trong tuần, bộ Đề 8 số bóng dương ±5, 3 cặp song thủ nghiêng con kết, Lô khung 3 ngày vốn `1:3:6`, hạ tỷ trọng cuối tuần.
2. `nhat_quang` — **NHẬT QUANG XSMB** (`@nhatquangxsmb6789`): 4 hạng mục gọn (`lê đôi`, `lê đơn`, `lê kết`, `quả đào` bộ bóng dương/kép), chia đều vốn *"không bỏ hết trứng vào một giỏ"*.
3. `sc_huynh_duc` — **SC HUỲNH ĐỨC NAM** (`@SCHUYNHDUC1`): Cầu Đề 3T liền kề trái→phải phễu 4 tầng (`8→4→2→1`), bọc lót Đề khung 3 ngày & Lô khung 3 ngày, né cụm số xấu (`49-53 / 13-31 / 29-92`), Xiên mũi tên chéo.
4. `sc_duy_bao` — **SC DUY BẢO** (`@DuyBao2905`): Lô khung + Lô kết kèm tần suất 30 ngày + Xiên 2 + Đề bệt chạm đầu tuần + Cầu Đề 2 cành (hàng trăm × hàng đơn vị).
5. `sc_manh_quan` — **SC MẠNH QUÂN** (`@SCMANHQUAN`): 2 con lô chính + 2 con phụ (lộn đảo) + 1 cặp lô rơi + Đề tịnh tiến chạm bóng dương & cảnh báo kép.
6. `thuyen_truong_68` — **THUYỀN TRƯỞNG SỐ 68** (`@THUYENTRUONGSO686SC`): Chuyên 3 mũi lô — Lô rơi (ưu tiên từ số nổ >=2–3 nháy kỳ trước), Lô Bạc Nhớ (chính/lót), Lô cặp bổ sung.
7. `kinh_nghiem_soi_cau` — **Kinh Nghiệm Soi Cầu** (`@kinhnghiệmsoicầu-p7u`): Cầu ghép vị trí giải cụ thể ăn thông 3–4 ngày + tần suất 30 ngày + Lô khung 2 ngày.

## Các tệp dữ liệu
- `hoang_minh_bac_xsmb_training.jsonl`: 14 bản ghi gốc đã xác minh thủ công từ kênh Hoàng Minh Bắc (`2026-11-28` → `2026-12-07`).
- `xsmb_7channels_clean_seed.jsonl`: Bản seed ưu tiên cao nhất (không bị ghi đè khi crawl tự động).
- `xsmb_7channels_full_clean.jsonl`: Kho hợp nhất đầy đủ cả 7 kênh (dùng trực tiếp cho module Few-Shot RAG `src/arena/youtube_rag.py`).
- `xsmb_7channels_sft_only.jsonl`: Kho thuần trường `messages` (chuẩn SFT / Fine-tuning).

## Cách cập nhật / mở rộng dữ liệu 3 tháng thật từ YouTube
Chạy lệnh qua CLI dự án (hỗ trợ chạy cộng dồn không mất dữ liệu cũ):
```bash
python -m src.cli youtube-crawl --months 3 --max-videos 120
```
Hoặc chạy trực tiếp từng script trong `scripts/youtube/`:
```bash
python scripts/youtube/crawl_and_clean_7channels.py --months 3 --max-videos 120
python scripts/youtube/build_schuynhduc_dataset.py --months 3
python scripts/youtube/build_nhatquang_3m_dataset.py --months 3
```
