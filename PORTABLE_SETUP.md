# Chạy AI Service trên macOS và Windows NVIDIA

Dùng Python 3.11 64-bit cho bộ dependencies hiện tại. Mỗi máy tự tạo môi trường.
Mac hỗ trợ CPU/MPS; Windows NVIDIA hỗ trợ CPU/CUDA.

## Cài môi trường

Trong repo AI, chọn một lệnh phù hợp:

| Máy | Lệnh |
|---|---|
| Mac dùng CPU | `python3.11 scripts/setup.py --device cpu` |
| Mac dùng MPS | `python3.11 scripts/setup.py --device mps` |
| Windows RTX 4050 | `py -3.11 scripts/setup.py --device cuda` |
| Windows dùng CPU | `py -3.11 scripts/setup.py --device cpu` |

Script tạo `.venv-portable`, cài torch 2.5.1 / torchvision 0.20.1 và các extras real, person, edge.
CUDA dùng wheel cu124 và cần driver NVIDIA tương thích. Xem bảng tương thích chính thức nếu driver quá cũ.
Không cần cài CUDA Toolkit để chỉ chạy wheel PyTorch có sẵn.
Chạy `nvidia-smi` trước trên Windows để xác nhận driver nhận GPU.
Không tự nâng torch/transformers khi chưa kiểm thử lại pipeline.

## Cấu hình

Sao chép `.env.example` thành `.env` nếu chưa có. Khởi đầu với `INFERENCE_PROVIDER=mock`
để service khởi động trước khi chọn model thật qua Backend. Model trong catalog được nạp theo phiên yêu cầu.
Đặt `SCRATCH110K_DEVICE=cuda`, `CAUSAL_EDGE_DEVICE=cuda` trên Windows NVIDIA.
Mac dùng `SCRATCH110K_DEVICE=cpu` theo lựa chọn hiện tại và `CAUSAL_EDGE_DEVICE=mps` nếu phù hợp.
CPU là lựa chọn kiểm tra khi GPU không khả dụng. Nếu chỉ định cuda/mps mà không có thiết bị, hệ thống báo lỗi.

RTX 4050 Laptop có khoảng 6 GB VRAM riêng. Bắt đầu Edge với `CAUSAL_EDGE_MAX_TRACKS=2`,
chạy một phiên và theo dõi bộ nhớ rồi mới tăng số người. Chưa có benchmark Windows cho bộ pipeline này.
Full075 cần kiểm tra bộ nhớ riêng, chưa có cam kết vừa 6 GB VRAM.

## Model assets

Git chứa source và metadata. Checkpoint lớn cần lấy từ chủ dự án theo
`MODEL_ASSETS.json` và giữ đúng cấu trúc thư mục.

- Scratch110k cần `models/scratch110k/cap_110k_best.pt` và `vocab_40k.json`.
- Edge cần các checkpoint trong `vendor/causal_edge_live_caption/output`.
  Có downloader của repo gốc: từ thư mục vendor/causal_edge_live_caption,
  chạy Python của môi trường AI với `-m scripts.download_weights --preset live`.
  Đường dẫn Python phải là đường dẫn tuyệt đối hoặc đúng đường dẫn tương đối tới .venv-portable.
  Chủ dự án cũng có thể cung cấp các file này trực tiếp.
- Full075 cần toàn bộ bundle `PBL6_Full075_Test_077/model075` gồm trọng số,
  tokenizer/config và manifest. Manifest checksum chỉ kiểm tra các tệp được liệt kê,
  không thay thế toàn bộ bundle.
- Edge có thể tải backbone Hugging Face khi nạp lần đầu. Cần Internet lần đầu,
  đủ dung lượng cache và quyền tải các model nguồn nếu nhà cung cấp yêu cầu.
- Person boxes cho pipeline Full/Scratch là tùy chọn riêng qua `PERSON_DETECTOR_PATH`;
  nếu dùng, cần gửi kèm model ONNX. Edge có detector trong pipeline riêng.

Kiểm tra assets mà không nạp model:
`.venv-portable/bin/python scripts/verify_model_assets.py scratch110k` hoặc `causal_edge_live`.
Trên Windows thay `.venv-portable/bin/python` bằng `.venv-portable\Scripts\python.exe`.
Dùng `all` chỉ khi đã cung cấp đủ cả ba model.
Nếu bản clone Windows sẵn có sau khi pull vẫn báo `MISMATCH` cho các file `.json`,
hãy xóa các file JSON đó rồi chạy `git checkout -- <đường dẫn file>` một lần để khôi phục đúng định dạng dòng LF.

## Chạy

| Việc | macOS | Windows PowerShell |
|---|---|---|
| Kiểm tra | `.venv-portable/bin/python scripts/local.py check` | `.venv-portable\Scripts\python.exe scripts/local.py check` |
| Chạy | `.venv-portable/bin/python scripts/local.py run` | `.venv-portable\Scripts\python.exe scripts/local.py run` |

Service nghe `127.0.0.1:8001`. Giữ Terminal để xem log, Ctrl+C để dừng.
Backend gọi nội bộ, domain public trỏ tới Backend. Chạy một worker AI để giữ model và phiên trong cùng tiến trình.
Dừng service chạy nền trước khi chạy foreground trên cùng cổng.
Kiểm tra `http://127.0.0.1:8001/healthz` chỉ xác nhận service sống;
chọn model và gửi video thật mới xác nhận suy luận hoạt động.

Các lệnh Python dùng được trên Windows và macOS. Bản cập nhật được kiểm thử trên Mac;
cần chạy thử CUDA và video thật trên máy Windows đích để xác nhận đầy đủ.
