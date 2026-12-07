# daudau

Kiến trúc **AI Neuro-Symbolic tự thiết kế từ đầu** (khởi tạo trắng tinh, không dùng trọng số có sẵn, không pretrain đọc corpus thụ động), ưu tiên **VRAM thấp** (`<= 2–4 GB` khi suy luận) và chạy ổn định trên **Windows**.

Trọng tâm giai đoạn hiện tại là xây và kiểm chứng **lõi tư duy + giao tiếp song ngữ Anh–Việt đối xứng** (học tổ hợp theo kiểu trẻ nhỏ từ kho từ vựng nhỏ, công thức ngữ pháp, thế giới mô phỏng mini và dạy tương tác theo chu trình **Wake–Sleep**), tách cứng giao diện `Environment ↔ Brain` để cắm sandbox lập trình (coding agent) ở giai đoạn sau mà không phải đập lõi viết lại.

## Tài liệu thiết kế

- [docs/PLAN.md](docs/PLAN.md) — Bản thiết kế kiến trúc sâu (13 quyết định đã chốt, toán học `Gated Delta-Rule O(1)` + `Adaptive Recurrent Depth`, schema SQLite 4 tầng, giáo trình 5 cấp, baseline `B0/B1/B2/M1`, lộ trình `M0–M4`).
- [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) — Đặc tả tổng quan dài hạn, thông số máy đo thực tế và giới hạn tính toán.

## Cài đặt nhanh (Windows — lệnh 1 dòng)

Yêu cầu: driver NVIDIA mới (cho CUDA), `Python 3.12` hoặc `3.13`, và `uv`. Không copy `.venv/` giữa các máy.

- **Máy SSD rộng (ví dụ máy nhà RTX 3050 6 GB, tự lưu cache trong `.cache/` của repo):**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\setup_env.ps1"
```

- **Máy ổ `C:\` hẹp (chỉ định cache trên ổ khác, ví dụ `D:\ai_cache`):**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\setup_env.ps1" -CacheRoot "D:\ai_cache"
```

- **Chế độ CPU-only (test nhanh không cần GPU):**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\setup_env.ps1" -CudaIndex cpu
```

- **Chạy kiểm tra môi trường & test:**

```powershell
.\.venv\Scripts\python.exe .\scripts\check_env.py; .\.venv\Scripts\python.exe -m pytest -v
```

## Cấu hình đa máy & đa tham số

- **`configs/paths.yaml`**: đường dẫn tương đối mặc định (chạy được trên mọi máy). Để tùy biến riêng theo máy mà không làm bẩn Git, copy `configs/paths.local.example.yaml` → `configs/paths.local.yaml` (đã nằm trong `.gitignore`).
- **`configs/model_v1.yaml`**:
  - **Hardware profiles (`auto` tự chọn theo VRAM GPU):** `cpu-debug`, `low-vram-4gb`, `rtx3050-6gb`, `rtx3060-12gb`, `cloud-24gb`.
  - **Model presets *(tham số `[ƯỚC TÍNH]` lý thuyết)*:** `v1-nano` (`~1.0M`), `v1-tiny` (`~2.8M`), `v1-base` (`~7.2M`), `v1-small` (`~14.8M`), `v1-medium` (`~36M`).
  - **Ablation variants:** `B0` (Fixed-Depth), `B1` (Fixed-Depth + `O(1)` Delta), `B2` (Recurrent Depth), `M1` (Full: Recurrent Depth + `O(1)` Delta + Verifier).
  - **Sleep schedules:** `quick` (`50` bước), `standard` (`250` bước), `deep` (`1000` bước).
  - Có thể tạo `configs/model.local.yaml` (git-ignored) để ghi đè preset/profile riêng từng máy.

## Lưu ý khi mang dữ liệu đã dạy sang máy khác

1. Đồng bộ code qua Git (`git pull`).
2. Copy riêng `data/memory.db` (đóng sạch app / checkpoint WAL trước để không sót `-wal`/`-shm`) và `checkpoints/`.
3. Tạo lại `.venv` sạch bằng `scripts/setup_env.ps1` trên máy đích.

## Trạng thái

- **Mốc M0 (Hoàn tất):** Cấu trúc dự án, cấu hình đa máy/đa tham số, script setup `uv` + PyTorch CUDA, test kiểm chứng môi trường.
- **Mốc M1 (Tiếp theo):** Schema SQLite 4 tầng, hạt giống `~150–300` khái niệm Anh–Việt, `SemanticFrame` và tầng bề mặt EN–VI.
