# bin

**`bin`** là kiến trúc và model **AI Neuro-Symbolic tự thiết kế từ đầu** (khởi tạo trắng tinh, không dùng trọng số có sẵn, không pretrain đọc corpus thụ động), ưu tiên **VRAM thấp** (`<= 2–4 GB` khi suy luận) và chạy ổn định trên **Windows**.

Trọng tâm giai đoạn hiện tại là xây và kiểm chứng **lõi tư duy + giao tiếp song ngữ Anh–Việt đối xứng** (học tổ hợp kiểu trẻ nhỏ từ kho từ vựng nhỏ, công thức ngữ pháp, thế giới mô phỏng mini và dạy tương tác theo chu trình **Wake–Sleep**), tách cứng giao diện `Environment ↔ Brain` để cắm sandbox lập trình (coding agent) ở giai đoạn sau mà không phải đập lõi viết lại.

## Tài liệu thiết kế

- [docs/PLAN.md](docs/PLAN.md) — Bản kế hoạch & kiến trúc triển khai `bin` (13 quyết định + nâng cấp P0, `BinGraph`, Soft Lattice + `Slot Attention`, retrieval 2 tầng PPR + `ActiveRetrievalHead`, Delta-Rule `β ∈ (0, 2)`, lộ trình `M0–M4` & `G0–G4`, gắn link trực tiếp tới từng công thức).
- [docs/AI_RESEARCH_FOUNDATIONS.md](docs/AI_RESEARCH_FOUNDATIONS.md) — Cơ sở nghiên cứu đầy đủ (7 kỷ nguyên AI, 10 lớp kỹ thuật, giải pháp 5 rủi ro, 40 khối công thức toán–ma trận–tensor, thẩm định độ khả thi, **26 công trình công khai đã xác minh arXiv ID**).
- [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) — Đặc tả tổng quan dài hạn, thông số `[ĐÃ ĐO]` và benchmark thực tế của máy `NHATHAO`.

## Máy chạy & train chính hiện tại (`NHATHAO`)

Dự án được đồng bộ để **train và chạy trực tiếp trên 1 máy chính** (vẫn giữ sẵn profile scale-up nếu về sau thiếu VRAM):

- **GPU:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6144 MiB` VRAM, `75W`, `sm_86`, driver `560.94` / CUDA `12.6`, đo thực tế **`18.80 TFLOPS` BF16**)
- **CPU / RAM / SSD:** `i5-13420H` (`8C/12T`), `16 GB DDR5-5600`, `1 TB NVMe SSD` (`C:` + `D:`)
- **Stack trong `.venv`:** `Python 3.13.18` (quản lý bởi `uv 0.13.13`), `torch==2.14.1+cu126`, `numpy`, `pyyaml`, `pytest`, `rich`, `ruff`, package editable **`bin==0.1.0`** (snapshot phiên bản tại `requirements.lock`)
- **Cấu hình mặc định trên máy này:** profile `rtx3050-6gb`, preset **`bin-base`**, variant **`M1`**, AMP (`param=float32`, `compute=bfloat16`, `state=float32`), `fused AdamW`, `batch=64×1`, `num_workers=0`, `max_surface_len=128`, `R=8/12`, cache cục bộ trong `.cache/` (không có `huggingface/` vì `bin` hoàn toàn *blank slate*)

## Cài đặt nhanh (Windows — lệnh 1 dòng)

Yêu cầu: driver NVIDIA (script tự lọc wheel CUDA theo `nvidia-smi` theo thứ tự mới → cũ), `uv` (tự tải Python theo `requires-python` trong `pyproject.toml`). Không copy `.venv/` giữa các máy.

- **Cài chuẩn (cài dependencies trực tiếp từ `pyproject.toml`, lưu cache trong `.cache/`):**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\setup_env.ps1"
```

- **Chế độ CPU-only (test nhanh không cần GPU):**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\setup_env.ps1" -CudaIndex cpu
```

- **Kiểm tra môi trường, unit test & lint:**

```powershell
.\.venv\Scripts\python.exe .\scripts\check_env.py; .\.venv\Scripts\python.exe -m pytest -v; .\.venv\Scripts\ruff.exe check .
```

## Cấu trúc cấu hình & thử nghiệm

- **`configs/paths.yaml`** *(override cục bộ: `configs/paths.local.yaml`, git-ignored)*: nguồn sự thật duy nhất cho `.venv`, `.cache/{uv,uv_python,uv_tools,pip,torch,tmp}`, **`data/{base_knowledge.db, user_memory.db}`** (tách tri thức nền vs ký ức riêng tư), `runs/`, `checkpoints/`, **`exports/`** (`.binpkg`), `logs/` — dùng chung bởi `src/config.py` và `scripts/setup_env.ps1`.
- **`configs/model.yaml`** *(override cục bộ: `configs/model.local.yaml`, git-ignored)* — nạp qua `src/config.py` có **typed dataclass + kiểm tra schema chặt** (báo lỗi ngay khi sai tên key) và **`resolve_effective_config()`** (không trùng key):
  - **Hardware profiles (`auto` đọc `min_vram_gb` từ YAML):** `cpu-debug`, **`rtx3050-6gb` (chính)**, `gpu-12gb`, `gpu-24gb`.
  - **Model presets *(tham số `[TÍNH TOÁN GIẢI TÍCH]` bản đầy đủ, warp-aligned `d_head ∈ {32, 64}`, `reasoning_dropout = 0.0`)*:** `bin-nano` (`~1.69M`), `bin-tiny` (`~4.72M`), **`bin-base` (`~8.37M`, lõi rút gọn `~6.95M`, chính)**, `bin-small` (`~18.47M`), `bin-medium` (`~40.22M`).
  - **Ablation variants:** `B0` (Fixed-Depth), `B1` (Fixed-Depth + `O(1)` Delta), `B2` (Recurrent Depth), **`M1` (Full `bin`)**.
  - **Tinh chỉnh riêng cho `bin` (đã khóa P0 trong `configs/model.yaml`):** RoPE chỉ dùng cho text 1D bề mặt (lõi `BinGraph` `positional=none`), Delta-Rule đối xứng **trị riêng âm `β ∈ (0, 2)`**, retrieval 2 tầng (**Hybrid Vector `embed BLOB` `0.4` + PPR `0.6` + `ActiveRetrievalHead`**, chuyển ANN khi `> 100K` facts), **Dual-State `(Z, Y)` + `Slot Attention` + TBPTT + Depth Sampling**, **EMA `0.999`**, **DER++**, **Continual Backprop / Shrink & Perturb**, **`Dr. GRPO`**, **`SimPO`**, **Conformal `α=0.05`**, lịch **`wsd`** + `betas=[0.9, 0.98]`, `loss_stages` 4 pha.
- **`src/experiment.py`, `runs/` & `.binpkg`:** Mỗi lần train tạo `runs/<timestamp>_<preset>_<variant>[_<tag>]/` gồm `config_resolved.yaml`, `git_rev.txt`, `metrics.jsonl`, `best.pt`, `last.pt` (ghi atomic); khi phát hành đóng gói thành 1 file portable **`exports/<name>.binpkg`** (`weights.safetensors + base_knowledge.db + manifest.json`, không rò rỉ `user_memory.db`).

## Trạng thái

- **Mốc M0 (`[ĐÃ XONG]`):** Khung `bin`, `src/utils.py`, config typed/validated chặt (`configs/model.yaml`, `configs/paths.yaml`, `src/config.py`), `src/experiment.py` (atomic `flush+fsync` + race-free `runs/`), script setup auto-detect CUDA (`cu126`), `requirements.lock` (UTF-8 no-BOM), `check_env.py`.
- **Mốc M1 (`[ĐÃ XONG]`):** Kho dual-SQLite WAL 4 tầng (`src/memory/`, `base_knowledge.db` + `user_memory.db` + read-only packs, `embed BLOB` `fp16`, cosine + sparse PPR `hybrid_retrieve()`, reentrant `transaction()`, `knowledge_epoch`, Sleep replay helpers), hạt giống EN–VI (`data/seed/*.json`: `219` khái niệm, `297` EN / `335` VI lexemes, `40` EN / `39` VI constructions, `20` wrappers, `36` collocations), `BinGraph` (`EdgeType` `N_E = 62` gồm `LOCKED_BY`) ↔ `SemanticFrame` lossless, và Soft Lexicon Lattice + `SurfaceRealizer` EN–VI (`src/representation/`).
- **Mốc M2 (`[ĐÃ XONG]`):** Hợp đồng `Environment ↔ Brain` bất biến (`src/env/interface.py`, dùng chung `Domain.NL` & `Domain.CODE`), `MiniWorld` xác định theo seed (`src/env/world/` + `src/env/mini_world.py`: 8 hành động lõi + `lock`/`unlock`, `2–4` hop `HopChain`, `1,000+` distractor facts, `UNKNOWN`), và bộ sinh giáo trình song ngữ Cấp 0–3 (`src/env/curriculum/` + `src/env/curriculum_gen.py`: OOD split `0%` rò rỉ, MLC dynamic episodes, `20–30%` biến thể tự nhiên 5 loại, calibration split độc lập `15–20%` `UNKNOWN`).
- **Mốc M3 (Tiếp theo):** Lõi nơ-ron `bin` (`M1`), baselines `B0/B1/B2` (`src/core/`), và bộ máy `Wake–Sleep` (`src/learning/`).
