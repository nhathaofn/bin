# PROJECT_SPEC — `bin`: Kiến Trúc & Model AI Agent Tự Thiết Kế Từ Đầu (Low-VRAM, Windows)

- **Ngày tạo / cập nhật:** 2026-12-07
- **Tên dự án & model:** **`bin`** (package `bin==0.1.0`)
- **Thư mục dự án:** `D:\nhathao\Projects\bin` (máy chính: `NHATHAO`)
- **Trạng thái tổng thể:** Đã chốt thiết kế **Chặng 0** và **hoàn thành Mốc M0 + M1 + M2**, đồng bộ hoàn toàn để **train + chạy cục bộ trên máy `NHATHAO`** (`.venv` Python `3.13.18` + `torch==2.14.1+cu126`, đã kiểm chứng AMP FP32/BF16, `fused AdamW`, SDPA trên **RTX 3050 6 GB Laptop GPU**). Nếu về sau thiếu VRAM sẽ tính phương án scale sau. Sẵn sàng sang **Mốc M3** trong `docs/PLAN.md`.
- **Quy ước độ tin cậy trong tài liệu:**
  - `[ĐÃ ĐO]`: Đọc trực tiếp từ máy trong phiên ngày `2026-12-07`.
  - `[CHƯA ĐO]`: Bị chặn quyền hoặc chưa kiểm tra trực tiếp trên máy.
  - `[THAM CHIẾU]`: Thông số phần cứng chính thức / kiến trúc tra cứu từ nguồn công khai.
  - `[ƯỚC TÍNH]`: Tính toán số học lý thuyết, chưa benchmark trên code thật.
  - `[ĐÃ CHỐT]` / `[CHƯA CHỐT]`: Quyết định thiết kế từ chủ dự án.

---

## 1. Mục tiêu dài hạn & Nguyên tắc cốt lõi `[ĐÃ CHỐT]`

1. **Đích đến cuối cùng:** Xây dựng một **AI Agent chuyên lập trình (thuần code)** có khả năng:
   - Hiểu yêu cầu người dùng, tư duy logic, xử lý tình huống, tự kiểm chứng và tích lũy kỹ năng/kinh nghiệm riêng.
   - Hoạt động tốt trên **GPU có VRAM ít** (ưu tiên tiết kiệm cả trọng số lẫn bộ nhớ ngữ cảnh).
   - Chạy **ổn định trên Windows**.
2. **Làm từ đầu với kiến trúc mới:**
   - **Không dùng** bất kỳ model/trọng số có sẵn hay sao chép nguyên xi kiến trúc LLM cũ.
   - Khởi tạo từ trạng thái **trắng tinh (blank slate)** — trọng số ngẫu nhiên, bộ nhớ và thư viện kỹ năng ban đầu rỗng.
3. **Không đi theo kiểu pretrain đọc dữ liệu thụ động truyền thống:**
   - **Không** bắt đầu bằng bước nhét hàng trăm tỉ token văn bản vào đọc thụ động.
   - Ưu tiên cơ chế học qua **tương tác, luật/cấu trúc, phản hồi thực thi (sandbox/thử-sai), dạy trực tiếp và tích lũy bộ nhớ/kỹ năng**.
4. **Thứ tự phát triển phân tầng (không nhồi coding ngay từ ngày đầu):**
   - **Trước hết:** Xây dựng **cấu trúc lõi, cơ chế bộ nhớ, cơ chế tư duy và thuật toán học**; làm cho model hiểu đầu vào, biết suy luận và chứng minh được khả năng tự học.
   - **Sau đó:** Tách bạch **"não tư duy"** khỏi **"kho kiến thức ngôn ngữ & kỹ năng"** — mới nạp dần ngôn ngữ lập trình, công cụ (compiler/LSP/AST/shell) và biến thành coding agent.

### Nguyên tắc tách lớp bắt buộc (`Brain` vs `Environment`)
Tách cứng lõi trí tuệ khỏi môi trường bên ngoài qua một giao diện thống nhất:

```text
Environment / Teacher
    │  observe (dữ liệu đầu vào / trạng thái)
    ▼
Brain (Representation → Reasoning Core ↔ Memory → Learner)
    │  act (phản hồi / hành động / tool call)
    ▼
Environment / Teacher
    │  feedback (kết quả thực thi / thưởng-phạt / sửa sai)
    └─────────────────────────────────────────────────► Learner & Memory
```

Nhờ tách cứng giao diện này, giai đoạn đầu có thể kiểm chứng lõi não trên **môi trường đơn giản** (logic mini, quy tắc, tương tác dạy trực tiếp), sau đó cắm **môi trường lập trình** (compiler, editor, unit test, Windows shell) mà không phải đập đi viết lại lõi.

---

## 2. Cấu hình máy & Toolchain hiện tại (`NHATHAO`)

### 2.1. Thông số phần cứng & hệ điều hành `[ĐÃ ĐO]`

| Thành phần | Giá trị đo thực tế (2026-12-07) | Ghi chú ảnh hưởng tới dự án |
| :--- | :--- | :--- |
| **OS** | Windows 11 Home `26H2` (`Win32NT 10.0.26300.0`, `CurrentBuild: 26300`, `UBR: 9974`, `EditionID: Core`) | Registry hiển thị `ProductName: Windows 10 Home` theo chuẩn tương thích cũ của Windows 11. |
| **CPU** | `13th Gen Intel(R) Core(TM) i5-13420H` (`8` nhân vật lý, `12` luồng logic, `Family 6 Model 186 Stepping 2`, `~MHz: 2611`) | Dư sức cho dataloader, Mini-World và SQLite cục bộ. |
| **GPU** | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6144 MiB` VRAM, `WDDM`, TDP cap `75W`) | Lúc idle: trống `6002 MiB` (`0 MiB` app dùng), `42–43C`, `~3–3.7W`. Profile mặc định giới hạn mục tiêu `target_vram_gb = 5.0` để chừa đệm cho WDDM. |
| **Driver / CUDA / Arch** | Driver `560.94`, CUDA tối đa **`12.6`**, Compute Capability `8.6` (Ampere) | Hỗ trợ native **BF16 / TF32** và SDPA (`flash_sdp`, `mem_efficient_sdp`). **Không có FP8 Tensor Core** (cần `sm_89+`). Dùng wheel `cu126`. |
| **PCIe** | **Gen 4**, hiện tại `x8` (tối đa `x16`) | Băng thông GPU ↔ RAM cao hơn PCIe 3.0; vẫn nên tránh offload liên tục khi train. |
| **RAM** | `16 GB` DDR5-`5600` (`17179869184` bytes, 1 thanh); OS khả dụng `15.73 GB` (`5.62 GB` trống lúc đo) | Đặt `DataLoader num_workers = 0` trong profile `rtx3050-6gb` để tránh spawn process nhân đôi commit DLL PyTorch trên Windows. |
| **Pagefile (Commit)** | Commit tổng `18.35 GB`, trống `4.78 GB` lúc đo → Pagefile hiện khoảng **`~2.62 GB`** (`C:\pagefile.sys`, auto) | Đủ cho `bin-nano`/`bin-tiny`/`bin-base`; nên tăng lên `24–32 GB` nếu sau này train preset lớn (`bin-small`/`bin-medium`). |
| **Ổ cứng vật lý** | `SKHynix_HFS001TEJ4X112N` (**NVMe SSD** `953.9 GB`) | Tốc độ đọc/ghi nhanh cho SQLite WAL, `.cache` và checkpoint. |
| **Ổ `C:\`** | NTFS, `451.13 GB` tổng, **`304.48 GB` trống** | Còn rất rộng (`setup_env.ps1` không tiêu tốn dung lượng `C:\`). |
| **Ổ `D:\`** | NTFS, `250.00 GB` tổng, **`147.26 GB` trống** *(sau khi cài `.venv` + `.cache`, `-4.14 GB`)* | Chứa toàn bộ repo `D:\nhathao\Projects\bin`, `.venv`, `.cache`, `data/`, `checkpoints/`, `logs/`. |

### 2.2. Phần mềm & công cụ đã kiểm tra `[ĐÃ ĐO]`

- **Đã cài & sẵn sàng trong dự án:**
  - `uv 0.13.13` tại `C:\Users\nhath\.local\bin\uv.exe` (đã có trong User `PATH`)
  - Môi trường ảo `.venv` tại `D:\nhathao\Projects\bin\.venv` dùng **`CPython 3.13.18`** (tự tải vào `.cache\uv_python`, tách biệt khỏi Python hệ thống)
  - `torch==2.14.1+cu126` (CUDA `12.6`, đã kiểm chứng BF16 backward + SDPA Flash/Mem-Efficient trên RTX 3050 6 GB Laptop)
  - `numpy==2.5.5`, `pyyaml==6.0.4`, `pytest==9.2.0`, `setuptools==78.1.0`, `rich==15.0.0`, `ruff==0.17.6`, **`bin==0.1.0`** (editable; ghim phiên bản tại `requirements.lock`)
  - `SQLite 3.54.1` (đã kiểm chứng WAL mode & UTF-8 tiếng Việt NFC)
  - `git 2.55.0.windows.5` tại `C:\Program Files\Git\cmd\git.exe`
  - `cmake 4.4.4` (WinLibs MinGW64)
  - `Visual Studio 2022 BuildTools` — có sẵn MSVC C++ `cl.exe 14.44.35207` (`Hostx64\x64`, chưa nằm trong `PATH` global, gọi qua `vcvars64.bat` khi cần biên dịch)
  - Python hệ thống (không dùng cho repo vì vượt `requires-python = ">=3.12,<3.14"`): `Python 3.14.7` tại `C:\Program Files\Python314\python.exe`
  - `LongPathsEnabled = 1` trong `HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem` *(đã bật)*
- **Tùy chọn chưa cài (chưa bắt buộc ở giai đoạn prototype):**
  - `CUDA Toolkit` (`nvcc`): chưa cài (chỉ cần nếu sau này viết custom kernel C++/CUDA)
  - Biến môi trường cache (`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `UV_TOOL_DIR`, `PIP_CACHE_DIR`, `TORCH_HOME`): đã lưu mức User và trong `.vscode/settings.json` trỏ về `D:\nhathao\Projects\bin\.cache\...` *(không tạo `HF_HOME` vì `bin` hoàn toàn blank-slate)*

### 2.3. Thông tin chưa kiểm tra `[CHƯA ĐO]`
- Trạng thái WSL2 / Docker Desktop (chỉ cần từ Chặng 3 khi dựng sandbox lập trình cô lập).

---

## 3. Giới hạn tính toán & Ràng buộc thực tế

### 3.1. Năng lực huấn luyện trên RTX 3050 6 GB Laptop (75W)
- `[ĐÃ ĐO]` GEMM benchmark trực tiếp ngày `2026-12-07` với `torch==2.14.1+cu126` (`allow_tf32=True`):
  - **BF16 `4096³`:** **`18.80 TFLOPS`** (`7.31 ms/iter`) · **BF16 `2048³`:** **`13.29 TFLOPS`** (`1.29 ms/iter`)
  - **FP16 `4096³`:** **`18.27 TFLOPS`** (`7.52 ms/iter`) *(BF16 nhanh hơn nhẹ và không cần GradScaler)*
  - **TF32 `4096³`:** **`9.28 TFLOPS`** (`14.82 ms/iter`)
- `[ĐÃ ĐO]` Mô phỏng khối recurrent `bin-base` (`2` sublayers, `d=256, h=4, d_ff=688, B=32, R=8, BF16`, forward+backward+AdamW):
  - `T = 64`: peak alloc **`337.0 MiB`** (`350.0 MiB` reserved)
  - `T = 256`: peak alloc **`1272.3 MiB`** (`1462.0 MiB` reserved) — còn dư `> 4.5 GiB` VRAM
- `[ƯỚC TÍNH]` Với kiến trúc tự viết chưa tối ưu kernel mức datacenter, hiệu suất end-to-end thực tế khoảng **4–7 TFLOPS**. Dùng công thức chuẩn $\text{FLOPs} \approx 6 \times N \times D$ ở mức lạc quan **7 TFLOPS** (nếu lặp $R$ vòng suy luận cho mỗi bước thì thời gian tăng gần theo hệ số $R$):

| Quy mô ($N$) | Lượng token ($D$) | Thời gian 24/7 ở ~7 TFLOPS `[ƯỚC TÍNH]` | Dung lượng token thô `uint16` | Mức khả thi trên máy hiện tại (`6 GB` VRAM) |
| :--- | :--- | :--- | :--- | :--- |
| **~8.37M (`bin-base`)** | 100M | **~12 phút** *(~1.6 giờ nếu tính hệ số `R=8`)* | ~200 MB | **Rất tốt** — cấu hình train chính *(lõi rút gọn `~6.95M`)* |
| **50M** | 1B | **~11.9 giờ** *(~20.8 giờ ở 4 TFLOPS)* | ~2 GB | Khả thi tốt (cần `grad_checkpointing=true` khi chuỗi dài) |
| **150M** | 5B | **~7.4 ngày** | ~10 GB | Chậm & sát trần VRAM `6 GB` — cân nhắc khi scale |
| **1B** | 100B | **~992 ngày (~2.7 năm)** *(peak `18.8 TFLOPS` vẫn ~369 ngày)* | ~200 GB | **Không khả thi local** — tính phương án GPU lớn/cloud sau |
| **3B** | 500B | **~40.8 năm** | ~1 TB | **Không khả thi local** — vượt dung lượng ổ đĩa |

### 3.2. Hai ranh giới kỹ thuật quan trọng cần lưu ý
1. **Ranh giới giữa Logic/Code và Ngôn ngữ tự nhiên (khi bỏ pretrain đọc text):**
   - **Logic & Code** có thể tự học mà **không cần** đọc text internet, vì compiler/interpreter/unit test cung cấp luật và tín hiệu đúng-sai tuyệt đối.
   - **Ngôn ngữ tự nhiên (tiếng Việt/Anh)** là quy ước xã hội tùy ý — *không thể* tự nảy sinh từ sandbox code nếu không có tín hiệu ánh xạ từ con người/môi trường. Cần chọn cách giải quyết rõ ở mục 5.
2. **Ranh giới khi sáng tạo kiến trúc mới:**
   - **Không đổi mọi viên gạch toán học cùng lúc.** Giữ nền tảng số học đã kiểm chứng (normalization, residual, autograd/tính đạo hàm ổn định) và chỉ thay đổi **1–2 cơ chế lõi mỗi lần**, luôn so sánh với **1 baseline nhỏ cùng số tham số và cùng compute** để tránh kẹt debug khi `loss` đứng yên hoặc `NaN`.
   - **Không tách tuyệt đối chat và logic:** Khi dạy hiểu đầu vào, nên trộn tư duy logic/quy tắc sớm thay vì chỉ học văn xuôi rời rạc.
   - **Tránh bẫy sparse reward:** Nếu cho model trắng sinh ký tự tự do rồi chạy compiler, tỉ lệ biên dịch thành công gần như `0%`. Cần khóa không gian sinh bằng **văn phạm/AST cứng** hoặc dạy theo **giáo trình từ siêu nhỏ lên lớn**.

---

## 4. Tổng hợp khung kiến trúc & Các hướng tham chiếu `[THAM CHIẾU]`

### 4.1. Sáu lớp của một hệ thống AI Agent hoàn chỉnh
1. **Giao diện biểu diễn (`Representation`):** Tokenizer (hoặc đọc byte thô / chunk động) + special tokens cấu trúc agent + Embedding & LM Head (có thể `weight tying` để giảm VRAM).
2. **Lõi mạng nơ-ron (`Backbone / Reasoning Core`):** Normalization (RMSNorm, QK-Norm), Residual, mã hóa vị trí (RoPE hoặc hồi quy), **Token Mixer** (trộn ngữ cảnh giữa các bước) và **Channel Mixer** (SwiGLU / MoE).
3. **Đường ống dữ liệu / Môi trường sinh kinh nghiệm (`Data / Experience Pipeline`):** Thay vì chỉ đọc corpus tĩnh, có môi trường tương tác, replay buffer, curriculum tăng độ khó, lưu log checkpoint có thể resume khi crash trên Windows.
4. **Bộ máy học (`Learner`):** Hàm mục tiêu/reward, optimizer (AdamW / Muon), gradient clipping, mixed precision **BF16** (không dùng FP8 trên Ampere `sm_86`), gradient checkpointing, và fused kernels (Triton/CUDA) để tránh nghẽn băng thông VRAM.
5. **Bộ máy suy luận & nén (`Inference & Quantization`):** Quản lý KV-cache hoặc recurrent state $O(1)$, constrained decoding (Grammar/JSON/AST mask để model nhỏ không sai cú pháp), lượng tử hóa 4-bit (kèm QAT nếu cần giữ độ chính xác), runtime nhẹ trên Windows (CUDA/Vulkan, không phụ thuộc PyTorch nặng khi deploy).
6. **Hệ thống Agent & Bộ nhớ ngoài (`Agent Harness & Cognitive Memory`):** Vòng lặp điều khiển, sandbox an toàn, công cụ thật (compiler, LSP/IntelliSense, Tree-sitter AST), cùng 4 tầng bộ nhớ:
   - *Working memory:* ngữ cảnh hiện tại.
   - *Semantic memory:* tài liệu, luật ngôn ngữ, quy ước dự án.
   - *Episodic memory:* lỗi đã gặp, lần sai trước và bài học sửa lỗi.
   - *Procedural memory (Skill Library):* hàm/pattern/quy trình đã kiểm chứng pass để tái sử dụng.

### 4.2. Các hướng kiến trúc mới phá bỏ mô hình LLM cổ điển (nguồn cảm hứng thiết kế)

| Hướng | Điểm khác biệt cốt lõi so với LLM cổ điển | Ví dụ tham chiếu | Lợi ích cho mục tiêu Low-VRAM / Agent |
| :--- | :--- | :--- | :--- |
| **Hybrid Linear + Full Attention** | 75% layer dùng trạng thái tuyến tính $O(1)$, xen kẽ Attention | Gated DeltaNet + GQA (Qwen3.5), Mamba-2 (Nemotron-H) | Cắt mạnh KV-cache ở context dài mà vẫn tra cứu xa tốt |
| **Pure Linear RNN / SSM** | Bỏ 100% Softmax Attention & KV-cache | RWKV-7 ("Goose") | VRAM phẳng $O(1)$ theo độ dài chuỗi |
| **Diffusion LLM (dLLM)** | Sinh/khử nhiễu **song song** cả khối token hai chiều | LLaDA, Dream-Coder 7B, DiffuCoder 7B, Mercury Coder | Rất nhanh, sửa/chèn giữa file tự nhiên |
| **Titans & TTT** | **Tự cập nhật trọng số bộ nhớ ngay lúc đang chạy** (test-time gradient) | Titans (Google), TTT Layers | Học nhanh ngữ cảnh mới, không cần KV-cache phình to |
| **Recurrent Depth / Recursive** | Dùng **1 khối lõi lặp nhiều vòng** trong vector ẩn | Huginn, Ouro, TRM (~7M param) | Giảm số tham số (nhẹ VRAM), nghĩ sâu tùy độ khó (*System 1/2*) |
| **Dynamic Chunking** | Bỏ tokenizer BPE cứng, đọc **byte thô** tự gom cụm | H-Net | Xử lý tốt cú pháp lạ, indent, hex/binary |
| **Concept / World Models** | Dự đoán biểu diễn trừu tượng thay vì token bề mặt | LCM, JEPA (Meta) | Mạnh lập kế hoạch cấp cao (chưa hợp xuất trực tiếp từng ký tự code) |
| **Neuro-Symbolic / Program Synthesis** | Cấp sẵn grammar/type/AST + tự rút thư viện hàm mới | DreamCoder, AST/SMT solver | Không phí tham số học cú pháp; 100% nơ-ron lo chiến lược |
| **Modular Adapters (Hot-Swap LoRA)** | 1 lõi tư duy chung + các adapter kỹ năng/ngôn ngữ nạp động | LoRA routing | Không phải nhồi mọi ngôn ngữ vào VRAM cùng lúc |

### 4.3. Ba cơ chế thay thế pretrain đọc text thụ động
1. **Self-Play / Pure Execution RL (kiểu AlphaZero):** Tự tạo bài toán/chương trình trong sandbox có luật tuyệt đối, tự chạy, nhận reward đúng-sai và tăng dần độ khó.
2. **Neuro-Symbolic + Library Learning (kiểu DreamCoder — chu trình Wake-Sleep):** Pha *Wake* giải bài bằng mạng + tìm kiếm; pha *Sleep* nén các đoạn lời giải hay dùng thành kỹ năng mới và tự luyện lại mạng trên bài mơ tổng hợp.
3. **Interactive Teacher + Bộ nhớ ngoài:** Người dạy giao bài, chỉ rõ bước sai để sửa trực tiếp; lưu kinh nghiệm vào episodic/procedural memory và định kỳ chưng cất (*consolidate*) vào weights.

---

## 5. Dự án hiện tại đang CẦN gì?

### 5.1. Quyết định thiết kế (`[ĐÃ CHỐT]` ngày 2026-12-07 — chi tiết xem `PLAN.md`)
Các nhánh thiết kế cho giai đoạn ưu tiên **lõi giao tiếp song ngữ Anh–Việt tổ hợp (tạm gác coding)** đã được chốt đầy đủ trong `PLAN.md`:

1. **Giao diện vào/ra (`Representation`):** `[ĐÃ CHỐT]`
   - Tách lớp **Neuro-Symbolic** rõ ràng; tầng bề mặt dùng **lemma/từ gốc + thẻ hình thái** (EN chia từ quy tắc/bất quy tắc; VI chuẩn hóa NFC, khớp từ ghép longest-match + hư từ + loại từ) kèm **fallback UTF-8 byte cho từ lạ** (chủ động hỏi nghĩa). Ý nghĩ trung gian là **Hybrid Semantic Frame lồng nhau** + vector ẩn `z_nuance`, kết hợp dynamic concept embedding + entity slot pointers (`SLOT_0..31`) để thêm từ mới không cần train lại.
2. **Cơ chế suy nghĩ (`Reasoning Core`):** `[ĐÃ CHỐT]`
   - **Adaptive Recurrent Depth** (1 khối lõi chia sẻ trọng số lặp `1..R` vòng với input injection và PonderNet early halting kiểu *System 1/2*) + nhánh **Verifier** (`p_known`, `p_consistent`, `p_grounded`), đối chiếu với baseline `B0` (Fixed-Depth) và `B1` (Fixed-Depth + `O(1)` Delta state).
3. **Cơ chế nhớ (`Memory`):** `[ĐÃ CHỐT]`
   - Ngắn hạn: **Hybrid Gated Delta-Rule `O(1)` linear state** (`32 KB`/phiên ở BF16) + cửa sổ attention cục bộ (`W = 8` lượt) + top-`K = 16` facts truy xuất từ kho ngoài.
   - Dài hạn: **SQLite 4 tầng** (*Working, Semantic, Episodic, Procedural*) trên `D:\`, tách xung đột `TRANSIENT` vs `DEFINITIONAL`, tự rút công thức/collocation qua hàng đợi kiểm duyệt (`CANDIDATE → VERIFIED`).
4. **Thuật toán học ban đầu (`Learner`):** `[ĐÃ CHỐT]`
   - **Wake–Sleep + Prioritized Replay Buffer (`40/40/20`)**: pha *Wake* ghi ngay từ mới/sự thật/câu sửa vào SQLite (không train nóng); pha *Sleep* luyện củng cố BF16 với multi-task loss + RLVR + collocation ranking, tự rollback nếu hồi quy tụt `> 2%`.
5. **Cách giải quyết đầu vào ngôn ngữ tự nhiên:** `[ĐÃ CHỐT]`
   - **Song ngữ Anh–Việt đối xứng** qua 1 lõi khái niệm chung, neo nghĩa bằng **thế giới mô phỏng mini + dạy/sửa trực tiếp qua chat**, khởi đầu từ hạt giống siêu nhỏ (`~150–300` khái niệm, `~15–25` công thức/ngôn ngữ), đi 2 nấc: Nấc 1 đúng nghĩa/logic/công thức → Nấc 2 mở rộng biến thể & collocation tự nhiên.
6. **Ngôn ngữ cài đặt giai đoạn prototype:** `[ĐÃ CHỐT]`
   - **Python 3.12/3.13 + PyTorch CUDA (BF16) + SQLite** trên `D:\` (đóng gói runtime C++/CUDA/Vulkan nhẹ ở chặng sau).
7. **Quy mô tham số v1 & ngưỡng VRAM mục tiêu máy người dùng cuối:** `[ĐÃ CHỐT]`
   - Lõi `v1` siêu gọn `2M–15M` tham số (`bin-base` `~8.37M` đầy đủ / `~6.95M` lõi rút gọn `[TÍNH TOÁN GIẢI TÍCH]`), đích suy luận **`<= 2–4 GB` VRAM**.
8. **Ngôn ngữ lập trình đầu tiên sẽ dạy ở Chặng 3 (khi đã xong lõi giao tiếp):** `[TẠM GÁC]` — chốt sau khi hoàn thành và kiểm chứng lõi giao tiếp song ngữ Anh–Việt trong `PLAN.md`.

### 5.2. Trạng thái môi trường trên máy Windows hiện tại (`NHATHAO`)
- [x] **Gom toàn bộ cache & dữ liệu vào repo trên `D:\`:** `D:\nhathao\Projects\bin\.cache\...` (khóa trong `configs/paths.local.yaml`, `.vscode/settings.json` và biến User `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `UV_TOOL_DIR`, `PIP_CACHE_DIR`, `TORCH_HOME`; bỏ `HF_HOME` vì không dùng trọng số có sẵn).
- [x] **Cài `uv` & tạo virtual environment riêng:** Đã cài `uv 0.13.13` và tạo `.venv` tại `D:\nhathao\Projects\bin\.venv` với `CPython 3.13.18` (`2026-12-07`, `C:\` không mất dung lượng).
- [x] **Cài stack đầy đủ cho prototype:** Đã cài `torch==2.14.1+cu126` (CUDA `12.6`, kiểm chứng AMP FP32/BF16 + `fused AdamW` + SDPA trên RTX 3050 6 GB Laptop), `numpy==2.5.5`, `pyyaml==6.0.4`, `pytest==9.2.0`, `setuptools==78.1.0`, `rich==15.0.0`, `ruff==0.17.6` và **`bin==0.1.0`** (editable, snapshot tại `requirements.lock`).
- [x] **Bật Windows Long Paths:** Đã kiểm tra thực tế `2026-12-07` — `LongPathsEnabled = 1`.
- [x] **Kiểm tra MSVC Build Tools:** Đã xác nhận `2026-12-07` — có sẵn `cl.exe 14.44.35207` (`Hostx64\x64`, phát hiện tự động qua `vswhere.exe`).
- [x] **Khóa profile máy cục bộ (`configs/model.local.yaml`):** `rtx3050-6gb` (`bin-base`, `M1`, AMP `fp32/bf16`, `batch=64×1`, `num_workers=0`, `max_surface_len=128`, `R=8/12`).
- [ ] **Tùy chọn — Tăng Windows Pagefile (`24–32 GB`):** Hiện auto `~2.62 GB` trên `C:\pagefile.sys`; đủ cho `bin-base`, chỉ cần nâng khi train preset/dataset lớn.
- [ ] **Tùy chọn — Cài CUDA Toolkit (`nvcc`):** Chỉ cần khi tự biên dịch kernel C++/CUDA hoặc runtime riêng.
- [ ] **Chuẩn bị sandbox cô lập (Chặng 3 trở đi):** Docker / Windows Sandbox / VM.
- [ ] **Nâng cấp/cloud (tính sau nếu thiếu VRAM):** Khi cần scale vượt ngưỡng `6 GB` VRAM (`bin-medium`+ / `> 50M–150M` params).

---

## 6. Dự tính làm gì — Lộ trình triển khai

### Chặng 0 — Chốt bản vẽ kiến trúc & Bộ tiêu chí kiểm chứng *(hiện tại)*
- **Việc cần làm:** Chốt 4 thành phần lõi ở Mục 5.1; viết đặc tả toán học (kích thước tensor, độ phức tạp thời gian & VRAM theo độ dài chuỗi $L$ và số vòng suy nghĩ $R$); chốt giao diện `Environment ↔ Brain` (`observe / think / act / feedback`); chốt **1 baseline nhỏ** để đối chiếu công bằng.
- **Tiêu chí đạt:** Tài liệu kiến trúc đầy đủ, không còn mục mơ hồ ở vòng lặp forward/backward và tín hiệu học.

### Chặng 1 — Dựng khung "Não trắng" & Thí nghiệm vi mô (`~1M–36M` tham số, local RTX 3050 6 GB)
- **Việc cần làm:** Code sạch kiến trúc mới + baseline + bộ nhớ + thuật toán học; chạy trên **môi trường đơn giản chưa dính code thật** để test 3 năng lực gốc:
  1. *Học quy luật & suy luận nhiều bước:* số học, chuỗi ngoặc, state tracking, mô phỏng máy trạng thái / mini-VM.
  2. *Truy hồi bộ nhớ xa (Associative Recall):* nhớ và gọi đúng thông tin nằm cách xa trong chuỗi (bài test mà nhiều kiến trúc $O(1)$ hay trượt).
  3. *Tự học từ tương tác & rút kỹ năng:* kiểm chứng model **thực sự tăng điểm** qua thưởng-phạt / sửa sai mà không cần pretrain đọc corpus tĩnh.
- **Tiêu chí đạt:** Train ổn định bằng BF16 (không `NaN`), VRAM mở rộng đúng thiết kế ở `512 → 4K → 16K`, điểm suy luận/nhớ tăng rõ rệt và có số liệu so sánh trực tiếp với baseline (cùng số tham số & compute).

### Chặng 2 — Hiểu giao tiếp & Cơ chế tư duy độc lập (`~7M–50M+` tham số, local RTX 3050 6 GB; scale sau nếu thiếu VRAM)
- **Việc cần làm:** Nối giao diện giao tiếp đã chọn (ngôn ngữ hẹp dạy tương tác / đặc tả chuẩn / lớp dịch ý định); tích hợp **bộ nhớ dài hạn 4 tầng** (Working / Semantic / Episodic / Procedural); luyện cơ chế *nghĩ thích ứng* (bài dễ ít vòng, bài khó nhiều vòng), *tự phản biện* và **biết báo "thiếu thông tin" thay vì bịa**.
- **Tiêu chí đạt:** Model hiểu được yêu cầu trong phạm vi định nghĩa, giải thích/trace được chuỗi suy luận, nhớ lại được bài học từ lỗi ở phiên trước và tự tái sử dụng kỹ năng đã lưu.

### Chặng 3 — Lắp mô-đun ngôn ngữ lập trình & Agent thực thi *(local RTX 3050 6 GB)*
- **Việc cần làm:** Cắm **môi trường lập trình sandbox** cho ngôn ngữ đầu tiên (văn phạm/AST + compiler + unit test + LSP/doc cục bộ); luyện **execution trace** (mô phỏng biến/trạng thái chương trình trước khi sửa) và **RLVR** (thưởng pass test, phạt suy luận thừa/sửa bừa). Sau đó gắn **ngôn ngữ thứ 2** bằng module/adapter riêng (giữ nguyên lõi tư duy) để chứng minh tính mô-đun.
- **Tiêu chí đạt:** Tự đọc-sửa-compile-sửa lỗi-pass test trên bộ bài benchmark tự tạo; chuyển sang ngôn ngữ thứ 2 nhanh hơn đáng kể so với train lại từ đầu.

### Chặng 4 — Đóng gói Windows & Scale-up *(cloud nếu mở rộng quy mô)*
- **Việc cần làm:** Khi Chặng 1–3 đã chứng minh kiến trúc thắng baseline bằng số liệu, cân nhắc thuê GPU cloud để phóng to quy mô; áp dụng **lượng tử hóa 4-bit (kèm QAT nếu cần)**; viết/tích hợp runtime Windows nhẹ (CUDA/Vulkan); đo lại VRAM thực tế, `tok/s` và độ chính xác sau nén trên máy cấu hình thấp.
- **Tiêu chí đạt:** Chạy ổn định trên Windows (không phụ thuộc môi trường train nặng), đúng ngân sách VRAM mục tiêu, giữ vững tỉ lệ đúng cú pháp và pass test sau lượng tử hóa.

---

## 7. Cấu trúc thư mục hiện tại

```text
D:\nhathao\Projects\bin\
├── pyproject.toml           # Package `bin`, nguồn sự thật duy nhất cho dependencies, pytest, ruff
├── requirements.lock        # Snapshot phiên bản gói đã kiểm chứng trên NHATHAO
├── README.md                # Hướng dẫn cài đặt & tổng quan nhanh
├── docs/
│   ├── PROJECT_SPEC.md            # Tài liệu tổng quan & lộ trình này
│   ├── PLAN.md                    # Đặc tả kiến trúc & lộ trình M0–M4 (gắn link công thức)
│   └── AI_RESEARCH_FOUNDATIONS.md # Cơ sở 26 nghiên cứu AI, 40 khối công thức & thẩm định khả thi
├── src/
│   ├── config.py            # Typed config loader, strict validation & resolve_effective_config()
│   ├── experiment.py        # Quản lý runs/<run_id>/, atomic checkpoint (fsync) & runtime PyTorch
│   ├── utils.py             # Shared type/enum/VI-Unicode/JSON/MappingProxyType helpers
│   ├── core/                # Representation động, Working Memory O(1), Reasoning Core, Baselines (M3)
│   ├── env/                 # Hợp đồng Environment ↔ Brain, world/ (Mini-World), curriculum/ (M2)
│   ├── learning/            # Wake-Sleep, Replay Buffer, Losses, Formula Inducer (M3)
│   ├── memory/              # Kho SQLite 4 tầng: packing/facts/retrieval/seed_loader/store (M1)
│   └── representation/      # BinGraph (N_E=62), SemanticFrame, tầng bề mặt EN/VI, UTF-8 OOV (M1)
├── configs/                 # paths.yaml, model.yaml (+ *.local.yaml git-ignored)
├── scripts/                 # setup_env.ps1, check_env.py (+ chat/train/eval ở M4)
├── tests/                   # conftest.py, test_m0_env, test_memory_store, test_surface_roundtrip, test_mini_world
├── data/                    # data/seed/, base_knowledge.db & user_memory.db (*.db git-ignored)
├── runs/                    # Mỗi lần train: config_resolved.yaml, git_rev.txt, metrics.jsonl, ckpts (git-ignored)
├── checkpoints/             # Checkpoint Wake–Sleep đã promote (git-ignored)
├── exports/                 # Gói phát hành portable *.binpkg (git-ignored)
├── logs/                    # Log bổ sung (git-ignored)
├── .cache/                  # Cache uv/python/uv_tools/pip/torch/tmp (git-ignored, không có huggingface)
└── .venv/                   # CPython 3.13.18 + torch 2.14.1+cu126 (git-ignored)
```

*(Các thư mục `agent/` và `runtime/` ở Chặng 3–4 sẽ được thêm sau khi hoàn tất lõi giao tiếp song ngữ M1–M4.)*

---

## 8. Bước tiếp theo gần nhất
Các mốc **M0, M1 và M2** đã hoàn tất, tối ưu và kiểm chứng trên máy `NHATHAO`. Chuyển thẳng sang **Mốc M3** (lõi nơ-ron `bin` `M1`, baselines `B0/B1/B2`, và bộ máy `Wake–Sleep` trong `src/core/` & `src/learning/`) theo chi tiết trong [docs/PLAN.md](PLAN.md).
