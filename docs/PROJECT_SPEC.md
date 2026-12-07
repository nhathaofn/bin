# PROJECT_SPEC — Kiến Trúc AI Agent Tự Thiết Kế Từ Đầu (Hướng Low-VRAM, Windows)

- **Ngày tạo:** 2026-12-07
- **Thư mục dự án:** `D:\nhathao\project\manager`
- **Trạng thái tổng thể:** Đã chốt thiết kế **Chặng 0** và **hoàn thành Mốc M0** (khung dự án, cấu hình `D:\`, `.venv` Python `3.13.17` + `torch==2.11.0+cu128` đã kiểm chứng CUDA BF16 trên RTX 3060). Sẵn sàng sang **Mốc M1** trong `PLAN.md` (tạm gác nhánh coding để ưu tiên lõi tư duy + giao tiếp song ngữ Anh–Việt).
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

## 2. Cấu hình máy & Toolchain hiện tại

### 2.1. Thông số phần cứng & hệ điều hành `[ĐÃ ĐO]`

| Thành phần | Giá trị đo thực tế (2026-12-07) | Ghi chú ảnh hưởng tới dự án |
| :--- | :--- | :--- |
| **OS** | Windows 11 Pro `26H2` (`Win32NT 10.0.26300.0`, `CurrentBuild: 26300`, `UBR: 9974`) | Registry hiển thị `ProductName: Windows 10 Pro` theo chuẩn tương thích cũ của Windows 11. |
| **CPU** | `11th Gen Intel(R) Core(TM) i5-11400F @ 2.60GHz` (`~MHz: 2592`, `12` luồng logic, `Family 6 Model 167 Stepping 1`) | Đủ cho dataloader/prototype nhẹ; giới hạn nếu chạy song song nhiều sandbox compile nặng. |
| **GPU** | `NVIDIA GeForce RTX 3060` (`12288 MiB` VRAM, `WDDM`, TDP cap `170W`) | Tại thời điểm đo: trống `10240 MiB`, đang dùng `1874 MiB` (lần đo đầu `1821 MiB`), `44C` idle, `15W`. |
| **Driver / CUDA / Arch** | Driver `610.88`, CUDA UMD `13.3`, Compute Capability `8.6` (Ampere GA106) | Hỗ trợ native **BF16 / TF32** và FlashAttention-2. **Không có FP8 Tensor Core** (cần `sm_89+`). |
| **PCIe** | Tối đa **Gen 3 x16** (lúc idle tự hạ về Gen 1, độ rộng hiện tại `x16`) | Băng thông offload GPU ↔ RAM bị giới hạn ở PCIe 3.0. |
| **RAM** | `31.89 GB` (`34237734912` bytes) tổng; `15.86 GB` trống (`50%` load) | Đủ cho prototype, merge/convert model nhỏ. |
| **Pagefile (Commit)** | Commit tổng `33.89 GB`, trống `14.56 GB` → Pagefile hiện chỉ khoảng **`~2.0 GB`** | **Nút thắt:** rất nhỏ, dễ gây OOM/crash khi load dữ liệu lớn, offload RAM hoặc convert weights. |
| **Ổ `C:\`** | NTFS, `222.02 GB` tổng, **`23.78 GB` trống** | **Nút thắt nghiêm trọng:** tuyệt đối không để cache ML, venv, dataset, Docker hay checkpoint trên `C:\`. |
| **Ổ `D:\`** | NTFS, `465.76 GB` tổng, **`301.77 GB` trống** | Ổ chính dùng để chứa toàn bộ cache, môi trường ảo, dataset và checkpoint. |

### 2.2. Phần mềm & công cụ đã kiểm tra `[ĐÃ ĐO]`

- **Đã có:**
  - `Python 3.13.17` (64-bit, `MSC v.1944`) tại `C:\Users\PC\AppData\Local\Programs\Python\Python313\python.exe`
  - `py.exe` tại `C:\Users\PC\AppData\Local\Programs\Python\Launcher\py.exe` *(lưu ý: `py -0p` báo `No installed Pythons found!`)*
  - `uv 0.13.9` tại `C:\Users\PC\.local\bin\uv.exe`
  - `git 2.56.0.windows.4` tại `C:\Program Files\Git\cmd\git.exe`
  - `cmake 4.4.4` (gói WinLibs MinGW64)
  - `Visual Studio 2022 BuildTools` tại `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` — **đã xác nhận có MSVC C++** `cl.exe` `14.44.35207` (`Hostx64\x64` và `Hostx64\x86`), `MSBuild`, `SDK`, `DIA SDK` *(chưa nằm trong `PATH` global, cần gọi qua `vcvars64.bat` khi biên dịch)*
  - `LongPathsEnabled = 1` trong `HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem` *(đã bật sẵn)*
  - Registry pagefile: `PagingFiles = ?:\pagefile.sys` (tự động), `ExistingPageFiles = \??\C:\pagefile.sys` *(tại lần đo lại cùng ngày `2026-12-07`: `C:\` trống `23.61 GB`, `D:\` trống `294.79 GB`, RTX 3060 trống `10533 MiB`)*
  - File `C:\Windows\System32\wsl.exe` tồn tại
- **Chưa có / chưa cấu hình:**
  - `CUDA Toolkit` (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA` không tồn tại; `nvcc` chưa có trong `PATH`)
  - `cl.exe` (MSVC compiler), `conda`, `ollama`, `llama-server`: chưa có trong `PATH`
  - Thư viện ML trong Python global (`torch`, `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `datasets`, `unsloth`, `deepspeed`, `triton`, `flash-attn`, `llama-cpp-python`, `vllm`, `axolotl`, `onnxruntime`, `numpy`, `scipy`): **chưa cài gói nào**
  - Biến môi trường cache (`HF_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`): **chưa đặt** (mặc định ghi vào `C:\Users\PC\...`)

### 2.3. Thông tin chưa đo được `[CHƯA ĐO]`
- Số nhân CPU vật lý từ WMI/CIM, model mainboard, chuẩn DDR và tốc độ bus RAM, loại ổ cứng (NVMe/SATA SSD hay HDD) — do `Get-CimInstance` bị chặn quyền (`Access to a CIM resource was not available to the client`).
- Trạng thái cài đặt distro WSL2 — do `wsl --status` trả về `Wsl/E_ACCESSDENIED`.

---

## 3. Giới hạn tính toán & Ràng buộc thực tế

### 3.1. Ước tính năng lực huấn luyện trên RTX 3060 12 GB
- `[THAM CHIẾU]` Theo whitepaper Ampere (GA106), RTX 3060 bản stock đạt peak **~25.5 TFLOPS** cho phép nhân **BF16 dense cộng dồn FP32** (`~51.0 TFLOPS` với sparsity 2:4).
- `[ƯỚC TÍNH]` Với kiến trúc tự viết chưa tối ưu kernel mức datacenter, hiệu suất thực tế thường khoảng **5–10 TFLOPS**. Dùng công thức chuẩn $\text{FLOPs} \approx 6 \times N \times D$ ở mức lạc quan **10 TFLOPS** (nếu kiến trúc lặp $R$ vòng suy luận cho mỗi bước thì thời gian tăng gần theo hệ số $R$):

| Quy mô ($N$) | Lượng token ($D$) | Thời gian 24/7 ở ~10 TFLOPS `[ƯỚC TÍNH]` | Dung lượng token thô `uint16` | Mức khả thi trên máy hiện tại |
| :--- | :--- | :--- | :--- | :--- |
| **50M** | 1B | **~8.3 giờ** *(~16.7 giờ ở 5 TFLOPS)* | ~2 GB | Khả thi tốt — dùng để kiểm chứng kiến trúc & thuật toán |
| **150M** | 5B | **~5.2 ngày** | ~10 GB | Khả thi — model mini cho logic/ngôn ngữ hẹp |
| **1B** | 100B | **~694 ngày (~1.9 năm)** *(peak 100% vẫn ~272 ngày)* | ~200 GB | **Không khả thi local** — cần GPU cloud + thêm ổ đĩa |
| **3B** | 500B | **~28.5 năm** | ~1 TB | **Không khả thi local** — vượt dung lượng cả 2 ổ đĩa |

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
4. **Bộ máy học (`Learner`):** Hàm mục tiêu/reward, optimizer (AdamW / Muon), gradient clipping, mixed precision **BF16** (không dùng FP8 trên RTX 3060), gradient checkpointing, và fused kernels (Triton/CUDA) để tránh nghẽn băng thông VRAM.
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
   - Lõi `v1` siêu gọn `2M–15M` tham số (base `~7.2M` `[ƯỚC TÍNH]`), đích suy luận **`<= 2–4 GB` VRAM**.
8. **Ngôn ngữ lập trình đầu tiên sẽ dạy ở Chặng 3 (khi đã xong lõi giao tiếp):** `[TẠM GÁC]` — chốt sau khi hoàn thành và kiểm chứng lõi giao tiếp song ngữ Anh–Việt trong `PLAN.md`.

### 5.2. Cần chuẩn bị trên máy Windows hiện tại (trước khi cài gói & chạy)
- [ ] **Chuyển toàn bộ cache & dữ liệu sang `D:\`:** Thiết lập `HF_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TORCH_HOME`, `UV_PYTHON_INSTALL_DIR`, `TEMP`/`TMP` về `D:\ai_cache\...` để tránh làm đầy ổ `C:\` (`23.61 GB` trống).
- [ ] **Tăng Windows Pagefile trên ổ `D:\`:** Từ chế độ tự động trên `C:\` (`~2 GB`) sang **`D:\pagefile.sys` (`32–64 GB`)** *(cần chạy PowerShell quyền Administrator và khởi động lại máy)*.
- [x] **Bật Windows Long Paths:** Đã kiểm tra thực tế `2026-12-07` — `LongPathsEnabled = 1` đã bật sẵn.
- [x] **Kiểm tra MSVC Build Tools:** Đã xác nhận `2026-12-07` — có sẵn `cl.exe` `14.44.35207` (`Hostx64\x64`), `MSBuild`, `SDK` dưới `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`.
- [x] **Tạo virtual environment riêng trên `D:\` bằng `uv`:** Đã tạo tại `D:\nhathao\project\manager\.venv` với `CPython 3.13.17` (`2026-12-07`, cache & `TEMP` trỏ về `D:\ai_cache\`, ổ `C:\` không mất thêm dung lượng).
- [x] **Cài stack tối thiểu cho prototype:** Đã cài `torch==2.11.0+cu128` (CUDA `12.8`, đã test BF16 + backward trên RTX 3060), `numpy==2.5.5`, `pyyaml==6.0.4`, `pytest==9.2.0`, `rebase-lang-agent==0.1.0` (editable). `D:\` còn `290.55 GB` trống (`-4.24 GB`). *(Tùy chọn sau: `triton-windows` nếu viết custom kernel.)*
- [ ] **Cài CUDA Toolkit (chỉ khi cần biên dịch kernel C++/CUDA hoặc runtime riêng).**
- [ ] **Chuẩn bị sandbox cô lập (Chặng 3 trở đi):** Docker / Windows Sandbox / VM (nếu dùng WSL2/Docker, **bắt buộc** đặt `ext4.vhdx` và data-root trên `D:\`).
- [ ] **Nâng cấp tùy chọn (chỉ khi đi xa):** Thêm ổ NVMe SSD 1–2 TB nếu lưu nhiều checkpoint/dataset/Docker image; thuê GPU cloud khi cần scale vượt quá ~300M tham số hoặc context/dữ liệu lớn.

---

## 6. Dự tính làm gì — Lộ trình triển khai

### Chặng 0 — Chốt bản vẽ kiến trúc & Bộ tiêu chí kiểm chứng *(hiện tại)*
- **Việc cần làm:** Chốt 4 thành phần lõi ở Mục 5.1; viết đặc tả toán học (kích thước tensor, độ phức tạp thời gian & VRAM theo độ dài chuỗi $L$ và số vòng suy nghĩ $R$); chốt giao diện `Environment ↔ Brain` (`observe / think / act / feedback`); chốt **1 baseline nhỏ** để đối chiếu công bằng.
- **Tiêu chí đạt:** Tài liệu kiến trúc đầy đủ, không còn mục mơ hồ ở vòng lặp forward/backward và tín hiệu học.

### Chặng 1 — Dựng khung "Não trắng" & Thí nghiệm vi mô (`~1M–50M` tham số, local RTX 3060)
- **Việc cần làm:** Code sạch kiến trúc mới + baseline + bộ nhớ + thuật toán học; chạy trên **môi trường đơn giản chưa dính code thật** để test 3 năng lực gốc:
  1. *Học quy luật & suy luận nhiều bước:* số học, chuỗi ngoặc, state tracking, mô phỏng máy trạng thái / mini-VM.
  2. *Truy hồi bộ nhớ xa (Associative Recall):* nhớ và gọi đúng thông tin nằm cách xa trong chuỗi (bài test mà nhiều kiến trúc $O(1)$ hay trượt).
  3. *Tự học từ tương tác & rút kỹ năng:* kiểm chứng model **thực sự tăng điểm** qua thưởng-phạt / sửa sai mà không cần pretrain đọc corpus tĩnh.
- **Tiêu chí đạt:** Train ổn định bằng BF16 (không `NaN`), VRAM mở rộng đúng thiết kế ở `512 → 4K → 16K`, điểm suy luận/nhớ tăng rõ rệt và có số liệu so sánh trực tiếp với baseline (cùng số tham số & compute).

### Chặng 2 — Hiểu giao tiếp & Cơ chế tư duy độc lập (`~50M–300M` tham số, local RTX 3060)
- **Việc cần làm:** Nối giao diện giao tiếp đã chọn (ngôn ngữ hẹp dạy tương tác / đặc tả chuẩn / lớp dịch ý định); tích hợp **bộ nhớ dài hạn 4 tầng** (Working / Semantic / Episodic / Procedural); luyện cơ chế *nghĩ thích ứng* (bài dễ ít vòng, bài khó nhiều vòng), *tự phản biện* và **biết báo "thiếu thông tin" thay vì bịa**.
- **Tiêu chí đạt:** Model hiểu được yêu cầu trong phạm vi định nghĩa, giải thích/trace được chuỗi suy luận, nhớ lại được bài học từ lỗi ở phiên trước và tự tái sử dụng kỹ năng đã lưu.

### Chặng 3 — Lắp mô-đun ngôn ngữ lập trình & Agent thực thi *(local RTX 3060)*
- **Việc cần làm:** Cắm **môi trường lập trình sandbox** cho ngôn ngữ đầu tiên (văn phạm/AST + compiler + unit test + LSP/doc cục bộ); luyện **execution trace** (mô phỏng biến/trạng thái chương trình trước khi sửa) và **RLVR** (thưởng pass test, phạt suy luận thừa/sửa bừa). Sau đó gắn **ngôn ngữ thứ 2** bằng module/adapter riêng (giữ nguyên lõi tư duy) để chứng minh tính mô-đun.
- **Tiêu chí đạt:** Tự đọc-sửa-compile-sửa lỗi-pass test trên bộ bài benchmark tự tạo; chuyển sang ngôn ngữ thứ 2 nhanh hơn đáng kể so với train lại từ đầu.

### Chặng 4 — Đóng gói Windows & Scale-up *(cloud nếu mở rộng quy mô)*
- **Việc cần làm:** Khi Chặng 1–3 đã chứng minh kiến trúc thắng baseline bằng số liệu, cân nhắc thuê GPU cloud để phóng to quy mô; áp dụng **lượng tử hóa 4-bit (kèm QAT nếu cần)**; viết/tích hợp runtime Windows nhẹ (CUDA/Vulkan); đo lại VRAM thực tế, `tok/s` và độ chính xác sau nén trên máy cấu hình thấp.
- **Tiêu chí đạt:** Chạy ổn định trên Windows (không phụ thuộc môi trường train nặng), đúng ngân sách VRAM mục tiêu, giữ vững tỉ lệ đúng cú pháp và pass test sau lượng tử hóa.

---

## 7. Cấu trúc thư mục dự kiến (khi bắt đầu code)

```text
D:\nhathao\project\manager\
├── GEMINI.md            # Quy tắc làm việc phiên trợ lý cục bộ (git-ignored)
├── README.md            # Hướng dẫn cài đặt & tổng quan nhanh
├── docs/
│   ├── PROJECT_SPEC.md  # Tài liệu tổng quan & lộ trình này (đã có)
│   └── PLAN.md          # Đặc tả kiến trúc sâu Chặng 0 & 4 mốc M0–M4 (đã có)
├── src/
│   ├── core/            # Representation, Reasoning Core, Memory, Baseline
│   ├── learning/        # Thuật toán học (RL / Wake-Sleep / Interactive / Loss)
│   ├── env/             # Giao diện Environment chuẩn + môi trường test logic/VM
│   ├── agent/           # Vòng lặp agent, bộ nhớ 4 tầng, skill library, tools
│   └── runtime/         # Inference, constrained decoding, quantization, export
├── configs/             # Cấu hình kích thước model, siêu tham số, đường dẫn D:\
├── scripts/             # Script setup môi trường, train, eval, benchmark VRAM
└── tests/               # Unit test toán học, shape tensor, gradient, recall
```

*(Các thư mục `src/`, `docs/`, `configs/`, `scripts/`, `tests/` mới là dự kiến — chưa tạo.)*

---

## 8. Bước tiếp theo gần nhất
Hoàn thành **Mốc M0** (môi trường Python + PyTorch CUDA trên `D:\` và cấu hình cơ sở) rồi chuyển sang **Mốc M1** (SQLite 4 tầng, dữ liệu hạt giống `~200` khái niệm Anh–Việt và tầng bề mặt EN–VI) theo chi tiết trong `PLAN.md`.
