# Nền Tảng Nghiên Cứu AI, Đặc Tả Toán Học & Giải Pháp Rủi Ro Cho Kiến Trúc `bin`

- **Dự án / Model:** **`bin`** (`D:\nhathao\Projects\bin`, máy chính `NHATHAO` — RTX 3050 6 GB Laptop `75W`, `sm_86`, CUDA `12.6`, `16 GB` DDR5-5600, `torch==2.14.1+cu126`)
- **Ngày cập nhật:** 2026-12-09 *(đối chiếu docs ↔ code sau Waves 1–3; tham số chuẩn hóa theo Wave 2 `a9a6025`)*
- **Liên kết nội bộ:** [README.md](../README.md) · [docs/PROJECT_SPEC.md](PROJECT_SPEC.md) · [docs/PLAN.md](PLAN.md) · [configs/model.yaml](../configs/model.yaml) · [src/config.py](../src/config.py) · [src/experiment.py](../src/experiment.py)
- **Mục đích tài liệu:** Cung cấp bản đồ đầy đủ từ **nền móng AI (1943) đến biên giới Hậu-LLM (2024–2026)**, giải phẫu **5 rủi ro/điểm nghẽn kỹ thuật thực tế**, và chốt **đặc tả toán học, ma trận, hợp đồng tensor, hàm mất mát và ổn định số** để xây dựng **`bin`** như một **kiến trúc Cognitive Neuro-Symbolic thực thụ — KHÔNG phải LLM pretrain next-token thu nhỏ**.
- **Quy ước nhãn độ tin cậy:**
  - `[ĐÃ KIỂM CHỨNG]`: Trích dẫn bài báo/arXiv ID/công thức đã đối chiếu trực tiếp từ nguồn công khai.
  - `[TÍNH TOÁN GIẢI TÍCH]`: Phép chứng minh toán học / tổng tham số tính trực tiếp bằng Python trên công thức ma trận (đã đối chiếu lại bằng `sum(p.numel())` ở Mục 4.6).
  - `[ĐÃ ĐO]`: Đo trực tiếp trên máy `NHATHAO` (`2026-12-07`–`2026-12-09`).
  - `[ĐỀ XUẤT NÂNG CẤP]`: Đề xuất kiến trúc vượt lên trên bản `PLAN.md` ban đầu, cần duyệt trước khi sửa `configs/model.yaml` hoặc code M1–M3.

---

## Phần 1. Bức tranh toàn cảnh: 7 kỷ nguyên AI (1943–2026) & Tại sao `bin` KHÔNG phải LLM

Một model AI không bắt đầu từ GPT hay Transformer. Toàn bộ lịch sử AI là hành trình giải quyết 4 bài toán gốc: **(1) Biểu diễn tri thức & gán biến**, **(2) Suy luận đa bước**, **(3) Ghi nhớ dài hạn không quên**, và **(4) Tự học từ ít dữ liệu qua tương tác**. Dự án **`bin`** cố ý **chọn lọc tinh hoa của Kỷ nguyên 2, 3, 5 và 7**, đồng thời **bỏ qua** chiến lược *"nén cả Internet vào hàng trăm tỉ trọng số bằng dự đoán token kế tiếp"* của Kỷ nguyên 6.

### 1.1. Bảy kỷ nguyên tiến hóa của AI `[ĐÃ KIỂM CHỨNG]`

| Kỷ nguyên | Mốc & đại diện tiêu biểu | Nguyên lý toán học cốt lõi | Điểm mạnh kế thừa được | Giới hạn buộc phải tiến hóa |
| :--- | :--- | :--- | :--- | :--- |
| **1. Tiền sử & Cybernetics (1943–1958)** | McCulloch–Pitts (1943), Hebb (1949), Turing (1950), Perceptron (Rosenblatt 1958) | Nơ-ron ngưỡng $y = \mathbb{1}(w^\top x + b > 0)$, luật Hebbian $\Delta W \propto y x^\top$, vòng phản hồi kín | Khái niệm học cục bộ, tác nhân tương tác khép kín với môi trường | Perceptron 1 lớp không giải được hàm phi tuyến (XOR — Minsky & Papert 1969) |
| **2. Symbolic AI / GOFAI (1956–1980s)** | Logic bậc nhất (FOL), Prolog, Lisp, Production Systems, SOAR/ACT-R, CFG, A* search | Hợp nhất (*unification*), suy diễn logic, đồ thị tri thức, văn phạm phi ngữ cảnh | Chính xác 100%, tổng quát hóa tổ hợp tuyệt đối, giải thích rõ, dữ liệu cực ít | Quá cứng (*brittle*): gãy khi câu mờ/nhiễu/thiếu từ; phải viết luật tay |
| **3. Connectionism & Biểu diễn phân tán (1986–1997)** | Backprop (Rumelhart–Hinton–Williams 1986), LSTM (Hochreiter & Schmidhuber 1997), **TPR (Smolensky 1990)**, **CLS (McClelland 1995)** | Quy tắc chuỗi $\nabla_\theta \mathcal{L}$, cổng nhớ, tích ngoài vai–giá trị $\sum_i f_i \otimes r_i$, học 2 tốc độ | Tự học biểu diễn liên tục, chịu nhiễu, đặt nền móng cho *variable binding* & *Wake–Sleep* | Thiếu compute/dữ liệu thời đó; dễ quên (*catastrophic forgetting*) |
| **4. ML thống kê, Bayes & RL cổ điển (1990s–2000s)** | SVM, Bayesian Networks, Graphical Models, MDP / Q-Learning / Policy Gradient (Sutton & Barto), MDL | Cực tiểu hóa rủi ro kỳ vọng + điều chuẩn, suy luận Bayes $P(h\mid d) \propto P(d\mid h)P(h)$, phương trình Bellman | Tối ưu có cơ sở xác suất, lượng hóa bất định (*calibration*), học từ thưởng–phạt | Phụ thuộc nặng đặc trưng thiết kế bằng tay (*feature engineering*) |
| **5. Deep Learning & Bộ nhớ nơ-ron (2012–2017)** | ResNet (2015), Bahdanau Attention (2014), **Pointer Networks (Vinyals 2015)**, NTM / DNC (Graves 2014/2016), **GNN / MPNN (Gilmer 2017)** | Residual $x + f(x)$, attention mềm, con trỏ copy biến động, bộ nhớ đọc–ghi ngoài, truyền tin trên đồ thị | Không cần feature tay; tách được "tính toán" khỏi "bộ nhớ" và "từ điển cố định" | RNN tuần tự khó song song hóa; NTM/DNC khó train ổn định ở quy mô lớn |
| **6. Transformer & Scaling LLM (2017–2023)** | *Attention Is All You Need* (2017), GPT-1..4, LLaMA, Claude, Gemini, DeepSeek gốc | Self-Attention $O(L^2)$, Pretrain next-token trên $10^{12}$–$10^{13}$ token → SFT → RLHF/DPO | Khả năng ngôn ngữ cực rộng, emergent skills khi đủ lớn | Đốt compute/điện năng khổng lồ, KV-cache phình $O(L)$, trọng số đóng băng (quên khi cập nhật), hay bịa, nhầm lẫn giữa *tri thức* và *tư duy* |
| **7. Kỷ nguyên Hậu-LLM: Reasoning, Memory & Cognitive AI (2024–2026)** | **TRM (2025)**, **HRM (2025)**, **Huginn (2025)**, **Gated DeltaNet (ICLR 2025)**, **Titans (2025)**, **H-Net (2025)**, **HippoRAG (2024)**, **JEPA / LCM (Meta)**, **DreamCoder / Stitch**, **MLC (*Nature* 2023)**, **GRPO / SimPO**, **CoALA**, **XGrammar** | Lặp sâu trong không gian ẩn (*latent recursion*), bộ nhớ tuyến tính $O(1)$ kiểm soát phổ, đồ thị + PPR, world model trừu tượng, nén thư viện top-down, RL kiểm chứng được | Trí thông minh **không tỷ lệ cứng với số tham số**; nghĩ sâu tùy độ khó (*System 1/2*); nhớ $O(1)$; tự học liên tục từ phản hồi đúng–sai | Chưa có "công thức công nghiệp đóng hộp" như LLM chuẩn → đòi hỏi thiết kế toán học, kiểm soát ổn định và kiểm thử cực chặt |

```mermaid
flowchart LR
    E2["Kỷ nguyên 2: Symbolic AI - Đồ thị tri thức, CFG, Logic"] --> BIN["bin (8.49M params, 8,494,172 đo thật post-Wave-2) - Cognitive Neuro-Symbolic Model"]
    E3["Kỷ nguyên 3: Connectionism - TPR Variable Binding, CLS Wake-Sleep"] --> BIN
    E4["Kỷ nguyên 4: Bayes / RL / MDL - Bellman, Calibration, Nén MDL"] --> BIN
    E5["Kỷ nguyên 5: Neural Memory & GNN - Pointer Nets, Relational Graph Attn"] --> BIN
    E7["Kỷ nguyên 7: Hậu-LLM (2024-2026) - TRM, Gated DeltaNet, Titans, HippoRAG, JEPA, Stitch, GRPO"] --> BIN
    E6["Kỷ nguyên 6: LLM Scaling - Chỉ mượn RMSNorm, SwiGLU, QK-Norm, SDPA, AMP"] -.->|"KHÔNG dùng pretrain corpus & BPE tĩnh"| BIN
```

### 1.2. Đối chiếu trực diện: LLM thương mại vs. `bin`

| Trục thiết kế | LLM chuẩn (GPT, Gemini, Claude, DeepSeek) | Kiến trúc **`bin`** |
| :--- | :--- | :--- |
| **Khởi tạo & nguồn học** | Pretrain thụ động trên hàng nghìn tỉ token web | **Blank slate** (trọng số ngẫu nhiên), học từ hạt giống nhỏ + môi trường mô phỏng + dạy/sửa tương tác |
| **Nơi chứa tri thức & từ vựng** | Nén mờ bên trong hàng tỉ trọng số mạng (trộn lẫn tri thức với tư duy) | **Tách cứng:** SQLite 4 tầng giữ từ điển, bản thể, sự thật, luật, ký ức; mạng nơ-ron chỉ giữ *thuật toán hiểu, suy luận & chọn* |
| **Từ vựng bề mặt** | BPE cố định (`32K–256K` token), `nn.Embedding` khổng lồ | **Không bảng open-vocab cố định:** thẻ đóng sinh từ Enum + Dynamic Concept Prototype + UTF-8 Byte fallback + **Entity Pointer Slots (`SLOT_0..31`)** |
| **Thêm từ mới / sự thật mới** | Phải nhét vào prompt (tốn context) hoặc finetune lại | **Tức thì ở pha Wake** (ghi SQLite, kế thừa ontology `IS_A`/`HAS_PROP`, `0` bước backward) |
| **Đơn vị suy luận** | Chuỗi token bề mặt 1D (Chain-of-Thought dài dòng, sai 1 token dễ hỏng cả chuỗi) | **Đồ thị quan hệ có kiểu (`BinGraph`)** trong **không gian ẩn liên tục `(z, y)`** độc lập ngôn ngữ (dùng chung cho EN, VI và sau này là Code AST/CFG/DFG) |
| **Mở rộng năng lực nghĩ lúc chạy** | Sinh dài thêm token theo chiều ngang ($O(L^2)$) | **Lặp sâu theo chiều dọc `r = 1..R`** trên cùng 1 khối chia sẻ trọng số + **truy xuất đồ thị đa bước** giữa các vòng lặp |
| **Bộ nhớ ngữ cảnh & VRAM** | KV-cache phình tuyến tính theo độ dài $L$ | **Phẳng $O(1)$:** Gated Delta-Rule (`64 KB` FP32 / `32 KB` BF16) + cửa sổ cục bộ `W=8` + truy xuất SQLite/PPR động |
| **Cơ chế học liên tục** | Trọng số đóng băng lúc phục vụ; finetune dễ quên | **Wake–Sleep (CLS):** Wake ghi SQLite theo độ bất ngờ (*surprise*); Sleep củng cố bằng Replay `40/40/20` + **DER++** + cổng rollback `<= 2%` |
| **Chống bịa (*Hallucination*)** | Thường đoán tiếp token có xác suất cao nhất | **Verifier Head** (`p_known, p_consistent, p_grounded`) hiệu chuẩn bằng **ECE/Brier** + phân biệt xung đột `TRANSIENT` vs `DEFINITIONAL` |
| **Ngân sách phần cứng** | Cụm H100/B200 hàng triệu USD | **1 laptop RTX 3050 6 GB (`75W`)** — `bin-base` chỉ `~16 MB` trọng số BF16 (`~160 MB` bộ nhớ tĩnh khi train) |

---

## Phần 2. Đầy đủ 10 lớp kỹ thuật bắt buộc để tạo một model AI từ con số 0

Bất kỳ model AI nghiêm túc nào (dù **không phải LLM**) muốn đi từ ý tưởng trên giấy tới model hội tụ, không `NaN`, tổng quát hóa được và chạy bền vững, đều phải hoàn thiện đủ **10 lớp** sau:

| Lớp | Vai trò bắt buộc | Trạng thái `bin` hiện tại | Cần bổ sung để đạt chuẩn |
| :-: | :--- | :--- | :--- |
| **1** | **Biểu diễn & Hình học dữ liệu** | `[ĐÃ XONG M1]` `positional` (`rope`/text, `none`/core), **`BinGraph`** (`N_E = 62` gồm `LOCKED_BY`, chống biến tùy tiện **ReCOGS**), `SemanticFrame` bijection & `embed BLOB` | Sẵn sàng nối vào `Prelude`/`Core` ở **M3** |
| **2** | **Hợp đồng Tensor & Variable Binding** | `[ĐÃ XONG M1]` `structure` (`max_entity_slots=32`, `max_oov_bytes=32`, `max_frame_depth=4`), `BinGraph.to_tensors()`/`from_tensors()`, closed-vocab suy từ Enum | **Code M3:** `DynamicConceptEncoder` + **Pointer-Generator** copy gate |
| **3** | **Môi trường, Dữ liệu & Meta-Learning** | `[ĐÃ XONG M2]` `Environment ↔ Brain` (`NL` & `CODE`), `MiniWorld` (`2–4` hop `HopChain`, `1,000+` distractors), `CurriculumGenerator` (OOD `0%` leak, MLC, `20–30%` nhiễu, calibration split) | **Code M3:** episode `50–200` lượt & bước *Dreaming* trong `formula_inducer.py` |
| **4** | **Kiến trúc Backbone (`Prelude → Core → Coda`)** | Đã khóa trong `configs/model.yaml`: RMSNorm, QK-Norm, SwiGLU, `d_head ∈ {32, 64}`, `reasoning_dropout=0`, **`dual_state_zy=true`**, **`slot_attention_iters=3`** | **Code M3:** `Prelude` + **`Slot Attention`** cạnh tranh + **Edge-Biased Graph Attn** + **Residual Scaling Init** |
| **5** | **Bộ nhớ ngắn hạn & Truy xuất đa bước** | `[ĐÃ XONG M1]` Dual-DB SQLite WAL (`embed BLOB` `fp16`), **Hybrid Vector (`0.4`) + sparse PPR (`0.6`)**, reentrant `transaction()`, `knowledge_epoch` + `schema_meta` guard | **Code M3:** `GatedDeltaMemory` (`β ∈ (0, 2)`) & `ActiveRetrievalHead` |
| **6** | **Hàm mục tiêu & Reward phân pha** | Đã khóa trong `configs/model.yaml`: `loss_stages` 4 pha (`active_ret`, `world_model`), **`dr_grpo`**, **`simpo`** (công thức chi tiết tại **Mục 4.4**) + nền **Active Inference (EFE)** | **Code M3:** cài `src/learning/losses.py` (`Dr. GRPO`, `SimPO`, `JEPA WM`, `Q_head` BCE, `EFE` clarification) |
| **7** | **Bộ máy tối ưu & Ổn định số** | Đã khóa trong `configs/model.yaml` & `src/experiment.py`: AMP `fp32/bf16`, `fused AdamW`, `betas=[0.9, 0.98]`, `WSD`, **`EMA 0.999`**, **`tbptt_steps=4`**, **`depth_sampling`** | **Code M3:** `sleep_trainer.py` (`no_grad`/`detach`, EMA warmup, tune LR **`µP`** từ `bin-nano → bin-base`; tùy chọn **Muon**) |
| **8** | **Học liên tục không quên & không chai lì (CLS)** | `[ĐÃ XONG M1 schema/API]` `teacher_logits` + `surprise_score`, `sample_replay_mix()`, `archive_*()`, `mark_correction_applied()`, cấu hình `40/40/20`, `der_pp`, `plasticity` | **Code M3:** `ContinualBackprop`, **CxG 3 tầng + MDL/Stitch** (sau này **Babble** E-graph) |
| **9** | **Hiệu chuẩn tự tin & Ràng buộc cấu trúc** | Đã khóa `verifier_thresholds` + **`conformal_alpha=0.05` (Split Conformal Prediction)** trong `configs/model.yaml` | **Code M3/M4:** đo **ECE / Brier / AURC / Conformal coverage** + **XGrammar schema mask** trong `Coda` |
| **10** | **Kiểm thử, Chẩn đoán, Đóng gói & Runtime** | `[ĐÃ XONG M0–M2]` `test_m0_env`, `test_memory_store`, `test_surface_roundtrip`, `test_mini_world`, `check_env.py`, atomic `runs/<run_id>/`, `requirements.lock` | **Code M3/M4:** `Rule-Abuse Litmus`, `Overfit-1-Batch`, ablation `B0/B1/B2/M1`, **`export_bundle.py` (`.binpkg`)**; INT8/INT4 ở Chặng 4 |

---

## Phần 3. Giải phẫu & Khắc phục triệt để 5 rủi ro / điểm nghẽn kỹ thuật

Đây là **5 lỗ hổng thật** có thể khiến `bin` thất bại ngầm nếu giữ nguyên thiết kế sơ khai ở `PLAN.md`. Mỗi rủi ro đều có **nguyên nhân toán học/ngôn ngữ**, **bài test phát hiện** và **giải pháp cụ thể tích hợp được ngay**.

### 3.1. Rủi ro 1 — Surface Frontend "làm hộ" hết phần hiểu (hệ thống luật tay trá hình)

- **Bản chất lỗi:** Nếu `en_surface.py` / `vi_surface.py` tự phân tích hết cú pháp → điền sẵn `SemanticFrame`, rồi `SurfaceRealizer` lắp câu cứng 100%, thì mạng `~8M` tham số bị giáng cấp thành **bộ chọn nhãn/slot tầm thường** trên câu sạch do `curriculum_gen.py` tự sinh. Khi người dùng gõ tự nhiên:
  - **Tỉnh lược chủ ngữ (tiếng Việt):** *"Bỏ vào hộp đỏ rồi"*, *"Ở đâu vậy?"*, *"Chưa ăn"*.
  - **Đảo ngữ / chủ–đề (*topic–comment*):** *"Cái chìa khóa ấy, Nam để trong bếp rồi"*, *"Trong hộp đỏ có con mèo"*.
  - **Đa nghĩa theo ngữ cảnh:** *"đá"* (hòn đá vs đá bóng vs nước đá), *"ăn"* (ăn cơm vs ăn ảnh vs ăn điện), *"run"* (chạy bộ vs chạy chương trình).
  - **Thiếu dấu / gõ tắt / sai chính tả:** *"con meo o dau"*, *"k biet"*, *"don t"*.
  → Bộ luật cứng **gãy ngay ở cửa vào** trước khi lõi nơ-ron kịp nhận tín hiệu.

- **Giải pháp — Kiến trúc *Neural-First Soft Surface* (gợi ý mềm, KHÔNG quyết định cứng) `[ĐỀ XUẤT NÂNG CẤP]`:**
  1. **Tầng biểu diễn kép (Byte/Char + Soft Lexicon Lattice):** Lấy cảm hứng từ **H-Net (`arXiv:2507.07955`)**, mọi câu đầu vào **luôn** được mã hóa song song qua:
     - Nhánh **UTF-8 byte/sub-span encoder** (xử lý được 100% chuỗi bất kỳ: gõ sai dấu, từ lạ, viết tắt, ký hiệu code).
     - Nhánh **Soft Lexicon Lattice** từ SQLite: thay vì cắt 1 phương án longest-match duy nhất rồi vứt phần còn lại, bộ tra từ **chỉ gắn thẻ ứng viên mềm** (kể cả khi 1 từ có nhiều nghĩa `CONCEPT_A / CONCEPT_B` hoặc 2 cách tách từ ghép chồng lấn như *"học sinh học"* → `[học sinh | học]` và `[học | sinh học]`).
  2. **Mạng `Prelude` (Comprehension Encoder + Perceiver Slot Extractor) chịu trách nhiệm *hiểu thật*:**
     - `Prelude` dùng Self-Attention (có RoPE 1D) đọc toàn bộ chuỗi token + byte + vector ứng viên mềm, tự khử nhập nhằng nghĩa từ, rồi dùng $M = 32$ *slot queries* trích xuất ra đồ thị ngữ nghĩa `BinGraph`! *(Cross-attention sang **Working Memory (`M_local` `W=8` lượt gần nhất + `S_t`)** để phục hồi thực thể tỉnh lược diễn ra ở bước kế tiếp trong `RecurrentReasoningCore`, khớp sơ đồ Mục 4.1.)*
     - Luật cứng ở Frontend **BỊ CẤM** quyết định `intent`, `predicate`, `role` hay `coreference` — luật chỉ được làm **3 việc sạch**: chuẩn hóa Unicode NFC, tra ứng viên từ điển SQLite, và kiểm tra hợp lệ hình thái khi sinh câu Nấc 1.
  3. **Nhiễu hóa tự nhiên trong `curriculum_gen.py` (từ M2):**
     - Phải trộn **20–30% câu biến thể tự nhiên** ngay từ tập train/eval: đảo ngữ *topic–comment*, tỉnh lược chủ ngữ khi đã có trong ngữ cảnh trước, từ đồng âm/đa nghĩa, bỏ dấu ngẫu nhiên một phần, thêm tiểu từ ngữ khí tiếng Việt (`à/ạ/nhỉ/nhé/đấy`).
  4. **Bài test phát hiện (*Rule-Abuse Litmus Test*):**
     - Đóng băng/ngẫu nhiên hóa trọng số mạng nơ-ron (`untrained core`) và đo accuracy trên tập eval: nếu accuracy `> 15%` trên Cấp 1–2 nghĩa là **luật tay đang ăn gian làm hộ mạng** → phải rút bớt luật.
     - Đo riêng **Natural Paraphrase / Pro-Drop / Unaccented Split** (tách khỏi câu khuôn sạch).

---

### 3.2. Rủi ro 2 — Nút thắt Multi-Hop ở `External Retriever` & giới hạn dung lượng `Gated Delta-Rule`

- **Chứng minh toán học hai giới hạn `[TÍNH TOÁN GIẢI TÍCH]`:**
  1. **Giới hạn dung lượng tuyến tính của $S_t$:** Mỗi head $h \in \{1..4\}$ của `bin-base` giữ ma trận $S_t^{(h)} \in \mathbb{R}^{64 \times 64}$ có $\text{rank}(S_t^{(h)}) \le d_h = 64$. Chỉ có thể lưu tối đa **$64$ cặp key–value trực giao hoàn toàn** mỗi head (tối đa $256$ hướng độc lập trên 4 head) mà không bị nhiễu giao thoa (*interference*). Với hệ số giữ mặc định $\alpha_t \approx \sigma(2.2) \approx 0.90$, một sự thật cũ không được nhắc lại sau $T$ bước suy giảm theo:
     $$\alpha^T: \quad 0.90^{10} \approx 0.349, \qquad 0.90^{50} \approx 5.15 \times 10^{-3}, \qquad 0.90^{100} \approx 2.66 \times 10^{-5}$$
     → `Gated Delta-Rule` **chỉ nên đóng vai bộ nhớ làm việc mượt ngắn–trung hạn** (đại từ, trạng thái lượt gần, chủ đề đang nói), **KHÔNG thể gánh truy hồi chính xác ở lượt cách xa 500–1,000**.
  2. **Giới hạn truy xuất 1 lần (*Single-Shot Retrieval*):** Với chuỗi 3-hop `key -> red_box -> kitchen -> locked_by(Nam)` nằm trong kho 5,000 facts, câu hỏi `"Can Nam open the place holding the key?"` chỉ chứa thực thể `Nam` và `key` — truy xuất top-16 theo độ tương đồng câu hỏi sẽ **bỏ sót `red_box -> kitchen`**!

- **Giải pháp 2 tầng (Graph PPR + Iterative Active Retrieval trong vòng lặp `r = 1..R`) `[ĐỀ XUẤT NÂNG CẤP]`:**
  1. **Tầng 1 — Lan truyền kích hoạt 1 bước bằng Personalized PageRank (kiểu HippoRAG, `arXiv:2405.14831`):**
     - Trước vòng `r = 1`, lấy tập thực thể trong câu hỏi + cửa sổ hội thoại tạo vector hạt giống $s \in \Delta^{N-1}$ trên đồ thị thực thể–sự thật trong SQLite (chỉ tính trên facts còn hiệu lực `valid_to_tick IS NULL` cho `TRANSIENT`).
     - Chạy 10–15 vòng lặp PPR thưa trên CPU ($< 0.5\text{ ms}$ với vài nghìn cạnh):
       $$p^{(t+1)} = (1 - \gamma) s + \gamma P^\top p^{(t)}, \qquad \gamma \in [0.5, 0.75]$$
     - Chọn Top-$K_0 = 12$ facts có điểm cao nhất để nạp vào bộ đệm $M_{\text{ext}}^{(0)}$. (Riêng bước này đã lôi được phần lớn chuỗi 2–3 hop ngắn!)
  2. **Tầng 2 — Truy xuất chủ động giữa các vòng suy luận (`ActiveRetrievalHead`, `81,665` params = `1.0%` model `bin-base`):**
     - Ở mỗi bước lặp $r \in \{1..R-1\}$, sau khi cập nhật trạng thái suy nghĩ $z_r \in \mathbb{R}^{M \times d}$, lõi tự tính **cổng cần tra cứu thêm**:
       $$g_{\text{ret}}^{(r)} = \sigma\!\left(w_{\text{ret}}^\top \text{pool}(z_r) + b_{\text{ret}}\right) \in (0, 1)$$
       và **phân phối trỏ tới slot cầu nối** (*bridge entity*, mục tiêu thiết kế ví dụ `SLOT_1 = red_box` vừa suy ra ở bước $r=1$; *giới hạn hiện hành `CR-07`: `slot_concepts` trong `BinBrain` mới ánh xạ tĩnh từ `slot_attn` bề mặt của `Prelude`, chưa tự ánh xạ thực thể trung gian mới nạp từ `fact_records`/`M_ext`*) cùng **vector truy vấn quan hệ** $q_{\text{rel}}^{(r)}$:
       $$\pi_{\text{slot}}^{(r)} = \text{softmax}\!\left(s_{\text{slot}}\,Z_r W_{\text{bridge}} \text{pool}(z_r)\right), \qquad \pi_{\text{rel}}^{(r)} = \text{softmax}\!\left(s_{\text{out}}\,W_{\text{rel}} \text{pool}(z_r)\right), \qquad s_{\text{slot}} = \begin{cases} 1/\sqrt{d} & (\text{SP}) \\ \sqrt{d_{\text{base}}}/d \in \Theta(1/d) & (\mu\text{P}) \end{cases}$$
     - Trong đó `scale_slot_logits=True` mặc định (`slot_scale` là buffer `float32` bền vững neo tại `d_base = 128`, `s_out = mup_logit_scale = 1/m` dưới µP hoặc `1` dưới SP). Khi $g_{\text{ret}}^{(r)} > \tau_{\text{ret}}$ (mặc định tối đa `max_retrieval_hops = 3` lần/lượt để chặn lặp vô hạn), hệ thống truy vấn SQLite theo thực thể cầu nối + quan hệ hàng đầu, lấy thêm $K_{\text{step}} = 4$ facts **chưa có trong bộ đệm** (tổng trần $K_{\max} = 24$), rồi nạp vào $M_{\text{ext}}^{(r)}$ cho vòng $r+1$!
     - **Cách train `ActiveRetrievalHead` không bị đứt đạo hàm:** Do truy vấn SQLite là bước rời rạc, train bằng **supervision trực tiếp** trên chuỗi hop ground-truth của Mini-World (ở `stage_1_reasoning`: BCE cho $g_{\text{ret}}^{(r)}$ + CE cho $\pi_{\text{slot}}^{(r)}, \pi_{\text{rel}}^{(r)}$), và tinh chỉnh bằng **RLVR (Dr. GRPO)** ở `stage_3_interactive` *(lưu ý: phạt nhẹ `-0.02` mỗi lần gọi truy vấn thừa hiện áp ở `_eval_metrics.py`, chưa truyền `extra_retrieval_hops` trong vòng train G4 của `_train_helpers.py`)*.

```mermaid
flowchart LR
    Q["Câu hỏi + Entities (key, Nam)"] --> PPR["PPR trên SQLite Graph (K_0 = 12 facts)"]
    PPR --> BUF["External Fact Buffer M_ext (max K_max = 24)"]
    BUF --> CORE["Recurrent Core (bước r = 1..R)"]
    CORE -->|"z_r"| GATE{"g_ret > tau_ret & hops < 3?"}
    GATE -->|"Có: bridge=red_box, rel=AT_IN"| SQL["SQLite Hop Query (+K_step = 4 facts mới)"]
    SQL --> BUF
    GATE -->|"Không: đủ dữ kiện"| HALT{"Hội tụ ||Δz|| < tol & ổn định 2 bước?"}
    HALT -->|"Chưa"| CORE
    HALT -->|"Rồi"| CODA["Verifier & Pointer-Generator Coda"]
```

---

### 3.3. Rủi ro 3 — Quá nhiều cơ chế tối ưu nhạy cảm ghép cùng lúc ở M3

- **Trạng thái đã khắc phục một phần ở M0:** [configs/model.yaml](../configs/model.yaml) đã tách sẵn `loss_stages` (4 pha) và chuyển halting mặc định từ `ponder_kl` sang `convergence`.
- **Quy trình cô lập & bật dần 5 chặng bắt buộc khi code M3 (*Staged Activation Protocol*):**

| Chặng | Cờ bật (`loss_stage` & module) | Điều kiện **BẮT BUỘC** đạt trước khi qua chặng sau |
| :---: | :--- | :--- |
| **G0 — Sanity** | Tắt Delta, tắt Halting, tắt RLVR; `R = 2` cố định | **Overfit-1-batch** (16 mẫu): train loss `< 0.01`, accuracy `100%` trong `<= 200` bước; 100% tham số có gradient hữu hạn, khác `0` |
| **G1 — `stage_0_grounding`** | `parse=1.0, reason=1.0`; `R = 4` cố định; **bật EMA (`0.999`)** | Cấp 0 `>= 98%`, Cấp 1 `>= 95%` (ID) trên cả EN & VI; `grad_norm` ổn định, không `NaN` |
| **G2 — `stage_1_reasoning`** | Bật thêm `depth_sup=0.2`, **Active Retrieval supervised**, **Depth Sampling + TBPTT** *(`dual_state_zy=true` là cờ kiến trúc bật sẵn từ init ở `G0`/`G1`)* | Cấp 2 OOD chéo ngôn ngữ `>= 90%`; Cấp 3 2–4 hop tăng rõ khi tăng `R` từ `2 → 4 → 8` |
| **G3 — `stage_2_calibration`** | Bật **`Gated Delta-Rule`**, `verifier=0.5`, hiệu chuẩn Conformal *(vòng train đặt `enable_halting=False`; dưới `convergence` có `depth_sup > 0`, trọng số `halting=0.05` bị bỏ qua)* | Associative recall `50–200` lượt vượt `B0`; Abstention `>= 90%`; **`ECE <= 0.08`**, **`Brier <= 0.12`**; `E[R]` của 3-hop `> E[R]` của 1-hop |
| **G4 — `stage_3_interactive`** | Bật **`rlvr=0.5` (Dr.GRPO)**, **`collocation=0.3` (SimPO)**, **`world_model=0.2` (JEPA)**, **Wake–Sleep + DER++** *(tái hiệu chuẩn Conformal nếu không rollback)* | Preference accuracy tăng sau `/sleep`; hồi quy Cấp 0–3 tụt **`<= 2%`** (vượt ngưỡng tự rollback) |

- **Bảng chẩn đoán nhanh khi train lệch:**

| Triệu chứng | Nguyên nhân phổ biến nhất | Chỉ số cần kiểm tra (`diagnostics`) | Cách xử lý |
| :--- | :--- | :--- | :--- |
| `loss` đứng yên ở `G0` | Sai mask padding/attention, `detach()` nhầm nhánh, hoặc bug index slot | Tỉ lệ `grad_norm` từng module, `update_ratio` | Kiểm tra unit test mask, thử `B0` trước |
| `NaN` khi tăng `R` | `beta_t` hoặc `k_t` không chuẩn hóa, residual phình phương sai, hoặc LR `recurrent_core` quá cao | `delta_state_norm`, `max(abs(h_r))`, `grad_norm` | Kiểm tra `\|k_t\|_2 = 1`, residual init scaling, hạ `lr_multipliers.recurrent_core` xuống `0.25–0.5` |
| Model dừng hết ở `R=1` hoặc kẹt `R=R_max` | Phạt bước thừa quá nặng / quá nhẹ, hoặc PonderNet collapse | `step_histogram` theo 1-hop vs 3-hop | Dùng `convergence` + `depth_sup` thay `ponder_kl`; tăng số bước cố định đầu train *(`warmup_fixed_steps` hiện chưa được đọc bởi Core/Trainer; G1 cố định `min(4, r_max_eval)`)* |
| `p_known` luôn `~0.99` dù trả lời sai | Thiếu mẫu `UNKNOWN` / mâu thuẫn trong batch hoặc RLVR thưởng sai lệch | `ECE`, `Brier`, tỉ lệ dương giả | Cân bằng 15–20% mẫu `UNKNOWN`, thêm nhãn phạt bịa `-1.0` vs từ chối đúng `+0.2` |
| Tụt điểm cấp cũ sau `/sleep` | Overfit mẫu mới `/fix`, `lr_scale` quá cao, thiếu distillation | Điểm `regression_eval` từng cấp | Tăng hệ số `DER++` (`α`), giảm `lr_scale`, giữ tỉ lệ ôn cũ `>= 20%` |

---

### 3.4. Rủi ro 4 — Độ vênh khi chuyển `SemanticFrame` (EN–VI) sang Coding Agent (Chặng 3)

- **Bản chất lỗi:** `SemanticFrame` trong `PLAN.md` có các trường gắn chặt với ngôn ngữ tự nhiên (`AGENT`, `THEME`, `LOCATION`, `tense`, `aspect`, `modality`). Sang Chặng 3 (lập trình), đối tượng tư duy là **AST node, scope biến, kiểu dữ liệu, control-flow (CFG), data-flow (DFG), call graph, stack trace và patch/diff** — nếu lõi `SharedReasonBlock` gắn cứng với schema câu tự nhiên thì phải sửa và train lại gần như toàn bộ.

- **Giải pháp — Hợp nhất bằng *Unified Typed Relational Graph (`BinGraph`)* `[ĐỀ XUẤT NÂNG CẤP]`:**
  - Định nghĩa **1 cấu trúc đồ thị tổng quát duy nhất** làm "ngôn ngữ máy nội bộ" của lõi nơ-ron `bin`:
    $$\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{m}), \qquad |\mathcal{V}| \le M = 32\text{ (hoặc } 64\text{ cho code)}$$
    - Mỗi **nút** $v_i \in \mathcal{V}$: `(slot_id, node_kind, concept_or_sym_id, attr_flags, dynamic_vec)`.
    - Mỗi **cạnh có hướng & kiểu** $e = (i, j, \tau_e) \in \mathcal{E}$: nối nút $i \to j$ với kiểu quan hệ $\tau_e \in \mathcal{T}_{\text{edge}}$.
    - **Ngữ cảnh phiên / ý định gốc** $\mathbf{g}_{\text{root}}$: `(domain_id, intent_id, query_node_mask, polarity_or_status)` *(trong `ClosedClassEmbeddings`, `domain_embed`, `intent_embed` và `node_kind_embed` tắt mặc định qua `include_unused_embeds=False` vì không đưa vào `BinCoreModel.forward()`; `intent` được dự đoán ở `Coda` và nhúng nội bộ trong `ConstructionScorer`)*.
  - **`SemanticFrame` (EN–VI) và `CodeGraph` (Chặng 3) chỉ là 2 *Domain View* (adapter ngoài)** cùng dịch hai chiều sang `BinGraph` — bảng ánh xạ:

| Khái niệm trong `BinGraph` (Lõi chung) | View Ngôn ngữ tự nhiên (`SemanticFrame`, Chặng 1–2) | View Lập trình (`CodeGraph`, Chặng 3) |
| :--- | :--- | :--- |
| **Node (`slot_id`)** | Thực thể (`cat`, `red_box`), sự kiện (`PRED:PUT`), thuộc tính (`red`), mệnh đề | Biến (`x`), hàm (`foo`), biểu thức AST, kiểu (`int`), khung stack, dòng lỗi |
| **Cạnh phân cấp / chứa** | `IS_A`, `PART_OF`, `AT_IN`, `SUB_CLAUSE` | `AST_CHILD`, `IN_SCOPE`, `SUBTYPE_OF`, `IN_MODULE` |
| **Cạnh tác động / dữ liệu** | `AGENT`, `THEME`, `PATIENT`, `SOURCE`, `GOAL`, `RECIPIENT` | `ARG_i`, `CALLS`, `READS`, `WRITES` (DFG), `RETURNS`, `ASSIGNS` |
| **Cạnh nhân quả / điều khiển** | `BECAUSE`, `IF_THEN`, `THEN`, `AND`, `BUT` | `CFG_NEXT`, `CFG_TRUE`, `CFG_FALSE`, `LOOP_BACK`, `RAISES` |
| **Cạnh trạng thái / thuộc tính** | `HAS_PROP`, `QUANTITY`, `VALUE` | `HAS_TYPE`, `DIFF_DEL`, `DIFF_ADD` *(`MUTABLE` nằm ở `ModifierFlag.MUTABLE` `1 << 25`; `CONST_VAL` chưa định nghĩa)* |
| **Modifier bits (`attr_flags`)** | `NEG`, `PAST/PRES/FUT`, `PROG/PERF`, `CAN/MUST/WANT` | `ASYNC`, `STATIC`, `OPTIONAL`, `NULLABLE`, `PURE`, `MUTABLE`, `FAILING` |
| **Query / Target (`query_mask`)** | Vai cần hỏi (`LOCATION` cho *"Where is X?"*) | Nút lỗi cần định vị, biến cần trace, AST node cần vá patch |
| **Khả năng tái sử dụng lõi** | Train lõi suy luận bắc cầu, tracking trạng thái, so sánh mâu thuẫn, biến đổi đồ thị | **Giữ nguyên 100% `SharedReasonBlock`, `Delta-Rule`, `PPR/ActiveRetrieval`, `Pointer-Generator`** — thêm `edge_type` embeddings mới (khởi tạo nhỏ) + adapter parser/AST (Tree-sitter) *(lưu ý: `int64 E_mask` hiện dùng `62/63` bit `0..61`, chỉ dư bit `62`, nên thêm `> 1` kiểu cạnh sẽ cần nới bitmask)*! |

---

### 3.5. Rủi ro 5 — `Formula Inducer` dễ dính nhiễu với tiếng Việt tự nhiên

- **Bản chất lỗi:** Tiếng Việt là **ngôn ngữ đơn lập (*analytic/isolating*)**:
  - Không chia đuôi động từ/danh từ như tiếng Anh (`eat/eats/ate` vs `ăn / đã ăn / đang ăn / sẽ ăn`).
  - Dùng dày đặc **từ ghép đa âm**, **loại từ (*classifier*: con/cái/chiếc/quả/quyển)**, **cấu trúc chủ–đề (*topic–comment*)**, **tỉnh lược chủ ngữ**, và **tiểu từ ngữ khí cuối câu (*pragmatic particles*: `à, ả, ạ, nhé, nhỉ, nha, đấy, đó, chứ, thôi, hả, đi`)**.
  - Nếu `Formula Inducer` thay từ theo kiểu `{ROLE:POS, MORPH}` của tiếng Anh, thì `"Con mèo ở trong hộp ạ"` và `"Mèo ở trong hộp đấy"` sẽ bị coi là **2 công thức khác nhau** hoặc rút ra luật hỏng (`{THEME} ở trong {LOC} ạ`).

- **Giải pháp — *Construction Grammar (`CxG`) 3 tầng* + Nén Top-Down kiểu *Stitch* (`arXiv:2211.16605`) `[ĐỀ XUẤT NÂNG CẤP]`:**
  1. **Tách *Pragmatic Wrapper* khỏi *Core Construction*:**
     ```text
     Câu đầy đủ = [Lớp mở đầu / gọi đáp] + [Khung mệnh đề lõi] + [Tiểu từ ngữ khí cuối câu]
     Ví dụ:       "Dạ,"                  + "chìa khóa ở trong hộp đỏ" + "ạ."
     ```
     → `Formula Inducer` **chỉ trừu tượng hóa phần khung mệnh đề lõi**; lớp ngữ khí/lịch sự được lưu thành bảng **Pragmatic Modifiers** gắn với vector sắc thái `z_nuance` (`polite`, `casual`, `confirm`, `soft_imperative`). *(Giới hạn hiện hành `RP-02`: `analysis.wrappers` / `nuance_vec_ref` mới lưu ở metadata và trace, chưa nối vào `src/core/`.)*
  2. **Biểu diễn mẫu theo *Construction Pattern* có slot tùy chọn (`?`) & neo hư từ:**
     - Tiếng Anh giữ ràng buộc hình thái (`{AGENT:NP, num=agree} {PRED:V, tense=T, agr=AGENT} {PATIENT:NP}`).
     - Tiếng Việt dùng **thứ tự vị trí + hư từ đánh dấu + loại từ metadata + cờ tùy chọn**:
       `[TOPIC:NP, "thì"]? [THEME:NP, cls=auto]? [TENSE_MARKER:đã|đang|sẽ]? [NEG:không|chưa]? {PRED:V|PREP} {GOAL|LOC:NP}`
     - Cho phép 2 câu chỉ khác nhau ở chủ ngữ tỉnh lược hoặc hư từ thì/thể **hội tụ về cùng 1 construction**.
  3. **Nén theo tiêu chuẩn MDL Top-Down (mượn thuật toán *Stitch*, POPL 2023):**
     - Không chỉ đếm cứng `count >= 3`! Chấm điểm ứng viên $c$ theo **độ giảm độ dài mô tả tối thiểu (*Minimum Description Length*)**:
       $$\Delta L(c) = \underbrace{\sum_{s \in \text{match}(c)} \big(\text{cost}(s) - \text{cost}(s \mid c)\big)}_{\text{Bit tiết kiệm trên tập câu đúng}} - \underbrace{\text{cost}(c)}_{\text{Độ phức tạp của luật mới}} - \lambda_{\text{amb}} \cdot \text{conflicts}(c)$$
     - Chỉ đẩy vào `induction_candidates (status = 'CANDIDATE')` khi: `match_count >= 3`, $\Delta L(c) > 0$ *(`LN-18`: `compute_mdl_gain()` hiện dùng xấp xỉ rút gọn lược bỏ chi phí mã hóa filler của open-slot trong $\text{cost}(s \mid c)$)*, và `conflicts(c) == 0` (`induce_candidates(..., store_raw_examples=False)` mặc định không lưu câu thoại thô).
     - Chuyển `CANDIDATE → VERIFIED` khi người dùng `/approve <id>` hoặc gọi `verify_candidate(..., promote_on_pass=True)` *(mặc định `promote_on_pass=False`, không tự bật `force=True`)* vượt **round-trip test `>= 95%` trên 20 tổ hợp ngẫu nhiên** (và không làm rớt `regression_eval`). Mặc định mọi đường đọc tri thức lọc `status IN ('SEED', 'VERIFIED')` (`include_candidates=False`).

---

## Phần 4. Đặc tả toán học, ma trận & hợp đồng Tensor đầy đủ cho `bin`

### 4.1. Sơ đồ kiến trúc hợp nhất & Ký hiệu chuẩn

```mermaid
flowchart TD
    IN["Đầu vào: Text EN/VI thô (hoặc Code AST ở Chặng 3)"] --> HYB["Hybrid Soft Surface (UTF-8 Bytes + Soft SQLite Lattice)"]
    HYB --> PRE["PRELUDE: Surface Comprehension Encoder (RoPE 1D, L_enc=2)"]
    PRE --> EXT["Perceiver Slot-Graph Extractor (M=32 queries -> BinGraph V, E)"]
    EXT --> CORE["CORE: Shared Dual-State Recurrent Block (z_r, y_r | r=1..R | NO RoPE)"]
    WM["Working Memory (Gated Delta-Rule S_t O(1) + W=8 turns)"] <--> CORE
    SQL["SQLite 4-Tier Store (Working / Semantic / Episodic / Procedural)"] <--> PPR["Tầng 1: PPR Graph Retrieval | Tầng 2: Active Hop Query"]
    PPR <--> CORE
    CORE --> WM_MOD["Latent World Model JEPA (z_hat = z + MLP)"]
    CORE --> HALT["Halting Gate (Convergence ||Δz|| < tol | PonderNet ablation)"]
    CORE --> VER["Verifier Head (p_known, p_consistent, p_grounded)"]
    VER -->|"pass"| CODA["CODA: Constrained Pointer-Generator Decoder + ConstructionScorer (24-d)"]
    VER -->|"p_known < tau"| ABST["Abstain / Ask Info"]
    VER -->|"p_consistent < tau"| CONF["Conflict Resolver (TRANSIENT update vs DEFINITIONAL ask)"]
    CODA --> REAL["Surface Realizer + Pragmatic Wrapper (EN Inflector / VI Particles)"]
```

**Bảng ký hiệu chuẩn (giá trị `bin-base` trong ngoặc):**
- $B$: batch size (`64` trên `rtx3050-6gb`)
- $L$: độ dài chuỗi bề mặt (`max_surface_len = 128`)
- $C_{\text{byte}}$: độ dài byte UTF-8 tối đa cho mỗi token OOV (`max_oov_bytes = 32`)
- $M$: số entity/node slot tối đa trong `BinGraph` mỗi lượt (`max_entity_slots = 32`)
- $W$: số lượt hội thoại cục bộ gần nhất (`local_window_turns = 8`)
- $K$: số fact ngoài trong bộ đệm $M_{\text{ext}}$ (`K_0 = 12`, tối đa `K_max = 24`; `16` ở bản single-shot)
- $d$: chiều ẩn chính `d_model` (`256`), $H$: `n_heads` (`4`), $d_h = d / H$: `d_head` (`64`), $d_{\text{ff}}$: chiều FFN SwiGLU (`688`)
- $d_c$: chiều vector prototype khái niệm ngoài SQLite (`concept_vec_dim = 64`), $d_b$: `oov_byte_dim` (`128`)
- $R$: số vòng suy luận (`r_max_train = 8`, `r_max_eval = 12`), $k_{\text{tbptt}}$: số vòng cuối lan truyền gradient (đề xuất `4–6`)
- $N_E$: số kiểu cạnh đóng `len(EdgeType)` = **`62`** (`0..61`, gồm `NO_EDGE`, NL, `LOCKED_BY = 61`, và Code CPG; chừa 1 bit `62` trong signed `int64` `E_mask`; ước tính thiết kế ban đầu `~48`)

### 4.2. Hợp đồng Tensor (`shape`, `dtype`, `mask`)

| Giai đoạn | Tên Tensor | Shape | Dtype (train AMP) | Mask / Ràng buộc |
| :--- | :--- | :--- | :--- | :--- |
| **Input Surface** | `surf_bytes` | `[B, L, C_byte]` | `int16` (`0..258`) | `0=PAD, 256=BOS, 257=EOS, 258=UNK` |
| **Input Surface** | `surf_mask` | `[B, L]` | `bool` | `True` = token hợp lệ, `False` = padding |
| **Soft Lattice** | `cand_concept_vecs` | `[B, L, A, d_c]` | `float32 → bf16` | `A <= 3` ứng viên khái niệm chồng lấn / đồng âm |
| **Soft Lattice** | `cand_closed_ids` | `[B, L, 4]` | `int32` | `(lang_id, pos_hint, particle_id, oov_flag)` |
| **Prelude Out** | `H_surf` | `[B, L, d]` | `bfloat16` | Có RoPE 1D; padding bị zero-out |
| **BinGraph Nodes** | `X_node` | `[B, M, d]` | `bfloat16` | `node_mask: [B, M]` (`bool`) |
| **BinGraph Edges** | `E_type` | `[B, M, M]` | `int16` | `0 = NO_EDGE`, `1..N_E-1 = EdgeType` |
| **Delta State** | `S_t` | `[B, H, d_h, d_h]` | **`float32`** *(snap: `bf16`)* | `64 KB`/phiên FP32 · `32 KB`/phiên BF16 |
| **Local Window** | `M_local` | `[B, W, d]` | `bfloat16` | `local_mask: [B, W]` (`bool`) |
| **External Facts** | `M_ext` | `[B, K, d]` | `bfloat16` | `ext_mask: [B, K]` (`bool`), mở rộng động khi active retrieval |
| **Recurrent State** | `Z_r, Y_r` | `[B, M, d]` | `bfloat16` | `Z_r` = trạng thái nghĩ ẩn, `Y_r` = đáp án đồ thị nháp |
| **Active Retrieval** | `g_ret, pi_slot, pi_rel` | `[B, 1], [B, M], [B, N_E]` | `float32` | `pi_slot` mask bằng `node_mask` trước softmax |
| **Verifier / Halt** | `p_ver, p_halt` | `[B, 3], [B, 1]` | `float32` | `(p_known, p_consistent, p_grounded) ∈ (0, 1)^3` |
| **Pointer-Gen Out** | `logits_vocab, logits_ptr, g_copy` | `[B, T_out, V_closed], [B, T_out, M+K], [B, T_out, 1]` | `float32` | Ép `grammar_mask` (`-inf` cho hành động bất hợp lệ) |

---

### 4.3. Toàn bộ công thức toán học & ma trận của các khối lõi

#### (1) Dynamic Concept Prototype & Liên hệ Tensor Product Representations (Smolensky 1990)
Với mỗi khái niệm mở $c$ lưu trong SQLite (kể cả từ vừa dạy lúc *Wake*):

$$\mathbf{e}(c) = \text{RMSNorm}\!\left(W_{\text{onto}}\!\left(\frac{1}{|\mathcal{A}(c)|}\sum_{t \in \mathcal{A}(c)} \mathbf{e}_{\text{onto}}(t)\right) + W_{\text{prop}}\!\left(\frac{1}{|\mathcal{P}(c)|}\sum_{p \in \mathcal{P}(c)} \mathbf{v}_p\right) + W_{\text{id}}\,\mathbf{v}_c\right)$$

- $W_{\text{onto}}, W_{\text{prop}}, W_{\text{id}} \in \mathbb{R}^{d \times d_c}$. Từ mới có $\mathbf{v}_c = \mathbf{0} \in \mathbb{R}^{d_c}$ nên **kế thừa ngay ngữ nghĩa tổ tiên $\mathcal{A}(c)$ và thuộc tính $\mathcal{P}(c)$ không cần train lại**. *(`concept_encoder.w_id` được giữ có chủ đích cho cột `concepts.embed` tùy chọn — `0/219` seed concept có `embed` mặc định; hiện hành `onto_embed` băm chung khóa ancestor/property qua `blake2b` vào `128` bucket.)*
- `ClosedClassEmbeddings` tắt mặc định `domain_embed`, `closed_embed.intent_embed` và `node_kind_embed` (`include_unused_embeds=False`, vì không dùng trong `BinCoreModel.forward()`), và `HaltingGate` chỉ cấp phát duy nhất head của mode đang bật (`q_head` cho `convergence` hoặc `ponder_head` cho `ponder_kl`). Gán biến slot lấy ý tưởng từ **Tensor Product Representations** của Smolensky ($\mathbf{u} = \sum_i \mathbf{f}_i \otimes \mathbf{r}_i$):

$$\mathbf{x}_i = \mathbf{e}(c_i) + \mathbf{e}_{\text{slot}}(i) + W_{\text{mod}}\,\mathbf{m}_i, \qquad i \in \{0, \dots, M-1\}$$

#### (2) Các viên gạch số học chuẩn (RMSNorm, QK-Norm, SwiGLU, RoPE)
- **RMSNorm** (với $\gamma \in \mathbb{R}^d$ khởi tạo $\mathbf{1}$, $\varepsilon = 10^{-6}$):

$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{j=1}^d x_j^2 + \varepsilon}} \odot \gamma$$

- **QK-Norm** (ổn định logit attention khi lặp sâu `1..R`): chuẩn hóa RMSNorm độc lập trên từng vector head $\hat{\mathbf{q}}_i^{(h)} = \text{RMSNorm}_Q(\mathbf{q}_i^{(h)})$, $\hat{\mathbf{k}}_j^{(h)} = \text{RMSNorm}_K(\mathbf{k}_j^{(h)})$.
- **SwiGLU** ($W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{\text{ff}} \times d}$, $W_{\text{down}} \in \mathbb{R}^{d \times d_{\text{ff}}}$, không bias):

$$\text{SwiGLU}(\mathbf{x}) = W_{\text{down}}\Big(\text{SiLU}(W_{\text{gate}}\mathbf{x}) \odot (W_{\text{up}}\mathbf{x})\Big), \qquad \text{SiLU}(u) = u \cdot \sigma(u)$$

- **RoPE 1D (áp dụng trong `Prelude` Surface Encoder và causal decoder self-attention của `PointerGeneratorCoda`, parameter-free, `base = 10000`):** Xoay từng cặp chiều $(2j, 2j+1)$ theo góc $m \theta_j$ với $\theta_j = 10000^{-2j/d_h}$ (ở `Coda` giúp phân biệt token `NODE_KIND`/`COPY_SLOT_MARKER` lặp). **Tuyệt đối KHÔNG áp vào `SharedReasonBlock`.**

#### (2b) Slot Attention cạnh tranh cho `slot_graph_extractor` (`arXiv:2006.15055`, NeurIPS 2020) `[ĐÃ KIỂM CHỨNG]`
Thay vì dùng cross-attention chuẩn (softmax theo trục token $L$ — dễ khiến 2–3 slot **cùng sụp vào 1 thực thể** như `"con mèo"` và bỏ sót `"cái hộp đỏ"`), **Slot Attention** (Locatello et al.) chuẩn hóa **softmax cạnh tranh theo trục slot $M$** qua $T_{\text{slot}} \in \{2, 3\}$ vòng lặp:

$$E = \frac{(H_{\text{surf}} W_K)(S^{(t-1)} W_Q)^\top}{\sqrt{d_s}} \in \mathbb{R}^{L \times M}, \qquad A_{ij} = \frac{\exp(E_{ij})}{\sum_{l=1}^{M} \exp(E_{il})} \cdot \mathbb{1}_{\text{mask}(i)}$$

$$\widetilde{A}_{ij} = \frac{A_{ij}}{\sum_{i'=1}^{L} A_{i'j} + \varepsilon}, \qquad U = \widetilde{A}^\top (H_{\text{surf}} W_V) \in \mathbb{R}^{M \times d_s}, \qquad S^{(t)} = \text{GRU}(U, S^{(t-1)}) + \text{MLP}\big(\text{RMSNorm}(\cdot)\big)$$

Mỗi token $i$ có tổng trọng số bằng $1$ chia cho các slot $\implies$ khi một slot đã "giành" được `"con mèo"`, nó tự ức chế các slot khác bám trùng vào cùng thực thể. *(Dưới **µP**, hệ số $1/\sqrt{d_s}$ ở `SlotAttentionExtractor` và `cand_attn` đổi sang thang neo chiều rộng cơ sở $\sqrt{d_{\text{base}}}/d = \Theta(1/d)$.)*

#### (3) Edge-Biased Relational Graph Attention (bất biến hoán vị cho `BinGraph`)
Với ma trận nút $U \in \mathbb{R}^{M \times d}$ và kiểu cạnh $e_{ij} \in \{0, \dots, N_E - 1\}$:

$$A_{ij}^{(h)} = \frac{\hat{\mathbf{q}}_i^{(h)\top} \hat{\mathbf{k}}_j^{(h)}}{\sqrt{d_h}} + b^{(h)}_{e_{ij}} + m_{ij}, \qquad \alpha_{ij}^{(h)} = \text{softmax}_j\!\left(A_{ij}^{(h)}\right)$$

$$\mathbf{o}_i^{(h)} = \sum_{j=1}^M \alpha_{ij}^{(h)}\!\left(\mathbf{v}_j^{(h)} + \mathbf{r}_{e_{ij}}\right)$$

Trong đó $b^{(h)}_{e_{ij}} \in \mathbb{R}$ là bias quan hệ theo từng head, $\mathbf{r}_{e_{ij}} \in \mathbb{R}^{d_h}$ là vector nhúng cạnh (với $\mathbf{r}_0 = \mathbf{0}$), $m_{ij} \in \{0, -\infty\}$ là padding mask. Đảo thứ tự 2 nút/fact bất kỳ $\pi$: đầu ra hoán vị đúng theo $\pi$ (**permutation-equivariant**), không tạo bias vị trí giả! *(Dưới **µP**, hệ số $1/\sqrt{d_h}$ trong toàn bộ các khối multi-head attention đổi sang $\sqrt{32}/d_h = \Theta(1/d_h)$.)*

#### (4) Gated Delta-Rule `O(1)` Working Memory + Trị riêng âm (`arXiv:2412.06464` · `arXiv:2411.12537` · `arXiv:2502.10297`) `[ĐÃ KIỂM CHỨNG]`
Với mỗi head $h \in \{1..H\}$, trạng thái $S_t^{(h)} \in \mathbb{R}^{d_h \times d_h}$ cập nhật ở **`float32`**. Khóa và truy vấn được **chuẩn hóa $L_2$**:

$$\mathbf{k}_t = \frac{\mathbf{k}'_t}{\|\mathbf{k}'_t\|_2 + \varepsilon}, \qquad \mathbf{q}_t = \frac{\mathbf{q}'_t}{\|\mathbf{q}'_t\|_2 + \varepsilon}, \qquad \alpha_t = \sigma(w_\alpha^\top \mathbf{x}_t + b_\alpha) \in (0, 1), \qquad \beta_t = \mathbf{2}\,\sigma(w_\beta^\top \mathbf{x}_t + b_\beta) \in \mathbf{(0, 2)}$$

> **Nâng cấp quan trọng từ Grazzi et al. (ICLR 2025, `arXiv:2411.12537`):** Nếu chỉ giữ $\beta_t = \sigma(\cdot) \in (0, 1)$, mọi trị riêng của toán tử chuyển đều **dương** trong $(0, \alpha_t]$ — tác giả đã **chứng minh toán học** Linear RNN độ chính xác hữu hạn với trị riêng dương **không thể giải nổi bài toán *parity* (đảo bit chẵn/lẻ)** hay đảo trạng thái rời rạc trong 1 lượt! Đổi sang **$\beta_t = 2\sigma(\cdot) \in (0, 2)$** (khởi tạo $b_\beta = -\ln 7 \approx -1.946$ để lúc đầu $\beta_0 = 0.25$ vẫn mượt) mở khóa **trị riêng âm** (phản xạ Householder có tắt dần khi $\beta_t \in (1, 2)$) với **`0` tham số tăng thêm**.

**Công thức cập nhật đối xứng chọn cho `bin`** (suy giảm trước rồi mới lấy sai số Delta):

$$S_{\text{dec}} = \alpha_t S_{t-1}, \qquad S_t = S_{\text{dec}} + \beta_t\big(\mathbf{v}_t - S_{\text{dec}}\mathbf{k}_t\big)\mathbf{k}_t^\top = S_{t-1}\,\underbrace{\alpha_t\big(I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\big)}_{M_t \in \mathbb{R}^{d_h \times d_h}} + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$$

$$\mathbf{r}_t = S_t \mathbf{q}_t \in \mathbb{R}^{d_h}$$

- **Chứng minh ổn định phổ & tránh *non-normal shear* `[TÍNH TOÁN GIẢI TÍCH]`:**
  - Vì $\|\mathbf{k}_t\|_2 = 1$: với mọi $\mathbf{u} \perp \mathbf{k}_t$, $M_t \mathbf{u} = \alpha_t \mathbf{u}$ ($d_h - 1$ trị riêng bằng $\alpha_t$); với $\mathbf{u} = \mathbf{k}_t$, $M_t \mathbf{k}_t = \alpha_t(1 - \beta_t)\mathbf{k}_t$ ($1$ trị riêng trong **$(-\alpha_t, \alpha_t)$** khi $\beta_t \in (0, 2)$).
  - Do $M_t^\top = M_t$ là **ma trận thực đối xứng (normal)**, giá trị kỳ dị bằng đúng trị tuyệt đối trị riêng: $\sigma_{\max}(M_t) = \max\big(\alpha_t,\, \alpha_t|1 - \beta_t|\big) = \alpha_t < 1$ trên **toàn khoảng $\beta_t \in (0, 2)$**!
  - **Cảnh báo:** Nếu dùng khóa xóa khác khóa ghi ($I - \beta_t \mathbf{u}_t \mathbf{k}_t^\top$ với $\mathbf{u}_t \ne \mathbf{k}_t$), $M_t$ trở thành **non-normal** — dù mọi $|\lambda_i| \le 1$, giá trị kỳ dị $\sigma_{\max}(M_t)$ vẫn có thể $> 1$ do *directional shear*, gây bùng nổ norm ở chuỗi dài! Vì vậy **`bin` bắt buộc giữ phép xóa đối xứng** dùng chung 1 vector $\mathbf{k}_t$.
  - **Mở rộng hạng $n_h$ cho state-tracking mạnh (Chặng 3 code) — *DeltaProduct* (`arXiv:2502.10297`):** Nhân $n_h = 2$ phép phản xạ Householder mỗi bước: $M_t = \alpha_t \prod_{j=1}^{n_h}(I - \beta_{t,j}\mathbf{k}_{t,j}\mathbf{k}_{t,j}^\top)$. Theo tính dưới-nhân của chuẩn phổ, $\|M_t\|_2 \le \alpha_t \prod_j \|I - \beta_{t,j}\mathbf{k}_{t,j}\mathbf{k}_{t,j}^\top\|_2 = \alpha_t < 1$ (vẫn co rút chặt!), nhưng mở rộng biểu diễn lên **mọi ngôn ngữ chính quy & hoán vị nhóm** (*theo dõi tráo biến, stack, trạng thái máy tính*).
- **Song song hóa theo khối (*Extended WY Representation*, khi chuỗi lượt $L$ dài):** Chia chuỗi thành các chunk kích thước $C$ (ví dụ $C = 32$ hoặc $64$); tích các toán tử $M_i$ trong chunk được viết lại qua ma trận tam giác dưới kích thước $C \times C$ để chạy trên Tensor Core thay vì vòng lặp Python $O(L)$:

$$S_t = S_0 \prod_{i=1}^{t} M_i + \sum_{i=1}^{t} \beta_i \mathbf{v}_i \mathbf{k}_i^\top \prod_{j=i+1}^{t} M_j$$

#### (5) Titans Surprise-with-Momentum (`arXiv:2501.00663`) cho ưu tiên Replay pha Wake `[ĐÃ KIỂM CHỨNG]`
Trong *Titans*, bộ nhớ dài hạn cập nhật theo độ bất ngờ có động lượng:

$$\mathbf{m}_t = \eta_t \mathbf{m}_{t-1} - \theta_t \nabla \ell(\mathcal{M}_{t-1}; \mathbf{x}_t), \qquad \mathcal{M}_t = \mathcal{M}_{t-1} + \mathbf{m}_t$$

Vì pha *Wake* của `bin` **không chạy backward** (tránh lag & vỡ trọng số), ta dùng **chỉ số bất ngờ không cần gradient** để chấm độ ưu tiên lưu vào `replay_buffer` trong SQLite:

$$u_t = w_1 (1 - p_{\text{known}}) + w_2 (1 - p_{\text{consistent}}) + w_3 \frac{\|\mathbf{v}_t - S_{\text{dec}}\mathbf{k}_t\|_2}{\|\mathbf{v}_t\|_2 + \varepsilon} + w_4\,\mathbb{1}_{\text{corrected}}$$

$$\tilde{u}_t = \eta \tilde{u}_{t-1} + (1 - \eta) u_t, \qquad P_{\text{sample}}(i) = \frac{(\tilde{u}_i + \varepsilon_p)^{\alpha_{\text{prio}}}}{\sum_j (\tilde{u}_j + \varepsilon_p)^{\alpha_{\text{prio}}}}$$

(với $\alpha_{\text{prio}} = 0.6$ trong `configs/model.yaml`; câu có `/fix` được nhân thêm `correction_priority_boost = 3.0`).

#### (6) Dual-State `(z, y)` Recursive Core (TRM `arXiv:2510.04871` + Huginn `arXiv:2502.05171`) `[ĐÃ KIỂM CHỨNG]`
Kế thừa **TRM** (1 mạng 2 sublayer `~7M` tham số tự sửa đáp án nháp), tách trạng thái thành **vector suy nghĩ ẩn** $Z_r \in \mathbb{R}^{M \times d}$ và **đáp án đồ thị nháp** $Y_r \in \mathbb{R}^{M \times d}$, khởi tạo $Z_0 = \mathbf{0}$, $Y_0 = \text{RMSNorm}(X_{\text{node}})$ *(trong cài đặt `SharedReasonBlock`, ngữ cảnh `wm_ctx` từ `(M_local, S_t)` chỉ cộng 1 lần vào `U_r` để tránh nhân đôi sang `Y_r`)*:

$$\begin{aligned}
U_r &= \text{RMSNorm}\!\Big(Z_{r-1} + W_{\text{inj}} X_{\text{node}} + W_y Y_{r-1} + \mathbf{e}_{\text{step}}(r)\Big) \\
Z_r &= \text{SharedReasonBlock}\!\big(U_r,\; E_{\text{type}},\; M_{\text{local}},\; M_{\text{ext}}^{(r)},\; S_t\big) \\
Y_r &= \text{SharedReasonBlock}\!\big(\text{RMSNorm}(Y_{r-1} + Z_r),\; E_{\text{type}},\; M_{\text{local}},\; M_{\text{ext}}^{(r)},\; S_t\big)
\end{aligned}$$

- **Log-Normal Poisson Depth Sampling (Huginn, `arXiv:2502.05171`):** Để model tổng quát mượt từ `r_max_train = 8` lên `r_max_eval = 12+`, lúc train lấy mẫu độ sâu $R_{\text{step}}$ ngẫu nhiên (kẹp vào $[1, R_{\max}]$; lúc **eval**, `SharedReasonBlock` kẹp chỉ số $\mathbf{e}_{\text{step}}(r)$ tại `r_max_train - 1` qua buffer `long` bền vững `_r_max_train` để tránh đọc hàng chưa train):

$$\tau \sim \mathcal{N}\!\left(\log(\bar{r}) - \tfrac{1}{2}\sigma^2,\; \sigma^2\right), \qquad R_{\text{step}} \sim \text{Poisson}(e^\tau) + 1 \qquad (\mathbb{E}[R_{\text{step}}] = \bar{r} + 1)$$

- **Truncated BPTT + `no_grad()` / `.detach()` (giữ VRAM phẳng & tránh nổ gradient):** Chạy $R_{\text{step}} - k$ vòng đầu trong `torch.no_grad()` để cải thiện $(Z, Y)$ gần như miễn phí bộ nhớ, chỉ bật autograd cho **`k` vòng cuối** (với `bin-base`: `k = 4..6`), rồi `.detach()` khi chuyển sang chu kỳ supervision kế tiếp:

```python
with torch.no_grad():
    for r in range(1, max(1, R_step - k + 1)):
        Z, Y = reason_step(X, Y, Z, r, mem)
Z, Y = Z.detach(), Y.detach()
for r in range(max(1, R_step - k + 1), R_step + 1):
    Z, Y = reason_step(X, Y, Z, r, mem)
```

- **Tiêu chí dừng sớm:**
  - `mode = "convergence"` *(mặc định)*: dừng tại bước $r \ge 2$ nếu $\delta_r = \frac{\|Z_r - Z_{r-1}\|_F}{\|Z_r\|_F + \varepsilon} < \text{tol}$ (`0.02`) **và** $\hat{q}_r = \sigma(w_q^\top \text{pool}(Y_r)) \ge 0.5$ ổn định qua `stability_steps = 2` bước liên tiếp.
  - `mode = "ponder_kl"` *(ablation)*: $\lambda_r = \sigma(w_h^\top \text{pool}(Z_r) + b_h)$, $p_r = \lambda_r \prod_{j < r}(1 - \lambda_j)$, phạt $\text{KL}(p \,\|\, \text{Geom}(\lambda_p))$. *(`HaltingGate` chỉ cấp phát head của mode đang bật: `q_head` hoặc `ponder_head`.)*

#### (7) Personalized PageRank (HippoRAG, `arXiv:2405.14831`) `[ĐÃ KIỂM CHỨNG]`
Với đồ thị `semantic_facts` hiện hành gồm $N$ thực thể, ma trận kề có trọng số $A \in \mathbb{R}_{\ge 0}^{N \times N}$, ma trận chuyển hàng ngẫu nhiên $P = D^{-1} A$ (nút cụt teleport về hạt giống $s \in \Delta^{N-1}$), hệ số tắt dần $\gamma \in (0, 1)$:

$$p^{(t+1)} = (1 - \gamma) s + \gamma P^\top p^{(t)}, \qquad p^* = (1 - \gamma)\sum_{k=0}^{\infty} \gamma^k (P^\top)^k s$$

- **Tốc độ hội tụ `[TÍNH TOÁN GIẢI TÍCH]`:** Vì $\|P^\top\|_1 = 1$, $\|p^{(t)} - p^*\|_1 \le \gamma^t \|p^{(0)} - p^*\|_1$. Với $\gamma = 0.5$ và $t = 15$ vòng, sai số $L_1 < 3.1 \times 10^{-5}$. Chi phí mỗi vòng $O(|E|)$ (với `5,000` cạnh chỉ `~75,000` phép tính, `< 0.5 ms` trên CPU i5-13420H).

#### (8) Latent World Model kiểu JEPA (LeCun 2022)
Dự đoán sự biến đổi trạng thái thế giới (Mini-World / trạng thái biến code) **trong không gian ẩn**, có chủ đích dùng **EMA target encoder + stop-gradient (`sg`) + `L2Norm`** để chống *representation collapse* (không dùng VICReg/SIGReg; cài đặt `LatentWorldModel` áp thêm `norm_in(z_t)` và `norm_out(...)`, khớp `528,896` params ở Mục 4.6):

$$\hat{\mathbf{z}}_{t+1} = \mathbf{z}_t + W_2\,\text{SiLU}\!\big(W_1 [\mathbf{z}_t ; \mathbf{a}_t]\big), \qquad \mathcal{L}_{\text{WM}} = \left\|\text{L2Norm}(\hat{\mathbf{z}}_{t+1}) - \text{sg}\big(\text{L2Norm}(\mathbf{z}^{\text{EMA}}_{t+1})\big)\right\|_2^2$$

#### (9) Pointer-Generator Attention + Grammar-Constrained Masking (Vinyals 2015 · XGrammar `arXiv:2411.15100`)
Tại mỗi bước giải mã $t$ của `Coda` với trạng thái giải mã $\mathbf{d}_t \in \mathbb{R}^d$ và tập ứng viên nguồn $C = [Y_R ; M_{\text{ext}}] \in \mathbb{R}^{(M+K) \times d}$:

$$\mathbf{u}_t^{\text{vocab}} = W_{\text{vocab}}\mathbf{d}_t + \mathbf{m}_{\text{cfg}}^{\text{vocab}}(t), \qquad \mathbf{u}_t^{\text{ptr}} = \frac{C W_{\text{ptr}} \mathbf{d}_t}{\sqrt{d}} + \mathbf{m}_{\text{cfg}}^{\text{ptr}}(t)$$

$$g_{\text{copy}}(t) = \sigma\!\big(w_g^\top [\mathbf{d}_t ; \mathbf{c}_t] + b_g\big), \qquad P(y_t) = \big(1 - g_{\text{copy}}(t)\big)\text{softmax}(\mathbf{u}_t^{\text{vocab}}) \;\oplus\; g_{\text{copy}}(t)\text{softmax}(\mathbf{u}_t^{\text{ptr}})$$

Mask văn phạm $\mathbf{m}_{\text{cfg}}(t) \in \{0, -\infty\}$ ép đầu ra **100% đúng schema `BinGraph` / `SemanticFrame`** (dưới µP, `u_t^{ptr}` đổi $1/\sqrt{d}$ sang `ptr_scale` = $\sqrt{d_{\text{base}}}/d \in \Theta(1/d)$ với `w_ptr` gắn `hidden_linear`). Kế tiếp, **`ConstructionScorer`** (`src/core/coda.py`, `DEFAULT_FEAT_DIM = 24`) xếp hạng construction từ SQLite bằng vector **`24-d`** (`8` đặc trưng cơ sở: `priority`, `mdl_gain`, `usage_count`, `is_active`, `is_candidate`, `lang_match`, `intent_match`, `collocation_score` + `8` đặc trưng cấu trúc: `req_cov`, `miss_req`, `role_jacc`, `extra_unm`, `pred_match`, `has_neg_elem`, `has_prep_elem`, `pat_len_norm` + `8` đặc trưng băm `blake2b` định danh `construction_id` xác định), tính điểm `score_head(SiLU(feat_h + ctx)) + (feat_h · ctx) * dot_scale` với tương tác song tuyến chia thang µP `dot_scale = sqrt(mup_logit_scale / hidden_dim)` *(`collocation_scores` tùy chọn, mặc định `0.0` khi không truyền)*.

---

### 4.4. Công thức đầy đủ các Hàm mất mát, Reward & Hiệu chuẩn

1. **Supervised Parse & Reason ($\mathcal{L}_{\text{parse}}, \mathcal{L}_{\text{reason}}$):** Cross-Entropy chuẩn trên nút, kiểu cạnh (`E_type`), ý định, phân cực và phân phối Pointer-Generator $P(y_t)$.
2. **Depth / Halting Supervision ($\mathcal{L}_{\text{depth}}$):** Với số hop ground-truth $h^* \in [1, R_{\max}]$ trong Mini-World, gán nhãn nhị phân $c_r = \mathbb{1}(r \ge h^* \land \hat{y}_r = y^*)$ và tối ưu BCE trên đầu `Q_head` $\hat{q}_r$ *(`NEW-DOC-03`: trong `scripts/_train_helpers.py`, nhãn nhị phân detach `step_correct` hiện được đánh giá từ dự đoán bước cuối `Y_R` rồi broadcast cho cả `k` bước TBPTT)*:
   $$\mathcal{L}_{\text{depth}} = \frac{1}{k}\sum_{r} \text{BCE}(\hat{q}_r, c_r)$$
3. **Verifier Calibration ($\mathcal{L}_{\text{verifier}}$):** Multi-label BCE cho $(p_{\text{known}}, p_{\text{consistent}}, p_{\text{grounded}})$:
   $$\mathcal{L}_{\text{verifier}} = \text{BCE}(p_{\text{known}}, y_{\text{know}}) + \text{BCE}(p_{\text{consistent}}, y_{\text{cons}}) + \text{BCE}(p_{\text{grounded}}, y_{\text{grnd}})$$
4. **RLVR bằng Dr. GRPO — sửa 2 thiên lệch của GRPO (`arXiv:2402.03300` · `arXiv:2503.20783`, COLM 2025) `[ĐÃ KIỂM CHỨNG]`:**
   Liu et al. (2025) chứng minh GRPO chuẩn có **2 thiên lệch ẩn**: (a) chia cho $|o_i|$ làm **câu sai dài dòng bị phạt nhẹ hơn trên mỗi token** (khuyến khích nói dài khi bí), và (b) chia cho $\sigma_r$ làm **nổ gradient / thổi phồng bài dễ hoặc bất khả thi** khi nhóm đồng điểm. **Dr. GRPO** bỏ cả hai mẫu số đó, dùng hằng số $L_{\text{const}}$ và lợi thế không chia $\sigma_r$:
   $$\hat{A}_i = r_i - \frac{1}{G}\sum_{j=1}^G r_j$$
   $$\mathcal{L}_{\text{Dr.GRPO}}(\theta) = -\frac{1}{G \cdot L_{\text{const}}}\sum_{i=1}^G \sum_{t=1}^{|o_i|}\left[\min\!\Big(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\Big) - \beta_{\text{KL}}\,\widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})\right]$$
   trong đó $\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$, $\widehat{D}_{\text{KL}} = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$, và $r_i \in \{-1.0, -0.3, +0.2, +1.0\} - 0.01\,R_i$. *(`NEW-DOC-05`/`LN-19`: vòng train G4 trong `scripts/_train_helpers.py` hiện để `l_const=None` [dùng `T_batch` động], dùng reward liên tục tuyến tính, truyền `ref_logp=None` [`KL=0`] và `old_logp=logp.detach()` [`ratio ≡ 1`], `extra_step_penalty` hằng theo nhóm và chưa truyền `-0.02` truy vấn thừa.)*
5. **Collocation / Preference Ranking bằng SimPO *reference-free* (`arXiv:2405.14734`) `[ĐÃ KIỂM CHỨNG]`:** Dùng trực tiếp cặp `(y_w = câu người dùng /fix, y_l = câu bin sinh ra)` mà **KHÔNG cần giữ model tham chiếu $\pi_{\text{ref}}$ trong VRAM** *(`NEW-DOC-06`: G4 `train_curriculum.py` và proxy `/sleep` hiện chạy `simpo_loss` trên 1 logit vô hướng chọn ID construction — `gold_cx` vs hard-negative, `|y_w|=|y_l|=1`)*:
   $$\mathcal{L}_{\text{SimPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log\sigma\!\left(\frac{\beta}{|y_w|}\log\pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|}\log\pi_\theta(y_l \mid x) - \gamma\right)\right]$$
6. **Chống quên lúc Sleep bằng DER++ (`arXiv:2004.07211`) `[ĐÃ KIỂM CHỨNG]`:** Lưu kèm logits cũ $z = h_{\theta_{\text{old}}}(x)$ trong bảng `replay_buffer` của SQLite:
   $$\mathcal{L}_{\text{DER++}} = \mathcal{L}_{\text{current}} + \alpha_{\text{der}}\,\mathbb{E}_{(x, y, z)\sim \mathcal{M}}\!\left[\|z - h_\theta(x)\|_2^2\right] + \beta_{\text{der}}\,\mathbb{E}_{(x, y, z)\sim \mathcal{M}}\!\left[\ell\big(y, f_\theta(x)\big)\right]$$
7. **Quyết định hỏi lại / truy xuất chủ động theo Active Inference — Expected Free Energy (Friston) `[ĐÃ KIỂM CHỨNG]`:** Thống nhất 2 hành vi *"trả lời đúng mục tiêu"* và *"chủ động hỏi nghĩa từ lạ / tra thêm SQLite"* trong **1 hàm mục tiêu duy nhất** $G(\pi)$:
   $$G(\pi) = -\underbrace{\mathbb{E}_{Q[o_\tau, s_\tau \mid \pi]}\!\Big[D_{\text{KL}}\big(Q(s_\tau \mid o_\tau, \pi) \,\|\, Q(s_\tau \mid \pi)\big)\Big]}_{\text{Epistemic Value (Information Gain — hỏi / tra cứu)}} - \underbrace{\mathbb{E}_{Q[o_\tau \mid \pi]}\!\big[\ln P(o_\tau)\big]}_{\text{Pragmatic Value (đáp đúng mục tiêu)}}$$
   *(Thiết kế đích: khi độ bất định cao, hạng tử Epistemic đẩy agent hỏi làm rõ hoặc kích hoạt `ActiveRetrievalHead`. Lưu ý `NEW-DOC-07`: `score_action_efe`/`compute_efe` hiện là helper chưa có caller trong `src/`/`scripts/`; `chat.py` chạy heuristic `decide_epistemic_action` để ghi `trace["epistemic_action"]`, đồng bộ với `verifier_decision` khi abstain, còn quyết định trả lời/từ chối thuộc `VerifierHead.decide_action`.)*
8. **Hiệu chuẩn tự tin & Conformal Prediction (`arXiv:2107.07511`) `[ĐÃ KIỂM CHỨNG]`:**
   - Thước đo đánh giá:
     $$\text{Brier} = \frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2, \qquad \text{ECE} = \sum_{m=1}^{M_{\text{bin}}} \frac{|B_m|}{N}\big|\text{acc}(B_m) - \text{conf}(B_m)\big|$$
   - **Thay ngưỡng đoán tay `p_known_min = 0.55` bằng *Split Conformal Prediction*:** Trên tập hiệu chuẩn độc lập $n$ mẫu (`200–500` câu Mini-World + `UNKNOWN`) với điểm bất tương thích $s_i = 1 - \hat{p}(y_i \mid x_i)$ và mức sai số chấp nhận $\alpha$ (ví dụ $\alpha = 0.05$):
     $$\hat{q}_{1-\alpha} = \text{Quantile}_{\lceil (n+1)(1-\alpha)\rceil / n}\big(\{s_1, \dots, s_n\}\big), \qquad \mathcal{C}(x) = \big\{y : 1 - \hat{p}(y \mid x) \le \hat{q}_{1-\alpha}\big\}$$
     Đảm bảo **không cần giả định phân phối**: $\mathbb{P}(Y \in \mathcal{C}(X)) \ge 1 - \alpha$. Quy tắc từ chối: **chỉ trả lời thẳng khi $|\mathcal{C}(x)| = 1$**; từ chối (`ABSTAIN`) khi $|\mathcal{C}(x)| = 0$ (chưa biết) hoặc hỏi làm rõ khi $|\mathcal{C}(x)| > 1$ (mơ hồ/đa nghĩa)! *(`NEW-DOC-10`: ở nhánh nhị phân `p_known`, khi tin cậy là `UNKNOWN` — tập thật `{UNKNOWN}` — `VerifierHead.decide_action` trả `action="abstain"` kèm telemetry `conformal_set_size = 0`, gộp chung với `∅`.)*

---

### 4.5. Khởi tạo trọng số, EMA, Lịch WSD & Optimizer (AdamW vs. Muon)

- **Residual Projection Scaling Init:** Mọi lớp linear khởi tạo $\mathcal{N}(0, \sigma_0^2)$ với $\sigma_0 = 0.02$ (hoặc $1/\sqrt{d_{\text{in}}}$). Riêng lớp chiếu ra vào nhánh residual (`W_o` của attention và `W_down` của SwiGLU) chia thang theo chiều sâu hiệu dụng $N_{\text{eff}} = L_{\text{enc}} + \bar{r} \cdot L_{\text{core}}$:
  $$\sigma_{\text{proj}} = \frac{\sigma_0}{\sqrt{2\,N_{\text{eff}}}}$$
  Riêng cổng Delta-Rule khởi tạo bias $b_\alpha = +2.2$ ($\alpha_0 \approx 0.90$) và $b_\beta = -\ln 7 \approx -1.946$ (khi dùng $\beta_t = 2\sigma(\cdot) \in (0, 2)$ để $\beta_0 = 0.25$).
- **µP — *Maximal Update Parameterization* (`arXiv:2203.03466`, Yang et al.) `[ĐÃ KIỂM CHỨNG]`:** Giúp **tune LR trên `bin-nano` (`d_base=128`, `d_head_base=32`) rồi chuyển *zero-shot* sang `bin-base/small/medium`** với tỉ lệ chiều rộng $m = d / d_{\text{base}}$ dưới **AdamW** (mọi hệ số scale đều lưu trong persistent `float32` buffers qua `MupScaleBufferMixin` / `set_mup_attention_scale`, bảo toàn qua `state_dict`):
  - Embedding / lớp đầu vào (`input_proj`), `slot_init` và mọi tham số 1D (`RMSNorm`/bias): `lr_mult = 1.0` ($\Theta(1)$), init $\Theta(1)$ (`sigma_0 = 0.02`).
  - Lớp linear ẩn 2D+ (`Q, K, V, O, SwiGLU`, cùng `w_ptr` & `bridge_proj` gắn `hidden_linear`): init variance $\Theta(1/\text{fan\_in})$, **AdamW `lr_mult = 1/m` ($\Theta(1/m)$)** (`1.2e-3` ở `d=128` $\to$ `6.0e-4` ở `256`, `4.0e-4` ở `384`, `3.0e-4` ở `512`). Thang tích vô hướng neo chiều rộng cơ sở (`mup_dot_scale`, buffer `float32` bền vững): **multi-head attention** dùng $\sqrt{32}/d_h \in \Theta(1/d_h)$ (SP: $1/\sqrt{d_h}$); **bilinear/slot attention** toàn chiều `d` (`SlotAttentionExtractor`, `cand_attn`, `PointerGeneratorCoda.ptr_scale`, `ActiveRetrievalHead.slot_scale`) dùng $\sqrt{d_{\text{base}}}/d \in \Theta(1/d)$ (SP: $1/\sqrt{d}$).
  - Lớp đầu ra / Readout head (**không chia kép `1/m`**): giữ **`lr_mult = 1.0`** trong `build_mup_lr_multipliers` và áp **`mup_logit_scale = 1/m`** (persistent `float32` buffer trên 7 module readout) lên `x @ W.T` **trước khi cộng bias** bên trong `linear_f32` (tắt `autocast`). *(`zero_init_readout` chỉ đưa logit bước 0 về `0`, không thay thế được chia thang `1/m` sau step 1 dưới AdamW.)*
- **Chống *Loss of Plasticity* khi học liên tục (`Dohare, Sutton et al., Nature 2024` · `Ash & Adams, NeurIPS 2020`) `[ĐÃ KIỂM CHỨNG]`:**
  - *DER++* chỉ chống **quên cái cũ** (*catastrophic forgetting*), **không** chống được **chai lì mất khả năng học cái mới** (*loss of plasticity*) sau hàng trăm chu kỳ `/sleep`.
  - **Continual Backpropagation** (áp trên lớp ẩn SwiGLU FFN trong pha Sleep): theo dõi độ hữu dụng $u_j \leftarrow \eta u_j + (1 - \eta)|h_j|\cdot\|W_{\text{down},:,j}\|_1$; định kỳ tái khởi tạo tỷ lệ rất nhỏ $\rho \in [10^{-4}, 5\times 10^{-3}]$ nơ-ron trưởng thành có $u_j$ thấp nhất dưới `@torch.no_grad()`, **đặt cột ra $W_{\text{down},:,j} = \mathbf{0}$** và đồng bộ lát thay thế sang `EMAModel.shadow` (gồm các alias tied) để không làm giật dự đoán cũ.
  - **Shrink & Perturb** (tùy chọn trước `/sleep deep`): $\theta \leftarrow \lambda_s \theta + \lambda_p \theta_{\text{init}}$ (với $\lambda_s \approx 0.995, \lambda_p \approx 0.005$; bỏ qua tham số đóng băng `requires_grad=False` và module/param gắn `should_skip_init`) rồi củng cố lại bằng DER++.
- **EMA Weights (bài học cốt lõi từ TRM `arXiv:2510.04871`):** Trên model nhỏ `~8.49M` học dữ liệu ít, lưu 1 bản sao bóng `FP32` (**`32.40 MiB`** cho `bin-base` post-Wave-2; M3 gốc `32.43 MiB`, ước tính tiền-M3 `31.9 MB`) cập nhật sau mỗi step (kèm warmup để đầu train không bị kéo về trọng số ngẫu nhiên):
  $$\mu_t = \min\!\left(\mu,\; \frac{1 + t}{10 + t}\right), \qquad \theta_{\text{EMA}} \leftarrow \mu_t\,\theta_{\text{EMA}} + (1 - \mu_t)\,\theta \qquad (\mu = 0.999)$$
  Dùng $\theta_{\text{EMA}}$ cho **eval, chat, regression gate và target encoder của JEPA World Model**.
- **Lịch LR `WSD` (*Warmup–Stable–Decay*, hợp học liên tục Wake–Sleep):** Với warmup $W$, tổng bước $S$, đuôi giảm $D = \lfloor \rho_d S \rfloor$:
  $$\eta(t) = \begin{cases} \eta_{\max} \cdot \dfrac{t}{W} & 0 \le t \le W \\[6pt] \eta_{\max} & W < t \le S - D \\[6pt] \eta_{\min} + (\eta_{\max} - \eta_{\min}) \cdot \dfrac{S - t}{D} & S - D < t \le S \end{cases}$$
  *(Checkpoint Wake–Sleep luôn lưu thêm mốc cuối pha Stable để phiên học sau nối tiếp không cần reset cosine.)*
- **Optimizer mặc định vs. nâng cấp:**
  - *Mặc định M3 (an toàn, đã khóa trong [configs/model.yaml](../configs/model.yaml)):* `AdamW(fused=True, lr=6e-4, betas=(0.9, 0.98), weight_decay=0.01)` — tắt weight decay cho RMSNorm/bias/embeddings, nhân LR `0.5×` cho `recurrent_core`.
  - *Thử nghiệm nâng cấp tương lai — **Hybrid Muon + AdamW** `[ĐÃ KIỂM CHỨNG]`* *(chưa cài trong runtime; `"muon"` đã bị gỡ khỏi `VALID_OPTIMIZERS = {"adamw", "adam", "sgd"}` trong `src/config.py` per `LN-12`)*: Dùng **Muon** trực giao hóa ma trận momentum 2D $G \in \mathbb{R}^{m \times n}$ của các lớp linear ẩn bằng **Newton-Schulz bậc 5** ($5$ vòng lặp, chuẩn hóa $X_0 = G / (\|G\|_F + \varepsilon)$, xoay chuyển vị nếu $m > n$):
    $$A_k = X_k X_k^\top, \qquad B_k = b A_k + c A_k^2, \qquad X_{k+1} = a X_k + B_k X_k$$
    với bộ hệ số tối ưu của Keller Jordan: **`a = 3.4445, b = -4.7750, c = 2.0315`** (giữ AdamW cho embeddings, RMSNorm và các head 1D/output).

---

### 4.6. Ngân sách tham số, VRAM & Độ phức tạp tính toán `[ĐÃ ĐO — sum(p.numel())]`

*(Cập nhật ngày `2026-12-09` post-Wave-2 `a9a6025` bằng `BinCoreModel.parameter_breakdown()` / `measure_variant_budgets()` trên `torch.device("meta")` và `scripts/benchmark_vram.py` trên RTX 3050 6 GB. Mốc M3 tiền-Wave-1/2: `bin-base M1 = 8,501,085` [`+6,913` so với post-Wave-2 do tắt `domain/intent/node_kind_embed` `-7,680`, tắt head inactive `HaltingGate` `-257`, và tăng `ConstructionScorer` lên 24-d `+1,024`]; ước tính giải tích ban đầu ở `N_E=48`: `8,370,432`.)*

#### Cơ cấu chi tiết **`bin-base` `M1`** (`d=256, H=4, d_h=64, d_ff=688, L_enc=2, L_core=2, N_E=62` gồm `LOCKED_BY`):

| Module | Tham số `[ĐÃ ĐO]` | Tỷ trọng | Vai trò |
| :--- | ---: | ---: | :--- |
| `closed_embed_and_concept_proj` | `151,040` | `1.8%` | Thẻ đóng Enum (`43,776`, tắt 3 embed chưa dùng) + `DynamicConceptEncoder` (`w_id` giữ tùy chọn) + `FactEncoder` |
| `byte_oov_encoder` | `164,736` | `1.9%` | Bộ mã hóa UTF-8 byte (`d_b=128`, chịu lỗi gõ/OOV/từ mới) |
| `prelude_surface_encoder` | `1,582,592` | `18.6%` | 2 layer MHA (RoPE 1D) + SwiGLU đọc text & Soft Lexicon Lattice |
| `slot_graph_extractor` | `817,537` | `9.6%` | Slot Attention (`M=32` queries) + dự đoán cạnh rút ra `BinGraph` |
| `working_memory_delta` | `526,984` | `6.2%` | Gated Delta-Rule `O(1)` + Cross-Attn cửa sổ `W=8` lượt |
| `recurrent_core_shared` | `2,255,856` | `26.6%` | 2 sublayer lặp chung (Edge-Biased Attn + Ext Cross-Attn + SwiGLU + `(z,y)` inj) |
| `active_retrieval_head` | `81,665` | `1.0%` | Cổng `g_ret` + trỏ slot cầu nối + truy vấn quan hệ giữa vòng lặp |
| `latent_world_model` | `528,896` | `6.2%` | Bộ dự đoán biến đổi trạng thái ẩn kiểu JEPA |
| `coda_decoder_and_heads` | `2,384,866` | `28.1%` | 2 sublayer Pointer-Generator + Halting (head active) + Verifier + ConstructionScorer (24-d) |
| **TỔNG `bin-base` `M1`** | **`8,494,172`** | **`100.0%`** | **`16.20 MiB` (BF16) · `32.40 MiB` (FP32) · `162.01 MiB` tĩnh train** |

*(Đối chiếu công bằng post-Wave-2 `a9a6025`, tách `world_model_d_ff_override` nên `b2_wm_diff = 0` trên cả 5 preset — `bin-base`: `B0 = 8,482,895` (`-0.133%`), `B1 = 8,501,591` (`+0.087%`), `B2 = 8,500,052` (`+0.069%`); `bin-nano`: `M1 = 1,745,668`, `B0 = 1,748,215` (`+0.146%`), `B1 = 1,747,327` (`+0.095%`), `B2 = 1,746,556` (`+0.051%`). Toàn bộ `B0/B1/B2` lệch **`<= 0.146%`** vs `M1`.)*

#### So sánh toàn bộ 5 preset trong `configs/model.yaml` `[ĐÃ ĐO]`:

| Preset | `(d, H×d_h, d_ff)` | Tổng tham số `M1` | Lệch max `B0/B1/B2` | Trọng số BF16 | Tĩnh train (`W+G+AdamW+EMA`, FP32) | Trạng thái `S_t` (`FP32` / `BF16` snap) | Khả thi trên RTX 3050 6 GB (`6002 MiB` trống) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `bin-nano` | `(128, 4×32, 352)` | `1,745,668` | `0.146%` | `3.33 MiB` | `33.30 MiB` | `16 KB / 8 KB` | CPU / CI siêu nhanh |
| `bin-tiny` | `(192, 6×32, 512)` | `4,809,864` | `0.064%` | `9.17 MiB` | `91.74 MiB` | `24 KB / 12 KB` | Smoke GPU rất nhẹ |
| **`bin-base`** | **`(256, 4×64, 688)`** | **`8,494,172`** | **`0.133%`** | **`16.20 MiB`** | **`162.01 MiB`** | **`64 KB / 32 KB`** | **Chính (`B=64×1`, peak BF16 `2,795.58 MiB`)** |
| `bin-small` | `(384, 6×64, 1024)` | `18,634,104` | `0.033%` | `35.54 MiB` | `355.42 MiB` | `96 KB / 48 KB` | Tốt (dự kiến `grad_ckpt=true`, *chưa nối*) |
| `bin-medium` | `(512, 8×64, 1376)` | `44,613,412` | `0.056%` | `85.09 MiB` | `850.93 MiB` | `128 KB / 64 KB` | Cần `grad_ckpt` *(chưa nối)* + giảm batch hoặc GPU `12+ GB` |

#### Xác nhận VRAM & độ trễ thực tế trên RTX 3050 6 GB (`bin-base` `M1`) `[ĐÃ ĐO — 2026-12-09]`:
- **Suy luận `O(1)` (`10 → 100 → 500 → 1,000` lượt liên tục, `L=128, W=8, K=24, E[R]=12.00`, bản tiền-Wave-1/2 `8,501,085` params):** Steady VRAM **`40.76 MiB`**, window & cumulative peak **`49.47 MiB` (`0.0483 GiB <= 2.0 GB`)**, reserved **`56.00 MiB`** — tăng trưởng `10 → 1,000` lượt **`+0.000 MiB`**, `||S_t||_F` hữu hạn (`3.670 → 3.864`); tốc độ trên GPU độc chiếm `319.25 / 306.80 / 303.80 / 303.04 ms/turn` (`3.30 turns/s`; *lần đo nền `2026-12-08` có tải đa tiến trình `~9.1 W` là `1,042.37 / 1,081.04 / 955.91 / 1,039.96 ms/turn`*).
- **Bước train BF16 (`B=64 × L=128, R=8 / TBPTT k=4, K=12`, core forward+backward+fused AdamW+EMA):** M3 peak **`2,789.18 MiB`**; M4 `scripts/benchmark_vram.py` GPU độc chiếm `2026-12-09` peak **`2,795.58 MiB` (`2.7301 GiB <= 5.0 GB`)**, reserved **`3,214.00 MiB`**, post-step steady **`159.45 MiB`**, **`564.85 ms/step`** (`113.3 samples/s`; full `G0→G4` `M1` peak **`4,837.57 MiB`**; *lần đo nền `2026-12-08` trước đó: `2,794.58 MiB / 1,278.54 ms/step`*).

#### Độ phức tạp thời gian & bộ nhớ theo kích thước bài toán:
- **Prelude (1 lần/lượt):** $O(L^2 d + L d d_{\text{ff}})$ — với $L \le 128$ cực nhỏ.
- **Working Memory `S_t` (sau $T_{\text{hist}}$ lượt hội thoại):** Thời gian $O(H d_h^2)$ mỗi lượt, **VRAM $O(H d_h^2) = O(1)$ độc lập hoàn toàn với $T_{\text{hist}}$!**
- **PPR trên SQLite Graph:** $O(t_{\text{ppr}} |E|)$ trên CPU (`0` VRAM GPU).
- **Recurrent Core ($R$ vòng, TBPTT $k$ vòng cuối):**
  - Thời gian forward: $O\!\big(R \cdot (M^2 d + M K d + M d d_{\text{ff}})\big)$ (với $M = 32, K \le 24$, tăng $R$ rất rẻ!).
  - VRAM activation backward: **$O(k \cdot M d)$ — độc lập với tổng độ sâu $R$ nhờ `torch.no_grad()` + `.detach()`!**

---

## Phần 5. Bằng chứng phản biện, Giới hạn lý thuyết & Thẩm định độ khả thi của `bin` `[ĐÃ KIỂM CHỨNG]`

Để **không rơi vào ảo tưởng thiết kế**, mọi kiến trúc mới đều phải đi qua **bằng chứng phản biện từ các bài báo chỉ ra điểm yếu** của chính những khối mình chọn:

### 5.1. Sáu kết quả phản biện & cảnh báo quan trọng nhất từ tài liệu công khai

| Nguồn phản biện | Kết luận toán học / thực nghiệm | Tác động trực tiếp & cách `bin` hóa giải |
| :--- | :--- | :--- |
| **Jelassi et al. (ICML 2024, `arXiv:2402.01032`)** — *Repeat After Me* | SSM / bộ nhớ tuyến tính kích thước cố định **thua xa Transformer ở tác vụ copy & truy hồi chính xác** khi chuỗi dài vượt dung lượng trạng thái. | **Xác nhận:** `bin` **KHÔNG được bỏ attention**. Giữ cửa sổ cục bộ `W=8` + truy xuất SQLite/PPR + **Pointer-Generator copy** cho mọi thực thể; `S_t` chỉ giữ ngữ cảnh mượt. |
| **Merrill et al. (ICML 2024, `arXiv:2404.08819`)** — *The Illusion of State* | SSM chuẩn (S4, Mamba) và Transformer cố định chiều sâu đều bị kẹt trong lớp độ phức tạp mạch **$\mathsf{TC}^0$** — không giải được *state tracking* tổng quát (như hợp thành hoán vị). | **Khắc phục:** Kết hợp (1) **trị riêng âm $\beta_t \in (0, 2)$** (`Grazzi 2025`) / **DeltaProduct** (`2502.10297`) + (2) **lặp chiều sâu `r=1..R`** (vượt $\mathsf{TC}^0$ khi $R$ tăng theo độ khó; **Giannou 2023** & **RWKV-7 2025**). |
| **Phê bình TRM (`arXiv:2510.04871`, 2025)** | Mạng lặp `~7M` đạt `45%` ARC-AGI-1 nhưng **phụ thuộc mạnh vào sinh/tăng cường dữ liệu có cấu trúc**, rớt xuống **`8%` trên ARC-AGI-2** (OOD hoàn toàn mới), dễ học shortcut & thiếu bộ thực thi rời rạc để *backtrack*. | **Cảnh tỉnh quan trọng:** Đừng kỳ vọng `8.49M` (`8,494,172` params `[ĐÃ ĐO — post-Wave-2]`) tự "ngộ ra thế giới" từ vài trăm câu tĩnh! Sức mạnh thật nằm ở **bộ sinh Mini-World + MLC episodes phong phú** + **kho SQLite/grammar/sandbox rời rạc** bù đúng điểm yếu của TRM. |
| **Dohare, Sutton et al. (*Nature*, 2024)** — *Loss of Plasticity* | Học liên tục lâu dài làm mạng sâu **chai lì, mất khả năng học cái mới** ngay cả khi không quên cái cũ; SGD/Adam/dropout thông thường không cứu được. | **Khắc phục:** Bổ sung **Continual Backprop** (reset nơ-ron chết với cột ra `= 0`) & **Shrink & Perturb** nhẹ (`Ash & Adams 2020`) trong pha `/sleep`. |
| **COGS (2020) vs. ReCOGS (Wu et al., 2023)** | Lỗi sụp đổ trên đệ quy sâu (`0–35%` ở COGS) **phần lớn do chi tiết hình thức dở của Logical Form** (đánh số biến tuần tự tùy tiện `x_1..x_47`, sai lệch format chuỗi), không phải vì mạng không suy luận được. | **Bài học thiết kế M1:** `BinGraph` **cấm** dùng tên biến đánh số chuỗi tùy tiện; dùng **slot pointer + đánh giá đẳng cấu đồ thị ngữ nghĩa** (*graph isomorphism*) thay vì so khớp chuỗi cứng. |
| **Grokking (`arXiv:2201.02177`, Power et al., 2022)** | Trên dữ liệu thuật toán/logic nhỏ, model thường **nhớ vẹt train (`loss ≈ 0`) trước rất lâu**, rồi sau hàng nghìn bước dưới *weight decay* mới **đột ngột nhảy vọt điểm OOD**. | **Bài học train M3:** **Không early-stop quá sớm** khi thấy train loss `≈ 0` mà OOD chưa tăng ở Cấp 2–3; theo dõi đồng thời chuẩn trọng số $\|W\|_F$ và accuracy OOD. |

### 5.2. Bảng thẩm định độ khả thi thực tế của **`bin-base` (`8,494,172` params ≈ `8.49M` `[ĐÃ ĐO — post-Wave-2]`, RTX 3050 6 GB)**

| Năng lực mục tiêu | Mức khả thi | Lý do dựa trên chứng cứ nghiên cứu & phần cứng |
| :--- | :---: | :--- |
| **Chạy & train ổn định trên RTX 3050 6 GB (`NHATHAO`)** | **Rất cao** | `[ĐÃ ĐO]` BF16 `18.80 TFLOPS`, static train (`W+G+AdamW+EMA` FP32) chỉ `162.01 MiB` *(M3: `162.15 MiB`; tiền-M3: `159.7 MB`)*, peak BF16 train-step `2,795.58 MiB` (`2.73 GiB`) & inference `O(1)` `49.47 MiB` / `6002 MiB` trống. |
| **Học từ mới / sự thật mới tức thì không cần train lại (Wake)** | **Rất cao** | Tách SQLite + Dynamic Concept Prototype + Slot Attention / Pointer-Generator loại bỏ hoàn toàn nút thắt bảng embedding cố định. |
| **Chuyển giao chéo ngôn ngữ Anh ↔ Việt trên miền Mini-World** | **Cao** | Cùng 1 đồ thị trung gian `BinGraph` độc lập ngôn ngữ (khớp bằng chứng của LCM `2412.08821` & MLC *Nature* 2023 khi có đủ episode động). |
| **Suy luận 2–4 hop trên kho `1,000–10,000` facts** | **Cao** *(nếu có PPR + Active Retrieval)* | Single-shot top-16 dễ trượt, nhưng **PPR + `ActiveRetrievalHead` + `R` lặp `(z, y)`** giải quyết tận gốc ở cả recall lẫn tính toán. |
| **Biết nói "chưa biết" & phát hiện mâu thuẫn định nghĩa** | **Cao** | Verifier BCE + **Split Conformal Prediction** đảm bảo thống kê $\mathbb{P}(Y \in \mathcal{C}(X)) \ge 1 - \alpha$ trên tập hiệu chuẩn. |
| **Hiểu tiếng Việt tự nhiên tự do (tỉnh lược, đảo ngữ, ngữ khí)** | **Trung bình → Cao** | Khả thi trong miền đã dạy nếu dùng **Soft Lattice + byte stream + `CxG` 3 tầng** và trộn `20–30%` câu nhiễu tự nhiên; **sẽ trượt** nếu chỉ train trên câu khuôn sạch. |
| **Học liên tục bền bỉ qua hàng trăm phiên `/sleep`** | **Trung bình → Cao** | Khả thi nhờ bộ ba: **DER++** (chống quên) + **Continual Backprop** (chống chai lì) + **rollback `<= 2%`** (chốt an toàn). |
| **Coding Agent thu nhỏ trên bài tập / hàm độc lập (Chặng 3)** | **Trung bình** | Khả thi khi `BinGraph` nạp **Code Property Graph (AST+CFG+DFG)** qua Tree-sitter + **XGrammar AST mask** + RLVR từ compiler/unit test (có thể cần scale lên `bin-small`/`bin-medium` `18.63M–44.61M` `[ĐÃ ĐO — post-Wave-2]`). |
| **Chat mở bách khoa / viết văn sáng tạo / sửa repo 100K dòng ở `8.49M`** | **KHÔNG khả thi** *(ngoài phạm vi)* | Không có lý thuyết nào cho phép `8,494,172` params (`~8.49M`) không pretrain giữ kiến thức bách khoa mở hay ngữ cảnh repo khổng lồ — **không đặt làm mục tiêu sai cho `bin-base`**. |

---

## Phần 6. Danh mục đầy đủ 26 công trình nghiên cứu công khai đã đối chiếu `[ĐÃ KIỂM CHỨNG]`

### 6.1. Nhóm A — 12 trụ cột nền ban đầu (đã kiểm chứng arXiv ID)

| STT | Công trình & Tác giả | Mã / Nơi công bố | Đóng góp chính vào `bin` | Ưu tiên |
| :-: | :--- | :--- | :--- | :---: |
| 1 | **TRM** — Jolicoeur-Martineau (*Samsung SAIL*) | `arXiv:2510.04871` (2025) | 1 mạng 2 layer `~7M`, lặp dual-state `(z, y)`, `no_grad()`/`detach()`, **EMA `0.999`**, `Q_head` BCE | **P0** |
| 2 | **Huginn** — Geiping, Goldstein et al. (*UMD*) | `arXiv:2502.05171` (2025) | Phân tách `Prelude → Core → Coda`, **Log-Normal Poisson depth sampling**, **TBPTT `k` bước cuối** | **P0** |
| 3 | **Gated DeltaNet** — Yang, Kautz, Hatamizadeh | `arXiv:2412.06464` (ICLR 2025) | Cổng quên $\alpha_t$ + xóa đối xứng Delta, ổn định phổ, **WY chunkwise parallel** | **P0** |
| 4 | **HippoRAG** — Gutiérrez et al. (*OSU NLP*) | `arXiv:2405.14831` (NeurIPS 2024) | Indexing hồi hải mã + **Personalized PageRank** trên đồ thị tri thức cho multi-hop 1 bước | **P0** |
| 5 | **MLC** — Lake & Baroni (*NYU / UPF*) | *Nature* (2023) | **Meta-learning episode động** dạy kỹ năng học từ mới & tổ hợp tức thì | **P0** |
| 6 | **DER++** — Buzzega et al. | `arXiv:2004.07211` (NeurIPS 2020) | Lưu `teacher_logits` trong replay buffer, MSE distillation chống quên khi Sleep | **P0** |
| 7 | **XGrammar** — Dong, Chen et al. (*CMU/NVIDIA*) | `arXiv:2411.15100` (2024) | Grammar-constrained decoding mask ép đầu ra đúng 100% schema `BinGraph` / AST | **P1** |
| 8 | **SimPO** — Meng et al. | `arXiv:2405.14734` (2024) | Preference ranking **reference-free** + chuẩn hóa độ dài + margin $\gamma$ cho `/fix` | **P1** |
| 9 | **GRPO** — DeepSeekMath / DeepSeek-R1 | `arXiv:2402.03300` (2024) | RLVR theo nhóm `G` mẫu, **bỏ mạng Critic** (nâng lên **Dr. GRPO** ở mục 18) | **P1** |
| 10 | **Titans** — Behrouz, Zhong, Mirrokni (*Google*) | `arXiv:2501.00663` (2025) | Chỉ số **bất ngờ (*surprise*) có động lượng** chấm ưu tiên ghi nhớ lúc chạy | **P1** |
| 11 | **DreamCoder & Stitch** — Ellis / Bowers et al. | `arXiv:2006.08381` · `arXiv:2211.16605` (POPL 2023) | Chu trình **Wake–Sleep (Compression + Dreaming)** & nén top-down nhanh hơn `10³–10⁴×` | **P1** |
| 12 | **JEPA / LCM / CoALA / H-Net / HRM** | LeCun 2022 · `2412.08821` · `2309.02427` · `2507.07955` · `2506.21734` | World model ẩn, không gian khái niệm, bộ nhớ 4 tầng, byte-level, tiền đề lặp đa tần số | **P1–P2** |

### 6.2. Nhóm B — 14 công trình bổ sung & phản biện mới tìm thêm

| STT | Công trình & Tác giả | Mã / Nơi công bố | Làm thay đổi / chứng minh điều gì cho `bin` | Ưu tiên |
| :-: | :--- | :--- | :--- | :---: |
| 13 | **Negative Eigenvalues in LRNNs** — Grazzi, Siems et al. | `arXiv:2411.12537` (ICLR 2025) | **Sửa trực tiếp Delta-Rule:** mở $\beta_t \in (0, 2)$ cho trị riêng âm để giải parity / đảo trạng thái | **P0** |
| 14 | **DeltaProduct** — Siems et al. | `arXiv:2502.10297` (2025) | Nhân $n_h$ phép phản xạ Householder mỗi bước → nhận diện mọi ngôn ngữ chính quy (tùy chọn Chặng 3) | **P2** |
| 15 | **RWKV-7 "Goose"** — Peng, Merrill et al. | `arXiv:2503.14456` (2025) | Generalized delta rule vượt trần $\mathsf{TC}^0$ với VRAM $O(1)$ — kiểm chứng độc lập hướng Delta | Tham chiếu |
| 16 | **Repeat After Me** — Jelassi, Kakade et al. | `arXiv:2402.01032` (ICML 2024) | Chứng minh SSM thuần copy kém → **bắt buộc** giữ attention cửa sổ `W=8` + Pointer copy | **P0** |
| 17 | **The Illusion of State** — Merrill, Petty, Sabharwal | `arXiv:2404.08819` (ICML 2024) | Chứng minh SSM/Transformer chuẩn kẹt $\mathsf{TC}^0$ → giải thích vì sao cần lặp `R` + $\beta_t \in (0, 2)$ | **P0** |
| 18 | **Dr. GRPO** — Liu et al. | `arXiv:2503.20783` (COLM 2025) | **Sửa trực tiếp GRPO:** bỏ chia `|o_i|` và `std` để triệt thiên lệch độ dài & nổ gradient | **P0** |
| 19 | **Loss of Plasticity** — Dohare, Sutton et al. + **Shrink & Perturb** (Ash & Adams) | *Nature* (2024) · NeurIPS (2020) | **Bổ sung cho Sleep:** **Continual Backprop** chống chai lì nơ-ron (vấn đề *khác* forgetting!) | **P1** |
| 20 | **Slot Attention** — Locatello et al. | `arXiv:2006.15055` (NeurIPS 2020) | **Nâng `slot_graph_extractor`:** softmax cạnh tranh theo trục slot tránh 2 slot dính cùng 1 thực thể | **P0** |
| 21 | **µP (*Tensor Programs V*)** — Greg Yang et al. | `arXiv:2203.03466` (2022) | **Chuyển LR *zero-shot*** từ `bin-nano` sang `bin-base/small/medium` (`lr ∝ 1/fan_in`) | **P1** |
| 22 | **Conformal Prediction** — Angelopoulos & Bates | `arXiv:2107.07511` (2021) | Thay ngưỡng tay `p_known_min=0.55` bằng **đảm bảo thống kê $\mathbb{P}(Y \in \mathcal{C}(X)) \ge 1 - \alpha$** | **P1** |
| 23 | **Active Inference (EFE)** — Karl Friston et al. | Parr–Pezzulo–Friston (2022) | Nền tảng toán học hợp nhất *hỏi nghĩa từ lạ / tra SQLite* (Epistemic) & *trả lời đúng* (Pragmatic) | **P1** |
| 24 | **Looped Transformers** (Giannou) & **Ouro** (Zhu, Bengio et al.) | `arXiv:2301.13196` (ICML 2023) · `arXiv:2510.25741` (2025) | Chứng minh lý thuyết (máy tính lập trình được) + thực nghiệm `7.7T` token rằng *loop depth* là trục scale thứ 3 | Tham chiếu |
| 25 | **Nested Learning (HOPE)** — Behrouz et al. (*Google*) | `arXiv:2512.24695` (NeurIPS 2025) | Hợp nhất kiến trúc + optimizer thành hệ *Continuum Memory* đa tốc độ cho học liên tục | **P2** |
| 26 | **Scallop** (PLDI 2023) · **Babble** (POPL 2023) · **ReCOGS** (2023) · **Grokking** (2022) · **CPG** (2014) · **Muon** | `2304.04812` · `2212.04596` · `2201.02177` · IEEE S&P 2014 | Datalog khả vi (*semiring*), nén E-graph theo tương đương nghĩa, chuẩn mã hóa biến tránh lỗi COGS, kiên nhẫn chờ grokking, đồ thị code AST+CFG+PDG, tối ưu Newton-Schulz | **P1–P2** |

---

## Phần 7. Checklist nâng cấp M0–M4 `[ĐÃ ĐỒNG BỘ M0 + M1 + M2 + M3 + M4]`

Các hạng mục này giúp `bin` vững cả về **lý thuyết tính toán** lẫn **thực chiến huấn luyện** (áp dụng dần theo mốc, **không** code dồn một cục):

- **Cấu hình P0 trong `configs/model.yaml` & `src/config.py` `[ĐÃ ĐỒNG BỘ Ở M0]`:**
  1. [x] `memory.delta_beta_scale: 2.0`, `delta_beta_init_bias: -1.9459` *(mở khóa trị riêng âm $\beta_t \in (0, 2)$ với $\beta_0 = 0.25$ — Grazzi 2025)*.
  2. [x] `training.ema`: `enabled: true`, `decay: 0.999`, `warmup: true`, `eval_use_ema: true` *(TRM 2025)*.
  3. [x] `training.plasticity`: `continual_backprop_rate: 0.001`, `maturity_steps: 500`, `shrink_perturb` cho `/sleep deep` (*Nature* 2024).
  4. [x] `reasoning`: `tbptt_steps: 4`, `depth_sampling: {enabled: true, sigma: 0.5}`, `dual_state_zy: true`, `slot_attention_iters: 3`.
  5. [x] `memory.retrieval`: **Hybrid Vector (`use_vector_search: true`, `vector_weight: 0.4`) + PPR (`use_ppr: true`, `ppr_weight: 0.6`, `ppr_damping: 0.6`, `ppr_iters: 15`)** + `initial_topk: 12`, `active_max_hops: 3`, `active_step_k: 4`, `max_total_facts: 24`.
  6. [x] `memory.der_pp`: `logit_mse_weight: 0.5`, `label_ce_weight: 1.0`; `rlvr_algorithm: "dr_grpo"`; `preference_algorithm: "simpo"`.
  7. [x] `training.conformal_alpha: 0.05` *(tính ngưỡng tự động trên calibration split)*.
- **Mốc M1 (`src/memory/` & `src/representation/`) `[ĐÃ HOÀN TẤT]`:**
  - [x] Cột **`embed BLOB`** (`fp16`, `d_c=64` = `128 bytes`) cho `concepts`, `semantic_facts`, `episodes`, tách `base_knowledge.db` (`schema_version == 1` giữ toàn bộ `main.semantic_facts`, không có bảng `user_mem.user_facts` riêng) vs `user_memory.db`, lọc đọc mặc định `status IN ('SEED', 'VERIFIED')` (`include_candidates=False`), kiểm tra `schema_meta` dtype/dim, cùng `teacher_logits BLOB` + `surprise_score REAL` trong `replay_buffer`.
  - [x] **PPR sparse** + cosine vector (`hybrid_retrieve()`), reentrant `transaction()`, `knowledge_epoch` trong `src/memory/`.
  - [x] **`BinGraph`** (`EdgeType` `N_E = 62` gồm `LOCKED_BY`) chuẩn **không đánh số biến tùy tiện (ReCOGS)**, tương thích **Code Property Graph (AST+CFG+PDG)**; `SemanticFrame` là view lossless trên `BinGraph`.
  - [x] `en_surface.py` & `vi_surface.py` (+ `surface_common.py`, `en_morphology.py`, `realizer.py`) trả về **Soft Lexicon Lattice** + byte stream và tách **Pragmatic Wrapper** tiếng Việt.
- **Mốc M2 (`src/env/`) `[ĐÃ HOÀN TẤT]`:**
  - [x] **MLC dynamic episode mode** + **20–30% câu tự nhiên nhiễu** (5 loại: tỉnh lược, đảo ngữ, đa nghĩa, thiếu dấu, tiểu từ) + **OOD split `0%` rò rỉ** + **calibration split** độc lập (`15–20%` `UNKNOWN`) + `MiniWorld` `2–4` hop `HopChain` trên `1,000+` distractors.
- **Mốc M3 (`src/core/` & `src/learning/`) `[ĐÃ HOÀN TẤT]`:**
  - [x] Cài đầy đủ `BinCoreModel` (`B0/B1/B2/M1`, post-Wave-2 `a9a6025` lệch tham số `<= 0.146%`, `b2_wm_diff = 0`; `bin-nano M1 = 1,745,668`, `bin-base M1 = 8,494,172`, `bin-medium M1 = 44,613,412`), **µP** không chia kép (`d_base=128`, `d_head_base=32`, buffer `float32` bền vững & `mup_dot_scale`), Dual-State `(Z_r, Y_r)`, **TBPTT `k=4`**, **Gated Delta-Rule `β ∈ (0, 2)`**, `ActiveRetrievalHead` (`scale_slot_logits=True`), **JEPA World Model**, **Pointer-Generator Coda + XGrammar mask + `ConstructionScorer` 24-d**, **Verifier + Split Conformal**.
  - [x] Cài `SimPO`, `Dr. GRPO`, `DER++`, `EMA (0.999 + warmup)`, `ContinualBackprop` (đồng bộ EMA shadow), `Shrink&Perturb`, `FormulaInducer` (`store_raw_examples=False`, `promote_on_pass=False` mặc định + rollback `<= 2%`). *(`NEW-DOC-08`: `dream_examples()`, `grad_checkpointing`, `warmup_fixed_steps`, `compile_model`, `should_use_ann()`, `z_nuance` chưa nối đầy đủ vào pipeline; `"muon"` đã gỡ khỏi `VALID_OPTIMIZERS`.)*
  - [x] Xanh toàn bộ **Rule-Abuse Litmus**, **10,000-step Delta spectral & parity test**, zero-retrain concept, formula inducer và sleep learning (baseline M0–M3: **`213 passed`**, peak BF16 VRAM **`2,789.18 MiB`**, `ruff` `0` lỗi).
- **Mốc M4 (`scripts/` & CLI/Benchmark/Bundle) `[ĐÃ HOÀN TẤT]`:**
  - [x] `scripts/train_curriculum.py` *(+ `_train_helpers.py`)* + `scripts/_common.py`: triển khai đủ **5 chặng `G0 → G4`** (Overfit-1-batch trước; không early-stop quá sớm ở `G2/G3` để chờ *grokking*; hỗ trợ `--use-mup`, `--resume`, `weights_only=True`, lan truyền EMA qua 20 tied aliases).
  - [x] `scripts/eval_suite.py` *(+ `_eval_metrics.py`, `_eval_data.py`)*: báo cáo đủ 7 nhóm chỉ số (`ECE / Brier / AURC / Conformal coverage`, Rule-Abuse Litmus, multi-hop + `E[R]` + `retrieval_hops`, VI natural, OOD/MLC/cross-lingual, state-tracking/parity, associative recall, Wake–Sleep regression) và 5 nhánh ablation.
  - [x] `scripts/benchmark_vram.py`: xác nhận VRAM suy luận phẳng **`O(1)` `49.47 MiB`** (`+0.000 MiB` từ `10 → 1,000` lượt, `303.04 ms/turn` GPU độc chiếm) và train-step BF16 **`2,795.58 MiB` (`2.73 GiB <= 5.0 GB`, `564.85 ms/step`; full `G0→G4` `M1` peak `4,837.57 MiB`)** trên RTX 3050 6 GB, kèm CPU `tracemalloc` fallback.
  - [x] `scripts/chat.py` *(+ `_chat_commands.py`)* & `scripts/export_bundle.py` *(+ `_bundle_io.py`)*: REPL song ngữ EN–VI (`0` backward pha Wake, snapshot `S_t` BF16 `32 KB`) và đóng gói `.binpkg` (`ZIP_STORED`, SHA-256, `weights_only=True`, `--format pt` mặc định, loại trừ `user_memory.db` mặc định và scrub quyền riêng tư bản staged `base_knowledge.db` bằng `PRAGMA secure_delete = ON` + `VACUUM`). Mốc M0–M4 sau Phase 3: **`259 passed`** (`264.31s`, `0` warning); sau Wave 2 `a9a6025`: **`274 passed`** (`206.38s`), `ruff check .` **`0` lỗi**. *(Mở rộng tương lai: E-graph kiểu Babble.)*
