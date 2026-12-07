# PLAN — Kiến Trúc & Kế Hoạch Triển Khai AI Giao Tiếp Song Ngữ Tự Học Từ Con Số 0

- **Ngày tạo / cập nhật:** 2026-12-07
- **Trạng thái:** `[ĐÃ XONG MỐC M0 — SẴN SÀNG TRIỂN KHAI MỐC M1]`
- **Thư mục dự án:** `D:\nhathao\project\manager`
- **Tài liệu nền:** `PROJECT_SPEC.md` (đo thực tế ngày `2026-12-07`: Windows 11 Pro `26H2`, i5-11400F, RTX 3060 `12 GB` `sm_86` trống `10533 MiB`, driver `610.88`, RAM `31.89 GB`, pagefile tự động trên `C:\` `~2.0 GB`, `LongPathsEnabled = 1` đã bật sẵn, VS 2022 BuildTools có `cl.exe` `14.44.35207` x64, ổ `C:\` còn `23.61 GB` trống, ổ `D:\` còn `294.79 GB` trống).
- **Quy ước độ tin cậy:** `[ĐÃ CHỐT]` quyết định từ phiên phỏng vấn; `[ƯỚC TÍNH]` tính toán lý thuyết số tham số/VRAM chưa benchmark trên code thật; `[TRÍCH SPEC]` số liệu máy đọc từ `PROJECT_SPEC.md`, chưa đo lại trong phiên này.

> [!IMPORTANT]
> **Thay đổi phạm vi cần duyệt trước khi code:** Tạm gác toàn bộ nhánh **coding** sang giai đoạn sau. Toàn bộ kế hoạch dưới đây tập trung dựng và kiểm chứng **lõi tư duy + giao tiếp song ngữ Anh–Việt đối xứng** từ trạng thái trắng tinh (`blank slate`), với dữ liệu hạt giống siêu nhỏ, lưu trữ nhẹ và khả năng tự học qua tương tác. Giao diện `Environment ↔ Brain` vẫn được tách cứng để cắm sandbox lập trình ở chặng sau mà không phải đập lõi viết lại.

> [!WARNING]
> **Ràng buộc máy Windows trước khi cài đặt:** Theo `PROJECT_SPEC.md`, ổ `C:\` chỉ còn `23.78 GB` trống và pagefile chỉ khoảng `~2.0 GB`. Khi triển khai, toàn bộ cache (`UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TORCH_HOME`, `HF_HOME`), virtual environment, SQLite memory và checkpoint **bắt buộc** đặt trên ổ `D:\`. Các thay đổi cấp hệ thống (tăng pagefile trên `D:\` lên `32–64 GB`, bật `LongPathsEnabled = 1` trong Registry) chỉ thực hiện sau khi chủ dự án đồng ý rõ hoặc tự chạy theo hướng dẫn.

---

## 1. Mục tiêu bài toán (Goal Description)

Xây dựng từ đầu một hệ thống **Neuro-Symbolic AI giao tiếp song ngữ Anh–Việt** không dùng trọng số/model có sẵn và không pretrain đọc corpus thụ động:

1. **Tách "từ điển / tri thức / công thức" khỏi "não tư duy":** Kho ngoài SQLite giữ từ vựng, khái niệm, quan hệ, luật chia từ, công thức ghép câu, collocation và ký ức. Mạng nơ-ron siêu gọn (`~7.2M` tham số bản base `[ƯỚC TÍNH]`) chỉ làm 4 việc: hiểu ý định mờ từ câu tự nhiên, suy luận nhiều bước trên không gian ngữ nghĩa, kiểm tra tự tin/mâu thuẫn, và chọn công thức + từ/collocation phù hợp.
2. **Song ngữ đối xứng qua một lõi khái niệm chung (*Interlingua*):** Tiếng Anh và tiếng Việt là 2 bộ adapter bề mặt độc lập cùng ánh xạ về cùng một không gian `Hybrid Semantic Frame`. Dạy một sự thật bằng tiếng Việt (`"Con mèo ở trong hộp"`), hỏi bằng tiếng Anh (`"Where is the cat?"`) vẫn phải suy luận và trả lời đúng (`"The cat is in the box."`) mà không cần học lặp lại.
3. **Lớn lên như trẻ nhỏ với dữ liệu ít:** Khởi đầu từ hạt giống sạch (`~150–300` khái niệm, `~15–25` công thức nền mỗi ngôn ngữ), neo nghĩa trong **thế giới mô phỏng mini** có trạng thái kiểm chứng đúng-sai tuyệt đối, kết hợp **dạy & sửa trực tiếp qua chat**.
4. **Học liên tục không vỡ trọng số:** Vận hành theo chu trình **Wake–Sleep** — học từ mới, sự thật mới và câu sửa ngay lập tức qua SQLite ở pha *Wake* (không train nóng), rồi củng cố mạng nơ-ron bằng Replay Buffer và đề xuất công thức mới có kiểm duyệt (`candidate → verified`) ở pha *Sleep*.

---

## 2. Bảng quyết định kiến trúc đã chốt (`13/13`)

| STT | Nhánh | Quyết định | Trạng thái | Phương án đã chốt |
| :-: | :--- | :--- | :---: | :--- |
| 1 | Phạm vi & Neo nghĩa | Ngôn ngữ giao tiếp đầu tiên | `[ĐÃ CHỐT]` | Song ngữ Anh–Việt (1 lõi khái niệm chung, 2 kho từ vựng & 2 bộ công thức tách rời) |
| 1b | Phạm vi & Neo nghĩa | Chế độ vận hành song ngữ | `[ĐÃ CHỐT]` | Đối xứng qua lõi khái niệm ngay từ đầu (hỏi ngôn ngữ nào đáp ngôn ngữ đó, chuyển giao tri thức chéo Anh↔Việt và dịch qua lại) |
| 2 | Phạm vi & Neo nghĩa | Điểm neo nghĩa (*Symbol Grounding*) | `[ĐÃ CHỐT]` | Hybrid: Thế giới mô phỏng mini (vật thể, vị trí, thuộc tính, hành động, số đếm, đúng-sai) + dạy & sửa trực tiếp qua chat |
| 3 | Phạm vi & Neo nghĩa | Chuẩn "trôi chảy" giai đoạn 1 | `[ĐÃ CHỐT]` | 2 nấc: Nấc 1 đúng nghĩa/logic/ngữ pháp theo công thức → Nấc 2 mở rộng biến thể & collocation tự nhiên qua sửa câu |
| 4 | Biểu diễn & Kho từ | Tỉ trọng Neural vs. Symbolic | `[ĐÃ CHỐT]` | Neuro-Symbolic tách lớp rõ (kho ngoài giữ từ điển/khái niệm/công thức/ký ức; mạng nơ-ron lo hiểu ý mờ, suy luận & chọn công thức/từ) |
| 5 | Biểu diễn & Kho từ | Biểu diễn ý nghĩ trung gian | `[ĐÃ CHỐT]` | *Hybrid Semantic Frame* lồng nhau (intent, vị từ, vai ngữ nghĩa, thì, phủ định) + vector ẩn giữ sắc thái mờ |
| 6 | Biểu diễn & Kho từ | Đơn vị vào/ra bề mặt | `[ĐÃ CHỐT]` | Lemma/từ gốc + thẻ hình thái (EN chia từ, VI khớp từ ghép + hư từ) + fallback ký tự/UTF-8 cho từ lạ (chủ động hỏi nghĩa) |
| 7 | Lõi tư duy & Bộ nhớ | Cơ chế suy nghĩ (`Reasoning Core`) | `[ĐÃ CHỐT]` | Lõi lặp sâu thích ứng (*Adaptive Recurrent Depth*, 1 khối lõi lặp `1..R` vòng + dừng sớm System 1/2) + nhánh kiểm chứng tự tin/mâu thuẫn |
| 8 | Lõi tư duy & Bộ nhớ | Bộ nhớ ngắn hạn (ngữ cảnh) | `[ĐÃ CHỐT]` | Hybrid: Trạng thái tuyến tính `O(1)` cho lịch sử xa + Attention cửa sổ cục bộ ngắn cho vài lượt gần nhất và top-`K` facts từ kho ngoài |
| 9 | Lõi tư duy & Bộ nhớ | Bộ nhớ dài hạn & rút công thức | `[ĐÃ CHỐT]` | SQLite 4 tầng trên `D:\` (*Working/Semantic/Episodic/Procedural*) + rút công thức/collocation qua hàng đợi kiểm duyệt (`candidate → verified`) |
| 10 | Thuật toán học | Cơ chế học & chống quên | `[ĐÃ CHỐT]` | Wake–Sleep + Replay Buffer (Wake: ghi tức thì vào SQLite; Sleep: train củng cố trộn bài cũ/mới + RL/RLVR + supervised sửa câu + rút công thức) |
| 11 | Dữ liệu & Công cụ | Quy mô dữ liệu hạt giống | `[ĐÃ CHỐT]` | Hạt giống siêu nhỏ sạch (`~150–300` khái niệm Anh–Việt + `~15–25` công thức nền/ngôn ngữ + luật chia từ EN & hư từ VI) |
| 12a | Dữ liệu & Công cụ | Stack cài đặt prototype | `[ĐÃ CHỐT]` | Python 3.12/3.13 + PyTorch CUDA (BF16) + SQLite trên `D:\` (đóng runtime C++/CUDA/Vulkan ở chặng sau) |
| 12b | Dữ liệu & Công cụ | Quy mô tham số & VRAM đích | `[ĐÃ CHỐT]` | Cỡ siêu gọn `2M–15M` tham số ở v1 (base `~7.2M`), đích suy luận `<= 2–4 GB` VRAM |

---

## 3. Thiết kế kiến trúc sâu (Deep Architecture Spec)

### 3.1. Sơ đồ luồng dữ liệu tổng thể (Wake & Sleep)

```mermaid
flowchart TD
    ENV["Environment (Mini-World / Interactive Chat)"] -->|"observe(text, lang, state_delta)"| SURF["Surface Frontend (EN Lemma+Morph / VI Compound+Particles / UTF-8 OOV)"]
    SURF -->|"OOV detected"| ASK["Clarification Path (Ask meaning of unknown word)"]
    SURF -->|"lemma_ids, morph_tags, entity_slots, char_bytes"| DYN["Dynamic Concept Encoder (No fixed open-vocab table)"]
    DYN --> ENC["Comprehension Encoder (2L Shared + lang_id)"]
    ENC -->|"input SemanticFrame + z_nuance"| RET["External Retriever (Top-K facts from SQLite)"]
    RET --> CORE["Adaptive Recurrent Depth Core (Shared 2-sublayer block, r = 1..R)"]
    WM["Working Memory (O1 Delta State S_t + W=8 Local Window)"] <--> CORE
    DB["SQLite 4-Tier Store on D: (Semantic / Episodic / Procedural)"] <--> RET
    CORE -->|"h_r"| HALT["Halting Gate (PonderNet geometric p_r)"]
    CORE -->|"h_final"| VER["Verifier Head (p_known, p_consistent, p_grounded)"]
    VER -->|"low p_known"| ABST["Abstain / Ask Info (I don't know / Toi chua biet)"]
    VER -->|"conflict"| CONF["Conflict Resolver (Transient update vs Rule conflict)"]
    VER -->|"pass"| PLAN["Answer Frame Decoder (Nested SemanticFrame + z_out)"]
    PLAN --> COMP["Formula & Collocation Scorer (Procedural SQLite)"]
    COMP --> REAL["Deterministic Surface Realizer (EN Inflector / VI Particles+Classifiers)"]
    REAL -->|"act(text_out, action_cmd, trace)"| ENV
    ENV -->|"feedback(reward, correction, label)"| WAKE["Wake Writer (Instant SQLite + Replay Buffer)"]
    WAKE --> DB
    DB -.->|"Sleep trigger"| SLEEP["Sleep Consolidator (BF16 Replay + RLVR + Formula Inducer)"]
    SLEEP -.->|"updated weights"| CORE
    SLEEP -.->|"candidate formulas"| DB
```

### 3.2. Giải pháp then chốt cho "Thêm từ mới không cần train lại" (Dynamic Concept & Slot Binding)

Nếu dùng bảng `nn.Embedding(vocab_size, d_model)` truyền thống, mọi từ mới bạn dạy lúc *Wake* sẽ có vector rác và phá hỏng suy luận. Hệ thống loại bỏ giới hạn này bằng **3 lớp biểu diễn ghép động**:

1. **Closed-Class Primitive Embeddings (cố định, `< 100K` params):** Chỉ giữ bảng embedding học được cho các thẻ đóng có kích thước cố định: `lang_id` (`EN`, `VI`), `pos_tag` (~16), `morph_tag` (~32: `PAST`, `PRES`, `FUT`, `PROG`, `PLURAL`, `SG`, `3SG`, `DEF`, `INDEF`, `NEG`, ...), `semantic_role` (~16), `intent` (~24), `relation_type` (~32), `onto_type` (~32: `ENTITY`, `ANIMATE`, `AGENT`, `OBJECT`, `CONTAINER`, `LOCATION`, `COLOR`, `SIZE`, `NUMBER`, `ACTION`, `STATE`, `ABSTRACT`, ...), `clause_op` (`NONE`, `AND`, `BUT`, `BECAUSE`, `IF_THEN`, `COMPARE`).
2. **Open-Class Concept Prototype (lưu ngoài SQLite, `d_c = 64`):** Mỗi khái niệm (`CONCEPT:cat`, `CONCEPT:penguin`, ...) tổng hợp vector theo công thức:
   $$e(c) = W_{\text{onto}} \cdot \text{mean}_{t \in \text{ancestors}(c)} e_{\text{onto}}(t) + W_{\text{prop}} \cdot \text{mean}_{p \in \text{props}(c)} e(p) + W_{\text{id}} \cdot v_c$$
   Khi `бро` dạy từ mới `"chim cánh cụt" / "penguin"` là một loài `"bird"` có màu `"black_and_white"`, `v_c` được khởi tạo bằng `0` (trung tính) nên `e(penguin)` **lập tức kế thừa đúng ngữ nghĩa của `bird` và `animal`** ngay ở pha *Wake*.
3. **Per-Turn Entity Pointer Slots (`SLOT_0 .. SLOT_31`):** Mọi thực thể xuất hiện trong câu hỏi, cửa sổ hội thoại gần nhất và top-`K` sự thật truy xuất được gán chỉ số slot cục bộ (như thanh ghi trong CPU/VM). Mạng nơ-ron thao tác qua **con trỏ slot** (copy attention) thay vì đoán ID từ điển toàn cục, giúp đạt *systematic generalization* trên từ chưa từng thấy lúc train.

### 3.3. Biểu diễn trung gian: `Hybrid Semantic Frame` (độc lập ngôn ngữ)

```python
@dataclass(frozen=True)
class SemanticFrame:
    frame_id: str
    intent: Intent              # ASSERT, ASK_WH, ASK_YN, COMMAND, TEACH_WORD, TEACH_RULE, CORRECT, TRANSLATE, GREET, CLARIFY, ABSTAIN
    predicate: str              # e.g. "PRED:AT", "PRED:IS_A", "PRED:HAS_PROP", "PRED:MOVE", "PRED:PUT", "PRED:COUNT", "PRED:LIKE"
    roles: dict[Role, SlotRef]  # AGENT, PATIENT, THEME, LOCATION, SOURCE, GOAL, ATTRIBUTE, VALUE, QUANTITY, RECIPIENT
    query_role: Role | None     # e.g. LOCATION for "Where is X?" / "X ở đâu?"
    polarity: Polarity          # POS, NEG, UNCERTAIN
    tense: Tense                # PAST, PRES, FUT, TIMELESS
    aspect: Aspect              # SIMPLE, PROG, PERF
    modality: Modality          # FACT, CAN, MUST, WANT, HYPOTHETICAL
    clause_op: ClauseOp         # NONE, AND, BUT, BECAUSE, IF_THEN, THEN
    sub_frames: tuple["SemanticFrame", ...] = ()  # Lồng nhau cho câu ghép / nhân quả / điều kiện
    target_lang: Lang | None = None               # "en" hoặc "vi" (dùng cho dịch / ép ngôn ngữ đáp)
    nuance_vec_ref: int | None = None             # Trỏ tới z_nuance ∈ R^256 (sắc thái lịch sự, nhấn mạnh, thân mật)
```

Ví dụ chuyển giao chéo ngôn ngữ:
- **Dạy (VI):** `"Con mèo ở trong cái hộp đỏ."` → `SemanticFrame(intent=ASSERT, predicate=PRED:AT_IN, roles={THEME: E0[CONCEPT:cat], LOCATION: E1[CONCEPT:box, attr=CONCEPT:red]}, polarity=POS, tense=PRES)` → lưu vào `semantic_facts` (dạng `TRANSIENT` có `tick`).
- **Hỏi (EN):** `"Where is the cat?"` → `SemanticFrame(intent=ASK_WH, predicate=PRED:AT, roles={THEME: E0[CONCEPT:cat]}, query_role=LOCATION, polarity=POS, tense=PRES)`.
- **Trả lời (EN):** Lõi suy luận khớp `E0` → sinh `ASSERT(PRED:AT_IN, THEME=E0, LOCATION=E1)` → `Composer(lang="en")` chọn formula `EN_LOC_IN` + `EN_NP_ADJ` → `"The cat is in the red box."`.

### 3.4. Đặc tả toán học hai cơ chế lõi mới & ước tính kích thước tensor `[ƯỚC TÍNH]`

Cấu hình chuẩn **v1-Base**: `d_model = 256`, `n_heads = 4`, `d_head = 64`, `d_ff = 688` (SwiGLU), `W_local = 8` lượt, `K_mem = 16` facts, `R_max_train = 8`, `R_max_eval = 12`.

#### (A) Bộ nhớ ngắn hạn `O(1)` — Gated Delta-Rule Working State
Mỗi head `h ∈ {1..4}` giữ ma trận trạng thái `S_t^{(h)} ∈ R^{64 × 64}` (`4 × 64 × 64 × 2 bytes = 32 KB` ở BF16 — **hoàn toàn phẳng `O(1)`** dù hội thoại 10 hay 100,000 lượt). Với khóa đã chuẩn hóa `k_t = k'_t / (||k'_t||_2 + ε)`, giá trị `v_t`, cổng quên `α_t = σ(W_α x_t) ∈ (0, 1)` và tốc độ ghi `β_t = σ(W_β x_t) ∈ (0, 1)`:

$$S_{\text{dec}} = \alpha_t S_{t-1}, \qquad S_t = S_{\text{dec}} + \beta_t \big(v_t - S_{\text{dec}} k_t\big) k_t^\top = \alpha_t S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top$$

$$r_t = S_t q_t$$

- **Đảm bảo ổn định phổ:** Do `||k_t||_2 = 1`, trị riêng của toán tử chuyển `α_t(I - β_t k_t k_t^T)` chỉ gồm `α_t` và `α_t(1 - β_t)`, đều nằm trong `(0, 1)`, tránh bùng nổ gradient/trạng thái ở chuỗi dài.
- **Kết hợp cửa sổ cục bộ:** Đầu đọc `r_t` ghép cùng Self-Attention trên tối đa `W = 8` lượt gần nhất (chi phí cố định) và Cross-Attention trên `K = 16` facts truy xuất từ SQLite.

#### (B) Lõi suy nghĩ lặp sâu thích ứng — Adaptive Recurrent Depth (`1..R`)
Khởi tạo `h_0 = RMSNorm(e_in)` với `e_in ∈ R^{B × T_s × 256}` (chuỗi biểu diễn slot của `SemanticFrame` đầu vào, `T_s <= 32`). Tại mỗi bước suy nghĩ `r = 1 .. R`:

$$u_r = \text{RMSNorm}\big(h_{r-1} + W_{\text{inj}} e_{\text{in}} + e_{\text{step}}(r)\big)$$

$$h_r = \text{SharedReasonBlock}(u_r,\; M_{\text{local}},\; M_{\text{ext}},\; S_t)$$

- **Input injection (`+ W_inj e_in`):** Giữ neo câu hỏi gốc xuyên suốt mọi vòng lặp để trạng thái ẩn không bị trôi.
- **Dừng sớm kiểu PonderNet:** Tại bước `r`, cổng dừng sinh `λ_r = σ(w_h^\top \text{pool}(h_r) + b_h)`. Xác suất dừng tại đúng bước `r` là `p_r = λ_r \prod_{j < r} (1 - λ_j)` (dồn phần dư vào `R_max`).
  - Lúc *train*: tính kỳ vọng loss theo phân phối `p_r` kèm phạt KL tới phân phối hình học tiên nghiệm `Geom(λ_p)` (mặc định `λ_p = 0.25`, khuyến khích trung bình ~4 vòng cho bài khó và ít vòng hơn cho bài dễ).
  - Lúc *eval/chat*: dừng ngay khi tổng xác suất dừng `>= τ_halt` (hoặc `λ_r >= 0.5`) **và** đầu kiểm chứng `p_known` ổn định qua 2 bước liên tiếp.
- **Nhánh Verifier / Critic:** Xuất `(p_known, p_consistent, p_grounded) ∈ (0, 1)^3` để:
  - Báo `"I don't know / Tôi chưa biết"` khi `p_known < τ_know` (không bịa).
  - Phát hiện mâu thuẫn khi `p_consistent < τ_cons` (phân biệt *cập nhật trạng thái tạm thời* như con mèo đi sang phòng khác vs *xung đột luật bản thể* như `"cá là chim"`).
  - Rà soát mọi slot xuất ra đều có gốc (`p_grounded`).

#### (C) Ước tính tham số & VRAM các cấu hình `[ƯỚC TÍNH]`

| Cấu hình | `d_model` | `n_heads` | `d_ff` | Tổng tham số `[ƯỚC TÍNH]` | Trọng số BF16 | VRAM train ước tính (`B=64, R=8`) | VRAM inference (gồm PyTorch runtime) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1-Tiny` (smoke/CI) | `160` | `4` | `432` | `~2.8M` | `~5.6 MB` | `~0.6–0.9 GB` | `~0.4–0.6 GB` |
| **`v1-Base` (chính)** | **`256`** | **`4`** | **`688`** | **`~7.2M`** | **`~14.4 MB`** | **`~1.1–1.8 GB`** | **`~0.5–0.9 GB`** |
| `v1-Small` (scale sau) | `384` | `6` | `1024` | `~14.8M` | `~29.6 MB` | `~2.2–3.4 GB` | `~0.7–1.2 GB` |

*(Cơ cấu `v1-Base ~7.2M`: Closed primitives & dynamic concept proj `~0.25M` + UTF-8 char OOV encoder `~0.38M` + Comprehension Encoder 2L & Frame Decoder `~2.23M` + O(1) Delta state & local window `~0.45M` + Shared Recurrent Core 2 sub-layers `~2.36M` + Halting/Verifier/Answer Head `~0.75M` + Formula & Collocation Scorer `~0.80M`. Sẽ đo chính xác bằng `sum(p.numel())` và `torch.cuda.max_memory_allocated()` khi code.)*

### 3.5. Schema bộ nhớ dài hạn 4 tầng SQLite (`D:\nhathao\project\manager\data\memory.db` hoặc `D:\ai_data\...`)

| Tầng bộ nhớ | Bảng SQLite chính | Vai trò & chính sách xung đột |
| :--- | :--- | :--- |
| **1. Working** | `sessions`, `working_turns` | Lưu ngữ cảnh phiên hiện tại, snapshot `S_t` (blob BF16 `32 KB`), `W=8` khung gần nhất và ánh xạ đại từ (`he/she/it/nó/anh ấy`). |
| **2. Semantic** | `concepts`, `concept_relations`, `lexicon_en`, `lexicon_vi`, `morphology_irregular`, `semantic_facts` | Từ điển Anh–Việt, bản thể (`IS_A`, `PART_OF`, `HAS_PROP`, `ANTONYM`), từ loại/loại từ tiếng Việt (`con/quả/cái/chiếc`), và sự thật tách rõ `fact_kind`: **`TRANSIENT`** (trạng thái theo thời gian — sự thật mới ghi đè `valid_to_tick` của cái cũ) vs **`DEFINITIONAL`** (luật/định nghĩa — xung đột sẽ giữ cả hai, gắn cờ hỏi `бро`). |
| **3. Episodic** | `episodes`, `corrections`, `replay_buffer` | Nhật ký từng lượt hỏi–đáp, trace suy luận (`R` bước, `p_known`), lỗi từng sai, câu sửa của `бро` và trọng số ưu tiên replay (mẫu bị sửa có độ ưu tiên cao hơn). |
| **4. Procedural** | `formulas`, `collocations`, `induction_candidates` | Khung công thức câu Anh–Việt (slot pattern + ràng buộc hình thái/hư từ + thứ tự từ), bảng collocation kèm điểm tự nhiên (`make + mistake` > `do + mistake`). Cột `status ∈ {'SEED', 'CANDIDATE', 'VERIFIED', 'REJECTED'}` kiểm soát chặt chống nhiễm luật rác. |

### 3.6. Xử lý song ngữ bề mặt (`EN` vs `VI`)

- **Tiếng Anh (`src/representation/en_surface.py`):**
  - Tokenizer tách từ/dấu câu + chuẩn hóa viết tắt cơ bản (`don't → do not`, `isn't → is not`, `I'm → I am`).
  - Lemmatizer + Inflector: tra bảng bất quy tắc (`be/have/do/go/put/take/give/eat/see/child/mouse/...`) trước, sau đó áp quy tắc hình thái (`-s/-es/-ies`, `-ed/-d/-ied`, `-ing`, `a/an/the`).
- **Tiếng Việt (`src/representation/vi_surface.py`):**
  - Chuẩn hóa Unicode **NFC** (tránh lỗi gõ NFD lệch dấu).
  - Tách từ ghép **Longest-Match** dựa trực tiếp trên bảng `lexicon_vi` trong SQLite (thêm từ ghép mới như `"chim cánh cụt"` là nhận ra ngay tức thì!).
  - Tách và lắp **hư từ/phó từ** (`đã`, `đang`, `sẽ`, `không`, `chưa`, `những`, `các`, `mọi`, `rất`) và **loại từ (classifier)** (`con`, `quả/trái`, `cái`, `chiếc`, `quyển`) theo metadata gắn trên từng `CONCEPT`.
- **Từ lạ (OOV):** Không thay mù bằng `<UNK>` vô nghĩa — chạy qua **UTF-8 Byte Encoder** để đoán ngữ cảnh/vai trò sơ bộ, đồng thời bật `OOV_TRIGGER` để model có thể hỏi ngắn gọn đúng ngôn ngữ: *"I don't know the word 'X'. What does it mean?"* / *"Tôi chưa biết từ 'X'. Nó nghĩa là gì?"*.

### 3.7. Chu trình học Wake–Sleep & Cơ chế tự rút công thức

1. **Pha Wake (tương tác thời gian thực — không chạy backward):**
   - Nhận câu → parse → truy xuất SQLite → suy luận `1..R` bước → kiểm chứng → ghép câu → trả lời (kèm trace khi bật `/trace`).
   - Khi `бро` dùng lệnh `/teach` (hoặc câu dạy tự nhiên `"A penguin is a black and white bird."` / `"Chim cánh cụt là một loài chim."`): cập nhật `concepts`, `lexicon_en/vi`, `semantic_facts` ngay lập tức.
   - Khi `бро` sửa câu bằng `/fix <câu đúng>`: ghi vào `corrections` + `replay_buffer` (priority cao), lưu mẫu collocation/công thức vào `induction_candidates` (nếu lệch công thức hiện có), và kiểm tra ghi đè cache tra cứu mẫu cho lượt sau.
2. **Pha Sleep (chạy theo lệnh `/sleep` hoặc định kỳ sau `N` lượt):**
   - **Replay Mixing:** Trộn batch theo tỉ lệ mặc định `40%` mẫu mới / sửa sai + `40%` bài tập tự sinh từ Mini-World (theo cấp độ hiện tại) + `20%` bài ôn cấp độ cũ (chống *catastrophic forgetting*).
   - **Hàm mục tiêu tổng hợp (`L_total`):**
     $$L_{\text{total}} = L_{\text{parse}} + L_{\text{reason}} + \gamma_{\text{halt}} \text{KL}(p_r \,\|\, \text{Geom}(\lambda_p)) + \gamma_{\text{ver}} L_{\text{verifier}} + \gamma_{\text{rl}} L_{\text{RLVR}} + \gamma_{\text{col}} L_{\text{collocation}}$$
     *(trong đó `L_verifier` là BCE hiệu chuẩn cho `p_known/p_consistent/p_grounded`; `L_RLVR` dùng reward `+1` khi hành động/câu trả lời khớp ground-truth Mini-World, `-1` khi sai/mâu thuẫn, `+0.2` khi abstention đúng lúc thiếu thông tin; `L_collocation` là margin/DPO-like ranking loss ưu tiên câu `бро` sửa hơn câu model sinh khô cứng).*
   - **Kiểm tra hồi quy trước khi nhận checkpoint:** Cuối pha *Sleep*, chạy tự động bộ `regression_eval`. Chỉ promote trọng số mới nếu điểm cấp cũ **không tụt quá `2%`**; nếu tụt thì giữ nguyên checkpoint cũ (rollback an toàn).
   - **Rút công thức (`Formula Inducer`):** Gom các cặp `(SemanticFrame, surface_sentence)` đã được xác nhận đúng mà chưa khớp công thức `VERIFIED`; thay các từ open-class bằng placeholder `{ROLE:POS, MORPH}`. Khi một mẫu trừu tượng lặp lại `>= 3` lần và không xung đột cấu trúc: tạo bản ghi `CANDIDATE` trong `induction_candidates`. Chuyển sang `VERIFIED` nếu `бро` `/approve` hoặc (cho bài sandbox) vượt `>= 95%` round-trip accuracy trên `20` tổ hợp ngẫu nhiên.

### 3.8. Ma trận Baseline đối chiếu công bằng

| Model ID | Đặc điểm | Số tham số mục tiêu | Mục đích kiểm chứng |
| :--- | :--- | :---: | :--- |
| **`B0`** | Fixed-Depth Transformer (không lặp trọng số, không `O(1)` Delta state) | `~7.2M` | Mốc chuẩn cơ bản cùng kích thước |
| **`B1`** | Fixed-Depth + Hybrid `O(1)` Delta state | `~7.2M` | Đo riêng tác dụng của trạng thái `O(1)` trên nhớ xa & VRAM |
| **`M1` (chính)** | Adaptive Recurrent Depth (`1..R`) + Hybrid `O(1)` Delta state + Verifier | `~7.2M` | Đo riêng tác dụng của lặp sâu thích ứng & dừng sớm System 1/2 |

---

## 4. Giáo trình "Lớn lên" 5 cấp độ (Developmental Curriculum)

| Cấp độ | Trọng tâm năng lực | Ví dụ EN ↔ VI | Tiêu chí qua cổng (Gate) |
| :-: | :--- | :--- | :--- |
| **Cấp 0** | Từ đơn, bản thể gốc, thuộc tính, đếm cơ bản, nhận diện OOV | `"apple"` ↔ `"quả táo"` (`IS_A fruit`), `"red"` ↔ `"màu đỏ"`, hỏi nghĩa từ lạ | `>= 98%` khớp khái niệm & phát hiện OOV |
| **Cấp 1** | Câu đơn khẳng định/phủ định, chia thì/hình thái EN & hư từ/loại từ VI | `"The cat eats the fish."` / `"Con mèo đã không ăn con cá."` | `>= 95%` đúng nghĩa + `>= 98%` đúng ngữ pháp/hình thái |
| **Cấp 2** | **Tổng quát hóa tổ hợp (OOD split)** & hỏi–đáp chéo ngôn ngữ | Dạy `"Chìa khóa ở trên bàn"` → hỏi `"Where is the key?"` (từ mới ghép vào khuôn cũ chưa từng xuất hiện cùng nhau khi train) | `>= 90%` *zero-shot cross-lingual* & tổ hợp mới |
| **Cấp 3** | Suy luận nhiều bước (2–4 hop), câu ghép (`and/because/if-then`), nhớ hội thoại dài, **biết báo chưa biết** | `"Nam put the key in the red box. Nam moved the red box to the kitchen. Where is the key?"` (`R` bước tăng so với câu 1-hop) | `>= 85%` multi-hop; `>= 90%` abstention khi thiếu dữ liệu; `M1` vượt `B0` |
| **Cấp 4** | Nấc 2 độ trôi chảy: sửa lỗi qua `/fix`, rút công thức `CANDIDATE → VERIFIED`, học biến thể & collocation tự nhiên | Sửa `"do a mistake"` → `"make a mistake"`, rút mẫu câu giao tiếp mới từ hội thoại với `бро` | Cải thiện điểm preference sau `/sleep`, hồi quy cấp 0–3 tụt `<= 2%` |

---

## 5. Lộ trình triển khai & Thay đổi đề xuất (Proposed Changes)

Thực hiện tuần tự theo **4 mốc (Milestones)** để mốc trước xanh test hoàn toàn rồi mới làm mốc sau:

### Mốc M0 — Đồng bộ đặc tả, cấu hình môi trường `D:\` & bộ khung dự án

#### [MODIFY] `PROJECT_SPEC.md`
- Ghi nhận rõ quyết định ưu tiên lõi giao tiếp song ngữ Anh–Việt tổ hợp trước coding (liên kết sang `PLAN.md`), cập nhật trạng thái các mục đã chốt ở Mục 5.1.

#### [NEW] `pyproject.toml`
- Khai báo project Python (`>=3.12,<3.14`), dependencies tối thiểu (`torch`, `numpy`, `pyyaml`, `pytest`, `rich` tùy chọn cho CLI dễ đọc).

#### [NEW] `configs/paths.yaml` & `configs/model_v1.yaml`
- Ép toàn bộ đường dẫn cache, SQLite DB, log JSONL và checkpoint trỏ về `D:\` (tuyệt đối không ghi vào `C:\Users\PC\...`).
- Chứa 3 preset `v1-tiny`, `v1-base`, `v1-small` và tham số `B0`, `B1`, `M1`.

#### [NEW] `scripts/setup_env.ps1`
- Kiểm tra dung lượng trống `C:\` và `D:\`, pagefile hiện tại (cảnh báo nếu `< 32 GB`), `LongPathsEnabled`, workload MSVC trong VS 2022.
- Đặt biến cache trong phiên (`UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TORCH_HOME`, `HF_HOME` về `D:\ai_cache\...`), tạo venv tại `D:\nhathao\project\manager\.venv` bằng `uv`, cài PyTorch CUDA tương thích driver `610.88` (dùng wheel ổn định nhất hỗ trợ `sm_86` và Python đã chọn — ưu tiên `Python 3.12` qua `uv` nếu `3.13` thiếu wheel CUDA).

---

### Mốc M1 — Kho tri thức SQLite 4 tầng, Hạt giống & Tầng bề mặt EN–VI

#### [NEW] `src/memory/schema.sql` & `src/memory/store.py`
- Khởi tạo 4 tầng SQLite (`Working`, `Semantic`, `Episodic`, `Procedural`), WAL mode, truy vấn fact theo entity/relation/embedding nhẹ, xử lý xung đột `TRANSIENT` vs `DEFINITIONAL`, quản lý hàng đợi `induction_candidates`.

#### [NEW] `data/seed/*.json`
- `concepts.json` (~200 khái niệm Anh–Việt có phân cấp `IS_A`, thuộc tính, phân loại từ), `lexicon_en.json`, `lexicon_vi.json`, `morphology_en.json`, `formulas_en.json` (~20 công thức Cấp 0–3), `formulas_vi.json` (~20 công thức Cấp 0–3), `collocations.json` (tập nền nhỏ ~30 cụm).

#### [NEW] `src/representation/frames.py`
- Định nghĩa `SemanticFrame`, enums đóng (`Intent`, `Role`, `Polarity`, `Tense`, `Aspect`, `Modality`, `ClauseOp`), serializer JSON/tensor và bộ kiểm tra hợp lệ (`validate_frame`).

#### [NEW] `src/representation/en_surface.py` & `src/representation/vi_surface.py` & `src/representation/oov.py`
- Tách từ/lemma/chia hình thái EN; chuẩn hóa NFC, tách từ ghép longest-match, hư từ và loại từ VI; mã hóa UTF-8 byte cho OOV và phát hiện từ lạ.
- Bộ `SurfaceRealizer` sinh câu EN/VI từ `(SemanticFrame, Formula)`.

---

### Mốc M2 — Thế giới mô phỏng mini & Hợp đồng `Environment ↔ Brain`

#### [NEW] `src/env/interface.py`
- Hợp đồng cứng `Observation`, `Action`, `Feedback`, `BrainInterface`, `EnvironmentInterface` (dùng chung cho Mini-World, Chat tương tác và cả sandbox coding sau này).

#### [NEW] `src/env/mini_world.py`
- Mô phỏng thế giới xác định (seed cố định): phòng, vật chứa đóng/mở (`box`, `bag`, `cabinet`), vật thể có màu/kích thước/số lượng, tác nhân (`agent`), các hành động `move/put/take/open/close/give/eat/count`, lịch sử `tick`, suy luận bắc cầu vị trí (`A in B` và `B in C` → `A in C`), kiểm tra câu hỏi thiếu thông tin (`UNKNOWN`).

#### [NEW] `src/env/curriculum_gen.py`
- Bộ sinh bài tập Cấp 0–3 đối xứng EN & VI kèm **Compositional OOD Split** (tách riêng các cặp `(concept, formula)` và `(entity, location)` cấm xuất hiện ở tập train để test khả năng ghép mới thực sự).

---

### Mốc M3 — Lõi nơ-ron (`M1`), Baselines (`B0/B1`), Wake–Sleep & Ablation

#### [NEW] `src/core/dynamic_embed.py`
- Closed-class embeddings + dynamic ontology/property concept pooling + per-turn entity slot pointer table + UTF-8 byte OOV encoder.

#### [NEW] `src/core/working_memory.py`
- Gated Delta-Rule `O(1)` associative linear state (BF16/FP32-accum bảo toàn ổn định số) + local sliding-window attention (`W = 8`) + external memory cross-attention (`K = 16`).

#### [NEW] `src/core/reasoning_core.py`
- `SharedReasonBlock`, input injection, PonderNet halting gate, Verifier head (`p_known`, `p_consistent`, `p_grounded`), Answer Frame Decoder và Formula/Collocation Scorer.

#### [NEW] `src/core/brain.py` & `src/core/baselines.py`
- Lắp ráp hoàn chỉnh `CompositionalBrain` (`M1`) cùng `FixedDepthBaseline` (`B0`) và `FixedDepthDeltaBaseline` (`B1`).

#### [NEW] `src/learning/replay.py`, `src/learning/losses.py`, `src/learning/sleep_trainer.py`, `src/learning/formula_inducer.py`
- Prioritized Replay Buffer (tỉ lệ `40/40/20`), multi-task + RLVR + collocation ranking loss, BF16 trainer với checkpoint rollback khi tụt hồi quy `> 2%`, và bộ rút công thức/collocation `CANDIDATE`.

---

### Mốc M4 — Giao diện dạy tương tác CLI & Bộ benchmark

#### [NEW] `scripts/chat.py`
- CLI REPL tương tác song ngữ Anh–Việt: chat tự nhiên, nhận lệnh `/teach`, `/fix`, `/sleep`, `/trace` (in `SemanticFrame`, số vòng `R`, xác suất dừng, `p_known/p_consistent`, công thức đã chọn), `/candidates`, `/approve <id>`, `/reject <id>`, `/world`, `/import <file>`, `/stats`.

#### [NEW] `scripts/train_curriculum.py`, `scripts/eval_suite.py`, `scripts/benchmark_vram.py`
- Train lần lượt `B0`, `B1`, `M1` trên cùng seed/compute, ghi log JSONL/CSV trên `D:\`, xuất bảng so sánh độ chính xác Cấp 0–3, cross-lingual transfer, số vòng lặp `R` theo độ khó (1-hop vs 3-hop) và biểu đồ VRAM từ `10 → 100 → 1,000` lượt hội thoại.

---

## 6. Kế hoạch kiểm chứng (Verification Plan)

### 6.1. Automated Tests (`pytest`)
Sau mỗi mốc, chạy `.venv\Scripts\python.exe -m pytest -v`:
- `tests/test_memory_store.py`: Schema 4 tầng SQLite, xung đột `TRANSIENT` (ghi đè có `valid_to_tick`) vs `DEFINITIONAL` (bật cờ conflict), chuyển trạng thái `CANDIDATE → VERIFIED`.
- `tests/test_surface_roundtrip.py`: Chia động từ/danh từ/mạo từ EN (cả bất quy tắc); chuẩn hóa NFC, tách từ ghép longest-match, hư từ và loại từ VI; round-trip `(SemanticFrame → EN/VI → parse → SemanticFrame)` đạt `100%` trên toàn bộ công thức hạt giống; nhận diện OOV.
- `tests/test_mini_world.py`: Tính xác định theo seed, bắc cầu vị trí `2–4` hop, từ chối hành động vô lý (lấy đồ trong hộp đang đóng), phát hiện thiếu thông tin (`UNKNOWN`), tách tập OOD không rò rỉ dữ liệu train.
- `tests/test_math_and_shapes.py`: Shape tensor toàn pipeline, kiểm tra không có `NaN/Inf` dưới BF16, kiểm tra backward flow cho mọi tham số trainable, kiểm tra **ổn định phổ của Gated Delta-Rule** (norm `S_t` không bùng nổ sau `10,000` bước cập nhật ngẫu nhiên).
- `tests/test_zero_retrain_concept.py`: Thêm 1 khái niệm mới tinh vào SQLite ở pha *Wake* (không chạy backward) và xác nhận pipeline nhận diện + gán slot + sinh câu đúng cả Anh lẫn Việt.
- `tests/test_formula_inducer.py`: Nạp `>= 3` câu sửa mẫu mới, xác nhận sinh đúng `CANDIDATE`, không tự promote trước khi duyệt, và rollback checkpoint khi giả lập tụt hồi quy `> 2%`.

### 6.2. Benchmarks & Ablation trên RTX 3060
- `scripts/benchmark_vram.py`: Đo `torch.cuda.max_memory_allocated()` ở `10`, `100`, `500`, `1,000` lượt hội thoại — xác nhận VRAM `M1` phẳng `O(1)` và suy luận `<= 2–4 GB` VRAM.
- `scripts/eval_suite.py`: So sánh `B0` vs `B1` vs `M1` trên cùng ngân sách tham số/compute qua 5 chỉ số:
  1. Cấp 0–1 in-distribution accuracy (EN & VI)
  2. Cấp 2 **Compositional OOD** & **Cross-Lingual Zero-Shot Transfer** (`VI → EN` và `EN → VI`)
  3. Cấp 3 **Multi-Hop Reasoning** (so số bước dừng trung bình `E[R]` giữa 1-hop và 3-hop)
  4. **Associative Recall** (nhớ sự thật ở lượt cách xa `50–200` lượt)
  5. **Abstention Calibration** (tỉ lệ nói *"chưa biết"* đúng khi thiếu dữ liệu vs tỉ lệ bịa)

### 6.3. Kiểm chứng thủ công tương tác (Manual Verification)
Chạy `scripts/chat.py --trace` và thử 5 kịch bản thực tế:
1. Dạy một từ mới song ngữ (ví dụ `penguin` / `chim cánh cụt` là `bird`) → hỏi lại ngay bằng cả Anh và Việt (không `/sleep`).
2. Dạy một sự thật bằng tiếng Việt → hỏi bằng tiếng Anh → kiểm tra câu trả lời + trace `SemanticFrame`.
3. Hỏi một điều chưa từng dạy → xác nhận model báo chưa biết thay vì bịa.
4. Dạy sự thật mâu thuẫn loại *định nghĩa* → xác nhận model phát hiện và hỏi xác nhận; cập nhật *vị trí mới* → xác nhận model cập nhật trạng thái theo thời gian.
5. Dùng `/fix` sửa cách diễn đạt khô thành tự nhiên → chạy `/sleep` → kiểm tra câu trả lời mới và danh sách `/candidates`.

---

## 7. Rủi ro kỹ thuật & điểm dừng sớm

1. **Tụt hồi quy khi Sleep:** Giảm bằng tỉ lệ replay `40/40/20` + cổng rollback tự động `<= 2%`.
2. **Cổng dừng sớm PonderNet sụp về `R=1` hoặc luôn kẹt `R=R_max`:** Giảm bằng lịch warmup (ep đầu ép chạy đủ bước cố định rồi mới bật KL halting) và theo dõi histogram `R` theo độ khó.
3. **Wheel PyTorch CUDA cho `Python 3.13.17`:** Nếu bản PyTorch CUDA ổn định chưa có wheel tốt cho Python 3.13 trên Windows tại thời điểm cài, `uv` sẽ tự tải `Python 3.12` cục bộ vào thư mục trên `D:\` (không đụng Python global trên `C:\`).
4. **Dữ liệu hạt giống `~200` khái niệm bị khô ở Nấc 1:** Đúng thiết kế đã chốt — ưu tiên 100% đúng nghĩa/logic ở Nấc 1 trước, rồi mở rộng từ vựng qua `/teach` hoặc `/import` (TSV/JSON có cấu trúc, không dùng trọng số LLM ngoài) và nâng độ tự nhiên ở Nấc 2.

---

## 8. Quyết định vận hành đã chốt cho Mốc M0 `[ĐÃ CHỐT]`

- **Pagefile & Long Paths:** `LongPathsEnabled = 1` đã bật sẵn (đo trực tiếp từ registry). Cung cấp lệnh PowerShell Admin để chủ dự án tự chuyển/nâng pagefile lên `D:\pagefile.sys` (`32–64 GB`).
- **Đường dẫn lưu trữ trên `D:\`:** `D:\ai_cache\` cho cache tải gói/tạm thời (`UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TORCH_HOME`, `HF_HOME`, `UV_PYTHON_INSTALL_DIR`, `TEMP`/`TMP`), và `D:\nhathao\project\manager\{data,checkpoints,logs}\` cho dữ liệu dự án.
- **Đồng bộ `PROJECT_SPEC.md`:** Đã duyệt cập nhật đồng bộ với `PLAN.md`.
