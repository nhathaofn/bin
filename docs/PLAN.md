# PLAN — `bin`: Kiến Trúc & Kế Hoạch Triển Khai Model AI Giao Tiếp Song Ngữ Tự Học Từ Con Số 0

- **Ngày tạo / cập nhật:** 2026-12-09 *(đối chiếu docs ↔ code sau Waves 1–3; tham số chuẩn hóa theo Wave 2 `a9a6025`)*
- **Tên dự án, package & model:** **`bin`** (`bin==0.1.0`)
- **Trạng thái:** `[ĐÃ HOÀN TẤT M0 + M1 + M2 + M3 + M4 — ĐÃ ĐỒNG BỘ 26 NGHIÊN CỨU — SẴN SÀNG HUẤN LUYỆN DÀI HẠN]`
- **Thư mục dự án:** `D:\nhathao\Projects\bin` (máy chính `NHATHAO`)
- **Tài liệu liên kết:**
  - [PROJECT_SPEC.md](PROJECT_SPEC.md) — Đặc tả dài hạn & thông số phần cứng `[ĐÃ ĐO]` (`NHATHAO`: Windows 11 Home `26H2`, `i5-13420H` `8C/12T`, **RTX 3050 6 GB Laptop** `75W` `sm_86` trống `6002 MiB`, driver `560.94` / CUDA `12.6`, BF16 GEMM **`18.80 TFLOPS`**, RAM `16 GB` DDR5-5600, pagefile auto `~2.62 GB` trên `C:\`, `LongPathsEnabled = 1`, NVMe `SKHynix 1 TB`, `C:\` trống `304.44 GB`, `D:\` trống `147.20 GB`, `.venv` `CPython 3.13.18` + `torch==2.14.1+cu126`).
  - **[AI_RESEARCH_FOUNDATIONS.md](AI_RESEARCH_FOUNDATIONS.md)** — Cơ sở nghiên cứu đầy đủ (7 kỷ nguyên AI, 10 lớp kỹ thuật, lời giải 5 rủi ro, đặc tả toán học–ma trận–tensor contract, bằng chứng phản biện & thẩm định khả thi, **26 công trình đã kiểm chứng arXiv ID**). *Mỗi mục và từng file trong kế hoạch này đều gắn link trực tiếp tới đúng dòng công thức cần tra cứu.*
  - [configs/model.yaml](../configs/model.yaml) · [configs/paths.yaml](../configs/paths.yaml) · [src/config.py](../src/config.py) · [src/experiment.py](../src/experiment.py) · [requirements.lock](../requirements.lock)
- **Quy ước nhãn độ tin cậy:**
  - `[ĐÃ CHỐT]`: Quyết định kiến trúc từ chủ dự án.
  - `[ĐÃ ĐO]`: Số liệu đo trực tiếp trên `NHATHAO` (`2026-12-07`–`2026-12-09`, gồm `sum(p.numel())` post-Wave-2 `a9a6025` và `scripts/benchmark_vram.py` M4).
  - `[TÍNH TOÁN GIẢI TÍCH]`: Tổng tham số/bộ nhớ/phổ tính bằng Python trên công thức ma trận trước khi có code M3 (đã đối chiếu với `sum(p.numel())` ở [Mục 4.6](AI_RESEARCH_FOUNDATIONS.md#L457)).
  - `[ƯỚC TÍNH]`: Khoảng dự phóng hiệu năng/VRAM dài hạn trước khi hoàn tất huấn luyện đầy đủ.

> [!IMPORTANT]
> **Bản chất & phạm vi dự án:** **`bin` KHÔNG phải LLM** pretrain next-token trên corpus khổng lồ ([so sánh 10 trục LLM vs. `bin`](AI_RESEARCH_FOUNDATIONS.md#L41)). Giai đoạn hiện tại tạm gác nhánh **coding** để dựng và kiểm chứng **lõi tư duy + giao tiếp song ngữ Anh–Việt đối xứng** từ trạng thái trắng tinh (*blank slate*). Cả giao diện `Environment ↔ Brain` **lẫn** biểu diễn đồ thị lõi **`BinGraph`** đều được thiết kế tổng quát để cắm **Code Property Graph (`AST+CFG+PDG`)** và sandbox lập trình ở Chặng 3 **mà không phải đập lõi viết lại** ([Mục 3.4 — Giải pháp độ vênh Coding](AI_RESEARCH_FOUNDATIONS.md#L167)) *(lưu ý `RP-19`: `signed int64 E_mask` hiện dùng `62/63` bit `0..61`, chỉ còn bit `62` trống nên mở rộng `> 1` kiểu cạnh Code ở Chặng 3 sẽ cần nới kiểu bitmask)*.

> [!WARNING]
> **Ràng buộc phần cứng `NHATHAO` & giới hạn kỳ vọng thực tế:**
> - **Phần cứng:** RTX 3050 6 GB Laptop (`6002 MiB` trống, driver `560.94` / CUDA `12.6`), RAM `16 GB` (`num_workers = 0` trên Windows để tránh spawn nhân đôi commit DLL PyTorch), `rtx3050-6gb` dùng AMP (`param=float32`, `compute=bfloat16`, `state=float32`), `fused AdamW`, `batch=64×1` *(`grad_accum=1`; `SleepTrainer` hiện bỏ qua `grad_accum > 1`)*, `target_vram_gb=5.0`. Khi scale lên `bin-small`/`bin-medium`, dự kiến bật `grad_checkpointing=true` *(lưu ý: cờ config hiện chưa nối `torch.utils.checkpoint` trong code)* và cân nhắc nâng pagefile lên `24–32 GB`.
> - **Phạm vi thực tế của `bin-base` (`8,494,172` params ≈ `8.49M` `[ĐÃ ĐO — post-Wave-2 a9a6025]`):** Xem [Bảng thẩm định độ khả thi](AI_RESEARCH_FOUNDATIONS.md#L517) — `bin-base` **không** nhắm chat bách khoa mở hay sửa repo 100K dòng; sức mạnh thật đến từ **Mini-World + MLC episodes động + SQLite/PPR + ràng buộc cấu trúc rời rạc**.

---

## 1. Mục tiêu bài toán (Goal Description)

Xây dựng từ đầu model **`bin`** — hệ thống **Cognitive Neuro-Symbolic AI giao tiếp song ngữ Anh–Việt** không dùng trọng số/model có sẵn và không pretrain đọc văn bản thụ động ([7 kỷ nguyên AI & vị trí `bin`](AI_RESEARCH_FOUNDATIONS.md#L15)):

1. **Tách "tri thức / từ điển / công thức" khỏi "não tư duy":** Kho ngoài SQLite 4 tầng giữ từ vựng, khái niệm, quan hệ bản thể, luật chia từ, construction ngữ pháp, collocation và ký ức. Mạng nơ-ron siêu gọn (`bin-base` `M1`: **`8,494,172`** tham số `[ĐÃ ĐO — post-Wave-2 a9a6025]`; mốc M3 tiền-Wave-1/2 `8,501,085`, ước tính giải tích ban đầu `8.37M`) chỉ học **thuật toán hiểu, suy luận đa bước, truy xuất chủ động, kiểm chứng tự tin/mâu thuẫn và lựa chọn diễn đạt**.
2. **Song ngữ đối xứng qua một lõi đồ thị chung (*Interlingua `BinGraph`*):** Tiếng Anh và tiếng Việt là 2 bộ adapter bề mặt *gợi ý mềm* (**Neural-First**, cấm luật tay làm hộ phần hiểu — [Mục 3.1](AI_RESEARCH_FOUNDATIONS.md#L81)), cùng ánh xạ về **`BinGraph`** (`SemanticFrame` là view ngôn ngữ tự nhiên). Dạy sự thật bằng tiếng Việt (`"Con mèo ở trong hộp"`), hỏi bằng tiếng Anh (`"Where is the cat?"`) vẫn suy luận và đáp đúng (`"The cat is in the box."`).
3. **Lớn lên như trẻ nhỏ + học kỹ năng "học từ mới" (*MLC*):** Khởi đầu từ hạt giống sạch (`219` khái niệm, `40` EN / `39` VI construction nền trong `data/seed/`; mục tiêu ban đầu `~150–300` / `~15–25`), neo nghĩa trong **thế giới mô phỏng mini (Mini-World)** kết hợp **episode động kiểu MLC** (từ giả + `IS_A` ngay trong ngữ cảnh — *Nature* 2023) và **dạy/sửa trực tiếp qua chat**.
4. **Học liên tục bền bỉ — chống cả *quên* lẫn *chai lì*:** Vận hành theo chu trình **Wake–Sleep (CLS)**:
   - *Wake:* ghi tức thì vào SQLite kèm **chỉ số bất ngờ (*surprise*)** kiểu Titans và `teacher_logits` (không backward nóng).
   - *Sleep:* Replay `40/40/20` + **DER++** (chống *catastrophic forgetting*) + **Continual Backpropagation** (chống *loss of plasticity*, *Nature* 2024) + **EMA `0.999`** + tự rút construction theo **MDL/Stitch** + cổng **rollback `<= 2%`**.

---

## 2. Bảng quyết định kiến trúc đã chốt (`13/13` + nâng cấp P0 từ nghiên cứu)

| STT | Nhánh | Quyết định | Trạng thái | Phương án đã chốt & nâng cấp chính xác | Tham chiếu |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | Phạm vi | Ngôn ngữ giao tiếp đầu tiên | `[ĐÃ CHỐT]` | Song ngữ Anh–Việt (1 lõi khái niệm chung, 2 kho từ vựng & 2 bộ construction tách rời) | [Phần 1.2](AI_RESEARCH_FOUNDATIONS.md#L41) |
| 1b | Phạm vi | Chế độ vận hành song ngữ | `[ĐÃ CHỐT]` | Đối xứng qua lõi chung ngay từ đầu (hỏi ngôn ngữ nào đáp ngôn ngữ đó, chuyển giao Anh ↔ Việt & dịch) | [Phần 1.2](AI_RESEARCH_FOUNDATIONS.md#L41) |
| 2 | Neo nghĩa | *Symbol Grounding* | `[ĐÃ CHỐT]` | Hybrid: Mini-World xác định (kèm **MLC dynamic episodes** & **20–30% câu tự nhiên nhiễu**) + dạy/sửa qua chat | [Mục 3.1](AI_RESEARCH_FOUNDATIONS.md#L81) · [Mục 6.1](AI_RESEARCH_FOUNDATIONS.md#L535) |
| 3 | Chuẩn đầu ra | Độ trôi chảy giai đoạn 1 | `[ĐÃ CHỐT]` | 2 nấc: Nấc 1 đúng nghĩa/logic/cấu trúc → Nấc 2 mở rộng biến thể, ngữ khí & collocation qua `/fix` (**SimPO**) | [Mục 3.5](AI_RESEARCH_FOUNDATIONS.md#L192) · [Mục 4.4](AI_RESEARCH_FOUNDATIONS.md#L402) |
| 4 | Tỉ trọng | Neural vs. Symbolic | `[ĐÃ CHỐT]` | Neuro-Symbolic tách lớp **Neural-First** (frontend chỉ sinh *Soft Lexicon Lattice*, cấm luật tay phán quyết `intent/role`) | [Mục 3.1](AI_RESEARCH_FOUNDATIONS.md#L81) |
| 5 | Biểu diễn | Ý nghĩ trung gian | `[ĐÃ CHỐT]` | Đồ thị quan hệ có kiểu **`BinGraph`** (không đánh số biến chuỗi tùy tiện kiểu ReCOGS); `SemanticFrame` là view EN–VI, mở rộng thẳng sang **Code Property Graph** ở Chặng 3 | [Mục 3.4](AI_RESEARCH_FOUNDATIONS.md#L167) · [Mục 5.1](AI_RESEARCH_FOUNDATIONS.md#L506) |
| 6 | Bề mặt | Đơn vị vào/ra | `[ĐÃ CHỐT]` | Song song **UTF-8 byte stream** + **Soft Lexicon Lattice** (EN lemma+morph; VI NFC, ứng viên từ ghép chồng lấn, hư từ, loại từ, **tách Pragmatic Wrapper**) + chủ động hỏi OOV (**Active Inference**) | [Mục 3.1](AI_RESEARCH_FOUNDATIONS.md#L81) · [Mục 3.5](AI_RESEARCH_FOUNDATIONS.md#L192) |
| 7 | Tư duy | `Reasoning Core` | `[ĐÃ CHỐT]` | **Dual-State `(Z_r, Y_r)`** lặp sâu `1..R` (TRM), **Edge-Biased Graph Attn** (NO RoPE), `Slot Attention` trích slot, **TBPTT + Depth Sampling** (Huginn), halting **`convergence` + `Q_head` BCE** (`ponder_kl` để ablation), + **JEPA World Model** + **Verifier hiệu chuẩn Conformal** | [Mục 4.3(2b–8)](AI_RESEARCH_FOUNDATIONS.md#L298) · [Mục 4.4](AI_RESEARCH_FOUNDATIONS.md#L402) |
| 8 | Nhớ ngắn hạn | Ngữ cảnh & Retrieval | `[ĐÃ CHỐT]` | **Gated Delta-Rule đối xứng `O(1)` với trị riêng âm `β_t ∈ (0, 2)`** (`64 KB` FP32 / `32 KB` BF16) + cửa sổ cục bộ `W=8` + **Retrieval 2 tầng: Hybrid Vector (`embed BLOB`, `0.4`) + PPR (`0.6`) & `ActiveRetrievalHead` giữa vòng lặp** | [Mục 3.2](AI_RESEARCH_FOUNDATIONS.md#L105) · [Mục 4.3(4)](AI_RESEARCH_FOUNDATIONS.md#L316) |
| 9 | Nhớ dài hạn | Kho SQLite, Vector & Đóng gói | `[ĐÃ CHỐT]` | Tách **`base_knowledge.db`** (tri thức nền + **cột `embed BLOB` `fp16`**, pack chia sẻ) vs **`user_memory.db`** (ký ức riêng tư / replay), rút mẫu **CxG 3 tầng + MDL Top-Down (Stitch)**, đóng gói portable **`.binpkg`** | [Mục 3.5](AI_RESEARCH_FOUNDATIONS.md#L192) · Mục 3.9 |
| 10 | Học & ổn định | Thuật toán học | `[ĐÃ CHỐT]` | **Wake–Sleep**: AMP `fp32/bf16`, `fused AdamW`, lịch **`WSD`**, **µP**, **EMA `0.999`**, **4 pha `loss_stages`**, **Dr. GRPO**, **SimPO**, **DER++**, **Continual Backprop** & rollback `<= 2%` | [Mục 3.3](AI_RESEARCH_FOUNDATIONS.md#L142) · [Mục 4.4–4.5](AI_RESEARCH_FOUNDATIONS.md#L402) |
| 11 | Dữ liệu | Hạt giống ban đầu | `[ĐÃ CHỐT]` | `219` khái niệm EN–VI + `40` EN / `39` VI construction nền + `297` EN / `335` VI lexicon + `134` bất quy tắc EN + `20` wrapper VI/EN + `36` collocation | Mốc M1 |
| 12a | Stack | Prototype runtime | `[ĐÃ CHỐT]` | `Python 3.13.18` (`.venv` via `uv 0.13.13`) + `torch==2.14.1+cu126` + `SQLite 3.54.1` (WAL) + `numpy`, `pyyaml`, `pytest`, `rich`, `ruff` | [PROJECT_SPEC.md](PROJECT_SPEC.md) |
| 12b | Quy mô | Tham số & VRAM đích | `[ĐÃ CHỐT]` | Lõi siêu gọn `1.75M–44.61M` (`bin-base` `M1`: **`8,494,172`** ≈ **`8.49M`**, `bin-medium` `44.61M` `[ĐÃ ĐO — post-Wave-2 a9a6025]`; M3 gốc `8,501,085`; ước tính giải tích tiền-M3: `8.37M` đầy đủ / `6.95M` rút gọn), đích suy luận `<= 2–4 GB` VRAM *(đo thật `49.47 MiB`)* | [Mục 4.6](AI_RESEARCH_FOUNDATIONS.md#L457) |

---

## 3. Thiết kế kiến trúc sâu (đã chuẩn hóa theo [AI_RESEARCH_FOUNDATIONS.md](AI_RESEARCH_FOUNDATIONS.md))

*Mọi công thức đầy đủ, chứng minh phổ và bảng `shape/dtype/mask` nằm tại [AI_RESEARCH_FOUNDATIONS.md — Phần 4](AI_RESEARCH_FOUNDATIONS.md#L219).*

### 3.1. Sơ đồ luồng dữ liệu tổng thể (`Wake` & `Sleep` + `Active Multi-Hop Retrieval`)

```mermaid
flowchart TD
    ENV["Environment (Mini-World / Chat / Phase-3 Code Sandbox)"] -->|"observe(text, lang, state_delta)"| SURF["Hybrid Soft Surface (UTF-8 Bytes + Soft SQLite Lexicon Lattice)"]
    SURF -->|"OOV / high epistemic uncertainty"| ASK["Clarification Path (Active Inference EFE)"]
    SURF --> PRE["PRELUDE: Surface Encoder (2L, RoPE 1D) + Slot Attention (M=32)"]
    PRE -->|"BinGraph (X_node, E_type)"| PPR["Tier-1 Retrieval: Hybrid Vector Cosine (0.4) + Sparse PPR (0.6) -> K_0=12"]
    PPR --> BUF["External Fact Buffer M_ext (cap K_max=24)"]
    BUF --> CORE["CORE: Shared Dual-State Block (Z_r, Y_r | r=1..R | NO RoPE | Edge-Biased Attn)"]
    WM["Working Memory (Symmetric Delta-Rule beta in 0..2 + W=8 Window)"] <--> CORE
    CORE -->|"g_ret > tau_ret & hops < 3"| ACTRET["Tier-2 ActiveRetrievalHead (bridge slot + rel query -> +4 facts)"]
    ACTRET --> SQL["SQLite Dual-DB + embed BLOB (base_knowledge.db + user_memory.db)"]
    SQL <--> PPR
    SQL --> BUF
    CORE --> JEP["Latent World Model JEPA (EMA stop-grad target)"]
    CORE --> HALT["Halting Gate (Convergence delta_z + Q_head BCE | PonderNet ablation)"]
    CORE --> VER["Verifier Head (p_known, p_consistent, p_grounded + Conformal q_hat)"]
    VER -->|"abs(C(x)) == 0"| ABST["Abstain (I don't know / Toi chua biet)"]
    VER -->|"abs(C(x)) > 1 or conflict"| CONF["Clarify / Conflict Resolver (TRANSIENT vs DEFINITIONAL)"]
    VER -->|"abs(C(x)) == 1"| CODA["CODA: Constrained Pointer-Generator Decoder (Grammar Mask + Copy SLOT_i)"]
    CODA --> COMP["Construction & Collocation Scorer (24-d feat + muP bilinear)"]
    COMP --> REAL["Surface Realizer + Pragmatic Wrapper (EN Inflector / VI Particles)"]
    REAL -->|"act(text_out, action_cmd, trace)"| ENV
    ENV -->|"feedback(reward, /teach, /fix)"| WAKE["Wake Writer (SQLite + Titans Surprise + teacher_logits)"]
    WAKE --> SQL
    SQL -.->|"Sleep trigger (/sleep)"| SLEEP["Sleep Consolidator (AMP BF16 + DER++ + Dr.GRPO + SimPO + Continual Backprop)"]
    SLEEP -.->|"EMA weights (pass regression <= 2%)"| CORE
    SLEEP -.->|"CxG + MDL/Stitch candidates + Dreaming"| SQL
    SQL -.->|"export_bundle.py (WAL checkpoint + scrub)"| PKG["Portable .binpkg (weights.pt / opt. safetensors + scrubbed base_knowledge.db + manifest.json)"]
```

### 3.2. Thêm từ mới không cần train lại (`Dynamic Concept` + `Slot Attention`)

Chi tiết toán học: [Mục 4.3(1)](AI_RESEARCH_FOUNDATIONS.md#L276) và [Mục 4.3(2b)](AI_RESEARCH_FOUNDATIONS.md#L298).

1. **Closed-Class Primitive Embeddings (`43,776` params ≈ `43.8K` trên `bin-base` post-Wave-2):** Sinh **tự động từ Python `Enum`** ở M1 (`Domain`, `Intent`, `NodeKind`, `EdgeType`, `ModifierFlag`, `Lang`, `PosTag`) — không gõ cứng số lượng trong YAML ([`structure` trong `configs/model.yaml`](../configs/model.yaml)). Các bảng chưa dùng trong forward (`domain_embed`, `closed_embed.intent_embed`, `node_kind_embed`) tắt mặc định qua `include_unused_embeds=False` (`51,456` nếu bật; `151,040` tính cả `DynamicConceptEncoder` + `FactEncoder`).
2. **Open-Class Concept Prototype (lưu ngoài SQLite, `d_c = 64`):**
   $$\mathbf{e}(c) = \text{RMSNorm}\!\Big(W_{\text{onto}}\,\overline{\mathbf{e}}_{\text{onto}}(\mathcal{A}(c)) + W_{\text{prop}}\,\overline{\mathbf{v}}(\mathcal{P}(c)) + W_{\text{id}}\,\mathbf{v}_c\Big)$$
   Từ mới khởi tạo $\mathbf{v}_c = \mathbf{0}$ nên kế thừa ngay ngữ nghĩa tổ tiên (`IS_A`) và thuộc tính (`HAS_PROP`) ngay ở pha *Wake* với `0` bước backward. *(`concept_encoder.w_id` được giữ có chủ đích cho cột `concepts.embed` tùy chọn; `0/219` seed concept điền `embed` mặc định.)*
3. **Competitive `Slot Attention` (`SLOT_0 .. SLOT_31`, `arXiv:2006.15055`):** Dùng **softmax cạnh tranh theo trục slot `M`** qua `2–3` vòng GRU để buộc các slot tranh giành các thực thể *khác nhau* (tránh 2 slot sụp trùng vào cùng 1 danh từ). Lõi thao tác qua **con trỏ slot** (không đánh số biến chuỗi tùy tiện `x_1..x_47` theo bài học **ReCOGS** — [Mục 5.1](AI_RESEARCH_FOUNDATIONS.md#L506)).

### 3.3. Biểu diễn lõi hợp nhất: `BinGraph` (và View `SemanticFrame` cho EN–VI)

Chi tiết ánh xạ sang Coding Agent: [Mục 3.4 — Unified Typed Relational Graph](AI_RESEARCH_FOUNDATIONS.md#L167).

Thay vì khóa chặt lõi nơ-ron vào cấu trúc câu tự nhiên, `SharedReasonBlock` **chỉ đọc/ghi `BinGraph` $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{g}_{\text{root}})$**:

```python
@dataclass(frozen=True)
class GraphNode:
    slot_id: int                    # 0..M-1 (cục bộ theo lượt, không dùng var-id toàn cục)
    kind: NodeKind                  # ENTITY, EVENT_PRED, PROPERTY, LITERAL, CLAUSE, SYMBOL_CODE, ...
    concept_id: str | None          # e.g. "CONCEPT:cat" (None nếu OOV/ẩn)
    modifiers: int                  # Bitmask cờ đóng (NEG, PAST, PRES, FUT, PROG, DEF, PLURAL, ASYNC, ...) (+ literal_value, metadata)

@dataclass(frozen=True)
class GraphEdge:
    src: int                        # slot_id nguồn
    dst: int                        # slot_id đích
    edge_type: EdgeType             # NL: AGENT, THEME, AT_IN, IS_A, BECAUSE... | Code: AST_CHILD, CFG_NEXT, READS, WRITES...

@dataclass(frozen=True)
class BinGraph:
    domain: Domain                  # NL | CODE
    intent: Intent                  # ASSERT, ASK_WH, ASK_YN, COMMAND, TEACH_WORD, CORRECT, TRANSLATE, CLARIFY, ABSTAIN...
    nodes: tuple[GraphNode, ...]    # |V| <= max_entity_slots (32)
    edges: tuple[GraphEdge, ...]
    query_slots: tuple[int, ...]    # Slot đích cần hỏi / định vị lỗi
    target_lang: Lang | None = None
    nuance_vec_ref: int | None = None  # Trỏ z_nuance (sắc thái lịch sự/ngữ khí, tách khỏi khung lõi; + source_lang, pragmatic_tags)
```

- **`SemanticFrame`** (`src/representation/frames.py`) là **adapter / dataclass view thân thiện** cho EN–VI cung cấp `to_bin_graph()` và `from_bin_graph()` **bảo toàn 100% thông tin**.
- Ví dụ chuyển giao chéo:
  - Dạy (VI): `"Con mèo ở trong cái hộp đỏ ạ."` → tách wrapper `"ạ"` (`polite`) → `SemanticFrame(ASSERT, PRED:AT_IN, THEME=cat, LOCATION=box[red])` → `BinGraph` → lưu `semantic_facts (TRANSIENT, tick=t)`.
  - Hỏi (EN): `"Where is the cat?"` → `BinGraph(ASK_WH, query_slots=(loc_slot,))` → suy luận → `ASSERT(PRED:AT_IN, THEME=E0, LOCATION=E1)` → `"The cat is in the red box."`.
- **Chặng 3 (Coding):** Chỉ cần viết adapter `CodeGraph` từ **Tree-sitter (`AST + CFG + PDG/DFG` — Code Property Graph, 2014)** ánh xạ sang cùng `BinGraph`, giữ nguyên lõi suy luận *(lưu ý: `signed int64 E_mask` hiện dùng `62/63` bit `0..61`, chỉ dư bit `62`, nên cần nới kiểu bitmask nếu thêm `> 1` kiểu cạnh Code mới)*.

### 3.4. Tóm lược toán học các cơ chế lõi & Ngân sách tham số

Cấu hình mặc định **`bin-base`**: `d=256`, `H=4`, `d_h=64`, `d_ff=688` (SwiGLU), `L_enc=2`, `L_core=2`, `W=8`, `K_0=12 / K_max=24`, `R_max_train=8`, `R_max_eval=12`, `k_tbptt=4`.

- **(A) Gated Delta-Rule `O(1)` có *trị riêng âm* (`β_t ∈ (0, 2)`)** — [Mục 4.3(4)](AI_RESEARCH_FOUNDATIONS.md#L316):
  - $S_t^{(h)} \in \mathbb{R}^{64 \times 64}$ cập nhật ở **`float32`** (`64 KB` active / `32 KB` snapshot BF16); $\|\mathbf{k}_t\|_2 = \|\mathbf{q}_t\|_2 = 1$, $\alpha_t = \sigma(\cdot) \in (0, 1)$, **$\beta_t = 2\sigma(\cdot) \in (0, 2)$** (init $b_\beta = -\ln 7 \approx -1.946 \Rightarrow \beta_0 = 0.25$):
    $$S_{\text{dec}} = \alpha_t S_{t-1}, \qquad S_t = S_{\text{dec}} + \beta_t(\mathbf{v}_t - S_{\text{dec}}\mathbf{k}_t)\mathbf{k}_t^\top = S_{t-1}\,\alpha_t(I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$$
  - Cho phép trị riêng âm $(-\alpha_t, \alpha_t)$ để giải *parity / đảo trạng thái* (*Grazzi et al., ICLR 2025*), **vẫn đối xứng & co rút chặt $\sigma_{\max}(M_t) = \alpha_t < 1$** (`[ĐÃ ĐO]` trên RTX 3050: `10,000` bước ngẫu nhiên `β ∈ (0.05, 1.98)` → `finite=True, max_norm=36.128`). *Bắt buộc giữ khóa xóa = khóa ghi $\mathbf{k}_t$ để tránh non-normal shear.*
  - **Giới hạn đã biết:** $\text{rank}(S_t^{(h)}) \le 64$ và suy giảm $\alpha^T$ ($0.90^{50} \approx 0.0052$) → `S_t` chỉ gánh ngắn–trung hạn; truy hồi xa & copy chính xác dựa vào **cửa sổ `W=8` + SQLite/PPR + Pointer-Generator** (*Jelassi 2024*).
- **(B) Retrieval 2 tầng: Hybrid Vector + PPR & Active Mid-Loop Hop** — [Mục 3.2](AI_RESEARCH_FOUNDATIONS.md#L105) & [Mục 4.3(7)](AI_RESEARCH_FOUNDATIONS.md#L379):
  - *Tầng 1 (trước `r=1`, kiểu HippoRAG 2 — giải cả câu hỏi mờ không trùng từ khóa lẫn chuỗi 2–3 hop):* Kết hợp điểm tương đồng **dense vector (`embed BLOB`, `float16`, `d_c=64` = `128 bytes`/vector)** và **Personalized PageRank** $p^{(t+1)} = (1 - \gamma) s + \gamma P^\top p^{(t)}$ (`15` vòng, $\gamma = 0.6$, chuẩn hóa $\tilde{p}_{\text{PPR}}$ về $[0, 1]$):
    $$\text{score}(f) = w_{\text{vec}}\,\cos(\mathbf{q}, \mathbf{e}_f) + w_{\text{ppr}}\,\tilde{p}_{\text{PPR}}(f), \qquad w_{\text{vec}} = 0.4,\; w_{\text{ppr}} = 0.6$$
    → Lấy $K_0 = 12$ facts còn hiệu lực (`valid_to_tick IS NULL` cho `TRANSIENT`, `status IN ('SEED', 'VERIFIED')` mặc định với `include_candidates=False`). Khi số fact `<= 100,000` (`ann_switch_threshold`), chạy cosine trực tiếp bằng NumPy/PyTorch; khi `> 100,000`, gắn index **ANN HNSW** (`usearch` / `faiss` / `sqlite-vec`) không cần đổi kiến trúc não *(helper `should_use_ann()` hiện chưa có caller tự động)*.
  - *Tầng 2 (giữa vòng `r=1..R`):* **`ActiveRetrievalHead`** (`81,665` params ≈ `81.7K`, `scale_slot_logits=True` mặc định: `1/√d` dưới SP, `√d_base/d` dưới µP) phát `(g_ret, bridge_slot, rel_query)` → khi `g_ret > τ_ret` (`0.5`, tối đa `3` lần/lượt) nạp thêm `4` facts mới từ SQLite (trần $K_{\max} = 24$). *(Giới hạn hiện hành `CR-07`: `slot_concepts` ánh xạ tĩnh 1 lần từ `slot_attn` bề mặt của `Prelude`, chưa tự ánh xạ thực thể trung gian mới nạp từ `fact_records`/`M_ext` ở hop 2–4.)*
- **(C) Dual-State `(Z_r, Y_r)` Recurrent Core & Halting** — [Mục 4.3(3, 6, 8, 9)](AI_RESEARCH_FOUNDATIONS.md#L307):
  - **Edge-Biased Relational Graph Attention** (**NO RoPE**, bất biến hoán vị với mọi nút/fact); `reasoning_dropout = 0.0`.
  - Tách **trạng thái nghĩ ẩn `Z_r`** và **đáp án nháp `Y_r`** (TRM `2510.04871`), có *input injection* $+ W_{\text{inj}} X_{\text{node}}$ và *step embedding* *(eval kẹp chỉ số tại `r_max_train - 1` qua buffer bền vững `_r_max_train` khi ngoại suy `R_max_eval = 12`)*.
  - Train bằng **Log-Normal Poisson Depth Sampling** + **TBPTT `k = 4` vòng cuối** (`R_step - k` vòng đầu chạy `torch.no_grad()` + `.detach()`, giữ VRAM activation $O(k \cdot M d)$ phẳng — Huginn `2502.05171`).
  - Dừng sớm mặc định **`convergence`** (`||Z_r - Z_{r-1}|| / ||Z_r|| < 0.02` + `Q_head` BCE ổn định `2` bước); giữ `ponder_kl` làm nhánh ablation *(`HaltingGate` chỉ cấp phát duy nhất head của mode đang bật: `q_head` hoặc `ponder_head`)*.
  - Kèm **JEPA Latent World Model** (`EMA` target stop-gradient) và **Constrained Pointer-Generator Coda** (XGrammar-style schema mask).
  - Hiệu chuẩn `Verifier (p_known, p_consistent, p_grounded)` bằng **Split Conformal Prediction** (`α = 0.05`, đảm bảo $\mathbb{P}(Y \in \mathcal{C}(X)) \ge 1 - \alpha$ — [Mục 4.4(8)](AI_RESEARCH_FOUNDATIONS.md#L402); tái hiệu chuẩn `(T, q_hat)` sau G4 không rollback và đánh dấu cũ/tái hiệu chuẩn sau `/sleep`).

#### Ngân sách tham số & bộ nhớ `[ĐÃ ĐO — sum(p.numel()), post-Wave-2 a9a6025]` *(chi tiết 9 module xem [Mục 4.6](AI_RESEARCH_FOUNDATIONS.md#L457))*

| Preset | `(d, H×d_h, d_ff)` | Tham số `M1` *(đo thật)* | Lệch max `B0/B1/B2` | Trọng số BF16 | Tĩnh train (`W+G+AdamW+EMA` FP32) | `S_t` (`FP32 / BF16`) | Ghi chú RTX 3050 6 GB (`6002 MiB` trống) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `bin-nano` | `(128, 4×32, 352)` | **`1,745,668`** | `0.146%` | `3.33 MiB` | `33.30 MiB` | `16 / 8 KB` | CPU/CI + **tune LR µP** (`d_base=128`) |
| `bin-tiny` | `(192, 6×32, 512)` | **`4,809,864`** | `0.064%` | `9.17 MiB` | `91.74 MiB` | `24 / 12 KB` | Warp-aligned `d_head=32`, smoke GPU |
| **`bin-base`** | **`(256, 4×64, 688)`** | **`8,494,172`** | **`0.133%`** | **`16.20 MiB`** | **`162.01 MiB`** | **`64 / 32 KB`** | **Chính** (`B=64×1`, `grad_ckpt=false`, peak BF16 **`2,795.58 MiB`**) |
| `bin-small` | `(384, 6×64, 1024)` | **`18,634,104`** | `0.033%` | `35.54 MiB` | `355.42 MiB` | `96 / 48 KB` | Dự kiến `grad_checkpointing=true` *(chưa nối)* |
| `bin-medium` | `(512, 8×64, 1376)` | **`44,613,412`** | `0.056%` | `85.09 MiB` | `850.93 MiB` | `128 / 64 KB` | `grad_ckpt` *(chưa nối)* + giảm batch hoặc GPU `12+ GB` |

*(So khớp ngân sách `B0/B1/B2` vs `M1` post-Wave-2 `a9a6025` qua `core_first` `d_ff` override tách riêng `world_model_d_ff_override` (`b2_wm_diff = 0` trên cả 5 preset) đạt **`<= 0.146%`** — lớn nhất `+0.146%` trên `bin-nano/B0` — vượt xa ngưỡng `<= 3.0%`; mốc tiền-Wave-1/2 `bin-base M1 = 8,501,085`, `bin-medium = 44,627,237`. Đo peak BF16 train-step ở M3: **`2,789.18 MiB`**; M4 `scripts/benchmark_vram.py` `2026-12-09` trên GPU độc chiếm kèm EMA + `fact_encoder`: **`2,795.58 MiB`** = `2.7301 GiB <= 5.0 GB`, khớp Mục 5 bên dưới.)*

### 3.5. Schema bộ nhớ dài hạn 4 tầng SQLite — Tách 2 DB & Cột Vector `embed BLOB`

Thay vì nhồi chung tất cả vào 1 file `memory.db`, **`bin` tách thành 2 file SQLite WAL** (gắn song song bằng `ATTACH DATABASE` trong `store.py`):
- **`data/base_knowledge.db`** *(chia sẻ được sau khi scrub staged vào `.binpkg`)*: chứa **Tầng Semantic + Tầng Procedural** (tri thức nền, từ điển, bản thể, **toàn bộ `main.semantic_facts` ở `schema_version == 1` gồm cả fact `/teach`/`user`**, construction, collocation, kèm **vector `embed BLOB`**). Có thể gắn thêm nhiều **Knowledge Pack** đọc-only (`pack_python.db`, `pack_rust.db`…) theo chuyên môn.
- **`data/user_memory.db`** *(riêng tư từng máy/người dùng, **không** lọt vào `.binpkg` mặc định)*: chứa **Tầng Working + Tầng Episodic** (phiên chat, snapshot `S_t`, câu `/fix`, `replay_buffer`). Ở **`schema_version == 1` không có bảng `user_mem.user_facts` riêng** — mọi sự thật ngữ nghĩa lưu tại `main.semantic_facts`, và `export_bundle.py` scrub `LOWER(source) IN ('user', 'teach')` (trừ `--include-user-facts`), dòng `CANDIDATE`/`REJECTED`, `session_id` và ví dụ thô trên bản staged `base_knowledge.db` bằng `PRAGMA secure_delete = ON` + `VACUUM` (xem Mục 3.9).

| File DB | Tầng bộ nhớ | Bảng SQLite chính | Các cột cốt lõi & chính sách xung đột |
| :--- | :--- | :--- | :--- |
| **`user_memory.db`** | **1. Working** | `sessions`, `working_turns` | `session_id`, `state_blob` (`S_t` BF16 `32 KB`), `turn_graph_json` (`W=8` `BinGraph` gần nhất), cột dự phòng `coref_table_json`/`coref_map_json` *(chưa điền trong `chat.py`, luôn `{}`)*. |
| **`base_knowledge.db`** | **2. Semantic** | `concepts`, `concept_relations`, `lexicon_en`, `lexicon_vi`, `morphology_irregular`, `semantic_facts` | `concepts(..., embed BLOB)` (`v_c` `float16`, `128 bytes`), `main.semantic_facts(..., fact_kind, valid_from_tick, valid_to_tick, source, status, embed BLOB)` (`schema_version == 1` lưu mọi fact gồm `user`/`teach`, đọc mặc định lọc `status IN ('SEED', 'VERIFIED')` với `include_candidates=False`; tách **`TRANSIENT`** ghi đè `valid_to_tick` vs **`DEFINITIONAL`** giữ cả hai + gắn cờ xung đột), `lexicon_*` hỗ trợ **đa nghĩa**, chỉ mục `(src_id, rel_type)` cho **PPR**. |
| **`user_memory.db`** | **3. Episodic** | `episodes`, `corrections`, `replay_buffer` | *(Không có bảng `user_facts` riêng ở `schema_version == 1`.)* `episodes(..., trace_json, embed BLOB)` *(`embed` hiện là cột dự phòng `NULL`)*, `corrections(bad_text, fixed_text, lang)`, `replay_buffer(..., surprise_score REAL, teacher_logits BLOB, priority REAL, archived INT)` (cho **Titans surprise** & **DER++**; helper `archive_episodes()`/`archive_replay_items()` đã có sẵn, *chưa tự gọi trong `/sleep`*). |
| **`base_knowledge.db`** | **4. Procedural** | `constructions`, `pragmatic_wrappers`, `collocations`, `induction_candidates` | Khung **CxG 3 tầng** (tách `pragmatic_wrappers` ngữ khí VI/EN, slot tùy chọn `?`), `collocations(head_id, dep_id, score)`, `induction_candidates(..., mdl_gain REAL, roundtrip_acc REAL, status)` với `status ∈ {'SEED', 'CANDIDATE', 'VERIFIED', 'REJECTED'}` *(đọc mặc định chỉ nhận `SEED`/`VERIFIED`, `include_candidates=False`)*. |

#### Dự phóng dung lượng & tốc độ lưu trữ theo quy mô (`d_c = 64`, `float16` = `128 bytes`/vector)

| Quy mô kho `semantic_facts` | Ma trận vector `embed` | Tổng dung lượng `.db` (ước tính) | Động cơ tìm kiếm khuyến nghị | Độ trễ truy vấn ước tính |
| ---: | ---: | ---: | :--- | :---: |
| `10,000` facts | `1.28 MB` | `~3–5 MB` | NumPy/PyTorch cosine + sparse PPR | `< 1 ms` |
| `50,000` facts | `6.40 MB` | `~15–25 MB` | NumPy/PyTorch cosine + sparse PPR | `< 1–2 ms` |
| `100,000` facts *(ngưỡng chuyển)* | `12.8 MB` | `~35–55 MB` | Chuyển sang **ANN HNSW** (`usearch` / `faiss` / `sqlite-vec`) + PPR | `~1–3 ms` |
| `1,000,000` facts | `128 MB` | `~300–500 MB` | **ANN HNSW** + SQLite B-tree sharding theo pack | `~2–8 ms` |
| `10,000,000+` facts / đa client | `1.28 GB+` | `~3–5 GB+` | Tách vector DB chuyên dụng (`Qdrant`/`FAISS`) + pack rời | Tùy phần cứng |

*(Giới hạn dài hạn của DB được kiểm soát bằng 2 cơ chế: **(1) Sleep Distillation & Episodic Pruning** — quy luật lặp lại được củng cố vào weights rồi đánh dấu `archived=1` / nén `episodes` cũ qua `archive_episodes()`/`archive_replay_items()` [đã cài trên `MemoryStore`, chưa nối tự động vào `/sleep`]; **(2) Hot-swap Knowledge Packs** — chia nhỏ `.db` theo miền.)*

### 3.6. Xử lý song ngữ bề mặt **Neural-First** (`EN` vs `VI`)

Chi tiết: [Mục 3.1](AI_RESEARCH_FOUNDATIONS.md#L81) và [Mục 3.5](AI_RESEARCH_FOUNDATIONS.md#L192).

- **Nguyên tắc cứng:** Frontend **chỉ** chuẩn hóa, tra **Soft Lexicon Lattice** (giữ tối đa `A <= 3` ứng viên nghĩa / tách ghép chồng lấn) và xuất song song **UTF-8 byte stream**. **Cấm** luật cứng tự gán `intent`, `predicate`, `role` hay `coreference` — phần đó thuộc mạng `Prelude` + `Slot Attention`.
- **Tiếng Anh (`src/representation/en_surface.py`):** Chuẩn hóa viết tắt (`don't → do not`), tra bất quy tắc + gợi ý lemma/morph (`-s/-ed/-ing`, `a/an/the`); dùng `Inflector` khi sinh câu từ `(BinGraph, Construction)`.
- **Tiếng Việt (`src/representation/vi_surface.py`):**
  - Chuẩn hóa **Unicode NFC** (kèm tra cứu fallback không dấu nhẹ để chịu lỗi gõ).
  - Sinh **Lattice từ ghép** từ `lexicon_vi` (thay vì cắt 1 phương án duy nhất — xử lý được *"học sinh học"*).
  - Nhận diện & tách **Pragmatic Wrapper** (mở đầu `"dạ/ơi/này"` + tiểu từ cuối câu `"à/ạ/nhé/nhỉ/đấy/chứ/thôi/hả"`, kèm chốt ranh giới dấu câu cho `"nha"` không dấu). *(Giới hạn hiện hành `RP-02`: `analysis.wrappers` / `z_nuance` mới lưu metadata và trace, chưa đưa vào tensor đầu vào của `Prelude`.)*
  - Đánh dấu ứng viên **hư từ/phó từ** (`đã/đang/sẽ/vừa/mới/không/chưa/những/các/mọi/rất`) và **loại từ** (`con/quả/trái/cái/chiếc/quyển`).
- **Từ lạ (OOV):** Không dùng `<UNK>` mù — luôn đi qua `byte_oov_encoder` (`d_b=128`), và ghi tín hiệu *epistemic* vào trace *(lưu ý `PD-20`: helper `score_action_efe`/`compute_efe` trong [losses.py](../src/learning/losses.py) chưa nối trực tiếp vòng điều khiển `chat.py`; `chat.py` log heuristic `decide_epistemic_action` vào `trace["epistemic_action"]`, đồng bộ với `verifier_decision` khi abstain, còn câu hỏi làm rõ/từ chối do `VerifierHead.decide_action` kích hoạt)*.

### 3.7. Chu trình học `Wake–Sleep`, Ổn định tối ưu & Rút `Construction`

Chi tiết công thức: [Mục 4.4](AI_RESEARCH_FOUNDATIONS.md#L402) và [Mục 4.5](AI_RESEARCH_FOUNDATIONS.md#L430).

1. **Pha Wake (thời gian thực — `0` backward):**
   - Nhận câu → Soft Surface → `Prelude + Slot Attention` → **PPR (`K_0=12`)** → `Core` lặp `1..R` (gọi **`ActiveRetrievalHead`** nếu thiếu hop) → **Verifier + Conformal `q_hat`** → `Coda` (grammar mask) → trả lời (kèm `/trace`).
   - `/teach` *(hiện ghi trực tiếp qua slash command `/teach`, chưa tự ghi từ câu kể tự nhiên)*: ghi ngay `concepts`, `lexicon_en/vi`, `main.semantic_facts` trong `base_knowledge.db` *(được scrub khỏi `.binpkg` mặc định trừ `--include-user-facts`)*.
   - `/fix <câu đúng>`: ghi `corrections`, gán `surprise_score` cao (`× 3.0`) + lưu `teacher_logits` vào `replay_buffer`, lưu cặp `(y_w, y_l)` cho **SimPO**.
2. **Pha Sleep (`/sleep [quick|standard|deep]`):**
   - **Replay Mixing (`40/40/20`):** `40%` mẫu mới / `/fix` (lấy mẫu theo `surprise_score^0.6`) + `40%` Mini-World + MLC hiện tại + `20%` ôn cấp cũ có **DER++ logit distillation** ($\alpha_{\text{der}} \|z - h_\theta(x)\|_2^2$).
   - **Chống chai lì (*Loss of Plasticity*, *Nature* 2024):** Áp **Continual Backpropagation** nhẹ (`rate ~ 0.001` trên SwiGLU FFN dưới `@torch.no_grad()`, đặt cột ra `W_down[:, j] = 0` và đồng bộ lát thay thế sang `EMAModel.shadow` gồm alias tied) hoặc **Shrink & Perturb** (`0.995 / 0.005`, bỏ qua tham số đóng băng và `should_skip_init`) trước `/sleep deep`. *(`LN-16`: `SleepTrainer` hiện chạy `grad_accum=1`, bỏ qua nếu `> 1`.)*
   - **Optimizer, EMA & Precision:** AMP (`param=fp32, compute=bf16, state=fp32`), `AdamW(fused=True, lr=6e-4, betas=[0.9, 0.98])`, `recurrent_core: 0.5×`, **Residual Projection Scaling Init**, lịch **`WSD`** (`constant` cho `quick`), **EMA `0.999` có warmup** (dùng $\theta_{\text{EMA}}$ cho eval, chat, rollback & JEPA target). *(Thang LR tune trên `bin-nano` rồi chuyển **µP** `1/m` không chia kép trên `readout_head`; **`"muon"` đã gỡ khỏi `VALID_OPTIMIZERS`** `{"adamw", "adam", "sgd"}` per `LN-12`, Hybrid Muon + AdamW hoãn sau baseline xanh.)*
   - **Cổng hồi quy & rollback:** So sánh `regression_eval` trên $\theta_{\text{EMA}}$ mới vs cũ; **tự rollback nếu tụt `> 2%`** *(chụp `pre_snap` gồm `loss_stage`/RNG trước `set_loss_stage()` và bảo vệ trong `try...except BaseException`; sau khi cập nhật trọng số, đánh dấu cũ hoặc tái hiệu chuẩn `conformal_q_hat`)*. Ghi checkpoint **atomic** (`.tmp` + `os.replace`) vào `runs/<run_id>/`.
   - **Rút `Construction` + *Dreaming* (`Formula Inducer`):** Tách `Pragmatic Wrapper` → tạo pattern có slot tùy chọn `?` → `induce_candidates(..., store_raw_examples=False)` mặc định không lưu câu thoại thô, chỉ đưa vào `CANDIDATE` khi `count >= 3`, **`ΔL_MDL > 0`** *(`LN-18`: `compute_mdl_gain()` hiện lược bỏ phí mã hóa filler open-slot)* và `conflicts == 0`. `verify_candidate(..., promote_on_pass=False)` mặc định **không** tự promote (cần opt-in tường minh `promote_on_pass=True` khi vượt round-trip `>= 95%` / 20 mẫu, không ép `force=True`, hoặc `/approve`). *(`PD-12`: `dream_examples()` đã cài sẵn nhưng chưa được `scripts/` tự gọi lúc `/approve` hay `/sleep`.)*

### 3.8. Ma trận Baseline & Ablation công bằng (cùng ngân sách tham số `8.49M` — `8,494,172` `[ĐÃ ĐO — post-Wave-2 a9a6025]`, lệch max `0.133%`, `b2_wm_diff = 0`)

| Model ID | Đặc điểm | Mục đích kiểm chứng |
| :--- | :--- | :--- |
| **`B0`** | Fixed-Depth Transformer (không lặp trọng số, không Delta state, không Verifier) | Mốc chuẩn cơ bản cùng số tham số |
| **`B1`** | Fixed-Depth + Gated Delta-Rule `O(1)` (`β ∈ (0, 2)`) | Đo riêng tác dụng của Delta state trên state-tracking & VRAM |
| **`B2`** | Dual-State Recurrent Depth (`1..R`) + Verifier, **không** Delta state | Cô lập riêng tác dụng của lặp sâu thích ứng |
| **`M1` (chính)** | **Full `bin`:** Dual-State Recurrent Depth + Delta-Rule (`β ∈ (0, 2)`) + PPR & Active Retrieval + Verifier/Conformal | Bản hoàn chỉnh so trực diện với `B0/B1/B2` |

*Ablation phụ (đổi 1 flag duy nhất trong `SUPPORTED_ABLATIONS` — 5 nhánh đã nối: `beta_scale`, `halting`, `rlvr`, `no_ema`, `no_der_pp`):* `β ∈ (0, 1)` vs `β ∈ (0, 2)` · `convergence + Q_head` vs `ponder_kl` · `GRPO` vs `Dr. GRPO` · có/không `EMA 0.999` · có/không `DER++`. *(`PD-11`: `single-shot top-16` vs `Hybrid Vector+PPR + Active Retrieval` và nhánh `dpo` hiện chưa có trong `SUPPORTED_ABLATIONS`.)*

### 3.9. Đóng gói & Mang model `bin` sang nơi khác (`.binpkg` Portable Bundle)

`bin` không phụ thuộc server database ngoài — toàn bộ model + tri thức nền có thể đóng gói thành **1 file `.binpkg` duy nhất** (định dạng ZIP chuẩn `ZIP_STORED` để load nhanh, xuất vào `exports/`, khoảng **`~20–50 MB`** cho `bin-base` EN–VI):

```text
exports/bin-base-envi-v0.1.0.binpkg
├── manifest.json            # model_name, version, schema_version, git_rev, config_resolved, sha256 từng file
├── weights.pt               # Mặc định (--format pt); tùy chọn weights.safetensors (chưa có trong pyproject.toml/requirements.lock)
├── base_knowledge.db        # Bản staged đã backup() + wal_checkpoint(TRUNCATE) + scrub riêng tư (secure_delete=ON) + DELETE journal + VACUUM
├── vectors.usearch          # (Tùy chọn khi >100K facts) chỉ mục ANN HNSW dựng sẵn
└── packs/                   # (Tùy chọn) gói tri thức chuyên môn bổ sung (e.g. pack_python.db)
```

- **Quy tắc bảo mật mặc định:** `scripts/export_bundle.py` khóa `include_user_memory=False` và `include_user_facts=False` mặc định: **tuyệt đối KHÔNG đóng gói `user_memory.db`** trừ `--include-user-memory`, và khi `include_user_memory=False`, script scrub trên **bản staged** `base_knowledge.db` (không sửa DB nguồn) với **`PRAGMA secure_delete = ON`**: xóa `semantic_facts` có `LOWER(source) IN ('user', 'teach')` (trừ `--include-user-facts`), xóa dòng `CANDIDATE`/`REJECTED` (ở `semantic_facts`, `concept_relations`, `induction_candidates`, `constructions`), gỡ `session_id` khỏi `semantic_facts.metadata_json`, làm rỗng `induction_candidates.sample_sentences_json` và `example_en`/`example_vi` của `induction_candidates` & `constructions` khác `SEED`, dọn `conflict_flag`/`conflict_group` mồ côi, chuyển `journal_mode = DELETE`, rồi chạy **`VACUUM`** (xóa sạch sidecar).
- **Toàn vẹn dữ liệu SQLite:** Trước khi copy `.db` vào bundle, script bắt buộc gọi **`sqlite3.Connection.backup()` + `PRAGMA wal_checkpoint(TRUNCATE)`** để không bao giờ thất lạc dữ liệu còn nằm trong file `-wal`/`-shm`.
- **Nạp ở máy đích:** `scripts/export_bundle.py --import <file.binpkg> --target-dir <dir>` *(bắt buộc `--target-dir` trừ `--verify-only`)* tự kiểm tra `sha256`, `schema_version`, độ hữu hạn trọng số & tương thích variant, giải nén sạch và khởi tạo `user_memory.db` rỗng mới *(nếu `user_memory.db` đã tồn tại ở đích, bắt buộc truyền rõ `--keep-user-memory` hoặc `--overwrite-user-memory`, nếu thiếu sẽ ném `ValueError`)*.
- **Tùy chọn Chặng 4 (*Standalone Weights-Only*):** Nếu cần đúng 1 file trọng số không kèm DB (nhúng thiết bị hạn chế), có thể chưng cất (*distill*) tri thức tĩnh vào bảng embedding / adapter LoRA rồi export ONNX/safetensors *(đánh đổi: mất khả năng thêm từ mới & sửa sự thật tức thì không cần train lại)*.

---

## 4. Giáo trình "Lớn lên" 5 cấp độ (Developmental Curriculum)

| Cấp độ | Trọng tâm năng lực | Dữ liệu bổ trợ bắt buộc | Tiêu chí qua cổng (Gate) |
| :-: | :--- | :--- | :--- |
| **Cấp 0** | Từ đơn, bản thể `IS_A`, thuộc tính, đếm, phát hiện OOV | Cặp từ EN ↔ VI + từ lạ ngẫu nhiên | `>= 98%` khớp khái niệm & phát hiện OOV |
| **Cấp 1** | Câu đơn khẳng định/phủ định, chia hình thái EN, hư từ/loại từ/tiểu từ VI | **20–30% câu tự nhiên** (tỉnh lược, đảo ngữ, thiếu dấu, đa nghĩa) | `>= 95%` đúng nghĩa (`BinGraph` iso) + `>= 98%` đúng hình thái + **Rule-Abuse Litmus `<= 15%`** |
| **Cấp 2** | **Tổng quát hóa tổ hợp (OOD split)** & hỏi–đáp chéo ngôn ngữ (`VI ↔ EN`) | **MLC dynamic episodes** (từ giả + `IS_A` ngay trong ngữ cảnh) | `>= 90%` *zero-shot cross-lingual* & tổ hợp mới *(chờ grokking, không early-stop quá sớm)* |
| **Cấp 3** | Suy luận **2–4 hop**, câu ghép (`and/because/if-then`), nhớ hội thoại dài, **biết nói chưa biết** | Kho nhiễu `1,000+` facts cho test PPR/Active Retrieval + `15–20%` câu `UNKNOWN` + calibration split | `>= 85%` multi-hop; `>= 90%` abstention; **`ECE <= 0.08`, `Brier <= 0.12`**; `E[R]` 3-hop `> 1-hop`; `M1 > B0` |
| **Cấp 4** | Nấc 2 độ trôi chảy: `/fix` (**SimPO**), rút **CxG 3 tầng (MDL/Stitch)**, *Dreaming*, học liên tục nhiều vòng `/sleep` | Hội thoại sửa câu EN/VI thực tế (có tiểu từ ngữ khí VI) | Tăng điểm preference sau `/sleep`; giữ plasticity; **hồi quy cấp 0–3 tụt `<= 2%`** |

---

## 5. Lộ trình triển khai chi tiết (`M0 → M4` + `G0 → G4`)

Thực hiện tuần tự — **mốc trước xanh toàn bộ test rồi mới sang mốc sau**.

### Mốc M0 — Khung dự án, môi trường `NHATHAO` & chuẩn cấu hình `[ĐÃ HOÀN TẤT]`
- [x] [pyproject.toml](../pyproject.toml) (package `bin==0.1.0`, nguồn sự thật duy nhất cho dependencies, `pytest`, `ruff`) & [requirements.lock](../requirements.lock) (`22` gói đã ghim).
- [x] [configs/paths.yaml](../configs/paths.yaml) (bỏ `huggingface`, thêm `runs_dir`) & [configs/model.yaml](../configs/model.yaml) (không lặp key, AMP `fp32/bf16`, `fused AdamW`, lịch `WSD`, `betas=[0.9, 0.98]`, `reasoning_dropout=0`, tách RoPE bề mặt vs core `none`, `loss_stages` 4 pha, `diagnostics`, `checkpoint`).
- [x] [src/config.py](../src/config.py) (typed dataclasses, strict schema validation, data-driven `auto_select_hardware_profile`, `resolve_effective_config`) & [src/experiment.py](../src/experiment.py) (`runs/<run_id>/`, `save_checkpoint_atomic`, `configure_torch_runtime`).
- [x] [scripts/setup_env.ps1](../scripts/setup_env.ps1) (đọc `paths.yaml`, `vswhere.exe`, auto CUDA `cu130→cu124`, cài từ `pyproject.toml`) & [scripts/check_env.py](../scripts/check_env.py) (AMP + `fused AdamW` + Delta-Rule từ config).
- [x] [tests/test_m0_env.py](../tests/test_m0_env.py) (**`44 passed`**, mở rộng từ `8 passed` mốc M0 gốc) & `ruff check .` (**`0` lỗi**).
- [x] [docs/AI_RESEARCH_FOUNDATIONS.md](AI_RESEARCH_FOUNDATIONS.md) (**26 công trình kiểm chứng**, 40 khối công thức).

#### Bổ sung cấu hình P0 trong `configs/model.yaml` & `src/config.py` `[ĐÃ ĐỒNG BỘ]`
*(Khớp [Checklist Phần 7](AI_RESEARCH_FOUNDATIONS.md#L573), có strict schema validation trong [src/config.py](../src/config.py)):*
- [x] `memory`: `delta_beta_scale: 2.0`, `delta_beta_init_bias: -1.9459` ($\beta_0 = 0.25$, mở khóa trị riêng âm), `surprise_momentum: 0.5`, khối `retrieval` (**Hybrid `use_vector_search: true`, `vector_weight: 0.4`, `use_ppr: true`, `ppr_weight: 0.6`, `embed_storage_dtype: "float16"`, `ann_switch_threshold: 100000`**, `ppr_damping: 0.6`, `ppr_iters: 15`, `initial_topk: 12`, `active_max_hops: 3`, `active_step_k: 4`, `active_gate_threshold: 0.5`, `max_total_facts: 24`) và `der_pp` (`logit_mse_weight: 0.5`, `label_ce_weight: 1.0`).
- [x] `paths.yaml` & `.gitignore`: tách `base_knowledge_db` + `user_memory_db`, thêm `exports_dir: "exports"` và loại trừ `exports/`, `*.binpkg`, `*.usearch`.
- [x] `reasoning`: `dual_state_zy: true`, `slot_attention_iters: 3`, `tbptt_steps: 4`, `depth_sampling: {enabled: true, sigma: 0.5}`.
- [x] `training` & `sleep_schedules` & `loss_stages`: `ema: {enabled: true, decay: 0.999, warmup: true, eval_use_ema: true}`, `plasticity: {continual_backprop_rate: 0.001, maturity_steps: 500, shrink_perturb_lambda: 0.995, shrink_perturb_noise: 0.005}`, `rlvr_algorithm: "dr_grpo"`, `preference_algorithm: "simpo"`, `conformal_alpha: 0.05`, `apply_shrink_perturb` (`deep: true`), và bổ sung `active_ret` + `world_model` vào `loss_stages`.

---

### Mốc M1 — Kho SQLite 4 tầng (+ PPR), Hạt giống, `BinGraph` & Soft Surface EN–VI `[ĐÃ HOÀN TẤT]`

| File `[NEW]` | Nhiệm vụ cụ thể | Tham chiếu công thức/thiết kế |
| :--- | :--- | :--- |
| `src/memory/schema.sql` | Tạo schema tách 2 DB (`base_knowledge.db` + `user_memory.db`, WAL mode), hỗ trợ đa nghĩa `lexicon_*`, `TRANSIENT` vs `DEFINITIONAL`, bảng `pragmatic_wrappers`, **cột vector `embed BLOB` (`float16`, `128B`)** trên `concepts`/`semantic_facts`/`episodes`, **cột `surprise_score REAL` + `teacher_logits BLOB`** trong `replay_buffer`, **`mdl_gain REAL`** trong `induction_candidates`, bảng `schema_meta(version)` | [Mục 3.5 — CxG](AI_RESEARCH_FOUNDATIONS.md#L192) · [Mục 4.4(6) — DER++](AI_RESEARCH_FOUNDATIONS.md#L402) |
| `src/memory/store.py` *(+ `facts.py`, `packing.py`, `retrieval.py`, `seed_loader.py`, `src/utils.py`)* | Quản lý dual-DB (`ATTACH DATABASE` + gắn read-only Knowledge Packs), CRUD 4 tầng, ghi đè `TRANSIENT` / gắn cờ xung đột `DEFINITIONAL` khi ghi *(`CM-20`: hiện chưa có helper công khai `resolve_fact_conflict()`/`set_fact_status()`)*, cổng `CANDIDATE → VERIFIED` *(đọc mặc định lọc `status IN ('SEED', 'VERIFIED')`, `include_candidates=False`)*, **`pack_embed`/`unpack_embed` (`fp16` BLOB)**, **`hybrid_retrieve()`**, truy vấn hop, và **`safe_snapshot()`** (`backup()` + `wal_checkpoint(TRUNCATE)`) | [Mục 3.2 — PPR](AI_RESEARCH_FOUNDATIONS.md#L105) · [Mục 4.3(7)](AI_RESEARCH_FOUNDATIONS.md#L379) |
| `data/seed/*.json` | `concepts.json` (`219` khái niệm có `IS_A`/thuộc tính/loại từ), `lexicon_en.json` (`297`), `lexicon_vi.json` (`335`, đa nghĩa & từ ghép chồng lấn), `morphology_en.json` (`134`), `constructions_en.json` (`40`), `constructions_vi.json` (`39`), `pragmatic_wrappers.json` (`20`), `collocations.json` (`36`) | [Mục 3.1](AI_RESEARCH_FOUNDATIONS.md#L81) · [Mục 3.5](AI_RESEARCH_FOUNDATIONS.md#L192) |
| `src/representation/graph.py` | Định nghĩa **`BinGraph`, `GraphNode`, `GraphEdge`** + toàn bộ `Enum` đóng (`Domain`, `Intent`, `NodeKind`, `EdgeType`, `ModifierFlag`, `Lang`, `PosTag` — *nguồn sinh kích thước vocab*), serializer tensor không đánh số biến tùy tiện, **so khớp đẳng cấu đồ thị `graphs_isomorphic()`** | [Mục 3.4 — BinGraph](AI_RESEARCH_FOUNDATIONS.md#L167) · [Mục 5.1 — ReCOGS](AI_RESEARCH_FOUNDATIONS.md#L506) |
| `src/representation/frames.py` | View **`SemanticFrame`** cho EN–VI với `to_bin_graph()` / `from_bin_graph()` lossless & `validate_frame()` | [Mục 3.4](AI_RESEARCH_FOUNDATIONS.md#L167) |
| `src/representation/en_surface.py` & `vi_surface.py` & `oov.py` *(+ `surface_common.py`, `en_morphology.py`, `realizer.py`)* | Xuất **Soft Lexicon Lattice** (tối đa `A <= 3` ứng viên/vị trí) + **UTF-8 byte stream** (`oov.py`); VI chuẩn hóa NFC, tách **Pragmatic Wrapper**, gợi ý từ ghép/hư từ/loại từ; `SurfaceRealizer` sinh câu EN/VI + gắn lại wrapper | [Mục 3.1 — Soft Surface](AI_RESEARCH_FOUNDATIONS.md#L81) · [Mục 3.5 — VI CxG](AI_RESEARCH_FOUNDATIONS.md#L192) |

---

### Mốc M2 — Thế giới mô phỏng Mini-World, MLC Episodes & Hợp đồng `Environment ↔ Brain` `[ĐÃ HOÀN TẤT]`

| File `[NEW]` | Nhiệm vụ cụ thể | Tham chiếu công thức/thiết kế |
| :--- | :--- | :--- |
| `src/env/interface.py` | Hợp đồng cứng `Observation`, `Action`, `Feedback`, `BrainInterface`, `EnvironmentInterface` (dùng chung cho Mini-World, Chat và sandbox Code ở Chặng 3) | [PROJECT_SPEC.md](PROJECT_SPEC.md) |
| `src/env/mini_world.py` *(shim → `src/env/world/`, 8 file)* | Thế giới xác định theo seed: phòng, vật chứa đóng/mở (`box/bag/cabinet`), màu/kích thước/số lượng, tác nhân, hành động `move/put/take/open/close/give/eat/count`, lịch sử `tick`, bắc cầu `2–4` hop (trả về **chuỗi hop ground-truth** để supervise `depth_sup` & `ActiveRetrievalHead`!), `UNKNOWN`, hỗ trợ chèn `1,000+` fact nhiễu | [Mục 3.2](AI_RESEARCH_FOUNDATIONS.md#L105) · [Mục 5.2](AI_RESEARCH_FOUNDATIONS.md#L517) |
| `src/env/curriculum_gen.py` *(shim → `src/env/curriculum/`, 8 file)* | Sinh bài Cấp 0–3 đối xứng EN & VI với: (1) **Compositional OOD Split** không rò rỉ, (2) **MLC dynamic episodes** (từ giả + `IS_A` trong ngữ cảnh), (3) **20–30% biến thể tự nhiên** (tỉnh lược chủ ngữ, *topic–comment*, đa nghĩa, thiếu dấu, tiểu từ ngữ khí VI), (4) **Calibration Split** độc lập cho Conformal Prediction | [Mục 3.1](AI_RESEARCH_FOUNDATIONS.md#L81) · [Mục 4.4(8)](AI_RESEARCH_FOUNDATIONS.md#L402) · [Mục 6.1(5)](AI_RESEARCH_FOUNDATIONS.md#L535) |

---

### Mốc M3 — Lõi nơ-ron `bin` (`M1`), Baselines (`B0/B1/B2`) & `Wake–Sleep` Engine `[ĐÃ HOÀN TẤT]`

| File `[NEW]` | Nhiệm vụ cụ thể | Tham chiếu công thức/thiết kế |
| :--- | :--- | :--- |
| `src/core/dynamic_embed.py` | Closed-class embeddings (suy từ `Enum`), `DynamicConceptEncoder` (TPR-style slot binding), `ByteOOVEncoder`, `init_weights()` (**Residual Projection Scaling** + tùy chọn **µP**) | [Mục 4.3(1)](AI_RESEARCH_FOUNDATIONS.md#L276) · [Mục 4.5](AI_RESEARCH_FOUNDATIONS.md#L430) |
| `src/core/prelude.py` | `SurfaceComprehensionEncoder` (RoPE 1D, Pre-Norm RMSNorm, QK-Norm, SwiGLU) + **`SlotAttentionExtractor`** (softmax cạnh tranh theo trục slot `M=32`) | [Mục 4.3(2, 2b)](AI_RESEARCH_FOUNDATIONS.md#L286) |
| `src/core/working_memory.py` | **`GatedDeltaMemory` đối xứng (`β_t = 2σ(·) ∈ (0, 2)`, `float32` update, `bfloat16` snapshot)** + local window attention (`W=8`) + external fact buffer cross-attn (`K_max=24`) | [Mục 4.3(4)](AI_RESEARCH_FOUNDATIONS.md#L316) |
| `src/core/reasoning_core.py` *(+ `coda.py`, `layers.py`)* | `EdgeBiasedGraphAttention` (**NO RoPE**, permutation-equivariant), `SharedReasonBlock` **Dual-State `(Z_r, Y_r)`**, **Log-Normal Poisson Depth Sampling + TBPTT `no_grad()`/`detach()`**, **`ActiveRetrievalHead`** (`scale_slot_logits=True`), **`LatentWorldModel` (JEPA)**, `HaltingGate` (single active head), `VerifierHead`, **`PointerGeneratorCoda` + XGrammar mask**, `ConstructionScorer` (24-d + µP bilinear) | [Mục 4.3(3, 6, 8, 9)](AI_RESEARCH_FOUNDATIONS.md#L307) |
| `src/core/brain.py` & `baselines.py` | Lắp `BinBrain` (`M1`) + `B0`, `B1`, `B2` (đối chiếu công bằng cùng ngân sách tham số) | [Mục 4.6](AI_RESEARCH_FOUNDATIONS.md#L457) |
| `src/learning/replay.py` | Prioritized Replay (`40/40/20`) theo **Titans surprise có động lượng** + nạp/nén **`teacher_logits` (DER++)** | [Mục 4.3(5)](AI_RESEARCH_FOUNDATIONS.md#L338) · [Mục 4.4(6)](AI_RESEARCH_FOUNDATIONS.md#L402) |
| `src/learning/losses.py` *(+ `calibration.py`)* | `parse/reason`, `depth_sup` (`Q_head` BCE), `active_retrieval` supervised loss, `verifier` BCE, `jepa_wm` loss (EMA + `sg` + `L2Norm`, không VICReg), **`Dr. GRPO`**, **`SimPO` (reference-free)**, **`DER++`**, **Conformal `calibrate_threshold()`** | [Mục 4.4](AI_RESEARCH_FOUNDATIONS.md#L402) |
| `src/learning/sleep_trainer.py` *(+ `plasticity.py`)* | AMP `fp32/bf16`, `fused AdamW` (`VALID_OPTIMIZERS = {"adamw", "adam", "sgd"}`; `grad_accum=1`), `lr_multipliers`, lịch **`WSD`**, **`EMA` (`0.999` + warmup)**, **`ContinualBackprop` / `Shrink&Perturb`**, tích hợp `src/experiment.py` (`runs/<run_id>/`, atomic save, rollback `<= 2%`), `diagnostics` telemetry | [Mục 4.5](AI_RESEARCH_FOUNDATIONS.md#L430) |
| `src/learning/formula_inducer.py` | Rút **CxG 3 tầng** (bóc Pragmatic Wrapper, slot `?`, `store_raw_examples=False` mặc định), chấm điểm **MDL Top-Down** *(rút gọn chưa tính phí filler open-slot)*, `verify_candidate(..., promote_on_pass=False)` round-trip `>= 95%`, và helper `dream_examples()` *(chưa auto-trigger từ `scripts/`)* | [Mục 3.5](AI_RESEARCH_FOUNDATIONS.md#L192) |

#### Quy trình bật dần & cô lập lỗi bắt buộc ở M3 (`G0 → G4`)
*Không bật 6 loss + RLVR + Delta + Halting cùng lúc từ step 0 — chi tiết bảng chẩn đoán tại [Mục 3.3](AI_RESEARCH_FOUNDATIONS.md#L142):*
1. **`G0` — Sanity Gate:** Tắt Delta/Halting/RLVR, `R=2` cố định → **Overfit-1-batch** (16 mẫu): loss `< 0.01`, accuracy `100%` trong `<= 200` bước.
2. **`G1` — `stage_0_grounding`:** `parse + reason`, `R=4` cố định, **bật EMA `0.999`** (tune LR nhanh trên `bin-nano` rồi chuyển **µP** `1/m` sang `bin-base`).
3. **`G2` — `stage_1_reasoning`:** Bật `depth_sup`, **`ActiveRetrievalHead` supervised**, **Depth Sampling + TBPTT `k=4`** *(`PD-09`: `dual_state_zy=true` là cờ kiến trúc tĩnh đã bật sẵn từ lúc khởi tạo ở `G0`/`G1`)*.
4. **`G3` — `stage_2_calibration`:** Bật **Gated Delta-Rule (`β ∈ (0, 2)`)**, `verifier`, tính ngưỡng **Conformal `(T, q_hat)`** *(`PD-10`: vòng train G3 đặt `enable_halting=False`, early-halt chỉ chạy khi eval; dưới `mode="convergence"` có `depth_sup > 0`, trọng số `halting=0.05` bị bỏ qua để tránh tính đúp `depth_supervision_loss`)*.
5. **`G4` — `stage_3_interactive`:** Bật **`Dr. GRPO`**, **`SimPO`**, **JEPA World Model (`0.2`)**, vòng lặp **Wake–Sleep (`DER++` + `Continual Backprop`)**, và tái hiệu chuẩn **Conformal `(T, q_hat)`** nếu không rollback *(xem ghi chú thực thi `Dr. GRPO`/`SimPO` tại [Mục 4.4](AI_RESEARCH_FOUNDATIONS.md#L402))*.

---

### Mốc M4 — CLI dạy tương tác (`rich`) & Bộ benchmark khoa học `[ĐÃ HOÀN TẤT]`

| File | Nhiệm vụ cụ thể |
| :--- | :--- |
| `scripts/_common.py` | Tiện ích dùng chung: resolve config/ablation (`num_workers=0`), `open_memory_store`, checkpoint hợp nhất (kèm lan truyền EMA qua 20 tied aliases), `make_curriculum_generator` (`include_world_snapshots=False`), `SurfaceBatchCollator`. |
| `scripts/chat.py` *(+ `_chat_commands.py`)* | CLI REPL song ngữ (dùng `rich`): chat tự nhiên (`0` backward pha Wake, lưu/nạp snapshot `S_t` BF16), `/teach`, `/fix`, `/sleep [quick\|standard\|deep]`, `/trace`, `/candidates`, `/approve <id>`, `/reject <id>`, `/world`, `/import <file>`, `/stats`. |
| `scripts/train_curriculum.py` *(+ `_train_helpers.py`)* | Chạy tuần tự `G0 → G4` cho `B0/B1/B2/M1` (hỗ trợ `--use-mup`, `--resume`, `--ablation`), lưu đầy đủ vào `runs/<run_id>/` (`config_resolved.yaml`, `git_rev.txt`, `metrics.jsonl`, `best.pt`, `last.pt`, `stable.pt`). |
| `scripts/eval_suite.py` *(+ `_eval_metrics.py`, `_eval_data.py`)* | So sánh `B0/B1/B2/M1` + bảng ablation phụ, xuất **ECE, Brier, AURC, Conformal coverage**, điểm **Rule-Abuse Litmus**, và độ chính xác theo từng split (ID / OOD / VI-natural / MLC / 1,000-fact multi-hop). *(`PD-13`: `--strict-gates` hiện chỉ kiểm ngân sách `<= 3%` và `Litmus <= 15%`; các ngưỡng `curriculum_gates`/`ECE`/`Brier`/`E[R]`/`M1 > B0`/regression được xuất báo cáo.)* |
| `scripts/benchmark_vram.py` | Đo `torch.cuda.max_memory_allocated()`, steady-state/window peak VRAM và latency ở `10 → 100 → 500 → 1,000` lượt hội thoại + `--train-step` BF16 (fallback an toàn sang CPU `tracemalloc`). |
| `scripts/export_bundle.py` *(+ `_bundle_io.py`)* | Đóng gói model portable `exports/<name>.binpkg` (`ZIP_STORED`, `manifest.json` + SHA-256 + trọng số EMA `--format pt` mặc định + bản staged `base_knowledge.db` tại `paths.cache["tmp"]` đã `backup()`, `wal_checkpoint(TRUNCATE)`, scrub riêng tư với `PRAGMA secure_delete = ON` & `VACUUM` + `vectors.usearch` tùy chọn; **mặc định loại `user_memory.db` và `source IN ('user', 'teach')` trừ `--include-user-facts`**) và `--import --target-dir <dir>` (chống zip-slip, `weights_only=True`, yêu cầu `--keep/overwrite-user-memory` nếu DB đích đã tồn tại). |

#### Kết quả đo thực tế `scripts/benchmark_vram.py` trên RTX 3050 6 GB `[ĐÃ ĐO — 2026-12-09]`
*(Preset `bin-base`, `M1` = `8,501,085` params ở thời điểm đo tiền-Wave-1/2 — sau Wave 2 `a9a6025` là `8,494,172`, profile `rtx3050-6gb`, `cuda:0` `sm_86` `6,143.5 MiB`, `torch==2.14.1+cu126`, `param=fp32`, `compute=bf16`, `state=fp32` / snap `bf16` `32 KB`, `L=128`, `W=8`, `K=24`, GPU độc chiếm sau Phase 3.)*

| Mốc lượt | `E[R]` | `\|\|S_t\|\|_F` | `ms/turn` *(tb / p50 / p95)* | Steady VRAM | WinPeak VRAM | CumPeak VRAM | Reserved Peak |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `10` | `12.00` | `3.670` | `319.25 / 323.63 / 336.56` | `40.76 MiB` | `49.47 MiB` | `49.47 MiB` | `56.00 MiB` |
| `100` | `12.00` | `3.799` | `306.80 / 304.61 / 337.51` | `40.76 MiB` | `49.47 MiB` | `49.47 MiB` | `56.00 MiB` |
| `500` | `12.00` | `3.799` | `303.80 / 302.30 / 334.40` | `40.76 MiB` | `49.47 MiB` | `49.47 MiB` | `56.00 MiB` |
| **`1,000`** | **`12.00`** | **`3.864`** | **`303.04 / 302.13 / 332.57`** | **`40.76 MiB`** | **`49.47 MiB`** | **`49.47 MiB`** | **`56.00 MiB`** |

- **Suy luận `O(1)` (`10 → 1,000` lượt):** Tăng trưởng VRAM **`steady = +0.000 MiB`**, **`win_peak = +0.000 MiB`**, đỉnh **`49.47 MiB` (`0.0483 GiB`)** — **PASS** ngưỡng lý tưởng `<= 2.0 GB` (và cứng `<= 4.0 GB`), tốc độ **`3.30 turns/s`** trên GPU độc chiếm (`B0`: `39.74 ms/t` / `48.83 MiB`; `B1`: `41.69 ms/t` / `57.62 MiB`; `B2`: `293.96 ms/t` / `57.29 MiB` ở 100 lượt). *(Eager mode `B=1` trên Windows WDDM chạy đủ `r_max_eval=12` vòng dual-state khi chưa train; trọng số đã train dừng sớm ở `R ≈ 6–8`.)*
- **Training step BF16 (`--train-step`, `B=64 × L=128`, `R=8 / TBPTT k=4`, `K=12`, fused AdamW + EMA):** Đo core forward + backward + fused AdamW + EMA *(gồm `fact_encoder`, `prelude`, `working_memory`, `reasoning_core`, `verifier`, `world_model`, `coda`; chưa gồm `construction_scorer`, `concept_encoder` và lượt forward DER++ thứ 2 của G4)*: peak allocated **`2,795.58 MiB` (`2.7301 GiB <= 5.0 GB` — PASS)**, peak reserved **`3,214.00 MiB` (`3.14 GiB`)**, steady post-step **`159.45 MiB`**, **`564.85 ms/step`** (`113.3 samples/s`; `B0`: `1,652.17 MiB` / `222.85 ms`; `B1`: `1,674.97 MiB` / `258.63 ms`; `B2`: `2,770.49 MiB` / `531.09 ms`; full `G0→G4` `train_curriculum.py` gồm G4 DER++: `M1` peak **`4,837.57 MiB` `<= 5.0 GB`**).
- **CPU fallback (`--device cpu --preset bin-nano --turns 5,10 --train-step`):** Tự chọn profile `cpu-debug` (`8×96`, `R=4/6`), trả trường CUDA `null`, `tracemalloc` peak `1.247 MiB` (inference) / `0.169 MiB` (train), exit `0`.

---

## 6. Kế hoạch kiểm chứng (Verification Plan)

### 6.1. Automated Tests (`.\.venv\Scripts\python.exe -m pytest -v`)
- `tests/test_m0_env.py` *(M0 — đã xanh)*: Strict config type/range validation, typo rejection, `get_default_model_config()` cache clear, `resolve_effective_config`, data-driven profile select, `d_head` warp alignment, `create_run_dir`, `save_checkpoint_atomic`, `configure_torch_runtime`, SQLite WAL UTF-8.
- `tests/test_memory_store.py` *(M1 — đã xanh)*: Dual-DB (`base_knowledge.db` + `user_memory.db` + read-only pack), **pack/unpack `embed BLOB` (`float16`, `128B`)**, `schema_meta` dtype/dim guard, reentrant `transaction()`, `teacher_logits` + `surprise_score`, `TRANSIENT` vs `DEFINITIONAL`, **`hybrid_retrieve()` (cosine vector + PPR 2–4 hop `< 5 ms`)**, `safe_snapshot()` WAL checkpoint, M3 Sleep replay helpers, `CANDIDATE → VERIFIED`.
- `tests/test_surface_roundtrip.py` *(M1 — đã xanh)*: EN lemma/inflect (bất quy tắc, stacked modals), VI NFC + **Soft Lattice giữ từ đồng âm & chồng lấn**, tách/gắn **Pragmatic Wrapper**, `knowledge_epoch` read cache, bijection `SemanticFrame ↔ BinGraph` (`N_E = 62` gồm `LOCKED_BY`) + `graphs_isomorphic()`, UTF-8 OOV.
- `tests/test_mini_world.py` *(M2 — đã xanh)*: Hợp đồng `Environment ↔ Brain` (`NL` & `CODE`, `MappingProxyType`), xác định theo seed, 8 hành động lõi + `lock`/`unlock`, bắc cầu `2–4` hop + chuỗi hop ground-truth trên `1,000+` distractor facts, từ chối hành động vô lý, `UNKNOWN`, OOD split `0%` rò rỉ, **MLC dynamic episode**, biến thể tự nhiên `20–30%` (5 loại), calibration split độc lập (`15–20%` `UNKNOWN`).
- `tests/test_math_and_shapes.py` *(M3 — đã xanh, `35 passed`, 0 warning)*: Hợp đồng tensor ([Mục 4.2](AI_RESEARCH_FOUNDATIONS.md#L253)), AMP `fp32/bf16` không `NaN`, **`Slot Attention` tổng trọng số `= 1` theo trục slot**, **`EdgeBiasedGraphAttention` bất biến hoán vị**, **`10,000` bước Gated Delta-Rule `β ∈ (0, 2)` không nổ norm + giải đúng bài test *parity***, gradient TBPTT `detach()`, `EMA` warmup, **`ContinualBackprop` reset nơ-ron không làm giật output logits**.
- `tests/test_zero_retrain_concept.py` *(M3 — đã xanh)*: Thêm khái niệm mới ở pha *Wake* (`0` backward) → nhận diện, trỏ slot & sinh câu đúng cả Anh lẫn Việt.
- `tests/test_formula_inducer.py` *(M3 — đã xanh)*: Bóc tiểu từ ngữ khí VI, slot tùy chọn `?`, chấm điểm **MDL `ΔL > 0`**, từ chối mẫu xung đột, sinh `CANDIDATE` không tự promote, **Dreaming** sinh mẫu hợp lệ, rollback khi tụt hồi quy `> 2%`.
- `tests/test_sleep_learning.py` *(M3 — đã xanh, `15 passed`)*: `EMA` warmup, `ContinualBackprop`, `Shrink&Perturb`, `Dr. GRPO`, `SimPO`, `DER++`, Split Conformal `calibrate_threshold()`, lịch `WSD`, `G3` & `SleepTrainer` (checkpoint atomic, cổng hồi quy & rollback).
- `tests/test_rule_abuse_litmus.py` *(M3 — đã xanh)*: Chạy pipeline với trọng số mạng ngẫu nhiên (chưa train) → xác nhận accuracy Cấp 1–2 **`<= 15%`** (chứng minh frontend không ăn gian làm hộ mạng).
- `tests/test_bundle_export.py` *(M4 — đã xanh, `33 passed`)*: Export `.binpkg` → kiểm tra SHA-256, `ZIP_STORED` local-header extents, `weights_only=True`, xác nhận `user_memory.db` **không** bị rò rỉ mặc định, không sót `-wal`/`-shm`/`-journal`, rollback atomic khi import lỗi, và import chạy lại ở thư mục sạch cho kết quả giống hệt.
- `tests/test_m4_cli_smoke.py` *(M4 — đã xanh, `13 passed`)*: Smoke & regression test end-to-end trên `bin-nano` CPU (`tmp_path`) cho `train_curriculum.py`, `eval_suite.py`, `benchmark_vram.py`, `chat.py`. *(Mốc M0–M4 sau Phase 3: **`259 passed`** trong `264.31s (0:04:24)`, `0` warning — `213` M0–M3 + `33` `test_bundle_export.py` + `13` `test_m4_cli_smoke.py`; sau Wave 2 `a9a6025`: **`274 passed`** trong `206.38s (0:03:26)`, `ruff check .` **`0` lỗi**.)*

### 6.2. Benchmarks & Ablation trên RTX 3050 6 GB (`NHATHAO`)
So sánh **`B0` vs `B1` vs `B2` vs `M1`** cùng ngân sách tham số & compute qua **7 chỉ số**:
1. Cấp 0–1 ID accuracy (EN & VI) + **Vietnamese Natural / Pro-Drop / Topic–Comment / Unaccented split**
2. Cấp 2 **Compositional OOD**, **MLC Zero-Shot New-Word** & **Cross-Lingual Transfer (`VI ↔ EN`)**
3. Cấp 3 **Multi-Hop Reasoning (`2–4` hop trên kho `>= 1,000` facts)** + so sánh `E[R]` và số `retrieval_hops` (1-hop vs 3-hop)
4. **State-Tracking & Parity** (đối chiếu `β ∈ (0, 1)` vs `β ∈ (0, 2)`)
5. **Associative Recall** (`50–200` lượt hội thoại)
6. **Calibration & Abstention:** `ECE`, `Brier Score`, `AURC` và **Conformal coverage** ($\ge 1 - \alpha$)
7. **Continual Plasticity & Retention:** Điểm cấp cũ (regression `<= 2%`) **và** tốc độ học nhiệm vụ mới sau `N` vòng `/sleep`

### 6.3. Kiểm chứng thủ công tương tác (`scripts/chat.py --trace`)
1. Dạy từ mới song ngữ (`penguin` / `chim cánh cụt` là `bird`) → hỏi ngay cả Anh lẫn Việt (không `/sleep`).
2. Dạy chuỗi 3-hop bằng tiếng Việt có tiểu từ ngữ khí & tỉnh lược chủ ngữ → hỏi bằng tiếng Anh → kiểm tra trace `BinGraph`, `retrieval_hops` và `R`.
3. Hỏi điều chưa dạy → xác nhận abstention (`|C(x)| == 0`), không bịa.
4. Dạy xung đột `DEFINITIONAL` → hỏi xác nhận; cập nhật `TRANSIENT` → ghi đè `valid_to_tick`.
5. Dùng `/fix` sửa câu khô thành tự nhiên → chạy `/sleep` → kiểm tra câu trả lời mới, điểm hồi quy và `/candidates`.

---

## 7. Rủi ro kỹ thuật, Giới hạn & Điểm dừng sớm

*(Phân tích đầy đủ kèm trích dẫn nằm ở [Phần 3](AI_RESEARCH_FOUNDATIONS.md#L77) và [Phần 5](AI_RESEARCH_FOUNDATIONS.md#L502) của `AI_RESEARCH_FOUNDATIONS.md`.)*

| Rủi ro | Dấu hiệu cảnh báo sớm | Biện pháp xử lý đã khóa |
| :--- | :--- | :--- |
| **1. Luật tay làm hộ mạng** | *Rule-Abuse Litmus* `> 15%` | Chuyển hẳn sang Soft Lattice; cắt bớt luật quyết định ở frontend |
| **2. Trượt multi-hop trên kho lớn** | Single-shot miss fact hop 2–3 | PPR (`K_0=12`) + `ActiveRetrievalHead` (`max_hops=3`) |
| **3. Sụp / dao động ở M3** | Loss đứng yên, `NaN`, hoặc `R` kẹt `1`/`R_max` | Chạy nghiêm `G0 → G4`, `convergence + Q_head`, `Dr. GRPO`, TBPTT `detach()` |
| **4. Độ vênh khi sang Code (Chặng 3)** | Phải sửa `SharedReasonBlock` | Khóa **`BinGraph`** ngay từ M1, tương thích Code Property Graph |
| **5. Nhiễu `Formula Inducer` tiếng Việt** | Sinh hàng loạt candidate trùng nghĩa dính `à/ạ/nhé` | `CxG` 3 tầng tách `Pragmatic Wrapper` + MDL/Stitch (`ΔL > 0`) |
| **6. Quên cũ & chai lì khi `/sleep`** | Tụt hồi quy `> 2%` hoặc không học được mẫu mới | **DER++** + **Continual Backprop** + **EMA** + **rollback tự động `<= 2%`** |
| **7. Early-stop trước khi *grokking*** | Train loss `≈ 0` nhưng OOD Cấp 2–3 còn thấp | Theo dõi `||W||_F` & tiếp tục train dưới weight decay trước khi kết luận fail |
| **8. Kỳ vọng sai quy mô `8.49M`** | Đòi chat bách khoa mở / ARC-AGI-2 zero-data | Giữ đúng phạm vi Mini-World + dạy tương tác (`8,494,172` params `[ĐÃ ĐO — post-Wave-2 a9a6025]`); tăng cường MLC episodes; scale lên `bin-small`/`bin-medium` (`18.63M–44.61M`) khi cần |

---

## 8. Quyết định vận hành Mốc M0 `[ĐÃ CHỐT & ĐÃ ÁP DỤNG]`

- **Tên thống nhất:** **`bin`** (dự án, package `bin==0.1.0`, model & presets `bin-nano..bin-medium`).
- **Máy train & chạy chính:** `NHATHAO` (RTX 3050 6 GB Laptop `75W`, driver `560.94` / CUDA `12.6`, `i5-13420H`, `16 GB DDR5-5600`). Override cục bộ (git-ignored): [configs/model.local.yaml](../configs/model.local.yaml) (`active.*` = `rtx3050-6gb`/`bin-base`/`M1`, `compute_dtype`, `allow_tf32`, `compile_model`; kế thừa `batch=64×1`, `num_workers=0` từ profile `rtx3050-6gb` trong `configs/model.yaml`; riêng `train_curriculum.py` mặc định `--sleep-schedule quick` thay vì `standard`).
- **Đường dẫn & cache:** Toàn bộ `.venv`, `.cache/{uv,uv_python,uv_tools,pip,torch,tmp}` và `{data,runs,checkpoints,logs}` nằm trong `D:\nhathao\Projects\bin` (khóa ổ `D:` ở [configs/paths.local.yaml](../configs/paths.local.yaml), [.vscode/settings.json](../.vscode/settings.json) và 5 biến User env; **không có `HF_HOME`**).
- **Tái lập:** Snapshot mỗi run vào `runs/<run_id>/` qua [src/experiment.py](../src/experiment.py); ghim phiên bản tại [requirements.lock](../requirements.lock).
- **Hệ điều hành:** `LongPathsEnabled = 1` đã bật; pagefile auto `~2.62 GB` trên `C:\` (đủ cho `bin-base`; nâng lên `24–32 GB` nếu train preset lớn).
