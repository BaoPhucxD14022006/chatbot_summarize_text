# 📋 KẾ HOẠCH TRIỂN KHAI AGENTIC RAG CHATBOT (CRAG + SELF-RAG PIPELINE)

Tài liệu này mô tả chi tiết kiến trúc, các cải tiến kỹ thuật và lộ trình nâng cấp hệ thống **Chatbot Tóm Tắt & Hỏi Đáp Tài Liệu** hiện tại thành một **Agentic RAG Chatbot** có khả năng tự định tuyến (Routing), tự sửa truy vấn (Corrective Retrieval - Gate 1) và tự kiểm chứng/hiệu đính câu trả lời đa tiêu chí (Self-Verification & Revision - Gate 2).

---

## 1. Kiến Trúc Pipeline Tổng Thể (Đã Tối Ưu & Mở Rộng)

Bên cạnh luồng 7 bước cốt lõi bạn đã đề xuất, kế hoạch bổ sung thêm **Bước [0] (Enriched Indexing)**, **Evidence Pool (Bộ nhớ tích lũy bằng chứng)**, **Kiểm chứng 2 tầng (Deterministic + LLM Judge)** và **Chiến lược phân tầng Model (Fast/Strong LLM)** để đảm bảo độ chính xác cao nhất và giảm độ trễ.

```mermaid
flowchart TD
    Q(["🗣️ User Query + Chat History"]) --> R["[1] Intent Router & Guardrails"]

    R -- "chitchat / meta" --> R_CHAT["Trả lời trực tiếp thân thiện"]
    R -- "ngoài phạm vi / unsafe" --> R_REJECT["Từ chối lịch sự theo phạm vi"]
    R -- "mơ hồ (thiếu ngữ cảnh)" --> R_CLARIFY["Hỏi lại để làm rõ ý định"]
    R -- "tóm tắt toàn cục" --> R_SUM["Map-Reduce Summarizer"]
    R -- "hỏi về tài liệu (doc_qa)" --> RW["[2] Query Rewriter & Expander<br/>(Coreference + Domain Terms + Sub-queries)"]

    RW --> RET["[3] Hybrid Retrieval (Dense + BM25)<br/>──► RRF Fusion ──► Cross-Encoder Rerank (Top-k)"]
    RET --> POOL[("Evidence Pool<br/>(Tích lũy & khử trùng lặp Chunks)")]
    POOL --> G1{"[4] GATE 1:<br/>Bằng chứng có đủ không?"}

    G1 -- "INSUFFICIENT / PARTIAL<br/>(attempt < max_retries = 2)" --> FB1["Xác định khía cạnh còn thiếu<br/>(missing_aspects)"]
    FB1 --> RW

    G1 -- "INSUFFICIENT<br/>(đã hết lượt retry)" --> NO_INFO["❌ Trả lời: 'Tài liệu không có thông tin này'"]

    G1 -- "SUFFICIENT<br/>(hoặc PARTIAL khi hết retry)" --> GEN["[5] Constrained Generator<br/>(Bám sát Context + Inline Citation [C1], [C2])"]

    GEN --> G2{"[6] GATE 2: Multi-Aspect Verifier<br/>1. Faithfulness (Claim-level)<br/>2. Answer Relevance<br/>3. Consistency (History & Context)<br/>4. Citation Accuracy"}

    G2 -- "Đạt tất cả ngưỡng" --> FINAL(["✅ Trả lời người dùng + Hiển thị nguồn & Trace"])

    G2 -- "Không đạt<br/>(loop < N = 2)" --> REV["[7] Targeted Reviser<br/>(Nhận danh sách Claim lỗi + Feedback cụ thể)"]
    REV --> G2

    G2 -- "Hết N vòng vẫn còn lỗi" --> FALLBACK["⚠️ Safe Fallback:<br/>Giữ phần claim đã xác thực + Nêu rõ phần chưa xác nhận<br/>(hoặc từ chối nếu không có claim nào đạt)"]
```

---

## 2. Phân Tích Hiện Trạng & Các Điểm Cần Cải Thiện (Gap Analysis)

| Thành phần | Hiện trạng trong Codebase | Hạn chế hiện tại | Giải pháp cải thiện trong Pipeline mới |
| :--- | :--- | :--- | :--- |
| **Xử lý tài liệu** (`src/document_processor.py`) | Nối toàn bộ các trang thành 1 chuỗi `self.text` rồi mới cắt bằng `SemanticChunker`. | Mất thông tin số trang (`page_number`), tiêu đề mục; chunk có thể quá ngắn hoặc quá dài; không có mã định danh `chunk_id` chuẩn để đối chiếu trích dẫn. | **Enriched Chunking**: Giữ metadata `page_number`, `section_title`, gắn mã `[C1]`, `[C2]` cố định, thêm **Contextual Header** vào mỗi chunk và kiểm soát độ dài min/max. |
| **Truy xuất** (`src/vector_service.py`) | Chỉ dùng tìm kiếm vector đơn thuần (Dense Cosine Similarity) trên Qdrant với `k=4`. | Yếu khi tìm từ khóa chính xác, tên riêng, mã điều khoản, con số, từ viết tắt chuyên ngành; chưa có bước Rerank. | **Hybrid Search + Rerank**: Kết hợp **Dense Search (Qdrant)** + **Lexical Search (BM25)**, trộn bằng thuật toán **RRF**, sau đó chấm điểm lại bằng **NVIDIA Reranker** (`NVIDIARerank`). |
| **Điều phối luồng** (`src/ai_service.py`) | Chuỗi LCEL tuyến tính (`retrieve \| prompt \| llm`), gọi 1 lần duy nhất. | Không phân biệt câu hỏi xã giao với câu hỏi tài liệu; nếu retrieve sai cũng cố trả lời; không có cơ chế tự kiểm tra ảo giác (Hallucination) hay kiểm tra trích dẫn. | Xây dựng **Agent State Machine** gồm 7 bước với 2 cổng kiểm soát (**Gate 1** cho Retrieval và **Gate 2** cho Generation/Verification). |
| **Lịch sử chat** (`src/database.py`) | Chỉ lưu xuống SQLite để hiển thị lên UI, **chưa được truyền vào LLM** khi hỏi câu tiếp theo. | Người dùng hỏi câu nối tiếp (*"Chi phí của nó là bao nhiêu?"*, *"Ý thứ 2 ở trên nói gì?"*) thì bot không hiểu *"nó"* là gì. | Đưa lịch sử hội thoại gần nhất vào **Bước [1] (Router)**, **Bước [2] (Query Rewriter)** và **Bước [6] (Consistency Check)**. |
| **Giao diện** (`app.py`) | Hiển thị câu trả lời cuối cùng và danh sách nguồn bên dưới. | Khi chạy pipeline nhiều bước (Rewrite, Retry, Verify, Revise), người dùng chờ mà không biết hệ thống đang làm gì. | Bổ sung **Agent Reasoning Trace (`st.status`)** giống ChatGPT o1 / DeepSeek R1: hiển thị trực tiếp tiến trình qua từng Gate, số vòng lặp và điểm kiểm chứng. |

---

## 3. Các Cải Tiến Kỹ Thuật Chuyên Sâu Được Tích Hợp Vào Kế Hoạch

Để pipeline hoạt động trơn tru, thông minh và không bị chậm trong thực tế, kế hoạch này tích hợp sẵn **7 cải tiến quan trọng**:

1. **Bộ nhớ tích lũy bằng chứng (Cumulative Evidence Pool) ở Gate 1**:
   - *Vấn đề thường gặp*: Nếu lần retrieve 1 tìm được một nửa thông tin, rồi Gate 1 đánh giá chưa đủ và viết lại query để retrieve lần 2, các hệ thống thông thường sẽ xóa kết quả lần 1 đi và chỉ lấy kết quả lần 2.
   - *Cải tiến*: Tạo `evidence_pool` giữ lại tất cả các chunks được đánh giá là `RELEVANT` từ vòng trước, cộng dồn với các chunks mới ở vòng sau (khử trùng lặp theo `chunk_id`) trước khi đưa vào Bước [5].
2. **Phân loại 3 mức độ ở Gate 1 (`SUFFICIENT` / `PARTIAL` / `INSUFFICIENT`)**:
   - Thay vì chỉ có Có/Không, nếu câu hỏi có 2 vế mà sau khi hết 2 lần retry tài liệu chỉ có thông tin cho vế 1 (`PARTIAL`), hệ thống **không từ chối trắng** mà chuyển sang Bước [5] kèm cờ `partial_mode=True` để trả lời vế 1 có trích dẫn đầy đủ và nói rõ vế 2 không có trong tài liệu.
3. **Dual-Query Rewriting (Tách biệt Query Ngữ Nghĩa và Từ Khóa BM25)**:
   - Bước [2] sinh đồng thời:
     - `semantic_query`: Câu văn tự nhiên đầy đủ chủ-vị (tối ưu cho Dense Embedding & Reranker).
     - `bm25_keywords`: Các thuật ngữ chuyên ngành, từ đồng nghĩa, mã số, tên riêng (tối ưu cho tìm kiếm từ khóa BM25).
   - Hỗ trợ **Sub-query Decomposition**: Tự động tách câu hỏi phức hợp (so sánh nhiều mục) thành tối đa 3 truy vấn con.
4. **Kiểm chứng 2 tầng ở Gate 2 (Hybrid Deterministic + LLM Verifier)**:
   - *Tầng 1 (Deterministic Code - 0ms, 0 token)*: Dùng Regex bắt ngay các lỗi trích dẫn không tồn tại (VD: chỉ có `[C1]..[C5]` nhưng LLM trích dẫn `[C6]`), hoặc câu chứa con số/ngày tháng nhưng quên gắn nhãn `[Cx]`.
   - *Tầng 2 (LLM-as-a-Judge có cấu trúc)*: Tách câu trả lời thành từng mệnh đề (`claims`) và đối chiếu chéo với đúng chunk được gắn nhãn `[Cx]` để phát hiện *Citation Hallucination* (gắn nhãn `[C1]` nhưng nội dung lại bịa hoặc nằm ở `[C3]`).
5. **Cơ chế Hạ Cánh An Toàn Tự Động (Deterministic Safe Fallback) sau Bước [7]**:
   - Nếu sau $N$ vòng Revise mà câu trả lời vẫn còn một số mệnh đề không đạt kiểm chứng, hệ thống có thể tự động **giữ lại các mệnh đề đã được Gate 2 đóng dấu `SUPPORTED`** và gắn thông báo minh bạch cho phần thông tin chưa thể xác minh, đảm bảo không bao giờ trả về thông tin bịa đặt cho người dùng.
6. **Xử lý riêng ý định "Tóm tắt toàn cục" ở Router [1]**:
   - Nếu người dùng gõ vào ô chat *"Tóm tắt tài liệu này giúp tôi"*, việc chỉ lấy top-$k$ chunks qua RAG sẽ làm mất bức tranh tổng thể. Router [1] sẽ nhận diện nhánh `doc_summary` để tận dụng luồng Map-Reduce Summarization hoặc bản tóm tắt đã cache.
7. **Chiến lược điều phối Model (Tiered Model Routing)**:
   - Cho phép cấu hình dùng model phản hồi nhanh cho các bước điều hướng `[1]`, `[2]`, `[4]` (hoặc gộp bước để giảm số lần gọi API) và dùng model suy luận mạnh cho `[5]`, `[6]`, `[7]`.

---

## 4. Thiết Kế Chi Tiết Từng Bước Trong Pipeline

### Bước [0]: Enriched Document Processing & Hybrid Indexing
* **Cập nhật [`src/document_processor.py`](file:///d:/Projects/Chatbot%20Summary%20Text/chatbot_summarize_text/src/document_processor.py)**:
  * Khi đọc PDF/DOCX, trích xuất theo từng trang/đoạn để bảo toàn `page_number` và `section_title`.
  * Sau khi tách chunks, chuẩn hóa từng chunk thành cấu trúc `DocumentChunk`:
    * `chunk_id`: Mã định danh ngắn gọn để LLM trích dẫn (VD: `C1`, `C2`, ..., `Cn`).
    * `source`: Tên file tài liệu.
    * `page`: Số trang (nếu là PDF) hoặc số thứ tự phần.
    * `content`: Nội dung đoạn văn.
  * Tự động tạo một **Document Profile** ngắn (tên file, 5–10 từ khóa/chủ đề chính, độ dài) lưu vào state khi nạp tài liệu để cung cấp ngữ cảnh cho Router [1] và Query Rewriter [2].

---

### Bước [1]: Intent Router & Guardrails (`src/agent/router.py`)
* **Đầu vào**:
  * `user_query`: Câu hỏi hiện tại của người dùng.
  * `recent_history`: 4–6 tin nhắn gần nhất từ `HistoryChatDatabase`.
  * `doc_profile`: Thông tin tóm lược về tài liệu hiện tại (hoặc trạng thái `chưa nạp tài liệu`).
* **Đầu ra (Structured JSON / Pydantic `RouterOutput`)**:
  ```python
  class RouterOutput(BaseModel):
      intent: Literal[
          "doc_qa",             # Hỏi đáp thông tin dựa trên tài liệu -> Qua Bước [2]
          "doc_summary",        # Yêu cầu tóm tắt tổng quan tài liệu -> Qua Summarizer
          "chitchat",           # Chào hỏi, cảm ơn, hỏi chức năng bot -> Trả lời trực tiếp
          "clarification",      # Câu hỏi quá cụt/mơ hồ không rõ chủ thể -> Hỏi lại user
          "out_of_scope"        # Câu hỏi ngoài phạm vi tài liệu / không liên quan -> Từ chối
      ]
      confidence: float
      reasoning: str
      direct_response: Optional[str] = None  # Câu trả lời ngay nếu intent != "doc_qa"
  ```
* **Logic xử lý**:
  * Kiểm tra nhanh bằng rule: Nếu `intent in {"doc_qa", "doc_summary"}` nhưng người dùng **chưa tải/nạp tài liệu**, trả về ngay thông báo hướng dẫn người dùng tải tài liệu ở thanh bên trái mà không cần chạy tiếp.
  * Nếu `intent in {"chitchat", "clarification", "out_of_scope"}`: Trả về `direct_response` lịch sự, chuẩn xác và kết thúc luồng ngay tại Bước [1].

---

### Bước [2]: Query Rewriter & Domain Expander (`src/agent/query_rewriter.py`)
* **Đầu vào**:
  * `original_query`: Câu hỏi gốc.
  * `recent_history`: Lịch sử hội thoại.
  * `doc_profile`: Chủ đề và thuật ngữ của tài liệu.
  * `retry_context` *(nếu quay lại từ Gate 1)*: Danh sách các câu query đã thử trước đó (`failed_queries`) và các khía cạnh thông tin còn thiếu (`missing_aspects`).
* **Nhiệm vụ**:
  1. **Coreference Resolution (Giải quyết đại từ)**: Thay thế *"nó"*, *"ông ấy"*, *"mục trên"*, *"phương pháp này"* bằng danh từ cụ thể từ lịch sử chat.
  2. **Domain Term Expansion (Mở rộng thuật ngữ)**: Bổ sung các thuật ngữ chuyên ngành tương đương có khả năng xuất hiện trong văn bản chính thức.
  3. **Query Decomposition**: Nếu câu hỏi có nhiều ý độc lập, tách thành tối đa 3 `sub_queries`.
  4. **Corrective Reformulation (Khi Gate 1 báo thiếu bằng chứng)**: Dựa vào `missing_aspects`, đổi góc tiếp cận (ví dụ: mở rộng phạm vi từ khóa hoặc tìm theo khái niệm bao quát hơn), tuyệt đối không lặp lại câu query cũ.
* **Đầu ra (`RewriteOutput`)**:
  ```python
  class RewriteOutput(BaseModel):
      standalone_query: str         # Câu hỏi hoàn chỉnh đã làm rõ ngữ cảnh
      sub_queries: List[str]        # Danh sách 1-3 truy vấn tìm kiếm ngữ nghĩa
      bm25_keywords: List[str]      # Danh sách từ khóa chính xác / thuật ngữ mở rộng cho BM25
      rewrite_strategy: str         # Giải thích ngắn lý do viết lại
  ```

---

### Bước [3]: Hybrid Retrieval & Cross-Encoder Reranking (`src/vector_service.py` & `src/agent/retriever.py`)
* **Quy trình 3 giai đoạn**:
  1. **Giai đoạn 3.1 — Hybrid Search (Dense + Lexical BM25)**:
     * *Dense Search*: Truy vấn `sub_queries` trên Qdrant bằng `NVIDIAEmbeddings` (`top_k = 12`).
     * *Lexical Search*: Truy vấn `bm25_keywords` + `standalone_query` trên bộ chỉ mục **BM25** (`rank_bm25` lưu trong bộ nhớ/disk cùng lúc khi index tài liệu) (`top_k = 12`).
  2. **Giai đoạn 3.2 — Reciprocal Rank Fusion (RRF)**:
     * Hợp nhất kết quả từ Dense và BM25 theo công thức:
       $$\text{Score}_{\text{RRF}}(d) = \frac{0.6}{60 + \text{rank}_{\text{dense}}(d)} + \frac{0.4}{60 + \text{rank}_{\text{bm25}}(d)}$$
     * Khử trùng lặp theo `chunk_id`, chọn ra top 15 ứng viên tốt nhất.
  3. **Giai đoạn 3.3 — Reranking (Xếp hạng tinh)**:
     * Đưa top 15 ứng viên cùng `standalone_query` qua **Cross-Encoder Reranker** (`NVIDIARerank` từ `langchain_nvidia_ai_endpoints` hoặc bộ chấm điểm tương đương).
     * Lọc lấy **Top-$k$** ($k = 5$) đoạn có điểm cao nhất và vượt ngưỡng tối thiểu, sau đó cập nhật vào `Evidence Pool`.

---

### Bước [4]: GATE 1 — Evidence Sufficiency Grader (`src/agent/gate1_grader.py`)
* **Đầu vào**:
  * `standalone_query` (và `sub_queries`).
  * `evidence_pool`: Các chunks đã thu thập được (kèm điểm số và nội dung).
  * `attempt_count`: Số lần đã thực hiện retrieve (bắt đầu từ 1, tối đa `max_retries = 2` lần viết lại).
* **Nhiệm vụ**:
  * Đánh giá từng chunk trong `evidence_pool` xem chunk nào thực sự chứa thông tin liên quan (`relevant_chunk_ids`), loại bỏ các chunk nhiễu (irrelevant noise) để không làm rối Generator.
  * Kiểm tra xem các chunks hợp lệ đã trả lời được toàn bộ các vế của câu hỏi chưa.
* **Đầu ra (`Gate1Output`)**:
  ```python
  class Gate1Output(BaseModel):
      status: Literal["SUFFICIENT", "PARTIAL", "INSUFFICIENT"]
      relevant_chunk_ids: List[str]   # Chỉ giữ lại các chunk thực sự có ích
      missing_aspects: List[str]      # Các thông tin còn thiếu cần tìm thêm nếu retry
      reasoning: str
  ```
* **Luồng điều hướng tại Gate 1**:
  * **Trường hợp 1**: `status == "SUFFICIENT"` $\rightarrow$ Chuyển thẳng sang **Bước [5] (Generate)**.
  * **Trường hợp 2**: `status in {"PARTIAL", "INSUFFICIENT"}` **VÀ** `attempt_count <= max_retries (2)`:
    * Tăng `attempt_count += 1`.
    * Truyền `missing_aspects` + `previous_queries` quay lại **Bước [2] (Viết lại query)** $\rightarrow$ **Bước [3] (Retrieve lại)**.
  * **Trường hợp 3**: Đã hết số lần thử (`attempt_count > max_retries`):
    * Nếu `status == "INSUFFICIENT"` (hoàn toàn không có chunk nào liên quan): **Dừng ngay** và trả về câu trả lời chuẩn: *"Tài liệu không có thông tin này."*
    * Nếu `status == "PARTIAL"` (có bằng chứng cho một phần câu hỏi): Chuyển sang **Bước [5]** với cờ `is_partial_evidence = True` cùng danh sách `missing_aspects` để Generator trả lời phần có bằng chứng và nêu rõ phần tài liệu không đề cập.

---

### Bước [5]: Constrained Generator (`src/agent/generator.py`)
* **Đầu vào**:
  * `original_query`, `standalone_query`.
  * `verified_chunks`: Chỉ các chunks đã vượt qua Gate 1, được định dạng chuẩn:
    ```text
    [C1] (Nguồn: baomoihomnay.pdf | Trang 1): <Nội dung đoạn 1>
    [C2] (Nguồn: baomoihomnay.pdf | Trang 3): <Nội dung đoạn 2>
    ```
  * `chat_history`: Để giữ mạch xưng hô và tính nhất quán.
  * `is_partial_evidence` & `missing_aspects`: Nếu chỉ có bằng chứng một phần.
* **Quy tắc sinh câu trả lời (Strict Grounding Rules)**:
  1. **Tuyệt đối chỉ sử dụng thông tin trong `verified_chunks`**. Không suy diễn, không dùng kiến thức ngoài.
  2. **Trích dẫn nội dòng (Inline Citation)**: Mọi câu khẳng định thông tin, con số, ngày tháng, sự kiện bắt buộc phải gắn mã `[C1]`, `[C2]` ngay cuối mệnh đề đó.
  3. Nếu `is_partial_evidence == True`, trả lời đầy đủ phần có trong tài liệu kèm trích dẫn, và thêm một mục ngắn cuối câu trả lời nêu rõ khía cạnh nào không được đề cập trong tài liệu.

---

### Bước [6]: GATE 2 — Multi-Aspect Verifier (`src/agent/gate2_verifier.py`)
Kiểm chứng bản nháp `draft_answer` qua **2 tầng kiểm tra nghiêm ngặt**:

#### Tầng 6.1: Kiểm tra tất định bằng Code (Deterministic Validator)
1. **Valid Citation IDs**: Trích xuất toàn bộ патtern `\[C\d+\]` trong `draft_answer`. Nếu có bất kỳ mã `[Cx]` nào không nằm trong tập `verified_chunks` $\rightarrow$ Báo lỗi `INVALID_CITATION_ID`.
2. **Citation Coverage**: Kiểm tra xem câu trả lời (khi không phải là câu từ chối) có chứa ít nhất một trích dẫn hợp lệ không.

#### Tầng 6.2: Kiểm tra ngữ nghĩa đa chiều (LLM Structured Verifier)
 Phân rã `draft_answer` thành danh sách từng mệnh đề (`claims`) và chấm 4 tiêu chí:
1. **Faithfulness (Độ trung thực)**:
   * Mỗi claim được gắn nhãn: `SUPPORTED` (được hỗ trợ trực tiếp bởi context), `UNSUPPORTED` (bịa đặt / suy diễn quá mức), hoặc `CONTRADICTED` (ngược lại với context).
2. **Answer Relevance (Độ liên quan)**:
   * Câu trả lời có giải quyết trực tiếp câu hỏi của người dùng không? Có bị lạc đề không? (Thang điểm `0.0 - 1.0`).
3. **Consistency (Tính nhất quán)**:
   * Các câu trong bản nháp có mâu thuẫn với nhau hoặc mâu thuẫn với những thông tin đã xác nhận trong `chat_history` không?
4. **Citation Accuracy (Độ chuẩn xác của trích dẫn)**:
   * Với mỗi claim gắn nhãn `[Cx]`, kiểm tra xem nội dung của chính chunk `Cx` đó có thực sự chứa bằng chứng cho claim đó không (bắt lỗi nội dung nằm ở `C2` nhưng lại gắn nhầm `[C1]`).

* **Đầu ra (`VerificationReport`)**:
  ```python
  class ClaimAudit(BaseModel):
      claim_text: str
      cited_ids: List[str]
      verdict: Literal["SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "WRONG_CITATION"]
      correct_chunk_id: Optional[str] = None
      explanation: str

  class VerificationReport(BaseModel):
      is_passed: bool
      faithfulness_score: float       # Tỷ lệ claims SUPPORTED (yêu cầu = 1.0)
      relevance_score: float          # Yêu cầu >= 0.75
      is_consistent: bool             # Yêu cầu = True
      citation_accurate: bool         # Yêu cầu = True
      claims_audit: List[ClaimAudit]
      failed_claims: List[ClaimAudit] # Danh sách các claims bị lỗi
      revision_instructions: str      # Hướng dẫn sửa cụ thể cho Bước [7]
  ```
* **Luồng điều hướng tại Gate 2**:
  * **Đạt ngưỡng (`is_passed == True`)**: Chấp nhận câu trả lời $\rightarrow$ Trả về cho người dùng.
  * **Không đạt ngưỡng (`is_passed == False`)**:
    * Nếu `revision_attempt < max_revisions (N = 2)` $\rightarrow$ Chuyển sang **Bước [7] (Revise)**.
    * Nếu `revision_attempt >= max_revisions` $\rightarrow$ Chuyển sang **Cơ chế Safe Fallback**.

---

### Bước [7]: Targeted Reviser & Safe Fallback (`src/agent/reviser.py`)
* **Khi còn lượt sửa (`revision_attempt < N`)**:
  * Nhận `draft_answer`, `verified_chunks`, cùng `failed_claims` và `revision_instructions` từ Gate 2.
  * Thực hiện sửa có trọng điểm:
    * Xóa bỏ hoàn toàn các mệnh đề bị đánh dấu `UNSUPPORTED`.
    * Sửa lại nội dung các mệnh đề `CONTRADICTED` theo đúng `verified_chunks`.
    * Gắn lại đúng mã `[Cx]` cho các mệnh đề bị `WRONG_CITATION`.
    * Bổ sung phần trả lời còn thiếu nếu `relevance_score` thấp.
  * Tăng `revision_attempt += 1` và **quay lại Bước [6] (Gate 2)** để kiểm chứng lại bản sửa.
* **Khi đã hết $N$ vòng mà vẫn còn lỗi (Safe Fallback)**:
  * **Trường hợp A**: Có ít nhất 1 mệnh đề đạt `SUPPORTED` trong `claims_audit`:
    * Tổng hợp câu trả lời **chỉ từ các mệnh đề đã đạt `SUPPORTED`** (kèm trích dẫn đúng).
    * Thêm phần ghi chú rõ ràng ở cuối:
      > ⚠️ **Lưu ý xác thực:** Một số chi tiết liên quan đến *[nội dung chưa xác nhận]* chưa có đủ bằng chứng nhất quán trong tài liệu nên đã được lược bỏ để đảm bảo tính chính xác.
  * **Trường hợp B**: Không có mệnh đề nào đạt `SUPPORTED`:
    * Từ chối an toàn: *"Tài liệu hiện tại không cung cấp đủ thông tin xác thực để trả lời chính xác câu hỏi này."*

---

## 5. Cấu Trúc Thư Mục Mã Nguồn Sau Khi Nâng Cấp

```text
chatbot_summarize_text/
├── app.py                          # Giao diện Streamlit ChatGPT + Agent Reasoning Trace UI
├── config.py                       # Cấu hình ngưỡng Gate 1, Gate 2, Models, Số vòng lặp
├── plan.md                         # Tài liệu kế hoạch triển khai này
├── requirements.txt                # Bổ sung rank-bm25, pydantic
├── static/
│   ├── prompt.yaml                 # Toàn bộ System Prompts cho 7 bước Agent
│   └── style.css                   # CSS giao diện ChatGPT + Hiển thị Citation & Trace
├── src/
│   ├── __init__.py
│   ├── document_processor.py       # [Cập nhật] Trích xuất kèm page_number, chunk_id, DocumentProfile
│   ├── vector_service.py           # [Cập nhật] Hybrid Search (Qdrant Dense + BM25) + RRF + Reranker
│   ├── database.py                 # Quản lý SQLite lịch sử hội thoại
│   ├── ai_service.py               # Facade kết nối Agent Orchestrator và Summarizer
│   └── agent/                      # [MỚI] Package chứa toàn bộ pipeline Agentic RAG
│       ├── __init__.py
│       ├── schemas.py              # Pydantic Models & AgentState cho toàn bộ 7 bước
│       ├── router.py               # [Bước 1] Intent Router & Out-of-scope Guardrail
│       ├── query_rewriter.py       # [Bước 2] Viết lại query, giải quyết đại từ & mở rộng thuật ngữ
│       ├── retriever.py            # [Bước 3] Điều phối Hybrid Search -> RRF -> Rerank
│       ├── gate1_grader.py         # [Bước 4] Gate 1: Đánh giá bằng chứng & xác định missing_aspects
│       ├── generator.py            # [Bước 5] Sinh câu trả lời bám sát context có trích dẫn [Cx]
│       ├── gate2_verifier.py       # [Bước 6] Gate 2: Kiểm chứng Faithfulness, Relevance, Consistency, Citation
│       ├── reviser.py              # [Bước 7] Sửa câu trả lời theo feedback & Safe Fallback
│       └── orchestrator.py         # State Machine điều phối toàn bộ pipeline & ghi log từng bước
└── tests/                          # Bộ Unit Tests & Integration Tests cho từng bước Agent
```

---

## 6. Các Tham Số Cấu Hình Mới Trong `config.py`

```python
class AgentConfig:
    # Cấu hình vòng lặp
    MAX_RETRIEVE_RETRIES: int = 2      # Tối đa 1-2 lần viết lại query ở Gate 1
    MAX_REVISION_LOOPS: int = 2        # Tối đa N=2 vòng sửa ở Gate 2 -> Bước 7

    # Cấu hình Hybrid Search & Rerank (Bước 3)
    DENSE_TOP_K: int = 12
    BM25_TOP_K: int = 12
    RRF_K: int = 60
    DENSE_WEIGHT: float = 0.6
    BM25_WEIGHT: float = 0.4
    RERANK_TOP_K: int = 5
    NVIDIA_RERANK_MODEL: str = "nvidia/llama-3.2-nv-rerankqa-1b-v2"

    # Ngưỡng kiểm chứng Gate 2 (Bước 6)
    MIN_FAITHFULNESS_SCORE: float = 1.0   # 100% claim phải có bằng chứng
    MIN_RELEVANCE_SCORE: float = 0.75     # Điểm trả lời đúng trọng tâm tối thiểu
    HISTORY_WINDOW_SIZE: int = 6          # Số tin nhắn lịch sử đưa vào Router/Rewriter
```

---

## 7. Lộ Trình Triển Khai Chi Tiết (Implementation Roadmap)

### Giai đoạn 1: Nâng cấp tầng Dữ liệu & Hybrid Retrieval (Bước [0] & Bước [3])
1. Bổ sung thư viện `rank-bm25` vào `requirements.txt`.
2. Cập nhật `DocumentExtractor` và `DocumentChunker` trong [`src/document_processor.py`](file:///d:/Projects/Chatbot%20Summary%20Text/chatbot_summarize_text/src/document_processor.py) để gắn metadata `chunk_id` (`C1`, `C2`, ...), `page_number`, `source` và sinh `DocumentProfile`.
3. Nâng cấp [`src/vector_service.py`](file:///d:/Projects/Chatbot%20Summary%20Text/chatbot_summarize_text/src/vector_service.py):
   - Tích hợp chỉ mục `BM25Okapi` song song với Qdrant.
   - Cài đặt hàm hợp nhất `hybrid_search_rrf()` và tích hợp `NVIDIARerank` (kèm cơ chế fallback tự động).

### Giai đoạn 2: Xây dựng Schemas, Prompts & Cụm Điều Hướng Truy Vấn (Bước [1], [2], [4])
1. Tạo `src/agent/schemas.py` định nghĩa đầy đủ các Pydantic models (`AgentState`, `RouterOutput`, `RewriteOutput`, `Gate1Output`, `VerificationReport`, `AgentStepLog`).
2. Bổ sung các prompt chuyên biệt vào [`static/prompt.yaml`](file:///d:/Projects/Chatbot%20Summary%20Text/chatbot_summarize_text/static/prompt.yaml) với định dạng ép kiểu JSON chặt chẽ.
3. Cài đặt:
   - `src/agent/router.py` (Bước [1]).
   - `src/agent/query_rewriter.py` (Bước [2]).
   - `src/agent/gate1_grader.py` (Bước [4]) kèm vòng lặp retry quay về Bước [2].

### Giai đoạn 3: Xây dựng Cụm Sinh, Kiểm Chứng Đa Chiều & Hiệu Đính (Bước [5], [6], [7])
1. Cài đặt `src/agent/generator.py` (Bước [5]) ép trích dẫn inline `[C1]`, `[C2]`.
2. Cài đặt `src/agent/gate2_verifier.py` (Bước [6]) gồm bộ kiểm tra Regex (Deterministic) và bộ chấm điểm 4 tiêu chí (Faithfulness, Relevance, Consistency, Citation).
3. Cài đặt `src/agent/reviser.py` (Bước [7]) xử lý vòng lặp hiệu đính và cơ chế hạ cánh an toàn (Safe Fallback).

### Giai đoạn 4: Kết nối Orchestrator & Nâng cấp Giao diện Streamlit
1. Tạo `src/agent/orchestrator.py` kết nối toàn bộ các bước từ `[1]` đến `[7]`, hỗ trợ callback đẩy trạng thái thời gian thực lên giao diện.
2. Cập nhật [`app.py`](file:///d:/Projects/Chatbot%20Summary%20Text/chatbot_summarize_text/app.py):
   - Thêm khung hiển thị **Quá trình suy nghĩ & kiểm chứng của Agent (Reasoning Trace)** ngay trên mỗi câu trả lời.
   - Hiển thị huy hiệu xác thực (**Verified Badge**: `✅ Đã kiểm chứng 100% Faithfulness | Vòng sửa: 0`) hoặc cảnh báo khi ở chế độ trả lời một phần.
   - Cho phép tùy chỉnh số vòng lặp Gate 1 (`max_retries`) và Gate 2 (`max_revisions`) ngay trong Sidebar.

### Giai đoạn 5: Kiểm thử toàn diện (Unit & Pipeline Tests)
1. Viết bộ test trong `tests/test_agent_pipeline.py` kiểm tra từng nhánh:
   - Nhánh Chitchat / Ngoài phạm vi (dừng ở Bước [1]).
   - Nhánh viết lại query có đại từ thay thế (Bước [2]).
   - Nhánh bằng chứng thiếu phải chạy lại vòng lặp Gate 1 $\rightarrow$ Bước [2] $\rightarrow$ Bước [3].
   - Nhánh câu trả lời nháp bịa số liệu hoặc sai mã trích dẫn bị Gate 2 bắt lỗi $\rightarrow$ Bước [7] sửa lại thành công.
   - Nhánh hết số vòng lặp trả về Safe Fallback.

