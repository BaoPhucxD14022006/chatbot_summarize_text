# AI Document Summarizer & Agentic RAG Chatbot (CRAG + Self-RAG)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA-AI_Endpoints-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Framework-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)](https://python.langchain.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Database-DC382D?style=for-the-badge)](https://qdrant.tech/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Unit_Tests-55%2F55_Passing-brightgreen?style=for-the-badge)](tests/)

Hệ thống **Agentic RAG Chatbot** hỗ trợ trích xuất, phân tích, tóm tắt tài liệu tự động (bao gồm cả **tài liệu PDF scan** qua **Vision OCR**) và hỏi đáp đối chiếu ngữ cảnh chuyên sâu dựa trên kiến trúc **CRAG (Corrective RAG)** kết hợp **Self-RAG (Self-Verification)**. Hệ thống sở hữu cơ chế tự định tuyến ý định, tự sửa truy vấn khi thiếu bằng chứng (**Gate 1**), và thẩm định/hiệu đính câu trả lời đa tiêu chí (**Gate 2**).

Đặc biệt, hệ thống được thiết kế theo kiến trúc **Multi-Agent Subagents** vận hành bởi các mô hình chuyên biệt từ **NVIDIA NIM**, giúp giảm thiểu **thiên vị tự thân (Self-Preference Bias)** trong quá trình đánh giá chất lượng câu trả lời.

---

## Tính Năng Nổi Bật (Key Features)

- **[0] Trích xuất Tài liệu Lai & Vision OCR cho PDF Scan**: Tự động phát hiện từng trang PDF dạng ảnh scan (hoặc chế độ ép OCR toàn bộ trang), trích xuất văn bản tiếng Việt/tiếng Anh và bảng biểu thành Markdown qua **NVIDIA NIM Vision (`nvidia/nemotron-3.5-super-vl-120b-a12b`)** kết hợp PyMuPDF, kèm hỗ trợ fallback cục bộ nếu có `rapidocr-onnxruntime`.
- **[1] Định tuyến ý định & Guardrails (Intent Router)**: Tự động phân loại 5 nhánh: Hỏi đáp tài liệu (`doc_qa`), Tóm tắt toàn cục (`doc_summary`), Chitchat xã giao, Làm rõ ngữ cảnh (`clarification`), hoặc Từ chối ngoài phạm vi (`out_of_scope`).
- **[2] Viết lại truy vấn ngữ nghĩa (Query Rewriter)**: Tự động phân giải đại từ chỉ định dựa trên lịch sử chat, mở rộng thuật ngữ chuyên ngành và tách câu hỏi phức hợp thành các sub-queries & từ khóa BM25.
- **[3] Tìm kiếm lai (Hybrid Search: Qdrant Dense + BM25 Lexical) & Reranking**: Kết hợp tìm kiếm vector ngữ nghĩa và tìm kiếm từ khóa chính xác qua thuật toán Reciprocal Rank Fusion (RRF), chấm điểm lại bằng Cross-Encoder Reranker.
- **[4] GATE 1 (Kiểm định tính đầy đủ của bằng chứng)**: Tự động đánh giá bằng chứng (`SUFFICIENT` / `PARTIAL` / `INSUFFICIENT`), tự kích hoạt vòng lặp viết lại query và tìm kiếm bổ sung (tối đa 1–2 lần) nếu thiếu dữ liệu.
- **[5] Sinh câu trả lời bám sát ngữ cảnh (Constrained Generator)**: Bắt buộc gắn mã trích dẫn nội dòng `[C1]`, `[C2]` đối chiếu trực tiếp với từng đoạn bằng chứng.
- **[6] GATE 2 (Thẩm định độc lập đa tiêu chí 2 tầng)**:
  - *Tầng 1 (Deterministic Check)*: Bắt lỗi trích dẫn không tồn tại và thiếu trích dẫn bằng mã nguồn quy chuẩn.
  - *Tầng 2 (LLM-as-a-Judge Độc Lập)*: Thẩm định 4 tiêu chí cốt lõi: **Faithfulness (100%)**, **Answer Relevance (>=75%)**, **Consistency**, và **Citation Accuracy**.
- **[7] Hiệu đính có trọng điểm (Targeted Reviser) & Hạ cánh an toàn (Safe Fallback)**: Tự động sửa lại câu trả lời theo feedback của Gate 2. Nếu sau $N$ vòng vẫn còn lỗi, tự động trích xuất các mệnh đề đã được xác nhận kèm ghi chú cảnh báo minh bạch.
- **Kiến trúc Chống Thiên Vị (Anti-Bias Multi-Agent)**: Generator và Gate 2 Verifier sử dụng 2 mô hình độc lập từ 2 nhà phát triển/kiến trúc khác nhau, loại bỏ nguy cơ mô hình tự chấm điểm dễ dãi cho chính mình.
- **Giao diện ChatGPT Dark Theme & Agent Reasoning Trace**: Hiển thị trực quan từng bước suy nghĩ, tiến trình OCR trang scan, các vòng lặp sửa lỗi và thông số kiểm chứng theo thời gian thực bằng Streamlit.

---

## Sơ Đồ Quy Trình Pipeline (Agentic Workflow)

```mermaid
flowchart TD
    DocInput["Tài liệu đầu vào (.pdf, .docx, .txt, .md)"] --> ParseStep["[0] Hybrid Document Extractor<br/>(Native Text + Vision OCR cho PDF Scan)"]
    ParseStep --> ChunkStep["Semantic Chunking & Indexing<br/>(Qdrant Dense + BM25 + Metadata Trang/OCR)"]

    UserQuery["Query của Người dùng"] --> Step1["[1] Router & Guardrails<br/>(Intent Classification)"]

    Step1 -->|Chitchat / Ngoài phạm vi| DirectReply["Trả lời trực tiếp / Từ chối lịch sự"]
    Step1 -->|Yêu cầu tóm tắt| SummaryFlow["Kích hoạt Tóm tắt toàn cục"]
    Step1 -->|Hỏi đáp tài liệu| Step2["[2] Query Rewriter<br/>(Lịch sử + Sub-queries + BM25)"]

    ChunkStep --> Step3
    Step2 --> Step3["[3] Hybrid Search & Reranking<br/>(Qdrant Dense + BM25 + RRF)"]
    Step3 --> Step4{"[4] GATE 1: Bằng chứng<br/>có đủ trả lời không?"}

    Step4 -- "Chưa đủ (INSUFFICIENT / PARTIAL)" --> RetryCheck{"Còn lượt retry?<br/>(Tối đa 1-2 lần)"}
    RetryCheck -- "Còn" --> Step2
    RetryCheck -- "Hết lượt & Không có bằng chứng" --> NoInfoReply["'Tài liệu không có thông tin này'"]
    RetryCheck -- "Hết lượt nhưng còn một phần" --> Step5

    Step4 -- "Đủ bằng chứng (SUFFICIENT)" --> Step5["[5] Constrained Generator<br/>(Sinh câu trả lời + Trích dẫn [C1], [C2])"]

    Step5 --> Step6{"[6] GATE 2: Thẩm định 4 tiêu chí<br/>- Faithfulness - Relevance<br/>- Consistency - Citation"}

    Step6 -- "ĐẠT CHUẨN" --> FinalAnswer["Trả lời Người dùng<br/>(Kèm nguồn trích dẫn đối chiếu)"]

    Step6 -- "KHÔNG ĐẠT" --> ReviseCheck{"Còn lượt hiệu đính?<br/>(Tối đa N vòng)"}
    ReviseCheck -- "Còn" --> Step7["[7] Targeted Reviser<br/>(Sửa theo danh sách lỗi của Gate 2)"]
    Step7 --> Step6

    ReviseCheck -- "Hết lượt hiệu đính" --> SafeFallback["Safe Fallback<br/>(Trả lời phần chắc chắn + cảnh báo phần chưa xác nhận)"]
```

---

## Phân Bổ Mô Hình Multi-Agent (Chống Bias)

| Thành phần Pipeline | Subagent / Service | Mô hình Mặc định (NVIDIA NIM) | Kiến trúc & Nhiệm vụ chuyên biệt |
| :--- | :--- | :--- | :--- |
| **Bước [0]** | **Vision OCR Service** | `nvidia/nemotron-3.5-super-vl-120b-a12b` | **NVIDIA Vision-Language (120B)**: OCR trang PDF scan tiếng Việt/Anh và trích xuất bảng sang Markdown |
| **Bước [1]** | **Router & Guardrails** | `nvidia/nemotron-3.5-bolt-e4b` | **NVIDIA Bolt**: Phản hồi nhanh, phân loại ý định và trả JSON cấu trúc |
| **Bước [2]** | **Query Rewriter** | `poolside/laguna-xs-2.1` | **Poolside**: Diễn ngôn linh hoạt, tách sub-queries và từ khóa BM25 |
| **Bước [3]** | **Hybrid Retriever** | `nvidia/nemotron-3.5-embed-1b` | **NVIDIA Embedding (2048-dim)**: Phối hợp Qdrant Vector + BM25 + RRF |
| **Bước [4]** | **Gate 1 Evidence Grader** | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | **NVIDIA Reasoning (30B)**: Đánh giá logic khách quan tính đầy đủ của bằng chứng |
| **Bước [5]** | **Constrained Generator** | `nvidia/nemotron-3.5-bolt-e4b` | **NVIDIA Bolt**: Tuân thủ grounding nghiêm ngặt, gắn mã trích dẫn `[C1]`, `[C2]` |
| **Bước [6]** | **Gate 2 Multi-Aspect Verifier** | `poolside/laguna-xs-2.1` | **Poolside (Độc lập)**: Thẩm định 4 tiêu chí, độc lập hoàn toàn với Generator |
| **Bước [7]** | **Targeted Reviser** | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | **NVIDIA Reasoning (30B)**: Sửa chữa các claim sai lệch theo feedback của Gate 2 |

> [!IMPORTANT]
> **Nguyên tắc Chống Tự Thiên Vị (Anti-Self-Preference Bias)**:  
> Generator và Gate 2 Verifier được thiết lập sử dụng 2 mô hình khác nhau (`nvidia/nemotron-3.5-bolt-e4b` và `poolside/laguna-xs-2.1`). Người dùng cũng có thể dễ dàng tùy chỉnh độc lập từng mô hình trong thanh cài đặt trên giao diện Streamlit.

---

## Cấu Trúc Thư Mục Dự Án (Project Structure)

```text
chatbot_summarize_text/
├── data/                               # Dữ liệu tài liệu mẫu & vector storage
│   ├── baomoihomnay.docx               # Tài liệu Word thử nghiệm
│   ├── baomoihomnay.pdf                # Tài liệu PDF thử nghiệm
│   └── truyen.pdf                      # Sách/truyện PDF mẫu
│
├── docs/                               # Tài liệu thiết kế kiến trúc
│   └── plan.md                         # Đặc tả chi tiết kế hoạch Agentic RAG Pipeline
│
├── src/                                # Mã nguồn chính
│   ├── __init__.py
│   ├── ai_service.py                   # Service tích hợp LLM NVIDIA & RAG Pipeline
│   ├── database.py                     # Quản lý cơ sở dữ liệu lịch sử hội thoại (SQLite)
│   ├── document_processor.py           # Trích xuất PDF/DOCX lai (Text + OCR) & SemanticChunker
│   ├── ocr_service.py                  # Dịch vụ nhận diện trang scan & NVIDIA NIM Vision OCR
│   ├── vector_service.py               # Vector DB Qdrant & Tìm kiếm lai BM25 + Dense
│   │
│   └── agent/                          # Module Multi-Agent Pipeline (Steps 1-7)
│       ├── __init__.py
│       ├── schemas.py                  # Pydantic schemas (State, Router, Gate1, Gate2, Audit)
│       ├── utils.py                    # Safe JSON Parser với khả năng bóc tách linh hoạt
│       ├── router.py                   # [1] Phân loại ý định & Guardrails
│       ├── query_rewriter.py           # [2] Viết lại câu hỏi, sub-queries & từ khóa BM25
│       ├── retriever.py                # [3] Bộ điều phối tìm kiếm lai & Reranking
│       ├── gate1_grader.py             # [4] GATE 1: Thẩm định mức độ đầy đủ của ngữ cảnh
│       ├── generator.py                # [5] Sinh câu trả lời có trích dẫn bắt buộc
│       ├── gate2_verifier.py           # [6] GATE 2: Thẩm định đa tiêu chí (Faithfulness, v.v.)
│       ├── reviser.py                  # [7] Hiệu đính có trọng điểm & Safe Fallback
│       └── orchestrator.py             # Bộ điều phối máy trạng thái (Agent State Machine)
│
├── evaluation/                         # Module đánh giá hiệu năng chuẩn RAGBench
│   ├── __init__.py
│   ├── dataset_loader.py               # Nạp dữ liệu Parquet đa ngành (12 tập dữ liệu)
│   ├── metrics.py                      # Đo đạc Faithfulness, Relevance, F1, Citations
│   ├── evaluator.py                    # Khung đánh giá tự động đa tầng
│   ├── run_evaluation.py               # CLI runner thực thi benchmark & xuất báo cáo
│   └── results/                        # Báo cáo Markdown, JSON, CSV sau đánh giá
│
├── static/                             # Tài nguyên giao diện & cấu hình
│   ├── prompt.yaml                     # Toàn bộ Prompt mẫu cho 7 bước Agent
│   └── style.css                       # Giao diện ChatGPT Dark Theme hiện đại
│
├── tests/                              # Bộ kiểm thử tự động (Unit & Integration Tests)
│   ├── test_agent_pipeline.py          # Kiểm thử State Machine, Gate 1, Gate 2, Anti-bias
│   ├── test_config.py                  # Kiểm thử nạp biến môi trường & cấu hình Prompt
│   ├── test_database.py                # Kiểm thử thao tác cơ sở dữ liệu SQLite
│   ├── test_document_processor.py      # Kiểm thử trích xuất & Semantic Chunking
│   ├── test_evaluation.py              # Kiểm thử bộ nạp dữ liệu & tính toán metrics
│   └── test_ocr_processor.py           # Kiểm thử phát hiện PDF scan, retry OCR & hybrid merge
│
├── .env.example                        # Mẫu cấu hình biến môi trường
├── .gitignore                          # Cấu hình bỏ qua cache, virtualenv, dữ liệu nhạy cảm
├── app.py                              # Giao diện web Streamlit phong cách ChatGPT
├── config.py                           # Quản lý cấu hình toàn cục, OCR & tham số Agent
└── requirements.txt                    # Danh sách thư viện phụ thuộc
```

---

## Hướng Dẫn Cài Đặt (Installation)

### 1. Yêu cầu hệ thống
- **Python**: Phiên bản 3.10 trở lên.
- **NVIDIA API Key**: Đăng ký miễn phí tại [NVIDIA NIM / Build](https://build.nvidia.com/).

### 2. Clone dự án về máy
```bash
git clone https://github.com/BaoPhucxD14022006/chatbot_summarize_text.git
cd chatbot_summarize_text
```

### 3. Khởi tạo môi trường ảo (Virtualenv)
- **Trên Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **Trên Linux/macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 4. Cài đặt các thư viện cần thiết
```bash
pip install -r requirements.txt
```

### 5. Cấu hình biến môi trường (`.env`)
Tạo file `.env` tại thư mục gốc của dự án (có thể sao chép từ `.env.example`):
```env
NVIDIA_API_KEY=nvapi-your-nvidia-api-key-here
```

### 6. Chạy kiểm thử tự động (Unit Tests)
```bash
python -m unittest discover -s tests -p "test_*.py"
```
*(Tất cả 55 kiểm thử đều vượt qua 100%).*

### 7. Đánh giá chất lượng RAG với RAGBench (Benchmark Evaluation)
Hệ thống tích hợp sẵn module đánh giá tự động dựa trên bộ dữ liệu chuẩn công nghiệp **RAGBench** (Galileo) gồm 12 tập dữ liệu chuyên ngành (`covidqa`, `hotpotqa`, `finqa`, `emanual`, v.v.):

```bash
# 1. Kiểm tra cấu trúc dữ liệu không tốn API (Dry-run):
python evaluation/run_evaluation.py --dry-run --dataset covidqa

# 2. Đánh giá 5 mẫu thử nghiệm trên tập covidqa:
python evaluation/run_evaluation.py --dataset covidqa --split test --num_samples 5

# 3. Đánh giá trên tập hotpotqa hoặc finqa:
python evaluation/run_evaluation.py --dataset hotpotqa --num_samples 10
```

Báo cáo sau đánh giá được tự động lưu trong thư mục `evaluation/results/`:
- `*_report.md`: Báo cáo Markdown trực quan đối chiếu với baseline RAGAS & TruLens.
- `*_results.csv`: Bảng dữ liệu chi tiết từng mẫu cho phân tích Excel/pandas.
- `*_summary.json`: Dữ liệu JSON tổng hợp phục vụ tích hợp CI/CD.

---

## Hướng Dẫn Sử Dụng (Usage)

### Khởi chạy giao diện Web Streamlit
Bạn có thể khởi chạy ứng dụng bằng một trong hai cách:

```bash
streamlit run app.py
```
*Hoặc:*
```bash
python app.py
```
Hệ thống sẽ tự động mở giao diện tại `http://localhost:8501`.

### Các tính năng chính trên giao diện:
1. **+ Cuộc trò chuyện mới**: Tạo phiên trò chuyện mới, tự động đồng bộ vào SQLite.
2. **Kéo thả tài liệu & Tùy chọn PDF Scan OCR**:
   - Hỗ trợ định dạng `.pdf` (kể cả PDF dạng ảnh scan), `.docx`, `.txt`, `.md`.
   - **Tự động OCR cho PDF scan**: Tự động nhận diện các trang ảnh scan để OCR song song và giữ nguyên các trang text gốc.
   - **Ép OCR toàn bộ trang PDF**: Hữu ích cho tài liệu PDF bị lỗi font tiếng Việt hoặc có nhiều bảng biểu phức tạp.
3. **Nút Tóm tắt**: Tự động phân đoạn và tóm tắt đa tầng văn bản (Map-Reduce).
4. **Nút Nạp RAG**: Đánh chỉ mục văn bản (kèm metadata số trang và nguồn `native_text`/`nim_vision_ocr`) vào cơ sở dữ liệu vector Qdrant cục bộ.
5. **Bảng Cài Đặt Subagents & Gates (Chống Bias)**:
   - Cho phép chọn riêng mô hình AI cho từng bước: Router, Rewriter, Gate 1, Generator, Gate 2, Reviser.
   - Hiển thị trực quan trạng thái **Anti-Bias Active** khi Gate 2 dùng mô hình độc lập với Generator.
   - Tùy chỉnh số lần retry tối đa ở Gate 1 và số vòng hiệu đính ở Gate 2.
6. **Agent Reasoning Trace**: Theo dõi tiến trình suy luận, đánh giá bằng chứng và phản biện của từng Subagent theo thời gian thực.
7. **Trích dẫn minh bạch**: Hiển thị thẻ trích dẫn `[C1]`, `[C2]` kèm trích đoạn gốc từ tài liệu.

---

## Công Nghệ Sử Dụng (Tech Stack)

| Thành phần | Công nghệ / Thư viện | Mô tả |
| :--- | :--- | :--- |
| **Agentic Framework** | Multi-Agent State Machine | Kiến trúc CRAG + Self-RAG với 6 Subagents độc lập |
| **Vision OCR** | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Trích xuất văn bản & bảng biểu từ trang PDF scan sang Markdown |
| **LLM Router & Generator** | `nvidia/nemotron-3.5-bolt-e4b` | Phản hồi nhanh, tuân thủ định dạng JSON và trích dẫn chuẩn |
| **Gate 2 Critic (Anti-Bias)** | `poolside/laguna-xs-2.1` | Mô hình độc lập từ Poolside thẩm định Generator để triệt tiêu bias |
| **Gate 1 & Reviser** | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Mô hình reasoning 30B kiểm định bằng chứng & hiệu đính chuyên sâu |
| **Embeddings** | `nvidia/nemotron-3.5-embed-1b` | Mô hình nhúng 2048 chiều đang hoạt động trên NVIDIA NIM |
| **LLM Framework** | `LangChain`, `langchain-nvidia-ai-endpoints` | Xây dựng pipeline, Prompt template & Chains |
| **Semantic Splitter** | `SemanticChunker` (`langchain-experimental`) | Tách văn bản dựa trên khoảng cách ngữ nghĩa |
| **Document Parsers** | `PyMuPDF` (`pymupdf`), `Pillow`, `pypdf`, `python-docx` | Render trang PDF, xử lý ảnh OCR và đọc PDF/Word |
| **Vector Database** | `Qdrant` (`qdrant-client`, `langchain-qdrant`) | Cơ sở dữ liệu vector tốc độ cao lưu trữ cục bộ |
| **Lexical Search** | `rank-bm25` | Tìm kiếm từ khóa chính xác kết hợp Reciprocal Rank Fusion (RRF) |
| **Database** | `SQLite` | Lưu trữ bền vững lịch sử phiên chat |
| **Frontend/UI** | `Streamlit` | Giao diện web phong cách ChatGPT dark mode hiện đại |

---

## Lộ Trình Phát Triển (Roadmap)

- [x] Trích xuất dữ liệu đa định dạng (PDF, DOCX, TXT, MD).
- [x] Bổ sung tính năng Vision OCR cho tài liệu PDF scan và bảng biểu phức tạp (Hybrid Text + OCR).
- [x] Phân đoạn văn bản ngữ nghĩa Semantic Chunking với NVIDIA Embeddings (`nvidia/nemotron-3.5-embed-1b`).
- [x] Tóm tắt văn bản đa tầng Map-Reduce.
- [x] Lưu trữ Vector Database Qdrant và Lịch sử hội thoại SQLite.
- [x] Triển khai Agentic RAG Pipeline 7 bước hoàn chỉnh (Router, Rewriter, Hybrid Search, Gate 1, Generator, Gate 2, Reviser).
- [x] Cơ chế sửa truy vấn ở Gate 1 (Corrective Retrieval) và hiệu đính ở Gate 2 (Multi-Aspect Verification & Targeted Revision).
- [x] Kiến trúc Multi-Agent Subagents chuyên biệt với các mô hình NVIDIA NIM chống Self-Preference Bias.
- [x] Hoàn thiện giao diện Streamlit phong cách ChatGPT hỗ trợ chọn mô hình Subagent, tùy chọn OCR & theo dõi Agent Reasoning Trace thời gian thực.
- [ ] Chuẩn hóa Model Registry & LLM Factory với auto-retry và fallback.
- [ ] Kiểm soát đầu ra chặt chẽ (Structured Output Validation, Language Lock & Guardrails).
- [ ] Xuất kết quả tóm tắt và câu trả lời ra file Word (.docx) / PDF.

---

## Tác Giả (Author)

- **GitHub**: [@BaoPhucxD14022006](https://github.com/BaoPhucxD14022006)
- **Repository**: [chatbot_summarize_text](https://github.com/BaoPhucxD14022006/chatbot_summarize_text)
