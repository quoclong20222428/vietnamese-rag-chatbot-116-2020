# Hệ thống hỏi đáp Nghị định 116/2020/NĐ-CP dựa trên RAG

## Giới thiệu

Đây là dự án xây dựng hệ thống hỏi đáp pháp luật tập trung vào **Nghị định 116/2020/NĐ-CP** về chính sách hỗ trợ sinh viên sư phạm. Dữ liệu gồm nghị định chính, **Nghị định 60/2025/NĐ-CP** (văn bản sửa đổi), và **Luật Giáo dục 2019** để bổ sung định nghĩa và ngữ cảnh pháp lý. Bộ câu hỏi–trả lời về Nghị định 116 được dùng làm tài liệu tham khảo, không thay thế nguồn pháp lý chính thức.

Theo định hướng RAG (Retrieval-Augmented Generation), hệ thống nhận câu hỏi, truy xuất các đoạn pháp lý liên quan, rồi sinh câu trả lời bằng tiếng Việt có trích dẫn nguồn từ **mô hình LLM**.

---

## Kiến trúc tổng quát — Quy trình hoàn chỉnh

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                    GIAI ĐOẠN CHUẨN BỊ DỮ LIỆU (OFFLINE)                 │
│                                                                          │
│  Tệp Markdown pháp lý (data/markdown/, data/raw/qa/)                     │
│          ↓                                                               │
│  scripts/legal_chunker.py  →  data/processed/legal_chunks.jsonl          │
│          ↓                                                               │
│  scripts/validate_legal_chunks.py  →  kiểm tra JSONL (618 chunks)        │
│          ↓                                                               │
│  scripts/import_legal_data.py  →  PostgreSQL (documents, legal_chunks)   │
│          ↓                                                               │
│  scripts/index_embeddings.py  →  embeddings đã cấu hình + HNSW indexes  │
└──────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────┐
│                         GIAI ĐOẠN TRUY VẤN (ONLINE)                      │
│                                                                          │
│  Câu hỏi tiếng Việt của người dùng                                       │
│          ↓                                                               │
│  RAGPipeline.run() — scripts/rag_pipeline.py                             │
│          ↓                                                               │
│  HybridRetriever (HNSW + BM25 + RRF)  →  tối đa 40 ứng viên mỗi nguồn    │
│          ↓                                                               │
│  CrossEncoderReranker (bge-reranker-v2-m3)  →  tối đa 10 chunks          │
│          ↓                                                               │
│  format_evidence_blocks()  →  khối chứng cứ [1]…[n] + metadata          │
│          ↓                                                               │
│  build_user_prompt()  →  NGUỒN PHÁP LÝ + CÂU HỎI                        │
│          ↓                                                               │
│  LLMClient.generate()  →  câu trả lời tiếng Việt                         │
│          ↓                                                               │
│  RAGResponse(answer, sources, retrieval_method, retrieved_count)         │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Công nghệ chính

| Thành phần | Công nghệ |
|---|---|
| Cơ sở dữ liệu | PostgreSQL + pgvector |
| Mô hình embedding | 5 mô hình 1024 chiều; `BAAI/bge-m3` là mặc định của RAG pipeline |
| Chỉ mục vector | HNSW (`vector_cosine_ops`, m=16, ef_construction=64) |
| Tìm kiếm từ khóa | BM25 (`pg_trgm` + PostgreSQL full-text) |
| Hợp nhất và xếp hạng lại | Hybrid RRF + Cross-Encoder `BAAI/bge-reranker-v2-m3` |
| Mô hình sinh | LLM (cấu hình qua `.env`) |
| Ngôn ngữ | Python |
| Kết nối DB | `psycopg` / `psycopg2` |

---

## Quy trình chạy

### Bước 0 — Kích hoạt môi trường (tùy chọn)

Ví dụ nếu dùng Conda:

```powershell
conda activate chatbot
```

### Bước 1–4: Chuẩn bị dữ liệu (offline)

**1. Chunking dữ liệu pháp lý:**

```powershell
python scripts/legal_chunker.py
```

**2. Kiểm tra JSONL:**

```powershell
python scripts/validate_legal_chunks.py
```

**3. Import vào PostgreSQL:**

```powershell
python scripts/import_legal_data.py
```

> Cần PostgreSQL đang chạy và `DATABASE_URL` đã cấu hình trong `.env`.

**4. Sinh embeddings & tạo chỉ mục HNSW:**

```powershell
python scripts/index_embeddings.py --model bge-m3
```

### Bước 5: Đánh giá Retrieval (tùy chọn)

```powershell
# Chạy cấu hình benchmark Hybrid RRF + Cross-Encoder cho cả 5 mô hình
$models = @("bge-m3", "vietlegal-harrier", "vietlegal-e5", "jina-v3", "vnlegal-lal")
foreach ($model in $models) {
    python scripts/run_retrieval.py --method hybrid --embedding-model $model --candidate-k 40 --top-k 20 --rrf-k 60 --ef-search 80 --rerank --rerank-model BAAI/bge-reranker-v2-m3 --rerank-top-k 10
}
```

Kết quả ghi vào `logs/`.

### Bước 6: Chạy RAG pipeline đầu cuối

Bằng file python:

```python
from scripts.rag_pipeline import build_pipeline, run_query

# Khởi tạo pipeline (tải model embedding và kho ngữ liệu BM25)
pipeline = build_pipeline()

# Truy vấn
response = run_query(pipeline, "Sinh viên sư phạm được hỗ trợ bao nhiêu?")

print(response.answer)
```

Hoặc trực tiếp bằng lệnh:

```powershell
python -c "
from scripts.rag_pipeline import build_pipeline, run_query
p = build_pipeline()
r = run_query(p, 'Sinh viên sư phạm được hỗ trợ bao nhiêu?')
print(r.answer)
"
```

> Cần cấu hình khóa API và model LLM trong `.env` (xem `.env.example`).

---

## Cấu hình mặc định pipeline (`scripts/config.py`)

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `EMBEDDING_MODEL` | `jina-v3` (CLI đánh giá) | Mặc định của CLI đánh giá trong `scripts/config.py`; RAG pipeline mặc định dùng `BAAI/bge-m3` |
| `CANDIDATE_K` | 40 | Số ứng viên mỗi retriever (HNSW, BM25) trước RRF |
| `TOP_K` | 20 | Kết quả sau RRF, trước reranking |
| `RRF_K` | 60 | Hằng số RRF |
| `EF_SEARCH` | 80 | HNSW ef_search |
| `RERANK` | True | Bật Cross-Encoder reranking mặc định |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-Encoder model |
| `RERANK_TOP_K` | 10 | Số chunks tối đa chuyển sang tầng Generation sau reranking |

---

## Phương pháp truy xuất — Embedding có gắn metadata

Mỗi đoạn pháp lý được biểu diễn kèm tiền tố cấu trúc trước khi đưa vào BGE-M3:

```text
[Document] <document_title>
[Chapter]  <chapter>
[Article]  <article>
[Clause]   <clause>
[Point]    <point>
[Content]  <nội dung gốc>
```

Câu hỏi được nhúng nguyên văn, không biến đổi. Chi tiết: [Lịch sử phát triển Retrieval](docs/retrieval-development-history.md).

---

## Kết quả đánh giá Retrieval — EvalQueryV2

### Benchmark Hybrid RRF + Cross-Encoder Rerank mới nhất (2026-12-22–23)

| Thông số benchmark | Giá trị |
|---|---|
| Dataset đánh giá | `EvalQueryV2` |
| Tổng số query | 110 (103 answerable; 7 OOS/invalid) |
| Kích thước corpus | 618 chunks |
| Độ phủ embedding | 618/618 (100%) |
| Số chiều embedding | 1024 |
| HNSW `candidate_k` | 40 ứng viên mỗi nguồn trước fusion/reranking |
| BM25 `candidate_k` | 40 ứng viên mỗi nguồn trước fusion/reranking |
| RRF `k` | 60 |
| HNSW `ef_search` | 80 |
| Reranker | `BAAI/bge-reranker-v2-m3` |
| Kết quả cuối cùng | Tối đa 10 chunks (`rerank_top_k=10`) |
| Cutoff đánh giá | @3, @5, @10, @20 |
| Ngưỡng relevance nhị phân | `grade >= 2` |
| Grade relevance cho nDCG | 1–3 |

`candidate_k=40` là số ứng viên lấy từ mỗi nguồn, không phải số kết quả cuối.
Danh sách sau reranking có tối đa 10 chunks; vì vậy Hybrid @20 được tính trên
danh sách ngắn hơn này (Hit@20 và Recall@20 bằng @10, còn Precision@20 vẫn dùng
mẫu số cố định là 20). Benchmark gồm cả 5 mô hình được hỗ trợ:
`BAAI/bge-m3` (`bge-m3`), `mainguyen9/vietlegal-harrier-0.6b`
(`vietlegal-harrier`), `mainguyen9/vietlegal-e5` (`vietlegal-e5`),
`jinaai/jina-embeddings-v3-hf` (`jina-v3`) và
`darklethelong/vnlegal-lal` (`vnlegal-lal`).

#### Hit@K

| Mô hình | @3 | @5 | @10 | @20 |
|---|---:|---:|---:|---:|
| `bge-m3` | **0.8252** | 0.8544 | 0.9223 | 0.9223 |
| `vietlegal-harrier` | **0.8252** | **0.8641** | 0.9223 | 0.9223 |
| `vietlegal-e5` | 0.8155 | 0.8447 | 0.9126 | 0.9126 |
| `jina-v3` | 0.8155 | 0.8544 | **0.9320** | **0.9320** |
| `vnlegal-lal` | **0.8252** | 0.8544 | 0.9223 | 0.9223 |

#### Recall@K

| Mô hình | @3 | @5 | @10 | @20 |
|---|---:|---:|---:|---:|
| `bge-m3` | 0.4515 | 0.5193 | 0.6285 | 0.6285 |
| `vietlegal-harrier` | 0.4515 | 0.5184 | 0.6274 | 0.6274 |
| `vietlegal-e5` | 0.4496 | 0.5177 | 0.6153 | 0.6153 |
| `jina-v3` | 0.4467 | 0.5132 | 0.6257 | 0.6257 |
| `vnlegal-lal` | **0.4523** | **0.5202** | **0.6293** | **0.6293** |

#### Precision@K

| Mô hình | @3 | @5 | @10 | @20 |
|---|---:|---:|---:|---:|
| `bge-m3` | **0.4531** | 0.3282 | **0.2068** | **0.1034** |
| `vietlegal-harrier` | **0.4531** | 0.3262 | 0.2058 | 0.1029 |
| `vietlegal-e5` | 0.4498 | 0.3243 | 0.2010 | 0.1005 |
| `jina-v3` | 0.4466 | 0.3262 | 0.2039 | 0.1019 |
| `vnlegal-lal` | **0.4531** | **0.3301** | 0.2039 | 0.1019 |

#### MRR và nDCG@K

| Mô hình | MRR | nDCG@3 | nDCG@5 | nDCG@10 | nDCG@20 |
|---|---:|---:|---:|---:|---:|
| `bge-m3` | **0.7635** | 0.5429 | 0.5468 | 0.5749 | **0.5730** |
| `vietlegal-harrier` | 0.7626 | 0.5432 | 0.5454 | **0.5750** | **0.5730** |
| `vietlegal-e5` | 0.7482 | 0.5399 | 0.5431 | 0.5686 | 0.5667 |
| `jina-v3` | 0.7580 | 0.5394 | 0.5439 | 0.5719 | 0.5700 |
| `vnlegal-lal` | 0.7568 | **0.5442** | **0.5478** | 0.5736 | 0.5719 |

**In đậm = giá trị tốt nhất trong từng cột metric (bao gồm các giá trị đồng hạng).**

**Nhận xét**

- Kiến trúc Hybrid kết hợp đối sánh từ khóa qua BM25 với truy xuất ngữ nghĩa
  qua HNSW, sau đó dùng Cross-Encoder để ưu tiên các đoạn pháp lý liên quan.
  Cách kết hợp này phù hợp với câu hỏi cần đối chiếu cả thuật ngữ pháp lý cụ
  thể lẫn ngữ cảnh rộng hơn.
- **Độ bao phủ:** `jina-v3` có xu hướng tìm được nội dung liên quan trong danh
  sách rộng hơn, còn `vnlegal-lal` nổi bật ở khả năng tìm lại nội dung liên
  quan trên các cutoff được đánh giá.
- **Độ chính xác và xếp hạng:** `bge-m3` có thế mạnh đưa kết quả hữu ích lên
  đầu danh sách; `vietlegal-harrier` thể hiện tốt ở việc sắp xếp theo mức độ
  liên quan. `vnlegal-lal` cũng có ưu thế ở nhóm kết quả đầu.
- `vietlegal-e5` cho kết quả tương đối ổn định nhưng không dẫn đầu các metric
  tổng hợp chính. Không mô hình nào tốt nhất ở mọi khía cạnh. `bge-m3` vẫn là
  mặc định của RAG pipeline theo cấu hình, không phải vì dẫn đầu mọi mặt.

Phương pháp và kết quả đầy đủ: [Đánh giá Retrieval](docs/retrieval-evaluation.md).

**Lệnh tái lập (cả 5 mô hình):**
```powershell
$models = @("bge-m3", "vietlegal-harrier", "vietlegal-e5", "jina-v3", "vnlegal-lal")
foreach ($model in $models) {
    python scripts/run_retrieval.py --method hybrid --embedding-model $model --candidate-k 40 --top-k 20 --rrf-k 60 --ef-search 80 --rerank --rerank-model BAAI/bge-reranker-v2-m3 --rerank-top-k 10
}
```

---

## Tầng sinh câu trả lời có căn cứ — LLM

`scripts/rag_pipeline.py` điều phối toàn bộ pipeline từ câu hỏi đến câu trả lời:

1. **Xác thực** câu hỏi đầu vào.
2. **Truy xuất** chunks liên quan qua `HybridRetriever` (HNSW + BM25 + RRF).
3. **Xếp hạng lại** bằng Cross-Encoder `bge-reranker-v2-m3` → tối đa 10 chunks.
4. **Định dạng** chunks thành các khối chứng cứ `[S1]…[Sn]` kèm metadata pháp lý.
5. **Tạo prompt** kết hợp `NGUỒN PHÁP LÝ` và câu hỏi.
6. **Sinh câu trả lời** tiếng Việt kèm trích dẫn `[1], [2]…` qua LLM client (mặc định `GeminiClient`).
7. **Trả về** `RAGResponse(answer, sources, retrieval_method, retrieved_count)`.

### Biến môi trường cần thiết

| Biến | Mô tả |
|---|---|
| `LLM_API_KEY` | Khóa API của nhà cung cấp LLM (ví dụ Gemini, OpenRouter…) |
| `LLM_MODEL` | Tên model LLM (ví dụ `gemini-2.0-flash`) |
| `DATABASE_URL` | URL kết nối PostgreSQL |
| `EMBEDDING_MODEL` | Alias mô hình nhúng (mặc định `bge-m3`) |

> Tên biến cụ thể phụ thuộc vào LLM client được sử dụng. Xem `.env.example` để biết chi tiết.

### Trích dẫn và căn cứ pháp lý

- Mỗi chunk được đánh nhãn `[1]`, `[2]`… trong prompt. LLM được yêu cầu trích dẫn theo đúng nhãn và ghi **Nguồn tham khảo** ở cuối.
- Metadata pháp lý (điều, khoản, điểm, tên văn bản) hiển thị trong header mỗi evidence block.
- Hệ thống **không tự suy diễn** điều khoản khi metadata thiếu — thiết kế cố ý tránh hallucination.

Chi tiết: [Generation Layer](docs/generation.md).

---

## Cấu trúc thư mục

```text
init.sql                     ← schema PostgreSQL (nguồn dữ liệu chuẩn)
.env.example                 ← mẫu cấu hình biến môi trường
requirements.txt
README.md
README.vi.md
docs/                        ← tài liệu chi tiết
scripts/
├── config.py                ← cấu hình pipeline tập trung
├── environment.py           ← load biến môi trường (.env)
├── database.py              ← kết nối PostgreSQL
├── retrieval_types.py       ← kiểu dữ liệu RetrievalResult dùng chung
├── rag_pipeline.py          ← pipeline RAG đầu cuối (Retrieval → Generation)
├── data_pipeline/           ← chia đoạn và kiểm tra dữ liệu
├── embeddings/              ← backend embedding và model registry
├── evaluation/              ← dataset, đối sánh, metrics, runner, báo cáo
├── generator/
│   ├── gemini.py            ← tích hợp Gemini API
│   └── openrouter.py        ← tích hợp OpenRouter API (dự phòng)
├── indexing/                ← embedding_index, import_data
├── retrievers/              ← bm25, hnsw, hybrid, reranker
├── legal_chunker.py         ← lệnh CLI chia đoạn dữ liệu
├── import_legal_data.py     ← lệnh CLI nhập dữ liệu
├── validate_legal_chunks.py ← lệnh CLI kiểm tra dữ liệu
├── index_embeddings.py      ← lệnh CLI tạo embedding và chỉ mục
├── run_retrieval.py        ← điểm chạy đánh giá Retrieval dùng chung
├── run_bm25.py             ← lệnh tìm kiếm BM25
└── test_retrieval.py       ← CLI đánh giá HNSW, BM25, Hybrid (EvalQueryV2)
tests/
├── test_embedding.py        ← kiểm thử đơn vị embedding
├── test_retrieval.py        ← kiểm thử đơn vị HNSW retrieval
├── test_eval_dataset.py     ← kiểm thử dataset đánh giá
├── test_retrieval_runner.py ← kiểm thử evaluation runner dùng chung
├── test_hybrid_retriever.py ← kiểm thử RRF, Hybrid và tích hợp đánh giá
└── test_generation.py       ← kiểm thử tầng Generation (Gemini mock)
logs/
└── <thư_mục_lần_chạy>/      ← báo cáo Retrieval được nhóm theo lần chạy
data/
├── markdown/                ← tài liệu pháp lý gốc (.md)
├── raw/qa/                  ← bộ câu hỏi–trả lời tham khảo
└── processed/
    └── legal_chunks.jsonl   ← 618 chunks đã xử lý
```

---

## Tài liệu chi tiết

| Tài liệu | Nội dung |
|---|---|
| [Cài đặt & Cấu hình](docs/setup.md) | Yêu cầu môi trường, Conda, pip, biến `.env` |
| [Chuẩn bị dữ liệu](docs/data-preparation.md) | Nguồn pháp lý, pipeline chunking, JSONL |
| [Cơ sở dữ liệu & Import](docs/database-and-import.md) | Schema `init.sql`, import, xác minh DB |
| [Embedding & Indexing](docs/embedding-and-indexing.md) | BGE-M3, HNSW, cấu hình, kết quả indexing |
| [Chuyển đổi mô hình Embedding](docs/embedding-model-switching.md) | Hướng dẫn chuyển đổi giữa các mô hình embedding |
| [Retrieval](docs/retrieval.md) | Kiến trúc, module, cách dùng, unit test |
| [BM25 Retrieval](docs/retrieval-bm25.md) | Chi tiết BM25, cấu hình, so sánh với HNSW |
| [Hybrid Search](docs/retrieval-hybrid.md) | HNSW + BM25, RRF, cấu hình và diagnostics |
| [Lịch sử phát triển Retrieval](docs/retrieval-development-history.md) | Text-only → metadata-aware → hybrid |
| [Đánh giá Retrieval](docs/retrieval-evaluation.md) | Phương pháp luận, chỉ số, benchmark 5 mô hình, phân tích chuyên sâu |
| [Generation Layer](docs/generation.md) | Gemini wrapper, RAG pipeline, grounding, trích dẫn |
