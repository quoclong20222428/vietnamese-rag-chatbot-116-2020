# RAG-based Q&A System for Decree 116/2020/NĐ-CP

## Introduction

This project builds a legal Q&A system focused on **Decree 116/2020/NĐ-CP** on support policies for pedagogy students. The dataset includes the main decree, **Decree 60/2025/NĐ-CP** (amending document), and the **Education Law 2019** to supplement definitions and legal context. The Q&A set on Decree 116 is used as reference material, not a substitute for official legal sources.

Following the RAG (Retrieval-Augmented Generation) approach, the system receives a question, retrieves relevant legal passages, and generates a Vietnamese answer with source citations via an **LLM**.

---

## Overall Architecture — Complete Pipeline

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                         OFFLINE / BUILD PHASE                            │
│                                                                          │
│  Legal Markdown files (data/markdown/, data/raw/qa/)                     │
│          ↓                                                               │
│  scripts/legal_chunker.py  →  data/processed/legal_chunks.jsonl          │
│          ↓                                                               │
│  scripts/validate_legal_chunks.py  →  validate JSONL (618 chunks)        │
│          ↓                                                               │
│  scripts/import_legal_data.py  →  PostgreSQL (documents, legal_chunks)   │
│          ↓                                                               │
│  scripts/index_embeddings.py  →  configured embeddings + HNSW indexes    │
└──────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────┐
│                         ONLINE / QUERY PHASE                             │
│                                                                          │
│  User question in Vietnamese                                             │
│          ↓                                                               │
│  RAGPipeline.run() — scripts/rag_pipeline.py                             │
│          ↓                                                               │
│  HybridRetriever (HNSW + BM25 + RRF)  →  up to 40 candidates per source  │
│          ↓                                                               │
│  CrossEncoderReranker (bge-reranker-v2-m3)  →  up to 10 chunks           │
│          ↓                                                               │
│  format_evidence_blocks()  →  numbered evidence [1]…[n] + metadata       │
│          ↓                                                               │
│  build_user_prompt()  →  LEGAL SOURCES + QUESTION                        │
│          ↓                                                               │
│  LLMClient.generate()  →  Vietnamese answer                              │
│          ↓                                                               │
│  RAGResponse(answer, sources, retrieval_method, retrieved_count)         │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Core Technologies

| Component | Technology |
|---|---|
| Database | PostgreSQL + pgvector |
| Embedding models | Five supported 1024-dimensional models; `BAAI/bge-m3` is the RAG pipeline default |
| Vector index | HNSW (`vector_cosine_ops`, m=16, ef_construction=64) |
| Keyword search | BM25 (`pg_trgm` + PostgreSQL full-text) |
| Fusion & Reranking | Hybrid RRF + Cross-Encoder `BAAI/bge-reranker-v2-m3` |
| Generation model | LLM (configured via `.env`) |
| Language | Python |
| DB connection | `psycopg` / `psycopg2` |

---

## Running the System

### Step 0 — Activate the environment (optional)

Example using Conda:

```powershell
conda activate chatbot
```

### Steps 1–4: Build Phase (Offline)

**1. Chunk legal data:**

```powershell
python scripts/legal_chunker.py
```

**2. Validate JSONL:**

```powershell
python scripts/validate_legal_chunks.py
```

**3. Import into PostgreSQL:**

```powershell
python scripts/import_legal_data.py
```

> Requires PostgreSQL to be running and `DATABASE_URL` configured in `.env`.

**4. Generate embeddings & build HNSW index:**

```powershell
python scripts/index_embeddings.py --model bge-m3
```

### Step 5: Evaluate Retrieval (optional)

```powershell
# Run the latest Hybrid RRF + Cross-Encoder benchmark configuration for all models
$models = @("bge-m3", "vietlegal-harrier", "vietlegal-e5", "jina-v3", "vnlegal-lal")
foreach ($model in $models) {
    python scripts/run_retrieval.py --method hybrid --embedding-model $model --candidate-k 40 --top-k 20 --rrf-k 60 --ef-search 80 --rerank --rerank-model BAAI/bge-reranker-v2-m3 --rerank-top-k 10
}
```

Results are written to `logs/`.

### Step 6: Run the End-to-End RAG Pipeline

Using a Python script:

```python
from scripts.rag_pipeline import build_pipeline, run_query

# Initialize the pipeline (loads the embedding model and BM25 corpus)
pipeline = build_pipeline()

# Query
response = run_query(pipeline, "How much support do pedagogy students receive?")

print(response.answer)
```

Or directly from the command line:

```powershell
python -c "
from scripts.rag_pipeline import build_pipeline, run_query
p = build_pipeline()
r = run_query(p, 'How much support do pedagogy students receive?')
print(r.answer)
"
```

> Requires LLM API key and model to be configured in `.env` (see `.env.example`).

---

## Default Pipeline Configuration (`scripts/config.py`)

| Parameter | Value | Description |
|---|---:|---|
| `EMBEDDING_MODEL` | `jina-v3` (evaluation CLI) | Evaluation default in `scripts/config.py`; the RAG pipeline defaults to `BAAI/bge-m3` |
| `CANDIDATE_K` | 40 | Candidates per retriever (HNSW, BM25) before RRF |
| `TOP_K` | 20 | Results after RRF, before reranking |
| `RRF_K` | 60 | RRF constant |
| `EF_SEARCH` | 80 | HNSW ef_search |
| `RERANK` | True | Enable Cross-Encoder reranking by default |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-Encoder model |
| `RERANK_TOP_K` | 10 | Maximum chunks passed to the Generation layer after reranking |

---

## Retrieval Method — Metadata-aware Embedding

Each legal passage is represented with a structural prefix before being fed into BGE-M3:

```text
[Document] <document_title>
[Chapter]  <chapter>
[Article]  <article>
[Clause]   <clause>
[Point]    <point>
[Content]  <original content>
```

Questions are embedded verbatim, without transformation. Details: [Retrieval Development History](docs/retrieval-development-history.md).

---

## Retrieval Evaluation Results — EvalQueryV2

### Latest Hybrid RRF + Cross-Encoder Rerank Benchmark

| Benchmark setting | Value |
|---|---|
| Evaluation dataset | `EvalQueryV2` |
| Total queries | 110 (103 answerable; 7 OOS/invalid) |
| Corpus size | 618 chunks |
| Embedding coverage | 618/618 (100%) |
| Embedding dimension | 1024 |
| HNSW `candidate_k` | 40 candidates per source before fusion/reranking |
| BM25 `candidate_k` | 40 candidates per source before fusion/reranking |
| RRF `k` | 60 |
| HNSW `ef_search` | 80 |
| Reranker | `BAAI/bge-reranker-v2-m3` |
| Final retrieved results | Up to 10 chunks (`rerank_top_k=10`) |
| Evaluation cutoffs | @3, @5, @10, @20 |
| Binary relevance threshold | `grade >= 2` |
| nDCG relevance grades | 1–3 |

`candidate_k=40` is the candidate count from each source, not the final result
count. The reranked list contains at most 10 chunks; therefore Hybrid @20 uses
that shorter list (Hit@20 and Recall@20 equal @10, while Precision@20 retains a
fixed denominator of 20). The evaluation includes all five supported models:
`BAAI/bge-m3` (`bge-m3`), `mainguyen9/vietlegal-harrier-0.6b`
(`vietlegal-harrier`), `mainguyen9/vietlegal-e5` (`vietlegal-e5`),
`jinaai/jina-embeddings-v3-hf` (`jina-v3`), and
`darklethelong/vnlegal-lal` (`vnlegal-lal`).

#### Hit@K

| Model | @3 | @5 | @10 | @20 |
|---|---:|---:|---:|---:|
| `bge-m3` | **0.8252** | 0.8544 | 0.9223 | 0.9223 |
| `vietlegal-harrier` | **0.8252** | **0.8641** | 0.9223 | 0.9223 |
| `vietlegal-e5` | 0.8155 | 0.8447 | 0.9126 | 0.9126 |
| `jina-v3` | 0.8155 | 0.8544 | **0.9320** | **0.9320** |
| `vnlegal-lal` | **0.8252** | 0.8544 | 0.9223 | 0.9223 |

#### Recall@K

| Model | @3 | @5 | @10 | @20 |
|---|---:|---:|---:|---:|
| `bge-m3` | 0.4515 | 0.5193 | 0.6285 | 0.6285 |
| `vietlegal-harrier` | 0.4515 | 0.5184 | 0.6274 | 0.6274 |
| `vietlegal-e5` | 0.4496 | 0.5177 | 0.6153 | 0.6153 |
| `jina-v3` | 0.4467 | 0.5132 | 0.6257 | 0.6257 |
| `vnlegal-lal` | **0.4523** | **0.5202** | **0.6293** | **0.6293** |

#### Precision@K

| Model | @3 | @5 | @10 | @20 |
|---|---:|---:|---:|---:|
| `bge-m3` | **0.4531** | 0.3282 | **0.2068** | **0.1034** |
| `vietlegal-harrier` | **0.4531** | 0.3262 | 0.2058 | 0.1029 |
| `vietlegal-e5` | 0.4498 | 0.3243 | 0.2010 | 0.1005 |
| `jina-v3` | 0.4466 | 0.3262 | 0.2039 | 0.1019 |
| `vnlegal-lal` | **0.4531** | **0.3301** | 0.2039 | 0.1019 |

#### MRR and nDCG@K

| Model | MRR | nDCG@3 | nDCG@5 | nDCG@10 | nDCG@20 |
|---|---:|---:|---:|---:|---:|
| `bge-m3` | **0.7635** | 0.5429 | 0.5468 | 0.5749 | **0.5730** |
| `vietlegal-harrier` | 0.7626 | 0.5432 | 0.5454 | **0.5750** | **0.5730** |
| `vietlegal-e5` | 0.7482 | 0.5399 | 0.5431 | 0.5686 | 0.5667 |
| `jina-v3` | 0.7580 | 0.5394 | 0.5439 | 0.5719 | 0.5700 |
| `vnlegal-lal` | 0.7568 | **0.5442** | **0.5478** | 0.5736 | 0.5719 |

**Bold = Best value in each metric column (ties included).**

**Observations**

- The Hybrid design combines lexical matching through BM25 with semantic
  retrieval through HNSW, then uses Cross-Encoder reranking to prioritize
  relevant legal passages. This suits questions where both exact legal terms
  and broader context can matter.
- **Coverage:** `jina-v3` tends to find relevant material within broader result
  lists, while `vnlegal-lal` is stronger at recovering relevant material across
  the tested cutoffs.
- **Precision and ranking:** `bge-m3` is strong at bringing useful results
  forward; `vietlegal-harrier` is particularly effective at ordering results
  by graded relevance. `vnlegal-lal` also performs well near the top of the
  list.
- `vietlegal-e5` is comparatively consistent, though it does not lead the
  main aggregate metrics. No model leads every aspect. `bge-m3` remains the
  RAG pipeline default as a configuration choice, not because it wins every
  benchmark dimension.

Full methodology and results: [Retrieval Evaluation](docs/retrieval-evaluation.md).

**Reproduction command (all five models):**
```powershell
$models = @("bge-m3", "vietlegal-harrier", "vietlegal-e5", "jina-v3", "vnlegal-lal")
foreach ($model in $models) {
    python scripts/run_retrieval.py --method hybrid --embedding-model $model --candidate-k 40 --top-k 20 --rrf-k 60 --ef-search 80 --rerank --rerank-model BAAI/bge-reranker-v2-m3 --rerank-top-k 10
}
```

---

## Generation Layer — Grounded Answers with LLM

`scripts/rag_pipeline.py` orchestrates the full pipeline from question to answer:

1. **Validate** the input question.
2. **Retrieve** relevant chunks via HybridRetriever (HNSW + BM25 + RRF).
3. **Rerank** with Cross-Encoder `bge-reranker-v2-m3` → top-10 chunks.
4. **Format** chunks into numbered evidence blocks `[S1]…[Sn]` with legal metadata.
5. **Build prompt** combining `LEGAL SOURCES` + question.
6. **Generate** a Vietnamese answer with inline citations `[1], [2]…` via LLM client (default `GeminiClient`).
7. **Return** `RAGResponse(answer, sources, retrieval_method, retrieved_count)`.

### Required Environment Variables

| Variable | Description |
|---|---|
| `LLM_API_KEY` | API key of the LLM provider (e.g. Gemini, OpenRouter…) |
| `LLM_MODEL` | LLM model name (e.g. `gemini-2.0-flash`) |
| `DATABASE_URL` | PostgreSQL connection URL |
| `EMBEDDING_MODEL` | Embedding model alias (default `bge-m3`) |

> Exact variable names depend on the LLM client in use. See `.env.example` for details.

### Citations and Grounding

- Each chunk is labeled `[1]`, `[2]`… in the prompt. The LLM is instructed to cite using these exact labels and append a **References** section at the end.
- Legal metadata (article, clause, point, document name) is displayed in the header of each evidence block.
- The system **does not infer** clauses when metadata is missing — a deliberate design choice to prevent hallucination.

Details: [Generation Layer](docs/generation.md).

---

## Directory Structure

```text
init.sql                     ← PostgreSQL schema (source of truth)
.env.example                 ← environment variable configuration template
requirements.txt
README.md
README.vi.md
docs/                        ← detailed documentation
scripts/
├── config.py                ← centralized pipeline configuration
├── environment.py           ← load environment variables (.env)
├── database.py              ← PostgreSQL connection
├── retrieval_types.py       ← shared RetrievalResult contract
├── rag_pipeline.py          ← end-to-end RAG pipeline (Retrieval → Generation)
├── data_pipeline/           ← chunking, validation
├── embeddings/              ← embedding backend, model registry
├── evaluation/              ← dataset, matching, metrics, runner, reporting
├── generator/
│   ├── gemini.py            ← Gemini API wrapper
│   └── openrouter.py        ← OpenRouter API wrapper (fallback)
├── indexing/                ← embedding_index, import_data
├── retrievers/              ← bm25, hnsw, hybrid, reranker
├── legal_chunker.py         ← chunking CLI wrapper
├── import_legal_data.py     ← import_data CLI wrapper
├── validate_legal_chunks.py ← validation CLI wrapper
├── index_embeddings.py      ← indexing CLI wrapper
├── run_retrieval.py         ← shared retrieval evaluation entrypoint
├── run_bm25.py              ← BM25 search entrypoint
└── test_retrieval.py        ← HNSW, BM25, Hybrid evaluation CLI (EvalQueryV2)
tests/
├── test_embedding.py        ← embedding unit tests
├── test_retrieval.py        ← HNSW retrieval unit tests
├── test_eval_dataset.py     ← evaluation dataset tests
├── test_retrieval_runner.py ← shared evaluation runner tests
├── test_hybrid_retriever.py ← RRF, Hybrid, evaluation integration tests
└── test_generation.py       ← generation unit tests (Gemini mock)
logs/
└── <run-folder>/            ← retrieval reports grouped by run
data/
├── markdown/                ← original legal documents (.md)
├── raw/qa/                  ← reference Q&A set
└── processed/
    └── legal_chunks.jsonl   ← 618 processed chunks
```

---

## Detailed Documentation

| Document | Contents |
|---|---|
| [Setup & Configuration](docs/setup.md) | Environment requirements, Conda, pip, `.env` variables |
| [Data Preparation](docs/data-preparation.md) | Legal sources, chunking pipeline, JSONL |
| [Database & Import](docs/database-and-import.md) | `init.sql` schema, import, DB verification |
| [Embedding & Indexing](docs/embedding-and-indexing.md) | BGE-M3, HNSW, configuration, indexing results |
| [Embedding Model Switching](docs/embedding-model-switching.md) | Guide to switching between embedding models |
| [Retrieval](docs/retrieval.md) | Architecture, modules, usage, unit tests |
| [BM25 Retrieval](docs/retrieval-bm25.md) | BM25 details, configuration, comparison with HNSW |
| [Hybrid Search](docs/retrieval-hybrid.md) | HNSW + BM25, RRF, configuration and diagnostics |
| [Retrieval Development History](docs/retrieval-development-history.md) | Text-only → metadata-aware → hybrid |
| [Retrieval Evaluation](docs/retrieval-evaluation.md) | Methodology, metrics, 5-model benchmark, in-depth analysis |
| [Generation Layer](docs/generation.md) | Gemini wrapper, RAG pipeline, grounding, citations |
