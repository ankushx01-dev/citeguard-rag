# CiteGuard

[![CI](https://github.com/ankushx01-dev/citeguard-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ankushx01-dev/citeguard-rag/actions/workflows/ci.yml)

CiteGuard is a local, citation-focused PDF question-answering application. It
combines semantic and exact-keyword retrieval, reranks the results, and answers
from your documents with page citations. The language model runs locally with
Ollama.

## Architecture

```mermaid
flowchart LR
    PDF[PDF document] --> INGEST[PDF ingestion<br/>pypdf extraction and chunking]
    INGEST --> STORE[(ChromaDB<br/>Nomic embeddings)]
    INGEST --> BM25[BM25 keyword index]
    STORE --> MERGE[Hybrid search<br/>Reciprocal Rank Fusion]
    BM25 --> MERGE
    MERGE -->|Up to 15 candidate chunks| RERANK[Cross-Encoder reranker<br/>MS-MARCO-MiniLM]
    RERANK --> GATE{Hard refusal guardrail<br/>raw score threshold}
    GATE -->|Below threshold| REFUSE[Return refusal<br/>skip answer model]
    GATE -->|Pass: top 5 evidence chunks| LLM[Local Ollama<br/>Llama 3.2:3b]
    PROMPT[prompts.yaml<br/>versioned model, prompt, and thresholds] -. configures .-> GATE
    PROMPT -. configures .-> LLM
    LLM --> ANSWER[Answer with page citations]
```

### How retrieval works

ChromaDB finds chunks with meaning similar to the question, while BM25 finds
chunks that share important words. Reciprocal Rank Fusion combines both ranked
lists into up to 15 candidates. The Cross-Encoder reads the question and each
candidate together, then keeps the highest-scoring chunks that pass the
configured threshold. If no chunk passes, CiteGuard refuses without calling
Llama. Otherwise, Llama answers using the retrieved evidence and citations.

The versioned prompt settings live in
[`backend/app/prompts.yaml`](backend/app/prompts.yaml), including the model,
temperature, reranker threshold, top-k, refusal text, and system prompt.

## Demo Screenshots

| Grounded answer with expandable page-level citations | Hard refusal guardrail blocking “Capital Of India” |
|---|---|
| ![Grounded answer with expandable page-level citations](img/ans.png) | ![Hard refusal guardrail blocking the out-of-scope question Capital Of India](img/refuse.png) |

## Evaluation & Benchmarks

The following results compare two prompt configurations on the golden
evaluation dataset:

| Version | Reranker threshold | Refusal accuracy | Page hit rate | Answer correctness | Avg latency |
|---|---:|---:|---:|---:|---:|
| v1.0 | 0.30 | 80% | 70% | 100% | 7.57s |
| v1.1 | -5.0 | 100% | 100% | 90% | 5.38s |

Calibrating the Cross-Encoder's raw logit threshold improved refusal accuracy
by **20 percentage points** and page-hit rate (a retrieval-recall indicator) by
**30 percentage points**. Answer correctness was 10 percentage points lower
in v1.1, so the results also highlight the trade-off to monitor during further
threshold tuning.

![CiteGuard v1.1 Evaluation Results](img/result.png)

## Quick start

### Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Node.js 20.9+
- [Ollama](https://ollama.com/)

Download the local models:

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### Run the FastAPI backend

From the repository root:

```powershell
cd backend
uv sync
uv run uvicorn app.main:app --reload
```

The API is available at <http://localhost:8000>; check `GET /health`.

### Run the Next.js frontend

Open another terminal at the repository root:

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:3000>, upload a PDF, and ask a question about it.

### Run backend tests

From the repository root:

```powershell
cd backend
uv run pytest tests/
```

### Run the RAG evaluation

From the repository root:

```powershell
cd backend
uv run python -m eval.run_eval
```

The evaluator uses `backend/eval/golden_dataset.json` and writes per-question
results and summary metrics to `backend/eval/results.json`. It requires the
evaluation PDF at `backend/uploads/Ai research-paper.pdf`, and Ollama with the
configured models running locally.

## Configuration and data

- The backend reads `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `EMBED_MODEL`, and
  `RERANKER_MODEL` from `backend/.env`.
- `NEXT_PUBLIC_API_URL` configures the frontend API URL in
  `frontend/.env.local`.
- Uploaded PDFs and the persistent vector database are stored under
  `backend/uploads/` and `backend/chroma_db/`; these directories are
  gitignored.
- The default reranker,
  `cross-encoder/ms-marco-MiniLM-L-6-v2`, is downloaded and cached on first use.
