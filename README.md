# CiteGuard

CiteGuard is a local PDF question-answering starter. It indexes uploaded PDFs in
ChromaDB, retrieves relevant chunks, and asks a local Ollama model to answer
with page citations.

## Architecture

```text
Browser (Next.js)
    | POST /upload, POST /ask
    v
FastAPI ── pypdf ── overlapping text chunks
    |                         |
    |                    Ollama embeddings
    |                         v
    └── hybrid retrieval <──── ChromaDB (backend/chroma_db)
              |                  + BM25 keyword search
              └── merges top 15 candidates
              |
              └── Ollama chat (llama3.2:3b) ── cited answer
```

### Hybrid search in simple terms

When you ask a question, CiteGuard looks for matching PDF chunks in two ways:
vector search finds chunks with a similar meaning, while BM25 looks for the same
important words. It combines both ranked lists and returns up to 15 chunks, so
an exact name or phrase can be found even when it is not phrased like the
question.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Node.js 20.9+
- [Ollama](https://ollama.com/) with `llama3.2:3b` and `nomic-embed-text`

Pull the local models before starting:

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## Setup

Start the backend from `backend/`:

```powershell
cd backend
uv sync
uv run uvicorn app.main:app --reload
```

Start the frontend in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:3000>. Upload a PDF, then ask a question about its
contents. The backend is available at <http://localhost:8000>; its health check
is `GET /health`.

The backend reads `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, and `EMBED_MODEL` from the
environment. The frontend reads `NEXT_PUBLIC_API_URL`. Local defaults are
provided in the ignored `.env` and `.env.local` files.

## Benchmark results

Not measured yet. Evaluate with a representative PDF/question set and record
answer quality, citation accuracy, retrieval latency, and end-to-end latency
here. Results depend on the selected models and local hardware.

## Notes

- Uploaded PDFs and the persistent vector database are stored under
  `backend/uploads/` and `backend/chroma_db/`; these directories are gitignored.
- This starter uses a single Chroma collection and does not implement user
  accounts or document deletion.
