import os
from pathlib import Path
from uuid import uuid4

import ollama
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf.errors import PdfReadError

from app.config import load_prompt_config
from app.ingest import extract_chunks
from app.llm import answer_question
from app.schemas import AskRequest, AskResponse
from app.vectorstore import add_chunks, search

load_dotenv(Path(__file__).resolve().parents[1] / ".env")#env

UPLOAD_DIR = Path(__file__).resolve().parents[1] / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CiteGuard API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict[str, str | int]:
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Use a generated path to prevent user-supplied filenames from escaping uploads.
    pdf_path = UPLOAD_DIR / f"{uuid4().hex}.pdf"
    try:
        content = await file.read()
        if not content.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="The uploaded file is not a PDF.")
        pdf_path.write_bytes(content)
        chunks = extract_chunks(pdf_path)#pdf procesing
        for chunk in chunks:
            chunk["filename"] = Path(file.filename).name
        count = add_chunks(chunks)#store in chromaDB
    except HTTPException:
        raise
    except PdfReadError as exc:
        raise HTTPException(status_code=400, detail="Could not read the uploaded PDF.") from exc
    except (ValueError, OSError, ollama.ResponseError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not process PDF: {exc}") from exc
    finally:
        pdf_path.unlink(missing_ok=True)
        await file.close()

    return {"filename": Path(file.filename).name, "chunks": count}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be blank.")
    config = load_prompt_config()
    try:
        context = search(
            question,
            limit=config["top_k"],
            rerank_threshold=config["rerank_threshold"],
        )
        if not context:
            return AskResponse(
                answer=config["refusal_message"],
                citations=[],
                prompt_version=config["version"],
            )
        answer, citations = answer_question(question, context)
        return AskResponse(
            answer=answer,
            citations=citations,
            prompt_version=config["version"],
        )
    except ollama.ResponseError as exc:
        raise HTTPException(status_code=502, detail=f"Ollama request failed: {exc}") from exc
