import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb
import ollama

DATA_DIR = Path(__file__).resolve().parents[1] / "chroma_db"
COLLECTION_NAME = "citeguard"


def _client() -> Any:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(DATA_DIR))


def _embed(texts: list[str]) -> list[list[float]]:
    model = os.getenv("EMBED_MODEL", "nomic-embed-text")
    client = ollama.Client(host=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    response = client.embed(model=model, input=texts)
    return response["embeddings"]


def add_chunks(chunks: list[dict[str, str | int]]) -> int:
    if not chunks:
        return 0
    collection = _client().get_or_create_collection(COLLECTION_NAME)
    texts = [str(chunk["text"]) for chunk in chunks]
    ids = [uuid4().hex for _ in chunks]
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=_embed(texts),
        metadatas=[
            {"filename": str(chunk["filename"]), "page": int(chunk["page"])}
            for chunk in chunks
        ],
    )
    return len(chunks)


def search(question: str, limit: int = 5) -> list[dict[str, Any]]:
    collection = _client().get_or_create_collection(COLLECTION_NAME)
    result = collection.query(
        query_embeddings=_embed([question]),
        n_results=limit,
        include=["documents", "metadatas"],
    )
    documents = result["documents"][0] if result["documents"] else []
    metadatas = result["metadatas"][0] if result["metadatas"] else []
    return [
        {"text": text, **metadata}
        for text, metadata in zip(documents, metadatas)
        if text is not None
    ]
