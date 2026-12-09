import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb
import ollama
from rank_bm25 import BM25Okapi

from app.reranker import rerank

DATA_DIR = Path(__file__).resolve().parents[1] / "chroma_db"
COLLECTION_NAME = "citeguard"

#chromaDB created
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
    #upser->instert if data is new, update if alredy exists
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


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def search(
    question: str,
    limit: int = 5,
    candidate_limit: int = 15,
    rerank_threshold: float | None = None,
) -> list[dict[str, Any]]:
    if limit <= 0 or candidate_limit <= 0:
        return []

    collection = _client().get_or_create_collection(COLLECTION_NAME)
    corpus = collection.get(include=["documents", "metadatas"])
    ids = corpus["ids"]
    documents = corpus["documents"] or []
    metadatas = corpus["metadatas"] or []
    if not ids:
        return []

    chunks = {
        chunk_id: {"text": text, **(metadata or {})}
        for chunk_id, text, metadata in zip(ids, documents, metadatas)
        if text is not None
    }
    if not chunks:
        return []

    candidate_count = min(candidate_limit, len(chunks))
    vector_results = collection.query(
        query_embeddings=_embed([question]),
        n_results=candidate_count,
        include=["documents", "metadatas"],
    )
    vector_ids = [
        chunk_id
        for chunk_id in (vector_results["ids"][0] if vector_results["ids"] else [])
        if chunk_id in chunks
    ]

    tokenized_documents = [_tokenize(chunks[chunk_id]["text"]) for chunk_id in chunks]
    query_tokens = _tokenize(question)
    lexical_ids: list[str] = []
    if query_tokens and any(tokenized_documents):
        bm25 = BM25Okapi(tokenized_documents)
        scores = bm25.get_scores(query_tokens)
        corpus_ids = list(chunks)
        matching_indexes = [
            index
            for index, tokens in enumerate(tokenized_documents)
            if set(query_tokens).intersection(tokens)
        ]
        matching_indexes.sort(key=lambda index: scores[index], reverse=True)
        lexical_ids = [
            corpus_ids[index] for index in matching_indexes[:candidate_count]
        ]

    # Reciprocal rank fusion combines the two rankings without comparing their
    # incompatible raw distance and BM25 score values.
    rank_scores: dict[str, float] = {}
    for ranked_ids in (vector_ids, lexical_ids):
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            rank_scores[chunk_id] = rank_scores.get(chunk_id, 0.0) + 1 / (
                60 + rank
            )

    ranked_ids = sorted(rank_scores, key=rank_scores.__getitem__, reverse=True)
    candidates = [chunks[chunk_id] for chunk_id in ranked_ids[:candidate_count]]
    return rerank(question, candidates, limit, rerank_threshold)
