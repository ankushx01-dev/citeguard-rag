import os
from functools import lru_cache
from typing import Any


DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _model() -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(os.getenv("RERANKER_MODEL", DEFAULT_MODEL))


def rerank(
    question: str, candidates: list[dict[str, Any]], limit: int = 5
) -> list[dict[str, Any]]:
    if limit <= 0 or not candidates:
        return []

    pairs = [(question, str(candidate["text"])) for candidate in candidates]
    scores = _model().predict(pairs)
    ranked = sorted(
        zip(scores, candidates),
        key=lambda item: float(item[0]),
        reverse=True,
    )
    return [candidate for _, candidate in ranked[:limit]]
