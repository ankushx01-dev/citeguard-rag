import os
from functools import lru_cache
from typing import Any

from app.config import load_prompt_config

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _model() -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(os.getenv("RERANKER_MODEL", DEFAULT_MODEL))


def rerank(
    question: str,
    candidates: list[dict[str, Any]],
    limit: int = 5,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    if limit <= 0 or not candidates:
        return []

    if score_threshold is None:
        score_threshold = load_prompt_config()["rerank_threshold"]

    pairs = [(question, str(candidate["text"])) for candidate in candidates]
    scores = _model().predict(pairs)
    ranked = sorted(
        ((float(score), candidate) for score, candidate in zip(scores, candidates, strict=True)),
        key=lambda item: item[0],
        reverse=True,
    )
    return [
        candidate
        for score, candidate in ranked
        if score >= score_threshold
    ][:limit]
