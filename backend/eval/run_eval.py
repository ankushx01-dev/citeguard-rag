import json
import os
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

import ollama
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = BACKEND_DIR / "uploads" / "Ai research-paper.pdf"
DATASET_PATH = Path(__file__).with_name("golden_dataset.json")
RESULTS_PATH = Path(__file__).with_name("results.json")

from app.config import load_prompt_config
from app.ingest import extract_chunks
from app.llm import answer_question
from app.reranker import _model
from app.vectorstore import COLLECTION_NAME, _client, add_chunks, search

load_dotenv(BACKEND_DIR / ".env")


def _ensure_pdf_indexed() -> None:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"Evaluation PDF not found: {PDF_PATH}")

    chunks = extract_chunks(PDF_PATH)
    if not chunks:
        raise ValueError(f"No text could be extracted from {PDF_PATH}")

    collection = _client().get_or_create_collection(COLLECTION_NAME)
    stored = collection.get(
        where={"filename": PDF_PATH.name},
        include=["documents", "metadatas"],
    )
    existing_counts = Counter(
        (str(text), int(metadata["page"]))
        for text, metadata in zip(
            stored["documents"] or [],
            stored["metadatas"] or [],
            strict=True,
        )
    )
    missing_counts = Counter(
        (str(chunk["text"]), int(chunk["page"])) for chunk in chunks
    ) - existing_counts

    missing_chunks: list[dict[str, str | int]] = []
    for chunk in chunks:
        key = (str(chunk["text"]), int(chunk["page"]))
        if missing_counts[key] > 0:
            missing_chunks.append(chunk)
            missing_counts[key] -= 1

    if missing_chunks:
        add_chunks(missing_chunks)

    verified = collection.get(
        where={"filename": PDF_PATH.name},
        include=["documents", "metadatas"],
    )
    verified_counts = Counter(
        (str(text), int(metadata["page"]))
        for text, metadata in zip(
            verified["documents"] or [],
            verified["metadatas"] or [],
            strict=True,
        )
    )
    if Counter((str(chunk["text"]), int(chunk["page"])) for chunk in chunks) - verified_counts:
        raise RuntimeError(f"Could not verify that all chunks from {PDF_PATH.name} are indexed.")


def _load_dataset() -> list[dict[str, Any]]:
    with DATASET_PATH.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)
    if not isinstance(dataset, list) or len(dataset) != 15:
        raise ValueError(f"{DATASET_PATH} must contain exactly 15 evaluation items.")
    for item in dataset:
        if not isinstance(item, dict):
            raise ValueError("Every evaluation item must be a JSON object.")
        for key in ("id", "category", "question", "expected_answer", "expected_page", "should_refuse"):
            if key not in item:
                raise ValueError(f"Evaluation item is missing required field: {key}")
    return dataset


def _top_score(
    question: str,
    context: list[dict[str, Any]],
) -> float | None:
    scored_context = context
    if not scored_context:
        scored_context = search(
            question,
            limit=1,
            rerank_threshold=float("-inf"),
        )
    if not scored_context:
        return None

    # search() applies the threshold but does not return scores; use its cached
    # cross-encoder to report the top chunk's score without changing app code.
    scores = _model().predict([(question, str(scored_context[0]["text"]))])
    score = float(scores[0])
    return score


def _judge_answer(
    question: str,
    expected_answer: str,
    generated_answer: str,
    context: list[dict[str, Any]],
) -> tuple[int, int]:
    excerpts = "\n\n".join(
        f"[{index}] {item['text']}" for index, item in enumerate(context, start=1)
    )
    client = ollama.Client(
        host=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    response = client.chat(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict evaluation judge. Return only a JSON object "
                    'with integer fields "faithfulness" and "answer_correctness", '
                    "each exactly 0 or 1. Faithfulness is 1 only when every claim "
                    "in the generated answer is supported by the excerpts. "
                    "Answer correctness is 1 only when the generated answer "
                    "accurately conveys the expected answer; equivalent wording "
                    "is acceptable."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Expected answer: {expected_answer}\n"
                    f"Generated answer: {generated_answer}\n"
                    f"Retrieved excerpts:\n{excerpts}"
                ),
            },
        ],
        options={"temperature": 0},
        format="json",
    )
    judgment = json.loads(response["message"]["content"])
    if not isinstance(judgment, dict):
        raise ValueError("The LLM judge response must be a JSON object.")

    scores: list[int] = []
    for field in ("faithfulness", "answer_correctness"):
        score = judgment.get(field)
        if type(score) is not int or score not in (0, 1):
            raise ValueError(f"The LLM judge returned an invalid {field} score.")
        scores.append(score)
    return scores[0], scores[1]


def _average(values: list[float | int]) -> float | None:
    return round(fmean(values), 4) if values else None


def _print_summary(results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    print(
        f"{'ID':<5} {'CATEGORY':<20} {'STATUS':<8} {'REFUSED':<8} "
        f"{'TOP SCORE':<10} {'LATENCY MS':<11}"
    )
    print("-" * 75)
    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        top_score = (
            f"{result['top_score']:.4f}"
            if result["top_score"] is not None
            else "n/a"
        )
        print(
            f"{result['id']:<5} {result['category']:<20} {status:<8} "
            f"{str(result['actually_refused']):<8} {top_score:<10} "
            f"{result['latency_ms']:<11.2f}"
        )

    print("\nOverall")
    for key, value in summary.items():
        print(f"  {key}: {value}")


def main() -> None:
    dataset = _load_dataset()
    _ensure_pdf_indexed()
    config = load_prompt_config()
    rerank_threshold = float(config["rerank_threshold"])
    results: list[dict[str, Any]] = []

    for item in dataset:
        question = str(item["question"])
        started = perf_counter()
        context = search(
            question,
            limit=int(config["top_k"]),
            rerank_threshold=rerank_threshold,
        )
        actually_refused = not context
        if actually_refused:
            generated_answer = str(config["refusal_message"])
        else:
            generated_answer, _ = answer_question(question, context)
        latency_ms = (perf_counter() - started) * 1000

        retrieved_pages = list(dict.fromkeys(int(source["page"]) for source in context))
        should_refuse = bool(item["should_refuse"])
        expected_page = item["expected_page"]
        page_hit = (
            expected_page in retrieved_pages
            if not should_refuse and expected_page is not None
            else None
        )
        refusal_correct = actually_refused == should_refuse
        faithfulness: int | None = None
        answer_correctness: int | None = None

        if not should_refuse and not actually_refused:
            faithfulness, answer_correctness = _judge_answer(
                question,
                str(item["expected_answer"]),
                generated_answer,
                context,
            )

        if should_refuse:
            passed = refusal_correct
        else:
            passed = (
                not actually_refused
                and page_hit is True
                and faithfulness == 1
                and answer_correctness == 1
            )

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "should_refuse": should_refuse,
                "actually_refused": actually_refused,
                "top_score": _top_score(question, context),
                "latency_ms": round(latency_ms, 2),
                "retrieved_pages": retrieved_pages,
                "page_hit": page_hit,
                "refusal_correct": refusal_correct,
                "faithfulness": faithfulness,
                "answer_correctness": answer_correctness,
                "generated_answer": generated_answer,
                "passed": passed,
            }
        )

    answerable = [result for result in results if not result["should_refuse"]]
    judged = [
        result
        for result in answerable
        if result["faithfulness"] is not None
        and result["answer_correctness"] is not None
    ]
    summary = {
        "refusal_accuracy": round(
            sum(result["refusal_correct"] for result in results) / len(results), 4
        ),
        "page_hit_rate": _average(
            [int(result["page_hit"]) for result in answerable if result["page_hit"] is not None]
        ),
        "avg_faithfulness": _average(
            [result["faithfulness"] for result in judged]
        ),
        "avg_correctness": _average(
            [result["answer_correctness"] for result in judged]
        ),
        "avg_latency_ms": _average([result["latency_ms"] for result in results]),
        "prompt_version": config["version"],
    }

    with RESULTS_PATH.open("w", encoding="utf-8") as results_file:
        json.dump({"results": results, "summary": summary}, results_file, indent=2)
        results_file.write("\n")

    _print_summary(results, summary)


if __name__ == "__main__":
    main()
