import os

import ollama

from app.config import load_prompt_config
from app.schemas import Citation


def answer_question(question: str, context: list[dict]) -> tuple[str, list[Citation]]:
    config = load_prompt_config()
    citations = [
        Citation(
            filename=str(item["filename"]),
            page=int(item["page"]),
            text=str(item["text"]),
        )
        for item in context
    ]
    sources = "\n\n".join(
        f"[{index}] {citation.filename}, page {citation.page}:\n{citation.text}"
        for index, citation in enumerate(citations, start=1)
    )
    client = ollama.Client(host=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    response = client.chat(
        model=config["model"],
        messages=[
            {
                "role": "system",
                "content": config["system_prompt"],
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nSource excerpts:\n{sources}",
            },
        ],
        options={"temperature": config["temperature"]},
    )
    return response["message"]["content"], citations
