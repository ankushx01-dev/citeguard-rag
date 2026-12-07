import os

import ollama

from app.schemas import Citation


def answer_question(question: str, context: list[dict]) -> tuple[str, list[Citation]]:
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
        model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer only from the supplied source excerpts. Cite every "
                    "factual claim using the excerpt number, such as [1]. If the "
                    "excerpts do not contain the answer, say so. Do not invent "
                    "citations or facts."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nSource excerpts:\n{sources}",
            },
        ],
    )
    return response["message"]["content"], citations
