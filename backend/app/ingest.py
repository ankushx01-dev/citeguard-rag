from pathlib import Path

from pypdf import PdfReader


def extract_chunks(
    pdf_path: Path, chunk_size: int = 1000, overlap: int = 150
) -> list[dict[str, str | int]]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    reader = PdfReader(str(pdf_path))#open pdf
    chunks: list[dict[str, str | int]] = []
    step = chunk_size - overlap
    #loops every page
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        for start in range(0, len(text), step):
            content = text[start : start + chunk_size].strip()
            if content:
                chunks.append(
                    {"text": content, "page": page_number, "filename": pdf_path.name}
                )
    return chunks
