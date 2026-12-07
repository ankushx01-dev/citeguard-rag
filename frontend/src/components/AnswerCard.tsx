import type { AskResponse } from "../lib/api";

export function AnswerCard({ result }: { result: AskResponse }) {
  return (
    <section className="answer-card" aria-live="polite">
      <h2>Answer</h2>
      <p>{result.answer}</p>
      {result.citations.length > 0 && (
        <details>
          <summary>Sources ({result.citations.length})</summary>
          {result.citations.map((citation, index) => (
            <article
              className="citation"
              key={`${citation.filename}-${citation.page}-${index}`}
            >
              <strong>{citation.filename} · page {citation.page}</strong>
              <p>{citation.text}</p>
            </article>
          ))}
        </details>
      )}
    </section>
  );
}
