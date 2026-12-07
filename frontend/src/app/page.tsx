"use client";

import { useState } from "react";
import { AnswerCard } from "../components/AnswerCard";
import { UploadBox } from "../components/UploadBox";
import { askQuestion, type AskResponse } from "../lib/api";

export default function Home() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<AskResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submitQuestion(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setLoading(true);
    try {
      setAnswer(await askQuestion(question));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not get an answer.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="container">
      <header>
        <p className="eyebrow">LOCAL PDF QUESTION ANSWERING</p>
        <h1>CiteGuard</h1>
        <p className="intro">Get answers grounded in your documents, with page citations.</p>
      </header>
      <section className="panel">
        <h2>1. Upload a PDF</h2>
        <UploadBox onError={setError} onUploaded={() => setError("")} />
      </section>
      <section className="panel">
        <h2>2. Ask a question</h2>
        <form onSubmit={submitQuestion}>
          <label htmlFor="question">Question about your uploaded documents</label>
          <textarea
            id="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="What are the main findings?"
            required
            rows={3}
          />
          <button type="submit" disabled={loading || !question.trim()}>
            {loading ? "Finding an answer…" : "Ask"}
          </button>
        </form>
      </section>
      {error && <p className="error" role="alert">{error}</p>}
      {answer && <AnswerCard result={answer} />}
    </main>
  );
}
