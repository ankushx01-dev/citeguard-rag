const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Citation = {
  filename: string;
  page: number;
  text: string;
};

export type AskResponse = {
  answer: string;
  citations: Citation[];
};

async function errorMessage(response: Response): Promise<string> {
  const body = await response.json().catch(() => null);
  return body?.detail ?? `Request failed (${response.status}).`;
}

export async function uploadPdf(
  file: File,
): Promise<{ filename: string; chunks: number }> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`${API_URL}/upload`, { method: "POST", body: form });
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}

export async function askQuestion(question: string): Promise<AskResponse> {
  const response = await fetch(`${API_URL}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}
