"use client";

import { useState } from "react";
import { uploadPdf } from "../lib/api";

type Props = {
  onError: (message: string) => void;
  onUploaded: () => void;
};

export function UploadBox({ onError, onUploaded }: Props) {
  const [status, setStatus] = useState("");
  const [uploading, setUploading] = useState(false);

  async function handleFile(file?: File) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      onError("Choose a PDF file.");
      return;
    }
    setUploading(true);
    setStatus("");
    onError("");
    try {
      const result = await uploadPdf(file);
      setStatus(`${result.filename} indexed (${result.chunks} text chunks).`);
      onUploaded();
    } catch (reason) {
      onError(reason instanceof Error ? reason.message : "Could not upload the PDF.");
    } finally {
      setUploading(false);
    }
  }

  return (
    <div>
      <div className="upload-row">
        <label className="file-button">
          {uploading ? "Uploading…" : "Choose PDF"}
          <input
            type="file"
            accept="application/pdf,.pdf"
            disabled={uploading}
            onChange={(event) => {
              void handleFile(event.target.files?.[0]);
              event.currentTarget.value = "";
            }}
          />
        </label>
        <span className="muted">PDF files only</span>
      </div>
      {status && <p role="status">{status}</p>}
    </div>
  );
}
