import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CiteGuard",
  description: "Ask questions about PDFs and get page citations.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
