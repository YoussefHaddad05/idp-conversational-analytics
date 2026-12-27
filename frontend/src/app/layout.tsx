import type { Metadata } from "next";
import { AppShell } from "@/components/AppShell";
import "./globals.css";

export const metadata: Metadata = {
  title: "DocuMind AI — Receipt IDP & Conversational Analytics",
  description:
    "Intelligent Document Processing, HITL review, 5-model NER benchmarks, and hybrid Text-to-SQL + RAG analytics.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
