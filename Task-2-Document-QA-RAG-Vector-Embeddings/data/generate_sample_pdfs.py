"""Generate rich multi-page sample PDFs for testing and demonstrating the RAG pipeline."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


def _build_pdf(output_path: Path, title: str, pages: list[tuple[str, list[str]]]) -> None:
    styles = getSampleStyleSheet()
    story = []

    for page_idx, (heading, paragraphs) in enumerate(pages, start=1):
        if page_idx == 1:
            story.append(Paragraph(title, styles["Title"]))
            story.append(Spacer(1, 14))
        story.append(Paragraph(heading, styles["Heading1"]))
        story.append(Spacer(1, 8))
        for text in paragraphs:
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 10))
        if page_idx < len(pages):
            story.append(PageBreak())

    doc = SimpleDocTemplate(str(output_path), pagesize=letter)
    doc.build(story)


def generate_all_sample_pdfs(data_dir: Path | None = None) -> list[Path]:
    target_dir = data_dir or Path(__file__).resolve().parent
    target_dir.mkdir(parents=True, exist_ok=True)

    handbook_path = target_dir / "company_ai_handbook.pdf"
    _build_pdf(
        handbook_path,
        "Datheon Labs - Internal AI & Engineering Handbook (2026 Edition)",
        pages=[
            (
                "Page 1: Hybrid Work &amp; Core Collaboration Hours",
                [
                    (
                        "Datheon Labs operates a structured hybrid schedule: engineers work on-site "
                        "Tuesday through Thursday and remotely on Monday and Friday. Core synchronous "
                        "collaboration hours across all time zones are 10:30 AM to 3:30 PM IST."
                    ),
                    (
                        "Full-time employees receive an annual Home Office &amp; Ergonomics Stipend of "
                        "$1,200 USD (or INR 1,00,000), reimbursed upon submitting receipts within 30 days."
                    ),
                ],
            ),
            (
                "Page 2: LLM Security, API Key Governance &amp; Data Retention",
                [
                    (
                        "All production LLM integrations must never hardcode API keys in source code "
                        "or commit .env files to Git repositories. Secrets must be loaded via environment "
                        "variables or the internal Vault secret manager."
                    ),
                    (
                        "Customer-uploaded PDF documents processed by internal RAG services are retained "
                        "in encrypted ChromaDB collections for at most 90 days unless marked as permanent "
                        "reference knowledge bases by a Data Governance Lead."
                    ),
                ],
            ),
            (
                "Page 3: R&amp;D Innovation Grant &amp; Model Evaluation Policy",
                [
                    (
                        "Every quarter, Datheon Labs allocates 15% of net profit toward applied R&amp;D "
                        "prototypes. Engineering teams may apply for an internal Innovation Micro-Grant "
                        "of up to $5,000 USD per project for GPU compute or evaluation benchmarks."
                    ),
                    (
                        "Before any RAG assistant is promoted to production, it must achieve at least "
                        "92% citation faithfulness on the internal Golden Q&A benchmark suite and reject "
                        "out-of-scope questions without hallucinating."
                    ),
                ],
            ),
        ],
    )

    arch_path = target_dir / "product_architecture.pdf"
    _build_pdf(
        arch_path,
        "VectorGate Enterprise RAG Platform - Technical Architecture Specification",
        pages=[
            (
                "Page 1: Ingestion &amp; Recursive Chunking Pipeline",
                [
                    (
                        "VectorGate ingests PDF, Markdown, and plain-text documents using LangChain "
                        "document loaders. Text is segmented via RecursiveCharacterTextSplitter with a "
                        "default chunk_size of 700 characters and chunk_overlap of 120 characters."
                    ),
                    (
                        "Every chunk preserves source file path and 1-based page_number metadata so "
                        "downstream RetrievalQA responses always render auditable page-level citations."
                    ),
                ],
            ),
            (
                "Page 2: Vector Indexing, SLA Targets &amp; Latency Budgets",
                [
                    (
                        "Embeddings are stored locally in persistent ChromaDB collections using cosine "
                        "similarity, with an optional FAISS in-memory/disk index backend for batch runs. "
                        "Default retrieval fetches top-k = 4 chunks per user query."
                    ),
                    (
                        "Service Level Agreement (SLA): P95 vector retrieval latency must stay under "
                        "120 milliseconds for corpora up to 100,000 chunks, and end-to-end grounded "
                        "answer generation must complete within 3.5 seconds under normal load."
                    ),
                ],
            ),
            (
                "Page 3: Diagnostic Error Codes &amp; Escalation Runbook",
                [
                    (
                        "Error Code VG-401 indicates missing or expired embedding provider credentials. "
                        "Error Code VG-422 indicates an empty or scanned-image PDF containing zero "
                        "extractable text characters; operators should run OCR pre-processing first."
                    ),
                    (
                        "Error Code VG-503 indicates the vector collection directory is locked or "
                        "corrupted; resolve by running `python main.py --rebuild-index`."
                    ),
                ],
            ),
        ],
    )

    return [handbook_path, arch_path]


if __name__ == "__main__":
    created = generate_all_sample_pdfs()
    for p in created:
        print(f"Generated: {p}")
