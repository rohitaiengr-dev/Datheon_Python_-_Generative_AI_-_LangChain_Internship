"""Console entrypoint for the Document Q&A Assistant (RAG + ChromaDB/FAISS)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.loader import load_and_split_documents
from src.providers import create_rag_providers
from src.rag_chain import DocumentRAGAssistant, RAGResponse
from src.vector_store import build_vector_store, load_vector_store, resolve_backend

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

console = Console()


def _render_response(response: RAGResponse) -> None:
    console.print()
    console.print(
        Panel(
            Text(response.answer),
            title="[bold magenta]Grounded Answer[/bold magenta]",
            subtitle=f"[dim]Retrieved {response.retrieved_chunks} chunk(s) in {response.elapsed_seconds:.2f}s[/dim]",
            border_style="magenta",
            expand=False,
        )
    )

    if response.citations and "cannot find this information" not in response.answer.lower():
        table = Table(title="Source Page Citations", border_style="green", show_lines=True)
        table.add_column("Source File", style="bold cyan")
        table.add_column("Page", justify="center", style="bold yellow")
        table.add_column("Retrieved Excerpt", style="white")

        for cite in response.citations:
            table.add_row(escape(cite.file_name), str(cite.page_number), escape(cite.snippet))
        console.print(table)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Document Q&A Assistant with RAG, Recursive Chunking & ChromaDB/FAISS"
    )
    parser.add_argument(
        "--docs",
        nargs="+",
        default=["data"],
        help="PDF/TXT/MD file(s) or directory to ingest (default: data).",
    )
    parser.add_argument("-q", "--query", type=str, help="Ask a single question and exit.")
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "gemini", "openai", "ollama", "demo"],
        help="LLM & embedding provider (default: auto-detect from .env).",
    )
    parser.add_argument("--model", type=str, default=None, help="Override LLM model name.")
    parser.add_argument("--embedding-model", type=str, default=None, help="Override embedding model name.")
    parser.add_argument(
        "--backend",
        type=str,
        default=os.getenv("VECTOR_STORE_BACKEND", "auto"),
        choices=["auto", "chroma", "faiss"],
        help="Vector database backend (default: chroma).",
    )
    parser.add_argument(
        "--persist-dir",
        type=str,
        default=None,
        help="Persist directory for the vector store (defaults to chroma_db or faiss_index).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=int(os.getenv("CHUNK_SIZE", "700")),
        help="Recursive splitter chunk size (default: 700).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=int(os.getenv("CHUNK_OVERLAP", "120")),
        help="Recursive splitter overlap (default: 120).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=int(os.getenv("TOP_K", "4")),
        help="Number of relevant chunks to retrieve per query (default: 4).",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuilding the vector index from --docs even if one exists on disk.",
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Ingest and persist vector embeddings, then exit without starting Q&A.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    try:
        llm, embeddings, config = create_rag_providers(
            provider=args.provider,
            model=args.model,
            embedding_model=args.embedding_model,
        )
        backend = resolve_backend(args.backend)
    except Exception as exc:
        console.print(f"[bold red]Configuration Error:[/bold red] {exc}")
        return 1

    persist_dir = Path(args.persist_dir) if args.persist_dir else Path("chroma_db" if backend == "chroma" else "faiss_index")
    should_build = args.rebuild_index or args.index_only or not persist_dir.exists()

    if should_build:
        try:
            chunks, load_stats = load_and_split_documents(
                args.docs,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                base_dir=Path.cwd(),
            )
            vector_store, index_info = build_vector_store(
                chunks=chunks,
                embeddings=embeddings,
                backend=backend,
                persist_dir=persist_dir,
                rebuild=True,
            )
        except Exception as exc:
            console.print(f"[bold red]Ingestion Error:[/bold red] {exc}")
            return 1

        console.print(
            Panel(
                f"[bold]Files Indexed:[/bold] {', '.join(load_stats.files_loaded)}\n"
                f"[bold]Pages/Sections:[/bold] {load_stats.raw_pages} -> [bold]Chunks:[/bold] {index_info.chunk_count}\n"
                f"[bold]Vector Store:[/bold] {index_info.backend.upper()} ({index_info.persist_dir})\n"
                f"[bold]Provider:[/bold] {config.provider} | LLM: {config.llm_model} | Embeddings: {config.embedding_model}",
                title="[bold blue]Document Q&A Assistant (RAG Pipeline)[/bold blue]",
                border_style="blue",
                expand=False,
            )
        )
    else:
        vector_store = load_vector_store(
            embeddings=embeddings,
            backend=backend,
            persist_dir=persist_dir,
        )
        console.print(
            Panel(
                f"[bold]Loaded Existing Index:[/bold] {backend.upper()} ({persist_dir.resolve()})\n"
                f"[bold]Provider:[/bold] {config.provider} | LLM: {config.llm_model} | Embeddings: {config.embedding_model}",
                title="[bold blue]Document Q&A Assistant (RAG Pipeline)[/bold blue]",
                border_style="blue",
                expand=False,
            )
        )

    if args.index_only:
        return 0

    assistant = DocumentRAGAssistant(llm=llm, vector_store=vector_store, top_k=args.top_k)

    if args.query:
        console.print(f"\n[bold white]Question:[/bold white] {escape(args.query)}")
        response = assistant.ask(args.query)
        _render_response(response)
        return 0

    console.print("\n[dim]Ask a question about the loaded documents (or type 'exit' to quit).[/dim]")
    while True:
        try:
            question = console.input("\n[bold blue]Ask>[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/dim]")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye.[/dim]")
            break

        response = assistant.ask(question)
        _render_response(response)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
