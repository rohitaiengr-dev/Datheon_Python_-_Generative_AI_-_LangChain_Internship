"""Integration tests for ChromaDB, FAISS, RetrievalQA citations, and CLI."""

from __future__ import annotations

from pathlib import Path

import main as cli_main
from src.loader import load_and_split_documents
from src.providers import DemoGroundedChatModel, LocalHashEmbeddings
from src.rag_chain import DocumentRAGAssistant
from src.vector_store import build_vector_store, load_vector_store


class TestRAGPipeline:
    def test_chromadb_persistence_and_page_citations(self, tmp_path: Path) -> None:
        task_root = Path(__file__).resolve().parent.parent
        chunks, _ = load_and_split_documents([task_root / "data"], chunk_size=500, chunk_overlap=80, base_dir=task_root)

        embeddings = LocalHashEmbeddings()
        chroma_dir = tmp_path / "chroma_db"
        _, info = build_vector_store(chunks, embeddings, backend="chroma", persist_dir=chroma_dir)
        assert info.backend == "chroma"
        assert info.chunk_count == len(chunks)

        reloaded = load_vector_store(embeddings, backend="chroma", persist_dir=chroma_dir)
        assistant = DocumentRAGAssistant(llm=DemoGroundedChatModel(), vector_store=reloaded, top_k=3)

        res1 = assistant.ask("What is the Home Office Stipend amount and reimbursement window?")
        assert "1,200" in res1.answer
        assert any(c.file_name == "company_ai_handbook.pdf" and c.page_number == 1 for c in res1.citations)

        res2 = assistant.ask("What does Error Code VG-422 mean in VectorGate?")
        assert "VG-422" in res2.answer
        assert any(c.file_name == "product_architecture.pdf" and c.page_number == 3 for c in res2.citations)

    def test_faiss_persistence_and_out_of_scope_rejection(self, tmp_path: Path) -> None:
        task_root = Path(__file__).resolve().parent.parent
        chunks, _ = load_and_split_documents([task_root / "data"], chunk_size=500, chunk_overlap=80, base_dir=task_root)

        embeddings = LocalHashEmbeddings()
        faiss_dir = tmp_path / "faiss_index"
        _, info = build_vector_store(chunks, embeddings, backend="faiss", persist_dir=faiss_dir)
        assert info.backend == "faiss"

        reloaded = load_vector_store(embeddings, backend="faiss", persist_dir=faiss_dir)
        assistant = DocumentRAGAssistant(llm=DemoGroundedChatModel(), vector_store=reloaded, top_k=3)

        res = assistant.ask("What is the P95 vector retrieval latency SLA?")
        assert "120 milliseconds" in res.answer
        assert any(c.file_name == "product_architecture.pdf" and c.page_number == 2 for c in res.citations)

        oos = assistant.ask("Who won the 1998 FIFA World Cup tournament?")
        assert "cannot find this information" in oos.answer.lower()

    def test_cli_missing_key_and_demo_end_to_end(self, tmp_path: Path, monkeypatch, capsys) -> None:
        task_root = Path(__file__).resolve().parent.parent
        monkeypatch.setattr(cli_main, "load_dotenv", lambda *a, **kw: False)
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "OLLAMA_MODEL"):
            monkeypatch.delenv(key, raising=False)

        err_code = cli_main.main(["--provider", "auto", "-q", "Test"])
        assert err_code == 1

        chroma_dir = tmp_path / "cli_chroma"
        ok_code = cli_main.main(
            [
                "--provider",
                "demo",
                "--backend",
                "chroma",
                "--persist-dir",
                str(chroma_dir),
                "--docs",
                str(task_root / "data"),
                "--rebuild-index",
                "-q",
                "How many days are uploaded PDFs retained in ChromaDB?",
            ]
        )
        assert ok_code == 0
        out = capsys.readouterr().out
        assert "90 days" in out
        assert "company_ai_handbook.pdf" in out
        assert "Source Page Citations" in out
