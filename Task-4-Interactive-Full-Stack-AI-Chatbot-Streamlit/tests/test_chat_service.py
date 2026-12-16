"""Unit tests for streaming Direct Chat, RAG Docs, and Multi-Tool Agent services."""

from __future__ import annotations

from pathlib import Path

from src.chat_service import (
    ChatTurnOutcome,
    build_lc_history,
    stream_agent_chat,
    stream_direct_chat,
    stream_rag_chat,
)
from src.providers import create_providers
from src.rag_engine import build_chroma_index, load_documents_from_directory


def test_direct_chat_streaming_and_history() -> None:
    llm, _, _ = create_providers(provider="demo", demo_stream_delay=0.0)
    history = [
        {"role": "user", "content": "My name is Rohit."},
        {"role": "assistant", "content": "Hello Rohit!"},
    ]
    assert len(build_lc_history(history)) == 2

    outcome = ChatTurnOutcome()
    chunks = list(stream_direct_chat(llm, "What did I just say?", history, outcome))
    full_reply = "".join(chunks)

    assert len(chunks) > 1
    assert "turn 2 in session memory" in full_reply


def test_rag_chat_streaming_and_page_citations() -> None:
    task_root = Path(__file__).resolve().parent.parent
    llm, embeddings, _ = create_providers(provider="demo", demo_stream_delay=0.0)
    raw_docs = load_documents_from_directory(task_root / "data")
    store, summary = build_chroma_index(raw_docs, embeddings=embeddings, collection_name="test_rag_stream")
    assert summary.raw_pages == 6

    outcome = ChatTurnOutcome()
    reply = "".join(
        stream_rag_chat(
            llm=llm,
            vector_store=store,
            prompt="What is the P95 vector retrieval latency SLA?",
            history=[],
            outcome=outcome,
            top_k=3,
        )
    )
    assert "120 milliseconds" in reply
    assert any(c.file_name == "product_architecture.pdf" and c.page_number == 2 for c in outcome.citations)


def test_agent_chat_tool_invocation_and_streaming(monkeypatch) -> None:
    task_root = Path(__file__).resolve().parent.parent
    monkeypatch.setenv("WORKSPACE_ROOT", str(task_root))
    llm, _, _ = create_providers(provider="demo", demo_stream_delay=0.0)

    outcome = ChatTurnOutcome()
    reply = "".join(
        stream_agent_chat(
            llm=llm,
            prompt="Read data/quarterly_sales.csv and calculate total net profit and 15% R&D budget.",
            history=[],
            outcome=outcome,
        )
    )
    tool_labels = [s.label for s in outcome.steps]
    assert "Tool: local_file_reader" in tool_labels
    assert "Tool: python_calculator" in tool_labels
    assert "234300" in reply
