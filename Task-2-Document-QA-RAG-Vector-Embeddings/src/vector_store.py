"""ChromaDB and FAISS vector store builders with disk persistence."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

VectorBackend = Literal["chroma", "faiss"]
DEFAULT_COLLECTION_NAME = "rag_documents"


@dataclass(frozen=True)
class IndexBuildInfo:
    backend: str
    persist_dir: Path
    collection_name: str
    chunk_count: int


def resolve_backend(backend: str = "auto") -> VectorBackend:
    cleaned = backend.strip().lower()
    if cleaned in {"auto", "chroma"}:
        return "chroma"
    if cleaned == "faiss":
        return "faiss"
    raise ValueError(f"Unsupported vector store backend '{backend}'. Choose 'chroma' or 'faiss'.")


def build_vector_store(
    chunks: list[Document],
    embeddings: Embeddings,
    backend: str = "chroma",
    persist_dir: str | Path = "chroma_db",
    collection_name: str = DEFAULT_COLLECTION_NAME,
    rebuild: bool = True,
) -> tuple[VectorStore, IndexBuildInfo]:
    """Embed document chunks and persist them into ChromaDB or FAISS."""
    if not chunks:
        raise ValueError("Cannot build vector store from an empty chunk list.")

    resolved = resolve_backend(backend)
    target_dir = Path(persist_dir).resolve()

    if rebuild and target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    if resolved == "chroma":
        from langchain_chroma import Chroma

        store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory=str(target_dir),
        )
    else:
        from langchain_community.vectorstores import FAISS

        store = FAISS.from_documents(documents=chunks, embedding=embeddings)
        store.save_local(str(target_dir))

    info = IndexBuildInfo(
        backend=resolved,
        persist_dir=target_dir,
        collection_name=collection_name,
        chunk_count=len(chunks),
    )
    return store, info


def load_vector_store(
    embeddings: Embeddings,
    backend: str = "chroma",
    persist_dir: str | Path = "chroma_db",
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> VectorStore:
    """Load an existing persisted ChromaDB or FAISS vector store from disk."""
    resolved = resolve_backend(backend)
    target_dir = Path(persist_dir).resolve()
    if not target_dir.exists():
        raise FileNotFoundError(
            f"Vector store directory '{target_dir}' does not exist. Index documents first."
        )

    if resolved == "chroma":
        from langchain_chroma import Chroma

        return Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(target_dir),
        )

    from langchain_community.vectorstores import FAISS

    return FAISS.load_local(
        str(target_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
