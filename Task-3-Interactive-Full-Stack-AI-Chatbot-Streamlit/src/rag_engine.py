"""Document ingestion, recursive chunking, and ChromaDB retrieval for Streamlit RAG."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class SourceCitation:
    file_name: str
    page_number: int
    citation_label: str
    snippet: str


@dataclass(frozen=True)
class RAGIndexSummary:
    files: list[str]
    raw_pages: int
    total_chunks: int
    collection_name: str


def _load_file_to_documents(path: Path, display_name: str) -> list[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif ext in {".txt", ".md"}:
        docs = TextLoader(str(path), encoding="utf-8").load()
    else:
        raise ValueError(f"Unsupported document type: {ext}")

    cleaned: list[Document] = []
    for doc in docs:
        text = (doc.page_content or "").strip()
        if not text:
            continue
        meta: dict[str, str | int] = {
            "source": display_name,
            "file_name": display_name,
            "file_type": ext.lstrip("."),
        }
        if ext == ".pdf":
            raw_page = doc.metadata.get("page", 0)
            page_num = int(raw_page) + 1 if isinstance(raw_page, (int, float)) else 1
            meta["page_number"] = page_num
            meta["citation_label"] = f"{display_name}, Page {page_num}"
        else:
            meta["page_number"] = 1
            meta["citation_label"] = f"{display_name}, Section 1"
        cleaned.append(Document(page_content=text, metadata=meta))
    return cleaned


def split_documents(
    raw_docs: list[Document],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[Document]:
    if not raw_docs:
        raise ValueError("No extractable text was found in the loaded documents.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks


def load_documents_from_directory(data_dir: str | Path) -> list[Document]:
    root = Path(data_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.extend(_load_file_to_documents(path, path.name))
    return docs


def load_documents_from_uploads(uploaded_files: Iterable[tuple[str, bytes]]) -> list[Document]:
    """Load Streamlit uploaded files ((filename, raw_bytes)) via temporary staging."""
    docs: list[Document] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for idx, (filename, raw_bytes) in enumerate(uploaded_files):
            safe_name = Path(filename).name
            ext = Path(safe_name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            target = tmp_path / f"{idx}_{safe_name}"
            target.write_bytes(raw_bytes)
            docs.extend(_load_file_to_documents(target, safe_name))
    return docs


def build_chroma_index(
    raw_docs: list[Document],
    embeddings: Embeddings,
    persist_dir: str | Path | None = None,
    collection_name: str = "streamlit_rag",
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> tuple[Chroma, RAGIndexSummary]:
    chunks = split_documents(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    files = sorted({str(d.metadata.get("file_name", "document")) for d in raw_docs})

    if persist_dir is not None:
        target = Path(persist_dir).resolve()
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True, exist_ok=True)
        store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory=str(target),
        )
    else:
        store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=collection_name,
        )

    summary = RAGIndexSummary(
        files=files,
        raw_pages=len(raw_docs),
        total_chunks=len(chunks),
        collection_name=collection_name,
    )
    return store, summary


def retrieve_with_citations(
    vector_store: Chroma,
    query: str,
    top_k: int = 4,
) -> tuple[str, list[SourceCitation]]:
    docs = vector_store.similarity_search(query, k=max(1, top_k))
    context_blocks: list[str] = []
    citations: list[SourceCitation] = []
    seen: set[tuple[str, int]] = set()

    for doc in docs:
        meta = doc.metadata or {}
        file_name = str(meta.get("file_name") or "unknown")
        page_num = int(meta.get("page_number") or 1)
        label = str(meta.get("citation_label") or f"{file_name}, Page {page_num}")
        context_blocks.append(f"[Source: {label}]\n{doc.page_content}")

        key = (file_name, page_num)
        if key not in seen:
            seen.add(key)
            snippet = " ".join((doc.page_content or "").split())
            if len(snippet) > 200:
                snippet = snippet[:197] + "..."
            citations.append(
                SourceCitation(
                    file_name=file_name,
                    page_number=page_num,
                    citation_label=label,
                    snippet=snippet,
                )
            )

    return "\n\n".join(context_blocks), citations
