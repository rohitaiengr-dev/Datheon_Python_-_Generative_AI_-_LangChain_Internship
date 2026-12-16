"""Document loading and recursive text chunking with 1-based page metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class LoadStats:
    """Summary of loaded source files and generated text chunks."""

    files_loaded: list[str]
    raw_pages: int
    total_chunks: int


def collect_document_paths(inputs: Iterable[str | Path]) -> list[Path]:
    """Resolve file and directory paths into a sorted list of supported document files."""
    discovered: list[Path] = []
    seen: set[Path] = set()

    for item in inputs:
        path = Path(item).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Document path does not exist: {item}")

        candidates = [path] if path.is_file() else sorted(path.rglob("*"))
        for candidate in candidates:
            if not candidate.is_file():
                continue
            if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if candidate not in seen:
                seen.add(candidate)
                discovered.append(candidate)

    if not discovered:
        exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"No supported documents ({exts}) found in the specified path(s).")

    return discovered


def load_single_document(file_path: Path, base_dir: Path | None = None) -> list[Document]:
    """Load one PDF or text/Markdown file and attach clean citation metadata."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        docs = PyPDFLoader(str(file_path)).load()
    elif ext in {".txt", ".md"}:
        docs = TextLoader(str(file_path), encoding="utf-8").load()
    else:
        raise ValueError(f"Unsupported file extension: '{ext}'")

    try:
        rel_source = file_path.relative_to(base_dir.resolve()).as_posix() if base_dir else file_path.name
    except ValueError:
        rel_source = file_path.name

    cleaned_docs: list[Document] = []
    for doc in docs:
        text = (doc.page_content or "").strip()
        if not text:
            continue

        meta: dict[str, str | int] = {
            "source": rel_source,
            "file_name": file_path.name,
            "file_type": ext.lstrip("."),
        }
        if ext == ".pdf":
            raw_page = doc.metadata.get("page", 0)
            page_num = int(raw_page) + 1 if isinstance(raw_page, (int, float)) else 1
            meta["page_number"] = page_num
            meta["citation_label"] = f"{file_path.name}, Page {page_num}"
        else:
            meta["page_number"] = 1
            meta["citation_label"] = f"{file_path.name}, Section 1"

        cleaned_docs.append(Document(page_content=text, metadata=meta))

    return cleaned_docs


def load_and_split_documents(
    inputs: Iterable[str | Path],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    base_dir: Path | None = None,
) -> tuple[list[Document], LoadStats]:
    """Load PDF/text documents and split them via RecursiveCharacterTextSplitter."""
    paths = collect_document_paths(inputs)
    all_raw_docs: list[Document] = []
    loaded_files: list[str] = []

    for path in paths:
        docs = load_single_document(path, base_dir=base_dir)
        if docs:
            loaded_files.append(docs[0].metadata["source"] if isinstance(docs[0].metadata["source"], str) else path.name)
            all_raw_docs.extend(docs)

    if not all_raw_docs:
        raise ValueError(
            "Loaded documents contained zero extractable text characters. "
            "If using scanned PDFs, run OCR preprocessing first."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_raw_docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    stats = LoadStats(
        files_loaded=loaded_files,
        raw_pages=len(all_raw_docs),
        total_chunks=len(chunks),
    )
    return chunks, stats
