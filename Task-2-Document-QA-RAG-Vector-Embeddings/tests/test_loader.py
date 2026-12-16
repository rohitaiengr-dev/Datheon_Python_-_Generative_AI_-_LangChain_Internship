"""Unit tests for document loading, 1-based page metadata, and recursive chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.loader import collect_document_paths, load_and_split_documents


class TestDocumentLoader:
    def test_loads_sample_pdfs_with_one_based_pages(self) -> None:
        task_root = Path(__file__).resolve().parent.parent
        data_dir = task_root / "data"

        chunks, stats = load_and_split_documents(
            [data_dir],
            chunk_size=350,
            chunk_overlap=60,
            base_dir=task_root,
        )

        assert len(stats.files_loaded) == 2
        assert stats.raw_pages == 6
        assert stats.total_chunks == len(chunks)
        assert stats.total_chunks >= 6

        pages_by_file: dict[str, set[int]] = {}
        for chunk in chunks:
            fname = str(chunk.metadata["file_name"])
            pages_by_file.setdefault(fname, set()).add(int(chunk.metadata["page_number"]))
            assert "citation_label" in chunk.metadata

        assert pages_by_file["company_ai_handbook.pdf"] == {1, 2, 3}
        assert pages_by_file["product_architecture.pdf"] == {1, 2, 3}

    def test_loads_markdown_and_text_files(self, tmp_path: Path) -> None:
        (tmp_path / "notes.md").write_text("# Policy\nAll engineers rotate on-call weekly.", encoding="utf-8")
        (tmp_path / "faq.txt").write_text("Support email is support@datheon.example.", encoding="utf-8")

        chunks, stats = load_and_split_documents([tmp_path], chunk_size=200, chunk_overlap=20, base_dir=tmp_path)
        assert stats.raw_pages == 2
        assert len(chunks) == 2
        assert {c.metadata["file_name"] for c in chunks} == {"notes.md", "faq.txt"}

    def test_error_on_missing_or_empty_directory(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            collect_document_paths([tmp_path / "missing.pdf"])

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(ValueError, match="No supported documents"):
            collect_document_paths([empty_dir])
