"""Sandboxed local file reader tool for LangChain."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field

_DEFAULT_MAX_CHARS = 12000
_IGNORED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}


def _get_workspace_root() -> Path:
    configured = os.getenv("WORKSPACE_ROOT", ".").strip() or "."
    return Path(configured).resolve()


def _resolve_safe_path(requested_path: str, workspace_root: Path) -> Path:
    candidate = Path(requested_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (workspace_root / candidate).resolve()
    try:
        resolved.relative_to(workspace_root)
    except ValueError as exc:
        raise PermissionError(
            f"Access denied: '{requested_path}' resolves outside workspace root '{workspace_root}'."
        ) from exc
    return resolved


def read_local_file_content(
    file_path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    max_chars: int = _DEFAULT_MAX_CHARS,
    workspace_root: Path | None = None,
) -> str:
    """Read a local file or list directory contents safely within the workspace root."""
    root = workspace_root.resolve() if workspace_root else _get_workspace_root()
    cleaned_path = (file_path or ".").strip()

    try:
        target = _resolve_safe_path(cleaned_path, root)
    except PermissionError as exc:
        return f"File Reader Error: {exc}"

    if not target.exists():
        return f"File Reader Error: Path '{cleaned_path}' does not exist."

    if target.is_dir():
        entries: list[str] = []
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if item.name in _IGNORED_DIRS:
                continue
            rel = item.relative_to(root).as_posix()
            if item.is_dir():
                entries.append(f"[DIR]  {rel}/")
            else:
                entries.append(f"[FILE] {rel} ({item.stat().st_size} bytes)")
        if not entries:
            return f"Directory '{cleaned_path}' is empty."
        return f"Directory listing for '{target.relative_to(root).as_posix() or '.'}':\n" + "\n".join(entries)

    suffix = target.suffix.lower()
    if suffix == ".docx":
        try:
            import docx  # type: ignore

            doc = docx.Document(str(target))
            raw_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as exc:
            return f"File Reader Error: Failed to read .docx file '{cleaned_path}': {exc}"
    else:
        try:
            raw_text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"File Reader Error: Unable to read '{cleaned_path}': {exc}"

    lines = raw_text.splitlines()
    total_lines = len(lines)
    if start_line is not None or end_line is not None:
        s_idx = max((start_line or 1) - 1, 0)
        e_idx = min(end_line or total_lines, total_lines)
        if s_idx >= e_idx:
            return f"File Reader Error: Invalid line range {start_line}-{end_line} for {total_lines}-line file."
        selected = lines[s_idx:e_idx]
        numbered = [f"{i}: {line}" for i, line in enumerate(selected, start=s_idx + 1)]
        content = "\n".join(numbered)
        header = f"File: {target.relative_to(root).as_posix()} (lines {s_idx + 1}-{e_idx} of {total_lines})"
    else:
        content = raw_text
        header = f"File: {target.relative_to(root).as_posix()} ({total_lines} lines, {len(raw_text)} chars)"

    if len(content) > max_chars:
        content = content[:max_chars] + f"\n... [truncated after {max_chars} chars; pass start_line/end_line to read more]"

    return f"{header}\n---\n{content}"


class FileReaderInput(BaseModel):
    file_path: str = Field(
        description=(
            "Relative path (within workspace) to a file to read or directory to list. "
            "Use '.' or 'data' to list files if you do not know the exact filename."
        )
    )
    start_line: int | None = Field(
        default=None,
        description="Optional 1-based starting line number for partial reads.",
    )
    end_line: int | None = Field(
        default=None,
        description="Optional 1-based inclusive ending line number for partial reads.",
    )


@tool("local_file_reader", args_schema=FileReaderInput)
def local_file_reader(
    file_path: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Read local workspace files (CSV, Markdown, TXT, JSON, Python, DOCX) or list workspace directories."""
    return read_local_file_content(file_path=file_path, start_line=start_line, end_line=end_line)
