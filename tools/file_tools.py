"""Safe, structured file-system tools for the LLM File Assistant."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import os

from docx import Document
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def _safe_path(filepath: str) -> Path:
    """Resolve a path and prevent access outside the project workspace."""
    candidate = Path(filepath).expanduser()
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    resolved = candidate.resolve()
    root = BASE_DIR.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PermissionError("Path is outside the project workspace.") from exc
    return resolved


def _metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "name": path.name,
        "filepath": str(path),
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_date": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def _extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    if ext == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if ext == ".docx":
        document = Document(str(path))
        paragraphs = [p.text for p in document.paragraphs if p.text]
        for table in document.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(paragraphs)
    raise ValueError(f"Unsupported file type: {ext or '(no extension)'}")


def read_file(filepath: str) -> dict:
    """Extract text and metadata from a PDF, TXT, or DOCX file."""
    try:
        path = _safe_path(filepath)
        if not path.exists():
            return {"success": False, "error": "File not found", "filepath": str(path)}
        if not path.is_file():
            return {"success": False, "error": "Path is not a file", "filepath": str(path)}
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return {"success": False, "error": f"Unsupported file type: {path.suffix}", "filepath": str(path)}
        return {"success": True, "content": _extract_text(path), "metadata": _metadata(path)}
    except (PermissionError, OSError, ValueError) as exc:
        return {"success": False, "error": str(exc), "filepath": filepath}
    except Exception as exc:  # Covers malformed/corrupt documents from parsers.
        return {"success": False, "error": f"Could not read document: {exc}", "filepath": filepath}


def list_files(directory: str, extension: str | None = None) -> list:
    """List supported resume files and their metadata in a directory."""
    try:
        path = _safe_path(directory)
        if not path.exists() or not path.is_dir():
            return [{"success": False, "error": "Directory not found or is not a directory", "directory": str(path)}]
        normalized = None
        if extension:
            normalized = extension.lower().strip()
            if not normalized.startswith("."):
                normalized = "." + normalized
        results = []
        for item in sorted(path.iterdir(), key=lambda p: p.name.lower()):
            if item.is_file() and (normalized is None or item.suffix.lower() == normalized):
                if item.suffix.lower() in SUPPORTED_EXTENSIONS:
                    results.append(_metadata(item))
        return results
    except (PermissionError, OSError, ValueError) as exc:
        return [{"success": False, "error": str(exc), "directory": directory}]


def write_file(filepath: str, content: str) -> dict:
    """Write UTF-8 text, creating parent directories when necessary."""
    try:
        path = _safe_path(filepath)
        report_dir = (BASE_DIR / "reports").resolve()

        if not path.is_relative_to(report_dir):
            return {"success": False, "error": "Writing is permitted only inside reports/."}


        if path.suffix.lower() not in {".txt", ".md", ".csv", ".json"}:
            return {"success": False, "error": "Output must use .txt, .md, .csv, or .json extension", "filepath": str(path)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return {"success": True, "message": "File written successfully", "metadata": _metadata(path)}
    except (PermissionError, OSError, ValueError) as exc:
        return {"success": False, "error": str(exc), "filepath": filepath}


def search_in_file(filepath: str, keyword: str) -> dict:
    """Find case-insensitive occurrences and return snippets around each match."""
    if not keyword or not keyword.strip():
        return {"success": False, "error": "Keyword must not be empty", "matches": [], "total_matches": 0}
    result = read_file(filepath)
    if not result.get("success"):
        return {"success": False, "error": result.get("error", "Unable to read file"), "matches": [], "total_matches": 0}
    content = result["content"]
    lower_content, needle = content.lower(), keyword.lower()
    matches = []
    start = 0
    while (index := lower_content.find(needle, start)) != -1:
        left, right = max(0, index - 80), min(len(content), index + len(keyword) + 80)
        matches.append({"position": index, "context": content[left:right].replace("\n", " ")})
        start = index + max(1, len(needle))
    return {"success": True, "filepath": result["metadata"]["filepath"], "keyword": keyword,
            "total_matches": len(matches), "matches": matches}
