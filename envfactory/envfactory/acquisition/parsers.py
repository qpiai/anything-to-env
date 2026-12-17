"""Per-format parsers: a file or URL -> list of (text, modality, title) documents.
CSV/JSONL give one document per row (or per small group of rows)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

TEXT_EXT = {".txt", ".md", ".rst", ".markdown", ".tex", ".log", ".yaml", ".yml", ".toml", ".ini"}
CODE_EXT = {".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cpp", ".h", ".rb", ".sh", ".sql"}
QA_Q = ("question", "prompt", "query", "input", "problem", "instruction")
QA_A = ("answer", "response", "output", "solution", "target", "expected", "label")
ROW_GROUP_MIN_CHARS = 300


def html_to_text(html: str, url: str | None = None) -> tuple[str, str | None]:
    import trafilatura
    text = trafilatura.extract(html, url=url, include_tables=True, include_comments=False,
                               favor_recall=True) or ""
    title = None
    try:
        meta = trafilatura.extract_metadata(html)
        title = meta.title if meta else None
    except Exception:       # noqa: BLE001
        pass
    return text, title


def pdf_to_text(path: Path, pages: list[int] | None = None) -> str:
    """The text of a PDF; `pages` (1-based) limits it to those pages."""
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    keep = None if pages is None else set(pages)
    return "\n\n".join((p.extract_text() or "") for i, p in enumerate(reader.pages, start=1)
                        if keep is None or i in keep)


def _qa_fields(row: dict) -> tuple[str, str] | None:
    low = {k.lower(): v for k, v in row.items()}
    q = next((str(low[k]) for k in QA_Q if low.get(k)), None)
    a = next((str(low[k]) for k in QA_A if low.get(k) not in (None, "")), None)
    return (q, a) if q and a else None


def _rows_to_docs(rows: list[dict], name: str) -> list[tuple[str, str, str]]:
    docs: list[tuple[str, str, str]] = []
    group: list[dict] = []
    for i, row in enumerate(rows):
        qa = _qa_fields(row)
        if qa:
            docs.append((f"QUESTION: {qa[0]}\nANSWER: {qa[1]}", "qa_pair", f"{name}#row{i}"))
            continue
        group.append(row)
        if len(json.dumps(group)) >= ROW_GROUP_MIN_CHARS:
            docs.append((json.dumps(group, ensure_ascii=False, indent=1), "table", f"{name}#rows"))
            group = []
    if group:
        docs.append((json.dumps(group, ensure_ascii=False, indent=1), "table", f"{name}#rows"))
    return docs


def parse_file(path: Path) -> list[tuple[str, str, str]]:
    """-> [(text, modality, title)]"""
    ext = path.suffix.lower()
    if ext == ".pdf":
        # Image pages (scans, drawing sheets) become image seeds with their text
        # attached (acquisition.images); only the text pages are read as text.
        from envfactory.acquisition.images import pdf_text_pages

        pages = pdf_text_pages(path)
        if pages == []:
            return []
        return [(pdf_to_text(path, pages), "text", path.name)]
    raw = path.read_text(errors="replace")
    if ext in (".html", ".htm"):
        text, title = html_to_text(raw)
        return [(text, "text", title or path.name)]
    if ext == ".csv":
        rows = list(csv.DictReader(io.StringIO(raw)))
        # A small table is one seed (a dataset to analyse); a big one is rows.
        if len(raw) <= 6000 and not any(_qa_fields(r) for r in rows[:3]):
            return [(f"CSV file {path.name}:\n{raw}", "table", path.name)]
        return _rows_to_docs(rows, path.name)
    if ext == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        return _rows_to_docs([r for r in rows if isinstance(r, dict)], path.name)
    if ext == ".json":
        data = json.loads(raw)
        if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
            return _rows_to_docs(data, path.name)
        return [(json.dumps(data, indent=1), "other", path.name)]
    if ext in CODE_EXT:
        return [(f"# file: {path.name}\n{raw}", "code", path.name)]
    if ext in TEXT_EXT or not ext:
        return [(raw, "text", path.name)]
    return []
