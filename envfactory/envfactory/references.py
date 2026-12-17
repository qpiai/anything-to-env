"""Reference examples: what the user says the tasks should LOOK like.

Separate from sources (the material tasks are built from), the user can give
examples -- images, PDFs, text, JSON/JSONL, code -- and a note ("each task is a
photo of a receipt and asks for the total"). The models that plan the batch
(goal analyst), pick task ideas (designer) and write each task (author) are
shown them, told to match their form, input type, style and difficulty, and
never to copy them or their answers.

Kept as <tasks_dir>/references.json so every later batch the training agent
adds, and the test set, are built to the same examples:

    {"files": [<abs path>...], "note": "..."}
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("envfactory.references")

FILE_NAME = "references.json"
MAX_FILES = 12
MAX_IMAGES = 6
MAX_TEXT_PER_FILE = 3000
MAX_TEXT = 12000
MAX_PDF_PAGES = 3


@dataclass
class References:
    note: str = ""
    text: str = ""                       # excerpts of the text examples
    images: list[str] = field(default_factory=list)   # stored PNG paths
    names: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.note or self.text or self.images)

    def block(self, n_task_images: int = 0) -> str:
        """The text every planning/writing prompt gets, after the goal."""
        if not self:
            return ""
        parts = ["\n\nREFERENCE EXAMPLES FROM THE USER -- what the tasks should look like. "
                 "Match their form: the kind of input (e.g. an image, a document page, a table), "
                 "the question style, the answer format and the difficulty. Do NOT copy them, "
                 "their wording or their answers; every fact must come from the source material."]
        if self.note:
            parts.append(f"The user's description: {self.note.strip()}")
        if self.text:
            parts.append("Example content:\n" + self.text)
        if self.images:
            first = n_task_images + 1
            last = n_task_images + len(self.images)
            which = f"#{first}" if first == last else f"#{first} to #{last}"
            parts.append(f"Attached image(s) {which} are reference examples only -- they are "
                         "NOT part of any task and the agent never sees them.")
        return "\n".join(parts)


def _text_of(path: Path) -> str:
    from envfactory.acquisition import parsers

    docs = parsers.parse_file(path)
    text = "\n\n".join(t for t, _, _ in docs)
    if len(text) > MAX_TEXT_PER_FILE:
        text = text[:MAX_TEXT_PER_FILE] + f"\n...[{len(text) - MAX_TEXT_PER_FILE} more chars]"
    return text


def _pdf_pages(path: Path, room: int) -> list[str]:
    from envfactory.acquisition.images import keep
    from envfactory.imaging import prepare

    data = path.read_bytes()
    out = []
    for page in range(1, MAX_PDF_PAGES + 1):
        if len(out) >= room:
            break
        try:
            out.append(str(keep(prepare(data, name=path.name, page=page).png)))
        except Exception:               # noqa: BLE001 -- past the last page, or unreadable
            break
    return out


def load(files: list[str], note: str = "") -> References:
    """Read the examples once: text excerpts, and images normalised as the
    agent would see them. A file that cannot be read is skipped with a warning."""
    from envfactory.acquisition.images import IMAGE_FILE_EXT, keep
    from envfactory.imaging import prepare

    refs = References(note=(note or "").strip())
    texts: list[str] = []
    for f in files[:MAX_FILES]:
        path = Path(f)
        room = MAX_IMAGES - len(refs.images)
        try:
            ext = path.suffix.lower()
            if ext in IMAGE_FILE_EXT:
                if room > 0:
                    refs.images.append(str(keep(prepare(path.read_bytes(), name=path.name).png)))
            elif ext == ".pdf":
                text = ""
                try:
                    text = _text_of(path)
                except Exception:       # noqa: BLE001 -- a scan: its pages are the example
                    pass
                if text.strip():
                    texts.append(f"=== {path.name} ===\n{text}")
                if room > 0:
                    refs.images += _pdf_pages(path, room)
            else:
                text = _text_of(path)
                if text.strip():
                    texts.append(f"=== {path.name} ===\n{text}")
            refs.names.append(path.name)
        except Exception as e:          # noqa: BLE001 -- one bad example must not stop a run
            log.warning("reference example %s skipped: %s", path, e)
    joined = "\n\n".join(texts)
    refs.text = joined if len(joined) <= MAX_TEXT else joined[:MAX_TEXT] + "\n...[truncated]"
    return refs


def save(tasks_dir: Path | str, files: list[str], note: str = "") -> Path | None:
    """Write <tasks_dir>/references.json; None (nothing written) when empty."""
    if not files and not (note or "").strip():
        return None
    path = Path(tasks_dir) / FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"files": [str(Path(f).resolve()) for f in files],
                                "note": note or ""}, indent=1))
    return path


def saved_for(tasks_dir: Path | str) -> tuple[list[str], str]:
    """(files, note) saved for a task set; a test set (<dir>_test) uses its
    training set's. ([], "") when there are none."""
    d = Path(tasks_dir)
    for cand in (d, d.with_name(d.name[:-5]) if d.name.endswith("_test") else None):
        if cand is not None and (cand / FILE_NAME).is_file():
            try:
                data = json.loads((cand / FILE_NAME).read_text())
                return [str(f) for f in data.get("files") or []], str(data.get("note") or "")
            except (OSError, ValueError) as e:
                log.warning("%s unreadable: %s", cand / FILE_NAME, e)
    return [], ""
