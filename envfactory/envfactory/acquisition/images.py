"""Image sources -> image seeds.

An image file is one seed. A PDF page with (almost) no extractable text -- a
scan, a chart, a slide -- is one seed too; PDF pages with real text stay text,
as before. Each image is normalised exactly as the agent will be shown it
(envfactory.imaging.prepare) and kept once, by content hash, under
<runs>/images/<sha>.png, so seeds, tasks and the exported task dirs all point at
the same bytes every model saw.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

log = logging.getLogger("envfactory.images")

IMAGE_FILE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
#: A PDF page with fewer extractable characters than this is treated as an image.
SCANNED_PAGE_CHARS = 200
#: A PDF page this large on either side (17 in, i.e. tabloid / ANSI B and up)
#: is a drawing sheet: an image, whatever text layer CAD put on it.
LARGE_FORMAT_PT = 17 * 72
#: A smaller page is a drawing when it is mostly vector line work: at least
#: this many path objects, and fewer than DRAWING_CHARS_PER_PATH characters of
#: text per path (a schematic, not a report page with a ruled table).
DRAWING_MIN_PATHS = 400
DRAWING_CHARS_PER_PATH = 3.0
#: How much of a drawing page's text layer goes into its seed (a hint for the
#: models that write and check tasks; the agent only gets the image).
MAX_PAGE_TEXT = 12000
#: At most this many image pages are taken from one PDF.
MAX_PDF_IMAGE_PAGES = 40


def store_dir() -> Path:
    if os.environ.get("ENVFACTORY_IMAGES"):
        return Path(os.environ["ENVFACTORY_IMAGES"])
    from envfactory.orchestrator.architect import RUNS

    return RUNS / "images"


def keep(png: bytes) -> Path:
    """Store normalised PNG bytes once; -> their path."""
    sha = hashlib.sha256(png).hexdigest()
    path = store_dir() / f"{sha}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(png)
        tmp.replace(path)
    return path


#: A stored original is at most this many pixels: a 48 x 36 in drawing sheet
#: rendered as Gym renders PDF pages (2 px per point) is about 36 MP.
ORIGINAL_MAX_PIXELS = int(os.environ.get("ENVFACTORY_ORIGINAL_MAX_PIXELS", "40000000"))


def original_png(data: bytes, *, name: str = "image", page: int | None = None) -> bytes:
    """An image (or one PDF page) at FULL resolution, as the agent's `view` tool
    will crop it: upright, RGB, PNG. Only shrunk past ORIGINAL_MAX_PIXELS or the
    size `view` can open (envfactory.imaging.MAX_IMAGE_BYTES). Raises VisionError."""
    import io
    import math

    from envfactory import imaging as gv

    if len(data) > gv.MAX_IMAGE_BYTES and not (data[:5] == b"%PDF-" or name.lower().endswith(".pdf")):
        raise gv.VisionError(f"{name} is {len(data) / 1e6:.1f} MB; images up to "
                             f"{gv.MAX_IMAGE_BYTES // (1024 * 1024)} MB can be opened")
    Image, _ = gv._pil()
    img, _, _ = gv._open(data, name, page)
    img = gv._rgb(img)
    w, h = img.size
    scale = min(1.0, math.sqrt(ORIGINAL_MAX_PIXELS / (w * h)))
    while True:
        im = img if scale >= 1.0 else img.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                                                 Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=False)
        if buf.tell() <= gv.MAX_IMAGE_BYTES or scale < 0.05:
            return buf.getvalue()
        scale *= 0.8


def keep_original(data: bytes, *, name: str = "image", page: int | None = None) -> Path:
    """Store an image at full resolution (see original_png); -> its path. Env
    Factory keeps originals so the agent can zoom into real detail; models are
    shown an overview plus detail tiles (envfactory.vision.views)."""
    return keep(original_png(data, name=name, page=page))


def pdf_pages(data: bytes) -> list[dict]:
    """[{"page": n, "text": ..., "image": bool, "why": ...}] for every page of a
    PDF. A page is an IMAGE page when it is scanned (almost no text layer), a
    large-format drawing sheet, or mostly vector line work: a CAD single-line
    diagram or panel schedule keeps its wiring and layout only as an image."""
    import itertools

    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    doc = pdfium.PdfDocument(data)
    out = []
    for i in range(len(doc)):
        page = doc[i]
        try:
            text = page.get_textpage().get_text_range() or ""
        except Exception:               # noqa: BLE001 -- unreadable text layer: no text
            text = ""
        chars = len(text.strip())
        why = ""
        if chars < SCANNED_PAGE_CHARS:
            why = "scanned"
        elif max(page.get_size()) >= LARGE_FORMAT_PT:
            why = "large-format sheet"
        else:
            try:
                paths = sum(1 for _ in itertools.islice(page.get_objects(
                    filter=(pdfium_c.FPDF_PAGEOBJ_PATH,), max_depth=3), 20000))
            except Exception:           # noqa: BLE001
                paths = 0
            if paths >= DRAWING_MIN_PATHS and chars / paths < DRAWING_CHARS_PER_PATH:
                why = "vector drawing"
        out.append({"page": i + 1, "text": text, "image": bool(why), "why": why})
    return out


def pdf_text_pages(path: Path) -> list[int] | None:
    """1-based numbers of the pages of `path` that are TEXT (not image pages),
    or None when the pages cannot be classified (no pypdfium2, unreadable)."""
    try:
        return [p["page"] for p in pdf_pages(path.read_bytes()) if not p["image"]]
    except Exception:                   # noqa: BLE001
        return None


def image_sources(paths: list[str]) -> dict:
    """What in `paths` (files or folders) Env Factory would turn into IMAGE
    tasks, without rendering anything: {"files": [image file names],
    "pdf_pages": {pdf name: scanned/diagram pages}}. The New Run page asks
    before task generation, so a model that cannot see is warned in time."""
    files: list[str] = []
    image_pages: dict[str, int] = {}

    def look(p: Path) -> None:
        ext = p.suffix.lower()
        if ext in IMAGE_FILE_EXT:
            files.append(p.name)
        elif ext == ".pdf":
            try:
                n = sum(pg["image"] for pg in pdf_pages(p.read_bytes()))
            except Exception:           # noqa: BLE001 -- unreadable, or no pypdfium2
                n = 0
            if n:
                image_pages[p.name] = min(n, MAX_PDF_IMAGE_PAGES)

    for s in paths:
        p = Path(s)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    look(f)
        elif p.is_file():
            look(p)
    return {"files": files, "pdf_pages": image_pages}


#: Words in a goal that say its tasks are about pictures.
VISUAL_GOAL = (r"\b(images?|photos?|photographs?|pictures?|diagrams?|drawings?|charts?|"
               r"screenshots?|scans?|scanned|x-?rays?|blueprints?|schematics?|"
               r"single[- ]line|SLDs?|handwrit\w*|OCR|visual\w*|infographics?|"
               r"floor ?plans?)\b")


def visual_goal_words(goal: str) -> list[str]:
    import re

    return sorted({m.group(0).lower() for m in re.finditer(VISUAL_GOAL, goal or "", re.I)})


def image_docs(path: Path) -> list[dict]:
    """[{"image": <stored full-resolution png>, "title", "text", "page"}] for an image file,
    or for the image pages of a PDF (scanned pages and drawings: see pdf_pages). [] for anything else. Raises VisionError
    when an image file cannot be opened."""
    ext = path.suffix.lower()
    if ext in IMAGE_FILE_EXT:
        stored = keep_original(path.read_bytes(), name=path.name)
        return [{"image": str(stored), "title": path.name, "text": "", "page": None}]
    if ext != ".pdf":
        return []
    data = path.read_bytes()
    try:
        pages = pdf_pages(data)
    except ImportError:
        log.warning("PDF image pages need pypdfium2 (pip install 'envfactory[vision]'): %s", path)
        return []
    docs = []
    for pg in pages:
        if not pg["image"]:
            continue
        if len(docs) >= MAX_PDF_IMAGE_PAGES:
            log.warning("%s: only the first %d image pages are used", path, MAX_PDF_IMAGE_PAGES)
            break
        i = pg["page"]
        stored = keep_original(data, name=path.name, page=i)
        text = pg["text"].strip()
        if len(text) > MAX_PAGE_TEXT:
            text = text[:MAX_PAGE_TEXT] + f"\n...[{len(text) - MAX_PAGE_TEXT} more chars]"
        log.info("%s page %d: image page (%s)", path.name, i, pg["why"])
        docs.append({"image": str(stored), "title": f"{path.name} page {i}",
                     "text": text, "page": i})
    return docs


def seed_text(doc: dict) -> str:
    """A seed's text for an image: what text-only steps (dedup, logs, the UI) see.
    Every model call on the seed is shown the image itself."""
    head = f"[image: {doc['title']}]"
    return head + (f"\nText found on it:\n{doc['text']}" if doc.get("text") else "")
