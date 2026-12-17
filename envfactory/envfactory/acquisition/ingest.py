"""Mode A: local files/folders and URLs -> raw SeedRecords."""

from __future__ import annotations

import logging
from pathlib import Path

from envfactory.acquisition import chunker, images, parsers
from envfactory.refinery.normalize import normalize
from envfactory.schemas import Provenance, SeedRecord, content_id

log = logging.getLogger("envfactory.ingest")


def _seeds_from_doc(text: str, modality: str, prov: dict, min_tok: int, max_tok: int) -> list[SeedRecord]:
    text = normalize(text)
    if not text:
        return []
    parent = content_id(text)
    parts = [text] if modality in ("qa_pair", "table", "code") else chunker.chunk(text, min_tok, max_tok)
    out = []
    for i, part in enumerate(parts):
        out.append(SeedRecord(
            id=content_id(part), content=part, modality=modality,  # type: ignore[arg-type]
            provenance=Provenance(**prov, parent_doc_id=parent,
                                  chunk_idx=i if len(parts) > 1 else None)))
    return out


def _image_seeds(path: Path) -> list[SeedRecord]:
    """One seed per image file / scanned PDF page; its id is the image's hash."""
    out = []
    for doc in images.image_docs(path):
        sha = Path(doc["image"]).stem
        out.append(SeedRecord(
            id=content_id("image", sha), content=images.seed_text(doc), modality="image",
            images=[doc["image"]],
            provenance=Provenance(source_type="file", uri=str(path.resolve()), license=None,
                                  title=doc["title"], chunk_idx=doc["page"])))
    return out


def _tavily_crawl(url: str, crawl: dict | None) -> list[dict]:
    """A URL source via Tavily: crawl the site from it (crawl.limit pages; limit 1 =
    just this page, via Extract). [] when there is no key or Tavily fails."""
    import os
    if not os.environ.get("TAVILY_API_KEY", "").strip():
        return []
    crawl = crawl or {}
    try:
        from envfactory.acquisition.search_providers import Tavily
        tv = Tavily()
        if int(crawl.get("limit", 1)) <= 1:
            text = tv.extract([url]).get(url)
            return [{"url": url, "text": text}] if text else []
        return [{"url": r.url, "text": r.raw_content}
                for r in tv.crawl(url, limit=int(crawl["limit"]), max_depth=int(crawl.get("max_depth", 2)),
                                  max_breadth=int(crawl.get("max_breadth", 10)),
                                  instructions=crawl.get("instructions"))]
    except Exception as e:      # noqa: BLE001
        log.warning("Tavily failed for %s: %s", url, e)
        return []


def ingest(sources: list[str], *, min_tokens: int = 300, max_tokens: int = 1200,
           crawler=None, crawl: dict | None = None) -> list[SeedRecord]:
    seeds: list[SeedRecord] = []
    for src in sources:
        if src.startswith(("http://", "https://")):
            pages = _tavily_crawl(src, crawl)
            if not pages:
                if crawler is None:
                    from envfactory.acquisition.crawler import Crawler
                    crawler = Crawler()
                page = crawler.fetch(src, min_words=0)
                pages = [page] if page else []
            if not pages:
                log.warning("could not fetch %s", src)
            for page in pages:
                seeds += _seeds_from_doc(page["text"], "text",
                                         {"source_type": "url", "uri": page["url"], "license": "unknown-web",
                                          "title": page.get("title")}, min_tokens, max_tokens)
            continue
        path = Path(src).expanduser()
        if not path.exists():
            raise SystemExit(f"source not found: {src}")
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file()
                                                     and not p.name.startswith("."))
        for f in files:
            try:
                seeds += _image_seeds(f)
            except Exception as e:      # noqa: BLE001 -- one bad image must not stop ingest
                log.warning("could not read images from %s: %s", f, e)
            if f.suffix.lower() in images.IMAGE_FILE_EXT:
                continue
            try:
                docs = parsers.parse_file(f)
            except Exception as e:      # noqa: BLE001 -- one bad file must not stop ingest
                log.warning("could not parse %s: %s", f, e)
                continue
            for text, modality, title in docs:
                seeds += _seeds_from_doc(text, modality,
                                         {"source_type": "file", "uri": str(f.resolve()),
                                          "license": None, "title": title}, min_tokens, max_tokens)
    # Same content from two places -> keep the first id (exact dedup happens in refinery too).
    uniq: dict[str, SeedRecord] = {}
    for s in seeds:
        uniq.setdefault(s.id, s)
    return list(uniq.values())
