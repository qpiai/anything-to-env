"""Mode B: taxonomy -> search queries -> URLs -> fetched pages -> raw seeds."""

from __future__ import annotations

import logging
from collections import Counter
from urllib.parse import urlparse

from pydantic import BaseModel

from envfactory.acquisition import chunker
from envfactory.acquisition.crawler import Crawler
from envfactory.acquisition.search_providers import make_provider
from envfactory.refinery.normalize import normalize
from envfactory.schemas import JobSpec, Provenance, SeedRecord, TaxonomyNode, content_id, now

log = logging.getLogger("envfactory.scout")


class Queries(BaseModel):
    queries: list[str]


def plan_queries(llm, goal: str, node: TaxonomyNode, n: int) -> list[str]:
    out = llm.chat_json("generator", "scout", Queries, stage="crawl", goal=goal,
                        node=node.model_dump(), n=n)
    return [q.strip() for q in out.queries if q.strip()][:n]


def crawl(llm, cfg, job: JobSpec, nodes: list[TaxonomyNode], *, seen_urls: set[str],
          page_budget: int) -> list[SeedRecord]:
    provider = make_provider(cfg.search.provider, cfg.search.api_key_env)
    crawler = Crawler()
    urls: list[tuple[str, str]] = []      # (url, node id)
    raw: dict[str, tuple[str, str]] = {}  # url -> (text, title) already fetched by Tavily
    per_domain: Counter = Counter()
    for node in nodes:
        try:
            queries = plan_queries(llm, job.goal, node, cfg.search.queries_per_node)
        except Exception as e:      # noqa: BLE001
            log.warning("scout failed for node %s: %s", node.id, e)
            continue
        for q in queries:
            try:
                results = provider.search(q, cfg.search.results_per_query)
            except Exception as e:  # noqa: BLE001
                log.warning("search failed %r: %s", q, e)
                continue
            for r in results:
                dom = urlparse(r.url).netloc
                if r.url in seen_urls or per_domain[dom] >= cfg.search.per_domain_cap:
                    continue
                seen_urls.add(r.url)
                per_domain[dom] += 1
                urls.append((r.url, node.id))
                if r.raw_content:
                    raw[r.url] = (r.raw_content, r.title)
    urls = urls[:page_budget]
    # Pages the search returned no text for: Tavily Extract; our own fetcher only as a last resort.
    missing = [u for u, _ in urls if u not in raw]
    if missing and hasattr(provider, "extract"):
        try:
            raw.update({u: (t, "") for u, t in provider.extract(missing).items()})
        except Exception as e:      # noqa: BLE001
            log.warning("extract failed: %s", e)
    log.info("scout: %d candidate URLs for %d nodes", len(urls), len(nodes))
    seeds: list[SeedRecord] = []
    for url, node_id in urls:
        if url in raw:
            text, title = raw[url]
            if len(text.split()) < cfg.search.min_words:
                log.info("too short (%d words) %s", len(text.split()), url)
                continue
            page = {"text": text, "title": title or None, "fetched_at": now()}
        else:
            page = crawler.fetch(url, min_words=cfg.search.min_words)
        if not page:
            continue
        text = normalize(page["text"])
        parent = content_id(text)
        parts = chunker.chunk(text, cfg.refinery.chunk_min_tokens, cfg.refinery.chunk_max_tokens)
        for i, part in enumerate(parts):
            seeds.append(SeedRecord(
                id=content_id(part), content=part, modality="text",
                provenance=Provenance(source_type="web_search", uri=url, license="unknown-web",
                                      fetched_at=page["fetched_at"], parent_doc_id=parent,
                                      chunk_idx=i if len(parts) > 1 else None,
                                      title=page.get("title")),
                tags=[node_id]))
    return seeds
