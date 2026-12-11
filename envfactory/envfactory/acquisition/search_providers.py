"""Web search behind one interface. Tavily is implemented; Brave and SerpAPI are
small adapters on the same interface. Fails loudly when the key is missing."""

from __future__ import annotations

import re

import os
from dataclasses import dataclass

import httpx


@dataclass
class SearchResult:
    url: str
    title: str = ""
    snippet: str = ""
    #: Full page text when Tavily already fetched it -- then we never hit the site.
    raw_content: str = ""


class SearchProvider:
    name = "base"

    def search(self, query: str, n: int = 5) -> list[SearchResult]:
        raise NotImplementedError


def _key(env: str, provider: str) -> str:
    key = os.environ.get(env, "").strip()
    if not key:
        raise SystemExit(f"Mode B (web) needs a {provider} API key: set {env} in .env")
    return key


class Tavily(SearchProvider):
    """Tavily does the crawling: search returns each page's text (include_raw_content),
    extract fetches given URLs, crawl walks a site. No direct fetches from us, so
    sites that block bots are not a problem."""
    name = "tavily"

    def __init__(self, key_env: str = "TAVILY_API_KEY"):
        from tavily import TavilyClient
        self.client = TavilyClient(_key(key_env, "Tavily"))

    def search(self, query: str, n: int = 5) -> list[SearchResult]:
        data = self.client.search(query, search_depth="advanced", max_results=n,
                                  include_raw_content="markdown",
                                  exclude_domains=["youtube.com", "tiktok.com", "instagram.com", "facebook.com"])
        return [SearchResult(x["url"], x.get("title") or "", x.get("content") or "",
                             x.get("raw_content") or "")
                for x in data.get("results", [])]

    def extract(self, urls: list[str]) -> dict[str, str]:
        """{url: page text}, 20 URLs per call."""
        out: dict[str, str] = {}
        for i in range(0, len(urls), 20):
            data = self.client.extract(urls[i:i + 20], extract_depth="advanced", format="markdown")
            out.update({x["url"]: x["raw_content"] for x in data.get("results", []) if x.get("raw_content")})
        return out

    def crawl(self, url: str, *, limit: int = 10, max_depth: int = 2, max_breadth: int = 10,
              instructions: str | None = None) -> list[SearchResult]:
        """Walk a site from `url` (Tavily Crawl): every page with its text."""
        # Stay on the source's own site: a source URL means that site, not whatever it links to.
        from urllib.parse import urlparse
        host = re.escape(urlparse(url).netloc.removeprefix("www."))
        data = self.client.crawl(url=url, limit=limit, max_depth=max_depth, max_breadth=max_breadth,
                                 extract_depth="advanced", format="markdown",
                                 instructions=instructions or None, allow_external=False,
                                 select_domains=[rf"^(www\.)?{host}$"])
        return [SearchResult(x["url"], "", "", x.get("raw_content") or "")
                for x in data.get("results", []) if x.get("raw_content")]


class Brave(SearchProvider):
    name = "brave"

    def __init__(self, key_env: str = "BRAVE_API_KEY"):
        self.key = _key(key_env, "Brave")

    def search(self, query: str, n: int = 5) -> list[SearchResult]:
        r = httpx.get("https://api.search.brave.com/res/v1/web/search", timeout=30,
                      params={"q": query, "count": n},
                      headers={"X-Subscription-Token": self.key, "Accept": "application/json"})
        r.raise_for_status()
        return [SearchResult(x["url"], x.get("title", ""), x.get("description", ""))
                for x in r.json().get("web", {}).get("results", [])]


class SerpAPI(SearchProvider):
    name = "serpapi"

    def __init__(self, key_env: str = "SERPAPI_API_KEY"):
        self.key = _key(key_env, "SerpAPI")

    def search(self, query: str, n: int = 5) -> list[SearchResult]:
        r = httpx.get("https://serpapi.com/search.json", timeout=30,
                      params={"q": query, "num": n, "api_key": self.key})
        r.raise_for_status()
        return [SearchResult(x["link"], x.get("title", ""), x.get("snippet", ""))
                for x in r.json().get("organic_results", [])]


def make_provider(name: str, key_env: str | None = None) -> SearchProvider:
    classes = {"tavily": Tavily, "brave": Brave, "serpapi": SerpAPI}
    if name not in classes:
        raise SystemExit(f"unknown search provider {name!r} (tavily | brave | serpapi)")
    defaults = {"tavily": "TAVILY_API_KEY", "brave": "BRAVE_API_KEY", "serpapi": "SERPAPI_API_KEY"}
    env = key_env if (key_env and name == "tavily") else defaults[name]
    return classes[name](env)
