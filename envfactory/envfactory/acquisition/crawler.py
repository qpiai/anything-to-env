"""Plain-HTTP fetcher: robots.txt, 1 req/s per domain, 15 s timeout, html -> text.
Follows no links (POC)."""

from __future__ import annotations

import logging
import os
import threading
import time
import urllib.robotparser
from urllib.parse import urlparse

import httpx

from envfactory.acquisition.parsers import html_to_text
from envfactory.schemas import now

log = logging.getLogger("envfactory.crawler")
# Some sites (e.g. Wikipedia) refuse user agents without a project URL / contact.
# Set ENVFACTORY_USER_AGENT to your own (we never add personal details ourselves).
UA = os.environ.get("ENVFACTORY_USER_AGENT") or \
    "EnvFactoryBot/0.1 (research crawler; respects robots.txt) python-httpx/0.27"


class Crawler:
    def __init__(self, delay_s: float = 1.0, timeout_s: float = 15.0):
        self.delay_s, self.timeout_s = delay_s, timeout_s
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self.http = httpx.Client(timeout=timeout_s, follow_redirects=True,
                                 headers={"User-Agent": UA})

    def allowed(self, url: str) -> bool:
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.http.get(base + "/robots.txt")
                if r.status_code >= 400:
                    rp = None       # no robots.txt -> allowed
                else:
                    rp.parse(r.text.splitlines())
            except httpx.HTTPError:
                rp = None
            self._robots[base] = rp
        rp = self._robots[base]
        return True if rp is None else rp.can_fetch(UA, url)

    def _throttle(self, domain: str) -> None:
        with self._lock:
            wait = self._last.get(domain, 0) + self.delay_s - time.monotonic()
            self._last[domain] = time.monotonic() + max(0, wait)
        if wait > 0:
            time.sleep(wait)

    def fetch(self, url: str, min_words: int = 200) -> dict | None:
        """{'url','text','title','fetched_at'} or None (with the reason logged)."""
        if not self.allowed(url):
            log.info("robots.txt disallows %s", url)
            return None
        self._throttle(urlparse(url).netloc)
        try:
            r = self.http.get(url)
        except httpx.HTTPError as e:
            log.info("fetch failed %s: %s", url, e)
            return None
        if r.status_code >= 400:
            log.info("HTTP %s for %s", r.status_code, url)
            return None
        ctype = r.headers.get("content-type", "")
        if "pdf" in ctype:
            import io

            from pypdf import PdfReader
            text = "\n\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(r.content)).pages)
            title = None
        else:
            text, title = html_to_text(r.text, url=url)
        if len(text.split()) < min_words:
            log.info("too short (%d words) %s", len(text.split()), url)
            return None
        return {"url": url, "text": text, "title": title, "fetched_at": now()}
