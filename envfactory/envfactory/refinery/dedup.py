"""Exact (sha256) and near (MinHash on character 7-grams + LSH) dedup. Shared by
the refinery (seeds) and QA (tasks vs registry and eval sets)."""

from __future__ import annotations

import hashlib
import re

from datasketch import MinHash, MinHashLSH

NUM_PERM = 128


def norm_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def sha(text: str) -> str:
    return hashlib.sha256(norm_for_hash(text).encode()).hexdigest()


def minhash(text: str, k: int = 7) -> MinHash:
    t = norm_for_hash(text)
    m = MinHash(num_perm=NUM_PERM)
    if len(t) < k:
        m.update(t.encode())
        return m
    for i in range(len(t) - k + 1):
        m.update(t[i:i + k].encode())
    return m


def jaccard(a: str, b: str) -> float:
    return minhash(a).jaccard(minhash(b))


class NearDupIndex:
    """Insert texts; `query(text)` returns (best_key, estimated_jaccard) above threshold."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
        self.hashes: dict[str, MinHash] = {}

    def query(self, text: str) -> tuple[str | None, float]:
        m = minhash(text)
        best, score = None, 0.0
        for key in self.lsh.query(m):
            j = m.jaccard(self.hashes[key])
            if j > score:
                best, score = key, j
        return (best, score) if score >= self.threshold else (None, score)

    def add(self, key: str, text: str) -> None:
        if key in self.hashes:
            return
        m = minhash(text)
        self.hashes[key] = m
        self.lsh.insert(key, m)


def ngram_overlap(needle: str, haystack: str, n: int = 8) -> float:
    """Fraction of `needle`'s word n-grams that appear in `haystack` (leak check)."""
    nw, hw = norm_for_hash(needle).split(), norm_for_hash(haystack).split()
    if len(nw) < n:
        return 1.0 if norm_for_hash(needle) and norm_for_hash(needle) in norm_for_hash(haystack) else 0.0
    grams = {tuple(nw[i:i + n]) for i in range(len(nw) - n + 1)}
    hay = {tuple(hw[i:i + n]) for i in range(len(hw) - n + 1)}
    return len(grams & hay) / max(1, len(grams))
