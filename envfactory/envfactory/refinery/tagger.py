"""Taxonomy tagging. The LLM tagging happens inside the taskability batch call
(taskability.py) to save calls; this module holds the fallback used when a seed
came back with no valid tag."""

from __future__ import annotations

import re

from envfactory.schemas import SeedRecord, TaxonomyNode


def keyword_tag(seed: SeedRecord, taxonomy: list[TaxonomyNode]) -> list[str]:
    """Best-overlap node by words of the node's name+description (deterministic)."""
    words = set(re.findall(r"[a-z]{4,}", seed.content.lower()))
    best, score = None, 0
    for n in taxonomy:
        nw = set(re.findall(r"[a-z]{4,}", f"{n.name} {n.description}".lower()))
        s = len(words & nw)
        if s > score:
            best, score = n.id, s
    return [best] if best else ([taxonomy[0].id] if taxonomy else [])
