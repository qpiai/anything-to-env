"""Goal analyst (LLM, generator): goal (+ a data sample) -> capability taxonomy."""

from __future__ import annotations

import random
import re

from pydantic import BaseModel

from envfactory.refinery.quality import view
from envfactory.schemas import SeedRecord, TaxonomyNode


class AnalystOut(BaseModel):
    taxonomy: list[TaxonomyNode]
    allowed_verifier_types: list[str] = []
    notes: str = ""


def analyze(llm, goal: str, seeds: list[SeedRecord], allowed: list[str], refs=None) -> AnalystOut:
    """`refs`: the user's reference examples (envfactory/references.py), if any."""
    sample = random.Random(goal).sample(seeds, min(20, len(seeds))) if seeds else []
    extra = {"images": refs.images} if refs and refs.images else {}
    out = llm.chat_json("generator", "goal_analyst", AnalystOut, stage="analyze",
                        goal=goal + (refs.block() if refs else ""), **extra,
                        allowed=allowed, min_nodes=5 if seeds else 5, max_nodes=12 if seeds else 10,
                        samples=[{"modality": s.modality, "source": s.provenance.title or s.provenance.uri,
                                  "text": view(s, 1200)} for s in sample])
    seen = set()
    nodes = []
    for n in out.taxonomy:
        n.id = re.sub(r"[^a-z0-9_]+", "_", n.id.lower()).strip("_")[:40] or f"node{len(nodes)}"
        if n.id in seen:
            continue
        seen.add(n.id)
        nodes.append(n)
    total = sum(max(0.0, n.target_share) for n in nodes) or 1.0
    for n in nodes:
        n.target_share = round(max(0.0, n.target_share) / total, 4) if total else 1 / len(nodes)
    out.taxonomy = nodes
    out.allowed_verifier_types = [v for v in out.allowed_verifier_types if v in allowed] or allowed
    return out
