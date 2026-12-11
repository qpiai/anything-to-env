"""LLM quality score (1-5) for seeds, batched. Cheap heuristics run before this."""

from __future__ import annotations

from pydantic import BaseModel

from envfactory.schemas import SeedRecord

SEED_VIEW_CHARS = 3500


class QualityItem(BaseModel):
    idx: int
    score: int
    reason: str


class QualityBatch(BaseModel):
    items: list[QualityItem]


def view(seed: SeedRecord, limit: int = SEED_VIEW_CHARS) -> str:
    c = seed.content
    return c if len(c) <= limit else c[:limit] + f"\n...[{len(c) - limit} more chars]"


def score_batch(llm, goal: str, seeds: list[SeedRecord]) -> dict[str, QualityItem]:
    out = llm.chat_json("judge", "quality", QualityBatch, stage="refine:quality", goal=goal,
                        seeds=[{"idx": i, "modality": s.modality, "text": view(s)}
                               for i, s in enumerate(seeds)])
    return {seeds[it.idx].id: it for it in out.items if 0 <= it.idx < len(seeds)}
