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


def seed_rows(seeds: list[SeedRecord]) -> tuple[list[dict], list[str]]:
    """Rows for a batched seed prompt, and the images to show after it: an image
    seed's text names which attached image(s) are its content."""
    rows, images = [], []
    for i, s in enumerate(seeds):
        text = view(s)
        if s.images:
            first = len(images) + 1
            images += s.images
            nums = ", ".join(f"#{n}" for n in range(first, len(images) + 1))
            text += f"\n[This seed IS attached image {nums} (after the prompt): judge the image.]"
        rows.append({"idx": i, "modality": s.modality, "text": text})
    return rows, images


def score_batch(llm, goal: str, seeds: list[SeedRecord]) -> dict[str, QualityItem]:
    rows, images = seed_rows(seeds)
    out = llm.chat_json("judge", "quality", QualityBatch, stage="refine:quality", goal=goal,
                        seeds=rows, images=images or None, detail=False)
    return {seeds[it.idx].id: it for it in out.items if 0 <= it.idx < len(seeds)}
