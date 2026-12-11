"""Taskability judge: can this seed support a task whose result can be verified,
and with which verifier types? Batched; also tags seeds to taxonomy nodes
(tagger.py) in the same pass to halve the calls."""

from __future__ import annotations

from pydantic import BaseModel

from envfactory.refinery.quality import view
from envfactory.schemas import SeedRecord, TaxonomyNode


class TaskabilityItem(BaseModel):
    idx: int
    taskable: bool
    verifier_types: list[str] = []
    task_idea: str = ""
    reason: str = ""
    tags: list[str] = []


class TaskabilityBatch(BaseModel):
    items: list[TaskabilityItem]


def judge_batch(llm, goal: str, taxonomy: list[TaxonomyNode], allowed: list[str],
                seeds: list[SeedRecord]) -> dict[str, TaskabilityItem]:
    out = llm.chat_json("judge", "taskability", TaskabilityBatch, stage="refine:taskability",
                        goal=goal, allowed=allowed,
                        taxonomy=[{"id": n.id, "name": n.name, "description": n.description}
                                  for n in taxonomy],
                        seeds=[{"idx": i, "modality": s.modality, "text": view(s)}
                               for i, s in enumerate(seeds)])
    valid_ids = {n.id for n in taxonomy}
    res = {}
    for it in out.items:
        if 0 <= it.idx < len(seeds):
            it.verifier_types = [v for v in it.verifier_types if v in allowed]
            it.tags = [t for t in it.tags if t in valid_ids][:3]
            if it.taskable and not it.verifier_types:
                it.taskable, it.reason = False, (it.reason + " (no allowed verifier type)").strip()
            res[seeds[it.idx].id] = it
    return res
