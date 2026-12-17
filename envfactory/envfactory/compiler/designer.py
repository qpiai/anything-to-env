"""Designer (LLM, generator): seed -> 1..k task proposals, with diversity knobs."""

from __future__ import annotations

import random
from typing import Literal

from pydantic import BaseModel

from envfactory.schemas import SeedRecord
from envfactory.vision import seed_text, with_refs

STYLES = ["direct question", "request from a manager", "scenario / case to resolve",
          "bug report or complaint to investigate", "decision with justification",
          "comparison of two situations"]
SPECIFICITY = ["fully specified", "requires inference from the material"]
LENGTH = ["short", "medium", "long"]


class Proposal(BaseModel):
    verifier_type: Literal["exact_answer", "rubric", "execution"]
    workspace: Literal["source_document", "none", "custom"] = "source_document"
    brief: str
    why_verifiable: str = ""
    style: str = ""


class Proposals(BaseModel):
    proposals: list[Proposal]


def knobs(seed_id: str, n: int) -> list[dict]:
    rng = random.Random(seed_id)       # deterministic per seed: reruns hit the cache
    return [{"style": rng.choice(STYLES), "specificity": rng.choice(SPECIFICITY),
             "length": rng.choice(LENGTH)} for _ in range(n)]


def design(llm, goal: str, seed: SeedRecord, n: int, allowed: list[str], *, round_no: int = 0,
           avoid: list[str] | None = None, refs=None) -> list[Proposal]:
    tk = seed.taskability or {}
    vtypes = [v for v in (tk.get("verifier_types") or allowed) if v in allowed] or allowed
    goal, images = with_refs(goal, seed.images, refs)
    out = llm.chat_json("generator", "designer", Proposals, stage="compile:design", goal=goal,
                        tags=seed.tags or ["general"], verifier_types=vtypes,
                        task_idea=tk.get("task_idea", ""), source=seed.provenance.title or seed.provenance.uri,
                        seed=seed_text(seed), n=n, knobs=knobs(f"{seed.id}:{round_no}", n),
                        avoid=avoid or [], sample=round_no, images=images)
    return [p for p in out.proposals if p.verifier_type in allowed][:n]
