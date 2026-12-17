"""Verifier author (LLM, generator): a proposal -> a full task (instruction, files,
type-specific verifier). Also used for revisions, with the failure reasons."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, field_validator

from envfactory.compiler.designer import Proposal
from envfactory.compiler.env_builder import source_doc_path
from envfactory.schemas import SeedRecord, VerifierSpec
from envfactory.vision import seed_text, with_refs, world_names


class Authored(BaseModel):
    instruction: str
    files: dict[str, str] = {}
    # exact_answer
    gold_answer: Any = None
    answer_format: str | None = None
    accepted_answers: list[Any] = []
    tolerance: float | None = None
    case_sensitive: bool = False
    # rubric
    criteria: list[dict] = []
    auto_fail: list[str] = []
    threshold: float = 0.8
    deliverable_path: str | None = None
    # execution
    solution_path: str | None = None
    starter_code: str | None = None
    test_code: str | None = None

    @field_validator("files", mode="before")
    @classmethod
    def _files(cls, v):
        if isinstance(v, list):     # [{"path","content"}] tolerated
            return {str(x.get("path")): str(x.get("content", "")) for x in v if isinstance(x, dict)}
        return {str(k): (c if isinstance(c, str) else json.dumps(c, indent=1)) for k, c in (v or {}).items()}


def author(llm, goal: str, proposal: Proposal, seed: SeedRecord, *, feedback: str = "",
           previous: str = "", attempt: int = 0, refs=None) -> Authored:
    goal, images = with_refs(goal, seed.images, refs)
    return llm.chat_json("generator", "author", Authored,
                         stage="compile:author" if not feedback else "compile:revision",
                         sample=attempt, goal=goal, verifier_type=proposal.verifier_type,
                         workspace=proposal.workspace, source_doc_path=source_doc_path(seed),
                         image_paths=", ".join(f"/app/{p}" for p in world_names(seed.images)),
                         brief=proposal.brief, why_verifiable=proposal.why_verifiable,
                         style=proposal.style, source=seed.provenance.title or seed.provenance.uri,
                         seed=seed_text(seed), feedback=feedback, previous=previous,
                         images=images)


_NO_DOLLAR = re.compile(r"\b(no|without)\b[^.\n]{0,40}(dollar|currency) (sign|symbol)", re.I)
_NO_THOUSANDS = re.compile(r"\b(no|without)\b[^.\n]{0,60}(thousands?[- ]separators?|commas? in (the )?numbers)", re.I)


def consistent_aliases(instruction: str, gold: str, aliases: list) -> list[str]:
    """Accepted answers must obey the instruction's own format rules: drop variants with a
    currency sign / thousands separators when the instruction forbids them, and drop pure
    spacing variants of the gold (the grader already compares lists field by field)."""
    out = []
    squash = lambda s: re.sub(r"\s+", "", s).lower()
    for x in (str(a).strip() for a in aliases):
        if not x or squash(x) == squash(gold):
            continue
        if _NO_DOLLAR.search(instruction) and re.search(r"[$€£]", x):
            continue
        if _NO_THOUSANDS.search(instruction) and re.search(r"\d,\d{3}\b", x):
            continue
        out.append(x)
    return list(dict.fromkeys(out))


def to_verifier_spec(vtype: str, a: Authored) -> VerifierSpec:
    if vtype == "exact_answer":
        fmt = a.answer_format if a.answer_format in ("number", "string", "expression", "choice") else "string"
        gold = None if a.gold_answer is None else str(a.gold_answer)
        return VerifierSpec(type="exact_answer", gold_answer=gold,
                            accepted_answers=consistent_aliases(a.instruction, gold or "", a.accepted_answers),
                            answer_format=fmt, tolerance=a.tolerance, case_sensitive=a.case_sensitive)
    if vtype == "rubric":
        crit = []
        for i, c in enumerate(a.criteria):
            if not isinstance(c, dict) or not str(c.get("text", "")).strip():
                continue
            try:
                w = float(c.get("weight", 1))
            except (TypeError, ValueError):
                w = 1.0
            crit.append({"id": str(c.get("id") or f"c{i + 1}"), "text": str(c["text"]), "weight": max(0.1, w),
                         "required": bool(c.get("required"))})
        return VerifierSpec(type="rubric", criteria=crit, auto_fail=[str(x) for x in a.auto_fail][:2],
                            threshold=min(1.0, max(0.5, float(a.threshold or 0.8))),
                            deliverable_path=(a.deliverable_path or None))
    return VerifierSpec(type="execution", solution_path=(a.solution_path or "solution.py").lstrip("/").removeprefix("app/"),
                        starter_code=a.starter_code, test_code=a.test_code)
