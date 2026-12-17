"""Core data contracts. Every component reads or writes one of these."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

VerifierType = Literal["exact_answer", "rubric", "execution"]
TaskStatus = Literal["draft", "passed_static", "passed_judges", "passed_redteam",
                     "calibrated", "accepted", "rejected"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def content_id(*parts: str, n: int = 16) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()[:n]


class TaxonomyNode(BaseModel):
    id: str
    name: str
    description: str
    target_share: float
    children: list["TaxonomyNode"] = []


class JobSpec(BaseModel):
    run_id: str
    goal: str
    mode: Literal["data", "web", "hybrid"]
    sources: list[str] = []
    taxonomy: list[TaxonomyNode] = []
    target_tasks: int = 200
    allowed_verifier_types: list[VerifierType] = ["exact_answer", "rubric", "execution"]
    eval_sets: list[str] = []
    #: Reference examples (files) and a note: what the tasks should look like
    #: (envfactory/references.py). Shown to the analyst, designer and author.
    references: list[str] = []
    reference_note: str = ""
    budgets: dict[str, Any] = {}
    notes: str = ""


class Provenance(BaseModel):
    source_type: Literal["file", "url", "web_search"]
    uri: str
    license: str | None = None
    fetched_at: str = Field(default_factory=now)
    parent_doc_id: str | None = None
    chunk_idx: int | None = None
    title: str | None = None


class SeedRecord(BaseModel):
    id: str
    content: str
    modality: Literal["text", "code", "table", "qa_pair", "image", "other"] = "text"
    provenance: Provenance
    #: Images the seed IS (an image file, a scanned PDF page), as paths to the
    #: normalised PNGs Env Factory keeps in its run directory. Every model that
    #: reads the seed -- or a task made from it -- is shown them.
    images: list[str] = []
    quality_score: float | None = None
    taskability: dict | None = None
    tags: list[str] = []
    status: Literal["raw", "kept", "dropped"] = "raw"
    drop_reason: str | None = None


class EnvironmentSpec(BaseModel):
    #: Files placed in the agent's workspace (/app), {relative path: content}.
    files: dict[str, str] = {}
    base_image: str = "python:3.12-slim"
    #: "null" = one model call (no workspace); "" = Gym's default shell agent.
    agent: str = ""
    network: Literal["no-network", "public"] = "no-network"


class VerifierSpec(BaseModel):
    type: VerifierType
    # exact_answer
    gold_answer: str | None = None
    accepted_answers: list[str] = []
    answer_format: Literal["number", "string", "expression", "choice"] | None = None
    case_sensitive: bool = False
    tolerance: float | None = None        # absolute tolerance for numbers
    rel_tolerance: float | None = None
    # rubric
    criteria: list[dict] = []             # [{"id","text","weight"}]
    auto_fail: list[str] = []
    threshold: float = 0.8
    deliverable_path: str | None = None   # rubric: a file in /app instead of the reply
    # execution
    solution_path: str | None = None      # e.g. "solution.py" (relative to /app)
    starter_code: str | None = None
    test_code: str | None = None          # unittest source, lives in tests/


class TaskMetadata(BaseModel):
    difficulty_bucket: str | None = None  # learnable | frontier | warmup
    pass_rate: float | None = None
    target_rewards: list[float] = []
    qa_report: dict = {}
    revision_rounds: int = 0
    version: int = 1
    created_at: str = Field(default_factory=now)
    style: str = ""
    why_verifiable: str = ""
    source_uris: list[str] = []
    repaired: bool = False
    proposal: dict = {}                   # the designer's proposal (for repairs)
    gym_task_dir: str | None = None


class TaskSpec(BaseModel):
    id: str
    seed_ids: list[str]
    taxonomy_tags: list[str] = []
    verifier_type: VerifierType
    instruction: str
    environment: EnvironmentSpec = EnvironmentSpec()
    verifier: VerifierSpec
    reference_solution: str = ""
    #: The images the task shows the agent (from its seed), as paths to PNGs.
    #: Exported to the task directory, the world (/app/images) and the grader.
    images: list[str] = []
    metadata: TaskMetadata = TaskMetadata()
    status: TaskStatus = "draft"
    reject_reason: str | None = None

    def fingerprint(self) -> str:
        return content_id(self.instruction, json.dumps(self.verifier.model_dump(), sort_keys=True))


class QAReport(BaseModel):
    static: dict = {}
    judges: list[dict] = []
    redteam: dict = {}
    dedup: dict = {}
    difficulty: dict | None = None
    doctor: dict | None = None
    gym_gate: dict | None = None


class FunnelEvent(BaseModel):
    run_id: str
    stage: str
    item_id: str
    item_kind: Literal["seed", "task"]
    source_uri: str
    outcome: Literal["kept", "dropped", "repaired"]
    reason: str | None = None          # machine-readable code
    note: str | None = None            # human-readable detail
    at: str = Field(default_factory=now)
