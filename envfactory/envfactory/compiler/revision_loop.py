"""Build -> gate -> revise, max N rounds, for one proposal.

Each round: author the task (or revise it with the failure reasons), build its
environment, get a reference solution from solver_strong (instruction + files
only; one retry with the seed as a hint), then run the static checks (1 run)
and one quick judge. Pass -> a draft TaskSpec. Out of rounds -> dropped with a
reason.
"""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel

from envfactory.compiler import solver
from envfactory.compiler.designer import Proposal
from envfactory.compiler.env_builder import build_environment
from envfactory.compiler.verifiers.grader_template import SOLUTION_RULES
from envfactory.compiler.verifier_author import Authored, author, to_verifier_spec
from envfactory.qa.judge_panel import task_view
from envfactory.qa.static_checks import run_static, structural_problems
from envfactory.schemas import SeedRecord, TaskMetadata, TaskSpec, content_id


log = logging.getLogger("envfactory.compile")


class QuickVerdict(BaseModel):
    ok: bool
    problems: list[str] = []


def _assemble(ctx, proposal: Proposal, seed: SeedRecord, a: Authored, idx: int) -> TaskSpec:
    env = build_environment(proposal.workspace, seed, a.files, ctx.cfg.sandbox.image)
    vspec = to_verifier_spec(proposal.verifier_type, a)
    tid = content_id(seed.id, str(idx), proposal.brief)
    instruction = a.instruction.strip()
    if proposal.verifier_type == "execution" and SOLUTION_RULES not in instruction:
        instruction += "\n\n" + SOLUTION_RULES
    return TaskSpec(id=tid, seed_ids=[seed.id], taxonomy_tags=seed.tags or [],
                    verifier_type=proposal.verifier_type, instruction=instruction,
                    environment=env, verifier=vspec, images=list(seed.images),
                    metadata=TaskMetadata(style=proposal.style, why_verifiable=proposal.why_verifiable,
                                          source_uris=[seed.provenance.uri]))


def _reference(ctx, task: TaskSpec, seed: SeedRecord, round_no: int) -> tuple[str, str]:
    """(reference, note). Tries without the seed, then once with it as a hint."""
    note = ""
    for hint in ("", seed.content):
        reply = solver.attempt(ctx.llm, "solver_strong", task, sample=round_no, hint=hint,
                               stage="compile:solve")
        task.reference_solution = solver.as_reference(task, reply)
        if structural_problems(task):
            return task.reference_solution, note
        r = ctx.verifier.grade_result(task, task.reference_solution)
        if r.reward is not None and r.reward >= 1.0:
            return task.reference_solution, note + ("solved_with_hint" if hint else "")
        note = (f"solver_strong {'with the source as a hint ' if hint else ''}scored {r.reward}: "
                f"{(r.error + ' ' + r.stdout)[-600:]}")
    return task.reference_solution, note


def compile_proposal(ctx, proposal: Proposal, seed: SeedRecord, idx: int, *,
                     feedback: str = "", previous: str = "", max_rounds: int | None = None) -> TaskSpec:
    """Always returns a TaskSpec: status 'draft' on success, 'rejected' with a reason.
    `feedback`/`previous` start the loop as a repair (the doctor's diagnosis)."""
    max_rounds = ctx.cfg.compiler.max_revision_rounds if max_rounds is None else max_rounds
    task: TaskSpec | None = None
    for rnd in range(max_rounds + 1):           # round 0 = first build, then N revisions
        try:
            a = author(ctx.llm, ctx.job.goal, proposal, seed, feedback=feedback, refs=ctx.refs,
                       previous=previous, attempt=rnd + (100 if previous and rnd == 0 else 0))
        except Exception as e:                  # noqa: BLE001
            feedback = f"Your reply could not be used: {e}"
            continue
        task = _assemble(ctx, proposal, seed, a, idx)
        task.metadata.revision_rounds = rnd
        task.metadata.proposal = proposal.model_dump()
        ref, solve_note = _reference(ctx, task, seed, rnd)
        problems = structural_problems(task)
        if not problems:
            ok, report, problems = run_static(ctx, task, runs=1)
            if solve_note and not ok:
                problems.append(solve_note)
        if not problems:
            qv = ctx.llm.chat_json("judge", "quick_judge", QuickVerdict, stage="compile:quick_judge",
                                   sample=rnd, task_view=task_view(task, include_reference=True,
                                                                   seed_text=seed.content),
                                   images=task.images or None)
            if not qv.ok:
                problems = [f"quick_judge: {p}" for p in qv.problems] or ["quick_judge: rejected"]
        if not problems:
            if rnd > 0:
                ctx.funnel.task("compile:revision", task, "repaired", "revised_ok",
                                f"passed after {rnd} revision round(s)")
            task.status = "draft"
            return task
        log.info("task %s round %d: %s", task.id, rnd, problems[:3])
        feedback = "\n".join(f"- {p}" for p in problems)
        previous = json.dumps({**a.model_dump(), "reference_solution_by_strong_solver": ref[:4000]},
                              indent=1)[:16000]
    if task is None:
        task = TaskSpec(id=content_id(seed.id, str(idx), proposal.brief), seed_ids=[seed.id],
                        taxonomy_tags=seed.tags, verifier_type=proposal.verifier_type,
                        instruction="", verifier=to_verifier_spec(proposal.verifier_type, Authored(instruction="")),
                        metadata=TaskMetadata(source_uris=[seed.provenance.uri]))
    task.status = "rejected"
    code = (feedback.split(":")[0].lstrip("- ").strip() or "unusable")
    task.reject_reason = f"revision_exhausted:{code}"
    task.metadata.qa_report = {"last_problems": feedback[:3000]}
    return task
