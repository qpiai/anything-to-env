"""Judge panel (LLM, judge model, reference withheld): independent reviews; any
well-reasoned rejection kills the task (or majority, configurable)."""

from __future__ import annotations

import json

from pydantic import BaseModel

from envfactory.registry.export_harbor import workspace_files
from envfactory.schemas import TaskSpec
from envfactory.vision import task_instruction_view, world_names

FILE_VIEW = 12000


def task_view(task: TaskSpec, *, include_reference: bool, seed_text: str | None = None) -> str:
    v = task.verifier
    parts = [f"VERIFIER TYPE: {task.verifier_type}",
             f"INSTRUCTION (what the agent sees):\n{task_instruction_view(task)}"]
    files = workspace_files(task)
    listing = sorted(f"/app/{p}" for p in files) + [f"/app/{p}" for p in world_names(task.images)]
    parts.append("THE AGENT'S /app CONTAINS EXACTLY: " + (", ".join(listing) or "nothing")
                 + ". An instruction that names any other input file is not self-contained.")
    if files:
        parts.append("WORKSPACE FILES (/app):\n" + "\n".join(
            f"--- /app/{p} ---\n{c[:FILE_VIEW]}{'...[truncated]' if len(c) > FILE_VIEW else ''}"
            for p, c in files.items()))
    if task.verifier_type == "exact_answer":
        parts.append(f"VERIFIER: gold_answer={v.gold_answer!r}, accepted={v.accepted_answers}, "
                     f"format={v.answer_format}, tolerance={v.tolerance}. The grader reads the last "
                     f"`Answer:` line of the reply.")
    elif task.verifier_type == "rubric":
        parts.append("VERIFIER (LLM judge, binary at threshold "
                     f"{v.threshold}):\nCRITERIA:\n" + json.dumps(v.criteria, indent=1)
                     + f"\nAUTO-FAIL: {v.auto_fail}")
    else:
        parts.append(f"VERIFIER: hidden unittest file run against /app/{v.solution_path}:\n{v.test_code}")
    if include_reference:
        parts.append(f"REFERENCE SOLUTION:\n{task.reference_solution[:8000]}")
    if seed_text:
        parts.append(f"SOURCE MATERIAL THE TASK WAS BUILT FROM:\n{seed_text[:8000]}")
    return "\n\n".join(parts)


class JudgeVerdict(BaseModel):
    clear_and_self_contained: bool
    solvable: bool
    verifier_accepts_all_valid: bool
    factually_correct: bool
    verdict: str
    failed_check: str = ""
    reason: str = ""

    @property
    def rejects(self) -> bool:
        return self.verdict.strip().lower() == "reject" or not all(
            (self.clear_and_self_contained, self.solvable, self.verifier_accepts_all_valid,
             self.factually_correct))


def run_panel(ctx, task: TaskSpec) -> tuple[bool, list[dict], str]:
    n, rule = ctx.cfg.qa.judge_panel_size, ctx.cfg.qa.judge_rule
    view = task_view(task, include_reference=False)
    verdicts: list[JudgeVerdict] = []
    for i in range(n):
        verdicts.append(ctx.llm.chat_json("judge", "judge_panel", JudgeVerdict, temperature=0.7,
                                          sample=i, stage="qa:judges", task_view=view,
                                          images=task.images or None))
    rejects = [v for v in verdicts if v.rejects]
    passed = not rejects if rule == "any_reject" else len(rejects) * 2 < len(verdicts)
    reason = ""
    if not passed:
        r = rejects[0]
        failed = [k for k in ("clear_and_self_contained", "solvable", "verifier_accepts_all_valid",
                              "factually_correct") if not getattr(r, k)]
        check = r.failed_check or (failed[0] if failed else "verdict_reject")
        reason = f"{check}: {r.reason}"
    return passed, [v.model_dump() for v in verdicts], reason
