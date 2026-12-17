"""Attempting a task: the reference solver (solver_strong) and the target model
(difficulty calibration) both go through `attempt`. They see ONLY the
instruction and the workspace files -- never the seed (unless as an explicit
hint), the verifier, or the gold answer."""

from __future__ import annotations

from envfactory.compiler.verifiers.base import extract_code
from envfactory.registry.export_harbor import workspace_files
from envfactory.schemas import TaskSpec
from envfactory.vision import task_instruction_view

MAX_FILE_CHARS = 30000


def prompt_vars(task: TaskSpec, hint: str = "") -> dict:
    files = {p: (c if len(c) <= MAX_FILE_CHARS else c[:MAX_FILE_CHARS] + "\n...[truncated]")
             for p, c in workspace_files(task).items()}
    return {"files": files, "instruction": task_instruction_view(task),
            "verifier_type": task.verifier_type,
            "solution_path": task.verifier.solution_path or "solution.py",
            "deliverable_path": task.verifier.deliverable_path, "hint": hint}


def attempt(llm, role: str, task: TaskSpec, *, sample: int = 0, temperature: float | None = None,
            hint: str = "", stage: str = "compile:solve") -> str:
    return llm.ask(role, "attempt", temperature=temperature, sample=sample, stage=stage,
                   images=task.images or None, **prompt_vars(task, hint))


def as_reference(task: TaskSpec, reply: str) -> str:
    """What solution/solve.sh will write: code for execution tasks, the reply otherwise."""
    return extract_code(reply) if task.verifier_type == "execution" else reply.strip()
