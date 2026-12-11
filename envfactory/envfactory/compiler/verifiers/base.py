"""Verifier interface: grade(task, answer) -> float in [0, 1].

There is ONE implementation of every verifier type: grader_template.py, shipped
inside each exported task as tests/verifier.py. Grading here materializes the
task in Gym's format (a staging dir) and runs that same file through the
sandbox runner, so what QA measures is exactly what Gym will compute in training.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from envfactory.registry.export_harbor import write_task_dir
from envfactory.sandbox.runner import GradeResult, Runner
from envfactory.schemas import TaskSpec, content_id

_locks: dict[str, threading.Lock] = {}
_glock = threading.Lock()


def extract_code(text: str) -> str:
    """The (last, longest) fenced code block, or the text itself."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    return (text or "").strip() + "\n"


class Verifier:
    def __init__(self, runner: Runner, staging_root: Path, *, run_id: str, goal: str,
                 judge_model: str, judge_base_url: str, timeout_s: int = 60):
        self.runner, self.staging_root = runner, Path(staging_root)
        self.run_id, self.goal = run_id, goal
        self.judge_model, self.judge_base_url, self.timeout_s = judge_model, judge_base_url, timeout_s
        self._staged: dict[str, tuple[str, Path]] = {}

    def stage(self, task: TaskSpec) -> Path:
        """Write (or reuse) the task's Gym directory under staging/."""
        key = task.id
        with _glock:
            lock = _locks.setdefault(key, threading.Lock())
        with lock:
            cached = self._staged.get(key)
            sig = content_id(task.instruction, task.reference_solution,
                             task.verifier.model_dump_json(), task.environment.model_dump_json())
            if cached and cached[0] == sig and cached[1].exists():
                return cached[1]
            d = write_task_dir(task, self.staging_root, run_id=self.run_id, goal=self.goal,
                               judge_model=self.judge_model, judge_base_url=self.judge_base_url,
                               timeout_s=self.timeout_s)
            self._staged[key] = (sig, d)
            return d

    def grade_result(self, task: TaskSpec, answer: str | None) -> GradeResult:
        d = self.stage(task)
        v = task.verifier
        if task.verifier_type == "execution":
            if answer is None:
                return self.runner.grade(d, kind="execution")     # starter unchanged
            return self.runner.grade(d, files={v.solution_path or "solution.py": extract_code(answer)},
                                     kind="execution")
        if task.verifier_type == "rubric" and v.deliverable_path:
            files = {v.deliverable_path: answer} if answer is not None else None
            return self.runner.grade(d, files=files, kind="rubric")
        return self.runner.grade(d, response=answer, kind=task.verifier_type)

    def grade(self, task: TaskSpec, answer: str | None) -> float | None:
        return self.grade_result(task, answer).reward
