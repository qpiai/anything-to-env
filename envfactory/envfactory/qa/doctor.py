"""Doctor (LLM judge): a task the target never passed -- genuinely hard, or broken?"""

from __future__ import annotations

from pydantic import BaseModel

from envfactory.qa.judge_panel import task_view
from envfactory.schemas import TaskSpec

LABELS = ("genuinely_hard", "underspecified", "broken_env", "wrong_gold", "grader_error")


class Diagnosis(BaseModel):
    attempt: int = 0
    label: str
    why: str = ""


class DoctorReport(BaseModel):
    diagnoses: list[Diagnosis] = []
    overall: str
    fix: str = ""


def diagnose(ctx, task: TaskSpec, attempts: list[dict]) -> DoctorReport:
    failed = [a for a in attempts if a.get("answer")][:3]
    rep = ctx.llm.chat_json("judge", "doctor", DoctorReport, stage="qa:doctor",
                            task_view=task_view(task, include_reference=True),
                            images=task.images or None,
                            attempts=[{"answer": a["answer"][-3000:], "grader": a.get("grader", "")[-400:]}
                                      for a in failed])
    labels = [d.label for d in rep.diagnoses if d.label in LABELS]
    # Frontier only when the overall verdict AND every per-attempt label agree.
    if rep.overall not in LABELS:
        rep.overall = labels[0] if labels else "grader_error"
    if rep.overall == "genuinely_hard" and any(lbl != "genuinely_hard" for lbl in labels):
        rep.overall = next(lbl for lbl in labels if lbl != "genuinely_hard")
    return rep
