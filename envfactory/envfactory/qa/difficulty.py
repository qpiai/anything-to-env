"""Difficulty calibration: k attempts by the TARGET model (temperature 1.0), each
graded by the task's real verifier -> pass_rate -> bucket.

    too_easy   pass_rate >= too_easy_threshold -> reject (a small hash-chosen
               fraction kept as `warmup`)
    learnable  0 < pass_rate < too_easy_threshold -> accept (non-zero GRPO advantage)
    zero       pass_rate == 0 -> the doctor decides: frontier or broken
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

from envfactory.compiler import solver
from envfactory.schemas import TaskSpec


def sample_attempts(ctx, task: TaskSpec, role: str, k: int) -> list[dict]:
    def one(i: int) -> dict:
        try:
            ans = solver.attempt(ctx.llm, role, task, sample=i, temperature=1.0,
                                 stage=f"qa:difficulty:{role}")
        except Exception as e:      # noqa: BLE001 -- a failed call is not a failed attempt
            return {"answer": None, "reward": None, "error": str(e)[:200]}
        r = ctx.verifier.grade_result(task, ans)
        return {"answer": ans, "reward": r.reward, "grader": (r.error + " " + r.stdout)[-600:]}
    with ThreadPoolExecutor(max_workers=min(k, 4)) as pool:
        return list(pool.map(one, range(k)))


def _no_images(error: str | None) -> bool:
    """Did a provider refuse the call because the model cannot see images?"""
    e = (error or "").lower()
    return "image" in e and any(w in e for w in ("support", "no endpoints", "not support",
                                                   "multimodal", "vision"))


def keep_as_warmup(task_id: str, fraction: float) -> bool:
    h = int(hashlib.sha256(task_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < fraction


def calibrate(ctx, task: TaskSpec) -> dict:
    q = ctx.cfg.qa
    attempts = sample_attempts(ctx, task, "target", q.pass_at_k)
    graded = [a for a in attempts if a["reward"] is not None]
    if len(graded) < max(2, q.pass_at_k // 2):
        reason = f"only {len(graded)}/{q.pass_at_k} target attempts were graded"
        if task.images and any(_no_images(a.get("error")) for a in attempts):
            spec = ctx.cfg.role("target")
            reason += (f": the target model {getattr(spec, 'model', '?')} does not take images. "
                       "Image tasks need a vision model as llm.target "
                       "(e.g. qwen/qwen3-vl-8b-instruct)")
        return {"bucket": "error", "pass_rate": None, "attempts": attempts, "reason": reason}
    passes = [a["reward"] >= q.pass_threshold for a in graded]
    rate = sum(passes) / len(graded)
    out = {"pass_rate": round(rate, 4), "k": len(graded), "rewards": [a["reward"] for a in graded],
           "mean_reward": round(sum(a["reward"] for a in graded) / len(graded), 4), "attempts": attempts}
    if ctx.cfg.role("solver_weak"):
        weak = [a for a in sample_attempts(ctx, task, "solver_weak", q.pass_at_k) if a["reward"] is not None]
        out["weak_pass_rate"] = round(sum(a["reward"] >= q.pass_threshold for a in weak) / max(1, len(weak)), 4)
    if rate >= q.too_easy_threshold:
        out["bucket"] = "warmup" if keep_as_warmup(task.id, q.keep_easy_fraction) else "too_easy"
    elif rate > 0:
        out["bucket"] = "learnable"
    else:
        out["bucket"] = "zero"
    return out
