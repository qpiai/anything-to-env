"""Execution gate on exported tasks, run by Harbor itself.

For every task Harbor builds the world from environment/Dockerfile and runs two
of its built-in agents, then grades each trial with tests/test.sh:

    oracle   runs solution/solve.sh          -> every trial must score >= 0.99
    nop      leaves the world untouched       -> every trial must score <= 0.1

A trial that errors (build failure, verifier crash, no reward file) fails the
gate. This proves the task is valid Harbor *and* sound: solvable by its
reference, and not solvable by doing nothing.

Needs the `harbor` CLI (``pip install 'envfactory[harbor]'``) and Docker.
Rubric tasks also need the judge key in the environment (Harbor resolves the
``${OPENROUTER_API_KEY}`` in task.toml from the host).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ORACLE_MIN = 0.99
NOP_MAX = 0.1


def harbor_bin() -> str:
    """`harbor` beside this interpreter (same venv, even if not activated), else on PATH."""
    local = Path(sys.executable).parent / "harbor"
    exe = str(local) if local.exists() else shutil.which("harbor")
    if not exe:
        raise RuntimeError("the `harbor` CLI is not installed: pip install 'envfactory[harbor]'")
    return exe


def _run_agent(path: Path, agent: str, jobs_dir: Path, *, samples: int, concurrency: int,
               timeout_s: float) -> dict[str, list[dict]]:
    """Run one Harbor job; return {task_name: [trial summaries]}."""
    job = f"{agent}"
    cmd = [harbor_bin(), "run", "-p", str(path), "-a", agent, "-o", str(jobs_dir), "--job-name", job,
           "-k", str(samples), "-n", str(concurrency), "-q", "-y"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    out: dict[str, list[dict]] = defaultdict(list)
    for res in sorted((jobs_dir / job).glob("*/result.json")):
        r = json.loads(res.read_text())
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        exc = r.get("exception_info")
        out[r.get("task_name") or res.parent.name.split("__")[0]].append({
            "trial": r.get("trial_name"), "reward": rewards.get("reward"),
            "error": (exc.get("exception_type", "error") + ": " + str(exc.get("exception_message", ""))[:300])
            if exc else None})
    if not out and proc.returncode:
        raise RuntimeError(f"harbor run failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-1500:]}")
    return out


def _verdict(name: str, oracle: list[dict], nop: list[dict]) -> dict:
    o = [t["reward"] for t in oracle]
    n = [t["reward"] for t in nop]
    errors = [t["error"] for t in oracle + nop if t["error"]]
    if not oracle or not nop:
        reason = "harbor produced no trial for this task"
    elif errors:
        reason = f"trial error: {errors[0]}"
    elif any(r is None for r in o + n):
        reason = "no reward file (verifier gave no verdict)"
    elif min(o) < ORACLE_MIN:
        reason = f"oracle (solution/solve.sh) scored {min(o)} < {ORACLE_MIN}"
    elif max(n) > NOP_MAX:
        reason = f"untouched world (nop agent) scored {max(n)} > {NOP_MAX}"
    else:
        reason = ""
    return {"task": name, "passed": not reason, "reason": reason,
            "oracle_reward": min(o) if o and None not in o else None,
            "null_reward": max(n) if n and None not in n else None,
            "oracle_trials": oracle, "nop_trials": nop}


def run_harbor_gate(path: Path, *, repeats: int = 1, concurrency: int = 4, timeout_s: float = 3600,
                    jobs_dir: Path | None = None) -> list[dict]:
    """Gate one task dir, or every task under a folder. One verdict per task."""
    path = Path(path)
    tmp = None
    if jobs_dir is None:
        tmp = tempfile.mkdtemp(prefix="ef-harbor-gate-")
        jobs_dir = Path(tmp)
    try:
        oracle = _run_agent(path, "oracle", jobs_dir, samples=repeats, concurrency=concurrency, timeout_s=timeout_s)
        nop = _run_agent(path, "nop", jobs_dir, samples=repeats, concurrency=concurrency, timeout_s=timeout_s)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    names = sorted(set(oracle) | set(nop))
    return [_verdict(n, oracle.get(n, []), nop.get(n, [])) for n in names]


def gate_one(task_dir: Path, *, repeats: int = 1) -> dict:
    """The pipeline's per-task form (same shape as the Gym gate's report)."""
    verdicts = run_harbor_gate(task_dir, repeats=repeats, concurrency=2)
    if not verdicts:
        return {"passed": False, "reason": "harbor produced no trial", "null_reward": None, "oracle_reward": None}
    v = verdicts[0]
    return {"passed": v["passed"], "reason": v["reason"], "null_reward": v["null_reward"],
            "oracle_reward": v["oracle_reward"], "checks": {"harbor_oracle": v["oracle_trials"],
                                                            "harbor_nop": v["nop_trials"]}}
