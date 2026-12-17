"""Optional: the Gym trainer's own execution gates (gym_rl.envs.gates.check_task).

Used when ``qa.gate: gym``. Needs the gym-rl package, which is not on PyPI;
everyone else uses the Harbor gate (qa/harbor_gate.py), which checks the same
oracle / untouched-world properties with Harbor's own runtime.


This is the proof that a task is in Gym's format AND sound under Gym's runtime:
Gym loads it with its own Harbor reader, builds its world image, and checks that
an untouched world scores <= 0.1, the reference (solution/solve.sh) scores
>= 0.99, both repeatably, the world ships bash, and every absolute path in the
instruction exists in the world.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from gym_rl.envs import harbor
    from gym_rl.envs.gates import check_task
    from gym_rl.envs.world import Runtime
except ImportError as e:            # pragma: no cover - depends on the optional package
    raise ImportError("qa.gate: gym needs the gym-rl package installed; "
                      "use qa.gate: harbor otherwise") from e


def run_gym_gate(task_dir: Path, *, repeats: int = 2, log=lambda m: None) -> dict:
    task = harbor.load_task(task_dir)
    # Rubric tasks carry Harbor-style ${OPENROUTER_API_KEY} in [verifier].env. Gym
    # passes that value literally, so resolve it from our environment, in memory
    # only (the key is never written into the task).
    for k, v in list(task.verifier.env.items()):
        if v.startswith("${") and v.endswith("}"):
            task.verifier.env[k] = os.environ.get(v[2:-1], "")
    rt = Runtime(runtime="docker", concurrency=4, min_free_disk_gb=5.0)
    report = check_task(task, runtime=rt, log=log, repeats=repeats)
    return {"passed": report.passed, "reason": report.reason, "null_reward": report.null_reward,
            "oracle_reward": report.oracle_reward, "image_gb": report.image_gb,
            "checks": report.checks, "warnings": report.warnings,
            "evidence": {k: str(v)[-800:] for k, v in report.evidence.items()} if not report.passed else {}}
