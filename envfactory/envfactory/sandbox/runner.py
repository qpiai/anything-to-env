"""Run a task's real verifier (tests/test.sh) on an answer, the way a Gym world does.

The task directory is the exported Gym/Harbor task: environment/workspace/ is
the world's /app, tests/ is mounted at /tests only for grading, and the answer
goes to /logs/agent/response.txt (text) or into /app (files). The reward is
read from /logs/verifier/reward.json -- exactly the file Gym reads.

Backends:
    docker      `docker run --rm --network none` with the task's base image,
                memory/pids caps and a timeout. Used for anything that EXECUTES
                agent-written code (execution tasks).
    subprocess  bash tests/test.sh on the host with EF_APP_DIR/EF_LOGS_DIR
                overrides. Safe for exact_answer and rubric grading (the
                verifier only reads text); UNSAFE for executing model code --
                used for execution tasks only when docker is unavailable, with
                a loud warning.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("envfactory.sandbox")
_warned = False


@dataclass
class GradeResult:
    reward: float | None
    rewards: dict = field(default_factory=dict)
    stdout: str = ""
    error: str = ""


def docker_ok() -> bool:
    return shutil.which("docker") is not None and subprocess.run(
        ["docker", "info"], capture_output=True).returncode == 0


class Runner:
    def __init__(self, backend: str = "docker", image: str = "python:3.12-slim",
                 timeout_s: int = 60, mem_mb: int = 1024, verifier_env: dict | None = None):
        if backend == "docker" and not docker_ok():
            raise SystemExit("sandbox.backend=docker but docker is not available "
                             "(set sandbox.backend: subprocess to run unsafely)")
        self.backend, self.image, self.timeout_s, self.mem_mb = backend, image, timeout_s, mem_mb
        self.verifier_env = verifier_env or {}

    def grade(self, task_dir: Path, *, response: str | None = None,
              files: dict[str, str] | None = None, kind: str = "exact_answer") -> GradeResult:
        task_dir = Path(task_dir)
        with tempfile.TemporaryDirectory(prefix="ef-grade-") as tmp:
            tmp = Path(tmp)
            app, logs = tmp / "app", tmp / "logs"
            ws = task_dir / "environment" / "workspace"
            if ws.is_dir():
                shutil.copytree(ws, app)
            else:
                app.mkdir()
            for rel, content in (files or {}).items():
                p = (app / rel).resolve()
                if not str(p).startswith(str(app.resolve())):
                    return GradeResult(None, error=f"file {rel!r} escapes /app")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
            (logs / "agent").mkdir(parents=True)
            (logs / "verifier").mkdir(parents=True)
            if response is not None:
                (logs / "agent" / "response.txt").write_text(response)
            for d in (app, logs):
                os.chmod(d, 0o777)
            use_docker = self.backend == "docker" and kind == "execution"
            if kind == "execution" and not use_docker:
                global _warned
                if not _warned:
                    log.warning("UNSAFE: executing model-written code with the subprocess backend "
                                "(no docker). Never use this in production.")
                    _warned = True
            if use_docker:
                cmd = ["docker", "run", "--rm", "--network", "none",
                       "--user", f"{os.getuid()}:{os.getgid()}",
                       "-m", f"{self.mem_mb}m", "--pids-limit", "256",
                       "-v", f"{app}:/app", "-v", f"{task_dir / 'tests'}:/tests:ro",
                       "-v", f"{logs}:/logs", "-w", "/app", "-e", "HOME=/tmp",
                       self.image, "bash", "/tests/test.sh"]
                env = None
            else:
                cmd = ["bash", str(task_dir / "tests" / "test.sh")]
                env = {**os.environ, "EF_APP_DIR": str(app), "EF_LOGS_DIR": str(logs),
                       **self.verifier_env}
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(app), env=env,
                                   timeout=self.timeout_s + (240 if kind == "rubric" else 30))
                out = (p.stdout + p.stderr)[-4000:]
            except subprocess.TimeoutExpired:
                return GradeResult(None, error="verifier timed out")
            rj = logs / "verifier" / "reward.json"
            if not rj.is_file():
                return GradeResult(None, stdout=out, error=f"no reward written (exit {p.returncode})")
            try:
                data = json.loads(rj.read_text())
                return GradeResult(float(data["reward"]), data, out)
            except (ValueError, KeyError) as e:
                return GradeResult(None, stdout=out, error=f"bad reward.json: {e}")
