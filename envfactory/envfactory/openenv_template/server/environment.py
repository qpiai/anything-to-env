"""__ENV_TITLE__ environment: Env Factory tasks served through OpenEnv.

Every task under tasks/ is a Harbor task directory exported by Env Factory:
instruction.md, environment/workspace/ (the world's files), tests/ (the hidden
verifier and its config). An episode:

    reset(task_id=None, seed=None)  copy the task's workspace into the world
                                    (/app), return the instruction
    step(command="...")             run a bash command in the world
    step(submit=True, answer=...)   run the task's own tests/verifier.py on what
                                    the agent left; reward in [0, 1]; done

Isolation. The task bank holds every task's gold answers. In the Docker image
(server/Dockerfile) the server runs as root, tasks/ is readable by root only,
and the agent's commands *and the grading of its work* run as the unprivileged
user named in EF_AGENT_USER with secrets stripped from their environment.
Running the server directly on a host (``uv run server``) is for development:
there the agent's commands run as you and can read tasks/.

Environment variables:
    EF_TASKS_DIR    task bank (default: <package>/tasks)
    EF_WORKSPACE    the world's working dir (default: /app in the image, else a temp dir)
    EF_AGENT_USER   run agent commands and grading as this user (set in the image)
    EF_MAX_STEPS    commands per episode before an automatic submit (default 50)
    EF_CMD_TIMEOUT  seconds per command (default 60)
    OPENROUTER_API_KEY  only rubric tasks need it (the LLM judge); never given to the agent
"""

from __future__ import annotations

import json
import os
import pwd
import random
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment

try:
    from ..models import __ENV_CLASS__Action, __ENV_CLASS__Observation, __ENV_CLASS__State
except ImportError:  # running as a top-level module (python -m server.app)
    from models import __ENV_CLASS__Action, __ENV_CLASS__Observation, __ENV_CLASS__State

PKG_ROOT = Path(__file__).resolve().parent.parent
MAX_OUT = 8000
SAFE_ENV = ("PATH", "LANG", "LC_ALL", "TERM", "TZ")


def _truncate(s: str) -> str:
    return s if len(s) <= MAX_OUT else s[: MAX_OUT // 2] + "\n...[truncated]...\n" + s[-MAX_OUT // 2:]


def _resolve(value: str) -> str:
    """Harbor-style ${VAR} / ${VAR:-default} from the server's environment."""
    def sub(m: re.Match) -> str:
        return os.environ.get(m.group(1), m.group(2) or "")
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", sub, value)


def load_tasks(root: Path) -> dict[str, Path]:
    tasks = {}
    for toml in sorted(Path(root).rglob("task.toml")):
        d = toml.parent
        if (d / "instruction.md").exists() and (d / "tests" / "verifier.py").exists():
            tasks[d.name] = d
    return tasks


class __ENV_CLASS__Environment(Environment):
    # One world (/app) per server process: run more containers to scale out.
    SUPPORTS_CONCURRENT_SESSIONS: bool = False

    def __init__(self) -> None:
        super().__init__()
        self.tasks_dir = Path(os.environ.get("EF_TASKS_DIR") or PKG_ROOT / "tasks")
        self.tasks = load_tasks(self.tasks_dir)
        if not self.tasks:
            raise RuntimeError(f"no Env Factory tasks found under {self.tasks_dir}")
        self.order = sorted(self.tasks)
        self.max_steps = int(os.environ.get("EF_MAX_STEPS", "50"))
        self.cmd_timeout = float(os.environ.get("EF_CMD_TIMEOUT", "60"))
        user = os.environ.get("EF_AGENT_USER", "").strip()
        self.agent = pwd.getpwnam(user) if user and os.geteuid() == 0 else None
        self._fixed_ws = os.environ.get("EF_WORKSPACE", "").strip()
        self._next = 0
        self._ws: Optional[Path] = None
        self._scratch: Optional[Path] = None
        self._task: Optional[Path] = None
        self._state = __ENV_CLASS__State(episode_id=str(uuid4()), step_count=0)

    # ── episode lifecycle ────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None,
              task_id: Optional[str] = None, **kwargs: Any) -> __ENV_CLASS__Observation:
        if task_id is not None and task_id not in self.tasks:
            raise ValueError(f"unknown task_id {task_id!r}; {len(self.tasks)} tasks available")
        if task_id is None:
            if seed is not None:
                task_id = random.Random(seed).choice(self.order)
            else:
                task_id = self.order[self._next % len(self.order)]
                self._next += 1
        self._kill_agent_procs()
        self._cleanup()
        self._task = self.tasks[task_id]
        cfg = json.loads((self._task / "tests" / "config.json").read_text())
        self._ws = self._prepare_workspace()
        src = self._task / "environment" / "workspace"
        if src.is_dir():
            shutil.copytree(src, self._ws, dirs_exist_ok=True)
        self._chown(self._ws)
        files = sorted(str(p.relative_to(self._ws)) for p in self._ws.rglob("*") if p.is_file())
        instruction = (self._task / "instruction.md").read_text()
        if str(self._ws) != "/app":     # dev mode: point the instruction at the real world dir
            instruction = instruction.replace("/app/", f"{self._ws}/").replace("`/app`", f"`{self._ws}`")
        self._state = __ENV_CLASS__State(episode_id=episode_id or str(uuid4()), step_count=0,
                                         task_id=task_id, verifier_type=cfg.get("type", ""))
        return __ENV_CLASS__Observation(task_id=task_id, instruction=instruction,
                                        verifier_type=cfg.get("type", ""), files=files,
                                        done=False, reward=None)

    def step(self, action: __ENV_CLASS__Action, timeout_s: Optional[float] = None,
             **kwargs: Any) -> __ENV_CLASS__Observation:
        if self._task is None:
            return self._obs(error="call reset() first")
        if self._state.done:
            return self._obs(done=True, reward=self._state.reward, error="episode is over; call reset()")
        self._state.step_count += 1
        if action.submit:
            return self._grade(action.answer)
        if not action.command.strip():
            return self._obs(error="empty action: give a command, or submit=True")
        out = self._run(["bash", "-lc", action.command], timeout_s or self.cmd_timeout)
        if self._state.step_count >= self.max_steps:
            graded = self._grade(None)
            graded.stdout, graded.stderr, graded.exit_code = out.stdout, out.stderr, out.exit_code
            graded.error = (graded.error + " " if graded.error else "") + f"step limit {self.max_steps} reached: auto-submitted"
            return graded
        return out

    @property
    def state(self) -> __ENV_CLASS__State:
        return self._state

    def close(self) -> None:
        self._cleanup()

    # ── internals ────────────────────────────────────────────────────────────

    def _prepare_workspace(self) -> Path:
        if self._fixed_ws:
            ws = Path(self._fixed_ws)
            ws.mkdir(parents=True, exist_ok=True)
            for child in ws.iterdir():      # a dedicated dir (the image's /app): start clean
                shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
            return ws
        self._scratch = Path(tempfile.mkdtemp(prefix="ef-world-"))
        return self._scratch

    def _cleanup(self) -> None:
        if self._scratch:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None

    def _chown(self, root: Path) -> None:
        if not self.agent:
            return
        for p in [root, *root.rglob("*")]:
            os.chown(p, self.agent.pw_uid, self.agent.pw_gid, follow_symlinks=False)

    def _kill_agent_procs(self) -> None:
        if self.agent:
            subprocess.run(["pkill", "-KILL", "-u", str(self.agent.pw_uid)], capture_output=True)

    def _demote(self):
        if not self.agent:
            return None
        uid, gid = self.agent.pw_uid, self.agent.pw_gid

        def fn() -> None:
            os.setgroups([])
            os.setgid(gid)
            os.setuid(uid)
        return fn

    def _agent_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {k: os.environ[k] for k in SAFE_ENV if k in os.environ}
        env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
        env["HOME"] = self.agent.pw_dir if self.agent else str(self._ws)
        env.update(extra or {})
        return env

    def _run(self, argv: list[str], timeout: float) -> __ENV_CLASS__Observation:
        try:
            p = subprocess.run(argv, cwd=self._ws, env=self._agent_env(), capture_output=True, text=True,
                               timeout=timeout, preexec_fn=self._demote(), stdin=subprocess.DEVNULL)
            return self._obs(stdout=_truncate(p.stdout), stderr=_truncate(p.stderr), exit_code=p.returncode)
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return self._obs(stdout=_truncate(out), exit_code=124, error=f"command timed out after {timeout}s")

    def _grade(self, answer: Optional[str]) -> __ENV_CLASS__Observation:
        """Run the task's own verifier (the same file Harbor runs) on the world."""
        task = self._task
        self._kill_agent_procs()        # nothing the agent left running may touch the grading
        grade_root = Path(tempfile.mkdtemp(prefix="ef-grade-"))
        try:
            tests = grade_root / "tests"
            shutil.copytree(task / "tests", tests)
            logs = grade_root / "logs"
            (logs / "agent").mkdir(parents=True)
            (logs / "verifier").mkdir(parents=True)
            if answer is not None:          # the reply channel Harbor agents lack
                (logs / "agent" / "response.txt").write_text(answer)
            self._chown(grade_root)
            os.chmod(grade_root, 0o755)
            ver_env = {}
            meta = tomllib.loads((task / "task.toml").read_text())
            for k, v in (meta.get("verifier", {}).get("env") or {}).items():
                ver_env[k] = _resolve(str(v))
            ver_env.update({"EF_APP_DIR": str(self._ws), "EF_LOGS_DIR": str(logs)})
            timeout = float(meta.get("verifier", {}).get("timeout_sec") or 180)
            try:
                p = subprocess.run(["python3", str(tests / "verifier.py")], cwd=self._ws,
                                   env=self._agent_env(ver_env), capture_output=True, text=True,
                                   timeout=timeout, preexec_fn=self._demote(), stdin=subprocess.DEVNULL)
                log = (p.stdout + p.stderr)[-2000:]
            except subprocess.TimeoutExpired:
                log = f"verifier timed out after {timeout}s"
            reward_file = logs / "verifier" / "reward.json"
            rewards: dict[str, float] = {}
            if reward_file.exists():
                try:
                    rewards = {k: float(v) for k, v in json.loads(reward_file.read_text()).items()}
                except (ValueError, TypeError):
                    rewards = {}
            reward = rewards.get("reward")
            self._state.done = True
            self._state.reward = reward
            self._state.info = {"rewards": rewards}
            return self._obs(done=True, reward=reward, rewards=rewards, stdout=_truncate(log),
                             error="" if reward is not None else "verifier gave no verdict (no reward file)")
        finally:
            shutil.rmtree(grade_root, ignore_errors=True)

    def _obs(self, **kw: Any) -> __ENV_CLASS__Observation:
        kw.setdefault("task_id", self._state.task_id)
        kw.setdefault("verifier_type", self._state.verifier_type)
        kw.setdefault("done", False)
        return __ENV_CLASS__Observation(**kw)
