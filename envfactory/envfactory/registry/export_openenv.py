"""Exported Harbor tasks -> a self-contained OpenEnv environment.

    envfactory export-openenv --tasks runs/<id>/tasks --out envs/policy_qa --name policy_qa

writes

    <out>/openenv.yaml               OpenEnv manifest (FastAPI runtime, port 8000)
    <out>/pyproject.toml, uv.lock    `openenv validate` / `uv run server` ready
    <out>/models.py                  Action (command | submit + answer), Observation, State
    <out>/client.py                  EnvClient subclass
    <out>/server/app.py              create_app(...) + main()
    <out>/server/environment.py      reset -> task world in /app; step -> bash; submit -> verifier
    <out>/server/Dockerfile          python:3.12-slim + openenv-core, tasks/ root-only
    <out>/tasks/<task dirs>          the Harbor tasks themselves (graded by their own tests/)
    <out>/tasks/index.json           one row per task

The environment grades with each task's own tests/verifier.py, so a reward in
OpenEnv equals the reward Harbor computes for the same work.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib
from collections import Counter
from pathlib import Path

from envfactory.registry.export_harbor import find_task_dirs

TEMPLATE = Path(__file__).resolve().parent.parent / "openenv_template"
WORLD_IMAGE = "python:3.12-slim"


def _class_name(name: str) -> str:
    return "".join(p[:1].upper() + p[1:] for p in re.split(r"[^A-Za-z0-9]+", name) if p) or "EnvFactory"


def _check_name(name: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"environment name {name!r} must be a Python identifier in snake_case (e.g. policy_qa)")
    return name


def _task_row(d: Path) -> dict:
    meta = tomllib.loads((d / "task.toml").read_text()).get("metadata", {})
    cfg = json.loads((d / "tests" / "config.json").read_text())
    ef = meta.get("envfactory", {})
    return {"task_id": d.name, "verifier_type": cfg.get("type"), "skill": meta.get("skill"),
            "difficulty": meta.get("difficulty"), "difficulty_bucket": ef.get("difficulty_bucket"),
            "pass_rate": ef.get("pass_rate"), "goal": meta.get("goal", "")}


def _world_warning(d: Path) -> str | None:
    lines = [l.strip() for l in (d / "environment" / "Dockerfile").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    base = lines[0].split()[1] if lines and lines[0].upper().startswith("FROM") else ""
    extra = [l for l in lines[1:] if not l.upper().startswith(("WORKDIR", "COPY WORKSPACE/"))]
    if base != WORLD_IMAGE or extra:
        return f"{d.name}: world is not plain {WORLD_IMAGE} ({base or '?'}{', ' + extra[0] if extra else ''})"
    return None


def export_openenv(tasks: Path, out: Path, *, name: str = "envfactory_env", title: str | None = None,
                   lock: bool = True, force: bool = False) -> dict:
    name = _check_name(name)
    dirs = [d for d in find_task_dirs(tasks) if (d / "tests" / "verifier.py").exists()]
    if not dirs:
        raise ValueError(f"no Env Factory task directories under {tasks}")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        if not force:
            raise FileExistsError(f"{out} is not empty (pass force=True / --force to replace it)")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    rows = [_task_row(d) for d in dirs]
    goals = Counter(r["goal"] for r in rows if r["goal"])
    goal = goals.most_common(1)[0][0] if goals else "(not recorded)"
    cls = _class_name(name)
    title = title or name.replace("_", " ").title()
    by_type = Counter(r["verifier_type"] for r in rows)
    by_bucket = Counter(r["difficulty_bucket"] or "-" for r in rows)
    table = ("| verifier | tasks |\n|---|---|\n" + "".join(f"| `{k}` | {v} |\n" for k, v in sorted(by_type.items()))
             + "\n| difficulty bucket | tasks |\n|---|---|\n"
             + "".join(f"| {k} | {v} |\n" for k, v in sorted(by_bucket.items())))
    subs = {"__ENV_NAME__": name, "__ENV_CLASS__": cls, "__ENV_TITLE__": title,
            "__N_TASKS__": str(len(rows)), "__GOAL__": goal.replace("\n", " "), "__TASK_TABLE__": table}

    for src in TEMPLATE.rglob("*"):
        if src.is_dir() or "__pycache__" in src.parts:
            continue
        text = src.read_text()
        for k, v in subs.items():
            text = text.replace(k, v)
        dst = out / src.relative_to(TEMPLATE)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)

    task_root = out / "tasks"
    for d in dirs:
        shutil.copytree(d, task_root / d.name, ignore=shutil.ignore_patterns("__pycache__"))
    (task_root / "index.json").write_text(json.dumps(rows, indent=1))

    warnings = [w for w in (_world_warning(d) for d in dirs) if w]
    locked = False
    if lock and shutil.which("uv"):
        p = subprocess.run(["uv", "lock", "--directory", str(out)], capture_output=True, text=True)
        locked = p.returncode == 0
        if not locked:
            warnings.append("uv lock failed: " + (p.stderr or p.stdout)[-500:])
    elif lock:
        warnings.append("uv not found: run `uv lock` in the environment dir before `openenv validate`")
    return {"path": str(out), "name": name, "class": cls, "tasks": len(rows),
            "by_verifier": dict(by_type), "locked": locked, "warnings": warnings}
