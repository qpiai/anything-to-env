"""TaskSpec -> a Gym task directory (Gym's native format = Harbor + Gym's conventions).

Written with Gym's own writer (gym_rl.envs.harbor.write_task) so the layout is
exactly what Gym loads and gates:

    <task>/instruction.md
    <task>/task.toml                 schema_version 1.3; [metadata] (skill, difficulty,
                                     source, envfactory lineage), [metadata.gym]
                                     agent = "null" for question tasks, [agent],
                                     [verifier] (+ env for rubric judges), [environment]
    <task>/environment/Dockerfile    FROM python:3.12-slim, WORKDIR /app, COPY workspace/
    <task>/environment/workspace/    the agent's starting files (-> /app)
    <task>/solution/solve.sh         writes the reference answer / code (Harbor's oracle)
    <task>/tests/test.sh             runs tests/verifier.py -> /logs/verifier/reward.json
    <task>/tests/verifier.py         self-contained grader (stdlib only)
    <task>/tests/config.json         gold answer / rubric / settings (never seen by the agent)
    <task>/tests/test_solution.py    execution tasks: the hidden unittest file
    <task>/tests/rubric.md           Gym's judge guidance (Must do / Must avoid)

Everything format-specific lives in this file, so a format change touches only it.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from gym_rl.envs import harbor

from envfactory.schemas import TaskSpec

GRADER = Path(__file__).resolve().parent.parent / "compiler" / "verifiers" / "grader_template.py"

TEST_SH = """#!/bin/bash
# Written by Env Factory. Grades the agent with tests/verifier.py (stdlib only)
# and writes /logs/verifier/reward.json -- {"reward": 0..1, <components>}.
# No reward file = no verdict (e.g. judge unreachable): Gym treats that as the
# task's failure, never as a score of 0.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${EF_LOGS_DIR:-/logs}/verifier"
python3 "$HERE/verifier.py"
"""


def task_dirname(task: TaskSpec) -> str:
    tag = re.sub(r"[^a-z0-9_-]+", "-", (task.taxonomy_tags or ["task"])[0].lower())[:32].strip("-")
    return f"{tag or 'task'}-{task.verifier_type.replace('_', '-')}-{task.id[:10]}"


def _heredoc(path: str, content: str, tag: str) -> str:
    delim = f"EF_EOF_{tag}"
    while delim in content:
        delim += "_X"
    return f"mkdir -p \"$(dirname '{path}')\"\ncat > '{path}' <<'{delim}'\n{content.rstrip()}\n{delim}\n"


def solve_sh(task: TaskSpec) -> str:
    v = task.verifier
    tag = task.id[:8]
    body = "#!/bin/bash\n# Reference solution (Harbor's oracle). Written by Env Factory.\n"
    if task.verifier_type == "execution":
        body += _heredoc(f"/app/{v.solution_path or 'solution.py'}", task.reference_solution, tag)
    elif task.verifier_type == "rubric" and v.deliverable_path:
        body += _heredoc(f"/app/{v.deliverable_path}", task.reference_solution, tag)
    else:
        body += _heredoc("/logs/agent/response.txt", task.reference_solution, tag)
    return body


def dockerfile(task: TaskSpec, files: dict[str, str]) -> str:
    lines = [f"FROM {task.environment.base_image}", "WORKDIR /app"]
    if files:
        lines.append("COPY workspace/ /app/")
    return "\n".join(lines) + "\n"


def workspace_files(task: TaskSpec) -> dict[str, str]:
    files = dict(task.environment.files)
    v = task.verifier
    if task.verifier_type == "execution" and v.starter_code is not None:
        files.setdefault(v.solution_path or "solution.py", v.starter_code)
    return files


def rubric_md(task: TaskSpec) -> str:
    v = task.verifier
    if task.verifier_type == "rubric":
        lines = [f"Must do: {c['text']} (weight {c.get('weight', 1)}{', required' if c.get('required') else ''})"
                 for c in v.criteria]
        lines += [f"Must avoid: {a}" for a in v.auto_fail]
    elif task.verifier_type == "exact_answer":
        lines = ["Must do: end the reply with a final line `Answer: <answer>` giving the single correct answer.",
                 "Must avoid: hedging between several answers."]
    else:
        lines = ["Must do: implement exactly the interface the instruction specifies.",
                 "Must avoid: hard-coding expected outputs; changing the required names; touching the "
                 "test machinery or interpreter internals (the grader's static scan scores that 0)."]
    return "\n".join(lines) + "\n"


def verifier_config(task: TaskSpec, timeout_s: int) -> dict:
    v = task.verifier.model_dump()
    cfg = {"type": task.verifier_type, "instruction": task.instruction, "timeout_s": timeout_s}
    if task.verifier_type == "exact_answer":
        cfg.update({k: v[k] for k in ("gold_answer", "accepted_answers", "answer_format",
                                      "case_sensitive", "tolerance", "rel_tolerance")})
    elif task.verifier_type == "rubric":
        cfg.update({k: v[k] for k in ("criteria", "auto_fail", "threshold", "deliverable_path")})
        ctx = "\n\n".join(f"=== /app/{p} ===\n{c}" for p, c in task.environment.files.items())
        cfg["reference_context"] = ctx or "(closed-book task: no files)"
    else:
        cfg["solution_path"] = sol = v["solution_path"] or "solution.py"
        # Files the task provides: the grader's static scan skips them while unchanged.
        cfg["workspace_sha256"] = {p: hashlib.sha256(c.encode()).hexdigest()
                                   for p, c in task.environment.files.items() if p != sol}
    return cfg


def difficulty_label(task: TaskSpec) -> str:
    pr = task.metadata.pass_rate
    if pr is None:
        return "medium"
    return "easy" if pr >= 0.6 else ("medium" if pr >= 0.2 else "hard")


def write_task_dir(task: TaskSpec, out_root: Path, *, run_id: str, goal: str,
                   judge_model: str = "", judge_base_url: str = "",
                   timeout_s: int = 60) -> Path:
    out_root = Path(out_root)
    task_dir = out_root / task_dirname(task)
    if task_dir.exists():
        shutil.rmtree(task_dir)
    files = workspace_files(task)
    is_rubric = task.verifier_type == "rubric"
    null_agent = not files and task.verifier_type != "execution" and not task.verifier.deliverable_path
    m = task.metadata
    metadata = {
        "skill": (task.taxonomy_tags or ["general"])[0],
        "difficulty": difficulty_label(task),
        "source": f"envfactory:{run_id}",
        "goal": goal[:300],
        "envfactory": {
            "task_id": task.id, "verifier_type": task.verifier_type,
            "difficulty_bucket": m.difficulty_bucket or "", "pass_rate": m.pass_rate if m.pass_rate is not None else -1.0,
            "taxonomy_tags": task.taxonomy_tags, "seed_ids": task.seed_ids,
            "source_uris": m.source_uris, "revision_rounds": m.revision_rounds, "style": m.style,
        },
        "gym": {"agent": "null"} if null_agent else {},
    }
    if not metadata["gym"]:
        metadata.pop("gym")
    harbor.write_task(
        task_dir, instruction=task.instruction, dockerfile=dockerfile(task, files),
        test_sh=TEST_SH, solve_sh=solve_sh(task), rubric=rubric_md(task), metadata=metadata,
        agent_timeout_sec=300 if null_agent else 900,
        verifier_timeout_sec=float(timeout_s + (300 if is_rubric else 60)),
        network="public" if is_rubric else "no-network",
        extra_files={f"workspace/{p}": c for p, c in files.items()})
    tests = task_dir / "tests"
    shutil.copy(GRADER, tests / "verifier.py")
    (tests / "config.json").write_text(json.dumps(verifier_config(task, timeout_s), indent=1))
    if task.verifier_type == "execution":
        (tests / "test_solution.py").write_text(task.verifier.test_code or "")
    if is_rubric:
        # The rubric judge runs inside the world: it needs the endpoint and key.
        # Harbor-style ${VAR} templating -- the key is never baked into the task.
        toml = (task_dir / "task.toml").read_text()
        env = {"OPENROUTER_API_KEY": "${OPENROUTER_API_KEY}",
               "EF_JUDGE_MODEL": judge_model, "EF_JUDGE_BASE_URL": judge_base_url}
        toml = toml.replace("[verifier]\n", "[verifier]\nenv = " + harbor._toml_value(env) + "\n", 1)
        (task_dir / "task.toml").write_text(toml)
    harbor.load_task(task_dir)        # Gym's own loader must accept it, or this raises
    return task_dir


def write_jsonl(tasks: list[TaskSpec], path: Path, dirnames: dict[str, str] | None = None) -> None:
    with open(path, "w") as f:
        for t in tasks:
            row = json.loads(t.model_dump_json())
            row["difficulty_bucket"] = t.metadata.difficulty_bucket
            row["pass_rate"] = t.metadata.pass_rate
            row["recipe_hint"] = {"frontier": "sft_with_reference", "learnable": "grpo",
                                  "warmup": "curriculum_warmup"}.get(t.metadata.difficulty_bucket or "", "")
            if dirnames:
                row["task_dir"] = dirnames.get(t.id)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
