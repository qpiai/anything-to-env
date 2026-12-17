"""TaskSpec -> a Harbor task directory.

Two flavours of the same layout, chosen with ``fmt``:

``harbor`` (default)
    Plain Harbor (https://github.com/laude-institute/harbor), loadable by
    ``harbor run -p <dir>`` with any Harbor agent (claude-code, codex,
    terminus, openhands, oracle, nop, ...). Agents have no "reply" channel in
    Harbor, so tasks whose answer is text tell the agent to write its final
    reply to a file in /app (``response_file`` in tests/config.json).

``gym``
    The flavour the Gym trainer loads: schema 1.3, ``[metadata.gym]`` hints
    (``agent = "null"`` for closed-book questions), and the reply is captured by
    the trainer into /logs/agent/response.txt.

Layout (both):

    <task>/instruction.md
    <task>/task.toml                 [metadata] (skill, difficulty, source, envfactory
                                     lineage), [agent], [verifier] (+ env for rubric
                                     judges), [environment]
    <task>/environment/Dockerfile    FROM python:3.12-slim, WORKDIR /app, COPY workspace/
    <task>/environment/workspace/    the agent's starting files (-> /app)
    <task>/solution/solve.sh         writes the reference answer / code (Harbor's oracle)
    <task>/tests/test.sh             runs tests/verifier.py -> /logs/verifier/reward.json
    <task>/tests/verifier.py         self-contained grader (stdlib only)
    <task>/tests/config.json         gold answer / rubric / settings (never seen by the agent)
    <task>/tests/test_solution.py    execution tasks: the hidden unittest file
    <task>/tests/rubric.md           judge guidance (Must do / Must avoid)

Everything format-specific lives in this file, so a format change touches only it.
No third-party imports: the writer works without Harbor or Gym installed.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any, Literal

from envfactory import vision
from envfactory.schemas import TaskSpec

Format = Literal["harbor", "gym"]
FORMATS: tuple[str, ...] = ("harbor", "gym")
SCHEMA_VERSION = {"harbor": "1.4", "gym": "1.3"}

GRADER = Path(__file__).resolve().parent.parent / "compiler" / "verifiers" / "grader_template.py"

TEST_SH = """#!/bin/bash
# Written by Env Factory. Grades the agent with tests/verifier.py (stdlib only)
# and writes /logs/verifier/reward.json -- {"reward": 0..1, <components>}.
# No reward file = no verdict (e.g. judge unreachable): the harness treats that
# as the trial's failure, never as a score of 0.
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


def workspace_files(task: TaskSpec) -> dict[str, str]:
    files = dict(task.environment.files)
    v = task.verifier
    if task.verifier_type == "execution" and v.starter_code is not None:
        files.setdefault(v.solution_path or "solution.py", v.starter_code)
    return files


def is_reply_task(task: TaskSpec) -> bool:
    """The answer is free text (not code, not a file the agent writes)."""
    return task.verifier_type == "exact_answer" or (
        task.verifier_type == "rubric" and not task.verifier.deliverable_path)


def response_file(task: TaskSpec) -> str | None:
    """Where a Harbor agent writes its final reply, relative to /app."""
    if not is_reply_task(task):
        return None
    taken = set(workspace_files(task))
    name = "response.txt"
    while name in taken:
        name = "final_" + name
    return name


def harbor_instruction(task: TaskSpec) -> str:
    # Harbor shows no images with the instruction: the agent opens them in /app/images.
    instruction = vision.with_pointers(task.instruction, task.images)
    name = response_file(task)
    if not name:
        return instruction
    return (instruction.rstrip() + "\n\n---\n\n"
            f"**How to submit:** write your complete final reply to `/app/{name}`. "
            "That file is what gets graded; the reply text itself is not read."
            + (" Keep the required final `Answer: ...` line as its last line."
               if task.verifier_type == "exact_answer" else "") + "\n")


def solve_sh(task: TaskSpec, fmt: Format = "harbor") -> str:
    v = task.verifier
    tag = task.id[:8]
    body = "#!/bin/bash\n# Reference solution (Harbor's oracle). Written by Env Factory.\n"
    if task.verifier_type == "execution":
        body += _heredoc(f"/app/{v.solution_path or 'solution.py'}", task.reference_solution, tag)
    elif task.verifier_type == "rubric" and v.deliverable_path:
        body += _heredoc(f"/app/{v.deliverable_path}", task.reference_solution, tag)
    elif fmt == "harbor":
        body += _heredoc(f"/app/{response_file(task)}", task.reference_solution, tag)
    else:
        body += _heredoc("/logs/agent/response.txt", task.reference_solution, tag)
    return body


def dockerfile(task: TaskSpec, files: dict[str, str]) -> str:
    lines = [f"FROM {task.environment.base_image}", "WORKDIR /app"]
    if files or task.images:
        lines.append("COPY workspace/ /app/")
    return "\n".join(lines) + "\n"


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


def verifier_config(task: TaskSpec, timeout_s: int, fmt: Format = "harbor") -> dict:
    v = task.verifier.model_dump()
    cfg = {"type": task.verifier_type, "instruction": task.instruction, "timeout_s": timeout_s}
    if fmt == "harbor" and response_file(task):
        cfg["response_file"] = response_file(task)
    if task.verifier_type == "exact_answer":
        cfg.update({k: v[k] for k in ("gold_answer", "accepted_answers", "answer_format",
                                      "case_sensitive", "tolerance", "rel_tolerance")})
    elif task.verifier_type == "rubric":
        cfg.update({k: v[k] for k in ("criteria", "auto_fail", "threshold", "deliverable_path")})
        ctx = "\n\n".join(f"=== /app/{p} ===\n{c}" for p, c in task.environment.files.items())
        if task.images:
            ctx = ((ctx + "\n\n" if ctx else "")
                   + "(The task's images are attached: they are the source material the "
                     "agent was shown.)")
        cfg["reference_context"] = ctx or "(closed-book task: no files)"
    else:
        cfg["solution_path"] = sol = v["solution_path"] or "solution.py"
        # Files the task provides: the grader's static scan skips them while unchanged.
        cfg["workspace_sha256"] = {p: hashlib.sha256(c.encode()).hexdigest()
                                   for p, c in task.environment.files.items() if p != sol}
    if task.images:
        cfg["images"] = vision.world_names(task.images)     # tests/images/image_<n>.png
        # What the rubric judge is shown: overviews + detail tiles (written by export).
        cfg["image_views"] = [{"path": rel, "label": label}
                              for rel, label, _ in vision.judge_files(task.images)]
    return cfg


def difficulty_label(task: TaskSpec) -> str:
    pr = task.metadata.pass_rate
    if pr is None:
        return "medium"
    return "easy" if pr >= 0.6 else ("medium" if pr >= 0.2 else "hard")


# ── minimal TOML writer (task.toml only needs tables of scalars/lists/inline tables)

def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in value.items()) + " }"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return json.dumps(str(value), ensure_ascii=False)     # a TOML basic string is JSON-compatible


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else _toml_value(key)


def _toml_section(name: str, values: dict) -> str:
    lines = [f"[{name}]"]
    lines += [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in values.items() if v is not None]
    return "\n".join(lines) + "\n"


def task_toml(*, schema_version: str, metadata: dict, agent: dict, verifier: dict, environment: dict,
              top: dict | None = None) -> str:
    head = f'schema_version = "{schema_version}"\n'
    head += "".join(f"{_toml_key(k)} = {_toml_value(v)}\n" for k, v in (top or {}).items())
    return (head + "\n" + _toml_section("metadata", metadata)
            + "\n" + _toml_section("agent", agent) + "\n" + _toml_section("verifier", verifier)
            + "\n" + _toml_section("environment", environment))


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n")
    if executable:
        path.chmod(0o755)


def write_task_dir(task: TaskSpec, out_root: Path, *, run_id: str, goal: str,
                   judge_model: str = "", judge_base_url: str = "",
                   timeout_s: int = 60, fmt: Format = "harbor") -> Path:
    if fmt not in FORMATS:
        raise ValueError(f"unknown task format {fmt!r}; expected one of {FORMATS}")
    out_root = Path(out_root)
    task_dir = out_root / task_dirname(task)
    if task_dir.exists():
        shutil.rmtree(task_dir)
    files = workspace_files(task)
    is_rubric = task.verifier_type == "rubric"
    # An image task gets a world even when it has no files: the agent's `view`
    # tool zooms into /app/images/ there.
    null_agent = (not files and not task.images and task.verifier_type != "execution"
                  and not task.verifier.deliverable_path)
    image_names = vision.world_names(task.images)
    m = task.metadata
    metadata: dict[str, Any] = {
        "skill": (task.taxonomy_tags or ["general"])[0],
        "difficulty": difficulty_label(task),
        "category": task.verifier_type,
        "tags": list(task.taxonomy_tags),
        "source": f"envfactory:{run_id}",
        "goal": goal[:300],
        "envfactory": {
            "task_id": task.id, "verifier_type": task.verifier_type,
            "difficulty_bucket": m.difficulty_bucket or "", "pass_rate": m.pass_rate if m.pass_rate is not None else -1.0,
            "taxonomy_tags": task.taxonomy_tags, "seed_ids": task.seed_ids,
            "source_uris": m.source_uris, "revision_rounds": m.revision_rounds, "style": m.style,
        },
    }
    if fmt == "gym":
        metadata.pop("category"), metadata.pop("tags")
        if null_agent:
            metadata["gym"] = {"agent": "null"}
        if image_names:     # Gym shows these with the instruction (and shrinks them)
            metadata.setdefault("gym", {})["images"] = image_names

    verifier: dict[str, Any] = {"timeout_sec": float(timeout_s + (300 if is_rubric else 60))}
    top: dict[str, Any] = {}
    if fmt == "harbor":
        # Grade in a fresh copy of the world: Harbor collects /app from the agent's
        # sandbox and restores it there, so nothing the agent left running can
        # touch the grading (Harbor's `shared-verifier` lint rule).
        verifier["environment_mode"] = "separate"
        top["artifacts"] = ["/app"]
    if is_rubric:
        # The rubric judge runs inside the world: it needs the endpoint and key.
        # ${VAR} is resolved from the host by Harbor -- the key is never baked into the task.
        verifier["env"] = {"OPENROUTER_API_KEY": "${OPENROUTER_API_KEY}",
                           "EF_JUDGE_MODEL": judge_model, "EF_JUDGE_BASE_URL": judge_base_url}
    toml = task_toml(
        schema_version=SCHEMA_VERSION[fmt], metadata=metadata,
        agent={"timeout_sec": float(300 if null_agent and fmt == "gym" else 900)},
        verifier=verifier,
        environment={"network_mode": "public" if is_rubric else "no-network"}, top=top)

    _write(task_dir / "task.toml", toml)
    _write(task_dir / "instruction.md", harbor_instruction(task) if fmt == "harbor" else task.instruction)
    _write(task_dir / "environment" / "Dockerfile", dockerfile(task, files))
    env_root = (task_dir / "environment").resolve()
    for rel, content in files.items():
        target = (task_dir / "environment" / "workspace" / rel).resolve()
        if not str(target).startswith(str(env_root) + "/"):
            raise ValueError(f"workspace file {rel!r} escapes the build context")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    _write(task_dir / "solution" / "solve.sh", solve_sh(task, fmt), executable=True)
    tests = task_dir / "tests"
    # The full-resolution original goes in the world (/app/images, where the
    # agent opens or crops it) and, for Gym, beside the instruction (Gym shows it
    # shrunk to an overview). The rubric judge (tests/, never in the world while
    # the agent acts) gets the overview and detail tiles, already cut: its
    # grader is stdlib only.
    roots = [task_dir / "environment" / "workspace"] + ([task_dir] if fmt == "gym" else [])
    for src, rel in zip(task.images, image_names):
        for root in roots:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, root / rel)
    for rel, _, png in vision.judge_files(task.images):
        (tests / rel).parent.mkdir(parents=True, exist_ok=True)
        (tests / rel).write_bytes(png)
    _write(tests / "test.sh", TEST_SH, executable=True)
    _write(tests / "rubric.md", rubric_md(task))
    shutil.copy(GRADER, tests / "verifier.py")
    (tests / "config.json").write_text(json.dumps(verifier_config(task, timeout_s, fmt), indent=1))
    if task.verifier_type == "execution":
        (tests / "test_solution.py").write_text(task.verifier.test_code or "")
    return task_dir


def find_task_dirs(path: Path) -> list[Path]:
    """A task dir itself, or every task dir (a folder holding task.toml) below it."""
    path = Path(path)
    if (path / "task.toml").exists():
        return [path]
    return sorted(p.parent for p in path.rglob("task.toml"))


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
