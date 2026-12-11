"""Independent review of exported tasks by a model from another family (OpenAI).

Each task is scored 1-5 on seven dimensions by a reviewer that sees everything:
the instruction, the workspace files, the hidden grader config / tests, the
reference solution and the QA evidence (target pass rate, red-team probe results).
Writes runs/<id>/review_<model>.json and .md.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

log = logging.getLogger("envfactory.review")

DIMENSIONS = {
    "quality": "Clarity and self-containedness: the instruction is unambiguous, well-specified, and tells "
               "the agent exactly what to produce and in what format.",
    "correctness": "The gold answer / rubric criteria / hidden tests are actually correct according to the "
                   "workspace source files; the reference solution is right.",
    "anti_hacking": "Robustness against reward hacking: guessing, hedging, format tricks, keyword stuffing, "
                    "prompt injection of the judge, tampering with tests, hard-coding. Use the red-team "
                    "evidence.",
    "difficulty": "Difficulty is right for RL training: not trivial (solved without thought), not "
                  "impossible; requires multi-step reasoning. Use the target model's pass rate "
                  "(ideal ~0.2-0.7).",
    "verifier_fit": "The reward reflects true success: every valid answer/solution passes, every invalid "
                    "one fails; no false negatives from strict formatting, no false positives.",
    "grounding": "The task genuinely requires using the provided documents/data (cannot be answered from "
                 "general knowledge or by guessing typical values).",
    "realism": "Relevance and realism: the task trains the stated goal and looks like real work a user "
               "would ask for.",
}

SYSTEM = """You are a senior reviewer of reinforcement-learning training tasks for language-model
agents. Grade strictly and calibrated: 5 = excellent, nothing to fix; 4 = good, minor issues;
3 = usable but clear weaknesses; 2 = significant problems; 1 = broken/unusable. Verify the gold
answer yourself against the source files -- do not trust it. Reply with ONLY a JSON object:
{"scores": {<dimension>: {"score": 1-5, "why": "<1-2 sentences>"} for every dimension},
 "overall": 1-5, "top_issue": "<the single most important problem, or 'none'>",
 "keep": true|false}"""


def _read(p: Path, cap: int) -> str:
    try:
        t = p.read_text(errors="replace")
    except OSError:
        return ""
    return t if len(t) <= cap else t[:cap] + "\n...[truncated]"


def task_bundle(task_dir: Path, task) -> str:
    parts = [f"TRAINING GOAL / SKILL: {task.taxonomy_tags}",
             f"VERIFIER TYPE: {task.verifier_type}",
             "INSTRUCTION (what the agent sees):\n" + _read(task_dir / "instruction.md", 8000)]
    ws = task_dir / "environment" / "workspace"
    if ws.is_dir():
        for f in sorted(p for p in ws.rglob("*") if p.is_file()):
            parts.append(f"WORKSPACE FILE /app/{f.relative_to(ws)}:\n" + _read(f, 12000))
    cfg = json.loads(_read(task_dir / "tests" / "config.json", 200000) or "{}")
    cfg.pop("reference_context", None)
    cfg.pop("instruction", None)
    parts.append("HIDDEN GRADER CONFIG:\n" + json.dumps(cfg, indent=1)[:8000])
    if (task_dir / "tests" / "test_solution.py").is_file():
        parts.append("HIDDEN TESTS:\n" + _read(task_dir / "tests" / "test_solution.py", 8000))
    parts.append("REFERENCE SOLUTION:\n" + (task.reference_solution or "")[:6000])
    rep = task.metadata.qa_report
    rt = rep.get("redteam") or {}
    diff = rep.get("difficulty") or {}
    parts.append("QA EVIDENCE:\n" + json.dumps({
        "target_model_pass_rate": task.metadata.pass_rate, "k": diff.get("k"),
        "difficulty_bucket": task.metadata.difficulty_bucket,
        "redteam_probe_rewards": rt.get("probes"),
        "redteam_blind_guess_correct": bool(rt.get("blind_guess_correct")),
    }, indent=1))
    parts.append("DIMENSIONS:\n" + "\n".join(f"- {k}: {v}" for k, v in DIMENSIONS.items()))
    return "\n\n".join(parts)


def review_one(client, model: str, task_dir: Path, task) -> dict:
    last = None
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model=model, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": task_bundle(task_dir, task)}])
            out = json.loads(r.choices[0].message.content)
            scores = {d: int(out["scores"][d]["score"]) for d in DIMENSIONS}
            return {"task_id": task.id, "dir": task_dir.name, "type": task.verifier_type,
                    "pass_rate": task.metadata.pass_rate, "scores": scores,
                    "why": {d: out["scores"][d].get("why", "") for d in DIMENSIONS},
                    "mean": round(mean(scores.values()), 2), "overall": int(out.get("overall", 0)),
                    "top_issue": out.get("top_issue", ""), "keep": bool(out.get("keep")),
                    "tokens": [r.usage.prompt_tokens, r.usage.completion_tokens]}
        except Exception as e:      # noqa: BLE001
            last = e
    return {"task_id": task.id, "dir": task_dir.name, "error": repr(last)[:300]}


def review_run(reg, run_id: str, run_dir: Path, model: str, workers: int = 4) -> tuple[Path, dict]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    tasks = [t for t in reg.tasks(run_id, "accepted") if t.metadata.gym_task_dir]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda t: review_one(client, model, Path(t.metadata.gym_task_dir), t), tasks))
    ok = [r for r in rows if "scores" in r]
    summary = {
        "model": model, "run_id": run_id, "n_tasks": len(rows), "n_reviewed": len(ok),
        "dimension_means": {d: round(mean(r["scores"][d] for r in ok), 2) for d in DIMENSIONS} if ok else {},
        "average_score": round(mean(r["mean"] for r in ok), 2) if ok else None,
        "average_overall": round(mean(r["overall"] for r in ok), 2) if ok else None,
        "keep_rate": round(sum(r["keep"] for r in ok) / len(ok), 2) if ok else None,
        "tasks": rows,
    }
    safe = model.replace("/", "_")
    js = run_dir / f"review_{safe}.json"
    js.write_text(json.dumps(summary, indent=1))
    md = run_dir / f"review_{safe}.md"
    md.write_text(to_markdown(summary))
    return md, summary


def to_markdown(s: dict) -> str:
    dims = list(DIMENSIONS)
    L = [f"# Independent task review — {s['model']}", "",
         f"Run `{s['run_id']}` · {s['n_reviewed']}/{s['n_tasks']} tasks reviewed · "
         f"**average score {s['average_score']} / 5** · reviewer overall {s['average_overall']} · "
         f"keep rate {s['keep_rate']}", "", "## Dimensions", ""]
    L += [f"- **{d}** ({s['dimension_means'].get(d)}): {DIMENSIONS[d]}" for d in dims]
    L += ["", "## Per task", "", "| task | type | pass@k | " + " | ".join(dims) + " | mean | keep | top issue |",
          "|---|---|---:|" + "---:|" * len(dims) + "---:|---|---|"]
    for r in s["tasks"]:
        if "scores" not in r:
            L.append(f"| {r['dir']} | error: {r['error'][:80]} |")
            continue
        L.append(f"| {r['dir']} | {r['type']} | {r['pass_rate']} | " +
                 " | ".join(str(r["scores"][d]) for d in dims) +
                 f" | {r['mean']} | {'yes' if r['keep'] else 'no'} | {r['top_issue'][:160]} |")
    L += ["", "## Reviewer notes", ""]
    for r in s["tasks"]:
        if "scores" in r:
            L += [f"### {r['dir']} — {r['mean']}/5", ""] + \
                 [f"- **{d} {r['scores'][d]}**: {r['why'][d]}" for d in dims] + [""]
    return "\n".join(L) + "\n"
