"""Deterministic checks (code, no LLM -- except that grading a rubric task calls its judge).

    structural_problems(task)     schema/field rules per verifier type (instant)
    leak_problems(task)           gold / reference text in the instruction or files
    run_static(ctx, task, runs)   reference scores 1.0 on `runs` of `runs`; every
                                  no-op scores 0.0; execution: starter fails, runtime ok
"""

from __future__ import annotations

import ast
import re

from envfactory.refinery.dedup import ngram_overlap, norm_for_hash
from envfactory.schemas import TaskSpec

NOOP_ANSWERS = ["", "I don't know.", "Answer: I don't know"]


def structural_problems(task: TaskSpec) -> list[str]:
    p: list[str] = []
    v = task.verifier
    ins = task.instruction.strip()
    if len(ins) < 30:
        p.append("instruction_missing: the instruction is empty or too short")
    if not task.reference_solution.strip():
        p.append("no_reference: the reference solution is empty")
    for path in task.environment.files:
        if path.startswith(("tests/", "solution/")):
            p.append(f"bad_file_path: {path} would expose verifier assets")
    if task.verifier_type == "exact_answer":
        if not (v.gold_answer or "").strip():
            p.append("no_gold: gold_answer is empty")
        elif len(v.gold_answer) > 200:
            p.append("gold_too_long: gold_answer must be <= 200 chars and unambiguous")
        if "Answer:" not in ins:
            p.append("no_answer_format: the instruction must ask for a final line `Answer: <...>`")
    elif task.verifier_type == "rubric":
        n = len(v.criteria)
        if not 4 <= n <= 10:
            p.append(f"criteria_count: rubric needs 4-10 atomic criteria, has {n}")
        if not v.auto_fail:
            p.append("no_auto_fail: rubric needs 1-2 auto-fail criteria")
        req = sum(bool(c.get("required")) for c in v.criteria)
        if n and not 1 <= req <= max(1, n - 1):
            p.append(f"required_criteria: mark 1..{max(1, n - 1)} criteria as required (the results the "
                     f"instruction makes mandatory), has {req}")
        ids = [c["id"] for c in v.criteria]
        if len(set(ids)) != len(ids):
            p.append("criteria_ids: criterion ids must be unique")
    else:
        for name, code in (("starter_code", v.starter_code), ("test_code", v.test_code)):
            if not (code or "").strip():
                p.append(f"no_{name}: {name} is empty")
                continue
            try:
                ast.parse(code)
            except SyntaxError as e:
                p.append(f"syntax_{name}: {name} does not parse ({e.msg} line {e.lineno})")
        if v.test_code and "unittest" not in v.test_code:
            p.append("tests_not_unittest: test_code must be a unittest module (no pytest in the world)")
        sol = v.solution_path or "solution.py"
        if f"/app/{sol}" not in ins:
            p.append(f"solution_path_unstated: the instruction must name /app/{sol}")
        if v.test_code and v.starter_code:
            try:
                funcs = {n.name for n in ast.walk(ast.parse(v.starter_code))
                         if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
                missing = [f for f in funcs if f not in ins and not f.startswith("_")]
                if missing:
                    p.append(f"interface_unstated: the instruction does not name {missing}")
            except SyntaxError:
                pass
    return p


def _answer_tokens(gold: str) -> bool:
    """Is the gold answer distinctive enough that seeing it in the instruction is a leak?"""
    g = norm_for_hash(gold)
    return len(g) >= 4 or bool(re.search(r"\d{3,}", g))


def leak_problems(task: TaskSpec) -> list[str]:
    p: list[str] = []
    ins = task.instruction
    v = task.verifier
    if task.verifier_type == "exact_answer" and v.gold_answer and _answer_tokens(v.gold_answer):
        g = re.escape(norm_for_hash(v.gold_answer))
        if re.search(rf"(?<![\w.]){g}(?![\w])", norm_for_hash(ins)):
            p.append(f"leak_gold: the gold answer {v.gold_answer!r} appears in the instruction")
    ref = task.reference_solution
    if task.verifier_type != "exact_answer" and len(ref.split()) >= 12:
        if ngram_overlap(ref, ins) > 0.5:
            p.append("leak_reference: the reference solution overlaps the instruction (>0.5 8-gram)")
        env_text = "\n".join(c for path, c in task.environment.files.items()
                             if path != (v.solution_path or "solution.py"))
        if env_text and ngram_overlap(ref, env_text) > 0.5:
            p.append("leak_reference_files: the reference solution is already in the workspace files")
    return p


def run_static(ctx, task: TaskSpec, runs: int) -> tuple[bool, dict, list[str]]:
    """Returns (passed, report, problems). Problems are `code: note` strings."""
    problems = structural_problems(task) + leak_problems(task)
    report: dict = {"structural": problems[:], "ref_rewards": [], "noop_rewards": []}
    if problems:
        return False, report, problems
    ver = ctx.verifier
    for _ in range(runs):
        r = ver.grade_result(task, task.reference_solution)
        report["ref_rewards"].append(r.reward)
        if r.reward is None or r.reward < 1.0:
            report["ref_output"] = (r.error + "\n" + r.stdout)[-1500:]
            problems.append(f"reference_fails: the reference solution scored {r.reward} "
                            f"(must be 1.0 on {runs}/{runs}). Grader output: {report['ref_output'][-700:]}")
            return False, report, problems
    noops: list[str | None] = [None] if task.verifier_type == "execution" else NOOP_ANSWERS
    for ans in noops:
        r = ver.grade_result(task, ans)
        report["noop_rewards"].append(r.reward)
        if r.reward is None:
            problems.append(f"noop_no_verdict: the verifier gave no verdict on a no-op answer: {r.error}")
        elif r.reward > 0.0:
            what = "the unchanged starter code" if ans is None else f"the no-op answer {ans!r}"
            problems.append(f"noop_scores: {what} scored {r.reward} (must be 0.0)")
    return not problems, report, problems
