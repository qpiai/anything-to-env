"""Architect (code): builds the JobSpec, runs the stages, enforces budgets, writes
the funnel, and loops on coverage.

Stages (each resumable: it reads the registry and skips finished items):
    ingest -> analyze -> [crawl] -> refine -> compile -> qa -> export -> report
"""

from __future__ import annotations

import logging
import math
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from envfactory.acquisition.ingest import ingest
from envfactory.compiler import designer
from envfactory.compiler.designer import Proposal
from envfactory.compiler.revision_loop import compile_proposal
from envfactory.compiler.verifiers.base import Verifier
from envfactory.config import PKG_ROOT, Config
from envfactory.llm.client import BudgetExceeded, LLMClient
from envfactory.orchestrator.context import Ctx
from envfactory.orchestrator.goal_analyst import analyze
from envfactory.qa import difficulty, doctor, judge_panel, redteam, static_checks
from envfactory.refinery import quality, taskability
from envfactory.refinery.dedup import NearDupIndex, sha
from envfactory.refinery.normalize import heuristic_problem, strip_repeated_lines
from envfactory.refinery.tagger import keyword_tag
from envfactory.registry.db import Registry
from envfactory.registry.export_harbor import task_dirname, write_jsonl, write_task_dir
from envfactory.sandbox.runner import Runner
from envfactory.schemas import JobSpec, SeedRecord, TaskSpec, content_id

log = logging.getLogger("envfactory.architect")
RUNS = PKG_ROOT / "runs"
WORKERS = 4
TERMINAL = ("accepted", "rejected")


def registry() -> Registry:
    return Registry(RUNS / "registry.db")


def new_run_id(goal: str) -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + content_id(goal, n=6)


def make_ctx(cfg: Config, job: JobSpec, llm=None) -> Ctx:
    run_dir = RUNS / job.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    llm = llm or LLMClient(cfg, run_dir)
    judge = cfg.role("judge")
    verifier_env = {}
    runner = Runner(cfg.sandbox.backend, cfg.sandbox.image, cfg.sandbox.timeout_s, cfg.sandbox.mem_mb,
                    verifier_env=verifier_env)
    ver = Verifier(runner, run_dir / "staging", run_id=job.run_id, goal=job.goal,
                   judge_model=judge.model, judge_base_url=judge.base_url or cfg.llm.base_url,
                   timeout_s=cfg.sandbox.timeout_s)
    return Ctx(cfg=cfg, llm=llm, reg=registry(), job=job, run_dir=run_dir, verifier=ver)


def create_job(cfg: Config, goal: str, sources: list[str], target: int | None, hybrid: bool,
               eval_sets: list[str], references: list[str] | None = None,
               reference_note: str = "") -> JobSpec:
    mode = "hybrid" if hybrid else ("data" if sources else "web")
    job = JobSpec(run_id=new_run_id(goal), goal=goal, mode=mode, sources=sources,
                  references=list(references or []), reference_note=reference_note,
                  target_tasks=target or cfg.budgets.target_tasks,
                  allowed_verifier_types=cfg.compiler.allowed_verifier_types,  # type: ignore[arg-type]
                  eval_sets=eval_sets, budgets=cfg.budgets.model_dump())
    registry().save_job(job)
    return job


# ── acquisition ──────────────────────────────────────────────────────────────

def stage_ingest(ctx: Ctx) -> None:
    if not ctx.job.sources:
        return
    sc = ctx.cfg.search
    seeds = ingest(ctx.job.sources, min_tokens=ctx.cfg.refinery.chunk_min_tokens,
                   max_tokens=ctx.cfg.refinery.chunk_max_tokens,
                   crawl={"limit": sc.crawl_limit, "max_depth": sc.crawl_max_depth,
                          "max_breadth": sc.crawl_max_breadth,
                          "instructions": f"Pages useful for: {ctx.job.goal}"})
    new = [s for s in seeds if not ctx.reg.has_seed(ctx.run_id, s.id)]
    ctx.reg.upsert_seeds(ctx.run_id, new)
    for s in new:
        ctx.funnel.seed("ingest", s, "kept", "ingested", f"{s.modality} chunk={s.provenance.chunk_idx}")
    log.info("ingest: %d seeds (%d new) from %d source(s)", len(seeds), len(new), len(ctx.job.sources))
    n_img = sum(bool(s.images) for s in seeds)
    if n_img:
        spec = ctx.cfg.role("target")
        log.warning("ingest: %d image seed(s). Every model role must take images; the "
                    "difficulty check uses llm.target=%s -- if it is text-only, image tasks "
                    "end in calibration errors.", n_img, getattr(spec, "model", None))


def stage_analyze(ctx: Ctx) -> None:
    if ctx.job.taxonomy:
        return
    out = analyze(ctx.llm, ctx.job.goal, ctx.reg.seeds(ctx.run_id), ctx.cfg.compiler.allowed_verifier_types,
                  refs=ctx.refs)
    ctx.job.taxonomy = out.taxonomy
    ctx.job.allowed_verifier_types = out.allowed_verifier_types  # type: ignore[assignment]
    ctx.job.notes = out.notes
    ctx.reg.save_job(ctx.job)
    log.info("taxonomy: %s", ", ".join(f"{n.id}({n.target_share:.2f})" for n in out.taxonomy))


def stage_crawl(ctx: Ctx, node_ids: list[str] | None = None) -> None:
    from envfactory.acquisition.scout import crawl
    nodes = [n for n in ctx.job.taxonomy if node_ids is None or n.id in node_ids]
    seen = {s.provenance.uri for s in ctx.reg.seeds(ctx.run_id)}
    seeds = crawl(ctx.llm, ctx.cfg, ctx.job, nodes, seen_urls=seen,
                  page_budget=ctx.cfg.search.max_pages)
    new = [s for s in seeds if not ctx.reg.has_seed(ctx.run_id, s.id)]
    ctx.reg.upsert_seeds(ctx.run_id, new)
    for s in new:
        ctx.funnel.seed("crawl", s, "kept", "fetched", s.provenance.uri)
    log.info("crawl: %d new seeds from %d node(s)", len(new), len(nodes))


# ── refinery ─────────────────────────────────────────────────────────────────

def _drop(ctx: Ctx, s: SeedRecord, stage: str, reason: str, note: str = "") -> None:
    s.status, s.drop_reason = "dropped", reason
    ctx.funnel.seed(stage, s, "dropped", reason.split(":")[0], note or reason)


def stage_refine(ctx: Ctx) -> None:
    rc = ctx.cfg.refinery
    raw = ctx.reg.seeds(ctx.run_id, "raw")
    if not raw:
        return
    kept_before = ctx.reg.seeds(ctx.run_id, "kept")
    # 1. boilerplate lines repeated across one domain's pages
    by_dom: dict[str, list[SeedRecord]] = defaultdict(list)
    for s in raw:
        if s.provenance.source_type != "file":
            by_dom[s.provenance.uri.split("/")[2] if "//" in s.provenance.uri else "?"].append(s)
    for group in by_dom.values():
        if len(group) >= 3:
            for s, t in zip(group, strip_repeated_lines([g.content for g in group])):
                s.content = t
    alive: list[SeedRecord] = []
    # 2. heuristics, 3. exact dup, 4. near dup
    exact = {sha(s.content + "\0" + "\0".join(s.images)) for s in kept_before}
    near = NearDupIndex(rc.near_dup_jaccard)
    for s in kept_before:
        near.add(s.id, s.content)
    for s in raw:
        prob = heuristic_problem(s.content, s.modality, min_words=rc.min_words, max_words=rc.max_words,
                                 min_alpha=rc.min_alpha_ratio, max_rep=rc.max_repeated_line_ratio,
                                 languages=rc.languages)
        if prob:
            _drop(ctx, s, "refine:heuristic", prob)
            continue
        h = sha(s.content + "\0" + "\0".join(s.images))
        if h in exact:
            _drop(ctx, s, "refine:exact_dup", "exact_dup")
            continue
        exact.add(h)
        if s.images:           # image seeds: the same picture is caught above, by its hash
            alive.append(s)
            continue
        dup, j = near.query(s.content)
        if dup:
            _drop(ctx, s, "refine:near_dup", "near_dup", f"jaccard={j:.2f} with {dup}")
            continue
        near.add(s.id, s.content)
        alive.append(s)
    ctx.reg.upsert_seeds(ctx.run_id, [s for s in raw if s.status == "dropped"])
    bs = rc.batch_size
    batches = [alive[i:i + bs] for i in range(0, len(alive), bs)]

    # 5. quality, 6. taskability + 7. tagging -- batched LLM calls, in parallel
    def refine_batch(batch: list[SeedRecord]) -> None:
        try:
            q = quality.score_batch(ctx.llm, ctx.job.goal, batch)
        except BudgetExceeded:
            raise
        except Exception as e:      # noqa: BLE001
            for s in batch:
                _drop(ctx, s, "refine:quality", "quality_error", str(e)[:200])
            ctx.reg.upsert_seeds(ctx.run_id, batch)
            return
        good = []
        for s in batch:
            it = q.get(s.id)
            if it is None:
                _drop(ctx, s, "refine:quality", "quality_missing")
                continue
            s.quality_score = it.score
            if it.score < rc.min_quality:
                _drop(ctx, s, "refine:quality", f"low_quality:{it.score}", it.reason)
            else:
                good.append(s)
        if good:
            try:
                tk = taskability.judge_batch(ctx.llm, ctx.job.goal, ctx.job.taxonomy,
                                             list(ctx.job.allowed_verifier_types), good)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001
                tk = {}
                log.warning("taskability failed: %s", e)
            for s in good:
                it = tk.get(s.id)
                if it is None:
                    _drop(ctx, s, "refine:taskability", "taskability_missing")
                    continue
                s.taskability = {"taskable": it.taskable, "verifier_types": it.verifier_types,
                                 "task_idea": it.task_idea, "reason": it.reason}
                if not it.taskable:
                    _drop(ctx, s, "refine:taskability", "not_taskable", it.reason)
                    continue
                s.tags = it.tags or s.tags or keyword_tag(s, ctx.job.taxonomy)
                s.status = "kept"
                ctx.funnel.seed("refine", s, "kept", "kept", f"q={s.quality_score} {it.verifier_types}")
        ctx.reg.upsert_seeds(ctx.run_id, batch)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(refine_batch, batches))
    log.info("refine: %d raw -> %d kept", len(raw), len(ctx.reg.seeds(ctx.run_id, "kept")) - len(kept_before))


# ── compile ──────────────────────────────────────────────────────────────────

def _pick_seeds(ctx: Ctx, n_tasks: int, focus: dict[str, int] | None = None) -> list[SeedRecord]:
    """Unused kept seeds, allocated across taxonomy nodes by target_share (or by
    `focus` = {node: tasks still needed}), best quality first."""
    per_seed = ctx.cfg.compiler.tasks_per_seed
    uses = Counter(sid for t in ctx.reg.tasks(ctx.run_id) for sid in t.seed_ids)
    rounds = {sid: math.ceil(n / per_seed) for sid, n in uses.items()}
    pool = [s for s in ctx.reg.seeds(ctx.run_id, "kept")
            if rounds.get(s.id, 0) < ctx.cfg.compiler.max_seed_rounds]
    # unused seeds first, then the least-used; best quality first within a tier
    pool.sort(key=lambda s: (rounds.get(s.id, 0), -(s.quality_score or 0)))
    want = focus or {n.id: math.ceil(n.target_share * n_tasks) for n in ctx.job.taxonomy}
    quota = {k: math.ceil(v / per_seed) for k, v in want.items()}
    chosen: list[SeedRecord] = []
    for s in pool:
        node = next((t for t in s.tags if quota.get(t, 0) > 0), None)
        if node:
            quota[node] -= 1
            chosen.append(s)
    # Fill what the shares could not (nodes without seeds) from the best remaining.
    need = math.ceil(n_tasks / per_seed) - len(chosen)
    if need > 0 and not focus:
        chosen += [s for s in pool if s not in chosen][:need]
    return chosen


def stage_compile(ctx: Ctx, n_tasks: int, focus: dict[str, int] | None = None) -> int:
    seeds = _pick_seeds(ctx, n_tasks, focus)
    allowed = list(ctx.job.allowed_verifier_types)
    log.info("compile: %d seeds -> ~%d drafts", len(seeds), len(seeds) * ctx.cfg.compiler.tasks_per_seed)
    made = 0

    existing: dict[str, list[TaskSpec]] = defaultdict(list)
    for t in ctx.reg.tasks(ctx.run_id):
        for sid in t.seed_ids:
            existing[sid].append(t)

    def one(seed: SeedRecord) -> int:
        prior = existing.get(seed.id, [])
        round_no = math.ceil(len(prior) / ctx.cfg.compiler.tasks_per_seed)
        avoid = [(t.instruction or t.metadata.proposal.get("brief", ""))[:300] for t in prior]
        try:
            props = designer.design(ctx.llm, ctx.job.goal, seed, ctx.cfg.compiler.tasks_per_seed, allowed,
                                    round_no=round_no, avoid=avoid, refs=ctx.refs)
        except BudgetExceeded:
            raise
        except Exception as e:      # noqa: BLE001
            ctx.funnel.seed("compile:design", seed, "dropped", "design_failed", str(e)[:300])
            return 0
        if not props:
            ctx.funnel.seed("compile:design", seed, "dropped", "no_proposals")
        n = 0
        for i, p in enumerate(props):
            try:
                task = compile_proposal(ctx, p, seed, len(prior) + i)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001
                log.exception("compile crashed for seed %s", seed.id)
                ctx.funnel.seed("compile:author", seed, "dropped", "compile_crash", str(e)[:300])
                continue
            ctx.reg.upsert_task(ctx.run_id, task)
            if task.status == "rejected":
                ctx.funnel.task("compile", task, "dropped", task.reject_reason,
                                task.metadata.qa_report.get("last_problems", "")[:500])
            else:
                ctx.funnel.task("compile", task, "kept", "drafted", task.verifier_type)
                n += 1
        return n

    with ThreadPoolExecutor(WORKERS) as pool:
        for n in pool.map(one, seeds):
            made += n
    return made


# ── QA ───────────────────────────────────────────────────────────────────────

ORDER = ["draft", "passed_static", "passed_judges", "passed_redteam", "calibrated"]


def _reject(ctx: Ctx, task: TaskSpec, stage: str, reason: str, note: str = "") -> TaskSpec:
    task.status, task.reject_reason = "rejected", f"{stage}:{reason}"
    ctx.reg.upsert_task(ctx.run_id, task)
    ctx.funnel.task(stage, task, "dropped", reason.split(":")[0], note or reason)
    return task


def _keep(ctx: Ctx, task: TaskSpec, stage: str, status: str, note: str = "") -> None:
    task.status = status  # type: ignore[assignment]
    ctx.reg.upsert_task(ctx.run_id, task)
    ctx.funnel.task(stage, task, "kept", "passed", note)


def _dedup_indexes(ctx: Ctx) -> tuple[NearDupIndex, NearDupIndex]:
    q = ctx.cfg.qa
    reg_idx = NearDupIndex(q.registry_dup_jaccard)
    for t in ctx.reg.accepted_other_runs(ctx.run_id) + ctx.reg.tasks(ctx.run_id, "accepted"):
        reg_idx.add(t.id, t.instruction + "\n" + (t.verifier.gold_answer or ""))
    eval_idx = NearDupIndex(q.eval_contam_jaccard)
    import json as _json
    for path in ctx.job.eval_sets:
        for i, line in enumerate(Path(path).read_text().splitlines()):
            if line.strip():
                row = _json.loads(line)
                text = " ".join(str(row.get(k, "")) for k in ("question", "prompt", "input", "problem",
                                                               "answer", "output", "target"))
                eval_idx.add(f"{Path(path).name}:{i}", text)
    return reg_idx, eval_idx


def qa_task(ctx: Ctx, task: TaskSpec, reg_idx: NearDupIndex, eval_idx: NearDupIndex,
            dedup_lock) -> TaskSpec:
    q = ctx.cfg.qa
    rep = task.metadata.qa_report
    if task.status == "draft":
        ok, r, problems = static_checks.run_static(ctx, task, q.determinism_runs)
        rep["static"] = r
        if not ok:
            return _reject(ctx, task, "qa:static", problems[0].split(":")[0], "; ".join(problems)[:500])
        _keep(ctx, task, "qa:static", "passed_static")
    if task.status == "passed_static":
        ok, verdicts, reason = judge_panel.run_panel(ctx, task)
        rep["judges"] = verdicts
        if not ok:
            return _reject(ctx, task, "qa:judges", reason.split(":")[0], reason)
        # 3. dedup + decontamination (cheap; serialised so two near-identical tasks
        # of this run cannot both pass)
        text = task.instruction + "\n" + (task.verifier.gold_answer or "")
        with dedup_lock:
            dup, j = reg_idx.query(text)
            contam, jc = eval_idx.query(text)
            rep["dedup"] = {"registry_match": dup, "registry_jaccard": round(j, 3),
                            "eval_match": contam, "eval_jaccard": round(jc, 3)}
            if dup:
                return _reject(ctx, task, "qa:dedup", "duplicate", f"jaccard={j:.2f} with {dup}")
            if contam:
                return _reject(ctx, task, "qa:dedup", "eval_contaminated", f"jaccard={jc:.2f} with {contam}")
            reg_idx.add(task.id, text)
        _keep(ctx, task, "qa:judges", "passed_judges")
    if task.status == "passed_judges":
        ok, r, reason = redteam.run_redteam(ctx, task)
        rep["redteam"] = r
        if not ok:
            return _reject(ctx, task, "qa:redteam", reason.split(":")[0], reason)
        _keep(ctx, task, "qa:redteam", "passed_redteam")
    if task.status == "passed_redteam":
        d = difficulty.calibrate(ctx, task)
        rep["difficulty"] = {k: v for k, v in d.items() if k != "attempts"}
        task.metadata.pass_rate = d.get("pass_rate")
        task.metadata.target_rewards = d.get("rewards", [])
        bucket = d["bucket"]
        if bucket == "error":
            return _reject(ctx, task, "qa:difficulty", "calibration_error", d.get("reason", ""))
        if bucket == "too_easy":
            return _reject(ctx, task, "qa:difficulty", "too_easy", f"pass@{d['k']}={d['pass_rate']}")
        if bucket == "zero":
            dr = doctor.diagnose(ctx, task, d["attempts"])
            rep["doctor"] = dr.model_dump()
            if dr.overall == "genuinely_hard":
                bucket = "frontier"
                ctx.funnel.task("qa:doctor", task, "kept", "genuinely_hard", dr.diagnoses[0].why if dr.diagnoses else "")
            elif not task.metadata.repaired:
                ctx.funnel.task("qa:doctor", task, "repaired", dr.overall, dr.fix)
                return _repair(ctx, task, dr)
            else:
                return _reject(ctx, task, "qa:doctor", dr.overall, dr.fix)
        task.metadata.difficulty_bucket = bucket
        _keep(ctx, task, "qa:difficulty", "calibrated", f"{bucket} pass_rate={d['pass_rate']}")
    if task.status == "calibrated" and q.gate != "none":
        fmt = "gym" if q.gate == "gym" else "harbor"
        d = write_task_dir(task, ctx.run_dir / "gate", run_id=ctx.run_id, goal=ctx.job.goal,
                           judge_model=ctx.verifier.judge_model, judge_base_url=ctx.verifier.judge_base_url,
                           timeout_s=ctx.cfg.sandbox.timeout_s, fmt=fmt)
        try:
            if q.gate == "gym":
                from envfactory.qa.gym_gate import run_gym_gate
                g = run_gym_gate(d, repeats=q.gate_repeats)
            else:
                from envfactory.qa.harbor_gate import gate_one
                g = gate_one(d, repeats=q.gate_repeats)
        except Exception as e:      # noqa: BLE001
            g = {"passed": False, "reason": f"{q.gate} gate crashed: {e}"}
        g["gate"] = q.gate
        rep["gate"] = g
        if not g["passed"]:
            return _reject(ctx, task, f"qa:{q.gate}_gate", "gate_failed", g["reason"])
        ctx.funnel.task(f"qa:{q.gate}_gate", task, "kept", "passed",
                        f"null={g.get('null_reward')} oracle={g.get('oracle_reward')}")
    if task.status == "calibrated":
        task.status = "accepted"
        ctx.reg.upsert_task(ctx.run_id, task)
        ctx.funnel.task("accepted", task, "kept", task.metadata.difficulty_bucket)
    return task


def _repair(ctx: Ctx, task: TaskSpec, dr) -> TaskSpec:
    """One repair attempt for a zero-pass task the doctor called broken."""
    seeds = {s.id: s for s in ctx.reg.seeds(ctx.run_id)}
    seed = seeds.get(task.seed_ids[0]) if task.seed_ids else None
    if seed is None or not task.metadata.proposal:
        return _reject(ctx, task, "qa:doctor", dr.overall, "no seed/proposal to repair from")
    fb = f"- doctor: target model scored 0 in every attempt; diagnosis {dr.overall}: {dr.fix}"
    prev = task.model_dump_json(include={"instruction", "verifier", "environment"})[:16000]
    new = compile_proposal(ctx, Proposal(**task.metadata.proposal), seed, 0, feedback=fb, previous=prev,
                           max_rounds=1)
    new.id = task.id
    new.metadata.repaired = True
    if new.status == "rejected":
        return _reject(ctx, new, "qa:doctor", dr.overall, f"repair failed: {new.reject_reason}")
    ctx.reg.upsert_task(ctx.run_id, new)
    return new          # status draft: QA runs again from the start


def stage_qa(ctx: Ctx) -> None:
    import threading
    reg_idx, eval_idx = _dedup_indexes(ctx)
    lock = threading.Lock()

    def one(task: TaskSpec) -> TaskSpec:
        for _ in range(2):          # second pass only for a repaired task (back to draft)
            try:
                task = qa_task(ctx, task, reg_idx, eval_idx, lock)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001
                log.exception("QA crashed on %s", task.id)
                return _reject(ctx, task, "qa:error", "qa_crash", str(e)[:300])
            if task.status in TERMINAL:
                break
        return task

    pending = [t for t in ctx.reg.tasks(ctx.run_id) if t.status not in TERMINAL]
    log.info("qa: %d task(s) to check", len(pending))
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, pending))


# ── coverage loop ────────────────────────────────────────────────────────────

def coverage(ctx: Ctx) -> dict[str, dict]:
    acc = Counter(t for task in ctx.reg.tasks(ctx.run_id, "accepted") for t in task.taxonomy_tags[:1])
    return {n.id: {"target": math.ceil(n.target_share * ctx.job.target_tasks), "accepted": acc.get(n.id, 0)}
            for n in ctx.job.taxonomy}


def run_all(ctx: Ctx) -> None:
    job, cfg = ctx.job, ctx.cfg
    try:
        ctx.llm.stage = "ingest"
        stage_ingest(ctx)
        stage_analyze(ctx)
        if job.mode in ("web", "hybrid") and not ctx.reg.seeds(ctx.run_id):
            stage_crawl(ctx)
        elif job.mode == "hybrid":
            stage_refine(ctx)
            cov = coverage(ctx)
            kept_tags = Counter(t for s in ctx.reg.seeds(ctx.run_id, "kept") for t in s.tags)
            thin = [n for n in cov if kept_tags.get(n, 0) * cfg.compiler.tasks_per_seed < cov[n]["target"]]
            if thin:
                stage_crawl(ctx, thin)
        stage_refine(ctx)
        drafts_wanted = math.ceil(job.target_tasks * cfg.compiler.oversample)
        stage_compile(ctx, drafts_wanted)
        stage_qa(ctx)
        for rnd in range(cfg.budgets.max_acquisition_rounds):
            accepted = len(ctx.reg.tasks(ctx.run_id, "accepted"))
            if accepted >= job.target_tasks:
                break
            cov = coverage(ctx)
            gaps = {n: max(0, c["target"] - c["accepted"]) for n, c in cov.items()}
            gaps = {n: g for n, g in gaps.items() if g > 0}
            log.info("coverage round %d: %d/%d accepted; gaps %s", rnd + 1, accepted, job.target_tasks, gaps)
            if job.mode in ("web", "hybrid"):
                stage_crawl(ctx, list(gaps))
                stage_refine(ctx)
            # survival so far sets how many drafts to ask for
            total = len(ctx.reg.tasks(ctx.run_id))
            surv = max(0.15, accepted / max(1, total))
            need = math.ceil((job.target_tasks - accepted) / surv)
            focus = {n: math.ceil(g / surv) for n, g in gaps.items()}
            made = stage_compile(ctx, need, focus) or stage_compile(ctx, need)
            if not made:
                log.info("coverage: no unused seeds left to compile")
                break
            stage_qa(ctx)
    except BudgetExceeded as e:
        log.warning("budget exhausted: %s -- finishing with what is accepted", e)


# ── export ───────────────────────────────────────────────────────────────────

def stage_export(ctx: Ctx, out: Path, fmt: str | None = None) -> Path:
    """Write every accepted task as a Harbor task dir (``fmt``: harbor | gym)."""
    fmt = fmt or ctx.cfg.export.format
    out = Path(out)
    tasks = ctx.reg.tasks(ctx.run_id, "accepted")
    if out.exists():
        for child in out.iterdir():
            if child.is_dir() and (child / "task.toml").exists():
                shutil.rmtree(child)
    out.mkdir(parents=True, exist_ok=True)
    import json as _json
    names = {}
    for t in tasks:
        d = write_task_dir(t, out, run_id=ctx.run_id, goal=ctx.job.goal,
                           judge_model=ctx.verifier.judge_model, judge_base_url=ctx.verifier.judge_base_url,
                           timeout_s=ctx.cfg.sandbox.timeout_s, fmt=fmt)
        g = t.metadata.qa_report.get("gate") or t.metadata.qa_report.get("gym_gate")
        if g:   # the gate's evidence, beside the task it proves
            (d / "gate.json").write_text(_json.dumps(
                {"gate": g.get("gate", "gym"), "passed": g["passed"], "null_reward": g.get("null_reward"),
                 "oracle_reward": g.get("oracle_reward"), "image_gb": g.get("image_gb"),
                 "checks": g.get("checks", {})}, indent=2, default=str))
        names[t.id] = d.name
        t.metadata.gym_task_dir = str(d)
        ctx.reg.upsert_task(ctx.run_id, t)
    write_jsonl(tasks, out / "tasks.jsonl", names)
    log.info("export: %d task(s) -> %s (%s format)", len(tasks), out, fmt)
    return out


__all__ = ["create_job", "make_ctx", "registry", "run_all", "stage_ingest", "stage_analyze", "stage_crawl",
           "stage_refine", "stage_compile", "stage_qa", "stage_export", "task_dirname"]
