"""envfactory CLI.

    envfactory run --goal "..." [--sources PATH_OR_URL ...] [--target-tasks N] [--hybrid]
    envfactory ingest  --run ID --sources ...
    envfactory crawl   --run ID
    envfactory refine  --run ID
    envfactory compile --run ID [--n N]
    envfactory qa      --run ID
    envfactory export  --run ID --out DIR
    envfactory report  --run ID
    envfactory gym-check --path DIR      # Gym's own loader + gates on exported tasks
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.logging import RichHandler

from envfactory.config import load_config
from envfactory.orchestrator import architect as A
from envfactory.report import funnel

app = typer.Typer(add_completion=False, help="Env Factory: anything -> gated Gym RL environments.")
console = Console()


def _setup_logging(verbose: bool) -> None:
    handler = RichHandler(console=console, show_path=False)
    handler.addFilter(lambda r: verbose or not r.name.startswith(("httpx", "httpcore", "openai")))
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(message)s",
                        handlers=[handler])
    for noisy in ("httpx", "openai", "trafilatura", "urllib3", "datasketch"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _ctx(run: str, config: Optional[Path]):
    cfg = load_config(config)
    job = A.registry().load_job(run)
    return A.make_ctx(cfg, job)


def _finish(ctx, out: Optional[Path]) -> None:
    out = out or (A.RUNS / ctx.run_id / "gym_tasks")
    A.stage_export(ctx, out)
    md, js = funnel.write(ctx.reg, ctx.run_id, ctx.run_dir)
    # soft_wrap: long paths stay on one line when output goes to a file/pipe
    console.print(f"[bold green]tasks:[/] {out}\n[bold green]report:[/] {md}\n"
                  f"[bold]LLM cost this process:[/] ${ctx.llm.total_cost():.2f}", soft_wrap=True)


@app.command()
def run(goal: str = typer.Option(..., help="What capability to train"),
        sources: Optional[List[str]] = typer.Option(None, help="Files, folders or URLs (Mode A)"),
        target_tasks: Optional[int] = typer.Option(None, help="How many accepted tasks to aim for"),
        hybrid: bool = typer.Option(False, help="Ingest sources, then crawl to fill gaps"),
        eval_sets: Optional[List[str]] = typer.Option(None, help="Eval JSONL files for decontamination"),
        out: Optional[Path] = typer.Option(None, help="Export dir (default runs/<id>/gym_tasks)"),
        config: Optional[Path] = typer.Option(None, help="Config YAML"),
        verbose: bool = False) -> None:
    """All stages in order: ingest/crawl -> refine -> compile -> qa -> export -> report."""
    _setup_logging(verbose)
    cfg = load_config(config)
    job = A.create_job(cfg, goal, list(sources or []), target_tasks, hybrid, list(eval_sets or []))
    console.print(f"[bold]run_id:[/] {job.run_id}  mode={job.mode}  target={job.target_tasks}")
    ctx = A.make_ctx(cfg, job)
    A.run_all(ctx)
    _finish(ctx, out)


@app.command()
def ingest(run: str = typer.Option(...), sources: List[str] = typer.Option(...),
           config: Optional[Path] = None) -> None:
    _setup_logging(False)
    ctx = _ctx(run, config)
    ctx.job.sources = list(dict.fromkeys(ctx.job.sources + list(sources)))
    ctx.reg.save_job(ctx.job)
    A.stage_ingest(ctx)


@app.command()
def crawl(run: str = typer.Option(...), config: Optional[Path] = None) -> None:
    _setup_logging(False)
    ctx = _ctx(run, config)
    A.stage_analyze(ctx)
    A.stage_crawl(ctx)


@app.command()
def refine(run: str = typer.Option(...), config: Optional[Path] = None) -> None:
    _setup_logging(False)
    ctx = _ctx(run, config)
    A.stage_analyze(ctx)
    A.stage_refine(ctx)


@app.command(name="compile")
def compile_(run: str = typer.Option(...), n: Optional[int] = typer.Option(None, help="Drafts to aim for"),
             config: Optional[Path] = None) -> None:
    _setup_logging(False)
    ctx = _ctx(run, config)
    A.stage_compile(ctx, n or math.ceil(ctx.job.target_tasks * ctx.cfg.compiler.oversample))


@app.command()
def qa(run: str = typer.Option(...), config: Optional[Path] = None) -> None:
    _setup_logging(False)
    A.stage_qa(_ctx(run, config))


@app.command()
def export(run: str = typer.Option(...), out: Path = typer.Option(Path("./gym_tasks")),
           config: Optional[Path] = None) -> None:
    _setup_logging(False)
    ctx = _ctx(run, config)
    A.stage_export(ctx, out)
    console.print(f"exported to {out}", soft_wrap=True)


@app.command()
def report(run: str = typer.Option(...)) -> None:
    reg = A.registry()
    md, js = funnel.write(reg, run, A.RUNS / run)
    console.print(md.read_text())


@app.command()
def review(run: str = typer.Option(...), model: str = typer.Option("gpt-6.2-astra", help="OpenAI reviewer model"),
           workers: int = 4) -> None:
    """Independent 1-5 review of the run's accepted tasks by an OpenAI model (needs OPENAI_API_KEY)."""
    from envfactory.config import load_env
    from envfactory.qa.external_review import review_run
    _setup_logging(False)
    load_env()
    md, s = review_run(A.registry(), run, A.RUNS / run, model, workers)
    console.print(f"average score: [bold]{s['average_score']}/5[/] over {s['n_reviewed']} tasks "
                  f"{s['dimension_means']}\nreport: {md}", soft_wrap=True)


@app.command(name="gym-check")
def gym_check(path: Path = typer.Option(..., help="A Gym task dir or a folder of them"),
              repeats: int = 1) -> None:
    """Load every task with Gym's Harbor reader and run Gym's execution gates."""
    from gym_rl.envs import harbor

    from envfactory.config import load_env
    from envfactory.qa.gym_gate import run_gym_gate
    load_env()
    dirs = harbor.find_task_dirs(path)
    bad = 0
    for d in dirs:
        g = run_gym_gate(d, repeats=repeats)
        bad += not g["passed"]
        console.print(("[green]GATE_PASS[/] " if g["passed"] else "[red]GATE_FAIL[/] ") + d.name +
                      (f" null={g['null_reward']} oracle={g['oracle_reward']}" if g["passed"] else f": {g['reason']}"))
    console.print(f"{len(dirs) - bad}/{len(dirs)} passed Gym's gates")
    raise typer.Exit(1 if bad else 0)


if __name__ == "__main__":
    app()
