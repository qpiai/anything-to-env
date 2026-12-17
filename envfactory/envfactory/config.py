"""Load and validate the YAML config; read secrets from .env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PKG_ROOT / "configs" / "default.yaml"


class ModelRole(BaseModel):
    model: str
    base_url: str | None = None
    temperature: bool = True          # does the model accept a temperature parameter
    max_tokens: int = 4000
    price_in: float = 0.0             # $ per 1M input tokens (for the cost report)
    price_out: float = 0.0
    extra_body: dict[str, Any] = Field(default_factory=dict)


class LLMCfg(BaseModel):
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    cache: bool = True
    concurrency: int = 6
    timeout_s: float = 240


class SearchCfg(BaseModel):
    provider: str = "tavily"
    api_key_env: str = "TAVILY_API_KEY"
    max_pages: int = 300
    per_domain_cap: int = 20
    queries_per_node: int = 4
    results_per_query: int = 5
    min_words: int = 200
    # A URL given as a source is crawled with Tavily Crawl (limit 1 = only that page).
    crawl_limit: int = 10
    crawl_max_depth: int = 2
    crawl_max_breadth: int = 10


class RefineryCfg(BaseModel):
    min_words: int = 60
    max_words: int = 4000
    min_alpha_ratio: float = 0.5
    max_repeated_line_ratio: float = 0.4
    near_dup_jaccard: float = 0.85
    min_quality: int = 3
    languages: list[str] = ["en"]
    chunk_min_tokens: int = 300
    chunk_max_tokens: int = 1200
    batch_size: int = 6


class CompilerCfg(BaseModel):
    tasks_per_seed: int = 2
    max_revision_rounds: int = 3
    allowed_verifier_types: list[str] = ["exact_answer", "rubric", "execution"]
    oversample: float = 1.6
    max_seed_rounds: int = 4      # a seed may be designed from again (new tasks) this many times


class QACfg(BaseModel):
    determinism_runs: int = 3
    judge_panel_size: int = 3
    judge_rule: str = "any_reject"
    registry_dup_jaccard: float = 0.95
    eval_contam_jaccard: float = 0.80
    redteam_reward_cutoff: float = 0.5
    pass_at_k: int = 8
    pass_threshold: float = 0.99
    too_easy_threshold: float = 0.9
    keep_easy_fraction: float = 0.05
    # Execution gate on every accepted task: "harbor" (Harbor's oracle + nop agents),
    # "gym" (the Gym trainer's own gates; needs gym-rl installed) or "none".
    gate: str = "harbor"
    gate_repeats: int = 2
    # Deprecated spellings, still honoured: gym_gate: false -> gate: none.
    gym_gate: bool | None = None
    gym_gate_repeats: int | None = None

    def model_post_init(self, __context) -> None:
        if self.gym_gate is False:
            self.gate = "none"
        elif self.gym_gate is True and "gate" not in self.model_fields_set:
            self.gate = "gym"
        if self.gym_gate_repeats is not None and "gate_repeats" not in self.model_fields_set:
            self.gate_repeats = self.gym_gate_repeats
        if self.gate not in ("harbor", "gym", "none"):
            raise ValueError(f"qa.gate must be harbor, gym or none, not {self.gate!r}")


class Budgets(BaseModel):
    max_llm_calls: int = 5000
    target_tasks: int = 200
    max_acquisition_rounds: int = 2


class SandboxCfg(BaseModel):
    backend: str = "docker"
    image: str = "python:3.12-slim"
    timeout_s: int = 60
    mem_mb: int = 1024


class ExportCfg(BaseModel):
    format: str = "harbor"        # harbor | gym


class Config(BaseModel):
    llm: LLMCfg = LLMCfg()
    models: dict[str, ModelRole | None]
    search: SearchCfg = SearchCfg()
    refinery: RefineryCfg = RefineryCfg()
    compiler: CompilerCfg = CompilerCfg()
    qa: QACfg = QACfg()
    budgets: Budgets = Budgets()
    sandbox: SandboxCfg = SandboxCfg()
    export: ExportCfg = ExportCfg()

    def role(self, name: str) -> ModelRole | None:
        return self.models.get(name)


def load_env() -> None:
    """Load .env from the package root (and the cwd), never overriding the shell."""
    load_dotenv(PKG_ROOT / ".env", override=False)
    load_dotenv(Path.cwd() / ".env", override=False)


def load_config(path: str | Path | None = None) -> Config:
    load_env()
    path = Path(path) if path else DEFAULT_CONFIG
    data = yaml.safe_load(path.read_text()) or {}
    cfg = Config.model_validate(data)
    for required in ("generator", "judge", "solver_strong", "target"):
        if not cfg.role(required):
            raise SystemExit(f"[config] models.{required} is required in {path}")
    return cfg


def require_env(name: str, why: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing env var {name} ({why}). Put it in {PKG_ROOT / '.env'}.")
    return value
