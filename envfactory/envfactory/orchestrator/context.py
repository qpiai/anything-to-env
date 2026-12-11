"""Everything a stage needs, in one object."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from envfactory.compiler.verifiers.base import Verifier
from envfactory.config import Config
from envfactory.registry.db import Funnel, Registry
from envfactory.schemas import JobSpec


@dataclass
class Ctx:
    cfg: Config
    llm: object                 # LLMClient | FakeLLMClient
    reg: Registry
    job: JobSpec
    run_dir: Path
    verifier: Verifier

    @property
    def funnel(self) -> Funnel:
        return Funnel(self.reg, self.job.run_id)

    @property
    def run_id(self) -> str:
        return self.job.run_id
