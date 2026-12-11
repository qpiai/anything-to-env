import json
from pathlib import Path

import pytest

from envfactory.compiler.verifiers.base import Verifier
from envfactory.config import load_config
from envfactory.llm.fake import FakeLLMClient
from envfactory.orchestrator.context import Ctx
from envfactory.registry.db import Registry
from envfactory.sandbox.runner import Runner
from envfactory.schemas import (EnvironmentSpec, JobSpec, Provenance, SeedRecord, TaskSpec,
                                TaxonomyNode, VerifierSpec)

SEED_TEXT = ("Domestic per diem is USD 65 per full travel day. International per diem is USD 85 "
             "per full travel day. On the departure and return day the traveller receives 75% of the "
             "per diem. Hotel caps are USD 220 in Tier-1 cities and USD 160 elsewhere. " * 3)


@pytest.fixture
def cfg():
    c = load_config()
    c.sandbox.backend = "subprocess"     # tests never need docker
    c.qa.gym_gate = False
    c.qa.pass_at_k = 4
    c.qa.judge_panel_size = 2
    return c


@pytest.fixture
def seed():
    return SeedRecord(id="seed0001", content=SEED_TEXT, modality="text", tags=["per_diem"],
                      provenance=Provenance(source_type="file", uri="/x/travel.md", title="travel.md"),
                      quality_score=5, taskability={"taskable": True, "verifier_types": ["exact_answer"],
                                                    "task_idea": "compute a per diem"}, status="kept")


@pytest.fixture
def exact_task():
    return TaskSpec(
        id="task000000000001", seed_ids=["seed0001"], taxonomy_tags=["per_diem"],
        verifier_type="exact_answer",
        instruction=("Read /app/docs/travel.md. An employee takes a 5-day international trip (3 full "
                     "days plus departure and return days). What is the total per diem in USD?\n"
                     "End your reply with a final line of the form `Answer: <your answer>`."),
        environment=EnvironmentSpec(files={"docs/travel.md": SEED_TEXT}),
        verifier=VerifierSpec(type="exact_answer", gold_answer="382.5", answer_format="number",
                              tolerance=0.01),
        reference_solution="3*85 + 2*0.75*85 = 255 + 127.5 = 382.5\nAnswer: 382.5")


@pytest.fixture
def exec_task():
    return TaskSpec(
        id="task000000000002", seed_ids=["seed0001"], taxonomy_tags=["per_diem"],
        verifier_type="execution",
        instruction=("Implement `per_diem(trip_type: str, full_days: int) -> float` in /app/solution.py: "
                     "65 per full day for 'domestic', 85 for 'international', plus 75% of the rate for each "
                     "of the departure and return days. Raise ValueError for any other trip_type. "
                     "Use only the Python standard library."),
        verifier=VerifierSpec(
            type="execution", solution_path="solution.py",
            starter_code="def per_diem(trip_type, full_days):\n    raise NotImplementedError\n",
            test_code=("import unittest\nfrom solution import per_diem\n"
                       "class T(unittest.TestCase):\n"
                       "    def test_dom(self):\n        self.assertAlmostEqual(per_diem('domestic', 2), 227.5)\n"
                       "    def test_int(self):\n        self.assertAlmostEqual(per_diem('international', 3), 382.5)\n"
                       "    def test_bad(self):\n        self.assertRaises(ValueError, per_diem, 'space', 1)\n")),
        reference_solution=("def per_diem(trip_type, full_days):\n"
                            "    rates = {'domestic': 65, 'international': 85}\n"
                            "    if trip_type not in rates:\n        raise ValueError(trip_type)\n"
                            "    r = rates[trip_type]\n    return r * full_days + 2 * 0.75 * r\n"))


def make_ctx(tmp_path: Path, cfg, llm) -> Ctx:
    job = JobSpec(run_id="testrun", goal="Answer questions about travel policy", mode="data",
                  taxonomy=[TaxonomyNode(id="per_diem", name="Per diem", description="per diem rules",
                                         target_share=1.0)],
                  target_tasks=2, allowed_verifier_types=["exact_answer", "rubric", "execution"])
    reg = Registry(tmp_path / "registry.db")
    reg.save_job(job)
    runner = Runner("subprocess", timeout_s=30)
    ver = Verifier(runner, tmp_path / "staging", run_id=job.run_id, goal=job.goal,
                   judge_model="x", judge_base_url="http://127.0.0.1:9")
    return Ctx(cfg=cfg, llm=llm, reg=reg, job=job, run_dir=tmp_path, verifier=ver)


@pytest.fixture
def make(tmp_path, cfg):
    def _make(responses):
        return make_ctx(tmp_path, cfg, FakeLLMClient(responses))
    return _make


def dumps(x):
    return json.dumps(x)
