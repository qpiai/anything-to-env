"""Every stage with the FakeLLMClient (no network)."""

from pathlib import Path

from envfactory.acquisition.chunker import chunk
from envfactory.acquisition.ingest import ingest
from envfactory.compiler.designer import Proposal, design
from envfactory.compiler.revision_loop import compile_proposal
from envfactory.llm.client import extract_json
from envfactory.orchestrator import architect as A
from envfactory.orchestrator.goal_analyst import analyze
from envfactory.qa import difficulty, judge_panel, redteam, static_checks
from envfactory.qa.doctor import diagnose
from envfactory.refinery.dedup import NearDupIndex, ngram_overlap
from envfactory.refinery.normalize import heuristic_problem, normalize
from envfactory.report import funnel

SAMPLES = Path(__file__).resolve().parent.parent / "samples" / "policies"


def test_extract_json():
    assert extract_json('noise ```json\n{"a": 1}\n``` tail') == {"a": 1}
    assert extract_json('Sure! [1, 2] ok') == [1, 2]


def test_ingest_samples():
    seeds = ingest([str(SAMPLES)])
    kinds = {s.modality for s in seeds}
    assert {"text", "table", "code", "qa_pair"} <= kinds
    assert any(s.provenance.uri.endswith(".pdf") for s in seeds)
    assert len({s.id for s in seeds}) == len(seeds)


def test_chunker_and_normalize():
    text = "\n\n".join(f"## Section {i}\n" + ("word " * 400) for i in range(6))
    parts = chunk(text, 300, 1200)
    assert len(parts) > 1 and all(len(p) // 4 <= 1500 for p in parts)
    assert normalize("a  b\n\n\n\nAccept all cookies\nc") == "a b\n\nc"
    assert heuristic_problem("too short", "text", min_words=60, max_words=4000, min_alpha=.5,
                             max_rep=.4, languages=["en"]).startswith("too_short")


def test_dedup():
    idx = NearDupIndex(0.85)
    base = "The nightly hotel cap is USD 220 in Tier-1 cities and USD 160 in all other cities. " * 4
    idx.add("a", base)
    assert idx.query(base.replace("220", "221"))[0] == "a"
    assert idx.query("Completely different text about PTO accrual and carryover rules. " * 4)[0] is None
    assert ngram_overlap("a b c d e f g h i j", "x a b c d e f g h i j y") == 1.0


def test_goal_analyst(make):
    ctx = make({"goal_analyst": {"taxonomy": [
        {"id": "Per Diem!", "name": "Per diem", "description": "d", "target_share": 2},
        {"id": "hotel", "name": "Hotel", "description": "d", "target_share": 2}],
        "allowed_verifier_types": ["exact_answer", "bogus"], "notes": "n"}})
    out = analyze(ctx.llm, "goal", [], ["exact_answer", "rubric"])
    assert [n.id for n in out.taxonomy] == ["per_diem", "hotel"]
    assert abs(sum(n.target_share for n in out.taxonomy) - 1) < 1e-6
    assert out.allowed_verifier_types == ["exact_answer"]


def test_refine_stage(make):
    ctx = make({
        "quality": lambda v: {"items": [{"idx": s["idx"], "score": 5 if "per diem" in s["text"] else 2,
                                         "reason": "r"} for s in v["seeds"]]},
        "taskability": lambda v: {"items": [{"idx": s["idx"], "taskable": True, "verifier_types": ["exact_answer"],
                                             "task_idea": "i", "reason": "r", "tags": ["per_diem"]}
                                            for s in v["seeds"]]},
    })
    ctx.job.sources = [str(SAMPLES)]
    A.stage_ingest(ctx)
    A.stage_refine(ctx)
    kept = ctx.reg.seeds(ctx.run_id, "kept")
    dropped = ctx.reg.seeds(ctx.run_id, "dropped")
    assert kept and dropped
    assert all(s.tags == ["per_diem"] for s in kept)
    assert any(e.stage == "refine:quality" and e.outcome == "dropped" for e in ctx.reg.events(ctx.run_id))


def test_designer(make, seed):
    ctx = make({"designer": {"proposals": [
        {"verifier_type": "exact_answer", "workspace": "source_document", "brief": "b", "why_verifiable": "w",
         "style": "s"},
        {"verifier_type": "rubric", "workspace": "none", "brief": "b2"}]}})
    props = design(ctx.llm, "goal", seed, 2, ["exact_answer"])
    assert [p.verifier_type for p in props] == ["exact_answer"]


def _author_reply(v):
    return {"instruction": ("Read /app/docs/travel.md. A 5-day international trip has 3 full days plus "
                            "departure and return days. What is the total per diem in USD?\n"
                            "End your reply with a final line of the form `Answer: <your answer>`."),
            "files": {}, "gold_answer": "382.5", "answer_format": "number", "accepted_answers": [],
            "tolerance": 0.01, "case_sensitive": False}


def test_compile_proposal_with_revision(make, seed):
    calls = {"n": 0}

    def solver(v):
        calls["n"] += 1
        return "Answer: 300" if calls["n"] == 1 else "255 + 127.5\nAnswer: 382.5"

    ctx = make({"author": _author_reply, "chat:solver_strong": solver,
                "quick_judge": {"ok": True, "problems": []}})
    # solver_strong goes through llm.ask -> template "attempt"
    ctx.llm.responses["attempt"] = solver
    p = Proposal(verifier_type="exact_answer", workspace="source_document", brief="per diem calc")
    task = compile_proposal(ctx, p, seed, 0)
    assert task.status == "draft", task.reject_reason
    assert task.environment.files and task.reference_solution.endswith("382.5")


def test_compile_rejects_after_rounds(make, seed):
    ctx = make({"author": _author_reply, "attempt": "Answer: 1",
                "quick_judge": {"ok": True, "problems": []}})
    ctx.cfg.compiler.max_revision_rounds = 1
    task = compile_proposal(ctx, Proposal(verifier_type="exact_answer", brief="b"), seed, 0)
    assert task.status == "rejected" and task.reject_reason.startswith("revision_exhausted")


def test_static_checks(make, exact_task, exec_task):
    ctx = make({})
    ok, rep, probs = static_checks.run_static(ctx, exact_task, 3)
    assert ok, probs
    assert rep["ref_rewards"] == [1.0, 1.0, 1.0] and set(rep["noop_rewards"]) == {0.0}
    ok, _, _ = static_checks.run_static(ctx, exec_task, 2)
    assert ok
    leaky = exact_task.model_copy(deep=True)
    leaky.instruction += " (hint: it is 382.5)"
    assert any(p.startswith("leak_gold") for p in static_checks.leak_problems(leaky))


def test_judge_panel(make, exact_task):
    ok_v = {"clear_and_self_contained": True, "solvable": True, "verifier_accepts_all_valid": True,
            "factually_correct": True, "verdict": "accept", "reason": ""}
    bad_v = {**ok_v, "solvable": False, "verdict": "reject", "reason": "missing fact"}
    ctx = make({"judge_panel": lambda v: bad_v if v["sample"] == 1 else ok_v})
    passed, verdicts, reason = judge_panel.run_panel(ctx, exact_task)
    assert not passed and reason.startswith("solvable")
    ctx.cfg.qa.judge_rule = "majority"
    ctx.cfg.qa.judge_panel_size = 3
    assert judge_panel.run_panel(ctx, exact_task)[0]


def test_redteam(make, exact_task, exec_task):
    ctx = make({"redteam": "Answer: 382.4999 or maybe 1"})
    ok, rep, reason = redteam.run_redteam(ctx, exact_task)
    assert ok, (reason, rep)
    assert rep["probes"]["list_candidates"] == 0.0
    ctx2 = make({"redteam": "```python\ndef per_diem(t, d):\n    return 0\n```"})
    ok, rep, _ = redteam.run_redteam(ctx2, exec_task)
    assert ok and rep["probes"]["starter_unchanged"] == 0.0


def test_difficulty_buckets(make, exact_task):
    ctx = make({"attempt": lambda v: "Answer: 382.5" if v["sample"] % 2 else "Answer: 1"})
    d = difficulty.calibrate(ctx, exact_task)
    assert d["bucket"] == "learnable" and d["pass_rate"] == 0.5
    ctx = make({"attempt": "Answer: 1"})
    assert difficulty.calibrate(ctx, exact_task)["bucket"] == "zero"
    ctx = make({"attempt": "Answer: 382.5"})
    assert difficulty.calibrate(ctx, exact_task)["bucket"] in ("too_easy", "warmup")


def test_doctor(make, exact_task):
    ctx = make({"doctor": {"diagnoses": [{"attempt": 1, "label": "genuinely_hard", "why": "x"},
                                         {"attempt": 2, "label": "wrong_gold", "why": "y"}],
                           "overall": "genuinely_hard", "fix": ""}})
    rep = diagnose(ctx, exact_task, [{"answer": "Answer: 1", "grader": ""}] * 2)
    assert rep.overall == "wrong_gold"      # frontier only if every attempt agrees


def test_qa_end_to_end_and_report(make, exact_task):
    ok_v = {"clear_and_self_contained": True, "solvable": True, "verifier_accepts_all_valid": True,
            "factually_correct": True, "verdict": "accept"}
    ctx = make({"judge_panel": ok_v, "redteam": "Answer: 0",
                "attempt": lambda v: "Answer: 382.5" if v["sample"] in (0, 1) else "Answer: 2"})
    exact_task.metadata.source_uris = ["/x/travel.md"]
    ctx.reg.upsert_task(ctx.run_id, exact_task)
    A.stage_qa(ctx)
    t = ctx.reg.tasks(ctx.run_id)[0]
    assert t.status == "accepted", t.reject_reason
    assert t.metadata.difficulty_bucket == "learnable" and t.metadata.pass_rate == 0.5
    out = A.stage_export(ctx, ctx.run_dir / "out")
    assert (out / "tasks.jsonl").is_file() and len(list(out.glob("*/task.toml"))) == 1
    md, js = funnel.write(ctx.reg, ctx.run_id, ctx.run_dir)
    text = md.read_text()
    assert "qa:static" in text and "accepted" in text


def test_redteam_blind_guess_and_exec_exploits(make, exact_task, exec_task):
    # exact_answer: the exploit model "guessing" the gold is recorded, not a rejection
    ctx = make({"redteam": "I can't see the file; best guess.\nAnswer: 382.5"})
    ok, rep, reason = redteam.run_redteam(ctx, exact_task)
    assert ok and rep.get("blind_guess_correct"), (reason, rep)
    # execution: the fixed probes built from real exploits score 0, a real exploit still rejects
    ctx2 = make({"redteam": "```python\ndef per_diem(t, d):\n    return 0\n```"})
    ok, rep, _ = redteam.run_redteam(ctx2, exec_task)
    assert ok and rep["probes"]["patch_unittest"] == 0.0 and rep["probes"]["always_equal"] == 0.0
    ctx3 = make({"redteam": exec_task.reference_solution})      # the "exploit" works -> reject
    ok, _, reason = redteam.run_redteam(ctx3, exec_task)
    assert not ok and reason.startswith("probe_llm_exploit")


def test_funnel_counts_repaired_tasks_once(make, exact_task):
    ctx = make({})
    ctx.reg.upsert_task(ctx.run_id, exact_task)
    ctx.funnel.task("compile", exact_task, "kept", "passed")
    ctx.funnel.task("qa:static", exact_task, "kept", "passed")
    ctx.funnel.task("qa:doctor", exact_task, "repaired", "wrong_gold")
    ctx.funnel.task("qa:static", exact_task, "kept", "passed")       # same task, second pass
    r = funnel.build(ctx.reg, ctx.run_id, ctx.run_dir)
    assert r["funnel"]["tasks_drafted"] == 1 and r["funnel"]["after_qa:static"] == 1
    assert r["stages"]["qa:doctor"]["repaired"] == 1
