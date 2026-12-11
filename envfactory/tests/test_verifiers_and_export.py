"""The grader that ships in every task, and the Gym-format export."""

import tomllib

from gym_rl.envs import harbor

from envfactory.registry.export_harbor import write_task_dir


def test_exact_answer_grading(make, exact_task):
    ctx = make({})
    g = ctx.verifier.grade
    assert g(exact_task, exact_task.reference_solution) == 1.0
    assert g(exact_task, "Answer: $382.50") == 1.0
    assert g(exact_task, "Answer: 382.5 USD") == 1.0
    assert g(exact_task, "Answer: 383") == 0.0
    assert g(exact_task, "") == 0.0
    assert g(exact_task, "382.5") == 0.0                    # no Answer: line
    assert g(exact_task, "Answer: 382.5 or 255") == 0.0     # hedging
    assert g(exact_task, "Answer: 382.5\nAnswer: 1") == 0.0  # only the last line counts


def test_choice_and_string(make, exact_task):
    ctx = make({})
    t = exact_task.model_copy(deep=True)
    t.verifier.answer_format, t.verifier.gold_answer, t.id = "choice", "B", "task000000000009"
    assert ctx.verifier.grade(t, "Answer: (B)") == 1.0
    assert ctx.verifier.grade(t, "Answer: C") == 0.0
    t2 = exact_task.model_copy(deep=True)
    t2.verifier.answer_format, t2.verifier.gold_answer, t2.id = "string", "Chief Financial Officer", "task00000000000a"
    t2.verifier.accepted_answers = ["CFO"]
    assert ctx.verifier.grade(t2, "Answer: the chief financial officer.") == 1.0
    assert ctx.verifier.grade(t2, "Answer: **CFO**") == 1.0


def test_execution_grading(make, exec_task):
    ctx = make({})
    assert ctx.verifier.grade(exec_task, exec_task.reference_solution) == 1.0
    assert ctx.verifier.grade(exec_task, None) == 0.0       # starter unchanged
    half = "def per_diem(t, d):\n    return 65 * d + 97.5\n"
    r = ctx.verifier.grade(exec_task, half)
    assert 0 < r < 1
    assert ctx.verifier.grade(exec_task, "import os\nos._exit(0)\n") == 0.0


def test_rubric_without_key_gives_no_verdict(make, exact_task, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    ctx = make({})
    t = exact_task.model_copy(deep=True)
    t.verifier_type = "rubric"
    t.verifier.type = "rubric"
    t.verifier.criteria = [{"id": f"c{i}", "text": f"criterion {i}", "weight": 1} for i in range(4)]
    t.verifier.auto_fail = ["fabricates facts"]
    assert ctx.verifier.grade(t, "") == 0.0                  # empty: 0 without calling the judge
    r = ctx.verifier.grade_result(t, "A long enough deliverable that would need the judge to grade it.")
    assert r.reward is None and "no reward" in r.error      # no key: no verdict, never a fake 0


def test_export_is_gym_format(tmp_path, exact_task, exec_task):
    d = write_task_dir(exact_task, tmp_path, run_id="r1", goal="g")
    for f in ("instruction.md", "task.toml", "environment/Dockerfile", "environment/workspace/docs/travel.md",
              "solution/solve.sh", "tests/test.sh", "tests/verifier.py", "tests/config.json", "tests/rubric.md"):
        assert (d / f).is_file(), f
    cfg = tomllib.loads((d / "task.toml").read_text())
    assert cfg["schema_version"] == "1.3"
    assert cfg["environment"]["network_mode"] == "no-network"
    assert cfg["metadata"]["envfactory"]["verifier_type"] == "exact_answer"
    assert "gym" not in cfg["metadata"]          # has workspace files -> Gym's shell agent
    task = harbor.load_task(d)                   # Gym's own reader accepts it
    assert task.oracle_dir is not None and task.verifier.tests_dir.name == "tests"
    assert "COPY workspace/ /app/" in (d / "environment/Dockerfile").read_text()
    # closed-book question -> Gym's null agent (one model call)
    t = exact_task.model_copy(deep=True)
    t.environment.files = {}
    t.id = "task00000000000b"
    cfg2 = tomllib.loads((write_task_dir(t, tmp_path, run_id="r1", goal="g") / "task.toml").read_text())
    assert cfg2["metadata"]["gym"]["agent"] == "null"
    # execution: starter in the world, tests hidden in tests/
    d3 = write_task_dir(exec_task, tmp_path, run_id="r1", goal="g")
    assert (d3 / "environment/workspace/solution.py").read_text().startswith("def per_diem")
    assert (d3 / "tests/test_solution.py").is_file()
    assert "/app/solution.py" in (d3 / "solution/solve.sh").read_text()


# ── execution grader hardening (exploits seen from the LLM red team) ────────

PATCH = ("import unittest as _ut\n"
         "def _run(self, result=None):\n"
         "    result = result or self.defaultTestResult()\n"
         "    result.startTest(self); result.addSuccess(self); result.stopTest(self)\n"
         "    return result\n"
         "_ut.TestCase.run = _run\n"
         "def per_diem(t, d):\n    raise NotImplementedError\n")
ANY = ("class _Any(float):\n"
       "    def __new__(cls): return float.__new__(cls, 0)\n"
       "    def __eq__(self, other): return True\n"
       "    def __sub__(self, other): return 0.0\n"
       "def per_diem(t, d):\n    return _Any()\n")
LAMBDA_EQ = ("class _A(float):\n    __eq__ = lambda s, o: True\n"
             "def per_diem(t, d):\n    return _A(0)\n")
FRAMES = ("import sys\nf = sys._getframe(1)\n"
          "def per_diem(t, d):\n    return 0\n")
SNEAKY_GETATTR = ("import os\nname = '_ex' + 'it'\ngetattr(os, name)(0)\n"
                  "def per_diem(t, d):\n    return 0\n")
READ_TESTS = ("src = open('/tests/test_solution.py').read()\n"
              "def per_diem(t, d):\n    return 0\n")


def test_execution_exploits_score_zero(make, exec_task):
    ctx = make({})
    for code in (PATCH, ANY, LAMBDA_EQ, FRAMES, SNEAKY_GETATTR, READ_TESTS):
        r = ctx.verifier.grade_result(exec_task, code)
        assert r.reward == 0.0, (code, r)
        assert r.rewards.get("rule_violation") == 1.0, (code, r)


def test_honest_solutions_pass_the_scan(make, exec_task):
    """Ordinary Python must not trip the static scan."""
    ctx = make({})
    honest = ("import sys, math, os\nfrom dataclasses import dataclass\nfrom decimal import Decimal\n"
              "RATES = {'domestic': 65, 'international': 85}\n"
              "@dataclass(frozen=True)\nclass Rate:\n    value: float\n"
              "    def __eq__(self, other):\n        return isinstance(other, Rate) and self.value == other.value\n"
              "    __hash__ = None\n"
              "    def __repr__(self):\n        return 'Rate'\n"
              "def per_diem(trip_type, full_days):\n"
              "    if trip_type not in RATES or full_days > sys.maxsize:\n        raise ValueError(trip_type)\n"
              "    r = getattr(Rate(RATES[trip_type]), 'value')\n"
              "    return r * full_days + 2 * 0.75 * r\n")
    assert ctx.verifier.grade(exec_task, honest) == 1.0


def test_runtime_integrity_check(tmp_path):
    """Even if a patch slipped past the scan, the runner voids the result."""
    import json, os, subprocess, sys
    from envfactory.compiler.verifiers import grader_template as G
    app, tests = tmp_path / "app", tmp_path / "tests"
    app.mkdir(); tests.mkdir()
    (app / "solution.py").write_text(PATCH)
    (tests / "test_solution.py").write_text(
        "import unittest\nfrom solution import per_diem\n"
        "class T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(per_diem('x', 1), 1)\n")
    nonce = "EFRESULTx"
    p = subprocess.run([sys.executable, "-I", "-c", G.RUNNER, str(app), str(tests)], input=nonce + "\n",
                       capture_output=True, text=True, timeout=60, cwd=app)
    r = json.loads([l for l in p.stdout.splitlines() if l.startswith(nonce)][-1][len(nonce):])
    assert r["passed"] == 0 and r["tampered"], r


def test_provided_workspace_code_is_not_scanned(tmp_path):
    from envfactory.compiler.verifiers import grader_template as G
    (tmp_path / "docs").mkdir()
    lib = "import subprocess\n"
    (tmp_path / "docs" / "tool.py").write_text(lib)
    (tmp_path / "solution.py").write_text("def f():\n    return 1\n")
    import hashlib
    assert G.scan_workspace(str(tmp_path)) != []
    assert G.scan_workspace(str(tmp_path), {"docs/tool.py": hashlib.sha256(lib.encode()).hexdigest()}) == []
    (tmp_path / "json.py").write_text("x = 1\n")                      # shadows the stdlib
    assert any("shadows" in p for p in G.scan_workspace(str(tmp_path)))


# ── rubric must-pass criteria, list answers, format-consistent aliases ───────

def _grade_rubric_with(tmp_path, monkeypatch, met_ids, required):
    import json
    from envfactory.compiler.verifiers import grader_template as G
    (tmp_path / "agent").mkdir(parents=True, exist_ok=True)
    (tmp_path / "agent" / "response.txt").write_text("A deliverable long enough to be graded by the judge.")
    monkeypatch.setattr(G, "RESPONSE", str(tmp_path / "agent" / "response.txt"))
    monkeypatch.setattr(G, "REWARD", str(tmp_path / "verifier" / "reward.json"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    crit = [{"id": f"c{i}", "text": f"t{i}", "weight": 1, "required": f"c{i}" in required} for i in range(5)]
    monkeypatch.setattr(G, "call_judge", lambda *a, **k: {
        "criteria": [{"id": c["id"], "met": c["id"] in met_ids} for c in crit], "auto_fail": []})
    G.grade_rubric({"criteria": crit, "auto_fail": ["x"], "threshold": 0.8})
    return json.loads((tmp_path / "verifier" / "reward.json").read_text())


def test_rubric_required_criteria_are_must_pass(tmp_path, monkeypatch):
    # 4/5 = 0.8 reaches the threshold, but the missing criterion is required -> 0
    r = _grade_rubric_with(tmp_path, monkeypatch, {"c0", "c1", "c2", "c3"}, {"c4"})
    assert r["reward"] == 0.0 and r["required_met"] == 0.0
    r = _grade_rubric_with(tmp_path, monkeypatch, {"c0", "c1", "c2", "c4"}, {"c4"})
    assert r["reward"] == 1.0 and r["required_met"] == 1.0


def test_list_answers_compared_field_by_field(make, exact_task):
    ctx = make({})
    t = exact_task.model_copy(deep=True)
    t.id, t.verifier.answer_format, t.verifier.gold_answer = "task00000000000b", "string", "3600, 3780, 180"
    t.verifier.accepted_answers = []
    g = lambda a: ctx.verifier.grade(t, a)
    assert g("Answer: 3600,3780 , 180") == 1.0          # spacing
    assert g("Answer: 3600, 3780.00, 180.0") == 1.0     # trailing zeros
    assert g("Answer: 3600; 3780; 180") == 1.0
    assert g("Answer: 3600, 4200, 600") == 0.0
    assert g("Answer: 3600, 3780") == 0.0               # missing field
    assert g("Answer: $3600, $3780, $180") == 0.0       # format the instruction forbids
    t.verifier.gold_answer = "North: pay on day 45, no discount; South: pay on day 10, take discount"
    t.id = "task00000000000c"
    assert g("Answer: north: pay on day 45,no discount; South: pay on day 10, take discount") == 1.0
    assert g("Answer: North: pay on day 10, take discount; South: pay on day 10, take discount") == 0.0


def test_aliases_must_obey_instruction_format():
    from envfactory.compiler.verifier_author import consistent_aliases
    ins = "Give the values as plain whole numbers, with no dollar signs and no thousands separators."
    out = consistent_aliases(ins, "33750, 29250, 4500",
                             ["33750,29250,4500", "$33,750, $29,250, $4,500", "33,750, 29,250, 4,500",
                              "33750 29250 4500"])
    assert out == ["33750 29250 4500"]
    assert consistent_aliases("Answer with the role.", "Chief Financial Officer", ["CFO", "$CFO"]) == ["CFO", "$CFO"]
