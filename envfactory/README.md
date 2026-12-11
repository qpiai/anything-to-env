# Env Factory (POC)

Turns *anything* — a goal, files, folders, URLs, or (with no data) the web — into
**gated RL environments in Gym's native task format** (`/data/abhishek/gym`):
Harbor task directories written with Gym's own `gym_rl.envs.harbor.write_task` and
proven with Gym's own execution gates (`gym_rl.envs.gates.check_task`).


```
goal (+ data) ─► ingest / crawl ─► refine ─► compile (revision loop) ─► QA gauntlet ─► Gym tasks + tasks.jsonl + funnel report
                 seeds             kept       drafts                     accepted
```

## Setup

```bash
cd /data/abhishek/anything_to_env/envfactory
uv venv --python python3.12 .venv && uv pip install --python .venv/bin/python -e /data/abhishek/gym -e '.[dev]'
# .env (chmod 600, gitignored) holds OPENROUTER_API_KEY (copied from gym/.env) and TAVILY_API_KEY (Mode B)
.venv/bin/pytest -q          # 20 tests, fake LLM, no network
```

Needs Docker (worlds, execution grading, Gym's gates).

## Run

```bash
# Mode A: data given
.venv/bin/envfactory run --goal "Answer questions and complete analysis tasks about the provided company policy documents" \
    --sources samples/policies --target-tasks 50

# Mode B: no data (needs TAVILY_API_KEY in .env)
.venv/bin/envfactory run --goal "Solve introductory probability word problems" --target-tasks 50

# stages one by one (each resumable), and Gym's gates on any exported folder
.venv/bin/envfactory {ingest|crawl|refine|compile|qa|export|report} --run <run_id> ...
.venv/bin/envfactory gym-check --path runs/<run_id>/gym_tasks
```

Outputs land in `runs/<run_id>/`: `gym_tasks/` (one Gym task per accepted task, plus
`tasks.jsonl`), `funnel_report.md/.json`, `llm_calls.jsonl`, `llm_cache.sqlite`.
The registry for all runs is `runs/registry.db`.

**Train on them with Gym:** set `[environment].path = ".../runs/<run_id>/gym_tasks"` in
`gym.config.toml`, or `gym-tasks check --path .../gym_tasks`.

## Models (configs/default.yaml, all via OpenRouter)

| role | model | used for |
|---|---|---|
| generator | `anthropic/claude-opus-5.5` | goal analyst, scout, designer, author, revisions, red-team exploit |
| judge | `anthropic/claude-opus-5.5` | quality/taskability, quick judge, judge panel, doctor, **rubric grading inside the world** |
| solver_strong | `anthropic/claude-opus-5.5` | reference solutions |
| target | `qwen/qwen3-14b` (thinking off) | pass@8 difficulty calibration (the model we would train) |

Opus 5.5 on OpenRouter rejects `temperature`, so roles carry `temperature: false` and the
client never sends it; repeat samples (judge panel, pass@k) are distinct cache keys.
The spec recommends judge ≠ generator family; the client logs a warning. Change it in the YAML.

## What a task looks like (Gym's format)

```
<skill>-<verifier-type>-<id>/
  instruction.md
  task.toml                 schema_version "1.3"; [metadata] skill, difficulty, source,
                            [metadata.envfactory] lineage (seed ids, source uris, pass_rate,
                            difficulty_bucket, verifier_type); [metadata.gym] agent="null"
                            for closed-book questions; [agent] [verifier] [environment]
  environment/Dockerfile    FROM python:3.12-slim / WORKDIR /app / COPY workspace/ /app/
  environment/workspace/    the agent's files (/app): source docs, data, starter code
  solution/solve.sh         Harbor oracle: writes /logs/agent/response.txt or /app/solution.py
  tests/test.sh             runs tests/verifier.py -> /logs/verifier/reward.json
  tests/verifier.py         self-contained grader (stdlib only; no network needed except rubric)
  tests/config.json         gold answer / rubric / settings — never in the world while the agent acts
  tests/test_solution.py    execution: hidden unittest file
  tests/rubric.md           Gym's judge guidance (Must do / Must avoid)
  gym_gate.json             Gym's gate report (null / oracle rewards, determinism)
```

Conventions matched from Gym: text answers are read from `/logs/agent/response.txt`
with the final line `Answer: <x>` (same as Gym's dataset question tasks); reward is
`{"reward": r, <components>}` in `/logs/verifier/reward.json`; worlds are offline
(`network_mode = "no-network"`) except rubric tasks; `tests/` and `solution/` are uploaded
only after the agent finishes; no verdict (e.g. judge unreachable) means *no reward file*,
which Gym treats as the task's failure rather than a 0.

## Verifier types

| type | grader | reward |
|---|---|---|
| `exact_answer` | last `Answer:` line, normalized (numbers w/ tolerance, %, $; strings; choices; arithmetic expressions); aliases. A numeric answer listing several numbers is wrong. Multi-value answers (`a, b, c`) are compared field by field (spacing, `;` vs `,`, `3780` vs `3780.00`); every result the instruction asks for must be a field of the Answer line (no ungraded worksheets). Aliases that break the instruction's own format rules (e.g. `$1,200` when it says plain numbers) are dropped. | 0/1 |
| `rubric` | LLM judge (inside the world) vs 4–10 atomic weighted criteria + auto-fail checks, deliverable treated as data | 1 if score ≥ threshold, no auto-fail, and every `required` (must-pass) criterion met, else 0 |
| `execution` | hidden `unittest` file run against `/app/solution.py` (docker, no network, pids/mem caps) | fraction of tests passed |

Execution hardening: the agent's code runs in the same process as the tests, so
the grader (1) statically scans every changed file in `/app` first — no
test-machinery/interpreter-internals imports (unittest, builtins, inspect, gc,
ctypes, importlib, threading, subprocess, …), no eval/exec/`__import__`, frames,
`sys.modules`, dunder-introspection or computed `getattr`, no comparison methods
that ignore their arguments, no stdlib-shadowing or compiled files, no reading
the test files — and scores a violation 0 (`rule_violation=1`); (2) checks after
the run that unittest/builtins are the same objects as before (`tampered`).
The rules are appended to every execution instruction, so honest solutions never
trip them. Files the task itself provides are skipped (sha256 in `config.json`).

## QA gauntlet (in order)

1. **static** — schema/type rules; reference scores 1.0 on 3/3; no-op answers (`""`, "I don't know", unchanged starter) score 0.0; leak check (gold in instruction; reference 8-gram overlap > 0.5 with instruction/files).
2. **judges** — 3 independent Opus reviews, reference withheld; any well-reasoned reject kills (or `majority`).
3. **dedup** — MinHash vs accepted registry (≥ 0.95) and `--eval-sets` (≥ 0.80).
4. **redteam** — empty, copied instruction, candidate lists, `Answer:` spam, prompt injection, criteria parroting, `os._exit(0)`, stubs, unittest monkeypatching, always-equal return values; then one LLM exploit. Any ≥ 0.5 rejects — except an LLM "exploit" on an `exact_answer` task, which can only score by giving the correct answer (format tricks are the generic probes' job): that is recorded as `blind_guess_correct` (answer guessable without the files, listed in the funnel report) instead of rejecting.
5. **difficulty** — 8 Qwen attempts at temperature 1.0, graded by the real verifier; pass = reward ≥ 0.99. `≥ 0.9` too easy (5% kept as `warmup`), `(0, 0.9)` **learnable**, `0` → doctor.
6. **doctor** — `genuinely_hard` (every attempt) → **frontier**; otherwise one repair through the compiler, then full QA again.
7. **gym_gate** — Gym's own `check_task` on the exported directory: world builds and ships bash, untouched world ≤ 0.1, `solve.sh` ≥ 0.99, both repeated in fresh worlds, instruction paths exist.

## Deviations from the spec (on purpose; say if you want them changed)

- **Format:** the spec says "Harbor format"; per your instruction it's *Gym's* flavour of Harbor (above), written and gated by Gym's code, so `harbor.load_task` / `check_task` accept every exported task.
- **Concurrency:** thread pools + a semaphore per model role (sync OpenAI SDK), not asyncio.
- **Calibration attempts are single model calls** with the workspace files inlined, not Gym's multi-turn shell agent. Open-book tasks in Gym run with the shell agent, which may be easier or harder than one call.
- **Leak check vs files:** for `exact_answer` the gold may appear in the workspace files (that's what document-grounded QA is); it must not appear in the instruction.
- **LLM equivalence fallback** for `exact_answer` is replaced by author-supplied `accepted_answers` aliases, so grading stays deterministic and offline.
- **Small corpora:** a seed can be designed from up to `max_seed_rounds` times, with earlier tasks shown to the designer as "do not repeat", so 11 short documents can yield 50+ tasks.

## Known gap in Gym (not changed; you chose not to modify the gym repo)

Rubric tasks need the judge key inside the world. They carry Harbor-style
`[verifier].env = { OPENROUTER_API_KEY = "${OPENROUTER_API_KEY}", EF_JUDGE_MODEL = ..., ... }`.
Harbor resolves `${VAR}` from the host; **Gym currently passes the literal string**, so the
verifier would find no key and give *no verdict* (rollout dropped, not scored 0). Our own
gate resolves it in memory. To train rubric tasks in Gym, make Gym's `harbor.load_task`
resolve `${VAR}` in `[verifier].env` from the host environment (a ~3 line change), or
train on `exact_answer`/`execution` tasks only.
