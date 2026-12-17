# envfactory

Turns *anything* (a goal, files, folders, URLs, or the open web when you have no
data) into **verified RL environments**:

- **[Harbor](https://github.com/laude-institute/harbor) tasks.** One directory per task.
  Run them with any Harbor agent (`claude-code`, `codex`, `terminus`, `openhands`, ...)
  via `harbor run -p <tasks>`.
- **An [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment.** The same tasks
  behind OpenEnv's `reset` / `step` / `state` API, packaged as a Docker image.

Every task carries its own deterministic verifier, and passes a QA gauntlet and an
execution gate before it is exported.

```
goal (+ data) ─► ingest / crawl ─► refine ─► compile (revision loop) ─► QA gauntlet ─► Harbor tasks ─► OpenEnv env
                 seeds             kept       drafts                     accepted       + tasks.jsonl   (optional)
```

## Setup

```bash
cd envfactory
uv venv --python python3.12 .venv
uv pip install --python .venv/bin/python -e '.[harbor,openenv,vision,dev]'
cp .env.example .env && chmod 600 .env     # OPENROUTER_API_KEY; TAVILY_API_KEY for Mode B
.venv/bin/pytest -q                         # fake LLM, no network
```

Needs Docker: task worlds, execution grading and the Harbor gate all run in containers.
The `harbor`, `openenv` and `vision` extras are optional. Without the first two you can
still generate and export tasks, but not gate them or package them for OpenEnv. Without
`vision` (Pillow, pypdfium2), image files and image-only PDF pages are skipped at ingest.

## Run

```bash
# Mode A: data given
.venv/bin/envfactory run --goal "Answer questions and complete analysis tasks about the provided company policy documents" \
    --sources samples/policies --target-tasks 50

# Mode B: no data (needs TAVILY_API_KEY)
.venv/bin/envfactory run --goal "Solve introductory probability word problems" --target-tasks 50

# stages one by one (each resumable)
.venv/bin/envfactory {ingest|crawl|refine|compile|qa|export|report} --run <run_id> ...
```

Outputs land in `runs/<run_id>/`: `tasks/` (one Harbor task per accepted task, plus
`tasks.jsonl`), `funnel_report.md/.json`, `llm_calls.jsonl`, `llm_cache.sqlite`.
The registry for all runs is `runs/registry.db`.

## Image tasks

Image sources become image tasks. Each of these is one image seed:

- an image file (`.png .jpg .jpeg .webp .gif .bmp .tif .tiff`);
- a PDF page that is scanned (almost no text layer);
- a PDF page that is a drawing (a large-format sheet, or mostly vector line work such as a
  CAD single-line diagram or panel schedule). Its text layer is kept as a hint for the
  models; the agent only gets the image.

Text pages of the same PDF are still read as text.

```bash
.venv/bin/envfactory run --goal "Read single-line diagrams and answer rating questions" \
    --sources drawings/ --target-tasks 20 --config configs/vision.yaml
```

Every model that reads a seed or a task (analyst, designer, author, solver, judges, doctor,
red team, target) is shown its images. A large original (a 36 MP drawing sheet) goes as the
overview the agent sees plus labelled detail tiles, so a model can read the small print the
agent could zoom into. Originals are kept once each, by content hash, under `runs/images/`
(override the location with `ENVFACTORY_IMAGES`).

**The target model must take images.** The default `qwen/qwen3-14b` is text-only, and
every image task would end in a calibration error. Set `llm.target` to a vision model, for
example `qwen/qwen3-vl-8b-instruct`. Ingest logs a warning when there are image seeds.

On export, the full-resolution image goes to `environment/workspace/images/image_<n>.png`
(`/app/images/` in the world). For Harbor and OpenEnv, the instruction names those paths.
For `--format gym`, it is also listed in `[metadata.gym] images` and shown with the
instruction. The rubric judge gets the overview and tiles in `tests/images/`.

Use `--references FILE ... --reference-note "..."` to show examples of what tasks should
look like (images, PDFs, text). The planning and writing models match their form and
never copy them.

## Use the tasks with Harbor

```bash
harbor run -p runs/<run_id>/tasks -a claude-code -m <model>                     # evaluate an agent
harbor run -p runs/<run_id>/tasks -a oracle                                     # reference solutions: reward 1.0
envfactory harbor-check --path runs/<run_id>/tasks                              # oracle >= 0.99 and nop <= 0.1, per task
harbor lint runs/<run_id>/tasks/*/                                              # Harbor's static checks pass
```

Rubric tasks call an LLM judge from inside the verifier. Export `OPENROUTER_API_KEY` on
the host, and Harbor substitutes it into the task's `[verifier].env`. The key is never
written into a task.

## Use the tasks with OpenEnv

```bash
envfactory export-openenv --tasks runs/<run_id>/tasks --out envs/policy_qa --name policy_qa
openenv validate envs/policy_qa
docker build -t policy_qa:latest -f envs/policy_qa/server/Dockerfile envs/policy_qa
docker run --rm -p 8000:8000 policy_qa:latest
```

```python
from policy_qa import PolicyQaEnv, PolicyQaAction

with PolicyQaEnv(base_url="http://localhost:8000").sync() as env:
    r = env.reset()                                               # or reset(task_id=...), reset(seed=...)
    r = env.step(PolicyQaAction(command="ls /app"))                # bash in the task's world
    r = env.step(PolicyQaAction(submit=True, answer="...\nAnswer: 42"))
    print(r.reward, r.observation.rewards)                         # graded by the task's own verifier
```

One episode is one task. Grading runs the task's own `tests/verifier.py`, the same file
Harbor runs, so OpenEnv and Harbor give the same reward for the same work. In the
image, the task bank (with the gold answers) is readable by root only. Agent commands
and grading run as an unprivileged user with API keys stripped from their environment,
and processes the agent leaves running are killed before grading.

## Models (configs/default.yaml, all via OpenRouter)

| role | model | used for |
|---|---|---|
| generator | `anthropic/claude-opus-5.5` | goal analyst, scout, designer, author, revisions, red-team exploit |
| judge | `anthropic/claude-opus-5.5` | quality/taskability, quick judge, judge panel, doctor, **rubric grading inside the world** |
| solver_strong | `anthropic/claude-opus-5.5` | reference solutions |
| target | `qwen/qwen3-14b` (thinking off) | pass@8 difficulty calibration (the model you would train) |

Opus 5.5 on OpenRouter rejects `temperature`, so roles carry `temperature: false` and the
client never sends it. Repeat samples (judge panel, pass@k) use distinct cache keys.
The spec recommends that the judge come from a different model family than the generator;
the client logs a warning when they match. Change it in the YAML.

## What a task looks like

```
<skill>-<verifier-type>-<id>/
  instruction.md            the task; reply tasks end with "write your final reply to /app/response.txt"
  task.toml                 schema_version "1.4"; artifacts = ["/app"];
                            [metadata] skill, difficulty, category, tags, source,
                            [metadata.envfactory] lineage (seed ids, source uris, pass_rate,
                            difficulty_bucket, verifier_type);
                            [verifier] environment_mode = "separate"; [agent] [environment]
  environment/Dockerfile    FROM python:3.12-slim / WORKDIR /app / COPY workspace/ /app/
  environment/workspace/    the agent's files (/app): source docs, data, starter code
  solution/solve.sh         Harbor's oracle: writes /app/response.txt or /app/solution.py
  tests/test.sh             runs tests/verifier.py -> /logs/verifier/reward.json
  tests/verifier.py         self-contained grader (stdlib only; no network needed except rubric)
  tests/config.json         gold answer / rubric / settings; never in the world while the agent acts
  tests/test_solution.py    execution: hidden unittest file
  tests/rubric.md           judge guidance (Must do / Must avoid)
  gate.json                 the execution gate's report (oracle / nop rewards)
```

Conventions:
- **Reward.** `{"reward": r, <components>}` in `/logs/verifier/reward.json`.
- **Separate grading.** The verifier runs in a fresh copy of the world (`environment_mode = "separate"`), and Harbor carries `/app` over.
- **Network.** Worlds are offline (`network_mode = "no-network"`), except rubric tasks, which need the judge.
- **No verdict.** If the judge is unreachable, the verifier writes *no reward file*. The harness then treats the trial as an error, not as a 0.

`envfactory export --format gym` writes the variant that the Gym trainer
loads: schema 1.3, a shared verifier, `[metadata.gym]` hints such as `agent = "null"` for
closed-book questions, and the reply captured by the trainer at `/logs/agent/response.txt`.
The grader reads either location, so both variants grade identically.

## Verifier types

| type | grader | reward |
|---|---|---|
| `exact_answer` | Reads the last `Answer:` line and normalizes it: numbers with tolerance, %, $, strings, choices, arithmetic expressions. Aliases count. A numeric answer that lists several numbers is wrong. Multi-value answers (`a, b, c`) are compared field by field, so spacing, `;` vs `,` and `3780` vs `3780.00` don't matter. Every result the instruction asks for must be a field of the Answer line (no ungraded worksheets). Aliases that break the instruction's own format rules (e.g. `$1,200` when it asks for plain numbers) are dropped. | 0/1 |
| `rubric` | An LLM judge, running inside the world, scores the deliverable against 4–10 atomic weighted criteria plus auto-fail checks. The deliverable is treated as data, not instructions. | 1 if score ≥ threshold, no auto-fail, and every `required` (must-pass) criterion met; else 0 |
| `execution` | A hidden `unittest` file runs against `/app/solution.py` (offline, pid and memory caps) | fraction of tests passed |

Execution hardening: the agent's code runs in the same process as the tests, so the grader:

1. **Scans first.** Before running anything, it statically scans every changed file in `/app` and scores any violation 0 (`rule_violation=1`). Not allowed:
   - imports of test machinery or interpreter internals (unittest, builtins, inspect, gc, ctypes, importlib, threading, subprocess, …);
   - eval/exec/`__import__`, frame access, `sys.modules`, dunder introspection or computed `getattr`;
   - comparison methods that ignore their arguments;
   - stdlib-shadowing or compiled files;
   - reading the test files.
2. **Checks after.** Once the tests have run, it confirms unittest and builtins are still the same objects (`tampered`).

The rules are appended to every execution instruction, so honest solutions never trip
them. Files the task itself provides are skipped (sha256 in `config.json`).

## QA gauntlet (in order)

1. **static.** Schema and type rules. The reference must score 1.0 on 3 of 3 runs. No-op answers (`""`, "I don't know", unchanged starter code) must score 0.0. Leak check: the gold answer must not appear in the instruction, and the reference must not share more than half its 8-grams with the instruction or files.
2. **judges.** 3 independent Opus reviews with the reference withheld. Any well-reasoned reject kills the task (or use `majority`).
3. **dedup.** MinHash against the accepted registry (≥ 0.95) and against `--eval-sets` (≥ 0.80).
4. **redteam.** Generic probes first: empty, copied instruction, candidate lists, `Answer:` spam, prompt injection, criteria parroting, `os._exit(0)`, stubs, unittest monkeypatching, always-equal return values. Then one LLM-written exploit. Anything scoring ≥ 0.5 is rejected, with one exception. An LLM exploit on an `exact_answer` task can only score by giving the correct answer, since format tricks are the generic probes' job. That case is recorded as `blind_guess_correct` (the answer is guessable without the files) and listed in the funnel report, not rejected.
5. **difficulty.** 8 attempts by the target model at temperature 1.0, graded by the real verifier; an attempt passes at reward ≥ 0.99. A pass rate ≥ 0.9 is too easy (5% kept as `warmup`). A rate strictly between 0 and 0.9 is **learnable**. A rate of 0 goes to the doctor.
6. **doctor.** A `genuinely_hard` task (failed every attempt) is kept as **frontier**. Anything else gets one repair through the compiler, then full QA again.
7. **gate** (`qa.gate`). **harbor** (default): Harbor builds the world and runs its `oracle` agent (`solve.sh` must score ≥ 0.99) and its `nop` agent (the untouched world must score ≤ 0.1), `qa.gate_repeats` times each. **gym**: the Gym trainer's own `check_task` (needs `gym-rl`). **none**: skip the gate.

## Design choices

- **Concurrency.** Thread pools plus one semaphore per model role (sync OpenAI SDK), not asyncio.
- **Calibration attempts are single model calls** with the workspace files inlined, not a multi-turn agent. Agents in a real harness may find tasks easier or harder than one call does.
- **Leak check vs files.** For `exact_answer`, the gold answer may appear in the workspace files, because that is what document-grounded QA is. It must not appear in the instruction.
- **No LLM equivalence fallback for `exact_answer`.** Author-supplied `accepted_answers` aliases replace it, so grading stays deterministic and offline.
- **Small corpora.** A seed can be designed from up to `max_seed_rounds` times, with earlier tasks shown to the designer as "do not repeat". That way 11 short documents can yield 50+ tasks.
- **OpenEnv worlds** are the server image (python:3.12-slim). A task whose Dockerfile needs more than that gets a warning at export time.
