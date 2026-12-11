# Anything → Env (Env Factory)

Env Factory turns *anything* into **gated RL training environments**. You give it a goal plus
optional data (files, folders, URLs). With no data, it searches the web. Out come tasks in
Gym's native Harbor format, each with an instruction, a world, a verifier and a reference
solution. Every exported task has passed a QA gauntlet and Gym's own execution gates.

The pipeline doesn't care about domain. It never branches on "math" vs "legal" vs "code",
only on **how a task is verified** (`exact_answer`, `rubric`, `execution`).

| Path | What it is |
|---|---|
| [`envfactory/`](envfactory/) | The Python package and CLI. See [`envfactory/README.md`](envfactory/README.md) for setup, models, task format and QA details |

## Architecture

```mermaid
flowchart TD
    subgraph IN["Inputs"]
        G["Goal<br/>(capability to train)"]
        D["Data given — Mode A<br/>files · folders · CSV/JSONL · PDF · HTML · URLs"]
        W["No data — Mode B<br/>web search (Tavily) + crawl"]
    end

    subgraph ORCH["orchestrator/"]
        GA["goal_analyst<br/>goal → JobSpec"]
        AR["architect<br/>runs stages · budgets · coverage loop"]
    end

    subgraph ACQ["acquisition/"]
        ING["ingest · parsers · chunker"]
        CR["scout · search_providers · crawler"]
    end

    subgraph REF["refinery/"]
        R1["normalize → quality → dedup<br/>→ tagger → taskability"]
    end

    subgraph COMP["compiler/"]
        DES["designer<br/>seed → task proposal"]
        RL["revision_loop<br/>author · verifier_author · solver<br/>env_builder (max N rounds)"]
        VT["verifiers/<br/>exact_answer · rubric · execution"]
    end

    subgraph QA["qa/ — gauntlet (cheap → expensive)"]
        Q1["1 static_checks"] --> Q2["2 judge_panel<br/>(reference withheld)"]
        Q2 --> Q3["3 dedup / decontam"] --> Q4["4 redteam"]
        Q4 --> Q5["5 difficulty<br/>pass@8 on target model"]
        Q5 --> Q6["6 doctor<br/>repair or mark frontier"]
        Q6 --> Q7["7 gym_gate<br/>Gym check_task"]
    end

    subgraph OUT["registry/ + report/"]
        REG[("registry.db<br/>SQLite, lineage")]
        EXP["export_harbor<br/>gym_tasks/ + tasks.jsonl"]
        FUN["funnel report<br/>survivors per stage per source"]
    end

    LLM["llm/client<br/>OpenRouter · cache · per-role budgets"]
    SB["sandbox/runner<br/>Docker, no network"]
    GYM["Gym trainer"]

    G --> GA --> AR
    D --> ING
    W --> CR
    AR --> ING & CR
    ING --> R1
    CR --> R1
    R1 -->|seeds| DES --> RL
    RL --- VT
    RL -->|drafts| Q1
    Q6 -.->|one repair| RL
    Q7 -->|accepted| REG --> EXP --> GYM
    REG --> FUN

    LLM -.-> GA & DES & RL & Q2 & Q4 & Q5
    SB -.-> VT & Q5 & Q7
```

**Stage order** (each stage resumes by reading the registry and skipping finished items):

```
ingest → analyze → [crawl] → refine → compile → qa → export → report
```

### Components

| Module | Role |
|---|---|
| `orchestrator/` | `goal_analyst` turns the goal into a `JobSpec`. `architect` runs the stages, enforces budgets and loops until coverage is met |
| `acquisition/` | Mode A: `ingest`, `parsers` and `chunker` handle local files and URLs. Mode B: `scout`, `search_providers` and `crawler` handle the web |
| `refinery/` | Normalization, quality scoring, exact and MinHash near-dup removal, taxonomy tagging, a taskability judge |
| `compiler/` | `designer` proposes tasks from seeds. `revision_loop` drafts the instruction, verifier, reference solution and environment, then revises against a quality gate |
| `compiler/verifiers/` | Deterministic `exact_answer`, LLM-judged `rubric` (binary reward via threshold), sandboxed `execution` (hidden unittests, anti-tamper scan) |
| `qa/` | 7-stage gauntlet: static checks, judge panel, dedup, red-team probes, pass@k difficulty, doctor, Gym gate |
| `registry/` | SQLite registry with full lineage, plus the Harbor/Gym task exporter |
| `report/` | Funnel report (`funnel_report.md/.json`) |
| `llm/` | OpenRouter client with caching and role-based concurrency, a fake LLM for tests, prompt templates |
| `sandbox/` | Docker runner (offline, pid/mem caps) |

### Difficulty buckets (relative to the target model)

| pass@8 rate | Outcome |
|---|---|
| ≥ 0.9 | too easy (5% kept as `warmup`) |
| (0, 0.9) | **learnable**: kept |
| 0 | sent to the doctor: `genuinely_hard` becomes **frontier**; anything else gets one repair, then full QA again |

## Quick start

```bash
cd envfactory
uv venv --python python3.12 .venv
uv pip install --python .venv/bin/python -e <path-to-gym> -e '.[dev]'
cp .env.example .env && chmod 600 .env     # fill in OPENROUTER_API_KEY, TAVILY_API_KEY
.venv/bin/pytest -q                         # fake LLM, no network

# Mode A: data given
.venv/bin/envfactory run --goal "Answer questions about the provided company policy documents" \
    --sources samples/policies --target-tasks 50

# Mode B: no data
.venv/bin/envfactory run --goal "Solve introductory probability word problems" --target-tasks 50
```

Requires Docker and the Gym package (`gym-rl`). `pyproject.toml` points `gym-rl` at a local
path, so change `[tool.uv.sources]` to match your checkout.

## Not in this repo

- `envfactory/runs/`: run outputs (exported tasks, LLM caches, `registry.db`). They are regenerable and gitignored.
- `.env`: API keys. Use `envfactory/.env.example` as the template.
- `.venv/`: create it locally with the commands above.
