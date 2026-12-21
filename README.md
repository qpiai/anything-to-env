<h1 align="center">Env Factory</h1>

<p align="center">
  <b>Turn a goal, a folder of documents, or the open web into verified RL environments.</b><br>
  Exports to <a href="https://github.com/laude-institute/harbor">Harbor</a> and <a href="https://github.com/meta-pytorch/OpenEnv">OpenEnv</a>.
</p>

<p align="center">
  <a href="https://github.com/qpiai/anything-to-env/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/qpiai/anything-to-env/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-blue.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.12%2B-blue.svg">
  <img alt="Harbor" src="https://img.shields.io/badge/Harbor-compatible-6f42c1.svg">
  <img alt="OpenEnv" src="https://img.shields.io/badge/OpenEnv-compatible-ee4c2c.svg">
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-tour">Quick tour</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="envfactory/README.md">Documentation</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

Training agents with RL needs tasks that are **hard, correct and impossible to game**. Env Factory
builds them for you. You describe the capability you want to train and, optionally, point it at
your data. It drafts candidate tasks, attacks them, calibrates their difficulty against your
target model, and keeps only the ones that survive.

- **Any domain, one pipeline.** It branches on *how a task is verified*, never on the topic.
- **Every task is proven.** Its reference solution scores 1, an untouched world scores 0, and red-team exploits fail.
- **Difficulty fits your model.** pass@k against the model you'll train sorts tasks into *learnable* and *frontier*.
- **Standard outputs.** Run tasks with any Harbor agent, or serve them as an OpenEnv environment.
- **Full lineage.** Every task traces back to the seed and source it came from.

## Installation

```bash
git clone <this-repo> && cd anything_to_env/envfactory
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[harbor,openenv]"
cp .env.example .env    # add OPENROUTER_API_KEY (and TAVILY_API_KEY to search the web)
```

You'll also need Docker. Task worlds, grading and the execution gate all run in containers.

## Quick tour

**1. Generate tasks** from your own files, or from the web when you have none:

```bash
envfactory run --goal "Answer questions about the provided company policies" \
               --sources samples/policies --target-tasks 50

envfactory run --goal "Solve introductory probability word problems" --target-tasks 50
```

**2. Evaluate an agent with Harbor.** The output folder is a Harbor dataset:

```bash
harbor run -p runs/<run_id>/tasks -a claude-code -m <model>
envfactory harbor-check --path runs/<run_id>/tasks      # re-prove every task: oracle ≥ 0.99, nop ≤ 0.1
```

**3. Or train against it through OpenEnv:**

```bash
envfactory export-openenv --tasks runs/<run_id>/tasks --out envs/policy_qa --name policy_qa
docker build -t policy_qa -f envs/policy_qa/server/Dockerfile envs/policy_qa
docker run -p 8000:8000 policy_qa
```

```python
from policy_qa import PolicyQaEnv, PolicyQaAction

with PolicyQaEnv(base_url="http://localhost:8000").sync() as env:
    obs = env.reset().observation                                   # a task and its world in /app
    env.step(PolicyQaAction(command="grep -ri overtime /app"))
    result = env.step(PolicyQaAction(submit=True, answer="...\nAnswer: 1.5x"))
    print(result.reward)                                            # graded by the task's own verifier
```

## How it works

```mermaid
flowchart LR
    A["Goal<br/>+ files · URLs · or web search"] --> B["Refine<br/>clean · dedup · score"]
    B -->|seeds| C["Compile<br/>instruction · world<br/>verifier · reference"]
    C -->|drafts| D["QA gauntlet<br/>judges · red team<br/>pass@k · doctor"]
    D -.->|one repair| C
    D --> E["Execution gate<br/>oracle = 1 · nop = 0"]
    E -->|accepted| F["Harbor tasks"]
    F --> G["OpenEnv env"]
```

Most candidates are dropped: **10–30% survival is normal**, and the funnel report shows where
each one died. Each surviving task carries one of three verifiers:

| Verifier | Grades | Reward |
|---|---|---|
| `exact_answer` | the final `Answer:` line, normalized (numbers, units, lists, expressions) | 0 / 1 |
| `rubric` | a deliverable, scored by an LLM judge against weighted atomic criteria | 0 / 1 (threshold) |
| `execution` | code, run against hidden unit tests in a hardened sandbox | fraction passed |

Every task directory is self-contained: `instruction.md`, `task.toml`, `environment/`,
`solution/solve.sh` and `tests/`. The grader is standard-library Python that runs offline. Harbor and
OpenEnv run the *same* grader, so they always agree on the reward.

## Documentation

| | |
|---|---|
| [`envfactory/README.md`](envfactory/README.md) | Configuration, models, task layout, verifier hardening, every QA stage |
| `envfactory --help` | All CLI commands (stages can be run one at a time, and each resumes where it stopped) |

## Contributing

Contributions are welcome: new verifier types, data sources, search providers and export targets.
Please read [CONTRIBUTING.md](CONTRIBUTING.md) first; everyone taking part is expected to follow our
[Code of Conduct](CODE_OF_CONDUCT.md). Tests run offline with a fake LLM:

```bash
uv pip install -e ".[dev,harbor,openenv]" && pytest -q
```

## Citation

```bibtex
@software{envfactory2026,
  title  = {Env Factory: Turning Anything into Verified RL Environments},
  year   = {2026},
  url    = {https://github.com/<org>/anything_to_env}
}
```

## License

Apache 2.0. See [LICENSE](LICENSE).
