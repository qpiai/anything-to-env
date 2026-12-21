# Contributing to Env Factory

Thanks for your interest in Env Factory! Bug reports, fixes, docs and new features are all welcome.
This guide explains how to get set up and what we look for in a pull request.

By taking part in this project you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report a bug.** Open an issue with the command you ran, what you expected, and what happened
  instead (include the error and, if you can, the `funnel_report.md` of the run).
- **Suggest a feature.** Open an issue describing the use case before writing a large change, so
  we can agree on the approach first.
- **Improve the docs.** Typos, unclear steps and missing examples are all worth a PR.
- **Extend the pipeline.** Good places to start:
  - a new **verifier type** (see [below](#adding-a-verifier-type));
  - a new **search provider** (`envfactory/acquisition/search_providers.py`: subclass `SearchProvider`);
  - a new **file parser** for ingestion (`envfactory/acquisition/parsers.py`);
  - a new **export target** next to `envfactory/registry/export_harbor.py` and `export_openenv.py`.

Look for issues labelled `good first issue` if you're new to the codebase.

## Development setup

```bash
git clone <this-repo> && cd anything_to_env/envfactory
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev,harbor,openenv]"
pytest -q
```

The test suite runs **offline**: it uses a fake LLM and needs no API keys and no Docker. You only
need keys (in `envfactory/.env`, copied from `.env.example`) and Docker to run the full pipeline or
the Harbor gate.

## Before you open a pull request

1. **Tests pass:** `pytest -q`. Add tests for new behaviour and for every bug you fix.
2. **Exports stay valid.** If you touched the task exporter or the grader, check that
   tasks still pass Harbor's own checks:
   ```bash
   envfactory harbor-check --path <exported tasks>     # oracle >= 0.99, nop <= 0.1
   harbor lint <exported tasks>/*/
   ```
3. **The OpenEnv template still validates.** If you touched `envfactory/openenv_template/`:
   ```bash
   envfactory export-openenv --tasks <exported tasks> --out /tmp/check_env --name check_env
   openenv validate /tmp/check_env
   ```
4. **No secrets or run outputs.** Never commit `.env`, API keys, `runs/` or generated `envs/`.

## Project rules

These keep the generated environments trustworthy. Changes that break them will be asked to
change course:

- **Domain-agnostic.** The pipeline branches on *how a task is verified*, never on its topic.
  No `if domain == "math"` logic.
- **The grader stays self-contained.** `compiler/verifiers/grader_template.py` is copied into every
  task and runs inside a minimal, offline container. Python standard library only.
- **Zero reward noise.** A verifier must return the same reward for the same answer. A grader that
  cannot reach a verdict writes no reward file. It never guesses a 0.
- **Cheap checks before expensive ones.** Deterministic checks run before LLM calls.
- **Lineage is preserved.** Every task keeps track of the seeds and sources it came from.

## Adding a verifier type

1. Add the name to `VerifierType` in `envfactory/schemas.py` and to the `Literal` in
   `envfactory/compiler/designer.py`, plus any new fields to `VerifierSpec`.
2. Implement grading in `grader_template.py` (a `grade_<type>(cfg)` function that calls
   `write_reward`) and register it in `main()`.
3. Write the task-side config in `verifier_config()` and the oracle in `solve_sh()` in
   `envfactory/registry/export_harbor.py`.
4. Teach the author prompt about it (`envfactory/llm/prompts/author.md`) and add red-team probes
   for its obvious exploits (`envfactory/qa/redteam.py`).
5. Add tests: the reference scores 1, a no-op answer scores 0, and the known exploits score 0.

## Pull request guidelines

- Keep PRs small and focused: one fix or feature per PR.
- Explain **what** changed and **how you tested it** in the description.
- Match the style of the surrounding code: type hints, short docstrings that say *why*, no dead code.
- Sign off your commits to certify the
  [Developer Certificate of Origin](https://developercertificate.org/):
  `git commit -s -m "Add SerpAPI pagination"`.

A maintainer will review your PR, usually within a week. Expect a few review comments. That's
normal and not a rejection.

## Reporting security issues

Please **do not** open a public issue for security problems (for example, a way for an agent to
read hidden tests or forge a reward). Report them privately to the maintainers at
**abhishek.hs@qpiai.tech** and we will respond as quickly as we can. See
[SECURITY.md](SECURITY.md) for what to include.

## License

By contributing, you agree that your contributions will be licensed under the
[Apache License 2.0](LICENSE), the same license as the project.
