# Changelog

Notable changes to Env Factory. Dates are when the change reached `main`.

## Unreleased

### Added
- CI: the test suite runs on every push and pull request (GitHub Actions).
- Issue and pull request templates, `SECURITY.md`, Dependabot.

## 2026-12-17

### Added
- **Image tasks.** Image files and scanned or drawing PDF pages (large-format sheets,
  CAD single-line diagrams, panel schedules) become image seeds. Every model role is
  shown the images; large drawings go as an overview plus labelled detail tiles.
  Export puts the full-resolution image at `/app/images/` and gives the rubric judge
  the overview and tiles. Needs the `vision` extra.
- `configs/vision.yaml`, with a target model that takes images.
- Reference examples: `--references` and `--reference-note` show the planning and
  writing models what tasks should look like.
- Harbor is the default export format (`--format gym` still available);
  `envfactory harbor-check` runs Harbor's oracle and nop agents on exported tasks.
- `envfactory export-openenv` packages exported tasks as an OpenEnv environment.
- `LICENSE` (Apache-2.0), `NOTICE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`.

### Changed
- A difficulty check that fails because the target model cannot take images now says
  so, instead of a generic calibration error. Ingest warns when there are image seeds.

## 2026-12-11

### Added
- Initial release: goal (+ optional files, URLs or web search) to verified RL tasks
  with `exact_answer`, `rubric` and `execution` verifiers, a QA gauntlet (static
  checks, judge panel, dedup, red team, difficulty calibration, doctor) and an
  execution gate.
