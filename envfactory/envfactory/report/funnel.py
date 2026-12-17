"""Funnel report per run: markdown + JSON.

counts per stage, survival per stage broken down by source, top drop reasons,
accepted tasks per taxonomy node / verifier type / difficulty bucket, LLM calls
and cost per stage, and random accepted/rejected samples for eyeballing."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

STAGE_ORDER = ["ingest", "crawl", "refine:heuristic", "refine:exact_dup", "refine:near_dup",
               "refine:quality", "refine:taskability", "refine", "compile:design", "compile:author",
               "compile:revision", "compile", "qa:static", "qa:judges", "qa:dedup", "qa:redteam",
               "qa:difficulty", "qa:doctor", "qa:harbor_gate", "qa:gym_gate", "qa:error", "accepted"]


def _short(uri: str) -> str:
    if "//" in uri:
        return uri.split("/")[2]
    return Path(uri).name or uri


def _llm_stats(run_dir: Path) -> dict:
    stats: dict[str, dict] = defaultdict(lambda: {"calls": 0, "cached": 0, "tokens_in": 0, "tokens_out": 0,
                                                  "cost_usd": 0.0, "errors": 0})
    p = run_dir / "llm_calls.jsonl"
    if p.is_file():
        for line in p.read_text().splitlines():
            e = json.loads(line)
            s = stats[e.get("stage", "-")]
            s["calls"] += 1
            s["cached"] += int(bool(e.get("cached")))
            s["errors"] += int("error" in e)
            s["tokens_in"] += e.get("tokens_in") or 0
            s["tokens_out"] += e.get("tokens_out") or 0
            s["cost_usd"] = round(s["cost_usd"] + (e.get("cost") or 0.0), 4)
    return dict(stats)


def build(reg, run_id: str, run_dir: Path) -> dict:
    job = reg.load_job(run_id)
    events = reg.events(run_id)
    tasks = reg.tasks(run_id)
    seeds = reg.seeds(run_id)
    stages: dict[str, Counter] = defaultdict(Counter)
    by_source: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    reasons: dict[str, Counter] = defaultdict(Counter)
    # A repaired task goes through the stages again under the same id: count every
    # item once per stage, by its LATEST kept/dropped outcome there (repairs are
    # counted separately), so the funnel never grows from one step to the next.
    latest: dict[tuple[str, str], object] = {}
    for e in events:
        if e.outcome == "repaired":
            stages[e.stage]["repaired"] += 1
            by_source[e.stage][_short(e.source_uri)]["repaired"] += 1
        else:
            latest[(e.stage, e.item_id)] = e
    for e in latest.values():
        stages[e.stage][e.outcome] += 1
        by_source[e.stage][_short(e.source_uri)][e.outcome] += 1
        if e.outcome == "dropped":
            reasons[e.stage][e.reason or "?"] += 1
    accepted = [t for t in tasks if t.status == "accepted"]
    rejected = [t for t in tasks if t.status == "rejected"]
    tax = {n.id: {"name": n.name, "target": round(n.target_share * job.target_tasks, 1), "accepted": 0}
           for n in job.taxonomy}
    for t in accepted:
        for tag in t.taxonomy_tags[:1]:
            tax.setdefault(tag, {"name": tag, "target": 0, "accepted": 0})["accepted"] += 1
    rng = random.Random(run_id)
    funnel_counts = {
        "raw_seeds": len(seeds),
        "kept_seeds": sum(s.status == "kept" for s in seeds),
        "tasks_drafted": stages["compile"]["kept"],
        "tasks_compile_dropped": stages["compile"]["dropped"],
        **{f"after_{st}": stages[st]["kept"] for st in ("qa:static", "qa:judges", "qa:redteam",
                                                        "qa:difficulty", "qa:harbor_gate", "qa:gym_gate")},
        "accepted": len(accepted),
    }
    return {
        "run_id": run_id, "goal": job.goal, "mode": job.mode, "target_tasks": job.target_tasks,
        "taxonomy_notes": job.notes,
        "funnel": funnel_counts,
        "stages": {s: dict(stages[s]) for s in STAGE_ORDER if s in stages},
        "by_source": {s: {src: dict(c) for src, c in by_source[s].items()} for s in STAGE_ORDER if s in by_source},
        "top_drop_reasons": {s: reasons[s].most_common(10) for s in STAGE_ORDER if reasons[s]},
        "accepted_by_taxonomy": tax,
        "accepted_by_verifier_type": dict(Counter(t.verifier_type for t in accepted)),
        "accepted_by_bucket": dict(Counter(t.metadata.difficulty_bucket for t in accepted)),
        # exact_answer tasks whose answer the red-team model guessed right WITHOUT the files
        "blind_guess_correct": [t.id for t in accepted
                                if (t.metadata.qa_report.get("redteam") or {}).get("blind_guess_correct")],
        "pass_rates": {t.id: t.metadata.pass_rate for t in accepted},
        "llm": _llm_stats(run_dir),
        "samples_accepted": [{"id": t.id, "type": t.verifier_type, "bucket": t.metadata.difficulty_bucket,
                              "pass_rate": t.metadata.pass_rate, "instruction": t.instruction[:600],
                              "gold": t.verifier.gold_answer}
                             for t in rng.sample(accepted, min(5, len(accepted)))],
        "samples_rejected": [{"id": t.id, "type": t.verifier_type, "reason": t.reject_reason,
                              "instruction": t.instruction[:300]}
                             for t in rng.sample(rejected, min(5, len(rejected)))],
    }


def to_markdown(r: dict) -> str:
    L = [f"# Funnel report — run `{r['run_id']}`", "", f"**Goal:** {r['goal']}  ",
         f"**Mode:** {r['mode']} · **Target tasks:** {r['target_tasks']} · **Accepted:** {r['funnel']['accepted']}", ""]
    if r.get("taxonomy_notes"):
        L += [f"_Goal analyst:_ {r['taxonomy_notes']}", ""]
    L += ["## Funnel", "", "| step | count | survival vs previous |", "|---|---:|---:|"]
    prev = None
    for k, v in r["funnel"].items():
        if k == "tasks_compile_dropped":
            L.append(f"| {k} | {v} | |")
            continue
        surv = f"{100 * v / prev:.0f}%" if prev else ""
        L.append(f"| {k} | {v} | {surv} |")
        prev = v if v else prev
    L += ["", "## Per stage (kept / dropped / repaired)", "", "| stage | kept | dropped | repaired | survival |",
          "|---|---:|---:|---:|---:|"]
    for s, c in r["stages"].items():
        k, d, rp = c.get("kept", 0), c.get("dropped", 0), c.get("repaired", 0)
        L.append(f"| {s} | {k} | {d} | {rp} | {100 * k / max(1, k + d):.0f}% |")
    L += ["", "## Survival by source", ""]
    for s, srcs in r["by_source"].items():
        if s in ("ingest", "crawl"):
            continue
        cells = ", ".join(f"{src}: {c.get('kept', 0)}/{c.get('kept', 0) + c.get('dropped', 0)}"
                          for src, c in sorted(srcs.items()))
        L.append(f"- **{s}** — {cells}")
    L += ["", "## Top drop reasons", ""]
    for s, rs in r["top_drop_reasons"].items():
        L.append(f"- **{s}**: " + "; ".join(f"`{reason}` ×{n}" for reason, n in rs))
    L += ["", "## Accepted tasks", "", "| taxonomy node | target | accepted |", "|---|---:|---:|"]
    for nid, t in r["accepted_by_taxonomy"].items():
        L.append(f"| {nid} | {t['target']} | {t['accepted']} |")
    L += ["", f"By verifier type: {r['accepted_by_verifier_type']}  ", f"By difficulty bucket: {r['accepted_by_bucket']}  ",
          f"Answer guessable without the files (red-team blind guess was right): "
          f"{len(r.get('blind_guess_correct', []))} — {', '.join(r.get('blind_guess_correct', [])) or 'none'}", ""]
    L += ["## LLM calls and cost", "", "| stage | calls | cached | tokens in | tokens out | errors | cost $ |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    tot = 0.0
    for s, st in sorted(r["llm"].items()):
        tot += st["cost_usd"]
        L.append(f"| {s} | {st['calls']} | {st['cached']} | {st['tokens_in']} | {st['tokens_out']} | "
                 f"{st['errors']} | {st['cost_usd']:.2f} |")
    L += [f"| **total** | | | | | | **{tot:.2f}** |", "", "## 5 random accepted tasks", ""]
    for t in r["samples_accepted"]:
        L += [f"### `{t['id']}` — {t['type']}, {t['bucket']}, pass@k={t['pass_rate']}", "",
              "> " + t["instruction"].replace("\n", "\n> "), ""] + ([f"Gold: `{t['gold']}`", ""] if t["gold"] else [])
    L += ["## 5 random rejected tasks", ""]
    for t in r["samples_rejected"]:
        L += [f"- `{t['id']}` ({t['type']}) — **{t['reason']}** — {t['instruction'][:200]!r}"]
    return "\n".join(L) + "\n"


def write(reg, run_id: str, run_dir: Path) -> tuple[Path, Path]:
    r = build(reg, run_id, run_dir)
    md, js = run_dir / "funnel_report.md", run_dir / "funnel_report.json"
    js.write_text(json.dumps(r, indent=1, default=str))
    md.write_text(to_markdown(r))
    return md, js
