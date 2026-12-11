"""SQLite registry: runs, seeds, tasks, funnel_events. Items are stored as JSON
blobs keyed by content-hash ids, so a rerun is idempotent and every stage can
resume from what is already recorded."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Iterable

from envfactory.schemas import FunnelEvent, JobSpec, SeedRecord, TaskSpec

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, job TEXT, stages TEXT DEFAULT '[]');
CREATE TABLE IF NOT EXISTS seeds (run_id TEXT, id TEXT, status TEXT, source TEXT, data TEXT,
                                  PRIMARY KEY (run_id, id));
CREATE TABLE IF NOT EXISTS tasks (run_id TEXT, id TEXT, status TEXT, data TEXT,
                                  PRIMARY KEY (run_id, id));
CREATE TABLE IF NOT EXISTS funnel_events (run_id TEXT, stage TEXT, item_id TEXT, item_kind TEXT,
                                          source_uri TEXT, outcome TEXT, reason TEXT, note TEXT,
                                          at TEXT);
CREATE INDEX IF NOT EXISTS fe_run ON funnel_events (run_id, stage);
"""


class Registry:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=60)

    # runs
    def save_job(self, job: JobSpec) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO runs (run_id, job) VALUES (?, ?) ON CONFLICT(run_id) "
                      "DO UPDATE SET job=excluded.job", (job.run_id, job.model_dump_json()))

    def load_job(self, run_id: str) -> JobSpec:
        with self._conn() as c:
            row = c.execute("SELECT job FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if not row:
            raise SystemExit(f"no run {run_id!r} in {self.path}")
        return JobSpec.model_validate_json(row[0])

    def stages_done(self, run_id: str) -> list[str]:
        with self._conn() as c:
            row = c.execute("SELECT stages FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else []

    def mark_stage(self, run_id: str, stage: str) -> None:
        with self._lock, self._conn() as c:
            done = self.stages_done(run_id)
            if stage not in done:
                done.append(stage)
            c.execute("UPDATE runs SET stages=? WHERE run_id=?", (json.dumps(done), run_id))

    def unmark_stage(self, run_id: str, stage: str) -> None:
        with self._lock, self._conn() as c:
            done = [s for s in self.stages_done(run_id) if s != stage]
            c.execute("UPDATE runs SET stages=? WHERE run_id=?", (json.dumps(done), run_id))

    # seeds
    def upsert_seeds(self, run_id: str, seeds: Iterable[SeedRecord]) -> None:
        with self._lock, self._conn() as c:
            c.executemany("INSERT OR REPLACE INTO seeds VALUES (?, ?, ?, ?, ?)",
                          [(run_id, s.id, s.status, s.provenance.uri, s.model_dump_json())
                           for s in seeds])

    def seeds(self, run_id: str, status: str | None = None) -> list[SeedRecord]:
        q, args = "SELECT data FROM seeds WHERE run_id=?", [run_id]
        if status:
            q += " AND status=?"
            args.append(status)
        with self._conn() as c:
            return [SeedRecord.model_validate_json(r[0]) for r in c.execute(q + " ORDER BY rowid", args)]

    def has_seed(self, run_id: str, seed_id: str) -> bool:
        with self._conn() as c:
            return c.execute("SELECT 1 FROM seeds WHERE run_id=? AND id=?",
                             (run_id, seed_id)).fetchone() is not None

    # tasks
    def upsert_task(self, run_id: str, task: TaskSpec) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO tasks VALUES (?, ?, ?, ?)",
                      (run_id, task.id, task.status, task.model_dump_json()))

    def tasks(self, run_id: str | None, status: str | None = None) -> list[TaskSpec]:
        q, args = "SELECT data FROM tasks WHERE 1=1", []
        if run_id:
            q += " AND run_id=?"
            args.append(run_id)
        if status:
            q += " AND status=?"
            args.append(status)
        with self._conn() as c:
            return [TaskSpec.model_validate_json(r[0]) for r in c.execute(q + " ORDER BY rowid", args)]

    def accepted_other_runs(self, run_id: str) -> list[TaskSpec]:
        with self._conn() as c:
            return [TaskSpec.model_validate_json(r[0]) for r in c.execute(
                "SELECT data FROM tasks WHERE run_id!=? AND status='accepted'", (run_id,))]

    # funnel
    def event(self, ev: FunnelEvent) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO funnel_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (ev.run_id, ev.stage, ev.item_id, ev.item_kind, ev.source_uri, ev.outcome,
                       ev.reason, ev.note, ev.at))

    def events(self, run_id: str) -> list[FunnelEvent]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM funnel_events WHERE run_id=? ORDER BY rowid",
                             (run_id,)).fetchall()
        keys = ["run_id", "stage", "item_id", "item_kind", "source_uri", "outcome", "reason",
                "note", "at"]
        return [FunnelEvent(**dict(zip(keys, r))) for r in rows]


class Funnel:
    """Convenience: log a funnel event for a seed or a task."""

    def __init__(self, reg: Registry, run_id: str):
        self.reg, self.run_id = reg, run_id

    def seed(self, stage: str, seed: SeedRecord, outcome: str, reason: str | None = None,
             note: str | None = None) -> None:
        self.reg.event(FunnelEvent(run_id=self.run_id, stage=stage, item_id=seed.id,
                                   item_kind="seed", source_uri=seed.provenance.uri,
                                   outcome=outcome, reason=reason, note=(note or "")[:500] or None))

    def task(self, stage: str, task: TaskSpec, outcome: str, reason: str | None = None,
             note: str | None = None) -> None:
        src = (task.metadata.source_uris or ["?"])[0]
        self.reg.event(FunnelEvent(run_id=self.run_id, stage=stage, item_id=task.id,
                                   item_kind="task", source_uri=src, outcome=outcome,
                                   reason=reason, note=(note or "")[:500] or None))
