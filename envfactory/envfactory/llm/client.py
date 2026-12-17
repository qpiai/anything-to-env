"""One LLM client for every role, over the OpenAI-compatible API (OpenRouter).

    LLMClient(cfg, run_dir).chat(role, messages, ...)          -> text
    LLMClient(cfg, run_dir).chat_json(role, prompt, schema)    -> validated pydantic object
    render(template, **vars)                                   -> (system, user)

Every call is logged to runs/<id>/llm_calls.jsonl (role, model, prompt hash,
tokens, latency, cost, parse success) and cached by prompt hash, so a rerun of
a stage costs nothing. `sample` is part of the cache key: pass@k attempts are k
distinct samples, and a rerun replays the same k.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, TypeVar

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel, ValidationError

from envfactory.config import Config, require_env

log = logging.getLogger("envfactory.llm")
T = TypeVar("T", bound=BaseModel)

PROMPTS_DIR = Path(__file__).parent / "prompts"
_JINJA = Environment(loader=FileSystemLoader(str(PROMPTS_DIR)), undefined=StrictUndefined,
                     keep_trailing_newline=True, trim_blocks=True, lstrip_blocks=True)
_SPLIT = re.compile(r"^=== USER ===\s*$", re.M)


def user_content(text: str, images: list[str] | None, *, detail: bool = True) -> Any:
    """A user message's content: the text, then each image as a data URI.

    An image larger than what the agent is shown (a drawing sheet stored at full
    resolution) goes as the agent's overview followed by labelled detail tiles
    cut from the original, so the model reads the same fine print the agent can
    zoom into (envfactory.vision.views). `detail=False`: overviews only."""
    if not images:
        return text
    import base64

    from envfactory.vision import views

    parts: list[dict] = [{"type": "text", "text": text}]
    for i, shown in enumerate(views(list(images), detail=detail), start=1):
        for label, png in shown:
            if len(shown) > 1:
                parts.append({"type": "text", "text": f"[Image {i}, {label}]"})
            parts.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(png).decode()}})
    return parts


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


def render(template: str, **variables: Any) -> tuple[str, str]:
    """A prompt template -> (system, user). Templates are `<system>\n=== USER ===\n<user>`."""
    text = _JINJA.get_template(template if template.endswith(".md") else f"{template}.md").render(**variables)
    parts = _SPLIT.split(text, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return "", text.strip()


def extract_json(text: str) -> Any:
    """The JSON value in a reply; tolerant of code fences and prose around it."""
    if text is None:
        raise ValueError("empty reply")
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if fence and fence.group(1).strip()[:1] in "[{":
        s = fence.group(1).strip()
    try:
        return json.loads(s)
    except ValueError:
        pass
    starts = [i for i in (s.find("{"), s.find("[")) if i != -1]
    if not starts:
        raise ValueError("no JSON object in reply")
    a = min(starts)
    closer = "}" if s[a] == "{" else "]"
    b = s.rfind(closer)
    if b <= a:
        raise ValueError("unterminated JSON in reply")
    return json.loads(s[a:b + 1])


class _Cache:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")

    def _conn(self):
        return sqlite3.connect(self.path, timeout=60)

    def get(self, key: str) -> dict | None:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))


class LLMClient:
    def __init__(self, cfg: Config, run_dir: Path | None = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir) if run_dir else None
        self._clients: dict[str, Any] = {}
        self._sems = {name: threading.Semaphore(cfg.llm.concurrency) for name in cfg.models}
        self._lock = threading.Lock()
        self.calls = 0
        self.stage = "-"
        self.stats: dict[str, dict] = {}        # stage -> {calls, cached, in, out, cost}
        self.cache = _Cache(self.run_dir / "llm_cache.sqlite") if (self.run_dir and cfg.llm.cache) else None
        gen, judge = cfg.role("generator"), cfg.role("judge")
        if gen and judge and gen.model == judge.model:
            log.warning("generator and judge are the same model (%s): the spec recommends "
                        "a different family for the judge", gen.model)

    # ── plumbing ──────────────────────────────────────────────────────────
    def _client(self, base_url: str):
        if base_url not in self._clients:
            from openai import OpenAI
            key = require_env(self.cfg.llm.api_key_env, "LLM access")
            self._clients[base_url] = OpenAI(base_url=base_url, api_key=key,
                                             timeout=self.cfg.llm.timeout_s, max_retries=3)
        return self._clients[base_url]

    def _record(self, entry: dict) -> None:
        with self._lock:
            st = self.stats.setdefault(entry["stage"], {"calls": 0, "cached": 0, "in": 0,
                                                        "out": 0, "cost": 0.0})
            st["calls"] += 1
            st["cached"] += int(entry["cached"])
            if not entry["cached"]:
                st["in"] += entry.get("tokens_in") or 0
                st["out"] += entry.get("tokens_out") or 0
                st["cost"] += entry.get("cost") or 0.0
            if self.run_dir:
                with open(self.run_dir / "llm_calls.jsonl", "a") as f:
                    f.write(json.dumps(entry) + "\n")

    # ── API ───────────────────────────────────────────────────────────────
    def chat(self, role: str, messages: list[dict], *, temperature: float | None = None,
             sample: int = 0, max_tokens: int | None = None, stage: str | None = None) -> str:
        spec = self.cfg.role(role)
        if spec is None:
            raise LLMError(f"model role {role!r} is not configured")
        stage = stage or self.stage
        temp = temperature if spec.temperature else None
        key_src = json.dumps({"m": spec.model, "msgs": messages, "t": temp, "s": sample,
                              "x": spec.extra_body}, sort_keys=True)
        key = hashlib.sha256(key_src.encode()).hexdigest()
        base = {"role": role, "model": spec.model, "stage": stage, "prompt_hash": key[:16],
                "sample": sample}
        if self.cache and (hit := self.cache.get(key)) is not None:
            self._record({**base, "cached": True, "parse_ok": None})
            return hit["text"]
        with self._lock:
            if self.calls >= self.cfg.budgets.max_llm_calls:
                raise BudgetExceeded(f"max_llm_calls={self.cfg.budgets.max_llm_calls} reached")
            self.calls += 1
        kwargs: dict[str, Any] = {"model": spec.model, "messages": messages,
                                  "max_tokens": max_tokens or spec.max_tokens}
        if temp is not None:
            kwargs["temperature"] = temp
        if spec.extra_body:
            kwargs["extra_body"] = spec.extra_body
        client = self._client(spec.base_url or self.cfg.llm.base_url)
        t0 = time.monotonic()
        last_err: Exception | None = None
        with self._sems[role]:
            for attempt in range(3):
                try:
                    resp = client.chat.completions.create(**kwargs)
                    text = (resp.choices[0].message.content or "") if resp.choices else ""
                    if not text.strip() and attempt < 2:
                        last_err = LLMError("empty completion")
                        continue
                    break
                except Exception as e:      # noqa: BLE001 -- network/provider errors: retry
                    last_err = e
                    time.sleep(2 * (attempt + 1))
            else:
                self._record({**base, "cached": False, "error": str(last_err)[:300],
                              "latency_s": round(time.monotonic() - t0, 2)})
                raise LLMError(f"{role} call failed: {last_err}")
        usage = getattr(resp, "usage", None)
        tin = getattr(usage, "prompt_tokens", 0) or 0
        tout = getattr(usage, "completion_tokens", 0) or 0
        cost = (tin * spec.price_in + tout * spec.price_out) / 1e6
        self._record({**base, "cached": False, "tokens_in": tin, "tokens_out": tout,
                      "cost": round(cost, 6), "latency_s": round(time.monotonic() - t0, 2)})
        if self.cache:
            self.cache.put(key, {"text": text})
        return text

    def ask(self, role: str, template: str, *, temperature: float | None = None,
            sample: int = 0, stage: str | None = None, images: list[str] | None = None,
            detail: bool = True, **variables: Any) -> str:
        """`images`: PNG/JPEG paths shown to the model after the prompt (a vision
        seed or task -- every model that reads it must see what the agent sees)."""
        system, user = render(template, **variables)
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user_content(user, images, detail=detail)}]
        return self.chat(role, msgs, temperature=temperature, sample=sample, stage=stage)

    def chat_json(self, role: str, template: str, schema: type[T], *,
                  temperature: float | None = None, sample: int = 0, stage: str | None = None,
                  images: list[str] | None = None, detail: bool = True, **variables: Any) -> T:
        """Ask for JSON matching `schema`; validate; retry twice on a parse failure,
        showing the model its own error. `images` as in `ask`."""
        system, user = render(template, **variables)
        system = (system + "\n\n" if system else "") + (
            "Reply with ONLY a JSON value matching this JSON schema (no prose, no code fences):\n"
            + json.dumps(schema.model_json_schema()))
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user_content(user, images, detail=detail)}]
        err = ""
        for attempt in range(3):
            text = self.chat(role, msgs, temperature=temperature, sample=sample + 1000 * attempt,
                             stage=stage)
            try:
                return schema.model_validate(extract_json(text))
            except (ValueError, ValidationError) as e:
                err = str(e)[:800]
                msgs = msgs[:2] + [{"role": "assistant", "content": text[:6000]},
                                   {"role": "user", "content": f"That did not parse/validate: {err}\n"
                                    "Reply again with ONLY the corrected JSON."}]
        raise LLMError(f"{role}/{template}: no valid JSON after 3 attempts: {err}")

    def total_cost(self) -> float:
        return sum(s["cost"] for s in self.stats.values())
