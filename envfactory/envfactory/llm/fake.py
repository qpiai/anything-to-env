"""FakeLLMClient for tests: no network, scripted replies by template name."""

from __future__ import annotations

import json
from typing import Any, Callable

from pydantic import BaseModel

from envfactory.llm.client import extract_json, render


class FakeLLMClient:
    """`responses` maps a template name (or "chat:<role>") to a reply: a str, a
    JSON-able object, or a callable(variables) -> either."""

    def __init__(self, responses: dict[str, Any] | None = None):
        self.responses = responses or {}
        self.calls: list[tuple[str, str, dict]] = []
        self.stage = "-"
        self.stats: dict = {}

    def _reply(self, key: str, variables: dict) -> str:
        if key not in self.responses:
            raise KeyError(f"FakeLLMClient has no reply for {key!r}")
        r = self.responses[key]
        if callable(r):
            r = r(variables)
        return r if isinstance(r, str) else json.dumps(r)

    def chat(self, role: str, messages: list[dict], **kw) -> str:
        self.calls.append((role, "chat", {"messages": messages, **kw}))
        return self._reply(f"chat:{role}", {"messages": messages, **kw})

    def ask(self, role: str, template: str, **variables) -> str:
        render(template, **{k: v for k, v in variables.items()
                            if k not in ("temperature", "sample", "stage", "images", "detail")})
        self.calls.append((role, template, variables))
        return self._reply(template, variables)

    def chat_json(self, role: str, template: str, schema: type[BaseModel], **variables):
        render(template, **{k: v for k, v in variables.items()
                            if k not in ("temperature", "sample", "stage", "images", "detail")})
        self.calls.append((role, template, variables))
        return schema.model_validate(extract_json(self._reply(template, variables)))

    def total_cost(self) -> float:
        return 0.0
