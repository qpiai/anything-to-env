"""Environment builder (code): what the agent's workspace (/app) contains.

    exact_answer / rubric   the source document as a file (open-book), extra input
                            files from the author, or nothing (closed-book)
    execution               the author's input files + the starter solution file
                            (added at export from VerifierSpec.starter_code)

Base image: python:3.12-slim (Gym's BASE_IMAGE). No network in the world.
"""

from __future__ import annotations

import re

from envfactory.schemas import EnvironmentSpec, SeedRecord

FORBIDDEN_PREFIXES = ("tests/", "solution/", "logs/")


def source_doc_path(seed: SeedRecord) -> str:
    title = seed.provenance.title or seed.provenance.uri.rsplit("/", 1)[-1] or "source"
    stem = re.sub(r"\.[a-z0-9]{1,5}$", "", title.lower())
    stem = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")[:48] or "source"
    if seed.modality == "table":
        return f"data/{stem}.txt"
    if seed.modality == "code":
        return f"src/{stem}.py" if not stem.endswith("_py") else f"src/{stem[:-3]}.py"
    return f"docs/{stem}.md"


def build_environment(workspace: str, seed: SeedRecord, files: dict[str, str] | None,
                      base_image: str = "python:3.12-slim") -> EnvironmentSpec:
    out: dict[str, str] = {}
    for path, content in (files or {}).items():
        p = str(path).lstrip("/")
        if p.startswith("app/"):
            p = p[4:]
        if not p or ".." in p.split("/") or p.startswith(FORBIDDEN_PREFIXES):
            continue
        out[p] = str(content)
    if workspace == "source_document" and not seed.images:
        # (An image seed's source is the image itself: export puts it in /app/images/.)
        out.setdefault(source_doc_path(seed), seed.content)
    return EnvironmentSpec(files=out, base_image=base_image)
