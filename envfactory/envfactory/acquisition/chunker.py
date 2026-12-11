"""Split long documents into seed-sized chunks on headings, then paragraphs."""

from __future__ import annotations

import re

_HEADING = re.compile(r"(?m)^(?=#{1,4} |\d+(?:\.\d+)*\.? [A-Z])")


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def chunk(text: str, min_tokens: int = 300, max_tokens: int = 1200) -> list[str]:
    if approx_tokens(text) <= max_tokens:
        return [text]
    sections = [s for s in _HEADING.split(text) if s.strip()]
    pieces: list[str] = []
    for sec in sections:
        if approx_tokens(sec) <= max_tokens:
            pieces.append(sec)
            continue
        for para in re.split(r"\n\s*\n", sec):
            if approx_tokens(para) <= max_tokens:
                pieces.append(para)
            else:   # one giant paragraph: hard split
                step = max_tokens * 4
                pieces.extend(para[i:i + step] for i in range(0, len(para), step))
    # Greedily merge small pieces up to max_tokens, so chunks are >= min_tokens when possible.
    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if cur and approx_tokens(cur) + approx_tokens(p) > max_tokens:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        if chunks and approx_tokens(cur) < min_tokens and \
                approx_tokens(chunks[-1]) + approx_tokens(cur) <= max_tokens * 1.25:
            chunks[-1] += "\n\n" + cur
        else:
            chunks.append(cur)
    return [c.strip() for c in chunks if c.strip()]
