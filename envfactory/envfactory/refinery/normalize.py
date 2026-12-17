"""Normalization and cheap heuristic filters (no LLM)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

BOILERPLATE = re.compile(
    r"(?i)^(accept (all )?cookies|we use cookies|cookie (policy|settings)|skip to (main )?content|"
    r"subscribe to (our )?newsletter|all rights reserved|sign in|log in|share this|"
    r"follow us on|privacy policy\s*\|)")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    lines = [re.sub(r"[  ]+", " ", ln).rstrip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not BOILERPLATE.match(ln.strip())]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_repeated_lines(texts: list[str], min_docs: int = 3) -> list[str]:
    """Drop lines that repeat across >= min_docs documents of one domain (nav, footers)."""
    counts = Counter(ln.strip() for t in texts for ln in set(t.split("\n")) if len(ln.strip()) > 3)
    common = {ln for ln, c in counts.items() if c >= min_docs}
    if not common:
        return texts
    return ["\n".join(ln for ln in t.split("\n") if ln.strip() not in common) for t in texts]


_EN_STOP = {"the", "and", "of", "to", "a", "in", "is", "for", "that", "on", "with", "as", "are",
            "be", "by", "this", "it", "or", "an", "from", "at", "if", "not", "you", "must"}


def heuristic_problem(text: str, modality: str, *, min_words: int, max_words: int,
                      min_alpha: float, max_rep: float, languages: list[str]) -> str | None:
    """A drop reason code, or None. Q/A pairs, tables and code are exempt from prose checks."""
    if modality == "image":
        return None            # an image seed's text is a caption; the image is the content
    words = text.split()
    if modality not in ("qa_pair", "table", "code") and len(words) < min_words:
        return f"too_short:{len(words)}w"
    if len(words) > max_words * 2:
        return f"too_long:{len(words)}w"
    if modality in ("text", "other"):
        alpha = sum(c.isalpha() for c in text) / max(1, len(text))
        if alpha < min_alpha:
            return f"low_alpha:{alpha:.2f}"
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(lines) >= 5:
            rep = 1 - len(set(lines)) / len(lines)
            if rep > max_rep:
                return f"repeated_lines:{rep:.2f}"
        if "en" in languages and len(languages) == 1:
            low = [w.lower().strip(".,;:()") for w in words[:400]]
            stop = sum(w in _EN_STOP for w in low) / max(1, len(low))
            if stop < 0.04:
                return f"not_english:{stop:.3f}"
    return None
