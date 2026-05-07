"""Requirement-shaped JD chunker.

Strips HTML, splits on block-level boundaries (<li>, <p>, headings, bullet
glyphs), and drops short / boilerplate fragments. Designed for the v1 path
where we don't ask an LLM to pre-extract requirements (#008 will).
"""

from __future__ import annotations

import hashlib
import re


_BOILERPLATE = re.compile(
    r"(about us|who we are|our (mission|values|story)|benefits|perks|"
    r"why join|equal opportunity|we are an equal|salary|compensation|"
    r"our values|we offer)",
    re.I,
)
_BLOCK_SPLIT = re.compile(
    r"</(?:p|li|h[1-6]|div|tr|td|th)>\s*"
    r"|<(?:p|li|h[1-6]|div|tr|td|th|br)[^>]*>"
    r"|(?:^|\n)\s*[-•*·▪—–]\s+",
    re.I,
)
_TAGS = re.compile(r"<[^>]+>")
_NBSP = re.compile(r"&nbsp;|&#160;| ")


def jd_text_sha(description: str | None, requirements: str | None) -> str:
    """Cache key for a JD's chunked + embedded form."""
    h = hashlib.sha256()
    h.update((description or "").encode("utf-8", errors="ignore"))
    h.update(b"\x00")
    h.update((requirements or "").encode("utf-8", errors="ignore"))
    return h.hexdigest()


def split_requirements(
    description: str | None,
    requirements: str | None,
    *,
    chunk_min_chars: int = 30,
    chunk_max_chars: int = 600,
    cap: int = 30,
) -> list[str]:
    text = (description or "") + "\n\n" + (requirements or "")
    parts = _BLOCK_SPLIT.split(text)
    chunks: list[str] = []
    for p in parts:
        if not p:
            continue
        p = _TAGS.sub(" ", p)
        p = _NBSP.sub(" ", p)
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) < chunk_min_chars:
            continue
        if _BOILERPLATE.search(p[:200]):
            continue
        chunks.append(p[:chunk_max_chars])
    if len(chunks) < 3:
        flat = _NBSP.sub(" ", _TAGS.sub("\n", text))
        for p in re.split(r"\n{2,}", flat):
            p = re.sub(r"\s+", " ", p).strip()
            if not p or len(p) < chunk_min_chars or _BOILERPLATE.search(p[:200]):
                continue
            chunks.append(p[:chunk_max_chars])
    seen: set[str] = set()
    out: list[str] = []
    for c in chunks:
        key = c[:120].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out[:cap]
