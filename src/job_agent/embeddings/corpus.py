"""Fact corpus builder.

Converts `facts.yaml` into a list of `FactUnit` rows that can be embedded.
Each unit has a stable id (so embeddings can be cached by `facts_sha`),
a kind tag, a weight, and the verbatim text we send to the embedder.

Mirrors §3 of `research/scoring-design.md` and the spike's `build_fact_corpus`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from ..config import FactBook


@dataclass(frozen=True)
class FactUnit:
    fact_id: str
    kind: str
    weight: float
    text: str


def fact_corpus_sha(facts_path: str | Path) -> str:
    """sha256 of the facts.yaml file on disk. Used as a cache key."""
    p = Path(facts_path)
    if not p.exists():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_fact_corpus(fb: FactBook) -> list[FactUnit]:
    units: list[FactUnit] = []
    for exp in fb.experience:
        eid = exp.get("id") or ""
        for b in exp.get("bullets") or []:
            if b:
                units.append(FactUnit(eid, "experience", 1.0, b))
        for tool in exp.get("tools") or []:
            if tool:
                units.append(
                    FactUnit(eid, "tool", 0.8, f"I have hands-on experience with {tool}.")
                )
    for proj in fb.projects:
        pid = proj.get("id") or ""
        bullet = proj.get("bullet") or ""
        name = proj.get("name") or ""
        if bullet:
            units.append(FactUnit(pid, "project", 1.0, bullet))
        if name and bullet:
            units.append(FactUnit(pid, "project", 0.8, f"{name}: {bullet}"))
    for skill in fb.skills.get("honest") or []:
        if skill:
            units.append(
                FactUnit(
                    f"skill_honest:{skill}", "skill_honest", 1.0,
                    f"I have hands-on experience with {skill}.",
                )
            )
    for skill in fb.skills.get("learning") or []:
        if skill:
            units.append(
                FactUnit(
                    f"skill_learning:{skill}", "skill_learning", 0.5,
                    f"I am currently learning {skill}.",
                )
            )
    for f in fb.facts:
        units.append(FactUnit(f.id, "claim", 1.0, f.claim))
        for s in f.allowed_strengthening or []:
            if s:
                units.append(FactUnit(f.id, "claim", 1.0, s))
    for edu in fb.education:
        eid = edu.get("id") or ""
        deg = edu.get("degree") or ""
        notes = edu.get("notes") or ""
        if deg or notes:
            units.append(
                FactUnit(eid, "education", 0.7, f"{deg}. {notes}".strip(". "))
            )

    seen: set[tuple[str, str]] = set()
    out: list[FactUnit] = []
    for u in units:
        key = (u.kind, u.text)
        if not u.text.strip() or key in seen:
            continue
        seen.add(key)
        out.append(u)
    return out


def valid_fact_ids(fb: FactBook) -> set[str]:
    """All fact IDs the rubric LLM is allowed to cite (handoff #007)."""
    out: set[str] = set()
    for exp in fb.experience:
        if exp.get("id"):
            out.add(exp["id"])
    for proj in fb.projects:
        if proj.get("id"):
            out.add(proj["id"])
    for f in fb.facts:
        if f.id:
            out.add(f.id)
    for edu in fb.education:
        if edu.get("id"):
            out.add(edu["id"])
    for skill in fb.skills.get("honest") or []:
        if skill:
            out.add(f"skill_honest:{skill}")
    for skill in fb.skills.get("learning") or []:
        if skill:
            out.add(f"skill_learning:{skill}")
    return out
