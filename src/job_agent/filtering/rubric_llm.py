"""Rubric LLM stage (handoff #007).

Audits the embedding-stage breakdown for the top-X% of jobs by embedding
score. Calls the configured `cfg.ai.backend` (claude_sdk, claude_subprocess,
codex, or stub for tests) via the existing `generate_json` helper.

Outputs are clamped: `|final_score - embedding_score| ≤ 0.2`. The rubric
is the authoritative location decision for non-trivial cases — when it
returns `location_verdict="reject"`, the runner appends a `location_hard`
disqualifier and demotes the job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..ai.backend import Backend, generate_json
from ..config import Config, FactBook
from ..embeddings.corpus import valid_fact_ids
from ..models import Disqualifier, Job
from ..prompts.templates import rubric_prompt
from .embedding import ScoreBreakdown, breakdown_to_json


@dataclass
class RubricResult:
    """Output of the rubric stage. `ok=False` means the LLM call failed and
    the runner should degrade to the embedding-only result."""

    ok: bool
    embedding_score: float
    rubric_score: float
    final_score: float
    location_verdict: str            # "pass" | "review" | "reject"
    location_reason: str
    matched_facts: list[dict[str, Any]] = field(default_factory=list)
    gaps: list[dict[str, Any]] = field(default_factory=list)
    disqualifiers: list[Disqualifier] = field(default_factory=list)
    notes: str = ""
    error: str = ""


def _clamp_final(embedding: float, rubric: float) -> float:
    """Bounded ±0.2 nudge from rubric onto embedding."""
    raw = embedding + (rubric - embedding) * 0.4
    lo = max(0.0, embedding - 0.2)
    hi = min(1.0, embedding + 0.2)
    return max(lo, min(hi, raw))


def _user_context(cfg: Config, fb: FactBook) -> dict[str, Any]:
    return {
        "city": cfg.user.city or "",
        "country": cfg.user.country or "",
        "eu_remote_allowed": bool(cfg.user.eu_remote_allowed),
        "onsite_radius_km": int(cfg.user.onsite_radius_km or 0),
        "languages": fb.languages or [],
    }


def rubric_score(
    job: Job,
    fb: FactBook,
    breakdown: ScoreBreakdown,
    cfg: Config,
    *,
    backend: Backend,
) -> RubricResult:
    matched_json, gaps_json = breakdown_to_json(breakdown)
    breakdown_payload = {
        "embedding_score": breakdown.score,
        "matched_facts": matched_json,
        "gaps": gaps_json,
    }
    valid_ids = sorted(valid_fact_ids(fb))
    sys, user, schema = rubric_prompt(
        job_title=job.title or "",
        company=job.company or "",
        location_text=job.location_text or "",
        jd=(job.description_text or "") + "\n\n" + (job.requirements_text or ""),
        breakdown_json=breakdown_payload,
        user_context=_user_context(cfg, fb),
        valid_fact_ids=valid_ids,
    )
    res = generate_json(backend, system=sys, user=user, schema=schema)
    if not res.ok:
        return RubricResult(
            ok=False,
            embedding_score=breakdown.score,
            rubric_score=breakdown.score,
            final_score=breakdown.score,
            location_verdict="review",
            location_reason="rubric LLM did not return parseable JSON",
            matched_facts=matched_json,
            gaps=gaps_json,
            disqualifiers=[],
            notes="",
            error=res.error,
        )

    data = res.data
    valid_id_set = set(valid_ids)
    cleaned_matched: list[dict[str, Any]] = []
    dropped = 0
    for m in data.get("matched_facts") or []:
        fid = m.get("fact_id") or ""
        if fid not in valid_id_set:
            dropped += 1
            continue
        cleaned_matched.append({
            "fact_id": fid,
            "requirement": m.get("requirement", ""),
            "rationale": m.get("rationale", ""),
        })
    cleaned_gaps: list[dict[str, Any]] = []
    for g in data.get("gaps") or []:
        # gaps may cite a best_fact_id that's outside the corpus — keep the
        # gap but blank an invalid id so we don't propagate hallucinations.
        bf = g.get("best_fact_id") or ""
        cleaned_gaps.append({
            "requirement": g.get("requirement", ""),
            "must_have": bool(g.get("must_have", False)),
            "best_fact_id": bf if bf in valid_id_set else "",
            "rationale": g.get("rationale", ""),
        })

    raw_rubric = float(data.get("score") or 0.0)
    raw_rubric = max(0.0, min(1.0, raw_rubric))
    final = _clamp_final(breakdown.score, raw_rubric)

    location_verdict = data.get("location_verdict") or "review"
    location_reason = (data.get("location_reason") or "").strip()
    notes = (data.get("notes") or "").strip()
    if dropped:
        notes = (
            (notes + " " if notes else "")
            + f"[dropped {dropped} cite(s) with invalid fact_id]"
        )

    disqualifiers: list[Disqualifier] = []
    for d in data.get("disqualifiers") or []:
        kind = (d.get("kind") or "other").lower()
        detail = (d.get("detail") or "").strip()
        if not detail:
            continue
        disqualifiers.append(
            Disqualifier(kind=kind, detail=detail, source="rubric_llm")
        )
    if location_verdict == "reject":
        disqualifiers.append(
            Disqualifier(
                kind="location_hard",
                detail=location_reason or "rubric flagged location as incompatible",
                source="rubric_llm",
            )
        )

    return RubricResult(
        ok=True,
        embedding_score=breakdown.score,
        rubric_score=raw_rubric,
        final_score=final,
        location_verdict=location_verdict,
        location_reason=location_reason,
        matched_facts=cleaned_matched,
        gaps=cleaned_gaps,
        disqualifiers=disqualifiers,
        notes=notes,
    )
