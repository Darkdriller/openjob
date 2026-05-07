"""Rubric LLM stage — schema, fact-id validation, ±0.2 cap, location verdicts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from job_agent.ai.backend import Backend
from job_agent.config import (
    AICfg, AutomationCfg, BrowserCfg, Config, DriveCfg, EmbeddingsCfg,
    ResumeCfg, ScheduleCfg, ScoringCfg, TargetsCfg, TrackingCfg, UserCfg,
    load_facts,
)
from job_agent.filtering.embedding import Gap, MatchedFact, ScoreBreakdown
from job_agent.filtering.rubric_llm import _clamp_final, rubric_score
from job_agent.models import Job


REPO = Path(__file__).resolve().parents[2]
FACTS = REPO / "tests" / "fixtures" / "test_facts.yaml"


class CannedJSONBackend(Backend):
    """Returns a fixed JSON payload for deterministic tests."""

    name = "canned"

    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, *, want_json: bool = False) -> str:
        self.calls.append((system, user))
        return json.dumps(self.payload)


class FailingBackend(Backend):
    name = "failing"

    def complete(self, system: str, user: str, *, want_json: bool = False) -> str:
        return "this is not JSON"


def _cfg() -> Config:
    return Config(
        user=UserCfg(name="T", city="Erlangen", country="DE",
                     eu_remote_allowed=True, onsite_radius_km=25,
                     languages=["en", "de"]),
        targets=TargetsCfg(role_titles=[], skills=[], minimum_match_score=40),
        resume=ResumeCfg(),
        drive=DriveCfg(),
        tracking=TrackingCfg(),
        browser=BrowserCfg(),
        automation=AutomationCfg(),
        schedule=ScheduleCfg(),
        ai=AICfg(backend="stub"),
        embeddings=EmbeddingsCfg(backend="stub", dim=64),
        scoring=ScoringCfg(engine="embedding"),
    )


def _job(**kw) -> Job:
    base = dict(source="t", source_job_id="x", title="", company="",
                dedupe_key="t::x")
    base.update(kw)
    return Job(**base)


def _breakdown(score: float = 0.7) -> ScoreBreakdown:
    return ScoreBreakdown(
        score=score,
        matched=[
            MatchedFact(0, "Build CI/CD pipelines",
                        "exp_ge_digital_001", "experience",
                        "Built a CI/CD pipeline with Jenkins.", 0.81),
        ],
        gaps=[
            Gap(1, "5+ years Java in production", 0.21,
                "skill_honest:typescript"),
        ],
        chunks_considered=2,
        facts_sha="abc",
    )


# ---------- structural ---------- #


def test_clamp_final_within_pm_02():
    # Pure embedding bound check: rubric way above embedding gets capped.
    assert _clamp_final(0.5, 0.99) == pytest.approx(0.5 + 0.196, abs=0.01)
    assert _clamp_final(0.5, 0.0) >= 0.3
    # Adversarial: rubric=1, embedding=0 → final ≤ 0.2.
    assert _clamp_final(0.0, 1.0) <= 0.2
    assert _clamp_final(0.0, 1.0) >= 0.0
    # Adversarial: rubric=0, embedding=1 → final ≥ 0.8.
    assert _clamp_final(1.0, 0.0) >= 0.8
    assert _clamp_final(1.0, 0.0) <= 1.0


def test_rubric_returns_ok_on_clean_payload():
    fb = load_facts(FACTS)
    payload = {
        "score": 0.85,
        "location_verdict": "pass",
        "location_reason": "Berlin is in DE; user country matches",
        "matched_facts": [
            {"fact_id": "exp_ge_digital_001",
             "requirement": "CI/CD with Jenkins",
             "rationale": "User built Jenkins pipelines."},
        ],
        "gaps": [
            {"requirement": "5y Java",
             "must_have": False,
             "best_fact_id": "skill_honest:python",
             "rationale": "User does not list Java."},
        ],
        "disqualifiers": [],
        "notes": "Strong fit.",
    }
    backend = CannedJSONBackend(payload)
    job = _job(title="x", description_text="y", location_text="Berlin, DE")
    res = rubric_score(job, fb, _breakdown(0.7), _cfg(), backend=backend)
    assert res.ok
    assert res.location_verdict == "pass"
    assert res.matched_facts[0]["fact_id"] == "exp_ge_digital_001"
    # ±0.2 cap holds.
    assert res.embedding_score - 0.2 <= res.final_score <= res.embedding_score + 0.2


def test_rubric_drops_invalid_fact_ids():
    fb = load_facts(FACTS)
    payload = {
        "score": 0.7,
        "location_verdict": "pass",
        "location_reason": "ok",
        "matched_facts": [
            {"fact_id": "exp_ge_digital_001",
             "requirement": "CI/CD", "rationale": "yes"},
            {"fact_id": "fake_id_made_up",
             "requirement": "X", "rationale": "no"},
        ],
        "gaps": [],
        "disqualifiers": [],
        "notes": "",
    }
    backend = CannedJSONBackend(payload)
    res = rubric_score(_job(), fb, _breakdown(0.6), _cfg(), backend=backend)
    assert res.ok
    fact_ids = {m["fact_id"] for m in res.matched_facts}
    assert "fake_id_made_up" not in fact_ids
    assert "exp_ge_digital_001" in fact_ids
    assert "dropped" in res.notes.lower()


def test_rubric_failure_degrades_gracefully():
    fb = load_facts(FACTS)
    res = rubric_score(_job(), fb, _breakdown(0.6), _cfg(),
                       backend=FailingBackend())
    assert res.ok is False
    assert res.location_verdict == "review"
    assert res.final_score == res.embedding_score


# ---------- location-verdict scenarios from #007 acceptance ---------- #


def test_rubric_location_pass_does_not_disqualify():
    """Spike #2040 golden case — Munich/Berlin/London → pass."""
    fb = load_facts(FACTS)
    payload = {
        "score": 0.7,
        "location_verdict": "pass",
        "location_reason": "Munich/Berlin in user country",
        "matched_facts": [], "gaps": [], "disqualifiers": [], "notes": "",
    }
    backend = CannedJSONBackend(payload)
    job = _job(
        title="Software Engineer - Frontend",
        company="Helsing",
        location_text="Munich - Berlin - London",
    )
    res = rubric_score(job, fb, _breakdown(0.7), _cfg(), backend=backend)
    assert res.ok
    assert res.location_verdict == "pass"
    assert res.disqualifiers == []


def test_rubric_location_review_no_disqualifier():
    fb = load_facts(FACTS)
    payload = {
        "score": 0.55,
        "location_verdict": "review",
        "location_reason": "Multi-location with some non-EU sites",
        "matched_facts": [], "gaps": [], "disqualifiers": [], "notes": "",
    }
    backend = CannedJSONBackend(payload)
    job = _job(title="x", location_text="5 Locations")
    res = rubric_score(job, fb, _breakdown(0.55), _cfg(), backend=backend)
    assert res.ok
    assert res.location_verdict == "review"
    assert res.disqualifiers == []


def test_rubric_location_reject_adds_disqualifier():
    fb = load_facts(FACTS)
    payload = {
        "score": 0.5,
        "location_verdict": "reject",
        "location_reason": "Singapore onsite, no remote, user in DE",
        "matched_facts": [], "gaps": [], "disqualifiers": [], "notes": "",
    }
    backend = CannedJSONBackend(payload)
    job = _job(title="x", location_text="Singapore (on-site, no remote)")
    res = rubric_score(job, fb, _breakdown(0.5), _cfg(), backend=backend)
    assert res.ok
    assert res.location_verdict == "reject"
    assert any(
        d.kind == "location_hard" and d.source == "rubric_llm"
        for d in res.disqualifiers
    ), res.disqualifiers


def test_rubric_credential_disqualifier_propagates():
    fb = load_facts(FACTS)
    payload = {
        "score": 0.6,
        "location_verdict": "pass",
        "location_reason": "ok",
        "matched_facts": [],
        "gaps": [],
        "disqualifiers": [
            {"kind": "credential_required",
             "detail": "JD requires a Master's in Mechanical Engineering."},
        ],
        "notes": "",
    }
    backend = CannedJSONBackend(payload)
    res = rubric_score(_job(), fb, _breakdown(0.6), _cfg(), backend=backend)
    assert res.ok
    kinds = {d.kind for d in res.disqualifiers}
    assert "credential_required" in kinds


def test_rubric_score_clamped_property():
    """Property: |final_score - embedding_score| ≤ 0.2 for any rubric."""
    fb = load_facts(FACTS)
    for emb in (0.0, 0.25, 0.5, 0.75, 1.0):
        for rub in (0.0, 0.3, 0.5, 0.8, 1.0):
            payload = {
                "score": rub,
                "location_verdict": "pass",
                "location_reason": "ok",
                "matched_facts": [], "gaps": [],
                "disqualifiers": [], "notes": "",
            }
            backend = CannedJSONBackend(payload)
            res = rubric_score(_job(), fb, _breakdown(emb), _cfg(),
                               backend=backend)
            assert res.ok
            assert (
                emb - 0.2 - 1e-9
                <= res.final_score
                <= emb + 0.2 + 1e-9
            ), f"emb={emb} rub={rub} got {res.final_score}"
            assert 0.0 <= res.final_score <= 1.0
