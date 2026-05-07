"""M5 + M6: visa, ranking tests.

Location tests moved to `tests/filtering/test_disqualifiers.py` after the
old radius-based `classify_location` was retired in favour of the
`country_gate` + rubric-LLM split (handoff #005).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from job_agent.config import load_config, load_facts
from job_agent.filtering.ranking import score_job
from job_agent.filtering.visa import classify_visa_verdict
from job_agent.models import Job


REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def cfg():
    return load_config(REPO / "tests" / "fixtures" / "test_config.yaml")


@pytest.fixture
def fb():
    return load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")


def _job(**kw) -> Job:
    base = dict(source="t", source_job_id="x", title="", company="", dedupe_key="t::x")
    base.update(kw)
    return Job(**base)


# ---------- visa ---------- #

def test_visa_us_citizen_only_rejected(cfg, fb):
    j = _job(title="x", description_text="Must be a US citizen.")
    v = classify_visa_verdict(j, cfg, fb)
    assert v.status == "reject"


def test_visa_no_sponsorship_rejected(cfg, fb):
    j = _job(title="x", description_text="No sponsorship available for this role.")
    v = classify_visa_verdict(j, cfg, fb)
    assert v.status == "reject"


def test_visa_working_student_passes(cfg, fb):
    j = _job(title="Working Student Software Engineer", description_text="Working student, 20h/week.")
    v = classify_visa_verdict(j, cfg, fb)
    assert v.status == "pass"


def test_visa_sponsorship_mentioned_reviews(cfg, fb):
    j = _job(title="x", description_text="We may offer visa sponsorship for the right candidate.")
    v = classify_visa_verdict(j, cfg, fb)
    assert v.status == "review"


# ---------- ranking ---------- #

def test_ranking_high_for_relevant_role(cfg, fb):
    j = _job(
        title="Working Student Data Engineer",
        description_text="We use Python, SQL, AWS, Jenkins, Docker. German is a plus.",
    )
    score, why = score_job(j, cfg, fb)
    assert score >= 60, f"{score}: {why}"
    assert "skills_match" in why


def test_ranking_low_for_unrelated(cfg, fb):
    j = _job(title="Senior C++ Game Developer", description_text="Unreal Engine, console gameplay.")
    score, why = score_job(j, cfg, fb)
    assert score <= 40, f"{score}: {why}"


def test_ranking_excluded_keyword_penalty(cfg, fb):
    j = _job(
        title="Working Student",
        description_text="Python, SQL. US citizen only.",
    )
    score_with, why_with = score_job(j, cfg, fb)
    j_clean = _job(title="Working Student", description_text="Python, SQL.")
    score_clean, _ = score_job(j_clean, cfg, fb)
    assert score_with < score_clean, why_with
