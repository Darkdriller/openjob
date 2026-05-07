"""Disqualifier engine — fixture cases per handoff #005.

Each test asserts that `disqualify(...)` returns either an empty list (a
clean job that should reach scoring) or exactly the expected `kind` for the
hard-gate scenarios from the handoff.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from job_agent.config import load_config, load_facts
from job_agent.filtering.disqualifiers import (
    country_gate, disqualify, language_gate,
)
from job_agent.filtering.location import detect_all_country_isos
from job_agent.models import Job


REPO = Path(__file__).resolve().parents[2]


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


# ---------- visa gate ---------- #


def test_visa_us_citizen_only_disqualifies(cfg, fb):
    j = _job(title="Engineer", description_text="Must be a US citizen.")
    out = disqualify(j, cfg, fb)
    kinds = {d.kind for d in out}
    assert "visa" in kinds, out


def test_visa_clean_does_not_disqualify(cfg, fb):
    j = _job(
        title="Working Student SWE",
        location_text="Erlangen, Germany",
        description_text="We use Python, SQL.",
    )
    out = disqualify(j, cfg, fb)
    assert out == [], out


# ---------- language gate ---------- #


def test_language_fluent_german_required_disqualifies_a1_user(cfg, fb):
    j = _job(
        title="Backend Engineer",
        location_text="Berlin, Germany",
        description_text="Fluent German required for daily standups.",
    )
    out = language_gate(j, cfg, fb)
    assert any(d.kind == "language" for d in out), out


def test_language_german_is_a_plus_does_not_disqualify(cfg, fb):
    j = _job(
        title="Backend Engineer",
        location_text="Berlin, Germany",
        description_text="German is a plus but not required.",
    )
    out = language_gate(j, cfg, fb)
    assert out == [], out


def test_language_excellent_english_user_at_c1_passes(cfg, fb):
    # User has en C1 in test_facts.yaml. "fluent English" requires C1 — match.
    j = _job(
        title="Engineer",
        location_text="Berlin, Germany",
        description_text="Fluent English required.",
    )
    out = language_gate(j, cfg, fb)
    assert out == [], out


def test_language_advanced_german_disqualifies_a1_user(cfg, fb):
    j = _job(
        title="Engineer",
        description_text="Advanced German required for client communication.",
    )
    out = language_gate(j, cfg, fb)
    assert any(d.kind == "language" and "German" in d.detail for d in out), out


def test_language_c1_inverted_form_disqualifies(cfg, fb):
    j = _job(
        title="Engineer",
        description_text="German at C1 level is required.",
    )
    out = language_gate(j, cfg, fb)
    assert any(d.kind == "language" for d in out), out


# ---------- country gate ---------- #


def test_country_gate_multi_city_eu_plus_non_eu_passes_for_eu_user(cfg):
    """Spike #2040 golden case: Munich/Berlin/London for an Erlangen user.

    Two of the three cities resolve to DE (the user's country). The gate
    should NOT fire — the rubric LLM (#007) decides whether London is in
    scope.
    """
    j = _job(
        title="Software Engineer",
        location_text="Munich - Berlin - London",
        remote_policy="onsite",
    )
    assert country_gate(j, cfg) is None


def test_country_gate_within_country_onsite_passes(cfg):
    # Munich onsite for Erlangen user — same country → no hard gate. Distance
    # is the rubric's job, not the gate's.
    j = _job(
        title="x",
        location_text="Munich, Germany",
        remote_policy="onsite",
    )
    assert country_gate(j, cfg) is None


def test_country_gate_single_non_eu_onsite_disqualifies(cfg):
    # User config has eu_remote_allowed=true. London-only is non-EU and the
    # user is onsite-bound elsewhere → disqualifier.
    j = _job(
        title="x",
        location_text="London, United Kingdom",
        remote_policy="onsite",
    )
    out = country_gate(j, cfg)
    assert out is not None
    assert out.kind == "location_hard"


def test_country_gate_remote_bangalore_disqualifies(cfg):
    j = _job(
        title="x",
        location_text="Remote, Bangalore",
        remote_policy="remote",
    )
    out = country_gate(j, cfg)
    assert out is not None
    assert out.kind == "location_hard"


def test_country_gate_remote_us_plus_eu_passes(cfg):
    j = _job(
        title="x",
        location_text="Remote, US; Remote, EU",
        remote_policy="remote",
    )
    # The "EU" hint in location_text should keep the gate from firing.
    assert country_gate(j, cfg) is None


def test_country_gate_workday_5_locations_passes(cfg):
    """Opaque Workday string with no parseable countries → soft-pass to rubric."""
    j = _job(title="x", location_text="5 Locations")
    assert country_gate(j, cfg) is None


def test_country_gate_blank_location_passes(cfg):
    j = _job(title="x", location_text="")
    assert country_gate(j, cfg) is None


def test_country_gate_remote_eu_phrase_passes(cfg):
    j = _job(
        title="x",
        location_text="Remote — Europe",
        description_text="We hire across the EU.",
        remote_policy="remote",
    )
    assert country_gate(j, cfg) is None


# ---------- excluded keywords ---------- #


def test_excluded_keyword_disqualifies(cfg, fb):
    j = _job(
        title="Engineer",
        location_text="Berlin, Germany",
        description_text="Looking for someone with 10+ years of experience.",
    )
    out = disqualify(j, cfg, fb)
    kinds = {d.kind for d in out}
    assert "excluded_keyword" in kinds, out


# ---------- aggregate behaviour ---------- #


def test_clean_job_returns_empty_list(cfg, fb):
    j = _job(
        title="Working Student Software Engineer",
        location_text="Erlangen, Germany",
        description_text="We use Python and SQL. German is a plus.",
        remote_policy="onsite",
    )
    out = disqualify(j, cfg, fb)
    assert out == [], out


def test_disqualify_runs_all_gates(cfg, fb):
    """A job that hits multiple gates surfaces multiple disqualifiers."""
    j = _job(
        title="Engineer",
        location_text="Bangalore, India",
        remote_policy="onsite",
        description_text="Must be a US citizen. Fluent German required.",
    )
    out = disqualify(j, cfg, fb)
    kinds = {d.kind for d in out}
    # Visa (US-citizen) and language (German fluency vs A1 user) at minimum.
    assert "visa" in kinds, out
    assert "language" in kinds, out


# ---------- helper smoke tests ---------- #


def test_detect_all_country_isos_multi_city():
    out = detect_all_country_isos("Munich - Berlin - London")
    assert "DE" in out and "UK" in out


def test_detect_all_country_isos_blank():
    assert detect_all_country_isos("") == set()


def test_detect_all_country_isos_workday_opaque():
    assert detect_all_country_isos("5 Locations") == set()
