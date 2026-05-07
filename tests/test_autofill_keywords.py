"""M11: autofill safety — keyword-pause logic (no Playwright required)."""

from __future__ import annotations

from job_agent.autofill.runner import PAUSE_KEYWORDS, _has_pause_keyword


def test_visa_question_triggers_pause():
    assert _has_pause_keyword("Will you require sponsorship now or in the future?") == "sponsor"
    assert _has_pause_keyword("Are you a US citizen?") == "citizen"
    assert _has_pause_keyword("Do you have the right to work in the EU?") == "right to work"


def test_demographic_questions_trigger_pause():
    assert _has_pause_keyword("Race / Ethnicity") == "race"
    assert _has_pause_keyword("Veteran status") == "veteran"
    assert _has_pause_keyword("Disability disclosure") == "disability"


def test_salary_question_triggers_pause():
    assert _has_pause_keyword("Expected salary range") == "salary"
    assert _has_pause_keyword("Compensation expectations") == "compensation"


def test_innocuous_label_does_not_pause():
    assert _has_pause_keyword("First name") is None
    assert _has_pause_keyword("Email address") is None


def test_pause_keywords_cover_every_required_category():
    # Sanity: ensure each safety-rule category is represented.
    must_haves = ["sponsor", "visa", "citizen", "salary", "race",
                  "ethnicity", "veteran", "disability", "clearance",
                  "felony", "relocate", "references"]
    for k in must_haves:
        assert k in PAUSE_KEYWORDS, f"missing pause keyword: {k}"
