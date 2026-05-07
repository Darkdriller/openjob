"""Visa / student eligibility filtering.

Goal: classify a job as `pass`, `review`, `reject`, or `unknown` based on
explicit work-authorization language in the job description and the user's
visa facts.

We are conservative: ambiguous wording defaults to `review`. We never
auto-answer sponsorship/citizenship/clearance questions on a form — that's
enforced by the autofill safety rules separately.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import Config, FactBook
from ..models import Job


_REJECT_PHRASES = [
    "us citizen only", "us citizens only", "u.s. citizens only",
    "must be a us citizen", "us citizenship required",
    "active security clearance", "secret clearance", "top secret clearance",
    "ts/sci", "ssbi", "polygraph required",
    "must be authorized to work in the united states without sponsorship",
    "no sponsorship available", "we are unable to sponsor", "cannot sponsor",
    "must already have right to work in the united kingdom",
    "must already have eu work authorization",
]

_REVIEW_PHRASES = [
    "sponsorship", "visa support", "visa sponsorship", "right to work",
    "work authorization", "h1b", "tn visa", "blue card",
    "full-time only", "full time only",
    "eligibility to work", "work permit",
]

_FRIENDLY_PHRASES = [
    "working student", "werkstudent", "intern", "internship",
    "praktikum", "thesis", "master thesis", "masterarbeit",
    "graduate program", "graduate scheme", "trainee", "apprentice",
    "part-time", "part time",
]


@dataclass
class VisaVerdict:
    status: str       # pass | review | reject | unknown
    reason: str
    matched_phrases: list[str]


def classify_visa(job: Job, cfg: Config, fb: FactBook) -> str:
    return classify_visa_verdict(job, cfg, fb).status


def classify_visa_verdict(job: Job, cfg: Config, fb: FactBook) -> VisaVerdict:
    text = f"{job.title}\n{job.description_text or ''}\n{job.requirements_text or ''}".lower()

    # Hard rejects first.
    matches: list[str] = []
    for phrase in _REJECT_PHRASES:
        if phrase in text:
            matches.append(phrase)
    if matches:
        return VisaVerdict("reject", "explicit blocking language", matches)

    # User excluded keywords from config.
    excluded = [k.lower() for k in (cfg.targets.excluded_keywords or [])]
    matched_excl = [k for k in excluded if k and k in text]
    if matched_excl:
        return VisaVerdict("reject", "matches user-configured excluded keyword", matched_excl)

    # Student-friendly phrases push to pass *if* user is a student.
    is_student = (cfg.user.student_status or "").lower().startswith(("master", "bachelor", "phd", "student"))
    friendly = [p for p in _FRIENDLY_PHRASES if p in text]
    if friendly and is_student:
        # Still review if we also see "full-time only" alongside.
        if "full-time only" in text or "full time only" in text:
            return VisaVerdict("review", "student-friendly but also says full-time only", friendly + ["full-time only"])
        return VisaVerdict("pass", "student-friendly role for current student", friendly)

    # Sponsorship / right-to-work language without a hard block -> review.
    review = [p for p in _REVIEW_PHRASES if p in text]
    if review:
        return VisaVerdict("review", "mentions sponsorship/right-to-work", review)

    # No mention. If user is a student in their own country, default to review;
    # otherwise pass. This is conservative on purpose.
    if is_student:
        return VisaVerdict("review", "no visa language; student status warrants manual check", [])
    return VisaVerdict("pass", "no blocking visa language", [])
