"""Dataclasses shared across the job-agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal


RemotePolicy = Literal["onsite", "hybrid", "remote", "unknown"]
LocationStatus = Literal["pass", "review", "reject", "unknown"]
VisaStatus = Literal["pass", "review", "reject", "unknown"]
DecisionStatus = Literal[
    "new",
    "matched",
    "needs_review",
    "documents_generated",
    "exported",
    "autofill_started",
    "submitted",
    "rejected_by_filter",
    "rejected_by_disqualifier",
    "skipped_by_user",
    "failed",
]
DisqualifierKind = Literal[
    "visa",
    "language",
    "location_hard",
    "excluded_keyword",
    "experience_min",
    "credential_required",
    "other",
]


@dataclass
class Disqualifier:
    """A typed reason a job is hard-vetoed before scoring."""

    kind: DisqualifierKind
    detail: str
    source: str


@dataclass
class Job:
    """A normalized job posting."""

    source: str
    source_job_id: str
    title: str
    company: str
    location_text: str = ""
    remote_policy: RemotePolicy = "unknown"
    country: str = ""
    city: str = ""
    url: str = ""
    description_text: str = ""
    requirements_text: str = ""
    posted_at: str = ""
    collected_at: str = field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds"))
    match_score: float = 0.0
    score_explanation: str = ""
    visa_status: VisaStatus = "unknown"
    location_status: LocationStatus = "unknown"
    decision_status: DecisionStatus = "new"
    dedupe_key: str = ""
    id: int | None = None
    disqualifiers: list[Disqualifier] = field(default_factory=list)


@dataclass
class Application:
    """An attempt to apply to a Job."""

    job_id: int
    status: DecisionStatus = "new"
    resume_pdf_path: str = ""
    cover_letter_pdf_path: str = ""
    drive_folder_path: str = ""
    application_url: str = ""
    submitted_at: str = ""
    last_touched_at: str = field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds"))
    notes: str = ""
    id: int | None = None
