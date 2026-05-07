"""Config and facts loaders.

Both files are YAML. `config.yaml` has user/system settings; `facts.yaml` is the
*only* source of truth for any claim about the user that can appear in
generated documents. Both are gitignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ---------- config.yaml ---------- #


@dataclass
class UserCfg:
    name: str = ""
    email: str = ""
    city: str = ""
    country: str = ""
    eu_remote_allowed: bool = False
    onsite_radius_km: int = 25
    languages: list[str] = field(default_factory=list)
    work_authorization: str = ""
    student_status: str = ""
    max_hours_per_week: int | None = None
    available_start_date: str = ""


@dataclass
class BoardsCfg:
    """Lists of ATS slugs to scan on every `run-once`."""
    greenhouse: list[str] = field(default_factory=list)   # board slugs, e.g. ["deepl", "n26"]
    lever: list[str] = field(default_factory=list)        # company slugs, e.g. ["traderepublic"]
    ashby: list[str] = field(default_factory=list)        # org slugs, e.g. ["linear"]
    # Workday entries are dicts of {tenant, wd, site}. The wd-shard and site
    # cannot be derived from the tenant slug alone, so each entry is fully
    # qualified. Example:
    #   {"tenant": "zuehlke", "wd": 3, "site": "External"}
    workday: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TargetsCfg:
    role_titles: list[str] = field(default_factory=list)
    industries: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    excluded_keywords: list[str] = field(default_factory=list)
    minimum_match_score: int = 40
    boards: BoardsCfg = field(default_factory=BoardsCfg)


@dataclass
class ResumeCfg:
    latex_path: str = ""
    output_dir: str = "output/applications"


@dataclass
class DriveAPICfg:
    """Optional: use the Google Drive API instead of (or in addition to) the
    local Drive Desktop sync folder. Requires `[google]` extras and OAuth setup.
    """
    enabled: bool = False
    folder_id: str = ""        # The Drive folder to upload into (empty = root).


@dataclass
class DriveCfg:
    sync_folder: str = ""
    api: DriveAPICfg = field(default_factory=DriveAPICfg)


@dataclass
class SheetsCfg:
    """Optional: write tracker rows to a Google Sheet instead of (or in
    addition to) the local CSV. Requires `[google]` extras and OAuth setup.
    """
    enabled: bool = False
    spreadsheet_id: str = ""    # Found in the sheet URL: /spreadsheets/d/<ID>/edit
    sheet_name: str = "Applications"


@dataclass
class TrackingCfg:
    csv_path: str = ""
    sheets: SheetsCfg = field(default_factory=SheetsCfg)


@dataclass
class GoogleAuthCfg:
    """OAuth credentials path. Defaults are reasonable; override only if you
    keep your credentials elsewhere.
    """
    credentials_path: str = "credentials.json"   # downloaded from GCP console
    token_path: str = "data/google_token.json"   # cached after first run, gitignored


@dataclass
class BrowserCfg:
    profile_path: str = ".browser_profile"


@dataclass
class AutomationCfg:
    pause_before_submit: bool = True
    trusted_unattended_sites: list[str] = field(default_factory=list)


@dataclass
class ScheduleCfg:
    interval_minutes: int = 60
    max_jobs_per_run: int = 100


@dataclass
class AICfg:
    backend: str = "stub"
    # For the `claude_sdk` backend: close + reopen the per-system-prompt
    # session every N queries so the conversation doesn't outgrow the context
    # window. 20 is a good balance for our pipeline (each job uses 2 queries).
    reset_after_calls: int = 20


@dataclass
class EmbeddingsCfg:
    """Embedding backend (handoff #006).

    Used by the embedding scorer to convert facts and JD chunks into
    vectors. The default backend is a sidecar TEI container; `local` uses
    in-process sentence-transformers (dev only, behind the [scoring] extra).
    """

    enabled: bool = False
    backend: str = "tei"           # "tei" | "local" | "stub"
    base_url: str = "http://localhost:8080/v1/embeddings"
    model: str = "BAAI/bge-m3"
    dim: int = 1024
    batch_size: int = 32
    chunk_max_chars: int = 600
    chunk_min_chars: int = 30


@dataclass
class ScoringCfg:
    """Scoring engine selection (handoff #006).

    `engine="heuristic"` keeps the legacy `score_job` path. `engine="embedding"`
    routes through `filtering/embedding.py` which uses the configured
    embeddings backend.
    """

    engine: str = "heuristic"      # "heuristic" | "embedding"
    matched_threshold: float = 0.55
    gap_threshold: float = 0.40
    rubric_top_fraction: float = 0.30
    rubric_enabled: bool = False


@dataclass
class Config:
    user: UserCfg = field(default_factory=UserCfg)
    targets: TargetsCfg = field(default_factory=TargetsCfg)
    resume: ResumeCfg = field(default_factory=ResumeCfg)
    drive: DriveCfg = field(default_factory=DriveCfg)
    tracking: TrackingCfg = field(default_factory=TrackingCfg)
    browser: BrowserCfg = field(default_factory=BrowserCfg)
    automation: AutomationCfg = field(default_factory=AutomationCfg)
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    ai: AICfg = field(default_factory=AICfg)
    google: GoogleAuthCfg = field(default_factory=GoogleAuthCfg)
    embeddings: EmbeddingsCfg = field(default_factory=EmbeddingsCfg)
    scoring: ScoringCfg = field(default_factory=ScoringCfg)

    @property
    def expanded_drive_folder(self) -> Path:
        return Path(self.drive.sync_folder).expanduser() if self.drive.sync_folder else Path()

    @property
    def expanded_csv_path(self) -> Path:
        return Path(self.tracking.csv_path).expanduser() if self.tracking.csv_path else Path()

    @property
    def expanded_resume_path(self) -> Path:
        return Path(self.resume.latex_path).expanduser() if self.resume.latex_path else Path()

    @property
    def expanded_output_dir(self) -> Path:
        return Path(self.resume.output_dir).expanduser()


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key) or {}
    if not isinstance(val, dict):
        raise ValueError(f"config section '{key}' must be a mapping")
    return val


def load_config(path: str | Path) -> Config:
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    user = _section(raw, "user")
    targets_raw = _section(raw, "targets")
    boards_raw = targets_raw.pop("boards", None) or {}
    if not isinstance(boards_raw, dict):
        raise ValueError("targets.boards must be a mapping if present")
    resume = _section(raw, "resume")
    drive_raw = _section(raw, "drive")
    drive_api_raw = drive_raw.pop("api", None) or {}
    if not isinstance(drive_api_raw, dict):
        raise ValueError("drive.api must be a mapping if present")
    tracking_raw = _section(raw, "tracking")
    sheets_raw = tracking_raw.pop("sheets", None) or {}
    if not isinstance(sheets_raw, dict):
        raise ValueError("tracking.sheets must be a mapping if present")
    browser = _section(raw, "browser")
    automation = _section(raw, "automation")
    schedule = _section(raw, "schedule")
    ai = _section(raw, "ai")
    google_raw = _section(raw, "google") if "google" in raw else {}
    embeddings_raw = _section(raw, "embeddings") if "embeddings" in raw else {}
    scoring_raw = _section(raw, "scoring") if "scoring" in raw else {}
    return Config(
        user=UserCfg(**user),
        targets=TargetsCfg(boards=BoardsCfg(**boards_raw), **targets_raw),
        resume=ResumeCfg(**resume),
        drive=DriveCfg(api=DriveAPICfg(**drive_api_raw), **drive_raw),
        tracking=TrackingCfg(sheets=SheetsCfg(**sheets_raw), **tracking_raw),
        browser=BrowserCfg(**browser),
        automation=AutomationCfg(**automation),
        schedule=ScheduleCfg(**schedule),
        ai=AICfg(**ai),
        google=GoogleAuthCfg(**google_raw),
        embeddings=EmbeddingsCfg(**embeddings_raw),
        scoring=ScoringCfg(**scoring_raw),
    )


# ---------- facts.yaml ---------- #


@dataclass
class Fact:
    id: str
    type: str
    claim: str
    evidence: str = ""
    allowed_strengthening: list[str] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)


@dataclass
class FactBook:
    identity: dict[str, Any] = field(default_factory=dict)
    education: list[dict[str, Any]] = field(default_factory=list)
    experience: list[dict[str, Any]] = field(default_factory=list)
    projects: list[dict[str, Any]] = field(default_factory=list)
    skills: dict[str, list[str]] = field(default_factory=lambda: {"honest": [], "learning": []})
    languages: list[dict[str, Any]] = field(default_factory=list)
    visa: dict[str, Any] = field(default_factory=dict)
    facts: list[Fact] = field(default_factory=list)
    prohibited_claims_global: list[str] = field(default_factory=list)

    def fact_by_id(self, fid: str) -> Fact | None:
        return next((f for f in self.facts if f.id == fid), None)

    @property
    def honest_skills_lower(self) -> set[str]:
        return {s.lower() for s in self.skills.get("honest", [])}

    def all_known_substrings(self) -> list[str]:
        """All substrings the model is allowed to use as 'real' content.

        Includes honest skills, project bullets, employer names, languages,
        and explicit fact claims/strengthenings. Used by the unsupported-claim
        detector as a first pass before AI-level checks.
        """
        out: list[str] = []
        out.extend(self.skills.get("honest", []))
        out.extend(p.get("bullet", "") for p in self.projects)
        out.extend(p.get("name", "") for p in self.projects)
        out.extend(e.get("company", "") for e in self.experience)
        out.extend(e.get("title", "") for e in self.experience)
        out.extend(edu.get("institution", "") for edu in self.education)
        out.extend(edu.get("degree", "") for edu in self.education)
        for f in self.facts:
            out.append(f.claim)
            out.extend(f.allowed_strengthening)
        return [s for s in out if s]


def load_facts(path: str | Path) -> FactBook:
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"facts not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError("facts root must be a mapping")
    facts_raw = raw.get("facts") or []
    facts: list[Fact] = []
    for entry in facts_raw:
        if not isinstance(entry, dict):
            raise ValueError("each fact must be a mapping")
        if "id" not in entry or "type" not in entry or "claim" not in entry:
            raise ValueError(f"fact missing required keys (id/type/claim): {entry}")
        facts.append(
            Fact(
                id=entry["id"],
                type=entry["type"],
                claim=entry["claim"],
                evidence=entry.get("evidence", ""),
                allowed_strengthening=list(entry.get("allowed_strengthening") or []),
                forbidden=list(entry.get("forbidden") or []),
            )
        )
    fb = FactBook(
        identity=raw.get("identity") or {},
        education=list(raw.get("education") or []),
        experience=list(raw.get("experience") or []),
        projects=list(raw.get("projects") or []),
        skills=raw.get("skills") or {"honest": [], "learning": []},
        languages=list(raw.get("languages") or []),
        visa=raw.get("visa") or {},
        facts=facts,
        prohibited_claims_global=list(raw.get("prohibited_claims_global") or []),
    )
    seen: set[str] = set()
    for f in fb.facts:
        if f.id in seen:
            raise ValueError(f"duplicate fact id: {f.id}")
        seen.add(f.id)
    return fb
