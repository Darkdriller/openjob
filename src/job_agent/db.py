"""SQLite storage layer.

The DB is single-file and lives under `data/job_agent.sqlite` by default.
It is the canonical local store; the CSV tracker is a derived artifact for the
user's Drive folder.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from .models import Application, Job


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    source_job_id TEXT NOT NULL,
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    location_text TEXT,
    remote_policy TEXT,
    country TEXT,
    city TEXT,
    url TEXT,
    description_text TEXT,
    requirements_text TEXT,
    posted_at TEXT,
    collected_at TEXT,
    match_score REAL DEFAULT 0,
    score_explanation TEXT,
    visa_status TEXT DEFAULT 'unknown',
    location_status TEXT DEFAULT 'unknown',
    decision_status TEXT DEFAULT 'new',
    dedupe_key TEXT NOT NULL UNIQUE
);

CREATE INDEX IF NOT EXISTS idx_jobs_decision ON jobs (decision_status);
CREATE INDEX IF NOT EXISTS idx_jobs_score ON jobs (match_score);

CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL UNIQUE REFERENCES jobs(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'new',
    resume_pdf_path TEXT,
    cover_letter_pdf_path TEXT,
    drive_folder_path TEXT,
    application_url TEXT,
    submitted_at TEXT,
    last_touched_at TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,            -- 'resume_tex' | 'resume_pdf' | 'cover_tex' | 'cover_pdf' | 'jd_snapshot'
    path TEXT NOT NULL,
    sha256 TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    last_run_at TEXT,
    last_status TEXT,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS form_field_mappings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ats TEXT NOT NULL,             -- 'greenhouse' | 'lever' | 'ashby' | ...
    field_signature TEXT NOT NULL, -- e.g. label text or selector
    canonical_field TEXT NOT NULL, -- 'name' | 'email' | 'phone' | ...
    UNIQUE(ats, field_signature)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,           -- 'collector' | 'tailor' | 'autofill' | 'cli' | ...
    job_id INTEGER,
    action TEXT NOT NULL,
    detail TEXT
);
"""


def default_db_path() -> Path:
    return Path("data/job_agent.sqlite")


@contextmanager
def connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    p = path or default_db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)


def _job_from_row(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        source=row["source"],
        source_job_id=row["source_job_id"],
        title=row["title"],
        company=row["company"],
        location_text=row["location_text"] or "",
        remote_policy=row["remote_policy"] or "unknown",
        country=row["country"] or "",
        city=row["city"] or "",
        url=row["url"] or "",
        description_text=row["description_text"] or "",
        requirements_text=row["requirements_text"] or "",
        posted_at=row["posted_at"] or "",
        collected_at=row["collected_at"] or "",
        match_score=row["match_score"] or 0,
        score_explanation=row["score_explanation"] or "",
        visa_status=row["visa_status"] or "unknown",
        location_status=row["location_status"] or "unknown",
        decision_status=row["decision_status"] or "new",
        dedupe_key=row["dedupe_key"],
    )


def upsert_job(conn: sqlite3.Connection, job: Job) -> int:
    """Insert or update a job by dedupe_key. Returns job id."""
    cur = conn.execute(
        """
        INSERT INTO jobs (source, source_job_id, title, company, location_text,
            remote_policy, country, city, url, description_text, requirements_text,
            posted_at, collected_at, match_score, score_explanation,
            visa_status, location_status, decision_status, dedupe_key)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(dedupe_key) DO UPDATE SET
            title=excluded.title,
            company=excluded.company,
            location_text=excluded.location_text,
            remote_policy=excluded.remote_policy,
            country=excluded.country,
            city=excluded.city,
            url=excluded.url,
            description_text=excluded.description_text,
            requirements_text=excluded.requirements_text,
            posted_at=excluded.posted_at
        """,
        (
            job.source, job.source_job_id, job.title, job.company, job.location_text,
            job.remote_policy, job.country, job.city, job.url, job.description_text,
            job.requirements_text, job.posted_at, job.collected_at, job.match_score,
            job.score_explanation, job.visa_status, job.location_status,
            job.decision_status, job.dedupe_key,
        ),
    )
    if cur.lastrowid:
        return cur.lastrowid
    row = conn.execute("SELECT id FROM jobs WHERE dedupe_key = ?", (job.dedupe_key,)).fetchone()
    return row["id"]


def get_job(conn: sqlite3.Connection, job_id: int) -> Job | None:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _job_from_row(row) if row else None


def list_jobs(
    conn: sqlite3.Connection,
    *,
    decision_status: str | None = None,
    min_score: float | None = None,
    limit: int = 100,
) -> list[Job]:
    sql = "SELECT * FROM jobs WHERE 1=1"
    params: list = []
    if decision_status:
        sql += " AND decision_status = ?"
        params.append(decision_status)
    if min_score is not None:
        sql += " AND match_score >= ?"
        params.append(min_score)
    sql += " ORDER BY match_score DESC, collected_at DESC LIMIT ?"
    params.append(limit)
    return [_job_from_row(r) for r in conn.execute(sql, params).fetchall()]


def update_job_filter_results(
    conn: sqlite3.Connection,
    job_id: int,
    *,
    location_status: str | None = None,
    visa_status: str | None = None,
    match_score: float | None = None,
    score_explanation: str | None = None,
    decision_status: str | None = None,
) -> None:
    fields, vals = [], []
    for k, v in {
        "location_status": location_status,
        "visa_status": visa_status,
        "match_score": match_score,
        "score_explanation": score_explanation,
        "decision_status": decision_status,
    }.items():
        if v is not None:
            fields.append(f"{k} = ?")
            vals.append(v)
    if not fields:
        return
    vals.append(job_id)
    conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?", vals)


def upsert_application(conn: sqlite3.Connection, app: Application) -> int:
    cur = conn.execute(
        """
        INSERT INTO applications (job_id, status, resume_pdf_path, cover_letter_pdf_path,
            drive_folder_path, application_url, submitted_at, last_touched_at, notes)
        VALUES (?,?,?,?,?,?,?,?,?)
        ON CONFLICT(job_id) DO UPDATE SET
            status=excluded.status,
            resume_pdf_path=COALESCE(excluded.resume_pdf_path, applications.resume_pdf_path),
            cover_letter_pdf_path=COALESCE(excluded.cover_letter_pdf_path, applications.cover_letter_pdf_path),
            drive_folder_path=COALESCE(excluded.drive_folder_path, applications.drive_folder_path),
            application_url=COALESCE(excluded.application_url, applications.application_url),
            submitted_at=COALESCE(excluded.submitted_at, applications.submitted_at),
            last_touched_at=excluded.last_touched_at,
            notes=COALESCE(excluded.notes, applications.notes)
        """,
        (
            app.job_id, app.status, app.resume_pdf_path or None,
            app.cover_letter_pdf_path or None, app.drive_folder_path or None,
            app.application_url or None, app.submitted_at or None,
            app.last_touched_at, app.notes or None,
        ),
    )
    if cur.lastrowid:
        return cur.lastrowid
    row = conn.execute(
        "SELECT id FROM applications WHERE job_id = ?", (app.job_id,)
    ).fetchone()
    return row["id"]


def get_application_for_job(conn: sqlite3.Connection, job_id: int) -> Application | None:
    row = conn.execute(
        "SELECT * FROM applications WHERE job_id = ?", (job_id,)
    ).fetchone()
    if not row:
        return None
    return Application(
        id=row["id"],
        job_id=row["job_id"],
        status=row["status"],
        resume_pdf_path=row["resume_pdf_path"] or "",
        cover_letter_pdf_path=row["cover_letter_pdf_path"] or "",
        drive_folder_path=row["drive_folder_path"] or "",
        application_url=row["application_url"] or "",
        submitted_at=row["submitted_at"] or "",
        last_touched_at=row["last_touched_at"] or "",
        notes=row["notes"] or "",
    )


def log_audit(
    conn: sqlite3.Connection,
    *,
    actor: str,
    action: str,
    job_id: int | None = None,
    detail: str = "",
) -> None:
    conn.execute(
        "INSERT INTO audit_log (ts, actor, job_id, action, detail) VALUES (?,?,?,?,?)",
        (datetime.utcnow().isoformat(timespec="seconds"), actor, job_id, action, detail),
    )
