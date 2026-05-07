"""Drive sync-folder exporter.

We do not call the Google Drive API. The user has Google Drive Desktop
installed and a sync folder mounted as a normal directory. We write into it.
This keeps the system zero-cost and credential-free.

Layout:
  <drive.sync_folder>/
    openjob/
      <YYYY-MM-DD>/                 # one folder per day the agent ran
        <Company>__<RoleSlug>/      # one folder per job applied
          resume.pdf
          cover_letter.pdf
          job_description.txt
          resume.tex                (optional: source kept for re-runs)
          cover_letter.tex          (optional)
          application.json          (metadata snapshot)
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..config import Config
from ..db import log_audit, upsert_application
from ..models import Application, Job


_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")


def _slug(s: str, *, max_len: int = 60) -> str:
    s = _SLUG_RE.sub("-", (s or "").strip()).strip("-")
    return s[:max_len] or "untitled"


def _job_disambiguator(job: Job) -> str:
    """Short suffix to disambiguate jobs that share Company+Title.

    Format: '<City>-<JobId>' if a city is parseable, else '<JobId>'. Two N26
    'Data Engineer - Platform Engineering' postings (Berlin vs Barcelona) get
    different folders.
    """
    city = ""
    if job.location_text:
        first = job.location_text.split(",")[0].strip()
        if first:
            city = _slug(first, max_len=20)
    if job.id is not None:
        return f"{city}-{job.id}" if city else str(job.id)
    return city or "untitled"


PARENT_FOLDER = "openjob"


def application_folder(drive_root: Path, *, job: Job, when: datetime | None = None) -> Path:
    """`openjob/<YYYY-MM-DD>/<Company>__<RoleSlug>__<City-JobId>/`.

    The trailing disambiguator prevents two postings with identical
    Company + Title (e.g. one role listed in Berlin and Barcelona) from
    colliding into the same folder.
    """
    when = when or datetime.utcnow()
    return (
        drive_root
        / PARENT_FOLDER
        / when.strftime("%Y-%m-%d")
        / f"{_slug(job.company)}__{_slug(job.title)}__{_job_disambiguator(job)}"
    )


@dataclass
class ExportResult:
    ok: bool
    drive_folder: Path
    files_written: list[str]
    error: str = ""


def export_application(
    conn: sqlite3.Connection, *, cfg: Config, job: Job, app: Application,
    include_sources: bool = True,
) -> ExportResult:
    drive_root = cfg.expanded_drive_folder
    if not drive_root or str(drive_root) in ("", "."):
        raise ValueError("drive.sync_folder is not configured")
    if not drive_root.exists():
        raise FileNotFoundError(
            f"drive sync folder not found: {drive_root} — install Google Drive Desktop and create the folder"
        )
    folder = application_folder(drive_root, job=job)
    folder.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # Copy resume PDF.
    if app.resume_pdf_path:
        src = Path(app.resume_pdf_path)
        if src.exists():
            dst = folder / "resume.pdf"
            shutil.copy2(src, dst)
            written.append(str(dst))
            if include_sources:
                tex_src = src.with_suffix(".tex")
                if tex_src.exists():
                    shutil.copy2(tex_src, folder / "resume.tex")
                    written.append(str(folder / "resume.tex"))

    # Copy cover letter (path may be .docx or legacy .pdf).
    if app.cover_letter_pdf_path:
        src = Path(app.cover_letter_pdf_path)
        if src.exists():
            dst = folder / src.name              # preserve .docx vs .pdf extension
            shutil.copy2(src, dst)
            written.append(str(dst))

    # JD snapshot.
    jd_path = folder / "job_description.txt"
    jd_path.write_text(
        f"# {job.company} — {job.title}\nURL: {job.url}\nLocation: {job.location_text}\n"
        f"Remote: {job.remote_policy}\n\n{job.description_text}\n",
        encoding="utf-8",
    )
    written.append(str(jd_path))

    # Application metadata.
    meta = {
        "job_id": job.id,
        "company": job.company,
        "title": job.title,
        "url": job.url,
        "location_text": job.location_text,
        "remote_policy": job.remote_policy,
        "match_score": job.match_score,
        "score_explanation": job.score_explanation,
        "visa_status": job.visa_status,
        "location_status": job.location_status,
        "exported_at": datetime.utcnow().isoformat(timespec="seconds"),
    }
    (folder / "application.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    written.append(str(folder / "application.json"))

    app.drive_folder_path = str(folder)
    app.status = "exported"
    upsert_application(conn, app)
    log_audit(conn, actor="exporter.drive", action="export", job_id=job.id, detail=str(folder))
    return ExportResult(ok=True, drive_folder=folder, files_written=written)
