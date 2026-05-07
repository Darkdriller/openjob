"""CSV tracker (Drive-synced).

We maintain a single `applications.csv` at the configured `tracking.csv_path`.
Rows are keyed by `job_id`; we upsert (append-or-update) and never duplicate.

This file is intentionally human-readable so the user can open it in Sheets
(Google Drive Desktop will sync it) without us touching the Sheets API.
"""

from __future__ import annotations

import csv
import os
import tempfile
from datetime import datetime
from pathlib import Path

from ..models import Application, Job


CSV_COLUMNS = [
    "job_id",         # internal — used for upsert
    "date_found",     # when we first saw the posting
    "posted_at",      # opening date as published by the employer
    "company",
    "title",          # "Job"
    "location",
    "remote_policy",
    "url",            # link to apply
    "drive_link",     # shareable link to the per-job Drive folder
    "applied",        # checkbox: TRUE/FALSE
    "outcome",        # dropdown: pending/interview/offer/rejected/ghosted
    "match_score",
    "visa_status",
    "resume_path",    # local path
    "cover_letter_path",
    "drive_folder",   # local sync folder path
    "source",
    "notes",
]


def _now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")


def _read_existing(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        return CSV_COLUMNS[:], []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        existing_fields = list(reader.fieldnames or CSV_COLUMNS)
        rows = [dict(r) for r in reader]
    fields = existing_fields[:]
    for col in CSV_COLUMNS:
        if col not in fields:
            fields.append(col)
    return fields, rows


def _atomic_write(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", delete=False, dir=path.parent, prefix=".applications.", suffix=".csv",
        encoding="utf-8", newline="",
    ) as tmp:
        tmp_path = Path(tmp.name)
        writer = csv.DictWriter(tmp, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp_path, path)


def upsert_csv_row(
    csv_path: Path | str, *, job: Job, app: Application,
    drive_folder: Path | str = "", drive_link: str = "",
    notes: str = "",
) -> None:
    csv_path = Path(csv_path).expanduser()
    if str(csv_path) in ("", "."):
        raise ValueError("tracking.csv_path is not configured")
    fields, rows = _read_existing(csv_path)
    by_id = {r.get("job_id"): r for r in rows if r.get("job_id")}
    key = str(job.id) if job.id is not None else ""
    existing = by_id.get(key)
    new_row = {
        "job_id": key,
        "date_found": (existing or {}).get("date_found") or _now(),
        "posted_at": job.posted_at or (existing or {}).get("posted_at", ""),
        "company": job.company,
        "title": job.title,
        "location": job.location_text,
        "remote_policy": job.remote_policy,
        "url": job.url,
        "drive_link": drive_link or (existing or {}).get("drive_link", ""),
        # Preserve user-managed columns on update.
        "applied": (existing or {}).get("applied", "FALSE"),
        "outcome": (existing or {}).get("outcome", "pending"),
        "match_score": str(job.match_score),
        "visa_status": job.visa_status,
        "resume_path": app.resume_pdf_path or "",
        "cover_letter_path": app.cover_letter_pdf_path or "",
        "drive_folder": str(drive_folder) if drive_folder else app.drive_folder_path,
        "source": job.source,
        "notes": notes or (existing or {}).get("notes", ""),
    }
    if existing is None:
        rows.append(new_row)
    else:
        existing.update(new_row)
    _atomic_write(csv_path, fields, rows)


def mark_submitted_in_csv(csv_path: Path | str, *, job_id: int, ts: str) -> None:
    csv_path = Path(csv_path).expanduser()
    if not csv_path.exists():
        return
    fields, rows = _read_existing(csv_path)
    key = str(job_id)
    for r in rows:
        if r.get("job_id") == key:
            r["applied"] = "TRUE"
            r["outcome"] = r.get("outcome") or "pending"
            r["notes"] = (r.get("notes") or "") + f" [submitted {ts}]"
            break
    _atomic_write(csv_path, fields, rows)
