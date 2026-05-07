"""Google Drive API exporter (alternative to the local sync folder).

Uploads the per-application bundle (resume.pdf, cover_letter.pdf, JD snapshot,
application.json) into a Drive folder structure mirroring the sync-folder
layout:

    <ROOT>/openjob/<YYYY-MM-DD>/<Company>__<RoleSlug>/

The role folder's `webViewLink` is returned so callers can put a clickable
link into the Sheet for one-click access.

Drive API quotas are generous for personal use (free tier), so this remains
"zero-cost" in practice.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..exporters.drive import _job_disambiguator, _slug
from ..models import Application, Job


_FOLDER_MIME = "application/vnd.google-apps.folder"
PARENT_FOLDER = "openjob"


def _find_or_create_folder(drive, name: str, parent_id: str | None) -> str:
    """Return the Drive ID of the named folder under parent (creating if absent)."""
    parent_clause = f"and '{parent_id}' in parents " if parent_id else ""
    safe_name = name.replace("'", r"\'")
    q = (
        f"name = '{safe_name}' and mimeType = '{_FOLDER_MIME}' "
        f"and trashed = false {parent_clause}"
    )
    resp = drive.files().list(q=q, fields="files(id,name)", pageSize=10).execute()
    for f in resp.get("files", []):
        return f["id"]
    body = {"name": name, "mimeType": _FOLDER_MIME}
    if parent_id:
        body["parents"] = [parent_id]
    return drive.files().create(body=body, fields="id").execute()["id"]


def _get_web_view_link(drive, file_id: str) -> str:
    info = drive.files().get(fileId=file_id, fields="webViewLink").execute()
    return info.get("webViewLink", "")


def _upsert_inline(drive, *, name: str, parent_id: str, data: bytes,
                   mime_type: str) -> str:
    """Upload (or update) an in-memory file by name, returning its Drive ID."""
    from googleapiclient.http import MediaInMemoryUpload

    safe_name = name.replace("'", r"\'")
    q = f"name = '{safe_name}' and '{parent_id}' in parents and trashed = false"
    existing = drive.files().list(q=q, fields="files(id)", pageSize=1).execute()
    media = MediaInMemoryUpload(data, mimetype=mime_type)
    if existing.get("files"):
        file_id = existing["files"][0]["id"]
        drive.files().update(fileId=file_id, media_body=media).execute()
        return file_id
    return drive.files().create(
        body={"name": name, "parents": [parent_id]},
        media_body=media, fields="id",
    ).execute()["id"]


def _upload_file(drive, *, local_path: Path, name: str, parent_id: str,
                 mime_type: str | None = None) -> str:
    """Upload (or update) a single file, returning its Drive ID."""
    from googleapiclient.http import MediaFileUpload

    safe_name = name.replace("'", r"\'")
    q = (
        f"name = '{safe_name}' and '{parent_id}' in parents and trashed = false"
    )
    existing = drive.files().list(q=q, fields="files(id)", pageSize=1).execute()
    media = MediaFileUpload(str(local_path), mimetype=mime_type, resumable=False)
    if existing.get("files"):
        file_id = existing["files"][0]["id"]
        drive.files().update(fileId=file_id, media_body=media).execute()
        return file_id
    body = {"name": name, "parents": [parent_id]}
    return drive.files().create(body=body, media_body=media, fields="id").execute()["id"]


def export_to_drive_api(
    drive, *, root_folder_id: str, job: Job, app: Application,
    when: datetime | None = None, include_sources: bool = True,
) -> dict:
    """Upload one application bundle. Returns folder IDs + role folder webViewLink."""
    when = when or datetime.utcnow()
    # openjob -> YYYY-MM-DD -> Company__Role
    parent_id = _find_or_create_folder(drive, PARENT_FOLDER, root_folder_id or None)
    date_id = _find_or_create_folder(drive, when.strftime("%Y-%m-%d"), parent_id)
    role_name = f"{_slug(job.company)}__{_slug(job.title)}__{_job_disambiguator(job)}"
    role_id = _find_or_create_folder(drive, role_name, date_id)

    uploaded: dict[str, str] = {}

    if app.resume_pdf_path:
        rp = Path(app.resume_pdf_path)
        if rp.exists():
            uploaded["resume.pdf"] = _upload_file(
                drive, local_path=rp, name="resume.pdf",
                parent_id=role_id, mime_type="application/pdf",
            )
            if include_sources and rp.with_suffix(".tex").exists():
                uploaded["resume.tex"] = _upload_file(
                    drive, local_path=rp.with_suffix(".tex"), name="resume.tex",
                    parent_id=role_id, mime_type="text/x-tex",
                )

    if app.cover_letter_pdf_path:
        cp = Path(app.cover_letter_pdf_path)
        if cp.exists():
            mime = (
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                if cp.suffix.lower() == ".docx" else "application/pdf"
            )
            uploaded[cp.name] = _upload_file(
                drive, local_path=cp, name=cp.name,
                parent_id=role_id, mime_type=mime,
            )

    # JD + metadata: upsert by name so re-runs don't pile up duplicates.
    from googleapiclient.http import MediaInMemoryUpload
    jd_text = (
        f"# {job.company} — {job.title}\nURL: {job.url}\n"
        f"Location: {job.location_text}\nRemote: {job.remote_policy}\n\n"
        f"{job.description_text}\n"
    ).encode("utf-8")
    uploaded["job_description.txt"] = _upsert_inline(
        drive, name="job_description.txt", parent_id=role_id,
        data=jd_text, mime_type="text/plain",
    )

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
        "exported_at": when.isoformat(timespec="seconds"),
    }
    uploaded["application.json"] = _upsert_inline(
        drive, name="application.json", parent_id=role_id,
        data=json.dumps(meta, indent=2).encode("utf-8"),
        mime_type="application/json",
    )

    web_view_link = _get_web_view_link(drive, role_id)
    return {
        "parent_folder_id": parent_id,
        "date_folder_id": date_id,
        "role_folder_id": role_id,
        "web_view_link": web_view_link,
        "files": uploaded,
    }
