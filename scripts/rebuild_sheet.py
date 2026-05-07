"""Wipe the configured Google Sheet's tab and re-write every row from SQLite.

Useful after a schema change or to recover from a sheet that got into a bad
state. Idempotent — no side effects beyond the sheet itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from job_agent.config import load_config
from job_agent.db import connect, get_application_for_job, list_jobs
from job_agent.exporters.sheets import upsert_sheet_row
from job_agent.google_auth import build_clients
from job_agent.models import Application


def main() -> int:
    cfg = load_config("config.yaml")
    if not cfg.tracking.sheets.enabled or not cfg.tracking.sheets.spreadsheet_id:
        print("sheets not configured")
        return 1
    gc = build_clients(credentials_path=cfg.google.credentials_path,
                       token_path=cfg.google.token_path)
    sid = cfg.tracking.sheets.spreadsheet_id
    sheet_name = cfg.tracking.sheets.sheet_name

    # Step 1: clear sheet.
    print(f"clearing sheet '{sheet_name}' in {sid} ...")
    # Find the sheetId, then delete + re-add.
    meta = gc.sheets.spreadsheets().get(spreadsheetId=sid).execute()
    target = next((s for s in meta["sheets"] if s["properties"]["title"] == sheet_name), None)
    if target is None:
        print(f"no sheet named {sheet_name!r}")
        return 1
    sheet_id = target["properties"]["sheetId"]

    # Easiest reset: clearing all values + dataValidation.
    gc.sheets.spreadsheets().values().clear(
        spreadsheetId=sid, range=sheet_name, body={},
    ).execute()
    # Wipe data validation across the whole grid (so old FALSE-fill is gone).
    gc.sheets.spreadsheets().batchUpdate(
        spreadsheetId=sid,
        body={"requests": [{
            "setDataValidation": {
                "range": {"sheetId": sheet_id},   # whole grid
                "rule": None,
            }
        }]},
    ).execute()
    print("ok: cleared")

    # Read drive_link cache from existing CSV so the sheet has clickable links.
    import csv
    drive_link_by_job: dict[str, str] = {}
    if cfg.tracking.csv_path:
        csv_path = cfg.expanded_csv_path
        if csv_path.exists():
            with csv_path.open() as fh:
                for r in csv.DictReader(fh):
                    if r.get("job_id") and r.get("drive_link"):
                        drive_link_by_job[r["job_id"]] = r["drive_link"]

    # Step 2: replay every (job, app) into the sheet via upsert_sheet_row.
    n = 0
    with connect() as conn:
        jobs = list_jobs(conn, limit=10000)
        jobs.sort(key=lambda j: j.id)
        for j in jobs:
            app = get_application_for_job(conn, j.id) or Application(job_id=j.id)
            if not app.resume_pdf_path:
                continue
            upsert_sheet_row(
                gc.sheets,
                spreadsheet_id=sid, sheet_name=sheet_name,
                job=j, app=app,
                drive_folder=app.drive_folder_path,
                drive_link=drive_link_by_job.get(str(j.id), ""),
            )
            n += 1
            print(f"  pushed job {j.id} ({j.company} — {j.title[:40]})")
    print(f"ok: pushed {n} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
