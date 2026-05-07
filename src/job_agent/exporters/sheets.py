"""Google Sheets API tracker (live).

Schema (one row per job, keyed on `job_id` in column A):

    A  job_id           internal id (numeric, used for upsert)
    B  date_found       UTC ISO timestamp when we first saw the posting
    C  posted_at        opening date as published by the employer
    D  company
    E  title            "Job"
    F  location
    G  remote_policy
    H  url              link to apply
    I  drive_link       shareable Drive folder link (clickable)
    J  applied          checkbox (TRUE/FALSE)
    K  outcome          dropdown: pending / interview / offer / rejected / ghosted
    L  match_score
    M  visa_status
    N  resume_path
    O  cover_letter_path
    P  drive_folder     local sync folder path
    Q  source
    R  notes

`applied` is rendered as a real Sheets checkbox via BOOLEAN data validation.
`outcome` is rendered as a dropdown via ONE_OF_LIST data validation.
"""

from __future__ import annotations

from typing import Any

from ..models import Application, Job
from .csv_tracker import CSV_COLUMNS


# Outcome dropdown options (in order).
OUTCOME_OPTIONS = ["pending", "applied", "interview", "offer", "rejected", "ghosted", "withdrawn"]


def _build_row(*, job: Job, app: Application, drive_folder: str = "",
               drive_link: str = "", notes: str = "",
               existing_date_found: str = "",
               existing_applied: str = "",
               existing_outcome: str = "") -> list[str]:
    """Build a Sheets row in CSV_COLUMNS order."""
    from datetime import datetime

    def _now() -> str:
        return datetime.utcnow().isoformat(timespec="seconds")

    return [
        str(job.id) if job.id is not None else "",     # A job_id
        existing_date_found or _now(),                  # B date_found
        job.posted_at or "",                            # C posted_at
        job.company,                                    # D company
        job.title,                                      # E title
        job.location_text,                              # F location
        job.remote_policy,                              # G remote_policy
        job.url,                                        # H url
        drive_link,                                     # I drive_link
        existing_applied or "FALSE",                    # J applied (checkbox)
        existing_outcome or "pending",                  # K outcome (dropdown)
        str(job.match_score),                           # L match_score
        job.visa_status,                                # M visa_status
        app.resume_pdf_path or "",                      # N resume_path
        app.cover_letter_pdf_path or "",                # O cover_letter_path
        drive_folder or app.drive_folder_path,          # P drive_folder
        job.source,                                     # Q source
        notes,                                          # R notes
    ]


def _sheet_id_for(sheets, spreadsheet_id: str, sheet_name: str) -> int:
    meta = sheets.spreadsheets().get(spreadsheetId=spreadsheet_id).execute()
    for s in meta.get("sheets", []):
        if s["properties"]["title"] == sheet_name:
            return s["properties"]["sheetId"]
    raise ValueError(f"sheet {sheet_name!r} not found in spreadsheet {spreadsheet_id!r}")


def _ensure_sheet_with_header(sheets, spreadsheet_id: str, sheet_name: str) -> None:
    """Create the named sheet if missing, write header row, bold + freeze it.

    Note: data validation is NOT pre-installed across N rows — that auto-fills
    column J with FALSE in 1000 rows, which makes Sheets think the table extends
    way past the actual data, and `append()` then puts new rows beyond row 1000.
    Instead we install validation per-row after each append (see `_apply_row_validation`).
    """
    meta = sheets.spreadsheets().get(spreadsheetId=spreadsheet_id).execute()
    titles = [s["properties"]["title"] for s in meta.get("sheets", [])]
    if sheet_name not in titles:
        sheets.spreadsheets().batchUpdate(
            spreadsheetId=spreadsheet_id,
            body={"requests": [{"addSheet": {"properties": {"title": sheet_name}}}]},
        ).execute()
    first = sheets.spreadsheets().values().get(
        spreadsheetId=spreadsheet_id,
        range=f"{sheet_name}!1:1",
    ).execute()
    if not first.get("values"):
        sheets.spreadsheets().values().update(
            spreadsheetId=spreadsheet_id,
            range=f"{sheet_name}!A1",
            valueInputOption="RAW",
            body={"values": [CSV_COLUMNS]},
        ).execute()
        sheet_id = _sheet_id_for(sheets, spreadsheet_id, sheet_name)
        sheets.spreadsheets().batchUpdate(
            spreadsheetId=spreadsheet_id,
            body={"requests": [
                {
                    "repeatCell": {
                        "range": {"sheetId": sheet_id, "startRowIndex": 0, "endRowIndex": 1},
                        "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
                        "fields": "userEnteredFormat.textFormat.bold",
                    },
                },
                {
                    "updateSheetProperties": {
                        "properties": {"sheetId": sheet_id, "gridProperties": {"frozenRowCount": 1}},
                        "fields": "gridProperties.frozenRowCount",
                    },
                },
            ]},
        ).execute()


def _apply_row_validation(sheets, spreadsheet_id: str, sheet_name: str,
                          row_idx_1based: int) -> None:
    """Install BOOLEAN checkbox on column J and ONE_OF_LIST dropdown on K
    for a SPECIFIC row (1-based). This avoids polluting unused rows."""
    sheet_id = _sheet_id_for(sheets, spreadsheet_id, sheet_name)
    applied_col = CSV_COLUMNS.index("applied")
    outcome_col = CSV_COLUMNS.index("outcome")
    # Sheets API uses 0-based row indexing for ranges.
    r0 = row_idx_1based - 1
    sheets.spreadsheets().batchUpdate(
        spreadsheetId=spreadsheet_id,
        body={"requests": [
            {
                "setDataValidation": {
                    "range": {"sheetId": sheet_id, "startRowIndex": r0, "endRowIndex": r0 + 1,
                              "startColumnIndex": applied_col, "endColumnIndex": applied_col + 1},
                    "rule": {"condition": {"type": "BOOLEAN"}, "strict": True, "showCustomUi": True},
                },
            },
            {
                "setDataValidation": {
                    "range": {"sheetId": sheet_id, "startRowIndex": r0, "endRowIndex": r0 + 1,
                              "startColumnIndex": outcome_col, "endColumnIndex": outcome_col + 1},
                    "rule": {
                        "condition": {"type": "ONE_OF_LIST",
                                      "values": [{"userEnteredValue": v} for v in OUTCOME_OPTIONS]},
                        "strict": False, "showCustomUi": True,
                    },
                },
            },
        ]},
    ).execute()


def upsert_sheet_row(
    sheets, *, spreadsheet_id: str, sheet_name: str,
    job: Job, app: Application, drive_folder: str = "", drive_link: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Append or update one row, keyed on `job_id` (column A).

    Preserves user-edited fields (`date_found`, `applied`, `outcome`, `notes`)
    on update.
    """
    _ensure_sheet_with_header(sheets, spreadsheet_id, sheet_name)
    resp = sheets.spreadsheets().values().get(
        spreadsheetId=spreadsheet_id,
        range=f"{sheet_name}!A:A",
    ).execute()
    values = resp.get("values", [])
    target_id = str(job.id) if job.id is not None else ""
    row_idx = None
    for i, row in enumerate(values, start=1):
        if i == 1:
            continue
        if row and row[0] == target_id:
            row_idx = i
            break
    if row_idx is None:
        new_row = _build_row(job=job, app=app, drive_folder=drive_folder,
                             drive_link=drive_link, notes=notes)
        appended = sheets.spreadsheets().values().append(
            spreadsheetId=spreadsheet_id,
            range=f"{sheet_name}!A:A",
            valueInputOption="USER_ENTERED",
            insertDataOption="INSERT_ROWS",
            body={"values": [new_row]},
        ).execute()
        # Parse the row number out of "Applications!A5:R5" → 5
        try:
            updated_range = appended.get("updates", {}).get("updatedRange", "")
            new_row_idx = int(updated_range.split("!")[1].split(":")[0].lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
            _apply_row_validation(sheets, spreadsheet_id, sheet_name, new_row_idx)
        except (ValueError, IndexError, KeyError):
            pass
        return {"action": "appended", "row": None}
    # Read user-managed columns to preserve them.
    preserve_resp = sheets.spreadsheets().values().get(
        spreadsheetId=spreadsheet_id,
        range=f"{sheet_name}!B{row_idx}:R{row_idx}",
    ).execute()
    existing = (preserve_resp.get("values") or [[]])[0]
    # Pad to length so indexing is safe.
    while len(existing) < 17:
        existing.append("")
    existing_date_found = existing[0]   # B (offset 0 from B)
    existing_applied = existing[8]      # J (offset 8)
    existing_outcome = existing[9]      # K (offset 9)
    existing_notes = existing[16]       # R (offset 16)

    new_row = _build_row(
        job=job, app=app, drive_folder=drive_folder, drive_link=drive_link,
        notes=notes or existing_notes,
        existing_date_found=existing_date_found,
        existing_applied=existing_applied,
        existing_outcome=existing_outcome,
    )
    sheets.spreadsheets().values().update(
        spreadsheetId=spreadsheet_id,
        range=f"{sheet_name}!A{row_idx}",
        valueInputOption="USER_ENTERED",
        body={"values": [new_row]},
    ).execute()
    return {"action": "updated", "row": row_idx}


def mark_submitted_in_sheet(sheets, *, spreadsheet_id: str, sheet_name: str,
                            job_id: int, ts: str) -> None:
    """Tick the applied checkbox + record submission ts in notes."""
    resp = sheets.spreadsheets().values().get(
        spreadsheetId=spreadsheet_id,
        range=f"{sheet_name}!A:A",
    ).execute()
    values = resp.get("values", [])
    target = str(job_id)
    for i, row in enumerate(values, start=1):
        if i == 1:
            continue
        if row and row[0] == target:
            sheets.spreadsheets().values().update(
                spreadsheetId=spreadsheet_id,
                range=f"{sheet_name}!J{i}:K{i}",
                valueInputOption="USER_ENTERED",
                body={"values": [["TRUE", "applied"]]},
            ).execute()
            return
