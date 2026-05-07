"""M21: Google Sheets + Drive API exporters (mocked clients)."""

from __future__ import annotations

from unittest.mock import MagicMock

from job_agent.exporters.drive_api import export_to_drive_api
from job_agent.exporters.sheets import (
    mark_submitted_in_sheet,
    upsert_sheet_row,
)
from job_agent.models import Application, Job


def _job(**kw) -> Job:
    base = dict(source="t", source_job_id="x", title="WS SWE", company="Acme",
                location_text="Erlangen", remote_policy="onsite",
                url="https://x", dedupe_key="t::x", id=42, match_score=70.0,
                visa_status="pass", location_status="pass")
    base.update(kw)
    return Job(**base)


# ---------- Sheets ---------- #


def _fake_sheets_client(*, existing_rows: list[list[str]] | None = None,
                       sheet_titles: list[str] | None = None,
                       header_present: bool = True):
    """Build a mock with the chained methods we use."""
    client = MagicMock()

    titles = sheet_titles if sheet_titles is not None else ["Applications"]
    # _sheet_id_for() also calls spreadsheets().get() so include sheetId.
    client.spreadsheets().get.return_value.execute.return_value = {
        "sheets": [{"properties": {"title": t, "sheetId": 100 + i}}
                   for i, t in enumerate(titles)],
    }

    if existing_rows is None:
        existing_rows = [["job_id"]] if header_present else []
    values_get = client.spreadsheets().values().get
    values_get.return_value.execute.side_effect = [
        # _ensure_sheet_with_header range !1:1
        {"values": [["job_id"]]} if header_present else {},
        # column A read for row lookup
        {"values": existing_rows},
        # preserve-read for B..R when updating
        {"values": [["2026-01-01T00:00:00"] + [""] * 16]},
    ]
    client.spreadsheets().values().append.return_value.execute.return_value = {}
    client.spreadsheets().values().update.return_value.execute.return_value = {}
    client.spreadsheets().batchUpdate.return_value.execute.return_value = {}
    return client


def test_sheets_inserts_new_row_when_job_id_absent():
    sheets = _fake_sheets_client(existing_rows=[["job_id"]])
    j = _job(id=42)
    app = Application(job_id=42, status="documents_generated",
                      resume_pdf_path="/r.pdf", cover_letter_pdf_path="/c.pdf")
    res = upsert_sheet_row(sheets, spreadsheet_id="SHEET", sheet_name="Applications",
                           job=j, app=app)
    assert res["action"] == "appended"
    sheets.spreadsheets().values().append.assert_called()


def test_sheets_updates_existing_row():
    sheets = _fake_sheets_client(existing_rows=[
        ["job_id"],         # header
        ["1"],              # other job
        ["42"],             # our job — row index 3
    ])
    j = _job(id=42)
    app = Application(job_id=42, status="exported")
    res = upsert_sheet_row(sheets, spreadsheet_id="SHEET", sheet_name="Applications",
                           job=j, app=app)
    assert res["action"] == "updated"
    assert res["row"] == 3


def test_sheets_creates_missing_tab():
    sheets = _fake_sheets_client(sheet_titles=["Sheet1"])
    j = _job(id=1)
    app = Application(job_id=1, status="new")
    upsert_sheet_row(sheets, spreadsheet_id="SHEET", sheet_name="Applications",
                     job=j, app=app)
    sheets.spreadsheets().batchUpdate.assert_called()  # addSheet request fired


def test_mark_submitted_in_sheet_finds_row():
    sheets = MagicMock()
    sheets.spreadsheets().values().get.return_value.execute.return_value = {
        "values": [["job_id"], ["7"], ["42"]],
    }
    sheets.spreadsheets().values().update.return_value.execute.return_value = {}
    mark_submitted_in_sheet(sheets, spreadsheet_id="S", sheet_name="Applications",
                            job_id=42, ts="2026-05-04T10:00:00")
    sheets.spreadsheets().values().update.assert_called()
    kwargs = sheets.spreadsheets().values().update.call_args.kwargs
    # applied (J) + outcome (K) for row 3
    assert kwargs["range"] == "Applications!J3:K3"
    assert kwargs["body"]["values"] == [["TRUE", "applied"]]


# ---------- Drive API ---------- #


def _fake_drive_client(existing_files: dict[str, list[dict]] | None = None):
    """Mock drive client. existing_files maps query substring -> response files."""
    client = MagicMock()
    existing_files = existing_files or {}

    def _list_side_effect(*, q, fields, pageSize=10):
        result = {"files": []}
        for needle, files in existing_files.items():
            if needle in q:
                result = {"files": files}
                break
        m = MagicMock()
        m.execute.return_value = result
        return m

    client.files().list.side_effect = _list_side_effect
    # files().create(...).execute() -> {id: 'newid'}
    client.files().create.return_value.execute.return_value = {"id": "newid"}
    client.files().update.return_value.execute.return_value = {}
    return client


def _drive_with_webview(existing: dict | None = None):
    """Drive mock that also handles files().get(fileId=...) for webViewLink."""
    client = _fake_drive_client(existing)
    client.files().get.return_value.execute.return_value = {
        "webViewLink": "https://drive.google.com/drive/folders/newid",
    }
    return client


def test_drive_api_creates_openjob_date_role_folders(tmp_path):
    """Path: openjob/<DATE>/<Company>__<Role>/"""
    drive = _drive_with_webview()
    j = _job(company="Acme Robotics", title="Working Student SWE")
    pdf = tmp_path / "resume.pdf"; pdf.write_bytes(b"%PDF-1.4 hello")
    cover = tmp_path / "cover_letter.pdf"; cover.write_bytes(b"%PDF-1.4 cover")
    app = Application(job_id=42, resume_pdf_path=str(pdf),
                      cover_letter_pdf_path=str(cover))
    res = export_to_drive_api(drive, root_folder_id="ROOT", job=j, app=app)
    assert res["parent_folder_id"]      # openjob
    assert res["date_folder_id"]        # YYYY-MM-DD
    assert res["role_folder_id"]        # Company__Role
    assert res["web_view_link"].startswith("https://drive.google.com/")
    assert "resume.pdf" in res["files"]
    assert "cover_letter.pdf" in res["files"]
    assert "job_description.txt" in res["files"]
    assert "application.json" in res["files"]


def test_drive_api_reuses_existing_openjob_folder(tmp_path):
    drive = _drive_with_webview({"openjob": [{"id": "existing-openjob-id"}]})
    j = _job(company="Acme Robotics", title="Working Student SWE")
    app = Application(job_id=42)
    res = export_to_drive_api(drive, root_folder_id="ROOT", job=j, app=app)
    assert res["parent_folder_id"] == "existing-openjob-id"
