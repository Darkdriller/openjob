"""M9 + M10: Drive folder export and CSV tracker tests."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from job_agent.config import Config, DriveCfg, ResumeCfg, TrackingCfg, UserCfg
from job_agent.db import connect, get_application_for_job, init_db, upsert_application, upsert_job
from job_agent.exporters.csv_tracker import CSV_COLUMNS, mark_submitted_in_csv, upsert_csv_row
from job_agent.exporters.drive import application_folder, export_application
from job_agent.models import Application, Job


def _job(**kw) -> Job:
    base = dict(source="t", source_job_id="x", title="Working Student SWE", company="Acme Co",
                location_text="Erlangen, DE", remote_policy="onsite", url="https://x/jobs/1",
                description_text="we use python", dedupe_key="t::x", match_score=72.5,
                visa_status="pass", location_status="pass")
    base.update(kw)
    return Job(**base)


def test_application_folder_layout(tmp_path: Path):
    """Layout: <root>/openjob/<YYYY-MM-DD>/<Company>__<Role>/"""
    j = _job(company="Acme Robotics", title="Software Engineer Intern")
    f = application_folder(tmp_path, job=j)
    # Top-level wrapper.
    parts = f.relative_to(tmp_path).parts
    assert parts[0] == "openjob"
    # Date folder.
    assert len(parts[1]) == 10 and parts[1].count("-") == 2
    # Company__Role folder.
    assert "Acme-Robotics__" in parts[2]
    assert "Software-Engineer-Intern" in parts[2]


def test_export_application_writes_files(tmp_path: Path):
    drive = tmp_path / "drive"
    drive.mkdir()
    db = tmp_path / "j.sqlite"
    init_db(db)

    # Make a fake compiled resume PDF.
    fake_pdf_dir = tmp_path / "fake_out"
    fake_pdf_dir.mkdir()
    fake_resume_pdf = fake_pdf_dir / "resume.pdf"
    fake_resume_pdf.write_bytes(b"%PDF-1.4 fake")
    fake_resume_tex = fake_pdf_dir / "resume.tex"
    fake_resume_tex.write_text("\\documentclass{article}\\begin{document}fake\\end{document}")

    fake_cover_pdf = fake_pdf_dir / "cover_letter.pdf"
    fake_cover_pdf.write_bytes(b"%PDF-1.4 cover")

    cfg = Config(
        user=UserCfg(name="X", city="Erlangen", country="DE"),
        resume=ResumeCfg(latex_path="ignored.tex"),
        drive=DriveCfg(sync_folder=str(drive)),
        tracking=TrackingCfg(csv_path=str(tmp_path / "applications.csv")),
    )
    j = _job()

    with connect(db) as conn:
        j.id = upsert_job(conn, j)
        app = Application(
            job_id=j.id, status="documents_generated",
            resume_pdf_path=str(fake_resume_pdf),
            cover_letter_pdf_path=str(fake_cover_pdf),
        )
        upsert_application(conn, app)
        result = export_application(conn, cfg=cfg, job=j, app=app)

    assert result.ok
    assert (result.drive_folder / "resume.pdf").exists()
    assert (result.drive_folder / "resume.tex").exists()
    assert (result.drive_folder / "cover_letter.pdf").exists()
    assert (result.drive_folder / "job_description.txt").exists()
    assert (result.drive_folder / "application.json").exists()

    # The application is now exported.
    with connect(db) as conn:
        app2 = get_application_for_job(conn, j.id)
    assert app2.status == "exported"
    assert app2.drive_folder_path


def test_csv_upsert_and_dedupe(tmp_path: Path):
    csv_path = tmp_path / "applications.csv"
    j = _job()
    j.id = 1
    app = Application(job_id=1, status="documents_generated",
                      resume_pdf_path="/r.pdf", cover_letter_pdf_path="/c.pdf")
    upsert_csv_row(csv_path, job=j, app=app, drive_folder="/drive/Acme/",
                   drive_link="https://drive.google.com/x")
    upsert_csv_row(csv_path, job=j, app=app, drive_folder="/drive/Acme/")  # dupe

    with csv_path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    for col in CSV_COLUMNS:
        assert col in rows[0]
    assert rows[0]["company"] == "Acme Co"
    assert rows[0]["title"] == "Working Student SWE"
    assert rows[0]["applied"] == "FALSE"
    assert rows[0]["outcome"] == "pending"
    assert rows[0]["drive_link"] == "https://drive.google.com/x"

    # mark submitted -> applied=TRUE
    mark_submitted_in_csv(csv_path, job_id=1, ts="2026-05-04T10:00:00")
    with csv_path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["applied"] == "TRUE"
    assert "submitted 2026-05-04T10:00:00" in rows[0]["notes"]
