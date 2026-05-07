"""M17: end-to-end integration test.

Drives the full path:
    seed Job -> rank/filter -> tailor -> cover letter -> export to Drive -> CSV upsert.

Uses the user's real LaTeX resume and the example facts file (no AI calls —
stub backend only). Validates that:
  - both PDFs exist and are nonzero,
  - resume baseline structure matches the original,
  - export folder contains all expected files,
  - CSV has exactly one row keyed on job_id with status='exported',
  - the application row in SQLite reflects 'exported'.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest

from job_agent.config import (
    AICfg, AutomationCfg, BrowserCfg, Config, DriveCfg, ResumeCfg,
    ScheduleCfg, TargetsCfg, TrackingCfg, UserCfg, load_facts,
)
from job_agent.cover_letter.generator import generate_cover_letter
from job_agent.db import (
    connect, get_application_for_job, get_job, init_db,
    update_job_filter_results, upsert_job,
)
from job_agent.exporters.csv_tracker import upsert_csv_row
from job_agent.exporters.drive import export_application
from job_agent.filtering.location import classify_location
from job_agent.filtering.ranking import score_job
from job_agent.filtering.visa import classify_visa
from job_agent.models import Job
from job_agent.resume.baseline import baseline_from_file, baseline_from_text, compare_baselines
from job_agent.resume.compile import have_engine
from job_agent.resume.tailor import tailor_for_job


REPO = Path(__file__).resolve().parent.parent
USER_RESUME = REPO / "examples" / "user_resume" / "main.tex"
pytestmark = pytest.mark.skipif(
    not USER_RESUME.exists(),
    reason="examples/user_resume/ is gitignored — full e2e test needs a moderncv resume locally",
)


@pytest.mark.skipif(not have_engine(), reason="no LaTeX engine on PATH")
def test_full_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Stage a private copy of the user's resume folder.
    staged = tmp_path / "resume"
    shutil.copytree(USER_RESUME.parent, staged)
    drive = tmp_path / "drive"; drive.mkdir()
    csv_path = drive / "applications.csv"

    cfg = Config(
        user=UserCfg(name="Test User", email="x@y", city="Erlangen",
                     country="DE", eu_remote_allowed=True, student_status="masters"),
        targets=TargetsCfg(
            role_titles=["Working Student Software Engineer"],
            skills=["python", "sql", "docker", "jenkins", "aws"],
            excluded_keywords=["us citizen only"],
        ),
        resume=ResumeCfg(latex_path=str(staged / "main.tex"),
                         output_dir=str(tmp_path / "out")),
        drive=DriveCfg(sync_folder=str(drive)),
        tracking=TrackingCfg(csv_path=str(csv_path)),
        browser=BrowserCfg(profile_path=str(tmp_path / ".browser")),
        automation=AutomationCfg(pause_before_submit=True),
        schedule=ScheduleCfg(),
        ai=AICfg(backend="stub"),
    )
    fb = load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")

    # Seed a synthetic Working Student posting in Erlangen.
    j = Job(
        source="manual", source_job_id="42",
        title="Working Student Software Engineer (Data Platform)",
        company="Acme Co",
        location_text="Erlangen, Germany", remote_policy="hybrid",
        url="https://example.com/jobs/42",
        description_text=(
            "We need a working student to help build CI/CD with Jenkins and AWS. "
            "Required: Python, SQL, Docker. German is a plus."
        ),
        dedupe_key="manual::42",
    )

    init_db()
    with connect() as conn:
        j.id = upsert_job(conn, j)
        # Run filters
        loc = classify_location(j, cfg)
        visa = classify_visa(j, cfg, fb)
        score, why = score_job(j, cfg, fb)
        assert loc == "pass"
        assert visa == "pass"
        assert score >= 50
        update_job_filter_results(
            conn, j.id, location_status=loc, visa_status=visa,
            match_score=score, score_explanation=why, decision_status="matched",
        )
        # Re-fetch with new fields populated.
        j = get_job(conn, j.id)
        # Generate documents
        bundle = tailor_for_job(job=j, cfg=cfg, fb=fb, conn=conn)
        assert bundle.structure_ok
        assert bundle.compile_ok
        assert bundle.pdf_path.exists() and bundle.pdf_path.stat().st_size > 1000

        # Verify resume structure preservation.
        original = baseline_from_file(staged / "main.tex")
        tailored = baseline_from_text((bundle.output_dir / "resume.tex").read_text())
        diff = compare_baselines(original, tailored)
        assert diff.ok, diff.explain()

        cover = generate_cover_letter(job=j, cfg=cfg, fb=fb,
                                      output_dir=bundle.output_dir, conn=conn)
        assert cover.compile_ok
        assert cover.pdf_path.exists() and cover.pdf_path.stat().st_size > 1000

        app = get_application_for_job(conn, j.id)
        assert app.resume_pdf_path and app.cover_letter_pdf_path
        # Export
        result = export_application(conn, cfg=cfg, job=j, app=app)
        assert result.ok
        upsert_csv_row(csv_path, job=j, app=app, drive_folder=result.drive_folder)

    # Drive folder contents
    assert (result.drive_folder / "resume.pdf").exists()
    assert (result.drive_folder / "cover_letter.docx").exists()
    assert (result.drive_folder / "job_description.txt").exists()
    assert (result.drive_folder / "application.json").exists()

    # CSV
    with csv_path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["company"] == "Acme Co"
    assert rows[0]["applied"] == "FALSE"
    assert rows[0]["outcome"] == "pending"
    assert rows[0]["job_id"] == str(j.id)

    # SQLite reflects exported state
    with connect() as conn:
        app = get_application_for_job(conn, j.id)
    assert app.status == "exported"
    assert app.drive_folder_path == str(result.drive_folder)
