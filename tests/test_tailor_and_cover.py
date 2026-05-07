"""M7 + M8: resume tailoring + cover letter generation.

These tests exercise the *full* generation pipeline with the deterministic
stub AI backend: that means no AI rewrites get applied (stub returns no_op),
and we verify that the system still produces a structurally-identical PDF
of the resume and a fact-anchored cover letter PDF.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from job_agent.config import (
    AICfg, BrowserCfg, Config, DriveCfg, ResumeCfg, TrackingCfg, UserCfg,
    load_facts,
)
from job_agent.cover_letter.generator import generate_cover_letter
from job_agent.db import connect, init_db, upsert_job
from job_agent.models import Job
from job_agent.resume.compile import have_engine
from job_agent.resume.tailor import (
    extract_candidate_bullets,
    tailor_for_job,
)


REPO = Path(__file__).resolve().parent.parent
USER_RESUME = REPO / "examples" / "user_resume" / "main.tex"
pytestmark = pytest.mark.skipif(
    not USER_RESUME.exists(),
    reason="examples/user_resume/ is gitignored — full tailoring test needs a moderncv resume locally",
)


@pytest.fixture
def fb():
    return load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")


@pytest.fixture
def cfg(tmp_path: Path):
    # Stage a fresh copy of the resume folder so each test compiles against
    # an isolated working dir (and we don't pollute the repo).
    staged = tmp_path / "resume"
    shutil.copytree(USER_RESUME.parent, staged)
    drive = tmp_path / "drive"
    drive.mkdir()
    return Config(
        user=UserCfg(name="Test User", city="Erlangen", country="DE",
                     eu_remote_allowed=True, student_status="masters"),
        resume=ResumeCfg(latex_path=str(staged / "main.tex"),
                         output_dir=str(tmp_path / "out")),
        drive=DriveCfg(sync_folder=str(drive)),
        tracking=TrackingCfg(csv_path=str(tmp_path / "applications.csv")),
        browser=BrowserCfg(profile_path=str(tmp_path / ".browser")),
        ai=AICfg(backend="stub"),
    )


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return Job(
        source="test", source_job_id="42",
        title="Working Student Software Engineer",
        company="Acme Robotics",
        location_text="Erlangen, Germany",
        remote_policy="onsite",
        url="https://example.com/jobs/42",
        description_text=(
            "We need a working student to help build CI/CD with Jenkins and AWS. "
            "Experience with Python, SQL, Docker is a plus. German is helpful."
        ),
        dedupe_key="test::42",
    )


def test_extract_candidate_bullets_finds_real_bullets(fb):
    src = USER_RESUME.read_text()
    cands = extract_candidate_bullets(src, fb)
    # Test fixture has 1 experience (Jenkins) with 2 bullets that map to it.
    assert len(cands) >= 2, [c.plain_text for c in cands]
    ge = [c for c in cands if "Jenkins" in c.plain_text]
    assert ge and "exp_ge_digital_001" in ge[0].matched_fact_ids


@pytest.mark.skipif(not have_engine(), reason="no LaTeX engine")
def test_tailor_with_stub_backend_produces_pdf_unchanged(cfg, fb, job, tmp_path):
    bundle = tailor_for_job(job=job, cfg=cfg, fb=fb)
    assert bundle.structure_ok, bundle
    assert bundle.compile_ok, "tex compile must succeed"
    assert bundle.pdf_path.exists() and bundle.pdf_path.stat().st_size > 1000
    # Stub backend returns no_op; we should have ZERO applied edits.
    assert bundle.edits_applied == []


@pytest.mark.skipif(not have_engine(), reason="no LaTeX engine")
def test_cover_letter_with_stub_uses_deterministic_paragraphs(cfg, fb, job, tmp_path):
    out_dir = tmp_path / "cover_out"
    bundle = generate_cover_letter(job=job, cfg=cfg, fb=fb, output_dir=out_dir)
    assert bundle.compile_ok, "cover letter must compile"
    assert bundle.pdf_path.exists() and bundle.pdf_path.stat().st_size > 1000
    # Deterministic content must reference the company name.
    assert any("Acme Robotics" in p for p in bundle.paragraphs_used)
    # And cite at least one verified experience id.
    assert bundle.fact_ids_cited
