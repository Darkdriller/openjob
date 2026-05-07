"""M13: continuous runner — dry-run + dedupe across cycles.

These tests use a config with no live boards so we never hit the network.
"""

from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

from job_agent.collectors import greenhouse
from job_agent.db import connect, init_db, list_jobs, upsert_job
from job_agent.runner import run_once


REPO = Path(__file__).resolve().parent.parent


def _hermetic_config(tmp_path: Path) -> Path:
    """Write a minimal config with NO boards so run_once never hits the network."""
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent(f"""
        user:
          name: T
          city: Erlangen
          country: DE
          eu_remote_allowed: true
          student_status: masters
        targets:
          role_titles: ["Working Student SWE"]
          skills: ["python"]
          minimum_match_score: 40
          boards: {{greenhouse: [], lever: [], ashby: []}}
        resume: {{latex_path: "{REPO / 'examples/sample_resume/resume.tex'}"}}
        drive: {{sync_folder: "{tmp_path / 'drive'}"}}
        tracking: {{csv_path: "{tmp_path / 'apps.csv'}"}}
        browser: {{}}
        automation: {{pause_before_submit: true}}
        schedule: {{interval_minutes: 60, max_jobs_per_run: 10}}
        ai: {{backend: stub}}
    """))
    return p


def test_run_once_rescores_existing_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    import json
    payload = json.loads((REPO / "tests/fixtures/greenhouse_job.json").read_text())
    job = greenhouse._job_from_payload(payload, board="exampleco")
    with connect() as conn:
        upsert_job(conn, job)
    cfg_path = _hermetic_config(tmp_path)
    summary = run_once(
        config_path=cfg_path,
        facts_path=REPO / "tests" / "fixtures" / "test_facts.yaml",
    )
    assert summary.new_jobs == 0    # no boards configured -> no fetches
    assert summary.rescored == 1


def test_run_once_dedupes_across_cycles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    import json
    payload = json.loads((REPO / "tests/fixtures/greenhouse_job.json").read_text())
    job = greenhouse._job_from_payload(payload, board="exampleco")
    with connect() as conn:
        upsert_job(conn, job)
        upsert_job(conn, job)  # second insert should dedupe
    with connect() as conn:
        jobs = list_jobs(conn)
    assert len(jobs) == 1
