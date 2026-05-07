"""End-to-end smoke test for disqualify → embed → rubric → DB."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from job_agent.collectors import greenhouse
from job_agent.db import (
    connect, get_score_breakdown, init_db, list_disqualifiers, list_jobs,
    upsert_job,
)
from job_agent.runner import run_once


REPO = Path(__file__).resolve().parents[2]


def _config(tmp_path: Path, *, rubric_enabled: bool, ai_backend: str = "stub") -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent(f"""
        user:
          name: T
          city: Erlangen
          country: DE
          eu_remote_allowed: true
          onsite_radius_km: 25
          student_status: masters
          languages: ["en", "de"]
        targets:
          role_titles: ["Working Student SWE"]
          skills: ["python"]
          minimum_match_score: 1
          boards: {{greenhouse: [], lever: [], ashby: []}}
        resume: {{latex_path: "{REPO / 'examples/sample_resume/resume.tex'}"}}
        drive: {{sync_folder: "{tmp_path / 'drive'}"}}
        tracking: {{csv_path: "{tmp_path / 'apps.csv'}"}}
        browser: {{}}
        automation: {{pause_before_submit: true}}
        schedule: {{interval_minutes: 60, max_jobs_per_run: 10}}
        ai: {{backend: "{ai_backend}"}}
        scoring:
          engine: "embedding"
          matched_threshold: 0.55
          gap_threshold: 0.40
          rubric_top_fraction: 1.0
          rubric_enabled: {str(rubric_enabled).lower()}
        embeddings: {{backend: "stub", dim: 64, batch_size: 4, chunk_min_chars: 30, chunk_max_chars: 600}}
    """))
    return p


def _seed(payload_overrides: dict | None = None):
    payload = json.loads((REPO / "tests/fixtures/greenhouse_job.json").read_text())
    if payload_overrides:
        payload.update(payload_overrides)
    job = greenhouse._job_from_payload(payload, board="exampleco")
    with connect() as conn:
        upsert_job(conn, job)
    return job


def test_pipeline_runs_when_rubric_disabled(tmp_path, monkeypatch):
    """Rubric off → embedding-only score, no rubric_score persisted."""
    monkeypatch.chdir(tmp_path)
    init_db()
    _seed()
    summary = run_once(
        config_path=_config(tmp_path, rubric_enabled=False),
        facts_path=REPO / "tests" / "fixtures" / "test_facts.yaml",
    )
    assert not summary.errors, summary.errors
    with connect() as conn:
        jobs = list_jobs(conn)
        bd = get_score_breakdown(conn, jobs[0].id)
    assert bd is not None
    assert bd["rubric_score"] is None


def test_pipeline_runs_with_rubric_stub_degrades_gracefully(tmp_path, monkeypatch):
    """Rubric on with stub backend → JSON validation fails → ok=False path."""
    monkeypatch.chdir(tmp_path)
    init_db()
    _seed()
    summary = run_once(
        config_path=_config(tmp_path, rubric_enabled=True, ai_backend="stub"),
        facts_path=REPO / "tests" / "fixtures" / "test_facts.yaml",
    )
    # The runner should not raise; the rubric step degrades to embedding-only.
    assert not summary.errors, summary.errors
    with connect() as conn:
        jobs = list_jobs(conn)
        bd = get_score_breakdown(conn, jobs[0].id)
    # Stub returns a dict that doesn't match the rubric schema → ok=False →
    # rubric_score is left null and the embedding decision stands.
    assert bd is not None
    assert bd["embedding_score"] >= 0.0


def test_pipeline_disqualifier_short_circuits_before_embedding(tmp_path, monkeypatch):
    """Disqualified jobs never get a job_score_breakdown row."""
    monkeypatch.chdir(tmp_path)
    init_db()
    # Seed a job whose description includes a US-citizen-only line.
    _seed({"content": "Must be a US citizen. " * 30})
    summary = run_once(
        config_path=_config(tmp_path, rubric_enabled=True),
        facts_path=REPO / "tests" / "fixtures" / "test_facts.yaml",
    )
    assert summary.disqualified == 1
    with connect() as conn:
        jobs = list_jobs(conn)
        disqs = list_disqualifiers(conn, jobs[0].id)
        bd = get_score_breakdown(conn, jobs[0].id)
    assert any(d.kind == "visa" for d in disqs), disqs
    # No breakdown was written — embedding step was skipped.
    assert bd is None
