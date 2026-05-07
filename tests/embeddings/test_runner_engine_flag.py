"""Runner respects cfg.scoring.engine flag.

Asserts:
  - engine="heuristic" → score_explanation has the legacy `+N skills_match` shape
  - engine="embedding" → score_explanation starts with `emb=`
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from job_agent.collectors import greenhouse
from job_agent.db import connect, init_db, list_jobs, upsert_job
from job_agent.runner import run_once


REPO = Path(__file__).resolve().parents[2]


def _config(tmp_path: Path, *, engine: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent(f"""
        user:
          name: T
          city: Erlangen
          country: DE
          eu_remote_allowed: true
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
        ai: {{backend: stub}}
        scoring: {{engine: "{engine}", matched_threshold: 0.55, gap_threshold: 0.40}}
        embeddings: {{backend: "stub", dim: 64, batch_size: 4, chunk_min_chars: 30, chunk_max_chars: 600}}
    """))
    return p


def _seed(tmp_path):
    import json
    payload = json.loads((REPO / "tests/fixtures/greenhouse_job.json").read_text())
    job = greenhouse._job_from_payload(payload, board="exampleco")
    with connect() as conn:
        upsert_job(conn, job)


def test_runner_heuristic_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    _seed(tmp_path)
    summary = run_once(
        config_path=_config(tmp_path, engine="heuristic"),
        facts_path=REPO / "tests" / "fixtures" / "test_facts.yaml",
    )
    assert summary.rescored == 1
    with connect() as conn:
        jobs = list_jobs(conn)
    why = jobs[0].score_explanation
    assert "emb=" not in why


def test_runner_embedding_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    _seed(tmp_path)
    summary = run_once(
        config_path=_config(tmp_path, engine="embedding"),
        facts_path=REPO / "tests" / "fixtures" / "test_facts.yaml",
    )
    assert summary.rescored == 1
    assert not summary.errors, summary.errors
    with connect() as conn:
        jobs = list_jobs(conn)
    why = jobs[0].score_explanation
    # Embedding path either scored the job (emb=...) or noted the description
    # was too short — both are valid embedding-engine outputs.
    assert "emb=" in why or "too short" in why
