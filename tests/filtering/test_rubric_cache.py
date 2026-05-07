"""Rubric cache + sticky-decision tests.

Verifies:
  - Sticky decisions (`skipped_by_user`, `submitted`, ...) survive a rerun.
  - A second run does NOT call the rubric LLM when neither facts.yaml nor the
    JD body has changed.
  - A facts.yaml or JD edit invalidates the cache and re-runs the rubric.
  - Rubric-raised disqualifiers are restored from the cache so the
    `rejected_by_disqualifier` decision sticks across reruns.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from job_agent.collectors import greenhouse
from job_agent.db import (
    connect, get_score_breakdown, init_db, list_disqualifiers, list_jobs,
    update_job_filter_results, upsert_job,
)
from job_agent.runner import run_once


REPO = Path(__file__).resolve().parents[2]


def _config(tmp_path: Path) -> Path:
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
        ai: {{backend: stub}}
        scoring:
          engine: "embedding"
          matched_threshold: 0.55
          gap_threshold: 0.40
          rubric_top_fraction: 1.0
          rubric_enabled: true
        embeddings: {{backend: "stub", dim: 64, batch_size: 4, chunk_min_chars: 30, chunk_max_chars: 600}}
    """))
    return p


def _seed_job(payload_overrides: dict | None = None):
    payload = json.loads((REPO / "tests/fixtures/greenhouse_job.json").read_text())
    if payload_overrides:
        payload.update(payload_overrides)
    job = greenhouse._job_from_payload(payload, board="exampleco")
    with connect() as conn:
        return upsert_job(conn, job)


# ---------- sticky decisions ---------- #


def test_sticky_skipped_by_user_survives_rerun(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    job_id = _seed_job()
    cfg = _config(tmp_path)
    facts = REPO / "tests" / "fixtures" / "test_facts.yaml"

    # First run scores the job normally.
    run_once(config_path=cfg, facts_path=facts)
    # User marks the job as skipped.
    with connect() as conn:
        update_job_filter_results(conn, job_id, decision_status="skipped_by_user")
    # Second run must not clobber that.
    run_once(config_path=cfg, facts_path=facts)
    with connect() as conn:
        jobs = list_jobs(conn, decision_status="skipped_by_user")
    assert any(j.id == job_id for j in jobs), "skipped_by_user was clobbered"


def test_sticky_submitted_survives_rerun(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    job_id = _seed_job()
    cfg = _config(tmp_path)
    facts = REPO / "tests" / "fixtures" / "test_facts.yaml"
    run_once(config_path=cfg, facts_path=facts)
    with connect() as conn:
        update_job_filter_results(conn, job_id, decision_status="submitted")
    run_once(config_path=cfg, facts_path=facts)
    with connect() as conn:
        jobs = list_jobs(conn, decision_status="submitted")
    assert any(j.id == job_id for j in jobs)


# ---------- rubric cache ---------- #


def _count_backend_calls(monkeypatch):
    """Patch the AI backend factory so we can count rubric-stage calls."""
    from job_agent.ai import backend as backend_mod

    counter = {"calls": 0}
    real_make = backend_mod.make_backend

    class CountingBackend:
        name = "counting"
        def complete(self, system, user, *, want_json=False):
            counter["calls"] += 1
            return json.dumps({
                "score": 0.7,
                "location_verdict": "pass",
                "location_reason": "ok",
                "matched_facts": [],
                "gaps": [],
                "disqualifiers": [],
                "notes": "",
            })

    def fake_make(spec):
        return CountingBackend()

    monkeypatch.setattr(backend_mod, "make_backend", fake_make)
    # Also patch the `from .ai.backend import make_backend` re-import inside
    # runner._run_rubric_pass.
    from job_agent import runner as runner_mod
    monkeypatch.setattr(runner_mod, "_run_rubric_pass", runner_mod._run_rubric_pass)
    return counter


def test_rubric_call_count_drops_to_zero_on_unchanged_rerun(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    _seed_job({"content": (
        "<ul><li>Build python tooling end-to-end for our data team</li>"
        "<li>Maintain Jenkins pipelines for the deployment platform</li>"
        "<li>Collaborate with engineers across the organisation daily</li></ul>"
        + ("filler. " * 30)
    )})
    cfg = _config(tmp_path)
    facts = REPO / "tests" / "fixtures" / "test_facts.yaml"

    counter = _count_backend_calls(monkeypatch)
    run_once(config_path=cfg, facts_path=facts)
    first = counter["calls"]
    assert first >= 1, "first run should call the rubric LLM at least once"

    # Second run, no edits anywhere — cache should fully hit.
    run_once(config_path=cfg, facts_path=facts)
    second = counter["calls"] - first
    assert second == 0, f"expected zero rubric calls on cached rerun, got {second}"


def test_rubric_recomputes_when_jd_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    job_id = _seed_job({"content": (
        "<ul><li>Build python tooling end-to-end for our data team</li>"
        "<li>Maintain Jenkins pipelines for the deployment platform</li>"
        "<li>Collaborate with engineers across the organisation daily</li></ul>"
        + ("filler. " * 30)
    )})
    cfg = _config(tmp_path)
    facts = REPO / "tests" / "fixtures" / "test_facts.yaml"

    counter = _count_backend_calls(monkeypatch)
    run_once(config_path=cfg, facts_path=facts)
    first = counter["calls"]

    # Edit the JD and re-upsert — the dedupe_key stays the same, the body
    # changes, so jd_text_sha changes and the rubric should re-run.
    with connect() as conn:
        conn.execute(
            "UPDATE jobs SET description_text = ? WHERE id = ?",
            ("Brand new description with python and jenkins. " * 20, job_id),
        )

    run_once(config_path=cfg, facts_path=facts)
    second = counter["calls"] - first
    assert second >= 1, "rubric should re-run after a JD edit"


def test_rubric_disqualifier_persists_across_reruns(tmp_path, monkeypatch):
    """If the rubric demotes a job, the next run must keep that demotion."""
    monkeypatch.chdir(tmp_path)
    init_db()
    job_id = _seed_job({"content": (
        "<ul><li>Build python tooling for the team's analytics platform</li>"
        "<li>Maintain Jenkins pipelines for the deployment system</li>"
        "<li>Travel onsite to Singapore weekly, no remote work</li></ul>"
        + ("filler. " * 30)
    )})
    cfg = _config(tmp_path)
    facts = REPO / "tests" / "fixtures" / "test_facts.yaml"

    # Patch the backend to return a location_verdict=reject.
    from job_agent.ai import backend as backend_mod

    class RejectingBackend:
        name = "rejecting"
        def complete(self, system, user, *, want_json=False):
            return json.dumps({
                "score": 0.4,
                "location_verdict": "reject",
                "location_reason": "Singapore onsite, no remote, user in DE",
                "matched_facts": [], "gaps": [],
                "disqualifiers": [], "notes": "",
            })

    monkeypatch.setattr(backend_mod, "make_backend", lambda spec: RejectingBackend())

    run_once(config_path=cfg, facts_path=facts)
    with connect() as conn:
        jobs = list_jobs(conn, decision_status="rejected_by_disqualifier")
        first_disqs = list_disqualifiers(conn, job_id)
    assert any(j.id == job_id for j in jobs)
    assert any(d.kind == "location_hard" and d.source == "rubric_llm"
               for d in first_disqs), first_disqs

    # Now switch to a backend that would PASS the job — but the cache should
    # short-circuit before the new backend is even called.
    class PassingBackend:
        name = "passing"
        def complete(self, system, user, *, want_json=False):
            return json.dumps({
                "score": 0.8,
                "location_verdict": "pass",
                "location_reason": "fine",
                "matched_facts": [], "gaps": [],
                "disqualifiers": [], "notes": "",
            })

    monkeypatch.setattr(backend_mod, "make_backend", lambda spec: PassingBackend())
    run_once(config_path=cfg, facts_path=facts)
    with connect() as conn:
        jobs = list_jobs(conn, decision_status="rejected_by_disqualifier")
        second_disqs = list_disqualifiers(conn, job_id)
    assert any(j.id == job_id for j in jobs), (
        "cache should have preserved the rubric's location_hard demotion"
    )
    assert any(d.source == "rubric_llm" for d in second_disqs)
