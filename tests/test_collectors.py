"""M3: collector tests, all using local fixtures (no live HTTP)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from job_agent.collectors import ashby, greenhouse, lever
from job_agent.collectors.manual_url import parse_generic_posting
from job_agent.collectors.util import html_to_text, make_dedupe_key
from job_agent.db import connect, init_db, list_jobs, upsert_job


FIX = Path(__file__).resolve().parent / "fixtures"


def test_html_to_text_strips_scripts():
    out = html_to_text("<html><script>x</script><p>hello <b>world</b></p></html>")
    assert "hello" in out and "world" in out
    assert "x" not in out.split()


def test_dedupe_key_stable():
    a = make_dedupe_key(source="greenhouse", source_job_id="42", url="https://x")
    b = make_dedupe_key(source="greenhouse", source_job_id="42", url="https://different")
    assert a == b
    c = make_dedupe_key(source="manual_url", source_job_id="", url="https://example.com/a")
    assert c.startswith("manual_url::sha::")


def test_greenhouse_parses_payload():
    payload = json.loads((FIX / "greenhouse_job.json").read_text())
    job = greenhouse._job_from_payload(payload, board="exampleco")
    assert job.title == "Software Engineer Intern"
    assert job.company == "Example Co"
    assert job.location_text == "Munich, Germany"
    assert job.source == "greenhouse"
    assert "Python" in job.description_text
    assert job.dedupe_key.startswith("greenhouse::")


def test_lever_parses_payload():
    payload = json.loads((FIX / "lever_job.json").read_text())
    job = lever._job_from_payload(payload, company_slug="exampleco")
    assert job.title == "Working Student Data Engineer"
    assert job.location_text == "Berlin, Germany"
    assert job.remote_policy == "hybrid"
    assert job.requirements_text  # non-empty
    assert job.source == "lever"


def test_ashby_parses_payload():
    payload = json.loads((FIX / "ashby_board.json").read_text())
    entry = payload["jobs"][0]
    job = ashby._job_from_payload(entry, org="exampleco")
    assert job.title == "Software Engineer Intern"
    assert job.location_text == "Remote, EU"
    assert job.remote_policy == "remote"


def test_generic_jobposting_extracts_jsonld():
    html = (FIX / "generic_jobposting.html").read_text()
    job = parse_generic_posting("https://example.com/jobs/42", html)
    assert job.title == "Senior Software Engineer"
    assert job.company == "Acme Robotics"
    assert "Munich" in job.location_text
    assert job.remote_policy == "hybrid"


def test_upsert_dedupes(tmp_path: Path, monkeypatch):
    db = tmp_path / "j.sqlite"
    init_db(db)
    payload = json.loads((FIX / "greenhouse_job.json").read_text())
    job = greenhouse._job_from_payload(payload, board="exampleco")
    with connect(db) as conn:
        id1 = upsert_job(conn, job)
        id2 = upsert_job(conn, job)  # same dedupe_key
    assert id1 == id2
    with connect(db) as conn:
        all_jobs = list_jobs(conn)
    assert len(all_jobs) == 1
