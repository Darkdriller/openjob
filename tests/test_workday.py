"""Workday collector tests, fixture-based (no live HTTP)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from job_agent.collectors import workday


FIX = Path(__file__).resolve().parent / "fixtures"


# ---------- parse_url ---------- #


def test_parse_url_full_posting():
    tenant, wd, site, jid = workday.parse_url(
        "https://zuehlke.wd3.myworkdayjobs.com/External/job/Zurich/Senior-Software-Engineer_R3000"
    )
    assert tenant == "zuehlke"
    assert wd == 3
    assert site == "External"
    assert jid == "R3000"


def test_parse_url_with_lang_segment():
    tenant, wd, site, jid = workday.parse_url(
        "https://bmwgroup.wd3.myworkdayjobs.com/de-DE/BMWGroup/job/Munich/Engineer_12345"
    )
    assert tenant == "bmwgroup"
    assert wd == 3
    assert site == "BMWGroup"
    assert jid == "12345"


def test_parse_url_board_only():
    tenant, wd, site, jid = workday.parse_url(
        "https://acme.wd5.myworkdayjobs.com/Careers"
    )
    assert tenant == "acme"
    assert wd == 5
    assert site == "Careers"
    assert jid is None


def test_parse_url_rejects_non_workday():
    with pytest.raises(ValueError):
        workday.parse_url("https://boards.greenhouse.io/celonis")


def test_parse_url_lowercases_tenant():
    tenant, _, _, _ = workday.parse_url(
        "https://Allianz.wd3.myworkdayjobs.com/Careers"
    )
    assert tenant == "allianz"


# ---------- _job_from_payload ---------- #


def test_job_from_payload_basic():
    payload = json.loads((FIX / "workday_jobs_page1.json").read_text())
    entry = payload["jobPostings"][0]
    job = workday._job_from_payload(entry, tenant="zuehlke", wd=3, site="External")
    assert job.source == "workday"
    assert job.title == "Senior Software Engineer"
    assert job.company == "zuehlke"
    assert job.source_job_id == "R3000"
    assert job.location_text == "Munich, Germany"
    assert job.remote_policy == "unknown"
    assert job.url == (
        "https://zuehlke.wd3.myworkdayjobs.com/External"
        "/job/Munich/Senior-Software-Engineer_R3000"
    )
    assert job.dedupe_key == "workday::R3000"
    assert job.description_text == ""
    assert job.posted_at == "Posted Yesterday"


def test_job_from_payload_remote_detection():
    payload = json.loads((FIX / "workday_jobs_page1.json").read_text())
    entry = payload["jobPostings"][1]
    job = workday._job_from_payload(entry, tenant="zuehlke", wd=3, site="External")
    assert job.remote_policy == "remote"
    assert "Berlin" in job.location_text


def test_job_from_payload_locations_array_fallback():
    payload = json.loads((FIX / "workday_jobs_page2.json").read_text())
    entry = payload["jobPostings"][0]
    job = workday._job_from_payload(entry, tenant="zuehlke", wd=3, site="External")
    assert job.location_text == "Zurich, Geneva"
    assert job.title == "Machine Learning Intern"


def test_job_from_payload_with_description():
    listing = json.loads((FIX / "workday_jobs_page1.json").read_text())
    detail = json.loads((FIX / "workday_job_detail.json").read_text())
    entry = listing["jobPostings"][0]
    job = workday._job_from_payload(
        entry,
        tenant="zuehlke", wd=3, site="External",
        description_html=detail["jobPostingInfo"]["jobDescription"],
    )
    assert "Senior Software Engineer" in job.description_text
    assert "Python" in job.description_text
    # html_to_text strips inline tags
    assert "<b>" not in job.description_text


def test_job_from_payload_falls_back_to_path_id():
    entry = {
        "title": "No bullet fields",
        "externalPath": "/job/Berlin/Some-Title_99999",
        "locationsText": "Berlin",
    }
    job = workday._job_from_payload(entry, tenant="acme", wd=1, site="Careers")
    assert job.source_job_id == "99999"
    assert job.dedupe_key == "workday::99999"


# ---------- fetch_company pagination ---------- #


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


def test_fetch_company_paginates(monkeypatch):
    page1 = json.loads((FIX / "workday_jobs_page1.json").read_text())
    page2 = json.loads((FIX / "workday_jobs_page2.json").read_text())
    calls: list[tuple[str, dict]] = []

    def fake_post(url: str, *, json: dict, headers: dict | None = None) -> _FakeResponse:
        calls.append((url, json))
        offset = json["offset"]
        if offset == 0:
            return _FakeResponse(page1)
        if offset == 2:
            return _FakeResponse(page2)
        return _FakeResponse({"total": page1["total"], "jobPostings": []})

    monkeypatch.setattr(workday, "polite_post", fake_post)

    jobs = workday.fetch_company("zuehlke", "External", 3, page_size=2)

    assert len(jobs) == 3
    titles = [j.title for j in jobs]
    assert titles == [
        "Senior Software Engineer",
        "Working Student Data Engineer",
        "Machine Learning Intern",
    ]
    # Two POSTs: offset=0 returns 2 entries, offset=2 returns 1 entry, then total reached.
    assert len(calls) == 2
    assert calls[0][1]["offset"] == 0
    assert calls[0][1]["limit"] == 2
    assert calls[1][1]["offset"] == 2
    # All postings populated dedupe_keys
    assert all(j.dedupe_key.startswith("workday::") for j in jobs)
    # Per project convention: bulk fetcher does not fetch per-job descriptions.
    assert all(j.description_text == "" for j in jobs)


def test_fetch_company_passes_search_and_facets(monkeypatch):
    """search_text and applied_facets must end up in the POST body verbatim."""
    captured: list[dict] = []

    def fake_post(url: str, *, json: dict, headers: dict | None = None):
        captured.append(json)
        return _FakeResponse({"total": 0, "jobPostings": []})

    monkeypatch.setattr(workday, "polite_post", fake_post)
    workday.fetch_company(
        "ag", "Airbus", 3,
        search_text="working student",
        applied_facets={"locations": ["abc-123"]},
        page_size=20,
    )
    assert captured == [{
        "limit": 20,
        "offset": 0,
        "searchText": "working student",
        "appliedFacets": {"locations": ["abc-123"]},
    }]


def test_fetch_company_filtered_runs_each_search_and_dedupes(monkeypatch):
    """One POST per search term, results deduped by `dedupe_key`."""
    page_intern = {
        "total": 1,
        "jobPostings": [
            {
                "title": "Software Engineer Intern",
                "externalPath": "/job/Munich/SWE-Intern_R1",
                "locationsText": "Munich",
                "bulletFields": ["R1"],
            }
        ],
    }
    page_engineer = {
        "total": 2,
        "jobPostings": [
            # Duplicate of the intern result above — same bullet/path.
            {
                "title": "Software Engineer Intern",
                "externalPath": "/job/Munich/SWE-Intern_R1",
                "locationsText": "Munich",
                "bulletFields": ["R1"],
            },
            {
                "title": "Senior Engineer",
                "externalPath": "/job/Munich/Senior-Engineer_R2",
                "locationsText": "Munich",
                "bulletFields": ["R2"],
            },
        ],
    }
    posts: list[dict] = []

    def fake_post(url: str, *, json: dict, headers: dict | None = None):
        posts.append(json)
        if json["searchText"] == "intern":
            return _FakeResponse(page_intern)
        if json["searchText"] == "engineer":
            return _FakeResponse(page_engineer)
        return _FakeResponse({"total": 0, "jobPostings": []})

    monkeypatch.setattr(workday, "polite_post", fake_post)
    jobs = workday.fetch_company_filtered(
        "ag", "Airbus", 3, searches=["intern", "engineer"],
    )

    titles = [j.title for j in jobs]
    # The duplicate R1 should not be added a second time.
    assert titles == ["Software Engineer Intern", "Senior Engineer"]
    # Two search passes, one POST each (each returned `total <= len(postings)`).
    assert [p["searchText"] for p in posts] == ["intern", "engineer"]


def test_fetch_company_filtered_empty_searches_fetches_all(monkeypatch):
    """`searches=None` or [] must do a single unfiltered pass."""
    posts: list[dict] = []

    def fake_post(url: str, *, json: dict, headers: dict | None = None):
        posts.append(json)
        return _FakeResponse({"total": 0, "jobPostings": []})

    monkeypatch.setattr(workday, "polite_post", fake_post)
    workday.fetch_company_filtered("ag", "Airbus", 3, searches=None)
    workday.fetch_company_filtered("ag", "Airbus", 3, searches=[])
    assert len(posts) == 2
    assert all(p["searchText"] == "" for p in posts)


def test_fetch_company_skips_dupes(monkeypatch):
    """If Workday returns the same posting on two pages, it appears once."""
    page = {
        "total": 4,
        "jobPostings": [
            {
                "title": "A",
                "externalPath": "/job/X/A_R1",
                "locationsText": "X",
                "bulletFields": ["R1"],
            },
            {
                "title": "B",
                "externalPath": "/job/X/B_R2",
                "locationsText": "X",
                "bulletFields": ["R2"],
            },
        ],
    }
    page_with_dupe = {
        "total": 4,
        "jobPostings": [
            {  # duplicate of R1
                "title": "A again",
                "externalPath": "/job/X/A_R1",
                "locationsText": "X",
                "bulletFields": ["R1"],
            },
            {
                "title": "C",
                "externalPath": "/job/X/C_R3",
                "locationsText": "X",
                "bulletFields": ["R3"],
            },
        ],
    }

    def fake_post(url: str, *, json: dict, headers: dict | None = None):
        return _FakeResponse(page if json["offset"] == 0 else page_with_dupe)

    monkeypatch.setattr(workday, "polite_post", fake_post)
    jobs = workday.fetch_company("acme", "Careers", 1, page_size=2)
    titles = [j.title for j in jobs]
    assert titles == ["A", "B", "C"]
