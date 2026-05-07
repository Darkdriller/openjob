"""Greenhouse collector.

Greenhouse exposes a public, unauthenticated job-board JSON API:

  - List endpoint:  https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true
  - Single job:     https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}

We accept either:
  - A board slug ("airbnb")
  - A direct job URL on boards.greenhouse.io
  - A "job_url" anywhere on a company's careers page that points at greenhouse
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

import httpx

from ..models import Job
from .util import html_to_text, make_dedupe_key, polite_get


_BOARD_RE = re.compile(r"boards(?:\.greenhouse|-api\.greenhouse)\.io/(?:v1/boards/)?([^/]+)/jobs/(\d+)")
_BOARD_ONLY_RE = re.compile(r"boards(?:\.greenhouse|-api\.greenhouse)\.io/(?:v1/boards/)?([^/?#]+)")


def parse_board_and_job_id(url: str) -> tuple[str, str | None]:
    m = _BOARD_RE.search(url)
    if m:
        return m.group(1), m.group(2)
    m2 = _BOARD_ONLY_RE.search(url)
    if m2:
        return m2.group(1), None
    raise ValueError(f"not a greenhouse url: {url}")


def _job_from_payload(payload: dict, board: str) -> Job:
    title = payload.get("title", "")
    location_text = (payload.get("location") or {}).get("name", "")
    description_text = html_to_text(payload.get("content", ""))
    remote_policy = "remote" if "remote" in location_text.lower() else "unknown"
    if "hybrid" in location_text.lower():
        remote_policy = "hybrid"
    company_name = (payload.get("company_name") or
                    (payload.get("metadata") or {}).get("company_name") or
                    board)
    job = Job(
        source="greenhouse",
        source_job_id=str(payload.get("id", "")),
        title=title,
        company=str(company_name),
        location_text=location_text,
        remote_policy=remote_policy,
        url=payload.get("absolute_url", ""),
        description_text=description_text,
        requirements_text="",
    )
    job.dedupe_key = make_dedupe_key(source=job.source, source_job_id=job.source_job_id, url=job.url)
    return job


def fetch_job(url: str) -> Job:
    board, job_id = parse_board_and_job_id(url)
    if not job_id:
        raise ValueError(f"greenhouse URL has no job id: {url}")
    api = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}?content=true"
    r = polite_get(api)
    r.raise_for_status()
    return _job_from_payload(r.json(), board)


def fetch_board(board: str) -> list[Job]:
    api = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true"
    r = polite_get(api)
    r.raise_for_status()
    out: list[Job] = []
    for entry in r.json().get("jobs", []):
        try:
            out.append(_job_from_payload(entry, board))
        except Exception:
            continue
    return out
