"""Ashby collector.

Ashby exposes a public job-board JSON API:

  https://api.ashbyhq.com/posting-api/job-board/{org}?includeCompensation=true

Job URLs commonly look like:
  https://jobs.ashbyhq.com/{org}/{job_id}
"""

from __future__ import annotations

import re

from ..models import Job
from .util import html_to_text, make_dedupe_key, polite_get


_URL_RE = re.compile(r"jobs\.ashbyhq\.com/([^/]+)/([0-9a-f\-]{6,})", re.I)


def parse_org_and_id(url: str) -> tuple[str, str | None]:
    m = _URL_RE.search(url)
    if m:
        return m.group(1), m.group(2)
    raise ValueError(f"not an ashby url: {url}")


def _job_from_payload(payload: dict, org: str) -> Job:
    title = payload.get("title", "")
    location_text = payload.get("location", "") or ""
    if not location_text:
        addr = payload.get("address") or {}
        if isinstance(addr, dict):
            location_text = addr.get("postalAddress", "") or addr.get("city", "") or ""
    workplace = (payload.get("workplaceType") or "").lower()
    remote = workplace if workplace in {"remote", "hybrid", "onsite"} else "unknown"
    description_text = html_to_text(payload.get("descriptionHtml", "") or payload.get("description", ""))
    job = Job(
        source="ashby",
        source_job_id=str(payload.get("id", "")),
        title=title,
        company=org,
        location_text=location_text,
        remote_policy=remote,
        url=payload.get("jobUrl", ""),
        description_text=description_text,
        requirements_text="",
    )
    job.dedupe_key = make_dedupe_key(source=job.source, source_job_id=job.source_job_id, url=job.url)
    return job


def fetch_job(url: str) -> Job:
    org, job_id = parse_org_and_id(url)
    api = f"https://api.ashbyhq.com/posting-api/job-board/{org}?includeCompensation=true"
    r = polite_get(api)
    r.raise_for_status()
    for entry in r.json().get("jobs", []):
        if str(entry.get("id")) == job_id:
            return _job_from_payload(entry, org)
    raise ValueError(f"ashby job {job_id} not found in board for org={org}")


def fetch_org(org: str) -> list[Job]:
    api = f"https://api.ashbyhq.com/posting-api/job-board/{org}?includeCompensation=true"
    r = polite_get(api)
    r.raise_for_status()
    out: list[Job] = []
    for entry in r.json().get("jobs", []):
        try:
            out.append(_job_from_payload(entry, org))
        except Exception:
            continue
    return out
