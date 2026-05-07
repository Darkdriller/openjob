"""Lever collector.

Lever exposes a public JSON endpoint:

  - List:    https://api.lever.co/v0/postings/{company}?mode=json
  - Single:  https://api.lever.co/v0/postings/{company}/{posting_id}?mode=json

Job URLs are commonly https://jobs.lever.co/{company}/{posting_id}
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

import httpx

from ..models import Job
from .util import html_to_text, make_dedupe_key, polite_get


_URL_RE = re.compile(r"jobs\.lever\.co/([^/]+)/([0-9a-f\-]{8,})", re.I)
_API_RE = re.compile(r"api\.lever\.co/v0/postings/([^/]+)/([0-9a-f\-]{8,})", re.I)


def parse_company_and_posting_id(url: str) -> tuple[str, str | None]:
    m = _URL_RE.search(url) or _API_RE.search(url)
    if m:
        return m.group(1), m.group(2)
    parsed = urlparse(url)
    if parsed.hostname and "lever.co" in parsed.hostname:
        # Probably company-only URL: https://jobs.lever.co/foo
        parts = [p for p in parsed.path.split("/") if p]
        if parts:
            return parts[0], None
    raise ValueError(f"not a lever url: {url}")


def _job_from_payload(payload: dict, company_slug: str) -> Job:
    title = payload.get("text", "")
    cats = payload.get("categories") or {}
    location_text = cats.get("location", "")
    workplace = (cats.get("commitment") or "").lower()
    remote = "unknown"
    work_type = (payload.get("workplaceType") or "").lower()
    if work_type in {"remote", "hybrid", "on-site", "onsite"}:
        remote = "onsite" if work_type in {"on-site", "onsite"} else work_type
    elif "remote" in location_text.lower():
        remote = "remote"
    desc_html = payload.get("descriptionHtml") or payload.get("description") or ""
    additional_html = payload.get("additionalHtml") or payload.get("additional") or ""
    description_text = html_to_text(desc_html + "\n" + additional_html)
    requirements = ""
    for grp in payload.get("lists") or []:
        if not isinstance(grp, dict):
            continue
        if "requirements" in (grp.get("text", "") or "").lower():
            requirements = html_to_text(grp.get("content", "") or "")
            break
    company_name = company_slug
    job = Job(
        source="lever",
        source_job_id=str(payload.get("id", "")),
        title=title,
        company=company_name,
        location_text=location_text,
        remote_policy=remote,
        url=payload.get("hostedUrl") or payload.get("applyUrl") or "",
        description_text=description_text,
        requirements_text=requirements,
    )
    job.dedupe_key = make_dedupe_key(source=job.source, source_job_id=job.source_job_id, url=job.url)
    return job


def fetch_job(url: str) -> Job:
    company, posting_id = parse_company_and_posting_id(url)
    if not posting_id:
        raise ValueError(f"lever URL has no posting id: {url}")
    api = f"https://api.lever.co/v0/postings/{company}/{posting_id}?mode=json"
    r = polite_get(api)
    r.raise_for_status()
    return _job_from_payload(r.json(), company)


def fetch_company(company: str) -> list[Job]:
    api = f"https://api.lever.co/v0/postings/{company}?mode=json"
    r = polite_get(api)
    r.raise_for_status()
    out: list[Job] = []
    for entry in r.json():
        try:
            out.append(_job_from_payload(entry, company))
        except Exception:
            continue
    return out
