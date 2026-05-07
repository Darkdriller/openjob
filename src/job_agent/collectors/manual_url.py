"""Ingest a single job posting from any URL.

Strategy:
  1. If the URL matches a known ATS (Greenhouse / Lever / Ashby), delegate to
     the ATS-specific collector (uses official JSON endpoints, no scraping).
  2. Otherwise, fetch the page, extract title/company/location heuristically
     from common metadata (og:title, JSON-LD JobPosting, <h1>), and store the
     full visible text as `description_text`.
"""

from __future__ import annotations

import json
import re
import sqlite3
from urllib.parse import urlparse

from selectolax.parser import HTMLParser

from ..db import upsert_job
from ..models import Job
from . import ashby, greenhouse, lever
from .util import html_to_text, make_dedupe_key, safe_fetch


def _route_known_ats(url: str) -> tuple[str, str] | None:
    host = (urlparse(url).hostname or "").lower()
    if host.endswith("greenhouse.io") or "boards.greenhouse.io" in host:
        return ("greenhouse", url)
    if host.endswith("lever.co") or "jobs.lever.co" in host:
        return ("lever", url)
    if "ashbyhq.com" in host or "jobs.ashbyhq.com" in host:
        return ("ashby", url)
    return None


def _extract_jsonld_jobposting(html: str) -> dict | None:
    tree = HTMLParser(html)
    for node in tree.css('script[type="application/ld+json"]'):
        try:
            data = json.loads(node.text())
        except Exception:
            continue
        if isinstance(data, list):
            for d in data:
                if isinstance(d, dict) and d.get("@type") in ("JobPosting", ["JobPosting"]):
                    return d
        elif isinstance(data, dict):
            if data.get("@type") in ("JobPosting", ["JobPosting"]):
                return data
    return None


def _meta(html: str, prop: str) -> str:
    tree = HTMLParser(html)
    for sel in (f'meta[property="{prop}"]', f'meta[name="{prop}"]'):
        node = tree.css_first(sel)
        if node:
            return (node.attributes.get("content") or "").strip()
    return ""


def _first_h1(html: str) -> str:
    tree = HTMLParser(html)
    h = tree.css_first("h1")
    return (h.text() if h else "").strip()


def parse_generic_posting(url: str, html: str) -> Job:
    jsonld = _extract_jsonld_jobposting(html) or {}
    title = jsonld.get("title") or _meta(html, "og:title") or _first_h1(html) or "Untitled"
    company = ""
    if isinstance(jsonld.get("hiringOrganization"), dict):
        company = jsonld["hiringOrganization"].get("name", "")
    if not company:
        company = _meta(html, "og:site_name") or (urlparse(url).hostname or "unknown")
    location_text = ""
    loc = jsonld.get("jobLocation")
    if isinstance(loc, dict):
        addr = loc.get("address", {})
        if isinstance(addr, dict):
            parts = [addr.get("addressLocality"), addr.get("addressRegion"), addr.get("addressCountry")]
            location_text = ", ".join(p for p in parts if p)
    elif isinstance(loc, list):
        bits = []
        for entry in loc:
            addr = entry.get("address", {}) if isinstance(entry, dict) else {}
            if isinstance(addr, dict):
                bits.append(addr.get("addressLocality") or "")
        location_text = ", ".join(b for b in bits if b)
    if not location_text:
        location_text = _meta(html, "og:locality") or ""

    description_html = jsonld.get("description") or html
    description_text = html_to_text(description_html)
    remote_policy = "unknown"
    if jsonld.get("jobLocationType") == "TELECOMMUTE":
        remote_policy = "remote"
    elif re.search(r"\bremote\b", description_text.lower()):
        if re.search(r"\bhybrid\b", description_text.lower()):
            remote_policy = "hybrid"
        else:
            remote_policy = "remote"
    elif re.search(r"\bhybrid\b", description_text.lower()):
        remote_policy = "hybrid"
    elif re.search(r"\b(on[\s\-]?site|in[\s\-]?office)\b", description_text.lower()):
        remote_policy = "onsite"

    job = Job(
        source="manual_url",
        source_job_id=urlparse(url).path.strip("/").replace("/", "_") or url,
        title=title,
        company=company,
        location_text=location_text,
        remote_policy=remote_policy,
        url=url,
        description_text=description_text,
        requirements_text="",
    )
    job.dedupe_key = make_dedupe_key(source=job.source, source_job_id=job.source_job_id, url=url)
    return job


def ingest_url(conn: sqlite3.Connection, url: str) -> int:
    routed = _route_known_ats(url)
    if routed:
        kind = routed[0]
        if kind == "greenhouse":
            job = greenhouse.fetch_job(url)
        elif kind == "lever":
            job = lever.fetch_job(url)
        elif kind == "ashby":
            job = ashby.fetch_job(url)
        else:
            job = None
        if job is not None:
            return upsert_job(conn, job)

    res = safe_fetch(url)
    if not res.ok:
        raise RuntimeError(f"failed to fetch {url}: status={res.status} err={res.error}")
    job = parse_generic_posting(res.url, res.text)
    return upsert_job(conn, job)
