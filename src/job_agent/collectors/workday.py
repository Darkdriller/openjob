"""Workday collector.

Workday powers a lot of big-industrial / pharma / financial careers sites in
Germany (Allianz, Bayer, BMW, Munich Re, Henkel, Zühlke, …). Their public
external-candidate UI is a SPA backed by an unauthenticated JSON API:

  POST https://{tenant}.wd{N}.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs
  Body: {"limit": 20, "offset": 0, "searchText": "", "appliedFacets": {}}

The response carries a `jobPostings` array (title, locationsText, externalPath,
bulletFields) plus a `total` count for pagination. For full descriptions:

  GET https://{tenant}.wd{N}.myworkdayjobs.com/wday/cxs/{tenant}/{site}{externalPath}

Public job URLs commonly look like:
  https://{tenant}.wd{N}.myworkdayjobs.com/{lang?}/{site}/job/{location}/{title}_{R12345}

Workday's data-center shard (`wd1`, `wd3`, `wd5`, …) cannot be derived from
the tenant slug — it must be observed from the URL or via Workday.config on
the tenant's external page (see `scripts/discover_boards_deep.py`).

Out of scope for v1:
- Authenticated / internal-only Workday tenants.
- Custom domains (e.g. careers.bayer.com) that proxy a Workday tenant — only
  the canonical *.myworkdayjobs.com URL is supported here.
"""

from __future__ import annotations

import re

from ..models import Job
from .util import html_to_text, make_dedupe_key, polite_get, polite_post


_URL_RE = re.compile(
    r"https?://([a-z0-9-]+)\.wd(\d+)\.myworkdayjobs\.com"
    r"/(?:[a-z]{2}-[A-Z]{2}/)?"
    r"([^/?#]+)"
    r"(?:/job/[^/]+/[^/?#]*?_([A-Za-z0-9][A-Za-z0-9_-]*))?",
    re.I,
)

# Pull a job ID off the trailing segment of a posting URL or externalPath.
# Workday posting URLs end in `<title-slug>_<id>`; `<id>` is typically a
# requisition like `R3000` or a numeric string.
_TRAILING_ID_RE = re.compile(r"_([A-Za-z0-9][A-Za-z0-9_-]*)$")

DEFAULT_PAGE_SIZE = 20


def parse_url(url: str) -> tuple[str, int, str, str | None]:
    """Return (tenant, wd_num, site, job_id_or_None) for a Workday URL."""
    m = _URL_RE.search(url)
    if not m:
        raise ValueError(f"not a workday url: {url}")
    tenant, wd, site, job_id = m.group(1), int(m.group(2)), m.group(3), m.group(4)
    return tenant.lower(), wd, site, job_id


def _base(tenant: str, wd: int) -> str:
    return f"https://{tenant}.wd{wd}.myworkdayjobs.com"


def _board_url(tenant: str, wd: int, site: str) -> str:
    return f"{_base(tenant, wd)}/wday/cxs/{tenant}/{site}/jobs"


def _detail_url(tenant: str, wd: int, site: str, external_path: str) -> str:
    # externalPath already starts with `/`, e.g. "/job/Munich/Senior_R3000".
    if not external_path.startswith("/"):
        external_path = "/" + external_path
    return f"{_base(tenant, wd)}/wday/cxs/{tenant}/{site}{external_path}"


def _public_url(tenant: str, wd: int, site: str, external_path: str) -> str:
    if not external_path.startswith("/"):
        external_path = "/" + external_path
    return f"{_base(tenant, wd)}/{site}{external_path}"


def _id_from_external_path(external_path: str) -> str:
    if not external_path:
        return ""
    tail = external_path.rstrip("/").rsplit("/", 1)[-1]
    m = _TRAILING_ID_RE.search(tail)
    return m.group(1) if m else tail


def _job_from_payload(
    payload: dict,
    *,
    tenant: str,
    wd: int,
    site: str,
    description_html: str = "",
) -> Job:
    """Build a Job from a Workday `jobPostings` entry.

    Pass `description_html` if you've already fetched the detail endpoint;
    otherwise the Job's description_text is left empty (cheap mode).
    """
    title = payload.get("title", "") or ""
    location_text = payload.get("locationsText", "") or ""
    if not location_text:
        locs = payload.get("locations") or []
        if isinstance(locs, list):
            parts = [
                (loc.get("descriptor") or loc.get("country") or "")
                for loc in locs if isinstance(loc, dict)
            ]
            location_text = ", ".join(p for p in parts if p)

    remote = "remote" if "remote" in location_text.lower() else "unknown"

    bullets = payload.get("bulletFields") or []
    bullet_id = bullets[0] if isinstance(bullets, list) and bullets else ""
    external_path = payload.get("externalPath", "") or ""
    job_id = str(bullet_id) or _id_from_external_path(external_path)

    job = Job(
        source="workday",
        source_job_id=job_id,
        title=title,
        company=tenant,
        location_text=location_text,
        remote_policy=remote,
        url=_public_url(tenant, wd, site, external_path) if external_path else "",
        description_text=html_to_text(description_html),
        requirements_text="",
        posted_at=payload.get("postedOn", "") or "",
    )
    job.dedupe_key = make_dedupe_key(
        source=job.source, source_job_id=job.source_job_id, url=job.url,
    )
    return job


def _fetch_description(tenant: str, wd: int, site: str, external_path: str) -> str:
    """Return the raw HTML description for a single posting (or "")."""
    if not external_path:
        return ""
    r = polite_get(_detail_url(tenant, wd, site, external_path))
    r.raise_for_status()
    body = r.json() or {}
    info = body.get("jobPostingInfo") or {}
    return info.get("jobDescription", "") or ""


def fetch_job(url: str) -> Job:
    """Fetch a single Workday posting by its public URL."""
    tenant, wd, site, job_id = parse_url(url)
    # Walk the board until we hit the posting whose externalPath matches the
    # tail of `url`, or whose bulletFields[0] matches `job_id`.
    target_tail = url.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0]
    offset = 0
    while True:
        r = polite_post(
            _board_url(tenant, wd, site),
            json={
                "limit": DEFAULT_PAGE_SIZE,
                "offset": offset,
                "searchText": "",
                "appliedFacets": {},
            },
        )
        r.raise_for_status()
        body = r.json() or {}
        postings = body.get("jobPostings") or []
        if not postings:
            break
        for entry in postings:
            ext = entry.get("externalPath", "") or ""
            bullets = entry.get("bulletFields") or []
            bid = str(bullets[0]) if bullets else ""
            if (
                (job_id and bid and bid == job_id)
                or (job_id and ext.endswith(f"_{job_id}"))
                or (target_tail and ext.endswith(target_tail))
            ):
                desc_html = _fetch_description(tenant, wd, site, ext)
                return _job_from_payload(
                    entry, tenant=tenant, wd=wd, site=site,
                    description_html=desc_html,
                )
        total = int(body.get("total") or 0)
        offset += len(postings)
        if offset >= total:
            break
    raise ValueError(f"workday job not found: {url}")


def fetch_company(
    tenant: str,
    site: str,
    wd: int,
    *,
    search_text: str = "",
    applied_facets: dict | None = None,
    with_descriptions: bool = False,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_results: int = 5000,
) -> list[Job]:
    """Fetch postings from a Workday tenant board.

    Pass `search_text` to narrow server-side (Workday does full-text search
    across title, description, and location). Pass `applied_facets` for
    Workday's facet filters (their keys/values are tenant-specific — fetch
    them via `/wday/cxs/{tenant}/{site}/facets` once per tenant).

    `with_descriptions=True` issues an extra GET per posting to populate
    description_text. Slow on large tenants — leave False for collection runs
    that only need title/location/url.

    `max_results` is a defensive cap to bound request volume on a tenant
    that misreports `total` or that the search filter doesn't narrow.
    """
    out: list[Job] = []
    offset = 0
    seen_paths: set[str] = set()
    facets = applied_facets or {}
    while offset < max_results:
        r = polite_post(
            _board_url(tenant, wd, site),
            json={
                "limit": page_size,
                "offset": offset,
                "searchText": search_text,
                "appliedFacets": facets,
            },
        )
        r.raise_for_status()
        body = r.json() or {}
        postings = body.get("jobPostings") or []
        if not postings:
            break
        for entry in postings:
            try:
                ext = entry.get("externalPath", "") or ""
                if ext and ext in seen_paths:
                    continue
                seen_paths.add(ext)
                desc_html = ""
                if with_descriptions:
                    try:
                        desc_html = _fetch_description(tenant, wd, site, ext)
                    except Exception:
                        desc_html = ""
                out.append(
                    _job_from_payload(
                        entry, tenant=tenant, wd=wd, site=site,
                        description_html=desc_html,
                    )
                )
            except Exception:
                continue
        total = int(body.get("total") or 0)
        offset += len(postings)
        if total and offset >= total:
            break
    return out


def fetch_company_filtered(
    tenant: str,
    site: str,
    wd: int,
    *,
    searches: list[str] | None = None,
    applied_facets: dict | None = None,
    with_descriptions: bool = False,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_results_per_search: int = 5000,
) -> list[Job]:
    """Run multiple Workday searches against a tenant and merge the results.

    Workday's `searchText` is OR-friendly within a query but a single string,
    so to express "intern OR working-student OR thesis" cleanly we run one
    request per term and dedupe by `dedupe_key`. An empty / missing
    `searches` list means "fetch the entire board" (one pass with no filter).
    """
    queries = searches or [""]
    out: list[Job] = []
    seen_keys: set[str] = set()
    for q in queries:
        jobs = fetch_company(
            tenant, site, wd,
            search_text=q,
            applied_facets=applied_facets,
            with_descriptions=with_descriptions,
            page_size=page_size,
            max_results=max_results_per_search,
        )
        for job in jobs:
            key = job.dedupe_key or job.url
            if key in seen_keys:
                continue
            seen_keys.add(key)
            out.append(job)
    return out
