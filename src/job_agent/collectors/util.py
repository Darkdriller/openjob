"""Shared collector helpers: HTTP, polite delays, dedupe key, html-to-text."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass

import httpx
from selectolax.parser import HTMLParser


USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Apple Silicon) job-agent/0.1 "
    "(+local zero-cost research; respects robots.txt)"
)
DEFAULT_TIMEOUT = 20.0
POLITE_DELAY_S = 1.0


_last_fetch_ts: dict[str, float] = {}


def polite_get(url: str, *, headers: dict | None = None) -> httpx.Response:
    """GET with a per-host minimum delay between requests."""
    host = httpx.URL(url).host
    now = time.monotonic()
    last = _last_fetch_ts.get(host, 0.0)
    wait = POLITE_DELAY_S - (now - last)
    if wait > 0:
        time.sleep(wait)
    _last_fetch_ts[host] = time.monotonic()
    h = {"User-Agent": USER_AGENT}
    if headers:
        h.update(headers)
    return httpx.get(url, headers=h, timeout=DEFAULT_TIMEOUT, follow_redirects=True)


def polite_post(url: str, *, json: dict, headers: dict | None = None) -> httpx.Response:
    """POST a JSON body, sharing the per-host throttle used by `polite_get`."""
    host = httpx.URL(url).host
    now = time.monotonic()
    last = _last_fetch_ts.get(host, 0.0)
    wait = POLITE_DELAY_S - (now - last)
    if wait > 0:
        time.sleep(wait)
    _last_fetch_ts[host] = time.monotonic()
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        h.update(headers)
    return httpx.post(url, json=json, headers=h, timeout=DEFAULT_TIMEOUT, follow_redirects=True)


def html_to_text(html: str) -> str:
    """Extract visible text from HTML and collapse whitespace."""
    if not html:
        return ""
    tree = HTMLParser(html)
    for tag in tree.css("script, style, noscript, svg"):
        tag.decompose()
    text = tree.text(separator="\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_dedupe_key(*, source: str, source_job_id: str, url: str = "") -> str:
    """A stable dedupe key. Prefer (source, source_job_id); fall back to URL."""
    if source and source_job_id:
        return f"{source}::{source_job_id}"
    h = hashlib.sha256((url or "").encode()).hexdigest()[:16]
    return f"{source or 'unknown'}::sha::{h}"


@dataclass
class FetchResult:
    ok: bool
    url: str
    status: int
    text: str
    error: str = ""


def safe_fetch(url: str) -> FetchResult:
    try:
        r = polite_get(url)
        return FetchResult(
            ok=r.status_code == 200, url=str(r.url),
            status=r.status_code, text=r.text,
        )
    except Exception as e:
        return FetchResult(ok=False, url=url, status=0, text="", error=str(e))
