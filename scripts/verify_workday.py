#!/usr/bin/env python3
"""One-shot live verification for the Workday collector.

Hits every {tenant, wd, site} entry in config.yaml under targets.boards.workday,
fetches the full board (no per-job description fetch), and reports:

  - total postings on the board
  - postings dated within the last 7 days (best-effort, parsed from `postedOn`
    strings like "Posted Yesterday" / "Posted 3 Days Ago")
  - elapsed time per tenant

Run from repo root:  python scripts/verify_workday.py
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

# Make the src/ tree importable when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from job_agent.collectors import workday
from job_agent.config import load_config


_PARSE_AGE = re.compile(r"posted\s+(?:(\d+)\+?\s+(day|week|month|year)s?\s+ago|(today|yesterday))", re.I)


def days_since_posted(posted_on: str) -> int | None:
    """Best-effort age-in-days from Workday's `postedOn` string. None if unknown."""
    if not posted_on:
        return None
    m = _PARSE_AGE.search(posted_on)
    if not m:
        return None
    word = (m.group(3) or "").lower()
    if word == "today":
        return 0
    if word == "yesterday":
        return 1
    n = int(m.group(1))
    unit = m.group(2).lower()
    if unit == "day":
        return n
    if unit == "week":
        return n * 7
    if unit == "month":
        return n * 30
    if unit == "year":
        return n * 365
    return None


def main() -> int:
    cfg = load_config(Path("config.yaml"))
    entries = cfg.targets.boards.workday
    if not entries:
        print("No workday entries in config.yaml under targets.boards.workday.")
        return 1

    print(f"Verifying {len(entries)} Workday tenant(s)\n")
    grand_total = 0
    grand_week = 0
    grand_seconds = 0.0

    for entry in entries:
        tenant = entry.get("tenant")
        wd = int(entry.get("wd"))
        site = entry.get("site")
        label = f"{tenant}/wd{wd}/{site}"
        print(f"--- {label}")
        t0 = time.monotonic()
        try:
            jobs = workday.fetch_company(tenant, site, wd)
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}\n")
            continue
        elapsed = time.monotonic() - t0

        ages = [days_since_posted(j.posted_at) for j in jobs]
        this_week = sum(1 for a in ages if a is not None and a <= 7)
        unknown_age = sum(1 for a in ages if a is None)
        remote = sum(1 for j in jobs if j.remote_policy == "remote")

        grand_total += len(jobs)
        grand_week += this_week
        grand_seconds += elapsed

        print(f"  total postings      : {len(jobs)}")
        print(f"  posted within 7 days: {this_week}")
        print(f"  remote-flagged      : {remote}")
        print(f"  posted_at unparsable: {unknown_age}")
        print(f"  elapsed             : {elapsed:.1f}s\n")

        if jobs:
            sample = jobs[0]
            print(f"  sample: {sample.title!r} | {sample.location_text!r}")
            print(f"          {sample.url}")
            print(f"          posted={sample.posted_at!r}  dedupe={sample.dedupe_key}\n")

    print("=" * 60)
    print(f"GRAND TOTAL    : {grand_total} postings")
    print(f"WITHIN 7 DAYS  : {grand_week}")
    print(f"WALL TIME      : {grand_seconds:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
