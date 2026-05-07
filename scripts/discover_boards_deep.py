#!/usr/bin/env python3
"""Deep-pass slug discovery.

For companies that didn't match an obvious slug in discover_boards.py, fetch
their public careers pages and grep the response (and final URL after
redirects) for known ATS hostnames. Any extracted slug for Greenhouse / Lever /
Ashby is then validated via the public ATS API.

Other ATSes we don't have collectors for (Workable, SmartRecruiters, Workday,
Personio's own ATS, Recruitee) are reported informationally so we know what
other strategies the misses use.

Run after scripts/discover_boards.py.
"""

from __future__ import annotations

import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field

import httpx


BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36"
)
TIMEOUT = 20.0
PER_REQUEST_DELAY_S = 1.0


# (ats_name, regex). Each regex must capture the slug in group(1).
ATS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("greenhouse", re.compile(r"boards\.greenhouse\.io/(?:embed/job_board\?for=)?([a-z0-9][a-z0-9_-]+)", re.I)),
    ("greenhouse", re.compile(r"boards-api\.greenhouse\.io/v1/boards/([a-z0-9][a-z0-9_-]+)", re.I)),
    ("greenhouse", re.compile(r"job-boards\.greenhouse\.io/([a-z0-9][a-z0-9_-]+)", re.I)),
    ("lever", re.compile(r"jobs\.lever\.co/([a-z0-9][a-z0-9_-]+)", re.I)),
    ("lever", re.compile(r"api\.lever\.co/v0/postings/([a-z0-9][a-z0-9_-]+)", re.I)),
    ("ashby", re.compile(r"jobs\.ashbyhq\.com/([a-z0-9][a-z0-9_-]+)", re.I)),
    ("ashby", re.compile(r"api\.ashbyhq\.com/posting-api/job-board/([a-z0-9][a-z0-9_-]+)", re.I)),
    # Informational — no collector yet
    ("workable", re.compile(r"apply\.workable\.com/([a-z0-9][a-z0-9_-]+)", re.I)),
    ("smartrecruiters", re.compile(r"jobs\.smartrecruiters\.com/([a-z0-9][a-z0-9_-]+)", re.I)),
    ("workday", re.compile(r"([a-z0-9][a-z0-9_-]+)\.wd\d+\.myworkdayjobs\.com", re.I)),
    ("personio", re.compile(r"([a-z0-9][a-z0-9_-]+)\.jobs\.personio\.(?:com|de)", re.I)),
    ("recruitee", re.compile(r"([a-z0-9][a-z0-9_-]+)\.recruitee\.com", re.I)),
    ("teamtailor", re.compile(r"([a-z0-9][a-z0-9_-]+)\.teamtailor\.com", re.I)),
]

COLLECTOR_BACKED = {"greenhouse", "lever", "ashby"}

# Workday: capture (tenant, wd-num, site) from a full *.myworkdayjobs.com URL.
# The basic ATS_PATTERNS regex only captures the tenant; this one is run
# additionally so we can surface the full triple needed to populate
# `targets.boards.workday` in config.yaml.
WORKDAY_FULL_RE = re.compile(
    r"https?://([a-z0-9][a-z0-9_-]+)\.wd(\d+)\.myworkdayjobs\.com"
    r"/(?:[a-z]{2}-[A-Z]{2}/)?"
    r"([A-Za-z0-9_-]+)",
    re.I,
)

GREENHOUSE_API = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
LEVER_API = "https://api.lever.co/v0/postings/{slug}?mode=json"
ASHBY_API = "https://api.ashbyhq.com/posting-api/job-board/{slug}"


# Companies to deep-probe, with careers URLs to try in order.
CANDIDATES: list[tuple[str, list[str]]] = [
    # AI/ML startups
    ("Hugging Face", ["https://huggingface.co/jobs", "https://apply.workable.com/huggingface/"]),
    ("Jina AI", ["https://jina.ai/careers/", "https://jina.ai/about/"]),
    ("Quantpi", ["https://www.quantpi.com/careers", "https://www.quantpi.com/about"]),
    ("Spread AI", ["https://www.spread-ai.com/careers", "https://www.spreadgroup.com/careers"]),
    ("Twaice", ["https://www.twaice.com/careers", "https://twaice.com/about"]),
    ("Merantix", ["https://merantix.com/careers", "https://www.merantix.com/jobs"]),
    ("Nyonic", ["https://nyonic.com/careers", "https://nyonic.com/"]),

    # Fintech/SaaS
    ("Personio", ["https://www.personio.com/careers/", "https://www.personio.de/karriere/"]),
    ("Wefox", ["https://www.wefox.com/en/careers", "https://wefox.com/en/careers"]),
    ("Scalable Capital", ["https://scalablecapital.com/en-de/careers", "https://de.scalable.capital/karriere"]),
    ("Mambu", ["https://www.mambu.com/careers", "https://mambu.com/careers"]),
    ("Allianz", ["https://careers.allianz.com/", "https://www.allianz.com/en/careers.html"]),
    ("Munich Re", ["https://www.munichre.com/en/careers.html", "https://careers.munichre.com/"]),
    ("Hannover Re", ["https://www.hannover-re.com/100201/careers"]),

    # Enterprise / SaaS DE
    ("SAP", ["https://jobs.sap.com/", "https://www.sap.com/about/careers.html"]),
    ("Software AG", ["https://www.softwareag.com/en_corporate/company/careers.html"]),
    ("TeamViewer", ["https://www.teamviewer.com/en/careers/"]),
    ("Datev", ["https://www.datev.de/web/de/karriere/datev-als-arbeitgeber/"]),
    ("Nemetschek", ["https://career.nemetschek.com/", "https://www.nemetschek.com/en/career"]),
    ("Atoss", ["https://www.atoss.com/en/career"]),

    # Consultancies / dev shops
    ("Zühlke", ["https://www.zuehlke.com/en/careers", "https://www.zuehlke.com/de/karriere"]),
    ("MaibornWolff", ["https://www.maibornwolff.de/karriere/", "https://www.maibornwolff.com/career/"]),
    ("inovex", ["https://www.inovex.de/de/karriere/", "https://www.inovex.de/jobs/"]),
    ("codecentric", ["https://www.codecentric.de/karriere"]),
    ("TNG Technology Consulting", ["https://www.tngtech.com/de/karriere/", "https://www.tngtech.com/en/career/"]),
    ("Senacor", ["https://www.senacor.com/karriere"]),
    ("Adesso", ["https://www.adesso.de/de/karriere/index.jsp"]),
    ("Capgemini", ["https://www.capgemini.com/careers/"]),
    ("Accenture", ["https://www.accenture.com/de-de/careers"]),
    ("BCG X", ["https://www.bcg.com/x/careers"]),
    ("McKinsey QuantumBlack", ["https://www.mckinsey.com/careers/search-jobs"]),

    # E-commerce / consumer
    ("Zalando", ["https://jobs.zalando.com/en/", "https://corporate.zalando.com/en/careers"]),
    ("About You", ["https://corporate.aboutyou.com/en/career", "https://career.aboutyou.com/"]),
    ("Otto Group", ["https://www.ottogroup.com/de/karriere/", "https://www.otto.de/jobs"]),
    ("Hermes", ["https://www.hermesworld.com/en/career/"]),
    ("Lieferando", ["https://careers.lieferando.de/", "https://careers.justeattakeaway.com/"]),
    ("Delivery Hero", ["https://careers.deliveryhero.com/global/en/", "https://www.deliveryhero.com/careers/"]),
    ("Idealo", ["https://www.idealo-jobs.com/", "https://www.idealo.de/jobs"]),
    ("Check24", ["https://jobs.check24.de/"]),
    ("Verivox", ["https://www.verivox.de/jobs/"]),
    ("Booking", ["https://careers.booking.com/"]),

    # Telecom / media
    ("Deutsche Telekom", ["https://www.telekom.com/en/careers"]),
    ("Vodafone", ["https://careers.vodafone.com/"]),
    ("Deutsche Bahn", ["https://www.deutschebahn.com/en/career", "https://karriere.deutschebahn.com/"]),
    ("Lufthansa", ["https://www.be-lufthansa.com/en/"]),
    ("Bertelsmann", ["https://createyourowncareer.bertelsmann.com/"]),
    ("ProSiebenSat.1", ["https://prosiebensat1careers.com/"]),
    ("Axel Springer", ["https://www.axelspringer.com/en/careers"]),

    # Healthcare / biotech
    ("BioNTech", ["https://www.biontech.com/int/en/home/careers.html"]),
    ("CureVac", ["https://www.curevac.com/en/career/"]),
    ("Qiagen", ["https://careers.qiagen.com/"]),
    ("Sartorius", ["https://www.sartorius.com/en/careers"]),
    ("Brainlab", ["https://www.brainlab.com/career/"]),
    ("Fresenius", ["https://www.fresenius.com/career"]),
    ("Beiersdorf", ["https://www.beiersdorf.com/careers/overview"]),

    # Defense
    ("Quantum Systems", ["https://quantum-systems.com/career/"]),
    ("ARX Robotics", ["https://arxrobotics.com/careers", "https://www.arxrobotics.com/"]),
    ("Hensoldt", ["https://www.hensoldt.net/karriere/", "https://www.hensoldt.net/careers/"]),
    ("Rheinmetall", ["https://www.rheinmetall.com/de/karriere/"]),
    ("Diehl", ["https://www.diehl.com/group/de/karriere/"]),

    # Big industrial — likely Workday but flag anyway
    ("Siemens", ["https://jobs.siemens.com/careers"]),
    ("Bosch", ["https://www.bosch.com/careers/"]),
    ("Continental", ["https://www.continental.com/en/career/"]),
    ("Airbus", ["https://www.airbus.com/en/careers"]),
    ("BASF", ["https://www.basf.com/global/en/careers.html"]),
    ("Bayer", ["https://career.bayer.com/en/jobs"]),
    ("Volkswagen", ["https://www.volkswagen-group.com/en/career-15581"]),
    ("BMW", ["https://www.bmwgroup.jobs/"]),
    ("Mercedes-Benz", ["https://group.mercedes-benz.com/careers/"]),
    ("Porsche", ["https://www.porsche.com/germany/aboutporsche/jobs/"]),
]


@dataclass
class Finding:
    company: str
    ats: str
    slug: str
    source_url: str  # which careers URL revealed it
    job_count: int | None = None  # populated only for Greenhouse/Lever/Ashby
    # Populated only for Workday: the (wd-shard, site) needed to query the
    # tenant. Empty otherwise.
    wd_num: int | None = None
    site: str = ""


@dataclass
class FetchOutcome:
    url: str
    final_url: str = ""
    status: int = 0
    body: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == 200 and bool(self.body)


def fetch(client: httpx.Client, url: str) -> FetchOutcome:
    try:
        r = client.get(url)
        return FetchOutcome(url=url, final_url=str(r.url), status=r.status_code, body=r.text)
    except httpx.HTTPError as e:
        return FetchOutcome(url=url, error=f"{type(e).__name__}: {e}")


def extract_findings(company: str, fo: FetchOutcome) -> list[tuple[str, str]]:
    """Return list of (ats, slug) found in body or final URL."""
    haystack = fo.body + "\n" + fo.final_url
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for ats, pat in ATS_PATTERNS:
        for m in pat.finditer(haystack):
            slug = m.group(1).lower().strip("-_")
            # Avoid common false-positive captures
            if slug in {"embed", "v1", "boards", "posting-api", "v0", "postings", "job-board"}:
                continue
            key = (ats, slug)
            if key in seen:
                continue
            seen.add(key)
            out.append(key)
    return out


def extract_workday_triples(fo: FetchOutcome) -> list[tuple[str, int, str]]:
    """Return list of (tenant, wd_num, site) found anywhere in body or URL.

    Workday tenants need all three to query the cxs API, so the lone tenant
    slug captured by `extract_findings` isn't enough on its own.
    """
    haystack = fo.body + "\n" + fo.final_url
    seen: set[tuple[str, int, str]] = set()
    out: list[tuple[str, int, str]] = []
    for m in WORKDAY_FULL_RE.finditer(haystack):
        tenant = m.group(1).lower().strip("-_")
        try:
            wd = int(m.group(2))
        except ValueError:
            continue
        site = m.group(3)
        # The first path segment after the host can be a language tag (handled
        # in the regex) or a fixed Workday URL prefix that isn't actually the
        # candidate site. Filter the obvious false positives.
        if site.lower() in {"wday", "static", "assets", "global"}:
            continue
        key = (tenant, wd, site)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def validate(client: httpx.Client, ats: str, slug: str) -> int | None:
    """Return job count if board exists for this ATS, else None."""
    if ats == "greenhouse":
        url = GREENHOUSE_API.format(slug=slug)
    elif ats == "lever":
        url = LEVER_API.format(slug=slug)
    elif ats == "ashby":
        url = ASHBY_API.format(slug=slug)
    else:
        return None
    try:
        r = client.get(url, headers={"User-Agent": BROWSER_UA, "Accept": "application/json"})
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        data = r.json()
    except ValueError:
        return None
    if ats == "lever":
        return len(data) if isinstance(data, list) else None
    jobs = data.get("jobs") if isinstance(data, dict) else None
    return len(jobs) if isinstance(jobs, list) else None


def is_cloudflare_block(fo: FetchOutcome) -> bool:
    if fo.status in (403, 503) and "cloudflare" in fo.body.lower():
        return True
    if "Attention Required! | Cloudflare" in fo.body:
        return True
    return False


def main() -> int:
    findings: list[Finding] = []
    informational: list[Finding] = []
    blocked: list[str] = []
    truly_missed: list[str] = []

    headers = {
        "User-Agent": BROWSER_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    with httpx.Client(headers=headers, timeout=TIMEOUT, follow_redirects=True) as client:
        for company, urls in CANDIDATES:
            company_findings: list[Finding] = []
            company_blocked = True  # set False if any URL succeeded
            workday_triples: list[tuple[Finding, tuple[str, int, str]]] = []
            for url in urls:
                fo = fetch(client, url)
                time.sleep(PER_REQUEST_DELAY_S)
                if fo.ok:
                    company_blocked = False
                    for ats, slug in extract_findings(company, fo):
                        company_findings.append(Finding(company, ats, slug, fo.url))
                    for triple in extract_workday_triples(fo):
                        workday_triples.append(
                            (
                                Finding(
                                    company, "workday", triple[0], fo.url,
                                    wd_num=triple[1], site=triple[2],
                                ),
                                triple,
                            )
                        )
                elif not is_cloudflare_block(fo):
                    company_blocked = False  # genuine miss, not block

            # Replace any plain workday Findings with the fully qualified ones
            # so the report can show (tenant, wdN, site) instead of just slug.
            if workday_triples:
                company_findings = [
                    f for f in company_findings if f.ats != "workday"
                ] + [f for (f, _) in workday_triples]

            # Validate collector-backed findings
            kept: list[Finding] = []
            for f in company_findings:
                if f.ats in COLLECTOR_BACKED:
                    n = validate(client, f.ats, f.slug)
                    time.sleep(PER_REQUEST_DELAY_S)
                    if n is not None:
                        f.job_count = n
                        kept.append(f)
                else:
                    kept.append(f)

            if kept:
                # Dedupe (ats, slug). Workday findings are deduped by the full
                # (tenant, wd, site) triple so the same tenant on different
                # sites surfaces both rows.
                seen: set[tuple[str, ...]] = set()
                primary: list[Finding] = []
                for f in kept:
                    key: tuple[str, ...]
                    if f.ats == "workday" and f.wd_num is not None:
                        key = ("workday", f.slug, str(f.wd_num), f.site)
                    else:
                        key = (f.ats, f.slug)
                    if key in seen:
                        continue
                    seen.add(key)
                    primary.append(f)

                hard = [f for f in primary if f.ats in COLLECTOR_BACKED]
                soft = [f for f in primary if f.ats not in COLLECTOR_BACKED]
                findings.extend(hard)
                informational.extend(soft)

                tag_parts = []
                for f in primary:
                    if f.ats == "workday" and f.wd_num is not None:
                        tag_parts.append(f"workday={f.slug}/wd{f.wd_num}/{f.site}")
                    else:
                        tag = f"{f.ats}={f.slug}"
                        if f.job_count is not None:
                            tag += f"({f.job_count})"
                        tag_parts.append(tag)
                print(f"  HIT  {company:30s} -> {', '.join(tag_parts)}")
            elif company_blocked:
                blocked.append(company)
                print(f"  BLK  {company:30s} (cloudflare/403)")
            else:
                truly_missed.append(company)
                print(f"  miss {company}")

    print()
    print("=" * 72)
    print(f"COLLECTOR-BACKED HITS: {len(findings)}")
    print(f"INFORMATIONAL HITS  : {len(informational)} (Workable / SmartRecruiters / Workday / etc.)")
    print(f"CLOUDFLARE-BLOCKED  : {len(blocked)}")
    print(f"TRULY MISSED        : {len(truly_missed)}")
    print("=" * 72)

    by_ats: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        by_ats[f.ats].append(f)
    for ats in ("greenhouse", "lever", "ashby"):
        rows = sorted(by_ats.get(ats, []), key=lambda x: x.company.lower())
        print(f"\n[{ats}]  ({len(rows)} new boards)")
        for f in rows:
            print(f"  - {f.slug:24s} # {f.company} — {f.job_count} open  (via {f.source_url})")

    by_other: dict[str, list[Finding]] = defaultdict(list)
    for f in informational:
        by_other[f.ats].append(f)
    for ats in sorted(by_other):
        rows = sorted(by_other[ats], key=lambda x: x.company.lower())
        if ats == "workday":
            print(f"\n[workday — paste into config.yaml under targets.boards.workday]  ({len(rows)} found)")
            for f in rows:
                if f.wd_num is not None and f.site:
                    print(
                        f"  - tenant: {f.slug:24s}  # {f.company}\n"
                        f"    wd: {f.wd_num}\n"
                        f"    site: {f.site}"
                    )
                else:
                    print(f"  - {f.company:30s} slug={f.slug}  (need wd-num and site — visit {f.source_url})")
        else:
            print(f"\n[{ats} — informational, no collector]  ({len(rows)} found)")
            for f in rows:
                print(f"  - {f.company:30s} slug={f.slug}")

    if blocked:
        print(f"\n[cloudflare-blocked]  ({len(blocked)})")
        for c in blocked:
            print(f"  - {c}")
    if truly_missed:
        print(f"\n[truly missed]  ({len(truly_missed)})")
        for c in truly_missed:
            print(f"  - {c}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
