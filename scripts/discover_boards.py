#!/usr/bin/env python3
"""Discover which target companies expose public Greenhouse / Lever / Ashby boards.

For each company we try a few slug variations against the three public ATS APIs
that the project already has collectors for. A 200 response with a parseable
job-list payload counts as a verified hit.

Companies running on Workday / SuccessFactors / custom portals will miss — that
is expected, and confirms which targets need a different strategy (aggregator
or browser scrape).

Usage:
  python scripts/discover_boards.py
  python scripts/discover_boards.py --yaml      # also print a YAML snippet
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from dataclasses import dataclass

import httpx


UA = "Mozilla/5.0 job-agent/0.1 board-discovery (+local research)"
TIMEOUT = 15.0
PER_REQUEST_DELAY_S = 0.25  # gentle pacing per request

GREENHOUSE_API = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
LEVER_API = "https://api.lever.co/v0/postings/{slug}?mode=json"
ASHBY_API = "https://api.ashbyhq.com/posting-api/job-board/{slug}"


# Manually curated candidates. Order matters — we try in the listed order and
# stop at the first hit per company.
COMPANIES: list[tuple[str, list[str]]] = [
    # --- AI-native / ML-focused
    ("DeepL", ["deepl"]),
    ("Aleph Alpha", ["alephalpha", "aleph-alpha"]),
    ("Helsing", ["helsing"]),
    ("Black Forest Labs", ["blackforestlabs", "black-forest-labs", "bfl"]),
    ("Parloa", ["parloa"]),
    ("Langdock", ["langdock"]),
    ("Jina AI", ["jinaai", "jina"]),
    ("Cohere", ["cohere"]),
    ("Hugging Face", ["huggingface"]),
    ("Mistral", ["mistral", "mistralai"]),
    ("Quantpi", ["quantpi"]),
    ("Spread AI", ["spreadai", "spread-ai"]),
    ("Konux", ["konux"]),
    ("Twaice", ["twaice"]),
    ("Merantix", ["merantix", "merantixmomentum"]),
    ("Nyonic", ["nyonic"]),

    # --- Fintech / banking / insurance
    ("N26", ["n26"]),
    ("Trade Republic", ["traderepublic", "trade-republic"]),
    ("Solaris", ["solarisbank", "solaris"]),
    ("Raisin", ["raisin"]),
    ("Scalable Capital", ["scalable", "scalablecapital", "scalable-capital"]),
    ("Mambu", ["mambu"]),
    ("Wefox", ["wefox"]),
    ("Allianz", ["allianz", "allianztechnology"]),
    ("Munich Re", ["munichre", "munich-re"]),
    ("Hannover Re", ["hannoverre"]),
    ("Deutsche Bank", ["deutschebank"]),
    ("Commerzbank", ["commerzbank"]),

    # --- Enterprise software / SaaS
    ("SAP", ["sap"]),
    ("Software AG", ["softwareag", "software-ag"]),
    ("TeamViewer", ["teamviewer"]),
    ("Celonis", ["celonis"]),
    ("Personio", ["personio"]),
    ("Datev", ["datev"]),
    ("Nemetschek", ["nemetschek"]),
    ("Atoss", ["atoss"]),
    ("Adesso", ["adesso"]),
    ("MaibornWolff", ["maibornwolff"]),
    ("inovex", ["inovex"]),
    ("codecentric", ["codecentric"]),
    ("TNG Technology Consulting", ["tng", "tngtech"]),
    ("Senacor", ["senacor"]),

    # --- E-commerce / consumer tech
    ("Zalando", ["zalando"]),
    ("About You", ["aboutyou", "about-you"]),
    ("Otto Group", ["otto", "ottogroup", "otto-group"]),
    ("Hermes", ["hermes", "hermesgermany"]),
    ("Lieferando", ["lieferando", "justeattakeaway", "just-eat-takeaway"]),
    ("HelloFresh", ["hellofresh"]),
    ("Delivery Hero", ["deliveryhero", "delivery-hero"]),
    ("FlixBus", ["flix", "flixbus", "flixmobility"]),
    ("GetYourGuide", ["getyourguide"]),
    ("Trivago", ["trivago"]),
    ("Idealo", ["idealo"]),
    ("Check24", ["check24"]),
    ("Verivox", ["verivox"]),
    ("Booking", ["booking", "bookingholdings"]),

    # --- AI/dev infrastructure already known good (sanity check)
    ("MongoDB", ["mongodb"]),
    ("GitLab", ["gitlab"]),
    ("Linear", ["linear"]),
    ("Supabase", ["supabase"]),
    ("Contentful", ["contentful"]),

    # --- Telecom / media / mobility
    ("Deutsche Telekom", ["deutschetelekom", "telekom", "tsystems", "t-systems"]),
    ("Vodafone", ["vodafone", "vodafonegermany"]),
    ("1&1", ["1and1", "ionos"]),
    ("Deutsche Bahn", ["deutschebahn", "deutsche-bahn", "dbsystel", "db"]),
    ("Lufthansa", ["lufthansa", "lufthansagroup", "lufthansasystems"]),
    ("Bertelsmann", ["bertelsmann", "rtl", "arvato"]),
    ("ProSiebenSat.1", ["prosiebensat1", "p7s1"]),
    ("Axel Springer", ["axelspringer", "axel-springer"]),

    # --- Healthcare / biotech / medtech
    ("BioNTech", ["biontech"]),
    ("CureVac", ["curevac"]),
    ("Qiagen", ["qiagen"]),
    ("Carl Zeiss", ["zeiss", "carlzeiss", "carl-zeiss"]),
    ("Sartorius", ["sartorius"]),
    ("Brainlab", ["brainlab"]),
    ("Dräger", ["draeger", "drager"]),
    ("Fresenius", ["fresenius"]),
    ("Beiersdorf", ["beiersdorf"]),

    # --- Defense & aerospace
    ("Quantum Systems", ["quantumsystems", "quantum-systems"]),
    ("ARX Robotics", ["arxrobotics", "arx-robotics", "arx"]),
    ("Hensoldt", ["hensoldt"]),
    ("Rheinmetall", ["rheinmetall"]),
    ("Diehl", ["diehl"]),
    ("MBDA", ["mbda"]),

    # --- Big industrial / engineering
    ("Siemens", ["siemens"]),
    ("Siemens Energy", ["siemensenergy", "siemens-energy"]),
    ("Siemens Healthineers", ["siemenshealthineers"]),
    ("Bosch", ["bosch", "robertbosch"]),
    ("ZF", ["zf", "zffriedrichshafen"]),
    ("Schaeffler", ["schaeffler"]),
    ("Continental", ["continental"]),
    ("Thyssenkrupp", ["thyssenkrupp"]),
    ("Airbus", ["airbus"]),
    ("MTU Aero Engines", ["mtu", "mtuaeroengines"]),
    ("Liebherr", ["liebherr"]),
    ("Trumpf", ["trumpf"]),
    ("Knorr-Bremse", ["knorrbremse", "knorr-bremse"]),
    ("Festo", ["festo"]),
    ("KUKA", ["kuka"]),
    ("Heidelberg Materials", ["heidelbergmaterials", "heidelbergcement"]),
    ("BASF", ["basf"]),
    ("Bayer", ["bayer"]),
    ("Merck KGaA", ["merck", "merckgroup", "merckkgaa"]),
    ("Evonik", ["evonik"]),
    ("Henkel", ["henkel"]),
    ("Wacker Chemie", ["wacker", "wackerchemie"]),
    ("Linde", ["linde"]),

    # --- Automotive
    ("Volkswagen", ["volkswagen", "vwgroup", "vw"]),
    ("CARIAD", ["cariad"]),
    ("BMW", ["bmw", "bmwgroup"]),
    ("Mercedes-Benz", ["mercedesbenz", "mercedes-benz", "daimler"]),
    ("Porsche", ["porsche", "porschedigital"]),
    ("Audi", ["audi"]),

    # --- Consultancies hiring SWE/DS
    ("Zühlke", ["zuhlke", "zuehlke"]),
    ("ThoughtWorks", ["thoughtworks"]),
    ("Capgemini", ["capgemini"]),
    ("Accenture", ["accenture"]),
    ("BCG X", ["bcgx", "bcg-x"]),
    ("McKinsey QuantumBlack", ["quantumblack", "mckinseyquantumblack"]),
]


@dataclass
class Hit:
    company: str
    ats: str
    slug: str
    job_count: int


def probe_greenhouse(client: httpx.Client, slug: str) -> int | None:
    try:
        r = client.get(GREENHOUSE_API.format(slug=slug))
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        data = r.json()
    except ValueError:
        return None
    jobs = data.get("jobs")
    if isinstance(jobs, list):
        return len(jobs)
    return None


def probe_lever(client: httpx.Client, slug: str) -> int | None:
    try:
        r = client.get(LEVER_API.format(slug=slug))
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        data = r.json()
    except ValueError:
        return None
    if isinstance(data, list):
        return len(data)
    return None


def probe_ashby(client: httpx.Client, slug: str) -> int | None:
    try:
        r = client.get(ASHBY_API.format(slug=slug))
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        data = r.json()
    except ValueError:
        return None
    jobs = data.get("jobs")
    if isinstance(jobs, list):
        return len(jobs)
    return None


PROBES = [
    ("greenhouse", probe_greenhouse),
    ("lever", probe_lever),
    ("ashby", probe_ashby),
]


def discover() -> tuple[list[Hit], list[str]]:
    hits: list[Hit] = []
    misses: list[str] = []
    headers = {"User-Agent": UA, "Accept": "application/json"}
    with httpx.Client(headers=headers, timeout=TIMEOUT, follow_redirects=True) as client:
        for company, candidate_slugs in COMPANIES:
            found: Hit | None = None
            for slug in candidate_slugs:
                for ats, probe in PROBES:
                    n = probe(client, slug)
                    time.sleep(PER_REQUEST_DELAY_S)
                    if n is not None:
                        found = Hit(company, ats, slug, n)
                        break
                if found:
                    break
            if found:
                hits.append(found)
                marker = "HIT "
                print(f"  {marker} {company:30s} -> {found.ats:10s} slug={found.slug:24s} jobs={found.job_count}")
            else:
                misses.append(company)
                print(f"  miss {company}")
    return hits, misses


def print_summary(hits: list[Hit], misses: list[str], emit_yaml: bool) -> None:
    by_ats: dict[str, list[Hit]] = defaultdict(list)
    for h in hits:
        by_ats[h.ats].append(h)

    print()
    print("=" * 72)
    print(f"HITS: {len(hits)}    MISSES: {len(misses)}")
    print("=" * 72)
    for ats in ("greenhouse", "lever", "ashby"):
        rows = sorted(by_ats.get(ats, []), key=lambda h: h.company.lower())
        print(f"\n[{ats}]  ({len(rows)} boards)")
        for h in rows:
            print(f"  - {h.slug:28s}  # {h.company} — {h.job_count} open")

    print(f"\n[no public ATS]  ({len(misses)} companies — likely Workday/SuccessFactors/custom)")
    for m in sorted(misses, key=str.lower):
        print(f"  - {m}")

    if emit_yaml:
        print()
        print("=" * 72)
        print("YAML snippet (paste under targets.boards in config.yaml):")
        print("=" * 72)
        for ats in ("greenhouse", "lever", "ashby"):
            rows = sorted(by_ats.get(ats, []), key=lambda h: h.company.lower())
            if not rows:
                continue
            print(f"    {ats}:")
            for h in rows:
                print(f"    - {h.slug:24s} # {h.company} — {h.job_count} open")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", action="store_true", help="also print a YAML snippet for config.yaml")
    args = ap.parse_args()

    hits, misses = discover()
    print_summary(hits, misses, emit_yaml=args.yaml)
    return 0


if __name__ == "__main__":
    sys.exit(main())
