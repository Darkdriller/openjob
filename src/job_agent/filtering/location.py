"""Location and remote-policy filtering.

Inputs:
  - A `Job` with a `location_text`, `remote_policy`, and (optionally) parsed
    `country` / `city`.
  - The user's `Config` with `user.city`, `user.country`, `user.onsite_radius_km`,
    `user.eu_remote_allowed`.

Output:
  - One of: "pass" | "review" | "reject" | "unknown".

Decision table:

  remote_policy = "remote":
    - if explicitly worldwide/anywhere -> pass
    - if EU-only and user country is in EU and eu_remote_allowed -> pass
    - if user's country is mentioned -> pass
    - if a *different* country is mentioned -> review (often gets relaxed)
    - else -> review

  remote_policy in ("hybrid", "onsite"):
    - if location is in user's city or within `onsite_radius_km` km -> pass
    - if location is in user's country but far away -> reject
    - if location is in another country -> reject
    - if unparseable -> review

  remote_policy = "unknown":
    - run both branches and take the more permissive (e.g. if location says
      "Munich" and user is in Munich -> pass)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ..config import Config
from ..models import Job


# A small, manually curated city -> (lat, lon) table covering the user's
# current city and the most common EU tech hubs the agent will encounter.
# Distances are approximate; we use these only to decide pass/reject for
# onsite/hybrid roles. Coordinates rounded to 0.1 deg.
_CITY_COORDS: dict[str, tuple[float, float]] = {
    # Germany
    "erlangen": (49.6, 11.0),
    "nuremberg": (49.5, 11.1),
    "nürnberg": (49.5, 11.1),
    "fürth": (49.5, 11.0),
    "munich": (48.1, 11.6),
    "münchen": (48.1, 11.6),
    "berlin": (52.5, 13.4),
    "hamburg": (53.6, 10.0),
    "frankfurt": (50.1, 8.7),
    "stuttgart": (48.8, 9.2),
    "cologne": (50.9, 7.0),
    "köln": (50.9, 7.0),
    "leipzig": (51.3, 12.4),
    "dresden": (51.0, 13.7),
    # Other EU tech hubs
    "amsterdam": (52.4, 4.9),
    "rotterdam": (51.9, 4.5),
    "paris": (48.9, 2.3),
    "lyon": (45.8, 4.8),
    "barcelona": (41.4, 2.2),
    "madrid": (40.4, -3.7),
    "lisbon": (38.7, -9.1),
    "porto": (41.1, -8.6),
    "stockholm": (59.3, 18.1),
    "copenhagen": (55.7, 12.6),
    "dublin": (53.3, -6.3),
    "warsaw": (52.2, 21.0),
    "kraków": (50.1, 19.9),
    "krakow": (50.1, 19.9),
    "vienna": (48.2, 16.4),
    "wien": (48.2, 16.4),
    "zurich": (47.4, 8.5),
    "zürich": (47.4, 8.5),
    "milan": (45.5, 9.2),
    "rome": (41.9, 12.5),
    "prague": (50.1, 14.4),
    "praha": (50.1, 14.4),
}

# EU-27 + EEA we treat as "EU remote allowed" if the user opts in.
_EU_COUNTRY_CODES = {
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR",
    "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK",
    "SI", "ES", "SE",
    # EEA
    "IS", "LI", "NO",
}

_COUNTRY_ALIASES: dict[str, str] = {
    "germany": "DE", "deutschland": "DE",
    "france": "FR", "spain": "ES", "italy": "IT", "netherlands": "NL",
    "portugal": "PT", "austria": "AT", "ireland": "IE", "poland": "PL",
    "sweden": "SE", "denmark": "DK", "finland": "FI", "norway": "NO",
    "switzerland": "CH", "united kingdom": "UK", "uk": "UK", "england": "UK",
    "united states": "US", "usa": "US", "u.s.": "US", "u.s.a.": "US",
    "india": "IN", "canada": "CA",
}

_REMOTE_PHRASES = (
    "remote", "fully remote", "100% remote", "remote-first", "work from anywhere",
    "anywhere in", "anywhere within",
)
_HYBRID_PHRASES = ("hybrid",)
_ONSITE_PHRASES = ("on-site", "onsite", "in-office", "in office")


@dataclass
class LocationVerdict:
    status: str       # 'pass' | 'review' | 'reject' | 'unknown'
    reason: str
    distance_km: float | None = None
    parsed_country: str | None = None


def _haversine(a: tuple[float, float], b: tuple[float, float]) -> float:
    R = 6371.0
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def _coords_for_city(name: str) -> tuple[float, float] | None:
    return _CITY_COORDS.get(name.strip().lower())


def _detect_country_iso(text: str) -> str | None:
    if not text:
        return None
    t = text.lower()
    # First try ISO-2 codes wrapped by word boundaries.
    m = re.search(r"\b([A-Z]{2})\b", text)
    if m and m.group(1) in {*_EU_COUNTRY_CODES, "US", "UK", "CA", "IN"}:
        return m.group(1)
    for alias, iso in _COUNTRY_ALIASES.items():
        if alias in t:
            return iso
    return None


def _is_remote_phrase(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in _REMOTE_PHRASES)


def _classify_remote_text(jd_text: str, location_text: str, user_country: str,
                          eu_remote_allowed: bool) -> LocationVerdict:
    """Decide pass/review/reject for a remote role.

    Worldwide/anywhere/global signals are only honoured if they appear in the
    location_text — NOT the description. Otherwise a JD that says "we're a
    global company headquartered in Bangalore" would falsely pass for a user
    in Germany.
    """
    loc_low = (location_text or "").lower()
    jd_low = (jd_text or "").lower()
    parsed_loc = _detect_country_iso(location_text)
    parsed_jd = _detect_country_iso(jd_text)

    # Worldwide signals — STRICT to location_text only.
    if any(w in loc_low for w in ("anywhere", "worldwide", "global", "any country")):
        return LocationVerdict("pass", "remote and worldwide/anywhere", None, parsed_loc)

    # User's country in location_text or as parsed country.
    if user_country and user_country.upper() in loc_low.upper().split():
        return LocationVerdict("pass", f"remote and includes user country {user_country}", None, parsed_loc)
    if parsed_loc == user_country.upper():
        return LocationVerdict("pass", f"remote in user's country ({user_country})", None, parsed_loc)

    # EU-remote allowed → pass if location explicitly mentions EU/Europe/EMEA
    # OR location_text parses to an EU country.
    if eu_remote_allowed and parsed_loc in _EU_COUNTRY_CODES:
        return LocationVerdict("pass", f"remote in EU ({parsed_loc}); user allows EU-remote", None, parsed_loc)
    if eu_remote_allowed and any(w in loc_low for w in ("eu ", "eu only", "europe", "emea")):
        return LocationVerdict("pass", "remote within EU/EMEA; user allows EU-remote", None, parsed_loc)

    # If the LOCATION clearly names a non-EU non-user country, reject.
    if parsed_loc and parsed_loc not in _EU_COUNTRY_CODES and parsed_loc != user_country.upper():
        return LocationVerdict("reject", f"remote in {parsed_loc}, outside user country and EU", None, parsed_loc)

    # Last resort — fall back to JD parse but only as 'review'.
    if parsed_jd and parsed_jd != user_country.upper() and parsed_jd not in _EU_COUNTRY_CODES:
        return LocationVerdict("review", f"location unclear; JD hints at {parsed_jd}", None, parsed_jd)
    return LocationVerdict("review", "remote scope unclear", None, parsed_loc or parsed_jd)


def classify_location(job: Job, cfg: Config) -> str:
    """Public entry point. Returns the location_status string."""
    return classify_location_verdict(job, cfg).status


def classify_location_verdict(job: Job, cfg: Config) -> LocationVerdict:
    user_city = (cfg.user.city or "").strip()
    user_country = (cfg.user.country or "").strip().upper()
    radius = cfg.user.onsite_radius_km or 25
    eu_remote = bool(cfg.user.eu_remote_allowed)
    text = f"{job.location_text or ''}".lower()
    desc = job.description_text or ""

    # First, normalize remote_policy from text if it was 'unknown'.
    remote_policy = (job.remote_policy or "unknown").lower()
    if remote_policy == "unknown":
        if any(p in text for p in _REMOTE_PHRASES) or _is_remote_phrase(desc):
            if any(p in text for p in _HYBRID_PHRASES):
                remote_policy = "hybrid"
            else:
                remote_policy = "remote"
        elif any(p in text for p in _HYBRID_PHRASES):
            remote_policy = "hybrid"
        elif any(p in text for p in _ONSITE_PHRASES):
            remote_policy = "onsite"

    if remote_policy == "remote":
        return _classify_remote_text(desc, job.location_text, user_country, eu_remote)

    if remote_policy in ("onsite", "hybrid"):
        if not user_city:
            return LocationVerdict("review", "user has no city configured", None, None)
        # Try to find a known city in the location_text.
        loc_lower = job.location_text.lower()
        for city in _CITY_COORDS:
            if city in loc_lower:
                user_coords = _coords_for_city(user_city)
                job_coords = _coords_for_city(city)
                if user_coords and job_coords:
                    d = _haversine(user_coords, job_coords)
                    if d <= radius:
                        return LocationVerdict("pass", f"{remote_policy} in {city.title()} (~{d:.0f} km)", d, _detect_country_iso(loc_lower))
                    return LocationVerdict("reject", f"{remote_policy} in {city.title()} (~{d:.0f} km > {radius} km)", d, _detect_country_iso(loc_lower))
        # Country detection fallback: same country = review (unknown distance), else reject.
        c = _detect_country_iso(job.location_text)
        if c and c == user_country:
            return LocationVerdict("review", f"{remote_policy} elsewhere in {c}; need manual check", None, c)
        if c and c != user_country:
            return LocationVerdict("reject", f"{remote_policy} in different country ({c})", None, c)
        return LocationVerdict("review", f"{remote_policy} location unparseable: {job.location_text!r}", None, None)

    return LocationVerdict("unknown", f"remote_policy unknown after parse; text={job.location_text!r}", None, None)
