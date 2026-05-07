"""Country detection helpers — sole survivor of the old location module.

The previous `classify_location` did haversine distance + a hand-curated
city-coords table. It returned `unknown` for 100% of Workday postings, missed
every city not in the dict, and flagged "Munich - Berlin - London" as `reject`
for an Erlangen user because only Munich parsed and it was 170 km away. We
removed it. The disqualifier engine's `country_gate` and the rubric LLM share
the work that radius math used to do.

The only thing kept here is country-name → ISO-2 detection, used by
`country_gate` to decide whether a JD's location_text contains the user's
country (or any EU country, when the user opted in to EU-remote).
"""

from __future__ import annotations

import re


# EU-27 + EEA we treat as "EU remote allowed" if the user opts in.
EU_COUNTRY_CODES: set[str] = {
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR",
    "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK",
    "SI", "ES", "SE",
    # EEA
    "IS", "LI", "NO",
}


# Country aliases (full names + common short forms) → ISO-2 codes. Lowercased
# keys; matched against `text.lower()` so the order of evaluation doesn't
# matter.
_COUNTRY_ALIASES: dict[str, str] = {
    # German-speaking
    "germany": "DE", "deutschland": "DE",
    "austria": "AT", "österreich": "AT",
    "switzerland": "CH", "schweiz": "CH",
    # France / BENELUX
    "france": "FR",
    "netherlands": "NL", "the netherlands": "NL", "holland": "NL",
    "belgium": "BE", "luxembourg": "LU",
    # Iberia
    "spain": "ES", "españa": "ES", "espana": "ES",
    "portugal": "PT",
    # Italy / Greece / Mediterranean
    "italy": "IT", "italia": "IT",
    "greece": "GR", "cyprus": "CY", "malta": "MT",
    # Nordics
    "sweden": "SE", "denmark": "DK", "finland": "FI", "norway": "NO",
    "iceland": "IS",
    # Eastern EU
    "poland": "PL", "czechia": "CZ", "czech republic": "CZ",
    "slovakia": "SK", "hungary": "HU",
    "romania": "RO", "bulgaria": "BG", "croatia": "HR",
    "slovenia": "SI", "estonia": "EE", "latvia": "LV", "lithuania": "LT",
    # Ireland
    "ireland": "IE",
    # UK / non-EU
    "united kingdom": "UK", "uk": "UK", "england": "UK", "scotland": "UK",
    "wales": "UK", "northern ireland": "UK", "great britain": "UK",
    "united states": "US", "usa": "US", "u.s.": "US", "u.s.a.": "US",
    "america": "US",
    "canada": "CA",
    "india": "IN", "bangalore": "IN", "bengaluru": "IN", "hyderabad": "IN",
    "mumbai": "IN", "delhi": "IN", "pune": "IN", "chennai": "IN",
    "japan": "JP", "tokyo": "JP",
    "singapore": "SG",
    "australia": "AU", "sydney": "AU", "melbourne": "AU",
    "brazil": "BR", "são paulo": "BR", "sao paulo": "BR",
    "mexico": "MX",
    "china": "CN", "shanghai": "CN", "beijing": "CN",
    "south korea": "KR", "seoul": "KR",
    "israel": "IL", "tel aviv": "IL",
    "uae": "AE", "dubai": "AE", "abu dhabi": "AE",
    "south africa": "ZA",
}

# A small set of well-known cities → country, for cases where the JD just
# names a city. We do not try to exhaustively cover the world — this is a
# best-effort hint for the country_gate, with the rubric LLM as a backstop.
_CITY_COUNTRY: dict[str, str] = {
    # Germany
    "erlangen": "DE", "nuremberg": "DE", "nürnberg": "DE",
    "fürth": "DE", "munich": "DE", "münchen": "DE",
    "berlin": "DE", "hamburg": "DE", "frankfurt": "DE",
    "stuttgart": "DE", "cologne": "DE", "köln": "DE",
    "leipzig": "DE", "dresden": "DE", "düsseldorf": "DE",
    "karlsruhe": "DE", "heidelberg": "DE", "freiburg": "DE",
    "bonn": "DE", "essen": "DE", "dortmund": "DE",
    "oberkochen": "DE",
    # France
    "paris": "FR", "lyon": "FR", "toulouse": "FR", "marseille": "FR",
    "lille": "FR", "nice": "FR", "nantes": "FR", "bordeaux": "FR",
    # NL / BE / LU
    "amsterdam": "NL", "rotterdam": "NL", "eindhoven": "NL", "utrecht": "NL",
    "brussels": "BE", "antwerp": "BE", "ghent": "BE",
    # Iberia
    "madrid": "ES", "barcelona": "ES", "valencia": "ES",
    "bilbao": "ES", "sevilla": "ES", "seville": "ES",
    "lisbon": "PT", "lisboa": "PT", "porto": "PT",
    # Italy
    "milan": "IT", "milano": "IT", "rome": "IT", "roma": "IT",
    "turin": "IT", "torino": "IT", "bologna": "IT", "florence": "IT",
    # Nordics
    "stockholm": "SE", "gothenburg": "SE", "malmö": "SE", "malmo": "SE",
    "copenhagen": "DK", "aarhus": "DK",
    "oslo": "NO", "bergen": "NO",
    "helsinki": "FI", "tampere": "FI", "espoo": "FI",
    "reykjavik": "IS",
    # Eastern EU
    "warsaw": "PL", "krakow": "PL", "kraków": "PL", "gdansk": "PL",
    "prague": "CZ", "praha": "CZ", "brno": "CZ",
    "vienna": "AT", "wien": "AT", "graz": "AT", "linz": "AT",
    "budapest": "HU", "bucharest": "RO", "sofia": "BG",
    "tallinn": "EE", "riga": "LV", "vilnius": "LT",
    "ljubljana": "SI", "zagreb": "HR", "dublin": "IE",
    "athens": "GR",
    # Switzerland (non-EU but EEA-adjacent — kept separate)
    "zurich": "CH", "zürich": "CH", "geneva": "CH", "geneve": "CH",
    "basel": "CH", "bern": "CH", "lausanne": "CH",
    # UK
    "london": "UK", "manchester": "UK", "edinburgh": "UK",
    "cambridge": "UK", "oxford": "UK", "bristol": "UK",
    # Non-EU notable hubs
    "new york": "US", "san francisco": "US", "seattle": "US",
    "boston": "US", "chicago": "US", "austin": "US", "los angeles": "US",
    "toronto": "CA", "vancouver": "CA", "montreal": "CA",
    "tel aviv": "IL", "jerusalem": "IL",
    "dubai": "AE",
}


_ISO_TOKEN_RE = re.compile(r"\b([A-Z]{2})\b")
_KNOWN_ISO_CODES: set[str] = set(EU_COUNTRY_CODES) | {
    "US", "UK", "GB", "CA", "IN", "JP", "SG", "AU", "BR", "MX",
    "CN", "KR", "IL", "AE", "ZA", "CH",
}


def detect_all_country_isos(text: str | None) -> set[str]:
    """All ISO-2 country codes detectable in `text`.

    Tries (in order): explicit ISO-2 tokens (with word boundaries), full
    country-name aliases, and well-known city names. Returns the union.
    """
    if not text:
        return set()
    found: set[str] = set()
    t = text.lower()
    # 1. ISO-2 tokens — only accept ones we recognise, otherwise random
    # uppercase abbreviations would fire (e.g. "UX" or "AI" tokens).
    for m in _ISO_TOKEN_RE.finditer(text):
        iso = m.group(1)
        if iso in _KNOWN_ISO_CODES:
            found.add("UK" if iso == "GB" else iso)
    # 2. Country aliases.
    for alias, iso in _COUNTRY_ALIASES.items():
        # Word-boundary check around the alias so that "germany" matches but
        # not "germanys" or substrings inside other words.
        if re.search(rf"\b{re.escape(alias)}\b", t):
            found.add(iso)
    # 3. Known cities.
    for city, iso in _CITY_COUNTRY.items():
        if re.search(rf"\b{re.escape(city)}\b", t):
            found.add(iso)
    return found


def detect_primary_country_iso(text: str | None) -> str | None:
    """First-detected ISO-2 code, or None. Convenience for legacy callers."""
    found = detect_all_country_isos(text)
    return next(iter(found)) if len(found) == 1 else (
        # If multiple, prefer alphabetic determinism for stability.
        sorted(found)[0] if found else None
    )
