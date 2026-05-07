"""Disqualifier engine — typed hard gates that run BEFORE scoring.

Returns a list of `Disqualifier` for a job. An empty list means the job
passes the hard gates and may continue to scoring (heuristic or embedding).
A non-empty list short-circuits the runner to
`decision_status="rejected_by_disqualifier"`.

Stages, in order:
  1. visa            — wraps `classify_visa_verdict` with status=="reject".
  2. country_gate    — replaces the old radius-based location math; only
                       fires on the trivially-impossible cases (Tokyo onsite
                       for an EU student with no remote signal). Subtle
                       multi-location/hybrid cases soft-pass to the rubric.
  3. language_gate   — JD requires a fluency level the user does not have.
  4. excluded_keyword — config-level kill list (excluded_keywords).
"""

from __future__ import annotations

import re
from typing import Any

from ..config import Config, FactBook
from ..models import Disqualifier, Job
from .location import EU_COUNTRY_CODES, detect_all_country_isos
from .visa import classify_visa_verdict


# ---------- country gate ---------- #


_REMOTE_EU_RE = re.compile(
    r"\b(europe|emea|eu only|eu remote|remote,?\s*eu|within eu|eea)\b",
    re.I,
)
_REMOTE_NON_EU_LOC_RE = re.compile(
    r"\bremote,?\s*(us|usa|united states|canada|americas|apac|"
    r"india|brazil|latam|singapore|japan|australia)\b",
    re.I,
)
_EU_HINT_LOC_RE = re.compile(
    r"\b(eu|emea|europe|germany|deutschland|berlin|munich|"
    r"amsterdam|paris|dublin|madrid|barcelona|lisbon|"
    r"warsaw|prague|vienna|stockholm|copenhagen|helsinki)\b",
    re.I,
)


def country_gate(job: Job, cfg: Config) -> Disqualifier | None:
    """Catch trivially-impossible country mismatches. Soft-pass on ambiguity."""
    location_text = job.location_text or ""
    description = job.description_text or ""
    text = (location_text + " " + description).lower()
    loc_low = location_text.lower()
    eu_remote_allowed = bool(cfg.user.eu_remote_allowed)
    user_country = (cfg.user.country or "").upper()

    # 1. Strong remote-EU signal anywhere -> never gate (if user opted in).
    if _REMOTE_EU_RE.search(text) and eu_remote_allowed:
        return None

    # 2. Explicit non-EU geofence in location_text. Only gate if it's the
    # SOLE location signal — multi-location strings like "Remote, US;
    # Remote, EU" stay open.
    if _REMOTE_NON_EU_LOC_RE.search(loc_low) and not _EU_HINT_LOC_RE.search(loc_low):
        return Disqualifier(
            kind="location_hard",
            detail=f"location restricted to non-EU region: {location_text!r}",
            source="country_gate",
        )

    # 3. Country detection across location_text.
    countries = detect_all_country_isos(location_text)
    if not countries:
        # Ambiguous / opaque (Workday "5 Locations", blank, etc.) -> soft-pass.
        return None

    # 4. If ANY listed country is the user's country -> never gate.
    if user_country and user_country in countries:
        return None

    # 5. EU opt-in: if ANY listed country is in the EU -> never gate.
    if eu_remote_allowed and (countries & EU_COUNTRY_CODES):
        return None

    # 6. Strict mode: if the user has flipped on `targets.location_strict_default`,
    # we should still reject opaque cases. But by default we're already past
    # them at step 3. Skipped — feature stays off-by-default.

    # 7. All listed countries are foreign + non-EU + no remote signal -> gate.
    return Disqualifier(
        kind="location_hard",
        detail=(
            f"location parses to {sorted(countries)}; "
            f"none in user country ({user_country or 'unset'}) or EU"
        ),
        source="country_gate",
    )


# ---------- language gate ---------- #


# Map JD-side language tokens to the (CEFR-style) ISO code we use internally.
_LANG_TOKEN_TO_CODE: dict[str, str] = {
    "english": "en", "englisch": "en",
    "german": "de", "deutsch": "de", "allemand": "de",
    "french": "fr", "français": "fr", "francais": "fr", "französisch": "fr",
    "spanish": "es", "español": "es", "espanol": "es", "spanisch": "es",
    "italian": "it", "italiano": "it", "italienisch": "it",
    "dutch": "nl", "nederlands": "nl", "niederländisch": "nl",
}

_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English", "de": "German", "fr": "French",
    "es": "Spanish", "it": "Italian", "nl": "Dutch",
}


# CEFR ladder. Higher index = higher level.
_CEFR_LADDER = ["A1", "A2", "B1", "B2", "C1", "C2"]
_CEFR_INDEX = {lvl: i for i, lvl in enumerate(_CEFR_LADDER)}


# Maps a JD's textual fluency token to a CEFR-style level.
_FLUENCY_TO_CEFR: dict[str, str] = {
    "fluent": "C1",
    "native": "C2",
    "business-fluent": "C1",
    "business fluent": "C1",
    "businessfluent": "C1",
    "business level": "C1",
    "business-level": "C1",
    "verhandlungssicher": "C1",
    "advanced": "C1",
    "proficient": "B2",
    "professional": "B2",
    # Direct CEFR levels are passed through.
    "c1": "C1", "c2": "C2", "b1": "B1", "b2": "B2",
}


_LANG_NAMES_RE = "|".join(re.escape(k) for k in sorted(_LANG_TOKEN_TO_CODE))
_FLUENCY_RE = "|".join(
    re.escape(k) for k in sorted(_FLUENCY_TO_CEFR, key=len, reverse=True)
)

# `fluent (in) German`, `native German`, `C1 German`, etc.
_REQ_PATTERN_FRONT = re.compile(
    rf"(?P<level>{_FLUENCY_RE})\s+(?:level\s+)?(?:in\s+)?(?P<lang>{_LANG_NAMES_RE})",
    re.I,
)
# `German at C1 level`, `German fluent`, `German (C1)`.
_REQ_PATTERN_BACK = re.compile(
    rf"(?P<lang>{_LANG_NAMES_RE})\s*"
    rf"(?:\(|at\s+|on\s+|skills?\s+at\s+)?\s*"
    rf"(?P<level>{_FLUENCY_RE})",
    re.I,
)

# Soft phrases — never disqualify.
_SOFT_PATTERN = re.compile(
    r"\b(plus|nice to have|preferred|preferably|bonus|advantage|asset|"
    r"appreciated|wünschenswert|von vorteil)\b",
    re.I,
)


def _user_languages(cfg: Config, fb: FactBook) -> dict[str, str]:
    """User's language map: code → highest CEFR level (e.g. 'C1').

    Prefers `fb.languages` (canonical: list of {code, level}). Falls back to
    `cfg.user.languages` (legacy: bare codes; treated as B1 by default).
    """
    out: dict[str, str] = {}
    for entry in fb.languages or []:
        if not isinstance(entry, dict):
            continue
        code = (entry.get("code") or "").lower()
        level = (entry.get("level") or "").upper()
        if not code:
            continue
        if level not in _CEFR_INDEX:
            level = "B1"
        prev = out.get(code)
        if prev is None or _CEFR_INDEX[level] > _CEFR_INDEX[prev]:
            out[code] = level
    for code in cfg.user.languages or []:
        c = code.lower()
        out.setdefault(c, "B1")
    return out


def _extract_required_levels(text: str) -> list[tuple[str, str, str]]:
    """Returns list of (lang_code, required_level_cefr, snippet).

    Snippet is a small window around the match used to disambiguate soft
    phrasing vs hard requirement.
    """
    out: list[tuple[str, str, str]] = []
    for m in _REQ_PATTERN_FRONT.finditer(text):
        out.append(_normalise_match(m, text))
    for m in _REQ_PATTERN_BACK.finditer(text):
        out.append(_normalise_match(m, text))
    return out


def _normalise_match(m: re.Match, text: str) -> tuple[str, str, str]:
    lang_token = m.group("lang").lower()
    level_token = m.group("level").lower().replace("-", " ").replace("  ", " ")
    code = _LANG_TOKEN_TO_CODE[lang_token]
    cefr = _FLUENCY_TO_CEFR.get(level_token) or _FLUENCY_TO_CEFR.get(level_token.replace(" ", ""))
    cefr = cefr or "C1"
    start = max(0, m.start() - 40)
    end = min(len(text), m.end() + 40)
    return (code, cefr, text[start:end])


def language_gate(job: Job, cfg: Config, fb: FactBook) -> list[Disqualifier]:
    text = "\n".join(
        s for s in (job.title, job.description_text, job.requirements_text) if s
    )
    if not text.strip():
        return []
    user_langs = _user_languages(cfg, fb)
    out: list[Disqualifier] = []
    seen: set[tuple[str, str]] = set()
    for code, required_cefr, snippet in _extract_required_levels(text):
        # Soft phrasing in the immediate window -> not a hard requirement.
        if _SOFT_PATTERN.search(snippet):
            continue
        # Direct "fluent X" must be ≥C1; "advanced X" maps to C1; "C1 X" stays C1.
        # "professional X" treated as B2 — not aggressive.
        if (code, required_cefr) in seen:
            continue
        seen.add((code, required_cefr))
        user_level = user_langs.get(code)
        user_idx = _CEFR_INDEX[user_level] if user_level in _CEFR_INDEX else -1
        req_idx = _CEFR_INDEX.get(required_cefr, -1)
        if req_idx < 0:
            continue
        if user_idx < req_idx:
            lang_name = _LANGUAGE_NAMES.get(code, code.upper())
            user_disp = user_level or "not listed"
            out.append(
                Disqualifier(
                    kind="language",
                    detail=(
                        f"JD requires {required_cefr} {lang_name}; user at {user_disp}"
                    ),
                    source="language_gate",
                )
            )
    return out


# ---------- excluded keyword ---------- #


def _excluded_keyword_disqualifiers(job: Job, cfg: Config) -> list[Disqualifier]:
    excluded = [k for k in (cfg.targets.excluded_keywords or []) if k]
    if not excluded:
        return []
    haystack = (
        f"{job.title or ''}\n{job.description_text or ''}\n{job.requirements_text or ''}"
    ).lower()
    out: list[Disqualifier] = []
    for kw in excluded:
        if kw.lower() in haystack:
            out.append(
                Disqualifier(
                    kind="excluded_keyword",
                    detail=f"excluded keyword present: {kw!r}",
                    source="config",
                )
            )
    return out


# ---------- public entry point ---------- #


def disqualify(job: Job, cfg: Config, fb: FactBook) -> list[Disqualifier]:
    """Return a list of disqualifiers for `job`. Empty list means it passes."""
    out: list[Disqualifier] = []

    # 1. Visa.
    visa = classify_visa_verdict(job, cfg, fb)
    if visa.status == "reject":
        out.append(
            Disqualifier(
                kind="visa",
                detail=visa.reason or "explicit blocking visa language",
                source="classify_visa",
            )
        )

    # 2. Country gate.
    cg = country_gate(job, cfg)
    if cg is not None:
        out.append(cg)

    # 3. Language gate.
    out.extend(language_gate(job, cfg, fb))

    # 4. Excluded keywords.
    out.extend(_excluded_keyword_disqualifiers(job, cfg))

    return out


def serialize_disqualifiers(items: list[Disqualifier]) -> list[dict[str, Any]]:
    return [{"kind": d.kind, "detail": d.detail, "source": d.source} for d in items]
