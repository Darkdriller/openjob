"""Relevance ranking.

Score a job from 0 to 100 against the user's profile. Pure heuristic — no AI
calls. The score is deterministic and explainable so the user can trust the
queue ordering and audit individual decisions.

Components:

  +35  required-skill coverage   (fraction of user honest-skills that appear in JD)
  +25  title match                 (any target role title is a substring of job title)
  +20  job-skill coverage          (fraction of cfg.targets.skills found in JD)
  +10  student/internship hint     (working student / intern / thesis in title)
  +10  language alignment          (one of user's languages required)

  -25  excluded keyword present
  -10  seniority mismatch          (job needs senior/staff/principal)
  -15  not in user country and onsite required (filtered separately, but penalised here too)

Final score is clamped to [0, 100]. A textual `score_explanation` is also
returned for storage and display.
"""

from __future__ import annotations

import re

from ..config import Config, FactBook
from ..models import Job


_SENIORITY_RE = re.compile(
    r"\b(senior|staff|principal|lead|director|head of|head\b|vp|cto|architect|manager)\b", re.I,
)
_STUDENT_TITLE_RE = re.compile(
    r"\b(working\s*student|werkstudent|intern\b|internship|praktikum|graduate|trainee|apprentice|thesis|masterarbeit)\b",
    re.I,
)


def _coverage(needles: list[str], haystack: str) -> tuple[float, list[str]]:
    if not needles:
        return 0.0, []
    h = haystack.lower()
    matches = [n for n in needles if n.lower() in h]
    return len(matches) / len(needles), matches


def score_job(job: Job, cfg: Config, fb: FactBook) -> tuple[float, str]:
    text = f"{job.title}\n{job.description_text}\n{job.requirements_text}"
    text_low = text.lower()
    parts: list[str] = []
    score = 0.0

    # +35: user honest-skills coverage in the JD.
    user_skills = sorted(fb.honest_skills_lower)
    cov_skills, matched_skills = _coverage(user_skills, text)
    add = 35 * cov_skills
    score += add
    if matched_skills:
        parts.append(f"+{add:.1f} skills_match({len(matched_skills)}/{len(user_skills)}: {matched_skills[:6]})")

    # +25: title match against role_titles.
    title_low = (job.title or "").lower()
    for tgt in cfg.targets.role_titles or []:
        if tgt and tgt.lower() in title_low:
            score += 25
            parts.append(f"+25 title_match('{tgt}')")
            break

    # +20: target-skill coverage from config.
    cov_target, matched_target = _coverage(cfg.targets.skills or [], text)
    add = 20 * cov_target
    score += add
    if matched_target:
        parts.append(f"+{add:.1f} target_skills({len(matched_target)}/{len(cfg.targets.skills or [])})")

    # +25: student/intern hint in title (was +10). For a working-student user,
    # a title match is a strong positive — bump it.
    is_student = (cfg.user.student_status or "").lower().startswith(
        ("master", "bachelor", "phd", "student"))
    if _STUDENT_TITLE_RE.search(title_low):
        bonus = 25 if is_student else 10
        score += bonus
        parts.append(f"+{bonus} student_or_intern_role")

    # +10: language alignment (user has a language required by the JD).
    user_langs = set(map(str.lower, cfg.user.languages or []))
    lang_aliases = {
        "en": ["english"], "de": ["german", "deutsch"],
        "fr": ["french"], "es": ["spanish"], "it": ["italian"],
        "hi": ["hindi"], "pt": ["portuguese"],
    }
    matched_lang = []
    for code in user_langs:
        for alias in lang_aliases.get(code, [code]):
            if alias in text_low:
                matched_lang.append(alias)
                break
    if matched_lang:
        score += 10
        parts.append(f"+10 language({matched_lang})")

    # -25: excluded keyword present.
    excl = [k for k in (cfg.targets.excluded_keywords or []) if k and k.lower() in text_low]
    if excl:
        score -= 25
        parts.append(f"-25 excluded_keyword({excl})")

    # Seniority penalty — heavier when user is a student looking for working-student/intern roles.
    has_seniority = _SENIORITY_RE.search(title_low) is not None
    has_student = _STUDENT_TITLE_RE.search(title_low) is not None
    if has_seniority and not has_student:
        penalty = 35 if is_student else 10
        score -= penalty
        parts.append(f"-{penalty} seniority_mismatch (title)")

    # Clamp.
    score = max(0.0, min(100.0, score))
    explanation = "; ".join(parts) or "no match signals"
    return round(score, 1), explanation
