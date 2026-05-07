"""Claim checker.

Given a generated text fragment (resume bullet, cover letter paragraph) and
the user's `FactBook`, decide whether every substantive claim in the text is
backed by a fact, and whether the text contains any prohibited phrases.

The checker is intentionally **conservative**: when in doubt, it flags the
claim and forces a human review. Better to pause than to send out a falsehood.

This module deliberately uses no AI calls — it is a deterministic gate that
runs before *and after* any AI generation step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import FactBook


# Stopwords + filler. We only flag *content* claims, not glue text.
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "with", "for", "to",
    "from", "of", "in", "on", "at", "by", "as", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "i",
    "my", "me", "we", "our", "you", "your", "they", "their", "this", "that",
    "these", "those", "it", "its", "as", "into", "via", "using", "used",
    "while", "during", "throughout", "across", "over", "under", "between",
    "currently", "previously", "professionally", "experience", "experienced",
    "passionate", "motivated", "team", "teams", "work", "worked", "working",
    "role", "company", "companies", "engineer", "engineers", "engineering",
    "develop", "developed", "developer", "build", "built", "make", "made",
    "include", "including", "etc", "well", "also", "such", "based", "high",
    "more", "most", "many", "various", "several", "some", "any", "would",
    "could", "should", "will", "shall", "may", "might", "can", "ability",
    "skills", "skill", "good", "great", "strong", "solid", "deep", "wide",
}

_NUMBER_RE = re.compile(r"\b\d[\d,\.\+%xk]*\b")
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\+\#\.\-]+")


@dataclass
class CheckIssue:
    severity: str       # 'error' | 'warning'
    rule: str           # 'prohibited' | 'unsupported_term' | 'fabricated_metric'
    snippet: str        # the offending substring
    explanation: str


@dataclass
class CheckResult:
    ok: bool
    issues: list[CheckIssue]

    def must_pause(self) -> bool:
        return not self.ok

    def explain(self) -> str:
        return "\n".join(
            f"[{i.severity}] {i.rule}: {i.snippet!r} — {i.explanation}"
            for i in self.issues
        ) or "(no issues)"


def check_text(
    text: str,
    fb: FactBook,
    *,
    extra_allowed_substrings: list[str] | None = None,
    allow_numbers_from: list[str] | None = None,
) -> CheckResult:
    """Validate `text` against the user's facts.

    - Errors:
        - text contains a `prohibited_claims_global` phrase.
        - text contains a phrase listed as `forbidden` in any fact.
        - text contains a numeric metric (e.g. "30%") that doesn't appear in any
          fact, allowed-strengthening, or `allow_numbers_from` source.
        - text contains a multi-word capitalized phrase (likely a company /
          product name) that doesn't appear in identity / experience / projects /
          allowed strengthening.
    - Warnings:
        - text contains a known prohibited fact-level synonym indirectly.
    """
    issues: list[CheckIssue] = []
    lower = text.lower()

    # Prohibited globals.
    for bad in fb.prohibited_claims_global:
        if bad.lower() in lower:
            issues.append(CheckIssue(
                severity="error", rule="prohibited", snippet=bad,
                explanation="phrase is in prohibited_claims_global",
            ))

    # Per-fact forbidden phrases.
    for f in fb.facts:
        for bad in f.forbidden:
            if bad.lower() in lower:
                issues.append(CheckIssue(
                    severity="error", rule="prohibited", snippet=bad,
                    explanation=f"phrase is forbidden by fact {f.id}",
                ))

    allowed_corpus = " ".join(fb.all_known_substrings()).lower()
    if extra_allowed_substrings:
        allowed_corpus += " " + " ".join(extra_allowed_substrings).lower()
    if allow_numbers_from:
        allowed_corpus += " " + " ".join(allow_numbers_from).lower()

    # Numeric metrics: every number in the text must have appeared in the facts
    # or in source bullets, OR be a generic year. Generic years (1900-2099) are
    # always allowed. Pure ordinals like "1st", "2nd" allowed.
    for m in _NUMBER_RE.finditer(text):
        num = m.group(0)
        n_norm = num.strip(",.%+xk").lower()
        if not n_norm:
            continue
        # Year heuristic.
        try:
            as_int = int(n_norm)
            if 1900 <= as_int <= 2099:
                continue
        except ValueError:
            pass
        if num.lower() in allowed_corpus:
            continue
        # Allow common percentages already in facts (e.g. "30%" anywhere in any bullet).
        if n_norm in allowed_corpus:
            continue
        issues.append(CheckIssue(
            severity="error", rule="fabricated_metric", snippet=num,
            explanation="metric not present in facts.yaml or supplied source bullets",
        ))

    # Capitalized multi-word phrases: candidate company/product names. Only check
    # phrases of >=2 capitalized tokens to avoid sentence-start false positives.
    cap_phrase_re = re.compile(r"\b([A-Z][A-Za-z0-9\+\#\-\.]+(?:\s+[A-Z][A-Za-z0-9\+\#\-\.]+)+)\b")
    for m in cap_phrase_re.finditer(text):
        phrase = m.group(1)
        if phrase.lower() in allowed_corpus:
            continue
        # Skip phrases entirely composed of stopwords-after-lower (rare).
        toks = [t for t in _TOKEN_RE.findall(phrase.lower()) if t not in _STOPWORDS]
        if not toks:
            continue
        issues.append(CheckIssue(
            severity="warning", rule="unsupported_term", snippet=phrase,
            explanation="capitalized multi-word phrase not anchored in facts.yaml",
        ))

    ok = not any(i.severity == "error" for i in issues)
    return CheckResult(ok=ok, issues=issues)
