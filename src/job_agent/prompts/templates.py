"""Prompt templates.

Every template instructs the model to:
  1. Invent nothing.
  2. Cite the supporting fact ID for every substantive claim.
  3. Preserve LaTeX structure exactly when applicable.
  4. Respond with JSON only when JSON is requested.

Templates are functions that take the variable parts and return a (system,
user, schema) triple. Schemas are JSON Schema Draft-7.
"""

from __future__ import annotations

from typing import Any


_BASE_RULES = """\
You are a careful job-application assistant. You MUST follow these rules:
1. Never invent a company, role, project, technology, metric, date, degree, or visa fact.
   If the user's facts file does not contain it, you cannot use it.
2. Every substantive claim you write MUST cite at least one supporting fact ID
   from the facts file (e.g. "exp_ge_digital_001"). If you cannot cite, omit the claim.
3. When asked to edit LaTeX, preserve every \\section, \\subsection, \\newcommand,
   \\usepackage, \\documentclass, and macro name exactly. Only inner bullet text
   may change.
4. Allowed strengthenings (the "allowed_strengthening" lists in facts.yaml) are
   the only paraphrases you may use beyond the original bullet text.
5. If you are unsure, say "no_op": true and explain why. Pausing is correct.
6. Respond with valid JSON ONLY when requested. No prose, no markdown fences.
"""


# ---------- Resume tailoring ---------- #


RESUME_TAILOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["bullet_edits", "no_op", "notes"],
    "properties": {
        "no_op": {"type": "boolean"},
        "notes": {"type": "string"},
        "bullet_edits": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["original", "rewrite", "fact_ids"],
                "properties": {
                    "original": {"type": "string"},
                    "rewrite": {"type": "string"},
                    "fact_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                },
            },
        },
    },
}


def resume_tailor_prompt(
    *, job_title: str, company: str, jd: str, bullets: list[dict],
    facts_summary: str,
) -> tuple[str, str, dict]:
    bullets_block = "\n".join(
        f'- ORIGINAL: "{b["text"]}" (allowed_strengthening: {b.get("allowed", [])}; fact_ids={b.get("fact_ids", [])})'
        for b in bullets
    )
    system = _BASE_RULES + (
        "\nTASK: Suggest minimal rewrites of resume bullets to better match a job description.\n"
        "Output JSON conforming exactly to the schema. Only include a bullet_edit if the rewrite\n"
        "is strictly an allowed_strengthening or a faithful paraphrase backed by the listed fact_ids.\n"
        "Drop the rewrite if you cannot cite a fact_id."
    )
    user = (
        f"Job title: {job_title}\nCompany: {company}\n\n"
        f"--- Job description ---\n{jd[:6000]}\n\n"
        f"--- Resume bullets to consider tailoring ---\n{bullets_block}\n\n"
        f"--- Facts (summarised) ---\n{facts_summary[:4000]}\n"
    )
    return system, user, RESUME_TAILOR_SCHEMA


# ---------- Cover letter ---------- #


COVER_LETTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["subject", "paragraphs", "fact_ids", "no_op"],
    "properties": {
        "no_op": {"type": "boolean"},
        "subject": {"type": "string"},
        "paragraphs": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 5},
        "fact_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    },
}


def cover_letter_prompt(
    *, job_title: str, company: str, jd: str, identity: dict,
    facts_summary: str, max_words: int = 350,
) -> tuple[str, str, dict]:
    system = _BASE_RULES + (
        "\nTASK: Write a concise cover letter (250–400 words, default ~350) for a specific job.\n"
        "- Address the role and the company directly.\n"
        "- Use the user's verified identity and 2-3 strongest matching experiences.\n"
        "- No fake enthusiasm or generic filler.\n"
        "- No relocation, salary, sponsorship, or start-date claims unless present in identity facts.\n"
        f"- Aim for {max_words} words across paragraphs.\n"
        "\n"
        "FORMATTING — DO NOT INCLUDE in the paragraphs:\n"
        "- Do NOT start with 'Dear ...' (the rendering layer already adds 'Dear Hiring Team,').\n"
        "- Do NOT end with 'Sincerely,' / 'Best regards,' / a signature / a name (the rendering\n"
        "  layer adds 'Sincerely,' followed by the user's name).\n"
        "- Do NOT include the user's email or phone (header block handles those).\n"
        "Each entry in `paragraphs` is one body paragraph of prose.\n"
        "\n"
        "Return JSON: {subject, paragraphs[], fact_ids[]}. fact_ids must list every fact you used."
    )
    user = (
        f"User: {identity.get('name', '')} — {identity.get('email', '')} — {identity.get('location', '')}\n"
        f"Job: {job_title} at {company}\n\n"
        f"--- Job description ---\n{jd[:6000]}\n\n"
        f"--- Facts (summarised) ---\n{facts_summary[:4000]}\n"
    )
    return system, user, COVER_LETTER_SCHEMA


# ---------- Job extraction (manual URL fallback) ---------- #


JOB_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "company", "location_text", "remote_policy",
                 "description_text", "requirements_text"],
    "properties": {
        "title": {"type": "string"},
        "company": {"type": "string"},
        "location_text": {"type": "string"},
        "remote_policy": {"type": "string", "enum": ["onsite", "hybrid", "remote", "unknown"]},
        "description_text": {"type": "string"},
        "requirements_text": {"type": "string"},
    },
}


def job_extraction_prompt(*, page_text: str, url: str) -> tuple[str, str, dict]:
    system = _BASE_RULES + (
        "\nTASK: Given the visible text of a single job-posting page, extract its fields.\n"
        "- Use only what is on the page. If a field is missing, return an empty string.\n"
        "- remote_policy must be exactly one of: onsite, hybrid, remote, unknown."
    )
    user = f"URL: {url}\n\n--- Page text ---\n{page_text[:12000]}"
    return system, user, JOB_EXTRACTION_SCHEMA


# ---------- Visa review ---------- #


VISA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "reason"],
    "properties": {
        "status": {"type": "string", "enum": ["pass", "review", "reject", "unknown"]},
        "reason": {"type": "string"},
    },
}


def visa_review_prompt(*, jd: str, user_visa: dict) -> tuple[str, str, dict]:
    system = _BASE_RULES + (
        "\nTASK: Decide whether the job description's stated work-authorisation requirements\n"
        "are compatible with the user's visa facts. Be conservative: when in doubt, return 'review'.\n"
        "Never auto-answer sponsorship, citizenship, security-clearance, or salary questions."
    )
    user = (
        f"User visa: {user_visa}\n\n--- Job description excerpt ---\n{jd[:5000]}"
    )
    return system, user, VISA_SCHEMA
