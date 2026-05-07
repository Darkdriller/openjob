"""Cover letter generator (`.docx` output).

Generates a clean Microsoft Word cover letter via `python-docx`. The previous
LaTeX-based version had formatting glitches (e.g. email leaking into the
signature block). The .docx output:

  - puts sender details in a single right-aligned block at the top,
  - inserts the date,
  - addresses the company / hiring team / location,
  - 2–5 body paragraphs (claim-checked against `facts.yaml`),
  - closes with "Sincerely," + the user's NAME (not email).

If the AI backend (Claude/Codex) returns no usable paragraphs, a deterministic
fallback assembles 1-2 paragraphs from verified experience.

Output path is `cover_letter.docx` next to the tailored resume. Note: the
Application model field name is still `cover_letter_pdf_path` for backward
compat — it now stores a .docx path. Most ATS accept both .docx and .pdf;
to convert to PDF for picky ATS, run `docx2pdf` separately.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from ..ai.backend import generate_json, make_backend
from ..claim_check import check_text
from ..config import Config, FactBook
from ..db import get_application_for_job, log_audit, upsert_application
from ..exporters.drive import _job_disambiguator, _slug
from ..models import Application, Job
from ..prompts.templates import cover_letter_prompt


@dataclass
class CoverBundle:
    output_dir: Path
    docx_path: Path                # .docx output
    paragraphs_used: list[str]
    fact_ids_cited: list[str]
    compile_ok: bool                # always True for .docx (no compile)

    # Backwards-compat: old code reads .pdf_path / .tex_path. Provide aliases.
    @property
    def pdf_path(self) -> Path:
        return self.docx_path

    @property
    def tex_path(self) -> Path:
        return self.docx_path


def _facts_summary(fb: FactBook) -> str:
    lines = []
    for exp in fb.experience:
        lines.append(f"{exp.get('id')}: {exp.get('title')} @ {exp.get('company')}")
        for b in exp.get("bullets", []) or []:
            lines.append(f"  - {b}")
    for p in fb.projects:
        lines.append(f"{p.get('id')}: {p.get('name')} — {p.get('bullet','')}")
    return "\n".join(lines)


def _deterministic_paragraphs(job: Job, fb: FactBook) -> tuple[list[str], list[str]]:
    """Fallback paragraphs assembled only from verified facts."""
    intro_uni = (
        fb.education[0]["institution"] if fb.education else "my university"
    )
    intro = (
        f"I am writing to apply for the {job.title} role at {job.company}. "
        f"I am a master's student in Data Science at {intro_uni}, "
        "and I would like to contribute to your team."
    )
    fits: list[str] = []
    cited: list[str] = []
    for exp in fb.experience[:2]:
        bullet = (exp.get("bullets") or [""])[0]
        if bullet:
            fits.append(
                f"At {exp.get('company','')}, I {bullet[0].lower() + bullet[1:]}"
            )
            cited.append(exp.get("id", ""))
    closing = (
        "I would welcome the opportunity to discuss how my background fits this role. "
        "Thank you for your time."
    )
    paras = [intro, *fits, closing]
    return [p for p in paras if p], [c for c in cited if c]


def _set_default_font(doc: Document, name: str = "Calibri", size: int = 11) -> None:
    style = doc.styles["Normal"]
    style.font.name = name
    style.font.size = Pt(size)


def _render_docx(*, identity: dict, job: Job, paragraphs: list[str],
                 docx_path: Path) -> None:
    """Build a clean cover-letter .docx and save it."""
    doc = Document()
    _set_default_font(doc)
    for section in doc.sections:
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)

    # 1. Sender block (right-aligned).
    name = identity.get("name", "") or ""
    email = identity.get("email", "") or ""
    phone = identity.get("phone", "") or ""
    location = identity.get("location", "") or ""
    sender = doc.add_paragraph()
    sender.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    name_run = sender.add_run(name)
    name_run.bold = True
    for line in (email, phone, location):
        if line:
            sender.add_run("\n" + line)

    # 2. Date.
    date_p = doc.add_paragraph(datetime.utcnow().strftime("%B %d, %Y"))
    date_p.paragraph_format.space_before = Pt(12)
    date_p.paragraph_format.space_after = Pt(12)

    # 3. Recipient block (left-aligned).
    recipient = doc.add_paragraph()
    recipient.add_run(job.company).bold = True
    recipient.add_run("\nHiring Team")
    if job.location_text:
        recipient.add_run(f"\n{job.location_text}")

    # 4. Salutation.
    salutation = doc.add_paragraph("Dear Hiring Team,")
    salutation.paragraph_format.space_before = Pt(12)

    # 5. Body paragraphs.
    for p in paragraphs:
        body = doc.add_paragraph(p)
        body.paragraph_format.space_after = Pt(8)

    # 6. Closing + signature.
    closing = doc.add_paragraph("Sincerely,")
    closing.paragraph_format.space_before = Pt(12)
    closing.paragraph_format.space_after = Pt(36)   # blank space for signature
    doc.add_paragraph(name)

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))


def generate_cover_letter(
    *, job: Job, cfg: Config, fb: FactBook, output_dir: Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> CoverBundle:
    out_dir = output_dir or _output_dir_for(cfg, job)
    out_dir.mkdir(parents=True, exist_ok=True)

    backend = make_backend({"backend": cfg.ai.backend})
    sys_p, user_p, schema = cover_letter_prompt(
        job_title=job.title, company=job.company,
        jd=(job.description_text or "")[:6000],
        identity=fb.identity, facts_summary=_facts_summary(fb),
    )
    gen = generate_json(backend, system=sys_p, user=user_p, schema=schema)

    paragraphs: list[str] = []
    cited: list[str] = []
    if gen.ok and not gen.data.get("no_op"):
        proposed = gen.data.get("paragraphs") or []
        cited_proposed = gen.data.get("fact_ids") or []
        valid_ids = (
            {f.id for f in fb.facts}
            | {e.get("id") for e in fb.experience if e.get("id")}
            | {p.get("id") for p in fb.projects if p.get("id")}
        )
        if all(fid in valid_ids for fid in cited_proposed):
            allow_src = [
                *(b for e in fb.experience for b in e.get("bullets", []) or []),
                *(p.get("bullet", "") for p in fb.projects),
                *(f.claim for f in fb.facts),
                *(s for f in fb.facts for s in f.allowed_strengthening or []),
            ]
            for p in proposed:
                # Strip any "Sincerely," / "Best regards," / signature lines that
                # leaked into a paragraph (they cause the duplicate-closing bug).
                cleaned = _strip_signature_lines(p)
                if not cleaned.strip():
                    continue
                check = check_text(cleaned, fb, extra_allowed_substrings=allow_src,
                                   allow_numbers_from=allow_src)
                if check.ok:
                    paragraphs.append(cleaned)
            cited = list(cited_proposed)
    if not paragraphs:
        paragraphs, cited = _deterministic_paragraphs(job, fb)

    docx_path = out_dir / "cover_letter.docx"
    _render_docx(identity=fb.identity, job=job, paragraphs=paragraphs,
                 docx_path=docx_path)

    (out_dir / "cover_letter.log.json").write_text(json.dumps({
        "job_id": job.id, "company": job.company, "title": job.title,
        "paragraphs": paragraphs, "fact_ids": cited,
        "format": "docx",
        "ai_backend": cfg.ai.backend,
    }, indent=2), encoding="utf-8")

    if conn is not None and job.id is not None:
        app = get_application_for_job(conn, job.id) or Application(job_id=job.id)
        app.status = "documents_generated" if app.status != "failed" else app.status
        app.cover_letter_pdf_path = str(docx_path)   # field reused for any cover letter file
        upsert_application(conn, app)
        log_audit(conn, actor="cover_letter", action="generate", job_id=job.id,
                  detail=f"format=docx paragraphs={len(paragraphs)}")

    return CoverBundle(
        output_dir=out_dir, docx_path=docx_path,
        paragraphs_used=paragraphs, fact_ids_cited=cited, compile_ok=True,
    )


def _strip_signature_lines(text: str) -> str:
    """Remove closing/salutation/signature lines leaked into an AI paragraph.

    Strips:
      - leading "Dear <whatever>," (we already write our own salutation)
      - trailing "Sincerely,", "Yours sincerely,", "Best regards,", etc.
      - bare email/phone signature lines
    """
    import re
    bad_starts = (
        "sincerely", "yours sincerely", "best regards", "kind regards",
        "regards,", "best,", "warmest regards", "respectfully",
    )
    lines = text.splitlines()
    # Strip a leading "Dear ..." salutation line ONLY if it's the entire line
    # (ends with the salutation comma/colon). Inline "Dear X, body..." is
    # handled below by the inline regex.
    while lines and re.match(r"^\s*dear\b[^\n]{0,80}[,:]\s*$", lines[0], re.I):
        lines.pop(0)
        if lines and not lines[0].strip():
            lines.pop(0)
    keep_lines = []
    for line in lines:
        ll = line.strip().lower()
        if any(ll == bs or ll.startswith(bs + ",") or ll.startswith(bs + " ") for bs in bad_starts):
            continue
        # Drop a bare signature line that's just the user's name + maybe an email.
        if "@" in ll and len(ll) < 80:
            continue
        keep_lines.append(line)
    # Also strip leading "Dear ..." that's IN-LINE on the first remaining line
    # (e.g. AI wrote it as "Dear X, I am writing ..." on one line).
    if keep_lines:
        first = keep_lines[0]
        m = re.match(r"^\s*Dear\b[^,\.]{0,80}[,\.]\s*", first, re.I)
        if m:
            keep_lines[0] = first[m.end():].lstrip()
    return "\n".join(l for l in keep_lines if l.strip()).strip()


def _output_dir_for(cfg: Config, job: Job) -> Path:
    when = datetime.utcnow()
    out_root = cfg.expanded_output_dir
    folder = out_root / (
        f"{when.strftime('%Y-%m-%d')}_{_slug(job.company)}"
        f"__{_slug(job.title)}__{_job_disambiguator(job)}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    return folder
