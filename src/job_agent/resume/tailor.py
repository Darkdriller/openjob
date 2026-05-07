"""Resume tailoring.

Given a `Job` and the user's `FactBook` + `Config`, produce a tailored variant
of the canonical LaTeX resume that:

  - changes ONLY the inner text of bullets,
  - never alters \\section, \\subsection, \\newcommand, \\usepackage,
    \\documentclass, or any structural macro,
  - never introduces a claim that isn't backed by `facts.yaml`,
  - compiles to PDF without errors,
  - whose post-edit baseline matches the pre-edit baseline.

Pipeline:

  1. Snapshot the canonical resume baseline.
  2. Extract candidate bullets and their associated `fact_id`s (heuristic match
     against `experience[].bullets` / `projects[].bullet`).
  3. Ask the AI backend (or use the deterministic stub) for proposed
     `bullet_edits`. Each edit must cite at least one `fact_id`.
  4. For every edit, run claim_check on the rewrite. Discard any failing edit.
  5. Apply the surviving edits to the LaTeX source via exact-substring replace.
  6. Re-baseline and compare against the original baseline. Reject the whole
     tailor if anything structural drifted.
  7. Compile to PDF. Reject if compile fails.
  8. Save tailored .tex and .pdf into a per-application output folder. Record
     in DB.

Behaviour with the stub backend: returns `no_op = True` -> we copy the original
resume verbatim and compile it to PDF. This means even with no AI configured,
the user still gets a valid, submittable resume PDF in the application folder.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..ai.backend import generate_json, make_backend
from ..claim_check import check_text
from ..config import Config, FactBook
from ..db import log_audit, upsert_application
from ..exporters.drive import _slug
from ..models import Application, Job
from ..prompts.templates import resume_tailor_prompt
from .baseline import baseline_from_text, compare_baselines
from .compile import compile_latex


# ----- Bullet extraction. ------------------------------------------------


# Scan \item bullets wherever they appear. We don't need to parse the
# enclosing \cventry block — extracting the bullet text is sufficient because
# our edit step is a substring replace anchored on the exact raw bullet.
_BULLET_RE = re.compile(r"\\item\s+(.+?)(?=(?:\\item\s+|\\end\{itemize\}|\Z))", re.DOTALL)


def _strip_latex(text: str) -> str:
    # Strip common formatting macros for similarity scoring (does NOT change the source).
    out = text
    out = re.sub(r"\\textbf\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\textit\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\emph\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\faGithub\\?", "", out)
    out = re.sub(r"\\\\", " ", out)
    out = re.sub(r"\\[A-Za-z@]+\*?(\[[^\]]*\])?(\{[^}]*\})?", "", out)
    # Unescape LaTeX-escaped specials so plain_text matches the user's intent.
    for esc, raw in (("\\%", "%"), ("\\&", "&"), ("\\$", "$"), ("\\#", "#"),
                     ("\\_", "_"), ("\\{", "{"), ("\\}", "}")):
        out = out.replace(esc, raw)
    out = re.sub(r"\s+", " ", out).strip()
    return out


@dataclass
class CandidateBullet:
    raw_latex: str          # exact substring in the LaTeX source (for replace)
    plain_text: str         # latex-stripped for similarity / display
    matched_fact_ids: list[str] = field(default_factory=list)
    allowed_strengthening: list[str] = field(default_factory=list)


def _bullet_overlap(a: str, b: str) -> float:
    """Token-overlap ratio between two bullets (Jaccard on lowercased word set)."""
    if not a or not b:
        return 0.0
    sa = set(re.findall(r"[a-zA-Z][a-zA-Z0-9\+\#]+", a.lower()))
    sb = set(re.findall(r"[a-zA-Z][a-zA-Z0-9\+\#]+", b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def extract_candidate_bullets(src: str, fb: FactBook,
                              overlap_threshold: float = 0.25) -> list[CandidateBullet]:
    """Find LaTeX bullets and attribute them to fact IDs (experience/project/fact)."""
    candidates: list[CandidateBullet] = []
    seen_raw: set[str] = set()
    for bm in _BULLET_RE.finditer(src):
        raw = bm.group(1).strip().rstrip(". \n\t")
        if not raw or raw in seen_raw:
            continue
        seen_raw.add(raw)
        plain = _strip_latex(raw)
        if len(plain) < 20:   # skip tiny bullets like "\item Python"
            continue
        cb = CandidateBullet(raw_latex=raw, plain_text=plain)

        # Attribute via experience bullets.
        for exp in fb.experience:
            for fb_bullet in exp.get("bullets", []) or []:
                if fb_bullet and _bullet_overlap(plain, fb_bullet) >= overlap_threshold:
                    cb.matched_fact_ids.append(exp["id"])
                    break
        # Attribute via project bullets.
        for proj in fb.projects:
            pb = proj.get("bullet", "")
            if pb and _bullet_overlap(plain, pb) >= overlap_threshold:
                cb.matched_fact_ids.append(proj["id"])
        # Attribute via explicit facts list.
        for f in fb.facts:
            corpus = " ".join([f.claim, *(f.allowed_strengthening or [])])
            if _bullet_overlap(plain, corpus) >= overlap_threshold:
                cb.matched_fact_ids.append(f.id)
                cb.allowed_strengthening.extend(f.allowed_strengthening or [])

        cb.matched_fact_ids = sorted(set(cb.matched_fact_ids))
        if cb.matched_fact_ids:
            candidates.append(cb)
    return candidates


def _facts_summary(fb: FactBook) -> str:
    lines = ["EXPERIENCE:"]
    for exp in fb.experience:
        lines.append(f"  {exp.get('id')} — {exp.get('title')} @ {exp.get('company')}")
        for b in exp.get("bullets", []) or []:
            lines.append(f"      - {b}")
    lines.append("PROJECTS:")
    for p in fb.projects:
        lines.append(f"  {p.get('id')} — {p.get('name')}: {p.get('bullet','')}")
    lines.append("FACTS WITH ALLOWED STRENGTHENING:")
    for f in fb.facts:
        if f.allowed_strengthening:
            lines.append(f"  {f.id}: {f.claim}")
            for s in f.allowed_strengthening:
                lines.append(f"      ALLOWED -> {s}")
    return "\n".join(lines)


# ----- Output bundle. ----------------------------------------------------


@dataclass
class TailorBundle:
    output_dir: Path
    tex_path: Path
    pdf_path: Path
    edits_applied: list[dict]
    edits_rejected: list[dict]
    structure_ok: bool
    compile_ok: bool
    notes: str


def _output_dir_for(cfg: Config, job: Job, when: datetime | None = None) -> Path:
    when = when or datetime.utcnow()
    out_root = cfg.expanded_output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    from ..exporters.drive import _job_disambiguator
    folder = out_root / (
        f"{when.strftime('%Y-%m-%d')}_{_slug(job.company)}"
        f"__{_slug(job.title)}__{_job_disambiguator(job)}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _stage_resume_for_compile(src_tex: Path, dest_dir: Path) -> Path:
    """Copy the source .tex AND its sibling .cls/.sty/.bib/.jpg into dest_dir.

    moderncv-based resumes need their style/class files alongside main.tex.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_dir = src_tex.parent
    for sibling in src_dir.iterdir():
        if sibling.is_file() and sibling.name != src_tex.name:
            shutil.copy2(sibling, dest_dir / sibling.name)
    dest_tex = dest_dir / src_tex.name
    shutil.copy2(src_tex, dest_tex)
    return dest_tex


def tailor_for_job(
    *, job: Job, cfg: Config, fb: FactBook, conn: sqlite3.Connection | None = None,
) -> TailorBundle:
    src_tex = cfg.expanded_resume_path
    if not src_tex.exists():
        raise FileNotFoundError(f"resume LaTeX not found: {src_tex}")
    src = src_tex.read_text(encoding="utf-8")
    base = baseline_from_text(src)

    # Candidate bullets we COULD propose to rewrite.
    candidates = extract_candidate_bullets(src, fb)

    # Build the AI prompt.
    bullets_payload = [
        {
            "text": c.plain_text,
            "allowed": c.allowed_strengthening,
            "fact_ids": c.matched_fact_ids,
        }
        for c in candidates
    ]
    backend = make_backend({"backend": cfg.ai.backend})
    sys_p, user_p, schema = resume_tailor_prompt(
        job_title=job.title, company=job.company,
        jd=(job.description_text or "")[:6000],
        bullets=bullets_payload,
        facts_summary=_facts_summary(fb),
    )
    gen = generate_json(backend, system=sys_p, user=user_p, schema=schema)

    edits_applied: list[dict] = []
    edits_rejected: list[dict] = []
    notes = gen.data.get("notes") if gen.ok else (gen.error or "ai backend returned invalid JSON")

    tailored_src = src
    if gen.ok and not gen.data.get("no_op"):
        for edit in gen.data.get("bullet_edits", []) or []:
            orig = (edit.get("original") or "").strip()
            rewrite = (edit.get("rewrite") or "").strip()
            fact_ids = edit.get("fact_ids") or []
            # Find the original in our candidates list; require an exact plain-text match.
            cand = next((c for c in candidates if c.plain_text.strip() == orig.strip()), None)
            if cand is None:
                edits_rejected.append({**edit, "why": "original bullet not found in candidates"})
                continue
            if not fact_ids or not all(
                any(fid == f.id for f in fb.facts) or
                any(fid == e.get("id") for e in fb.experience) or
                any(fid == p.get("id") for p in fb.projects)
                for fid in fact_ids
            ):
                edits_rejected.append({**edit, "why": "fact_ids not present in facts.yaml"})
                continue
            allow_src = [
                cand.plain_text, *cand.allowed_strengthening,
                *(b for e in fb.experience for b in e.get("bullets", []) or []),
                *(p.get("bullet", "") for p in fb.projects),
            ]
            check = check_text(rewrite, fb, extra_allowed_substrings=allow_src,
                               allow_numbers_from=allow_src)
            if not check.ok:
                edits_rejected.append({**edit, "why": "claim check failed: " + check.explain()})
                continue
            # Apply: replace the candidate.raw_latex with a LaTeX-safe version
            # of the rewrite. We keep it as plain text -> moderncv handles it.
            tailored_src = tailored_src.replace(cand.raw_latex, rewrite, 1)
            edits_applied.append({"original": orig, "rewrite": rewrite, "fact_ids": fact_ids})

    # Verify structure.
    cand_base = baseline_from_text(tailored_src)
    diff = compare_baselines(base, cand_base)
    structure_ok = diff.ok
    if not structure_ok:
        # Fall back to original to guarantee a structurally identical PDF.
        tailored_src = src
        edits_rejected.append({"why": "structure drift detected, falling back to original",
                               "details": diff.explain()})

    # Stage and compile.
    out_dir = _output_dir_for(cfg, job)
    staged_dir = out_dir / "_compile"
    staged_tex = _stage_resume_for_compile(src_tex, staged_dir)
    staged_tex.write_text(tailored_src, encoding="utf-8")  # overwrite with tailored
    res = compile_latex(staged_tex, output_dir=staged_dir)

    final_tex = out_dir / "resume.tex"
    final_pdf = out_dir / "resume.pdf"
    final_tex.write_text(tailored_src, encoding="utf-8")
    if res.ok and res.pdf_path:
        shutil.copy2(res.pdf_path, final_pdf)

    bundle = TailorBundle(
        output_dir=out_dir,
        tex_path=final_tex,
        pdf_path=final_pdf if res.ok else final_pdf,
        edits_applied=edits_applied,
        edits_rejected=edits_rejected,
        structure_ok=structure_ok,
        compile_ok=res.ok,
        notes=str(notes or ""),
    )

    # Write a debug log next to outputs.
    (out_dir / "tailor.log.json").write_text(json.dumps({
        "job_id": job.id,
        "company": job.company, "title": job.title,
        "edits_applied": edits_applied,
        "edits_rejected": edits_rejected,
        "structure_ok": structure_ok,
        "compile_ok": res.ok,
        "compile_log": res.log_excerpt[-1500:] if res.log_excerpt else "",
        "ai_backend": cfg.ai.backend,
        "notes": notes,
    }, indent=2), encoding="utf-8")

    if conn is not None and job.id is not None:
        from ..db import get_application_for_job
        app = get_application_for_job(conn, job.id) or Application(job_id=job.id)
        app.status = "documents_generated" if (structure_ok and res.ok) else "failed"
        app.resume_pdf_path = str(final_pdf) if res.ok else ""
        upsert_application(conn, app)
        log_audit(conn, actor="tailor", action="generate_resume", job_id=job.id,
                  detail=f"applied={len(edits_applied)} rejected={len(edits_rejected)} "
                         f"struct_ok={structure_ok} compile_ok={res.ok}")

    return bundle
