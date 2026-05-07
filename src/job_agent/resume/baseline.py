"""LaTeX baseline + structure guard.

A "baseline" snapshot of the user's canonical LaTeX resume captures everything
the structural guard needs to reject a tailored variant that drifts: section
order, macro/command usage, package imports, and a content hash of structural
tokens (not user-text-tokens). When a tailored variant is produced, we compare
its baseline against the original and refuse to accept anything that altered
structure — only inner-bullet text is allowed to change.

This module is deliberately deterministic and dependency-free; it relies on
regex over the LaTeX source. We intentionally do *not* try to be a full LaTeX
parser — we just compare what matters for structural drift.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


# --- Regexes shared across baseline and comparison. -----------------------

_DOCCLASS_RE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\{([^}]+)\}")
_USEPACKAGE_RE = re.compile(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}")
_NEWCMD_RE = re.compile(r"\\newcommand\*?\{?\\([A-Za-z@]+)\}?")
_RENEWCMD_RE = re.compile(r"\\renewcommand\*?\{?\\([A-Za-z@]+)\}?")
_SECTION_RE = re.compile(r"\\(section|subsection|subsubsection)\*?\{([^}]*)\}")
# Macros invoked anywhere in the body (alpha-only command names).
_MACRO_USE_RE = re.compile(r"\\([A-Za-z@]+)")

# Macros that expand to user-visible structural elements; we sample these to
# detect added/removed entries (a different number of \cventry calls means the
# tailored resume has a different number of jobs/projects, which is not
# allowed).
_STRUCTURAL_MACROS = {
    "section", "subsection", "subsubsection",
    "cventry", "cvitem", "cvdoublecolumn", "proj", "role",
    "documentclass", "usepackage", "newcommand", "renewcommand",
    "begin", "end", "moderncvstyle", "moderncvcolor",
}


@dataclass
class ResumeBaseline:
    """Structural fingerprint of a LaTeX resume."""

    path: str
    document_class: str
    packages: list[str]
    defined_commands: list[str]
    section_titles: list[str]                  # in order of appearance
    macro_call_counts: dict[str, int]          # only structural macros
    structural_hash: str                       # hash over normalized structure tokens
    raw_size_bytes: int
    body_text_chars: int                       # for sanity (not used for compare)

    # For better diffs in error messages.
    raw_source_excerpt: str = ""
    extras: dict[str, str] = field(default_factory=dict)


def _strip_comments(src: str) -> str:
    out = []
    for line in src.splitlines():
        # Naive but adequate: strip everything after the first un-escaped '%'.
        idx = -1
        i = 0
        while i < len(line):
            c = line[i]
            if c == "\\":
                i += 2
                continue
            if c == "%":
                idx = i
                break
            i += 1
        out.append(line if idx == -1 else line[:idx])
    return "\n".join(out)


def _structural_token_stream(src: str) -> list[str]:
    """Sequence of tokens that define document *shape*, not text content.

    Includes: documentclass, packages, command definitions, environment
    begin/end, section commands, and the *names* (not arguments) of structural
    macros. Free-text bullet content is excluded so wording can change while
    structure stays equal.
    """
    tokens: list[str] = []
    src = _strip_comments(src)
    for m in re.finditer(
        r"\\(?:documentclass|usepackage|newcommand|renewcommand|begin|end|section|subsection|subsubsection|cventry|cvitem|cvdoublecolumn|proj|role|moderncvstyle|moderncvcolor|item|firstname|familyname|address|mobile|email|homepage|extrainfo|photo|makecvtitle|nocite|bibliography|bibliographystyle|newbibliography|title)\b\*?(?:\[[^\]]*\])*(?:\{([^}]*)\})?",
        src,
    ):
        whole = m.group(0)
        # For section/subsection, we KEEP the title as a structural token so a
        # rename of "Education" -> "Schooling" is detected as drift.
        head = whole.split("{", 1)[0]
        first_arg = m.group(1) or ""
        if head.startswith("\\section") or head.startswith("\\subsection") or head.startswith("\\subsubsection"):
            tokens.append(f"{head}|{first_arg.strip().lower()}")
        elif head.startswith("\\begin") or head.startswith("\\end"):
            tokens.append(f"{head}|{first_arg.strip().lower()}")
        else:
            tokens.append(head)  # name only, ignore content
    return tokens


def _hash_tokens(tokens: list[str]) -> str:
    h = hashlib.sha256()
    for t in tokens:
        h.update(t.encode())
        h.update(b"\n")
    return h.hexdigest()


def baseline_from_text(src: str, *, path: str = "") -> ResumeBaseline:
    src_clean = _strip_comments(src)
    doc_class_m = _DOCCLASS_RE.search(src_clean)
    document_class = doc_class_m.group(1).strip() if doc_class_m else ""
    packages = sorted({p.strip() for m in _USEPACKAGE_RE.finditer(src_clean) for p in m.group(1).split(",")})
    defined = sorted({m.group(1) for m in _NEWCMD_RE.finditer(src_clean)} |
                     {m.group(1) for m in _RENEWCMD_RE.finditer(src_clean)})
    sections = [m.group(2).strip() for m in _SECTION_RE.finditer(src_clean)]
    macro_counts: dict[str, int] = {}
    for m in _MACRO_USE_RE.finditer(src_clean):
        name = m.group(1)
        if name in _STRUCTURAL_MACROS:
            macro_counts[name] = macro_counts.get(name, 0) + 1
    tokens = _structural_token_stream(src)
    body_chars = len(re.sub(r"\\[A-Za-z@]+|\{|\}|%.*", "", src_clean))
    return ResumeBaseline(
        path=path,
        document_class=document_class,
        packages=packages,
        defined_commands=defined,
        section_titles=sections,
        macro_call_counts=macro_counts,
        structural_hash=_hash_tokens(tokens),
        raw_size_bytes=len(src.encode()),
        body_text_chars=body_chars,
        raw_source_excerpt=src[:300],
    )


def baseline_from_file(path: str | Path) -> ResumeBaseline:
    p = Path(path).expanduser()
    src = p.read_text(encoding="utf-8")
    return baseline_from_text(src, path=str(p))


# --- Comparison. ----------------------------------------------------------


@dataclass
class StructureDiff:
    ok: bool
    reasons: list[str]

    def explain(self) -> str:
        return "\n".join(self.reasons) or "(structures match)"


def compare_baselines(
    base: ResumeBaseline,
    candidate: ResumeBaseline,
    *,
    allow_macro_count_delta: int = 0,
) -> StructureDiff:
    """Compare a tailored variant against the canonical baseline.

    Disallowed drift:
      - documentclass changed
      - packages added/removed
      - newcommand set changed (user can't introduce/remove macros)
      - section titles changed in any way (rename, reorder, add, remove)
      - structural macro call counts differ by more than `allow_macro_count_delta`
      - structural_hash differs (catches anything else structural)
    """
    reasons: list[str] = []

    if base.document_class != candidate.document_class:
        reasons.append(f"document class changed: {base.document_class!r} -> {candidate.document_class!r}")

    if base.packages != candidate.packages:
        added = sorted(set(candidate.packages) - set(base.packages))
        removed = sorted(set(base.packages) - set(candidate.packages))
        if added:
            reasons.append(f"packages added: {added}")
        if removed:
            reasons.append(f"packages removed: {removed}")

    if base.defined_commands != candidate.defined_commands:
        added = sorted(set(candidate.defined_commands) - set(base.defined_commands))
        removed = sorted(set(base.defined_commands) - set(candidate.defined_commands))
        if added:
            reasons.append(f"\\newcommand set added: {added}")
        if removed:
            reasons.append(f"\\newcommand set removed: {removed}")

    if base.section_titles != candidate.section_titles:
        reasons.append(
            "section titles changed:\n"
            f"  baseline:  {base.section_titles}\n"
            f"  candidate: {candidate.section_titles}"
        )

    for macro, count in base.macro_call_counts.items():
        cand = candidate.macro_call_counts.get(macro, 0)
        if abs(cand - count) > allow_macro_count_delta:
            reasons.append(
                f"macro \\{macro} count drifted: baseline={count} candidate={cand}"
            )
    for macro in candidate.macro_call_counts.keys() - base.macro_call_counts.keys():
        reasons.append(f"unexpected new macro in candidate: \\{macro}")

    if base.structural_hash != candidate.structural_hash and not reasons:
        # Catch-all: reasons above usually surface the cause; this branch only
        # fires when nothing else above flagged it but the structural hash
        # still differs (subtle drift).
        reasons.append(
            f"structural hash differs: {base.structural_hash[:8]} != {candidate.structural_hash[:8]}"
        )

    return StructureDiff(ok=not reasons, reasons=reasons)
