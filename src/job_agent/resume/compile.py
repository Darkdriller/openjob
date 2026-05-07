"""Compile a LaTeX resume to PDF.

Engines:
  - `tectonic` (preferred — self-contained, auto-fetches packages)
  - `latexmk`  (fallback if installed)

When the source uses non-standard bibliography commands (e.g. `multibbl`
with `\\newbibliography{journal}` + `\\newbibliography{conference}`),
tectonic alone will NOT run bibtex on the per-bibliography `.aux` files.
We detect that pattern and run a manual multi-pass:

    1. tectonic --keep-intermediates main.tex   # creates *.aux
    2. bibtex journal                           # creates journal.bbl
    3. bibtex conference                        # creates conference.bbl
    4. tectonic main.tex                        # picks up .bbl files
    5. tectonic main.tex                        # resolves cross-refs

This kicks in iff `bibtex` is on PATH and the source contains
`\\newbibliography` or `\\bibliography{` commands.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


# macOS BasicTeX/MacTeX install bin to /Library/TeX/texbin but it's only
# wired into the shell's PATH via /usr/libexec/path_helper. uv-launched
# Python processes don't inherit that. Make sure subprocess + shutil.which
# can find tectonic / bibtex / latexmk regardless.
_EXTRA_TEX_BIN = "/Library/TeX/texbin"
if os.path.isdir(_EXTRA_TEX_BIN) and _EXTRA_TEX_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _EXTRA_TEX_BIN + os.pathsep + os.environ.get("PATH", "")


_NEWBIB_RE = re.compile(r"\\newbibliography\{([^}]+)\}")
_BIB_RE = re.compile(r"\\bibliography\{([^}]+)\}")


@dataclass
class CompileResult:
    ok: bool
    engine: str                # 'tectonic' | 'latexmk' | 'none'
    pdf_path: Path | None
    log_excerpt: str
    returncode: int

    def explain(self) -> str:
        return f"engine={self.engine} rc={self.returncode}\n{self.log_excerpt}"


def _detect_engine() -> str:
    if shutil.which("tectonic"):
        return "tectonic"
    if shutil.which("latexmk"):
        return "latexmk"
    return "none"


def _bibliography_names(src: str) -> list[str]:
    """Names referenced in `\\newbibliography{...}` or `\\bibliography{...}`."""
    names: list[str] = []
    for m in _NEWBIB_RE.finditer(src):
        names.append(m.group(1).strip())
    for m in _BIB_RE.finditer(src):
        # \bibliography{file} — single-arg form
        for part in m.group(1).split(","):
            names.append(part.strip())
    return list(dict.fromkeys(n for n in names if n))


def _run_bibtex(aux_basename: str, work_dir: Path) -> tuple[int, str]:
    """Run bibtex on a single aux file. Returns (rc, log)."""
    if not shutil.which("bibtex"):
        return 127, "bibtex not on PATH"
    proc = subprocess.run(
        ["bibtex", aux_basename],
        capture_output=True, text=True, cwd=work_dir,
    )
    return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()


def compile_latex(tex_path: str | Path, *, output_dir: str | Path | None = None,
                  engine: str | None = None, keep_logs: bool = True) -> CompileResult:
    tex_path = Path(tex_path).expanduser().resolve()
    if not tex_path.exists():
        return CompileResult(ok=False, engine="none", pdf_path=None,
                             log_excerpt=f"missing tex file: {tex_path}", returncode=2)
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else tex_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    eng = engine or _detect_engine()
    src = tex_path.read_text(encoding="utf-8", errors="replace")
    bib_names = _bibliography_names(src)
    needs_bibtex = bool(bib_names) and shutil.which("bibtex") is not None

    if eng == "tectonic":
        def _tectonic_run(extra_args: list[str] | None = None) -> tuple[int, str]:
            cmd = [
                "tectonic", "--keep-logs" if keep_logs else "--print",
                "--outdir", str(out_dir),
                *(extra_args or []),
                str(tex_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tex_path.parent)
            return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()

        if needs_bibtex:
            # Pass 1: produce .aux files. --keep-intermediates leaves them in cwd.
            rc1, log1 = _tectonic_run(["--keep-intermediates"])
            # Pass 2..N: bibtex per bibliography.
            bibtex_logs = []
            for name in bib_names:
                rc_b, log_b = _run_bibtex(name, tex_path.parent)
                bibtex_logs.append(f"[bibtex {name}] rc={rc_b}\n{log_b}")
            # Pass N+1: re-run tectonic to incorporate .bbl files.
            rc2, log2 = _tectonic_run(["--keep-intermediates"])
            # Pass N+2: cross-ref resolution.
            rc3, log3 = _tectonic_run([])
            log = "\n---\n".join([log1, *bibtex_logs, log2, log3])
            rc = rc3
        else:
            rc, log = _tectonic_run([])
        pdf = out_dir / (tex_path.stem + ".pdf")
        return CompileResult(
            ok=rc == 0 and pdf.exists(),
            engine="tectonic" + ("+bibtex" if needs_bibtex else ""),
            pdf_path=pdf if pdf.exists() else None,
            log_excerpt=log[-2500:],
            returncode=rc,
        )
    if eng == "latexmk":
        cmd = [
            "latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
            f"-outdir={out_dir}",
            str(tex_path),
        ]
        # latexmk also needs absolute paths when cwd is changed.
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tex_path.parent)
        log = (proc.stdout + "\n" + proc.stderr).strip()
        pdf = out_dir / (tex_path.stem + ".pdf")
        return CompileResult(
            ok=proc.returncode == 0 and pdf.exists(),
            engine="latexmk",
            pdf_path=pdf if pdf.exists() else None,
            log_excerpt=log[-2000:],
            returncode=proc.returncode,
        )
    return CompileResult(
        ok=False, engine="none", pdf_path=None,
        log_excerpt="no LaTeX engine found on PATH (install `tectonic` or MacTeX/`latexmk`)",
        returncode=127,
    )


def have_engine() -> bool:
    return _detect_engine() != "none"
