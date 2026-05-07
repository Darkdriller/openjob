"""M1: LaTeX baseline + structure guard tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from job_agent.resume.baseline import (
    baseline_from_file,
    baseline_from_text,
    compare_baselines,
)
from job_agent.resume.compile import compile_latex, have_engine


REPO = Path(__file__).resolve().parent.parent
USER_RESUME = REPO / "examples" / "user_resume" / "main.tex"
pytestmark = pytest.mark.skipif(
    not USER_RESUME.exists(),
    reason="examples/user_resume/ is gitignored — these tests assume a moderncv resume present locally",
)


def test_baseline_extracts_real_resume_structure():
    base = baseline_from_file(USER_RESUME)
    assert "moderncv" in base.document_class
    # The resume defines \cvdoublecolumn and \Colorhref.
    assert "cvdoublecolumn" in base.defined_commands
    assert "Colorhref" in base.defined_commands
    # Top-level sections present, in order. Subsection titles also tracked
    # (so a rename of "GE Digital" -> "Apple" would also be flagged as drift).
    top_levels = ["Education", "Work Experience", "Projects", "Publications",
                  "Computer skills", "Languages"]
    found_order = [s for s in base.section_titles if s in top_levels]
    assert found_order == top_levels
    # \cventry is used many times (jobs + projects); \cvitem for skills/awards.
    assert base.macro_call_counts.get("cventry", 0) >= 6
    assert base.macro_call_counts.get("cvitem", 0) >= 4
    assert base.structural_hash  # nonempty


def test_identity_is_structural_match():
    src = USER_RESUME.read_text()
    a = baseline_from_text(src)
    b = baseline_from_text(src)
    diff = compare_baselines(a, b)
    assert diff.ok, diff.explain()


def test_inner_text_change_is_allowed():
    src = USER_RESUME.read_text()
    base = baseline_from_text(src)
    # Reword a bullet — shape unchanged, structural hash unchanged.
    tailored = src.replace(
        "Designed and developed the end-to-end full-stack architecture",
        "Architected and shipped the end-to-end full-stack platform",
    )
    cand = baseline_from_text(tailored)
    diff = compare_baselines(base, cand)
    assert diff.ok, diff.explain()


def test_section_rename_is_rejected():
    src = USER_RESUME.read_text()
    base = baseline_from_text(src)
    bad = src.replace(r"\section{Education}", r"\section{Schooling}")
    diff = compare_baselines(base, baseline_from_text(bad))
    assert not diff.ok
    assert any("section titles changed" in r for r in diff.reasons)


def test_section_reorder_is_rejected():
    src = USER_RESUME.read_text()
    base = baseline_from_text(src)
    # Swap "Projects" and "Work Experience" headings -> different order.
    bad = src.replace(r"\section{Projects}", "<<<X>>>") \
             .replace(r"\section{Work Experience}", r"\section{Projects}") \
             .replace("<<<X>>>", r"\section{Work Experience}")
    diff = compare_baselines(base, baseline_from_text(bad))
    assert not diff.ok


def test_added_cventry_is_rejected():
    src = USER_RESUME.read_text()
    base = baseline_from_text(src)
    # Add a fabricated job — drift in cventry count.
    bad = src.replace(
        r"\section{Projects}",
        r"\subsection{Acme Robotics}" "\n"
        r"\cventry{2099}{Senior Staff Engineer}{}{}{}{}" "\n"
        r"\section{Projects}",
    )
    diff = compare_baselines(base, baseline_from_text(bad))
    assert not diff.ok
    assert any("cventry" in r for r in diff.reasons)


def test_added_package_is_rejected():
    src = USER_RESUME.read_text()
    base = baseline_from_text(src)
    bad = src.replace(r"\usepackage{lipsum}", "\\usepackage{lipsum}\n\\usepackage{tikz}")
    diff = compare_baselines(base, baseline_from_text(bad))
    assert not diff.ok
    assert any("packages added" in r for r in diff.reasons)


@pytest.mark.skipif(not have_engine(), reason="no LaTeX engine on PATH")
def test_compile_real_resume_to_pdf(tmp_path: Path):
    # Copy the whole resource folder so .cls/.sty/.bib/.jpg are available.
    src_dir = USER_RESUME.parent
    dst_dir = tmp_path / "resume"
    shutil.copytree(src_dir, dst_dir)
    res = compile_latex(dst_dir / "main.tex", output_dir=dst_dir)
    assert res.ok, res.explain()
    assert res.pdf_path is not None and res.pdf_path.exists()
    assert res.pdf_path.stat().st_size > 1000
