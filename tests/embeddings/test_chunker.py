"""JD chunker — bullet split, boilerplate filter, cap."""

from __future__ import annotations

from job_agent.embeddings.chunker import jd_text_sha, split_requirements


def test_chunker_splits_on_html_li():
    desc = (
        "<ul>"
        "<li>Build CI/CD pipelines with Jenkins</li>"
        "<li>Write Python tooling for our data platform</li>"
        "<li>Collaborate with engineers across the org on architecture</li>"
        "</ul>"
    )
    chunks = split_requirements(desc, "")
    assert len(chunks) >= 3
    assert all("<" not in c for c in chunks)


def test_chunker_drops_boilerplate():
    desc = (
        "<p>About us: we are a fast-growing startup with a great team and many perks</p>"
        "<p>You will: own the data platform end-to-end with our existing team</p>"
    )
    chunks = split_requirements(desc, "")
    joined = "\n".join(chunks).lower()
    assert "about us" not in joined


def test_chunker_caps_chunks():
    desc = "<ul>" + "".join(
        f"<li>requirement number {i:02d} here describing some random skill</li>"
        for i in range(60)
    ) + "</ul>"
    chunks = split_requirements(desc, "")
    assert len(chunks) <= 30


def test_chunker_short_fragments_dropped():
    desc = "<p>x</p>" "<p>" + "y" * 50 + "</p>"
    chunks = split_requirements(desc, "")
    assert all(len(c) >= 30 for c in chunks)


def test_chunker_falls_back_to_double_newline_split():
    desc = (
        "Build CI/CD pipelines with Jenkins for our data platform.\n\n"
        "Write Python tooling that we use across our data team.\n\n"
        "Collaborate with engineers across the organisation."
    )
    chunks = split_requirements(desc, "")
    assert len(chunks) >= 2


def test_jd_text_sha_changes_with_text():
    a = jd_text_sha("desc1", "req1")
    b = jd_text_sha("desc2", "req1")
    assert a and b and a != b


def test_jd_text_sha_stable():
    a = jd_text_sha("desc1", "req1")
    b = jd_text_sha("desc1", "req1")
    assert a == b
