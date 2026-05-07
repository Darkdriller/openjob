"""Fact corpus builder — count + dedup smoke tests."""

from __future__ import annotations

from pathlib import Path

from job_agent.config import load_facts
from job_agent.embeddings.corpus import (
    build_fact_corpus, fact_corpus_sha, valid_fact_ids,
)


REPO = Path(__file__).resolve().parents[2]
FACTS = REPO / "tests" / "fixtures" / "test_facts.yaml"


def test_corpus_has_units():
    fb = load_facts(FACTS)
    units = build_fact_corpus(fb)
    assert len(units) > 0
    # All units have non-empty text and a fact_id.
    for u in units:
        assert u.text.strip()
        assert u.fact_id


def test_corpus_dedupes_on_text_kind():
    fb = load_facts(FACTS)
    units = build_fact_corpus(fb)
    seen = set()
    for u in units:
        key = (u.kind, u.text)
        assert key not in seen, f"duplicate unit: {key}"
        seen.add(key)


def test_corpus_includes_kinds_we_expect():
    fb = load_facts(FACTS)
    units = build_fact_corpus(fb)
    kinds = {u.kind for u in units}
    # The fixture has experience, projects, skills.honest, education, facts.
    assert "experience" in kinds
    assert "skill_honest" in kinds
    assert "claim" in kinds


def test_fact_corpus_sha_changes_with_file_contents(tmp_path):
    p = tmp_path / "facts.yaml"
    p.write_text("identity: {name: A}\nfacts: []\n")
    h1 = fact_corpus_sha(p)
    p.write_text("identity: {name: B}\nfacts: []\n")
    h2 = fact_corpus_sha(p)
    assert h1 and h2 and h1 != h2


def test_valid_fact_ids_includes_experience_and_facts():
    fb = load_facts(FACTS)
    ids = valid_fact_ids(fb)
    assert "exp_ge_digital_001" in ids
    assert "claim_ge_jenkins_pipeline" in ids
