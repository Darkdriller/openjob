"""M0 + M2 tests: config + facts loaders, claim checker."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from job_agent.claim_check import check_text
from job_agent.config import load_config, load_facts


REPO = Path(__file__).resolve().parent.parent


def test_load_example_config():
    cfg = load_config(REPO / "tests" / "fixtures" / "test_config.yaml")
    assert cfg.user.city == "Erlangen"
    assert cfg.user.country == "DE"
    assert cfg.user.onsite_radius_km == 25
    assert cfg.automation.pause_before_submit is True
    assert cfg.targets.minimum_match_score == 40


def test_load_example_facts():
    fb = load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")
    assert fb.identity["name"]   # populated
    assert any(f.id == "claim_ge_jenkins_pipeline" for f in fb.facts)
    assert "python" in fb.honest_skills_lower
    # No duplicate fact IDs.
    ids = [f.id for f in fb.facts]
    assert len(ids) == len(set(ids))


def test_facts_missing_keys_raises(tmp_path: Path):
    bad = tmp_path / "facts.yaml"
    bad.write_text(
        textwrap.dedent(
            """
            facts:
              - id: x
                claim: "missing type"
            """
        )
    )
    with pytest.raises(ValueError, match="missing required keys"):
        load_facts(bad)


def test_facts_duplicate_ids_raises(tmp_path: Path):
    bad = tmp_path / "facts.yaml"
    bad.write_text(
        textwrap.dedent(
            """
            facts:
              - {id: dup, type: project, claim: "a"}
              - {id: dup, type: project, claim: "b"}
            """
        )
    )
    with pytest.raises(ValueError, match="duplicate fact id"):
        load_facts(bad)


def test_claim_check_allows_supported_text():
    fb = load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")
    bullet = "Built a CI/CD pipeline with Jenkins to deploy artifacts to AWS ELB."
    res = check_text(bullet, fb)
    assert res.ok, res.explain()


def test_claim_check_blocks_prohibited_phrase():
    fb = load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")
    res = check_text("Led a team of 12 senior engineers.", fb)
    assert not res.ok
    assert any(i.rule == "prohibited" for i in res.issues)


def test_claim_check_blocks_unsupported_metric():
    fb = load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")
    # 99% is not in any fact -> should be flagged.
    res = check_text("Reduced testing time by 99%.", fb)
    assert not res.ok
    assert any(i.rule == "fabricated_metric" for i in res.issues)


def test_claim_check_allows_known_metric():
    fb = load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")
    # 30% is anchored in claim_ge_python_testing_tool.
    res = check_text("Reduced testing time by 30%.", fb)
    assert res.ok, res.explain()


def test_claim_check_warns_unknown_company():
    fb = load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")
    res = check_text("Worked at Acme Robotics on autonomous drones.", fb)
    # "Acme Robotics" is not anchored -> warning at minimum.
    assert any(i.snippet == "Acme Robotics" for i in res.issues)
