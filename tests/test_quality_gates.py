"""M16: quality-gate behaviour.

These tests construct adversarial inputs (a fabricating AI rewrite, a
structure-breaking rewrite) and confirm that the gate logic in
`tailor_for_job` rejects them rather than letting them through.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from job_agent.ai.backend import Backend, GenJSONResult
from job_agent.config import (
    AICfg, BrowserCfg, Config, DriveCfg, ResumeCfg, TrackingCfg, UserCfg,
    load_facts,
)
from job_agent.models import Job
from job_agent.resume.compile import have_engine
from job_agent.resume.tailor import tailor_for_job


REPO = Path(__file__).resolve().parent.parent
USER_RESUME = REPO / "examples" / "user_resume" / "main.tex"
pytestmark = pytest.mark.skipif(
    not USER_RESUME.exists(),
    reason="examples/user_resume/ is gitignored — quality-gate tests need a moderncv resume locally",
)


class FakeJSON:
    def __init__(self, payload: dict):
        self.payload = payload

    def __call__(self, *args, **kwargs) -> GenJSONResult:
        return GenJSONResult(ok=True, data=self.payload, raw="(fake)")


@pytest.fixture
def staged(tmp_path: Path):
    s = tmp_path / "resume"
    shutil.copytree(USER_RESUME.parent, s)
    return s


@pytest.fixture
def cfg(tmp_path: Path, staged: Path):
    drive = tmp_path / "drive"; drive.mkdir()
    return Config(
        user=UserCfg(city="Erlangen", country="DE", student_status="masters"),
        resume=ResumeCfg(latex_path=str(staged / "main.tex"),
                         output_dir=str(tmp_path / "out")),
        drive=DriveCfg(sync_folder=str(drive)),
        tracking=TrackingCfg(csv_path=str(tmp_path / "applications.csv")),
        browser=BrowserCfg(profile_path=str(tmp_path / ".browser")),
        ai=AICfg(backend="stub"),
    )


@pytest.fixture
def fb():
    return load_facts(REPO / "tests" / "fixtures" / "test_facts.yaml")


@pytest.fixture
def job():
    return Job(
        source="t", source_job_id="x", title="Working Student SWE",
        company="Acme", location_text="Erlangen", remote_policy="onsite",
        description_text="python", url="https://x", dedupe_key="t::x",
    )


@pytest.mark.skipif(not have_engine(), reason="no LaTeX engine")
def test_gate_rejects_fabricated_metric(cfg, fb, job):
    """A rewrite that injects a fake 99% metric must be dropped."""
    fake = {
        "no_op": False, "notes": "",
        "bullet_edits": [
            {
                "original": "Built an integrated Python-based testing tool to verify data availability across three stages in a large-scale data pipeline which reduced testing time by 30%",
                "rewrite": "Built a Python testing tool that reduced testing time by 99%.",
                "fact_ids": ["claim_ge_python_testing_tool"],
            }
        ],
    }
    with patch("job_agent.resume.tailor.generate_json", FakeJSON(fake)):
        bundle = tailor_for_job(job=job, cfg=cfg, fb=fb)
    # 99% is unsupported -> must be in rejected, not applied
    assert bundle.edits_applied == []
    assert any("claim check failed" in r.get("why", "") for r in bundle.edits_rejected)
    # Final PDF still exists (we fall back to original).
    assert bundle.compile_ok
    assert bundle.structure_ok


@pytest.mark.skipif(not have_engine(), reason="no LaTeX engine")
def test_gate_rejects_uncited_rewrite(cfg, fb, job):
    """A rewrite with no fact_ids must be dropped."""
    fake = {
        "no_op": False, "notes": "",
        "bullet_edits": [
            {
                "original": "Built an integrated Python-based testing tool to verify data availability across three stages in a large-scale data pipeline which reduced testing time by 30%",
                "rewrite": "Wrote a Python testing harness.",
                "fact_ids": [],   # missing!
            }
        ],
    }
    with patch("job_agent.resume.tailor.generate_json", FakeJSON(fake)):
        bundle = tailor_for_job(job=job, cfg=cfg, fb=fb)
    assert bundle.edits_applied == []
    assert any("fact_ids" in r.get("why", "") for r in bundle.edits_rejected)


@pytest.mark.skipif(not have_engine(), reason="no LaTeX engine")
def test_gate_rejects_unknown_fact_id(cfg, fb, job):
    fake = {
        "no_op": False, "notes": "",
        "bullet_edits": [
            {
                "original": "Built an integrated Python-based testing tool to verify data availability across three stages in a large-scale data pipeline which reduced testing time by 30%",
                "rewrite": "Wrote a Python testing harness.",
                "fact_ids": ["nope_made_up_id"],
            }
        ],
    }
    with patch("job_agent.resume.tailor.generate_json", FakeJSON(fake)):
        bundle = tailor_for_job(job=job, cfg=cfg, fb=fb)
    assert bundle.edits_applied == []
    assert any("fact_ids" in r.get("why", "") for r in bundle.edits_rejected)
