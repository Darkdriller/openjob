"""Embedding scorer — fixture cosines via a controllable fake client.

We don't run a real model. Instead we return hand-crafted vectors that
make cosine similarity deterministic, then assert the matched/gap logic
and aggregate score behave as the design doc specifies.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from job_agent.config import (
    AICfg, AutomationCfg, BrowserCfg, Config, DriveCfg, EmbeddingsCfg,
    ResumeCfg, ScheduleCfg, ScoringCfg, TargetsCfg, TrackingCfg, UserCfg,
    load_facts,
)
from job_agent.db import connect, init_db, upsert_job
from job_agent.embeddings.client import EmbedClient
from job_agent.filtering.embedding import (
    breakdown_to_json, embedding_score,
)
from job_agent.models import Job


REPO = Path(__file__).resolve().parents[2]
FACTS = REPO / "tests" / "fixtures" / "test_facts.yaml"


class FakeClient(EmbedClient):
    """Returns a vector keyed on a token-presence rule.

    Texts containing {"python", "jenkins", "rust"} get unit vectors along
    dims 0/1/2 respectively. Anything else hashes into dims 3..63 and is
    therefore orthogonal to the named tokens — cosine similarity is zero.
    """

    DIM = 64

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            v = [0.0] * self.DIM
            if "jenkins" in low:
                v[1] = 1.0
            elif "python" in low:
                v[0] = 1.0
            elif "rust" in low:
                v[2] = 1.0
            else:
                v = _hashed_unit_offset(low, self.DIM)
            out.append(v)
        return out


def _hashed_unit_offset(text: str, dim: int) -> list[float]:
    """Unit vector with mass only on dims >= 3 — orthogonal to keyword vectors."""
    import hashlib
    digest = hashlib.sha256(text.encode()).digest()
    raw = [0.0, 0.0, 0.0]
    for i in range(3, dim):
        raw.append((digest[i % len(digest)] - 128) / 128.0)
    n = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / n for x in raw]


def _make_cfg() -> Config:
    return Config(
        user=UserCfg(name="T", city="Erlangen", country="DE",
                     eu_remote_allowed=True),
        targets=TargetsCfg(role_titles=["Working Student SWE"], skills=["python"],
                           minimum_match_score=40),
        resume=ResumeCfg(),
        drive=DriveCfg(),
        tracking=TrackingCfg(),
        browser=BrowserCfg(),
        automation=AutomationCfg(),
        schedule=ScheduleCfg(),
        ai=AICfg(backend="stub"),
        embeddings=EmbeddingsCfg(backend="stub", dim=64),
        scoring=ScoringCfg(engine="embedding",
                          matched_threshold=0.55, gap_threshold=0.40),
    )


def test_embedding_score_high_when_jd_matches_facts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()

    cfg = _make_cfg()
    fb = load_facts(FACTS)
    description = (
        "<ul>"
        "<li>Build CI/CD pipelines with Jenkins to streamline our deploys</li>"
        "<li>Write Python data tooling that the team uses every day</li>"
        "<li>Collaborate with the data platform team on architecture decisions</li>"
        "</ul>"
        + ("Filler text. " * 30)
    )
    job = Job(
        source="t", source_job_id="1", title="Working Student SWE",
        company="Acme", description_text=description,
        dedupe_key="t::1", location_text="Erlangen, Germany",
    )
    with connect() as conn:
        job.id = upsert_job(conn, job)
        bd = embedding_score(
            job, fb, conn, cfg, facts_path=FACTS, client=FakeClient(),
        )

    assert bd.chunks_considered >= 2
    # The fixture facts include Jenkins + Python bullets — both should match.
    matched_kinds = {m.kind for m in bd.matched}
    assert matched_kinds, f"expected matched facts, got: {bd.matched}"
    assert bd.score > 0.5


def test_embedding_score_low_when_no_overlap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()

    cfg = _make_cfg()
    fb = load_facts(FACTS)
    description = (
        "<ul>"
        "<li>Lead our underwater basket-weaving research effort end-to-end</li>"
        "<li>Compose original symphonies for the company-wide summer festival</li>"
        "<li>Sail competitive yachts at international regattas every weekend</li>"
        "</ul>"
        + ("Filler. " * 60)
    )
    job = Job(
        source="t", source_job_id="2", title="Yacht Coach",
        company="Acme", description_text=description, dedupe_key="t::2",
    )
    with connect() as conn:
        job.id = upsert_job(conn, job)
        bd = embedding_score(
            job, fb, conn, cfg, facts_path=FACTS, client=FakeClient(),
        )
    # Low overlap → low score (FakeClient hashes everything not python/jenkins/rust).
    assert bd.score < 0.55


def test_embedding_score_short_description_returns_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    cfg = _make_cfg()
    fb = load_facts(FACTS)
    job = Job(
        source="t", source_job_id="3", title="x",
        company="x", description_text="too short", dedupe_key="t::3",
    )
    with connect() as conn:
        job.id = upsert_job(conn, job)
        bd = embedding_score(
            job, fb, conn, cfg, facts_path=FACTS, client=FakeClient(),
        )
    assert bd.score == 0.0
    assert "too short" in bd.note


def test_embedding_score_caches_facts(tmp_path, monkeypatch):
    """Second call should not call client.embed for facts again."""
    monkeypatch.chdir(tmp_path)
    init_db()
    cfg = _make_cfg()
    fb = load_facts(FACTS)
    description = "<p>" + " ".join(["build python tools"] * 15) + "</p>" + ("x" * 200)
    job = Job(
        source="t", source_job_id="4", title="x", company="x",
        description_text=description, dedupe_key="t::4",
    )

    call_count = {"n": 0}

    class CountingClient(FakeClient):
        def embed(self, texts):
            call_count["n"] += 1
            return super().embed(texts)

    with connect() as conn:
        job.id = upsert_job(conn, job)
        c = CountingClient()
        embedding_score(job, fb, conn, cfg, facts_path=FACTS, client=c)
        first_calls = call_count["n"]
        embedding_score(job, fb, conn, cfg, facts_path=FACTS, client=c)
        second_calls = call_count["n"]

    # Second call should be a full cache hit: zero extra calls to embed.
    assert second_calls == first_calls, (
        f"expected cache hit, got {second_calls - first_calls} extra calls"
    )


def test_breakdown_to_json_shape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    cfg = _make_cfg()
    fb = load_facts(FACTS)
    description = (
        "<ul>"
        "<li>Build python data tooling for the team’s analytics platform</li>"
        "<li>Maintain Jenkins pipelines for the deployment system end-to-end</li>"
        "<li>Manage k8s clusters used by the analytics platform every day</li>"
        "</ul>"
        + ("filler. " * 30)
    )
    job = Job(
        source="t", source_job_id="5", title="x", company="x",
        description_text=description, dedupe_key="t::5",
    )
    with connect() as conn:
        job.id = upsert_job(conn, job)
        bd = embedding_score(
            job, fb, conn, cfg, facts_path=FACTS, client=FakeClient(),
        )
    matched, gaps = breakdown_to_json(bd)
    for m in matched:
        assert {"chunk_idx", "requirement", "fact_id", "kind", "fact_text",
                "similarity"}.issubset(m.keys())
    for g in gaps:
        assert {"chunk_idx", "requirement", "best_similarity",
                "best_fact_id"}.issubset(g.keys())
