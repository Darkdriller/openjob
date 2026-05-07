"""DB roundtrip — fact + JD embedding + breakdown helpers."""

from __future__ import annotations

from job_agent.db import (
    connect, get_score_breakdown, init_db, lookup_fact_embeddings,
    lookup_jd_embeddings, upsert_fact_embeddings, upsert_jd_embeddings,
    upsert_job, upsert_score_breakdown,
)
from job_agent.models import Job


def _seed_job(conn) -> int:
    j = Job(
        source="t", source_job_id="1", title="x", company="x",
        description_text="d", dedupe_key="t::1",
    )
    return upsert_job(conn, j)


def test_fact_embeddings_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    units = [
        {"fact_id": "f1", "kind": "experience", "weight": 1.0,
         "text": "I built a thing.", "embedding": [0.1, 0.2, 0.3]},
        {"fact_id": "f2", "kind": "skill_honest", "weight": 0.8,
         "text": "I know Python.", "embedding": [0.4, 0.5, 0.6]},
    ]
    with connect() as conn:
        upsert_fact_embeddings(conn, "sha-a", units)
    with connect() as conn:
        out = lookup_fact_embeddings(conn, "sha-a")
    assert len(out) == 2
    assert out[0]["fact_id"] == "f1"
    assert out[0]["embedding"] == [0.1, 0.2, 0.3]
    assert out[1]["weight"] == 0.8


def test_fact_embeddings_replace_on_new_sha(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    with connect() as conn:
        upsert_fact_embeddings(conn, "sha-a", [
            {"fact_id": "f1", "kind": "x", "weight": 1.0,
             "text": "t1", "embedding": [1.0]},
        ])
        upsert_fact_embeddings(conn, "sha-a", [
            {"fact_id": "f2", "kind": "y", "weight": 1.0,
             "text": "t2", "embedding": [2.0]},
        ])
    with connect() as conn:
        out = lookup_fact_embeddings(conn, "sha-a")
    assert len(out) == 1 and out[0]["fact_id"] == "f2"


def test_jd_embeddings_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    chunks = [
        {"chunk_idx": 0, "text": "first chunk", "must_have": True,
         "embedding": [0.1, 0.2]},
        {"chunk_idx": 1, "text": "second chunk", "must_have": False,
         "embedding": [0.3, 0.4]},
    ]
    with connect() as conn:
        upsert_jd_embeddings(conn, "dedupe-1", "sha-1", chunks)
    with connect() as conn:
        out = lookup_jd_embeddings(conn, "dedupe-1", "sha-1")
    assert len(out) == 2
    assert out[0]["text"] == "first chunk"
    assert out[0]["must_have"] is True
    # Different jd_text_sha → no rows.
    with connect() as conn:
        miss = lookup_jd_embeddings(conn, "dedupe-1", "sha-2")
    assert miss == []


def test_score_breakdown_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db()
    with connect() as conn:
        job_id = _seed_job(conn)
        upsert_score_breakdown(
            conn,
            job_id=job_id, facts_sha="sha-a",
            embedding_score=0.78,
            matched_facts=[{"fact_id": "f1", "similarity": 0.9}],
            gaps=[{"requirement": "5y java", "best_similarity": 0.1}],
            disqualifiers=[{"kind": "language", "detail": "x", "source": "y"}],
        )
    with connect() as conn:
        bd = get_score_breakdown(conn, job_id)
    assert bd["embedding_score"] == 0.78
    assert bd["matched_facts"][0]["fact_id"] == "f1"
    assert bd["gaps"][0]["requirement"] == "5y java"
    assert bd["disqualifiers"][0]["kind"] == "language"
