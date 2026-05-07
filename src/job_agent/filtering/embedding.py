"""Embedding-based scorer.

Replaces the heuristic `score_job` when `cfg.scoring.engine == "embedding"`.
Pipeline:

  1. Load (or build + cache) fact embeddings keyed by `sha256(facts.yaml)`.
  2. Load (or build + cache) JD chunk embeddings keyed by
     `(dedupe_key, sha256(description+requirements))`.
  3. For each chunk, take the best fact match (cosine * fact weight).
  4. Aggregate: mean of the top-half best-similarities. Persist breakdown.

The cosine product is done in pure Python — at ~150 facts × 30 chunks per
job, that's <5k float ops per scored job, faster than round-tripping
through sqlite-vec.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Config, FactBook
from ..db import (
    lookup_fact_embeddings, lookup_jd_embeddings,
    upsert_fact_embeddings, upsert_jd_embeddings,
)
from ..embeddings.chunker import jd_text_sha, split_requirements
from ..embeddings.client import EmbedClient
from ..embeddings.corpus import FactUnit, build_fact_corpus, fact_corpus_sha
from ..models import Job


@dataclass
class MatchedFact:
    chunk_idx: int
    chunk_text: str
    fact_id: str
    kind: str
    fact_text: str
    similarity: float


@dataclass
class Gap:
    chunk_idx: int
    chunk_text: str
    best_similarity: float
    best_fact_id: str


@dataclass
class ScoreBreakdown:
    score: float
    matched: list[MatchedFact] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    chunks_considered: int = 0
    facts_sha: str = ""
    note: str = ""


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _ensure_fact_embeddings(
    conn: sqlite3.Connection,
    client: EmbedClient,
    fb: FactBook,
    facts_path: str | Path,
) -> tuple[str, list[FactUnit], list[list[float]]]:
    sha = fact_corpus_sha(facts_path)
    units = build_fact_corpus(fb)
    cached = lookup_fact_embeddings(conn, sha)
    if cached and len(cached) == len(units):
        # Reuse cached embeddings, but rebuild the FactUnit list so the
        # in-memory order matches the DB order.
        units = [
            FactUnit(c["fact_id"], c["kind"], float(c["weight"]), c["text"])
            for c in cached
        ]
        vecs = [c["embedding"] for c in cached]
        return sha, units, vecs

    texts = [u.text for u in units]
    vecs = client.embed(texts) if texts else []
    upsert_fact_embeddings(
        conn,
        sha,
        [
            {
                "fact_id": u.fact_id, "kind": u.kind, "weight": u.weight,
                "text": u.text, "embedding": vec,
            }
            for u, vec in zip(units, vecs)
        ],
    )
    return sha, units, vecs


def _ensure_jd_embeddings(
    conn: sqlite3.Connection,
    client: EmbedClient,
    job: Job,
    cfg: Config,
) -> tuple[list[str], list[list[float]], str]:
    sha = jd_text_sha(job.description_text, job.requirements_text)
    cached = lookup_jd_embeddings(conn, job.dedupe_key, sha)
    if cached:
        chunks = [c["text"] for c in cached]
        vecs = [c["embedding"] for c in cached]
        return chunks, vecs, sha

    chunks = split_requirements(
        job.description_text,
        job.requirements_text,
        chunk_min_chars=cfg.embeddings.chunk_min_chars,
        chunk_max_chars=cfg.embeddings.chunk_max_chars,
    )
    if not chunks:
        return [], [], sha
    vecs = client.embed(chunks)
    upsert_jd_embeddings(
        conn,
        job.dedupe_key,
        sha,
        [
            {"chunk_idx": i, "text": c, "must_have": False, "embedding": v}
            for i, (c, v) in enumerate(zip(chunks, vecs))
        ],
    )
    return chunks, vecs, sha


def _score_chunks(
    chunks: list[str],
    chunk_vecs: list[list[float]],
    units: list[FactUnit],
    fact_vecs: list[list[float]],
    *,
    matched_threshold: float,
    gap_threshold: float,
) -> tuple[float, list[MatchedFact], list[Gap]]:
    if not chunks or not fact_vecs:
        return 0.0, [], []

    matched: list[MatchedFact] = []
    gaps: list[Gap] = []
    sims: list[float] = []
    for i, (chunk_text, cv) in enumerate(zip(chunks, chunk_vecs)):
        best_unit: FactUnit | None = None
        best_sim = -1.0
        best_fv: list[float] | None = None
        for u, fv in zip(units, fact_vecs):
            sim = cosine(cv, fv) * u.weight
            if sim > best_sim:
                best_sim = sim
                best_unit = u
                best_fv = fv
        sims.append(best_sim)
        if best_unit is None:
            continue
        if best_sim >= matched_threshold:
            matched.append(
                MatchedFact(
                    chunk_idx=i,
                    chunk_text=chunk_text,
                    fact_id=best_unit.fact_id,
                    kind=best_unit.kind,
                    fact_text=best_unit.text,
                    similarity=best_sim,
                )
            )
        elif best_sim < gap_threshold:
            gaps.append(
                Gap(
                    chunk_idx=i,
                    chunk_text=chunk_text,
                    best_similarity=best_sim,
                    best_fact_id=best_unit.fact_id,
                )
            )
    sorted_sims = sorted(sims, reverse=True)
    k = max(3, len(sorted_sims) // 2)
    score = sum(sorted_sims[:k]) / min(k, len(sorted_sims) or 1)
    score = max(0.0, min(1.0, score))
    return score, matched, gaps


def embedding_score(
    job: Job,
    fb: FactBook,
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    facts_path: str | Path,
    client: EmbedClient,
) -> ScoreBreakdown:
    """Compute a 0..1 fit score for `job` using embedding similarity.

    Returns a `ScoreBreakdown` with the per-chunk best-match list and gaps.
    Persists the JD embeddings and the breakdown to the existing connection's
    DB; callers commit when the surrounding transaction completes.
    """
    if len((job.description_text or "").strip()) < 200:
        return ScoreBreakdown(
            score=0.0,
            matched=[], gaps=[],
            chunks_considered=0,
            facts_sha=fact_corpus_sha(facts_path),
            note="description too short for reliable embedding score (<200 chars)",
        )

    facts_sha, units, fact_vecs = _ensure_fact_embeddings(conn, client, fb, facts_path)
    chunks, chunk_vecs, _jd_sha = _ensure_jd_embeddings(conn, client, job, cfg)
    if not chunks:
        return ScoreBreakdown(
            score=0.0,
            matched=[], gaps=[],
            chunks_considered=0,
            facts_sha=facts_sha,
            note="no parseable chunks in description",
        )

    score, matched, gaps = _score_chunks(
        chunks, chunk_vecs, units, fact_vecs,
        matched_threshold=cfg.scoring.matched_threshold,
        gap_threshold=cfg.scoring.gap_threshold,
    )
    return ScoreBreakdown(
        score=score,
        matched=matched,
        gaps=gaps,
        chunks_considered=len(chunks),
        facts_sha=facts_sha,
    )


def breakdown_to_json(breakdown: ScoreBreakdown) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matched_json = [
        {
            "chunk_idx": m.chunk_idx,
            "requirement": m.chunk_text,
            "fact_id": m.fact_id,
            "kind": m.kind,
            "fact_text": m.fact_text,
            "similarity": m.similarity,
        }
        for m in breakdown.matched
    ]
    gaps_json = [
        {
            "chunk_idx": g.chunk_idx,
            "requirement": g.chunk_text,
            "best_similarity": g.best_similarity,
            "best_fact_id": g.best_fact_id,
        }
        for g in breakdown.gaps
    ]
    return matched_json, gaps_json
