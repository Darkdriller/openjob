"""Scoring spike — research prototype, not production.

What it does:
  - Loads facts.yaml.
  - Loads N real jobs from data/job_agent.sqlite (default N=20, longest descriptions first).
  - Embeds the user's facts AND each JD (split into bullets).
  - For two representative jobs (one currently-matched and one currently-zero),
    prints a per-bullet breakdown: best-matching fact + similarity, plus the
    bullets that didn't find a fact above 0.55.

Embedding source:
  - If the env var EMBEDDINGS_URL is set, POSTs to it as an OpenAI-compatible
    /v1/embeddings endpoint (TEI / Infinity / OpenAI). Default model: BAAI/bge-m3.
  - Otherwise falls back to in-process sentence-transformers (BAAI/bge-m3 by
    default; override with EMBEDDINGS_LOCAL_MODEL). The first run downloads
    the model (~2GB). This is fine for a research spike; the production
    pipeline (handoff #006) is HTTP-only against a sidecar TEI container.

Run:
    # Option 1: against a TEI / Infinity container
    docker run -d --name tei -p 8080:80 -v $(pwd)/data/tei-cache:/data \\
        ghcr.io/huggingface/text-embeddings-inference:cpu-1.6 \\
        --model-id BAAI/bge-m3 --pooling cls
    EMBEDDINGS_URL=http://localhost:8080/v1/embeddings \\
        python scripts/scoring_spike.py

    # Option 2: in-process (slow first run; downloads bge-m3)
    pip install sentence-transformers
    python scripts/scoring_spike.py

This file does NOT write to the DB. Reads facts.yaml and the existing sqlite
file only. Throw it away once handoff #006 lands.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# Local imports — works if run from repo root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from job_agent.config import FactBook, load_facts  # noqa: E402


# ---------- Embedding source. ---------- #


def _embed_via_http(texts: list[str], url: str, model: str) -> list[list[float]]:
    """OpenAI-compatible /v1/embeddings POST. Used by TEI, Infinity, and OpenAI."""
    import httpx

    out: list[list[float]] = []
    # Batch in chunks to stay under server max-batch-tokens.
    batch = 32
    with httpx.Client(timeout=120.0) as client:
        for i in range(0, len(texts), batch):
            payload = {"model": model, "input": texts[i : i + batch]}
            r = client.post(url, json=payload)
            r.raise_for_status()
            for row in r.json()["data"]:
                out.append(row["embedding"])
    return out


def _embed_via_local(texts: list[str], model_id: str) -> list[list[float]]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise RuntimeError(
            "Neither EMBEDDINGS_URL is set nor sentence-transformers is installed.\n"
            "Either run a TEI/Infinity container and set EMBEDDINGS_URL, or:\n"
            "    pip install sentence-transformers"
        ) from e
    model = SentenceTransformer(model_id)
    vecs = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    return [list(map(float, v)) for v in vecs]


def embed(texts: list[str]) -> list[list[float]]:
    """Embed in either HTTP or local mode. Vectors are L2-normalised so cosine
    similarity reduces to a dot product."""
    url = os.environ.get("EMBEDDINGS_URL")
    if url:
        model = os.environ.get("EMBEDDINGS_MODEL", "BAAI/bge-m3")
        vecs = _embed_via_http(texts, url, model)
        # TEI / Infinity / OpenAI all return un-normalised vectors. Normalise once.
        return [_l2_normalize(v) for v in vecs]
    model_id = os.environ.get("EMBEDDINGS_LOCAL_MODEL", "BAAI/bge-m3")
    return _embed_via_local(texts, model_id)


def _l2_normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------- Fact corpus construction. ---------- #


@dataclass
class FactUnit:
    fact_id: str
    kind: str         # experience | tool | project | skill_honest | skill_learning | claim | education
    weight: float     # 1.0 default; learning skills 0.5; tools 0.8
    text: str         # the literal sentence we embed


def build_fact_corpus(fb: FactBook) -> list[FactUnit]:
    units: list[FactUnit] = []
    for exp in fb.experience:
        eid = exp.get("id") or ""
        for b in exp.get("bullets") or []:
            if b:
                units.append(FactUnit(eid, "experience", 1.0, b))
        for tool in exp.get("tools") or []:
            if tool:
                units.append(
                    FactUnit(eid, "tool", 0.8, f"I have hands-on experience with {tool}.")
                )
    for proj in fb.projects:
        pid = proj.get("id") or ""
        bullet = proj.get("bullet") or ""
        name = proj.get("name") or ""
        if bullet:
            units.append(FactUnit(pid, "project", 1.0, bullet))
        if name and bullet:
            units.append(FactUnit(pid, "project", 0.8, f"{name}: {bullet}"))
    for skill in fb.skills.get("honest") or []:
        if skill:
            units.append(
                FactUnit(f"skill_honest:{skill}", "skill_honest", 1.0,
                         f"I have hands-on experience with {skill}.")
            )
    for skill in fb.skills.get("learning") or []:
        if skill:
            units.append(
                FactUnit(f"skill_learning:{skill}", "skill_learning", 0.5,
                         f"I am currently learning {skill}.")
            )
    for f in fb.facts:
        units.append(FactUnit(f.id, "claim", 1.0, f.claim))
        for s in f.allowed_strengthening or []:
            if s:
                units.append(FactUnit(f.id, "claim", 1.0, s))
    for edu in fb.education:
        eid = edu.get("id") or ""
        deg = edu.get("degree") or ""
        notes = edu.get("notes") or ""
        if deg or notes:
            units.append(FactUnit(eid, "education", 0.7,
                                  f"{deg}. {notes}".strip(". ")))
    # Dedup on (kind, text).
    seen = set()
    out: list[FactUnit] = []
    for u in units:
        key = (u.kind, u.text)
        if key in seen or not u.text.strip():
            continue
        seen.add(key)
        out.append(u)
    return out


# ---------- JD chunking. ---------- #


_BOILERPLATE = re.compile(
    r"(about us|who we are|our (mission|values|story)|benefits|perks|"
    r"why join|equal opportunity|we are an equal|salary|compensation)",
    re.I,
)
# Treat closing-and-opening of any block element as a chunk boundary BEFORE we
# strip tags. Covers <p>, <li>, <h1..h6>, <div>, <br>. Also treats raw bullet
# glyphs / line-leading dashes as boundaries for plain-text JDs.
_BLOCK_SPLIT = re.compile(
    r"</(?:p|li|h[1-6]|div|tr|td|th)>\s*"
    r"|<(?:p|li|h[1-6]|div|tr|td|th|br)[^>]*>"
    r"|(?:^|\n)\s*[-•*·▪—–]\s+",
    re.I,
)
_TAGS = re.compile(r"<[^>]+>")
_NBSP = re.compile(r"&nbsp;|&#160;| ")


def split_requirements(description_text: str, requirements_text: str) -> list[str]:
    """Cheap heuristic split into requirement-shaped chunks."""
    text = (description_text or "") + "\n\n" + (requirements_text or "")
    # Split FIRST on block boundaries (HTML tags + bullet glyphs), THEN strip
    # any remaining inline tags from each chunk.
    parts = _BLOCK_SPLIT.split(text)
    chunks: list[str] = []
    for p in parts:
        if not p:
            continue
        p = _TAGS.sub(" ", p)
        p = _NBSP.sub(" ", p)
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) < 30:
            continue
        if _BOILERPLATE.search(p[:200]):
            continue
        chunks.append(p[:600])
    if len(chunks) < 3:
        # Fall back: strip tags then split on double-newlines.
        flat = _NBSP.sub(" ", _TAGS.sub("\n", text))
        for p in re.split(r"\n{2,}", flat):
            p = re.sub(r"\s+", " ", p).strip()
            if not p or len(p) < 30 or _BOILERPLATE.search(p[:200]):
                continue
            chunks.append(p[:600])
    # Final dedup on case-insensitive prefix.
    seen, dedup = set(), []
    for c in chunks:
        key = c[:120].lower()
        if key in seen:
            continue
        seen.add(key)
        dedup.append(c)
    return dedup[:30]   # cap so the spike doesn't blow up on enormous JDs


# ---------- DB helpers. ---------- #


@dataclass
class JobRow:
    id: int
    title: str
    company: str
    description_text: str
    requirements_text: str
    match_score: float
    score_explanation: str
    decision_status: str


def load_jobs(conn: sqlite3.Connection, n: int) -> list[JobRow]:
    rows = conn.execute(
        """
        SELECT id, title, company, description_text, requirements_text,
               match_score, score_explanation, decision_status
        FROM jobs
        WHERE length(coalesce(description_text,'')) > 200
        ORDER BY length(description_text) DESC
        LIMIT ?
        """,
        (n,),
    ).fetchall()
    return [
        JobRow(
            id=r[0], title=r[1], company=r[2],
            description_text=r[3] or "", requirements_text=r[4] or "",
            match_score=r[5] or 0.0, score_explanation=r[6] or "",
            decision_status=r[7] or "",
        )
        for r in rows
    ]


def pick_representatives(jobs: Iterable[JobRow]) -> tuple[JobRow | None, JobRow | None]:
    """One 'fit' (highest current heuristic score) and one 'miss' (zero score
    but reasonably long description so the spike has signal to compare)."""
    fit = max(jobs, key=lambda j: j.match_score, default=None)
    miss = next(
        (j for j in sorted(jobs, key=lambda j: -len(j.description_text))
         if j.match_score == 0.0 and j.id != (fit.id if fit else None)),
        None,
    )
    return fit, miss


# ---------- Scoring. ---------- #


@dataclass
class ChunkScore:
    chunk_text: str
    best_fact: FactUnit | None
    similarity: float


def score_job_breakdown(
    chunks: list[str], chunk_vecs: list[list[float]],
    facts: list[FactUnit], fact_vecs: list[list[float]],
) -> list[ChunkScore]:
    out: list[ChunkScore] = []
    for chunk_text, cv in zip(chunks, chunk_vecs):
        best_unit, best_sim = None, -1.0
        for u, fv in zip(facts, fact_vecs):
            sim = cosine(cv, fv) * u.weight
            if sim > best_sim:
                best_sim, best_unit = sim, u
        out.append(ChunkScore(chunk_text=chunk_text, best_fact=best_unit, similarity=best_sim))
    return out


def aggregate(breakdown: list[ChunkScore]) -> float:
    if not breakdown:
        return 0.0
    sims = sorted((cs.similarity for cs in breakdown), reverse=True)
    k = max(3, len(sims) // 2)
    return sum(sims[:k]) / min(k, len(sims))


def render_report(job: JobRow, breakdown: list[ChunkScore], embedding_score: float) -> str:
    lines = [
        "=" * 80,
        f"JOB #{job.id}: {job.title} @ {job.company}",
        f"  current heuristic score: {job.match_score:.1f}  decision={job.decision_status}",
        f"  current explanation: {job.score_explanation[:200]}",
        f"  EMBEDDING SCORE (mean of top-half best-bullets): {embedding_score:.3f}",
        f"  bullets considered: {len(breakdown)}",
        "",
        "Per-bullet breakdown (best matching fact + cosine sim):",
    ]
    for cs in sorted(breakdown, key=lambda x: -x.similarity):
        bullet_disp = cs.chunk_text[:140].replace("\n", " ")
        if cs.best_fact is None:
            lines.append(f"  [no match]                    {bullet_disp}")
            continue
        fact_disp = cs.best_fact.text[:80].replace("\n", " ")
        flag = (
            "MATCH " if cs.similarity >= 0.55
            else " weak " if cs.similarity >= 0.40
            else " gap  "
        )
        lines.append(
            f"  {flag} {cs.similarity:.3f}  bullet={bullet_disp!r}\n"
            f"          best_fact={cs.best_fact.fact_id}/{cs.best_fact.kind} → {fact_disp!r}"
        )
    matched = [cs for cs in breakdown if cs.similarity >= 0.55]
    gaps = [cs for cs in breakdown if cs.similarity < 0.40]
    lines.append("")
    lines.append(f"  matched_facts: {len(matched)}    gaps: {len(gaps)}")
    return "\n".join(lines)


# ---------- Entrypoint. ---------- #


def main() -> None:
    facts_path = ROOT / "facts.yaml"
    db_path = ROOT / "data" / "job_agent.sqlite"
    if not facts_path.exists():
        sys.exit(f"facts.yaml not found at {facts_path}; create it from facts.example.yaml first.")
    if not db_path.exists():
        sys.exit(f"sqlite DB not found at {db_path}; run `job-agent run-once` first to populate it.")

    fb = load_facts(facts_path)
    facts = build_fact_corpus(fb)
    print(f"facts.yaml -> {len(facts)} embeddable units", flush=True)

    with sqlite3.connect(db_path) as conn:
        jobs = load_jobs(conn, n=int(os.environ.get("SPIKE_N", "20")))
    print(f"loaded {len(jobs)} jobs from sqlite", flush=True)

    if not jobs:
        sys.exit("no jobs in DB. nothing to score.")

    # Pre-split JDs once.
    job_chunks: dict[int, list[str]] = {}
    for j in jobs:
        job_chunks[j.id] = split_requirements(j.description_text, j.requirements_text)
    total_chunks = sum(len(c) for c in job_chunks.values())
    print(f"split into {total_chunks} JD chunks across {len(jobs)} jobs", flush=True)

    fact_texts = [u.text for u in facts]
    print(f"embedding {len(fact_texts)} fact units + {total_chunks} JD chunks ...", flush=True)
    fact_vecs = embed(fact_texts)
    flat_chunks: list[tuple[int, int, str]] = []
    for j in jobs:
        for idx, c in enumerate(job_chunks[j.id]):
            flat_chunks.append((j.id, idx, c))
    chunk_vecs_flat = embed([c for _, _, c in flat_chunks])
    chunk_vecs_by_job: dict[int, list[list[float]]] = {}
    for (jid, _, _), v in zip(flat_chunks, chunk_vecs_flat):
        chunk_vecs_by_job.setdefault(jid, []).append(v)

    # Compute per-job aggregate scores.
    aggregates: list[tuple[JobRow, float, list[ChunkScore]]] = []
    for j in jobs:
        bd = score_job_breakdown(job_chunks[j.id], chunk_vecs_by_job[j.id], facts, fact_vecs)
        agg = aggregate(bd)
        aggregates.append((j, agg, bd))

    print()
    print("Per-job aggregate (sorted by embedding score):")
    for j, agg, _ in sorted(aggregates, key=lambda t: -t[1]):
        print(f"  emb={agg:.3f}  heur={j.match_score:5.1f}  #{j.id} {j.title[:60]} @ {j.company[:30]}")

    fit, miss = pick_representatives(jobs)
    if fit and miss:
        for label, j in (("REPRESENTATIVE FIT", fit), ("REPRESENTATIVE MISS", miss)):
            bd = next(b for jrow, _, b in aggregates if jrow.id == j.id)
            agg = next(a for jrow, a, _ in aggregates if jrow.id == j.id)
            print()
            print(f">>> {label} <<<")
            print(render_report(j, bd, agg))
    else:
        print("\n(could not find both a fit and a miss in the loaded set)")

    # Also dump a JSON sidecar for downstream diffs.
    out = ROOT / "data" / "spike_report.json"
    out.write_text(
        json.dumps(
            [
                {
                    "job_id": j.id, "title": j.title, "company": j.company,
                    "heuristic_score": j.match_score,
                    "embedding_score": agg,
                    "matched": [
                        {"chunk": cs.chunk_text[:200],
                         "fact_id": cs.best_fact.fact_id if cs.best_fact else None,
                         "fact_kind": cs.best_fact.kind if cs.best_fact else None,
                         "similarity": cs.similarity}
                        for cs in bd if cs.similarity >= 0.55
                    ],
                    "gaps": [
                        {"chunk": cs.chunk_text[:200], "best_similarity": cs.similarity}
                        for cs in bd if cs.similarity < 0.40
                    ],
                }
                for j, agg, bd in aggregates
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
