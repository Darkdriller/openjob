"""Continuous runner.

`run_once` does one full discovery + filter cycle:

  1. Fetch jobs from configured sources (currently: only manual + per-source
     entries listed in `config.yaml` under `targets.boards`, if any).
  2. Run location/visa/ranking on every newly stored job.
  3. Decide `decision_status`: matched | needs_review | rejected_by_filter.

`run_daemon` schedules `run_once` on `cfg.schedule.interval_minutes`, with
graceful Ctrl-C handling and per-source error isolation.

We intentionally do NOT auto-generate documents in the runner — that step
costs LaTeX compile time and (when configured) AI calls, so the user reviews
the matched queue and runs `job-agent generate <id>` for chosen jobs.
"""

from __future__ import annotations

import signal
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .collectors import ashby, greenhouse, lever, workday
from .config import load_config, load_facts
from .db import (
    connect, get_score_breakdown, init_db, list_jobs, log_audit,
    replace_disqualifiers, update_job_filter_results, upsert_job,
    upsert_score_breakdown,
)
from .embeddings.chunker import jd_text_sha
from .embeddings.corpus import fact_corpus_sha
from .filtering.disqualifiers import disqualify, serialize_disqualifiers
from .filtering.ranking import score_job
from .filtering.visa import classify_visa_verdict
from .models import Disqualifier, Job


# Decision states the user (or a downstream stage) has committed to. The
# runner must not clobber these on a rerun — re-scoring a `submitted` or
# `skipped_by_user` job would silently undo the human's call.
STICKY_DECISIONS: frozenset[str] = frozenset({
    "skipped_by_user",
    "submitted",
    "exported",
    "documents_generated",
    "autofill_started",
})


@dataclass
class RunSummary:
    started_at: str
    finished_at: str
    new_jobs: int = 0
    rescored: int = 0
    matched: int = 0
    needs_review: int = 0
    rejected: int = 0
    disqualified: int = 0
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"run {self.started_at} -> {self.finished_at}\n"
            f"  collected:    {self.new_jobs}\n"
            f"  rescored:     {self.rescored}\n"
            f"  matched:      {self.matched}\n"
            f"  review:       {self.needs_review}\n"
            f"  rejected:     {self.rejected}\n"
            f"  disqualified: {self.disqualified}\n"
            + (f"  errors:       {self.errors}\n" if self.errors else "")
        )


def _collect_one_source(name: str, fn, *args) -> tuple[list[Job], str | None]:
    try:
        return fn(*args), None
    except Exception as e:
        return [], f"{name}: {e}"


def run_once(*, config_path: Path, facts_path: Path, dry_run: bool = False) -> RunSummary:
    cfg = load_config(config_path)
    fb = load_facts(facts_path)
    init_db()
    started = datetime.utcnow().isoformat(timespec="seconds")
    summary = RunSummary(started_at=started, finished_at=started)

    # Lazily build the embedding client so the heuristic path stays
    # zero-cost (no httpx connect, no model load).
    embed_client = None
    if (cfg.scoring.engine or "heuristic") == "embedding":
        from .embeddings.client import build_client
        embed_client = build_client(cfg.embeddings)

    new_jobs: list[Job] = []
    boards = cfg.targets.boards
    for board in boards.greenhouse:
        jobs, err = _collect_one_source(f"greenhouse:{board}", greenhouse.fetch_board, board)
        new_jobs.extend(jobs)
        if err:
            summary.errors.append(err)
    for company in boards.lever:
        jobs, err = _collect_one_source(f"lever:{company}", lever.fetch_company, company)
        new_jobs.extend(jobs)
        if err:
            summary.errors.append(err)
    for org in boards.ashby:
        jobs, err = _collect_one_source(f"ashby:{org}", ashby.fetch_org, org)
        new_jobs.extend(jobs)
        if err:
            summary.errors.append(err)
    for entry in boards.workday:
        if not isinstance(entry, dict):
            summary.errors.append(f"workday: entry must be a mapping, got {type(entry).__name__}")
            continue
        tenant = entry.get("tenant")
        site = entry.get("site")
        wd = entry.get("wd")
        if not (tenant and site and wd):
            summary.errors.append(f"workday: entry missing tenant/site/wd: {entry}")
            continue
        searches = entry.get("searches") or []
        facets = entry.get("facets") or {}
        jobs, err = _collect_one_source(
            f"workday:{tenant}",
            lambda t=tenant, s=site, w=int(wd), q=searches, f=facets:
                workday.fetch_company_filtered(
                    t, s, w, searches=q, applied_facets=f,
                ),
        )
        new_jobs.extend(jobs)
        if err:
            summary.errors.append(err)

    cap = cfg.schedule.max_jobs_per_run or len(new_jobs)
    new_jobs = new_jobs[:cap]

    # Track jobs that survive disqualifiers and get an embedding score —
    # the rubric stage (handoff #007) runs on the top X% of these.
    embedding_candidates: list[tuple[int, float]] = []

    with connect() as conn:
        for job in new_jobs:
            if not dry_run:
                upsert_job(conn, job)
                log_audit(conn, actor="runner", action="collect", detail=f"{job.source}:{job.title}")
            summary.new_jobs += 1
        # Re-score everything (new + previously stored).
        min_score = float(cfg.targets.minimum_match_score or 0)
        engine = (cfg.scoring.engine or "heuristic").lower()
        current_facts_sha = fact_corpus_sha(facts_path) if engine == "embedding" else ""
        for job in list_jobs(conn, limit=10000):
            # 0. Stuck states — never clobber a user-driven decision.
            if job.decision_status in STICKY_DECISIONS:
                continue

            # 1. Hard gates first — disqualifier engine short-circuits.
            disq = disqualify(job, cfg, fb)
            visa = classify_visa_verdict(job, cfg, fb).status

            # If a previous rubric pass raised disqualifiers and the JD/facts
            # haven't changed since, those verdicts are still valid — fold
            # them into the current disqualifier list so the demotion sticks.
            if engine == "embedding":
                cached = get_score_breakdown(conn, job.id)
                current_jd_sha = jd_text_sha(job.description_text, job.requirements_text)
                if (
                    cached
                    and cached.get("facts_sha") == current_facts_sha
                    and cached.get("jd_text_sha") == current_jd_sha
                ):
                    seen = {(d.kind, d.detail, d.source) for d in disq}
                    for d in cached.get("disqualifiers") or []:
                        key = (d.get("kind"), d.get("detail"), d.get("source"))
                        if d.get("source") == "rubric_llm" and key not in seen:
                            disq.append(
                                Disqualifier(
                                    kind=d["kind"], detail=d["detail"],
                                    source=d["source"],
                                )
                            )

            if disq:
                if not dry_run:
                    replace_disqualifiers(conn, job.id, disq)
                    update_job_filter_results(
                        conn, job.id,
                        visa_status=visa,
                        match_score=0.0,
                        score_explanation="disqualified: " + ", ".join(d.kind for d in disq),
                        decision_status="rejected_by_disqualifier",
                    )
                summary.rescored += 1
                summary.disqualified += 1
                continue

            # 2. No disqualifiers — wipe any stale rows and continue to scoring.
            if not dry_run:
                replace_disqualifiers(conn, job.id, [])

            # 3. Score: either heuristic (legacy) or embedding (engine flag).
            if embed_client is not None:
                from .filtering.embedding import (
                    breakdown_to_json, embedding_score,
                )
                try:
                    breakdown = embedding_score(
                        job, fb, conn, cfg,
                        facts_path=facts_path, client=embed_client,
                    )
                except Exception as e:
                    summary.errors.append(f"embedding_score #{job.id}: {e}")
                    if not dry_run:
                        update_job_filter_results(
                            conn, job.id,
                            visa_status=visa, match_score=0.0,
                            score_explanation=f"embedding_score failed: {e}",
                            decision_status="failed",
                        )
                    summary.rescored += 1
                    continue
                score = round(breakdown.score * 100, 1)
                why = (
                    f"emb={breakdown.score:.2f} matched={len(breakdown.matched)} "
                    f"gaps={len(breakdown.gaps)}"
                )
                if breakdown.note:
                    why += f"; {breakdown.note}"
                current_jd_sha = jd_text_sha(job.description_text, job.requirements_text)
                if not dry_run:
                    matched_json, gaps_json = breakdown_to_json(breakdown)
                    # Preserve existing rubric verdict (if any) on this row —
                    # the rubric pass below decides whether to overwrite or
                    # reuse it. Without this, the embedding stage would null
                    # out a still-valid rubric_score on every cycle.
                    cached = get_score_breakdown(conn, job.id)
                    keep_rubric = (
                        cached
                        and cached.get("facts_sha") == breakdown.facts_sha
                        and cached.get("jd_text_sha") == current_jd_sha
                    )
                    upsert_score_breakdown(
                        conn,
                        job_id=job.id,
                        facts_sha=breakdown.facts_sha,
                        jd_text_sha=current_jd_sha,
                        embedding_score=breakdown.score,
                        matched_facts=matched_json,
                        gaps=gaps_json,
                        disqualifiers=serialize_disqualifiers(disq),
                        rubric_score=cached.get("rubric_score") if keep_rubric else None,
                        final_score=cached.get("final_score") if keep_rubric else None,
                        location_verdict=cached.get("location_verdict") if keep_rubric else None,
                        location_reason=cached.get("location_reason") if keep_rubric else None,
                        rubric_notes=cached.get("rubric_notes") if keep_rubric else None,
                    )
                # Stash for the rubric pass.
                if breakdown.chunks_considered > 0:
                    embedding_candidates.append((job.id, breakdown.score))
            else:
                score, why = score_job(job, cfg, fb)

            if score < min_score:
                decision = "rejected_by_filter"
                why = (why or "") + f"; below minimum_match_score ({min_score})"
            elif visa == "review":
                decision = "needs_review"
            else:
                decision = "matched"
            if not dry_run:
                update_job_filter_results(
                    conn, job.id,
                    visa_status=visa,
                    match_score=score, score_explanation=why,
                    decision_status=decision,
                )
            summary.rescored += 1
            if decision == "matched":
                summary.matched += 1
            elif decision == "needs_review":
                summary.needs_review += 1
            elif decision == "rejected_by_filter":
                summary.rejected += 1

        # ---------- Rubric LLM pass (handoff #007) ---------- #
        if (
            embed_client is not None
            and cfg.scoring.rubric_enabled
            and embedding_candidates
            and not dry_run
        ):
            _run_rubric_pass(
                conn=conn,
                cfg=cfg, fb=fb,
                candidates=embedding_candidates,
                min_score=min_score,
                summary=summary,
            )

    summary.finished_at = datetime.utcnow().isoformat(timespec="seconds")
    return summary


def _apply_cached_rubric(
    *,
    conn,
    job_id: int,
    bd_row: dict,
    min_score: float,
    summary: "RunSummary",
) -> None:
    """Reapply a cached rubric verdict without calling the LLM again.

    Used when the breakdown row's (facts_sha, jd_text_sha) match the
    current facts.yaml + JD body. Restores the previous final_score,
    location_verdict, and any rubric-raised disqualifiers so the job's
    decision_status reflects the original verdict.
    """
    persisted_disq_rows = bd_row.get("disqualifiers") or []
    rubric_disqs = [
        Disqualifier(
            kind=d["kind"], detail=d["detail"], source=d["source"],
        )
        for d in persisted_disq_rows
        if d.get("source") == "rubric_llm"
    ]
    location_verdict = bd_row.get("location_verdict")
    if rubric_disqs:
        replace_disqualifiers(conn, job_id, rubric_disqs)
        update_job_filter_results(
            conn, job_id,
            location_status=location_verdict,
            match_score=0.0,
            score_explanation=(
                "disqualified: "
                + ", ".join(d.kind for d in rubric_disqs)
                + " (cached rubric)"
            ),
            decision_status="rejected_by_disqualifier",
        )
        summary.disqualified += 1
        return

    # The per-job loop already bumped matched/needs_review/rejected based on
    # the embedding score. Don't double-count here — just rewrite the row so
    # the cached final_score and location_verdict show up in the queue.
    final = bd_row.get("final_score")
    if final is None:
        final = bd_row.get("embedding_score") or 0.0
    score_pct = round(float(final) * 100, 1)
    why = (
        f"emb={float(bd_row.get('embedding_score') or 0.0):.2f} "
        f"rub={float(bd_row.get('rubric_score') or 0.0):.2f} "
        f"loc={location_verdict or 'unknown'} (cached rubric)"
    )
    if score_pct < min_score:
        decision = "rejected_by_filter"
        why += f"; below minimum_match_score ({min_score})"
    elif location_verdict == "review":
        decision = "needs_review"
    else:
        decision = "matched"
    update_job_filter_results(
        conn, job_id,
        location_status=location_verdict,
        match_score=score_pct,
        score_explanation=why,
        decision_status=decision,
    )


def _run_rubric_pass(
    *,
    conn,
    cfg,
    fb,
    candidates: list[tuple[int, float]],
    min_score: float,
    summary: "RunSummary",
) -> None:
    """Run the rubric LLM on the top X% of embedding-scored jobs."""
    from .ai.backend import make_backend
    from .db import get_job
    from .filtering.embedding import (
        Gap, MatchedFact, ScoreBreakdown,
    )
    from .filtering.rubric_llm import rubric_score

    fraction = max(0.0, min(1.0, float(cfg.scoring.rubric_top_fraction or 0.0)))
    if fraction <= 0:
        return
    sorted_candidates = sorted(candidates, key=lambda t: -t[1])
    n = max(1, int(len(sorted_candidates) * fraction))
    top = sorted_candidates[:n]

    backend = None    # built lazily — skip the whole construction if every
                      # job is a cache hit and we never need an LLM call.

    for job_id, _emb in top:
        job = get_job(conn, job_id)
        if job is None:
            continue
        bd_row = get_score_breakdown(conn, job_id)
        if not bd_row:
            continue

        # ---------- cache check ---------- #
        # The embedding stage just ran for this job and persisted a row keyed
        # on the current facts_sha. If that same row already has a rubric
        # verdict for the same jd_text_sha, the JD body hasn't changed since
        # we last rubric'd it — reuse the verdict and skip the LLM call.
        current_jd_sha = jd_text_sha(job.description_text, job.requirements_text)
        is_fresh_rubric = (
            bd_row.get("rubric_score") is not None
            and bd_row.get("jd_text_sha") == current_jd_sha
        )
        if is_fresh_rubric:
            _apply_cached_rubric(
                conn=conn, job_id=job_id, bd_row=bd_row,
                min_score=min_score, summary=summary,
            )
            continue

        if backend is None:
            backend = make_backend({"backend": cfg.ai.backend or "stub",
                                    "reset_after_calls": cfg.ai.reset_after_calls})

        # Reconstruct a ScoreBreakdown from the persisted row (only the fields
        # the rubric needs: score + matched + gaps).
        breakdown = ScoreBreakdown(
            score=float(bd_row.get("embedding_score") or 0.0),
            matched=[
                MatchedFact(
                    chunk_idx=m.get("chunk_idx", 0),
                    chunk_text=m.get("requirement", ""),
                    fact_id=m.get("fact_id", ""),
                    kind=m.get("kind", ""),
                    fact_text=m.get("fact_text", ""),
                    similarity=m.get("similarity", 0.0),
                )
                for m in (bd_row.get("matched_facts") or [])
            ],
            gaps=[
                Gap(
                    chunk_idx=g.get("chunk_idx", 0),
                    chunk_text=g.get("requirement", ""),
                    best_similarity=g.get("best_similarity", 0.0),
                    best_fact_id=g.get("best_fact_id", ""),
                )
                for g in (bd_row.get("gaps") or [])
            ],
            chunks_considered=len(bd_row.get("matched_facts") or [])
                + len(bd_row.get("gaps") or []),
            facts_sha=bd_row.get("facts_sha", ""),
        )
        try:
            result = rubric_score(job, fb, breakdown, cfg, backend=backend)
        except Exception as e:
            summary.errors.append(f"rubric_score #{job_id}: {e}")
            continue

        # Persist updated breakdown.
        upsert_score_breakdown(
            conn,
            job_id=job_id,
            facts_sha=breakdown.facts_sha,
            jd_text_sha=current_jd_sha,
            embedding_score=result.embedding_score,
            rubric_score=result.rubric_score if result.ok else None,
            final_score=result.final_score,
            location_verdict=result.location_verdict if result.ok else None,
            location_reason=result.location_reason or None,
            matched_facts=result.matched_facts if result.ok else
                [{"chunk_idx": m.chunk_idx, "requirement": m.chunk_text,
                  "fact_id": m.fact_id, "kind": m.kind,
                  "fact_text": m.fact_text, "similarity": m.similarity}
                 for m in breakdown.matched],
            gaps=result.gaps if result.ok else
                [{"chunk_idx": g.chunk_idx, "requirement": g.chunk_text,
                  "best_similarity": g.best_similarity,
                  "best_fact_id": g.best_fact_id} for g in breakdown.gaps],
            disqualifiers=[
                {"kind": d.kind, "detail": d.detail, "source": d.source}
                for d in result.disqualifiers
            ],
            rubric_notes=result.notes or None,
        )

        # Update jobs.match_score / score_explanation / decision.
        final_score_pct = round(result.final_score * 100, 1)
        why = (
            f"emb={result.embedding_score:.2f} "
            f"rub={result.rubric_score:.2f} "
            f"loc={result.location_verdict} "
            f"matched={len(result.matched_facts)} "
            f"gaps={len(result.gaps)}"
        )
        if not result.ok:
            why += f"; rubric_failed: {result.error[:80]}"
        # Mirror the rubric's location verdict back into the legacy column.
        loc_status = result.location_verdict if result.ok else None

        # If the rubric raised any disqualifier, demote.
        if result.disqualifiers:
            replace_disqualifiers(conn, job_id, result.disqualifiers)
            update_job_filter_results(
                conn, job_id,
                location_status=loc_status,
                match_score=0.0,
                score_explanation=(
                    "disqualified: "
                    + ", ".join(d.kind for d in result.disqualifiers)
                ),
                decision_status="rejected_by_disqualifier",
            )
            summary.disqualified += 1
            # Adjust counters: this job was previously counted in matched/
            # needs_review/rejected; we don't subtract there since the
            # summary reflects the post-rubric view.
            continue

        if final_score_pct < min_score:
            decision = "rejected_by_filter"
            why += f"; below minimum_match_score ({min_score})"
        elif result.location_verdict == "review":
            decision = "needs_review"
        else:
            decision = "matched"
        update_job_filter_results(
            conn, job_id,
            location_status=loc_status,
            match_score=final_score_pct,
            score_explanation=why,
            decision_status=decision,
        )


_stop = False


def _handle_stop(signum, frame) -> None:
    global _stop
    _stop = True
    print(f"\nreceived signal {signum}, finishing current cycle then exiting...")


def run_daemon(*, config_path: Path, facts_path: Path) -> None:
    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)
    cfg = load_config(config_path)
    interval_s = max(60, (cfg.schedule.interval_minutes or 60) * 60)
    print(f"daemon started, interval={interval_s}s. Ctrl-C to stop.")
    while not _stop:
        try:
            summary = run_once(config_path=config_path, facts_path=facts_path)
            print(summary)
        except Exception as e:
            print(f"run_once crashed: {e}")
        # Sleep in 5s slices so signals interrupt promptly.
        slept = 0
        while not _stop and slept < interval_s:
            time.sleep(min(5, interval_s - slept))
            slept += 5
    print("daemon stopped.")
