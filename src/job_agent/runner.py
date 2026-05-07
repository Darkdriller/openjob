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
    connect, init_db, list_jobs, log_audit, replace_disqualifiers,
    update_job_filter_results, upsert_job, upsert_score_breakdown,
)
from .filtering.disqualifiers import disqualify, serialize_disqualifiers
from .filtering.ranking import score_job
from .filtering.visa import classify_visa_verdict
from .models import Job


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

    with connect() as conn:
        for job in new_jobs:
            if not dry_run:
                upsert_job(conn, job)
                log_audit(conn, actor="runner", action="collect", detail=f"{job.source}:{job.title}")
            summary.new_jobs += 1
        # Re-score everything (new + previously stored).
        min_score = float(cfg.targets.minimum_match_score or 0)
        for job in list_jobs(conn, limit=10000):
            # 1. Hard gates first — disqualifier engine short-circuits.
            disq = disqualify(job, cfg, fb)
            visa = classify_visa_verdict(job, cfg, fb).status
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
                if not dry_run:
                    matched_json, gaps_json = breakdown_to_json(breakdown)
                    upsert_score_breakdown(
                        conn,
                        job_id=job.id,
                        facts_sha=breakdown.facts_sha,
                        embedding_score=breakdown.score,
                        matched_facts=matched_json,
                        gaps=gaps_json,
                        disqualifiers=serialize_disqualifiers(disq),
                    )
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

    summary.finished_at = datetime.utcnow().isoformat(timespec="seconds")
    return summary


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
