#!/usr/bin/env python3
"""Live dry-run funnel report.

For every collector configured in config.yaml under targets.boards, fetch the
full board (live HTTP, no DB writes), apply the three filters used by the
runner (location / visa / min-score) independently and in combination, and
print a per-collector + grand-total funnel.

Run from repo root:  python scripts/dryrun_funnel.py
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from job_agent.collectors import ashby, greenhouse, lever, workday
from job_agent.config import load_config, load_facts
from job_agent.filtering.disqualifiers import disqualify
from job_agent.filtering.ranking import score_job
from job_agent.filtering.visa import classify_visa
from job_agent.models import Job


@dataclass
class SourceStats:
    label: str                         # e.g. "greenhouse:celonis"
    fetched: int = 0
    elapsed_s: float = 0.0
    error: str = ""
    # Independent filter outcomes (each computed alone, not in combination):
    disq_any: int = 0                  # at least one Disqualifier returned
    disq_clean: int = 0                # zero disqualifiers
    visa_pass: int = 0
    visa_review: int = 0
    visa_reject: int = 0
    visa_unknown: int = 0
    score_pass: int = 0                # score >= min_score
    score_fail: int = 0                # score <  min_score
    # Final decision (matches runner.run_once's combined logic):
    final_matched: int = 0
    final_review: int = 0
    final_rejected: int = 0
    final_disqualified: int = 0
    score_hist: Counter = field(default_factory=Counter)


def collect_source(label: str, fn, *args) -> tuple[list[Job], str, float]:
    t0 = time.monotonic()
    try:
        jobs = fn(*args)
        return jobs, "", time.monotonic() - t0
    except Exception as e:
        return [], f"{type(e).__name__}: {e}", time.monotonic() - t0


def evaluate(jobs: list[Job], cfg, fb, min_score: float) -> SourceStats:
    s = SourceStats(label="", fetched=len(jobs))
    for job in jobs:
        disq = disqualify(job, cfg, fb)
        visa = classify_visa(job, cfg, fb)
        score, _ = score_job(job, cfg, fb)

        s.score_hist[round(score / 10) * 10] += 1
        if disq:
            s.disq_any += 1
        else:
            s.disq_clean += 1
        getattr_inc(s, f"visa_{visa}")
        if score >= min_score:
            s.score_pass += 1
        else:
            s.score_fail += 1

        # Mirror runner.run_once's combined decision logic exactly.
        if disq:
            s.final_disqualified += 1
        elif score < min_score:
            s.final_rejected += 1
        elif visa == "review":
            s.final_review += 1
        else:
            s.final_matched += 1
    return s


def getattr_inc(obj, attr: str) -> None:
    setattr(obj, attr, getattr(obj, attr) + 1)


def print_source_block(s: SourceStats, min_score: float) -> None:
    if s.error:
        print(f"\n[{s.label}]  ERROR after {s.elapsed_s:.1f}s")
        print(f"  {s.error}")
        return
    print(f"\n[{s.label}]  {s.fetched} fetched in {s.elapsed_s:.1f}s")
    if not s.fetched:
        return
    n = s.fetched
    print(f"  disq      : any={s.disq_any:>5} clean={s.disq_clean:>5}                       "
          f"(drops {s.disq_any}, {pct(s.disq_any, n)})")
    print(f"  visa      : pass={s.visa_pass:>5} review={s.visa_review:>5} "
          f"reject={s.visa_reject:>5} unknown={s.visa_unknown:>5}   "
          f"(drops {s.visa_reject}, {pct(s.visa_reject, n)})")
    print(f"  score>={int(min_score):<3}: pass={s.score_pass:>5} "
          f"fail={s.score_fail:>5}                                  "
          f"(drops {s.score_fail}, {pct(s.score_fail, n)})")
    print(f"  --- combined runner decision ---")
    print(f"  matched      : {s.final_matched:>5}  ({pct(s.final_matched, n)})")
    print(f"  needs_review : {s.final_review:>5}  ({pct(s.final_review, n)})")
    print(f"  rejected     : {s.final_rejected:>5}  ({pct(s.final_rejected, n)})")
    print(f"  disqualified : {s.final_disqualified:>5}  ({pct(s.final_disqualified, n)})")


def pct(num: int, denom: int) -> str:
    if denom <= 0:
        return "0%"
    return f"{100 * num / denom:.1f}%"


def main() -> int:
    cfg = load_config(Path("config.yaml"))
    fb = load_facts(Path("facts.yaml"))
    min_score = float(cfg.targets.minimum_match_score or 0)

    plan: list[tuple[str, callable, tuple]] = []
    for slug in cfg.targets.boards.greenhouse:
        plan.append((f"greenhouse:{slug}", greenhouse.fetch_board, (slug,)))
    for slug in cfg.targets.boards.lever:
        plan.append((f"lever:{slug}", lever.fetch_company, (slug,)))
    for slug in cfg.targets.boards.ashby:
        plan.append((f"ashby:{slug}", ashby.fetch_org, (slug,)))
    for entry in cfg.targets.boards.workday:
        tenant = entry["tenant"]; site = entry["site"]; wd = int(entry["wd"])
        searches = entry.get("searches") or []
        facets = entry.get("facets") or {}
        # Closure mirrors what runner.run_once does for Workday entries.
        plan.append((
            f"workday:{tenant}",
            (lambda t=tenant, s=site, w=wd, q=searches, f=facets:
                workday.fetch_company_filtered(
                    t, s, w, searches=q, applied_facets=f,
                )),
            (),
        ))

    print(f"Dry-run funnel.  min_score={int(min_score)}.  {len(plan)} source(s) configured.\n")

    per_source: list[SourceStats] = []
    per_collector: dict[str, SourceStats] = {}
    grand = SourceStats(label="ALL SOURCES")
    t_start = time.monotonic()

    for label, fn, args in plan:
        jobs, err, elapsed = collect_source(label, fn, *args)
        s = evaluate(jobs, cfg, fb, min_score) if not err else SourceStats(label=label)
        s.label = label
        s.elapsed_s = elapsed
        s.error = err
        per_source.append(s)
        print_source_block(s, min_score)

        # Roll up per-collector (greenhouse / lever / ashby / workday).
        coll = label.split(":", 1)[0]
        agg = per_collector.setdefault(coll, SourceStats(label=coll))
        agg.fetched += s.fetched
        agg.elapsed_s += s.elapsed_s
        for f in ("disq_any", "disq_clean",
                  "visa_pass", "visa_review", "visa_reject", "visa_unknown",
                  "score_pass", "score_fail",
                  "final_matched", "final_review", "final_rejected",
                  "final_disqualified"):
            setattr(agg, f, getattr(agg, f) + getattr(s, f))
        agg.score_hist.update(s.score_hist)

        # Roll up grand total.
        grand.fetched += s.fetched
        grand.elapsed_s = time.monotonic() - t_start
        for f in ("disq_any", "disq_clean",
                  "visa_pass", "visa_review", "visa_reject", "visa_unknown",
                  "score_pass", "score_fail",
                  "final_matched", "final_review", "final_rejected",
                  "final_disqualified"):
            setattr(grand, f, getattr(grand, f) + getattr(s, f))
        grand.score_hist.update(s.score_hist)

    print("\n" + "=" * 78)
    print("PER-COLLECTOR ROLLUP")
    print("=" * 78)
    for coll in ("greenhouse", "lever", "ashby", "workday"):
        if coll in per_collector:
            print_source_block(per_collector[coll], min_score)

    print("\n" + "=" * 78)
    print("GRAND-TOTAL FUNNEL")
    print("=" * 78)
    print_source_block(grand, min_score)

    if grand.score_hist:
        print("\nScore histogram (bucketed by 10):")
        for bucket in sorted(grand.score_hist):
            n = grand.score_hist[bucket]
            bar = "#" * min(60, n // max(1, grand.fetched // 600))
            mark = " <-- min_score" if int(min_score) == bucket else ""
            print(f"  {bucket:>3}: {n:>5}  {bar}{mark}")

    failed = [s for s in per_source if s.error]
    if failed:
        print("\nErrors:")
        for s in failed:
            print(f"  - {s.label}: {s.error}")

    print(f"\nWall time: {grand.elapsed_s:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
