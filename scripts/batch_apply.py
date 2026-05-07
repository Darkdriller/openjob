"""Process the top-N jobs from the queue:
   tailor resume -> cover letter -> Drive API upload -> CSV + Sheet upsert.

Usage:  .venv/bin/python scripts/batch_apply.py --limit 10
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from job_agent.config import load_config, load_facts
from job_agent.cover_letter.generator import generate_cover_letter
from job_agent.db import connect, get_application_for_job, list_jobs
from job_agent.exporters.csv_tracker import upsert_csv_row
from job_agent.exporters.drive import export_application
from job_agent.exporters.drive_api import export_to_drive_api
from job_agent.exporters.sheets import upsert_sheet_row
from job_agent.google_auth import build_clients
from job_agent.resume.tailor import tailor_for_job


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--job-ids", default="",
                    help="comma-separated explicit job IDs (overrides --limit)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--facts", default="facts.yaml")
    ap.add_argument(
        "--ai-backend",
        choices=("stub", "claude_subprocess", "claude_code", "claude_sdk", "codex"),
        default=None,
        help="Override ai.backend from config",
    )
    ap.add_argument("--min-score", type=float, default=None,
                    help="Skip jobs whose match_score is below this threshold")
    ap.add_argument("--status", default=None,
                    help="Filter by decision_status (e.g. 'matched')")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.ai_backend:
        cfg.ai.backend = args.ai_backend
    print(f"--- ai backend: {cfg.ai.backend} ---")
    fb = load_facts(args.facts)

    google_clients = None
    if cfg.drive.api.enabled or cfg.tracking.sheets.enabled:
        google_clients = build_clients(
            credentials_path=cfg.google.credentials_path,
            token_path=cfg.google.token_path,
        )

    with connect() as conn:
        if args.job_ids:
            from job_agent.db import get_job
            ids = [int(x) for x in args.job_ids.split(",") if x.strip()]
            jobs = [get_job(conn, jid) for jid in ids]
            jobs = [j for j in jobs if j is not None]
        else:
            jobs = list_jobs(
                conn, limit=args.limit,
                min_score=args.min_score,
                decision_status=args.status,
            )
    print(f"--- batch_apply: processing {len(jobs)} jobs ---")
    for j in jobs:
        print(f"#{j.id} {j.company} — {j.title} [{j.location_text}] score={j.match_score}")

    summary = []
    for i, job in enumerate(jobs, start=1):
        t0 = time.monotonic()
        print(f"\n[{i}/{len(jobs)}] === #{job.id} {job.company} — {job.title} ===")
        try:
            with connect() as conn:
                bundle = tailor_for_job(job=job, cfg=cfg, fb=fb, conn=conn)
                print(f"   tailor: edits_applied={len(bundle.edits_applied)} "
                      f"rejected={len(bundle.edits_rejected)} "
                      f"struct_ok={bundle.structure_ok} compile_ok={bundle.compile_ok}")
                cover = generate_cover_letter(
                    job=job, cfg=cfg, fb=fb,
                    output_dir=bundle.output_dir, conn=conn,
                )
                print(f"   cover : compile_ok={cover.compile_ok} "
                      f"paragraphs={len(cover.paragraphs_used)}")
                app = get_application_for_job(conn, job.id)

                drive_folder_str = ""
                drive_link = ""
                if cfg.drive.sync_folder:
                    res = export_application(conn, cfg=cfg, job=job, app=app)
                    drive_folder_str = str(res.drive_folder)
                    print(f"   sync  : {drive_folder_str}")
                if cfg.drive.api.enabled and google_clients is not None:
                    api_res = export_to_drive_api(
                        google_clients.drive,
                        root_folder_id=cfg.drive.api.folder_id,
                        job=job, app=app,
                    )
                    drive_link = api_res.get("web_view_link", "")
                    print(f"   drive : {drive_link}")
                if cfg.tracking.csv_path:
                    upsert_csv_row(cfg.expanded_csv_path, job=job, app=app,
                                   drive_folder=drive_folder_str, drive_link=drive_link)
                    print(f"   csv   : {cfg.expanded_csv_path}")
                if cfg.tracking.sheets.enabled and google_clients is not None:
                    action = upsert_sheet_row(
                        google_clients.sheets,
                        spreadsheet_id=cfg.tracking.sheets.spreadsheet_id,
                        sheet_name=cfg.tracking.sheets.sheet_name,
                        job=job, app=app,
                        drive_folder=drive_folder_str, drive_link=drive_link,
                    )
                    print(f"   sheet : row {action.get('action')}")
            elapsed = time.monotonic() - t0
            summary.append((job.id, "ok", elapsed))
        except Exception as e:
            elapsed = time.monotonic() - t0
            print(f"   ERROR: {e}")
            summary.append((job.id, f"fail: {e}", elapsed))

    print("\n=== summary ===")
    for jid, status, elapsed in summary:
        print(f"  job {jid:>3}  {status[:40]:<40}  {elapsed:5.1f}s")
    failures = sum(1 for _, s, _ in summary if not s.startswith("ok"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
