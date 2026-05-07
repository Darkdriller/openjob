"""Click-based CLI. Subcommands are wired up incrementally.

This module is intentionally thin — it imports per-subsystem code lazily so
unrelated commands never trigger optional imports (e.g. Playwright).
"""

from __future__ import annotations

import sys
from pathlib import Path

import click

from . import __version__


DEFAULT_CONFIG = Path("config.yaml")
DEFAULT_FACTS = Path("facts.yaml")


_AI_BACKEND_CHOICES = ("stub", "claude_subprocess", "claude_code", "claude_sdk", "codex")


def _apply_ai_override(cfg, override: str | None) -> None:
    if override:
        cfg.ai.backend = override


@click.group(invoke_without_command=True)
@click.version_option(__version__, prog_name="job-agent")
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=DEFAULT_CONFIG, show_default=True)
@click.option("--facts", "facts_path", type=click.Path(path_type=Path), default=DEFAULT_FACTS, show_default=True)
@click.option("--ai-backend", "ai_backend", type=click.Choice(_AI_BACKEND_CHOICES),
              default=None,
              help="Override ai.backend from config (stub | claude_subprocess | claude_sdk | codex). "
                   "claude_code is an alias for claude_subprocess.")
@click.pass_context
def main(ctx: click.Context, config_path: Path, facts_path: Path,
         ai_backend: str | None) -> None:
    """Local, zero-cost AI job application autopilot.

    With no subcommand, runs one collect+rank cycle and prints the queue.
    """
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config_path
    ctx.obj["facts_path"] = facts_path
    ctx.obj["ai_backend"] = ai_backend
    if ctx.invoked_subcommand is None:
        ctx.invoke(run_once_cmd)
        click.echo("")
        ctx.invoke(queue_cmd, limit=20, min_score=None, decision_status=None)


@main.command("init")
@click.pass_context
def init_cmd(ctx: click.Context) -> None:
    """Create local data dirs and SQLite db from the schema."""
    from .db import init_db

    Path("data").mkdir(parents=True, exist_ok=True)
    init_db()
    click.echo("ok: data/ created and SQLite schema initialized.")


@main.command("ingest-url")
@click.argument("url")
@click.pass_context
def ingest_url_cmd(ctx: click.Context, url: str) -> None:
    """Ingest a single job posting URL into SQLite."""
    from .collectors.manual_url import ingest_url
    from .db import connect, init_db

    init_db()
    with connect() as conn:
        job_id = ingest_url(conn, url)
    click.echo(f"ok: ingested job_id={job_id}")


@main.command("queue")
@click.option("--limit", default=20, show_default=True)
@click.option("--min-score", "min_score", type=float, default=None)
@click.option("--status", "decision_status", default=None, help="filter by decision_status")
@click.pass_context
def queue_cmd(ctx: click.Context, limit: int, min_score: float | None, decision_status: str | None) -> None:
    """List jobs ready for review."""
    from .db import connect, list_jobs

    with connect() as conn:
        jobs = list_jobs(
            conn,
            decision_status=decision_status,
            min_score=min_score,
            limit=limit,
        )
    if not jobs:
        click.echo("(no matching jobs)")
        return
    for j in jobs:
        click.echo(
            f"#{j.id:>4}  score={j.match_score:5.1f}  loc={j.location_status:<6}  "
            f"visa={j.visa_status:<6}  {j.company} — {j.title}  [{j.location_text}]"
        )


@main.command("inspect")
@click.argument("job_id", type=int)
@click.pass_context
def inspect_cmd(ctx: click.Context, job_id: int) -> None:
    """Show full job details and match reasons."""
    from .db import connect, get_job, get_score_breakdown, list_disqualifiers

    with connect() as conn:
        job = get_job(conn, job_id)
        if not job:
            click.echo(f"no job with id={job_id}", err=True)
            sys.exit(1)
        disqualifiers = list_disqualifiers(conn, job_id)
        breakdown = get_score_breakdown(conn, job_id)
    click.echo(f"#{job.id} {job.company} — {job.title}")
    click.echo(f"  url:       {job.url}")
    click.echo(f"  location:  {job.location_text} ({job.country}, remote={job.remote_policy})")
    click.echo(f"  score:     {job.match_score}")
    click.echo(f"  reasons:   {job.score_explanation}")
    click.echo(f"  visa:      {job.visa_status}")
    click.echo(f"  location:  {job.location_status}")
    click.echo(f"  decision:  {job.decision_status}")
    if disqualifiers:
        click.echo("")
        click.echo("--- disqualifiers ---")
        for d in disqualifiers:
            click.echo(f"  [{d.kind}] {d.detail}  (source: {d.source})")
    if breakdown:
        click.echo("")
        click.echo("--- score breakdown ---")
        click.echo(f"  embedding_score: {breakdown['embedding_score']:.3f}")
        if breakdown.get("rubric_score") is not None:
            click.echo(f"  rubric_score:    {breakdown['rubric_score']:.3f}")
        if breakdown.get("final_score") is not None:
            click.echo(f"  final_score:     {breakdown['final_score']:.3f}")
        if breakdown.get("location_verdict"):
            click.echo(
                f"  location:        {breakdown['location_verdict']} — "
                f"{breakdown.get('location_reason', '')}"
            )
        matched = breakdown.get("matched_facts", []) or []
        gaps = breakdown.get("gaps", []) or []
        if matched:
            click.echo("  matched_facts (top 5):")
            for m in matched[:5]:
                req = (m.get("requirement") or m.get("chunk") or "")[:80]
                click.echo(
                    f"    - {m.get('fact_id', '?')}  "
                    f"sim={m.get('similarity', 0):.2f}  «{req}»"
                )
        if gaps:
            click.echo("  gaps (top 5):")
            for g in gaps[:5]:
                req = (g.get("requirement") or g.get("chunk") or "")[:80]
                click.echo(
                    f"    - sim={g.get('best_similarity', 0):.2f}  «{req}»"
                )
        if breakdown.get("rubric_notes"):
            click.echo(f"  notes:           {breakdown['rubric_notes']}")
    click.echo("")
    click.echo("--- description ---")
    click.echo(job.description_text[:2000])


@main.command("rank")
@click.pass_context
def rank_cmd(ctx: click.Context) -> None:
    """Re-score and re-filter all collected jobs against current config."""
    from .config import load_config, load_facts
    from .db import (
        connect, list_jobs, replace_disqualifiers, update_job_filter_results,
    )
    from .filtering.disqualifiers import disqualify
    from .filtering.ranking import score_job
    from .filtering.visa import classify_visa_verdict

    cfg = load_config(ctx.obj["config_path"])
    _apply_ai_override(cfg, ctx.obj.get("ai_backend"))
    fb = load_facts(ctx.obj["facts_path"])
    n = 0
    with connect() as conn:
        min_score = float(cfg.targets.minimum_match_score or 0)
        for job in list_jobs(conn, limit=10000):
            disq = disqualify(job, cfg, fb)
            visa = classify_visa_verdict(job, cfg, fb).status
            if disq:
                replace_disqualifiers(conn, job.id, disq)
                update_job_filter_results(
                    conn, job.id,
                    visa_status=visa, match_score=0.0,
                    score_explanation="disqualified: " + ", ".join(d.kind for d in disq),
                    decision_status="rejected_by_disqualifier",
                )
                n += 1
                continue
            replace_disqualifiers(conn, job.id, [])
            score, why = score_job(job, cfg, fb)
            if score < min_score:
                decision = "rejected_by_filter"
                why = (why or "") + f"; below minimum_match_score ({min_score})"
            elif visa == "review":
                decision = "needs_review"
            else:
                decision = "matched"
            update_job_filter_results(
                conn, job.id,
                visa_status=visa,
                match_score=score, score_explanation=why,
                decision_status=decision,
            )
            n += 1
    click.echo(f"ok: ranked {n} jobs")


@main.command("generate")
@click.argument("job_id", type=int)
@click.pass_context
def generate_cmd(ctx: click.Context, job_id: int) -> None:
    """Generate tailored resume + cover letter for one job."""
    from .config import load_config, load_facts
    from .db import connect, get_job
    from .resume.tailor import tailor_for_job
    from .cover_letter.generator import generate_cover_letter

    cfg = load_config(ctx.obj["config_path"])
    _apply_ai_override(cfg, ctx.obj.get("ai_backend"))
    fb = load_facts(ctx.obj["facts_path"])
    with connect() as conn:
        job = get_job(conn, job_id)
        if not job:
            click.echo(f"no job with id={job_id}", err=True)
            sys.exit(1)
        bundle = tailor_for_job(job=job, cfg=cfg, fb=fb, conn=conn)
        cover = generate_cover_letter(job=job, cfg=cfg, fb=fb,
                                      output_dir=bundle.output_dir, conn=conn)
    click.echo(f"ok: resume tex={bundle.tex_path}")
    click.echo(f"ok: resume pdf={bundle.pdf_path}")
    click.echo(f"ok: cover  tex={cover.tex_path}")
    click.echo(f"ok: cover  pdf={cover.pdf_path}")


@main.command("export")
@click.argument("job_id", type=int)
@click.pass_context
def export_cmd(ctx: click.Context, job_id: int) -> None:
    """Copy generated documents to Drive folder/API and update CSV/Sheets."""
    from .config import load_config
    from .db import connect, get_application_for_job, get_job
    from .exporters.drive import export_application
    from .exporters.csv_tracker import upsert_csv_row

    cfg = load_config(ctx.obj["config_path"])
    _apply_ai_override(cfg, ctx.obj.get("ai_backend"))
    drive_folder_str = ""
    drive_link = ""
    google_clients = None

    if cfg.drive.api.enabled or cfg.tracking.sheets.enabled:
        from .google_auth import build_clients
        google_clients = build_clients(
            credentials_path=cfg.google.credentials_path,
            token_path=cfg.google.token_path,
        )

    with connect() as conn:
        job = get_job(conn, job_id)
        if not job:
            click.echo(f"no job with id={job_id}", err=True); sys.exit(1)
        app = get_application_for_job(conn, job_id)
        if not app:
            click.echo("no application yet — run `generate` first", err=True); sys.exit(1)

        # 1. Local Drive sync folder (if configured).
        if cfg.drive.sync_folder:
            try:
                result = export_application(conn, cfg=cfg, job=job, app=app)
                drive_folder_str = str(result.drive_folder)
                click.echo(f"ok: synced to local Drive folder {result.drive_folder}")
            except Exception as e:
                click.echo(f"warn: local Drive sync skipped: {e}", err=True)

        # 2. Google Drive API (if enabled).
        if cfg.drive.api.enabled and google_clients is not None:
            from .exporters.drive_api import export_to_drive_api
            try:
                api_result = export_to_drive_api(
                    google_clients.drive,
                    root_folder_id=cfg.drive.api.folder_id,
                    job=job, app=app,
                )
                drive_link = api_result.get("web_view_link", "")
                click.echo(f"ok: uploaded via Drive API: {len(api_result['files'])} files")
                if drive_link:
                    click.echo(f"   folder: {drive_link}")
            except Exception as e:
                click.echo(f"error: Drive API export failed: {e}", err=True)

        # 3. CSV tracker (if configured).
        if cfg.tracking.csv_path:
            try:
                upsert_csv_row(cfg.expanded_csv_path, job=job, app=app,
                               drive_folder=drive_folder_str, drive_link=drive_link)
                click.echo(f"ok: CSV row written to {cfg.expanded_csv_path}")
            except Exception as e:
                click.echo(f"warn: CSV update skipped: {e}", err=True)

        # 4. Google Sheets (if enabled).
        if cfg.tracking.sheets.enabled and google_clients is not None:
            from .exporters.sheets import upsert_sheet_row
            try:
                action = upsert_sheet_row(
                    google_clients.sheets,
                    spreadsheet_id=cfg.tracking.sheets.spreadsheet_id,
                    sheet_name=cfg.tracking.sheets.sheet_name,
                    job=job, app=app, drive_folder=drive_folder_str,
                    drive_link=drive_link,
                )
                click.echo(f"ok: Sheet row {action.get('action', '?')}")
            except Exception as e:
                click.echo(f"error: Sheet update failed: {e}", err=True)


@main.command("setup-google")
@click.pass_context
def setup_google_cmd(ctx: click.Context) -> None:
    """Run the OAuth flow to authorize Google Sheets/Drive access (one-time)."""
    from .config import load_config
    from .google_auth import get_credentials

    cfg = load_config(ctx.obj["config_path"])
    _apply_ai_override(cfg, ctx.obj.get("ai_backend"))
    creds = get_credentials(
        credentials_path=cfg.google.credentials_path,
        token_path=cfg.google.token_path,
        interactive=True,
    )
    click.echo(f"ok: Google token cached at {cfg.google.token_path}")
    click.echo(f"   scopes granted: {creds.scopes}")


@main.command("setup-sheet")
@click.option("--title", default="openjob — applications", show_default=True)
@click.pass_context
def setup_sheet_cmd(ctx: click.Context, title: str) -> None:
    """Create a fresh Google Sheet and write its ID into config.yaml."""
    import yaml

    from .config import load_config
    from .google_auth import build_clients

    cfg_path = ctx.obj["config_path"]
    cfg = load_config(cfg_path)
    if cfg.tracking.sheets.spreadsheet_id:
        click.echo(f"already configured: {cfg.tracking.sheets.spreadsheet_id}")
        return
    gc = build_clients(credentials_path=cfg.google.credentials_path,
                       token_path=cfg.google.token_path)
    created = gc.sheets.spreadsheets().create(body={
        "properties": {"title": title},
        "sheets": [{"properties": {"title": cfg.tracking.sheets.sheet_name}}],
    }, fields="spreadsheetId,spreadsheetUrl").execute()
    sid = created["spreadsheetId"]
    url = created["spreadsheetUrl"]

    # Patch config.yaml in-place: set spreadsheet_id and enabled=true.
    raw = yaml.safe_load(Path(cfg_path).read_text()) or {}
    raw.setdefault("tracking", {}).setdefault("sheets", {})
    raw["tracking"]["sheets"]["enabled"] = True
    raw["tracking"]["sheets"]["spreadsheet_id"] = sid
    Path(cfg_path).write_text(yaml.safe_dump(raw, sort_keys=False))
    click.echo(f"ok: created sheet — {url}")
    click.echo(f"   id={sid}, written to {cfg_path}")


@main.command("sync-tracker")
@click.option("--limit", default=200, show_default=True)
@click.pass_context
def sync_tracker_cmd(ctx: click.Context, limit: int) -> None:
    """Push every (job, application) row to CSV and (if enabled) Google Sheets."""
    from .config import load_config
    from .db import connect, get_application_for_job, list_jobs
    from .exporters.csv_tracker import upsert_csv_row
    from .models import Application

    cfg = load_config(ctx.obj["config_path"])
    _apply_ai_override(cfg, ctx.obj.get("ai_backend"))
    sheets_client = None
    if cfg.tracking.sheets.enabled:
        from .google_auth import build_clients
        from .exporters.sheets import upsert_sheet_row  # noqa: F401 (used below)
        sheets_client = build_clients(credentials_path=cfg.google.credentials_path,
                                      token_path=cfg.google.token_path).sheets

    n = 0
    with connect() as conn:
        for job in list_jobs(conn, limit=limit):
            app = get_application_for_job(conn, job.id) or Application(job_id=job.id)
            if cfg.tracking.csv_path:
                try:
                    upsert_csv_row(cfg.expanded_csv_path, job=job, app=app,
                                   drive_folder=app.drive_folder_path)
                except Exception as e:
                    click.echo(f"warn: csv {job.id}: {e}", err=True)
            if sheets_client:
                from .exporters.sheets import upsert_sheet_row
                try:
                    upsert_sheet_row(
                        sheets_client,
                        spreadsheet_id=cfg.tracking.sheets.spreadsheet_id,
                        sheet_name=cfg.tracking.sheets.sheet_name,
                        job=job, app=app, drive_folder=app.drive_folder_path,
                    )
                except Exception as e:
                    click.echo(f"warn: sheet {job.id}: {e}", err=True)
            n += 1
    click.echo(f"ok: synced {n} rows")


@main.command("autofill")
@click.argument("job_id", type=int)
@click.pass_context
def autofill_cmd(ctx: click.Context, job_id: int) -> None:
    """Open the application URL in a browser and autofill known fields."""
    from .autofill.runner import autofill_job
    from .config import load_config
    from .db import connect, get_application_for_job, get_job

    cfg = load_config(ctx.obj["config_path"])
    _apply_ai_override(cfg, ctx.obj.get("ai_backend"))
    with connect() as conn:
        job = get_job(conn, job_id)
        app = get_application_for_job(conn, job_id)
    if not job or not app:
        click.echo("missing job/application", err=True); sys.exit(1)
    autofill_job(cfg=cfg, job=job, app=app)


@main.command("mark-submitted")
@click.argument("job_id", type=int)
@click.pass_context
def mark_submitted_cmd(ctx: click.Context, job_id: int) -> None:
    """Record a submission timestamp for an application."""
    from datetime import datetime

    from .config import load_config
    from .db import connect, get_application_for_job, log_audit, upsert_application
    from .exporters.csv_tracker import mark_submitted_in_csv

    cfg = load_config(ctx.obj["config_path"])
    _apply_ai_override(cfg, ctx.obj.get("ai_backend"))
    with connect() as conn:
        app = get_application_for_job(conn, job_id)
        if not app:
            click.echo("no application", err=True); sys.exit(1)
        app.status = "submitted"
        app.submitted_at = datetime.utcnow().isoformat(timespec="seconds")
        upsert_application(conn, app)
        log_audit(conn, actor="cli", action="mark_submitted", job_id=job_id)
    mark_submitted_in_csv(cfg.expanded_csv_path, job_id=job_id, ts=app.submitted_at)
    click.echo("ok: submission recorded.")


@main.command("mark-rejected")
@click.argument("job_id", type=int)
@click.option("--reason", default="user_skipped")
@click.pass_context
def mark_rejected_cmd(ctx: click.Context, job_id: int, reason: str) -> None:
    """Mark a job as skipped/rejected by the user."""
    from .db import connect, log_audit, update_job_filter_results

    with connect() as conn:
        update_job_filter_results(conn, job_id, decision_status="skipped_by_user")
        log_audit(conn, actor="cli", action="mark_rejected", job_id=job_id, detail=reason)
    click.echo("ok: marked as skipped_by_user.")


@main.command("run-once")
@click.pass_context
def run_once_cmd(ctx: click.Context) -> None:
    """Run one full discovery → rank → filter cycle (no document generation)."""
    from .runner import run_once

    summary = run_once(
        config_path=ctx.obj["config_path"],
        facts_path=ctx.obj["facts_path"],
    )
    click.echo(summary)


@main.command("daemon")
@click.pass_context
def daemon_cmd(ctx: click.Context) -> None:
    """Run continuously on the configured interval. Ctrl-C to stop."""
    from .runner import run_daemon

    run_daemon(
        config_path=ctx.obj["config_path"],
        facts_path=ctx.obj["facts_path"],
    )


if __name__ == "__main__":
    main()
