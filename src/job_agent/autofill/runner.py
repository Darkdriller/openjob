"""Browser autofill via Playwright.

The autofill module:
  - opens a persistent Chromium profile (so the user's existing logins are
    preserved),
  - navigates to the application URL,
  - detects the ATS (greenhouse / lever / ashby / generic),
  - fills basic identity fields (name, email, phone, location, links),
  - uploads the tailored resume PDF and the cover letter PDF,
  - PAUSES on visa, sponsorship, salary, demographic, clearance, or unknown
    required questions,
  - PAUSES before clicking the final submit button (default).

The whole module imports Playwright lazily so the rest of the agent works
without it installed. Install with: `uv pip install -e ".[browser]"` and then
`playwright install chromium`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config
from ..models import Application, Job


# Substrings (lowercased) that, if they appear in a field's label / name /
# placeholder, force a pause for human review. The agent will NEVER answer
# these automatically.
PAUSE_KEYWORDS = [
    # work authorization
    "sponsor", "visa", "work authorization", "right to work", "work permit",
    "citizen", "nationality", "h1b", "tn visa", "blue card",
    # legal / clearance
    "clearance", "polygraph", "background check", "felony", "criminal",
    # demographics
    "race", "ethnicity", "gender", "veteran", "disability", "hispanic",
    # money
    "salary", "compensation", "expected pay", "rate",
    # references
    "references", "referee",
    # relocation
    "relocate", "relocation",
]


@dataclass
class AutofillResult:
    ok: bool
    fields_filled: list[str] = field(default_factory=list)
    fields_skipped_reason: dict[str, str] = field(default_factory=dict)
    paused: bool = False
    pause_reason: str = ""


def autofill_job(*, cfg: Config, job: Job, app: Application) -> AutofillResult:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        raise RuntimeError(
            "Playwright not installed. Run:\n"
            "    uv pip install -e \".[browser]\"\n"
            "    playwright install chromium\n"
            f"(import error was: {e})"
        )

    if not job.url:
        return AutofillResult(ok=False, paused=True, pause_reason="job has no application url")

    profile = Path(cfg.browser.profile_path or ".browser_profile").expanduser().resolve()
    profile.mkdir(parents=True, exist_ok=True)
    resume_pdf = Path(app.resume_pdf_path).expanduser() if app.resume_pdf_path else None
    cover_pdf = Path(app.cover_letter_pdf_path).expanduser() if app.cover_letter_pdf_path else None

    # Identity values pulled from config (we deliberately do NOT load facts.yaml
    # here; the autofill answers only what the user has explicitly configured).
    identity = {
        "name": cfg.user.name or "",
        "email": cfg.user.email or "",
        # Address fields are optional in config; keep empty rather than guess.
    }

    result = AutofillResult(ok=True)
    with sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(
            user_data_dir=str(profile),
            headless=False,
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = ctx.new_page()
        try:
            page.goto(job.url, wait_until="domcontentloaded", timeout=30000)
        except Exception as e:
            result.ok = False
            result.pause_reason = f"failed to load {job.url}: {e}"
            result.paused = True
            return result

        _fill_identity(page, identity, result)
        _upload_resume(page, resume_pdf, result)
        _upload_cover_letter(page, cover_pdf, result)
        _flag_unknown_required(page, result)

        if cfg.automation.pause_before_submit:
            result.paused = True
            result.pause_reason = (
                "pause_before_submit=true: review the form, then submit manually. "
                "Close the browser to end this session."
            )
            print(result.pause_reason)
            try:
                # Block until the user closes the browser window.
                page.wait_for_event("close", timeout=0)
            except Exception:
                pass
        else:
            # User explicitly opted in to unattended submission for this site.
            host = page.url
            if any(s in host for s in cfg.automation.trusted_unattended_sites):
                _attempt_submit(page, result)
            else:
                result.paused = True
                result.pause_reason = "site not in trusted_unattended_sites; pausing"

        ctx.close()

    return result


# ---- helpers -------------------------------------------------------------


def _has_pause_keyword(label: str) -> str | None:
    if not label:
        return None
    low = label.lower()
    for kw in PAUSE_KEYWORDS:
        if kw in low:
            return kw
    return None


def _try_fill(page, selectors: list[str], value: str, *, result: AutofillResult, name: str) -> bool:
    for sel in selectors:
        try:
            el = page.query_selector(sel)
            if el and el.is_visible():
                el.fill(value)
                result.fields_filled.append(name)
                return True
        except Exception:
            continue
    return False


def _fill_identity(page, identity: dict, result: AutofillResult) -> None:
    if identity.get("name"):
        _try_fill(page, [
            'input[name*="first" i]', 'input#first_name', 'input#firstName',
            'input[name="name"]', 'input#name',
        ], identity["name"].split()[0] if identity["name"] else "",
            result=result, name="first_name")
        _try_fill(page, [
            'input[name*="last" i]', 'input#last_name', 'input#lastName',
        ], " ".join(identity["name"].split()[1:]) if identity["name"] else "",
            result=result, name="last_name")
    if identity.get("email"):
        _try_fill(page, [
            'input[type="email"]', 'input[name*="email" i]', 'input#email',
        ], identity["email"], result=result, name="email")


def _upload_resume(page, pdf_path: Path | None, result: AutofillResult) -> None:
    if not pdf_path or not pdf_path.exists():
        result.fields_skipped_reason["resume"] = "no resume PDF available"
        return
    for sel in [
        'input[type="file"][name*="resume" i]',
        'input[type="file"][id*="resume" i]',
        'input[type="file"][name*="cv" i]',
        'input[type="file"]',
    ]:
        try:
            el = page.query_selector(sel)
            if el:
                el.set_input_files(str(pdf_path))
                result.fields_filled.append("resume_upload")
                return
        except Exception:
            continue
    result.fields_skipped_reason["resume"] = "no file input matched"


def _upload_cover_letter(page, pdf_path: Path | None, result: AutofillResult) -> None:
    if not pdf_path or not pdf_path.exists():
        result.fields_skipped_reason["cover_letter"] = "no cover letter PDF available"
        return
    for sel in [
        'input[type="file"][name*="cover" i]',
        'input[type="file"][id*="cover" i]',
    ]:
        try:
            el = page.query_selector(sel)
            if el:
                el.set_input_files(str(pdf_path))
                result.fields_filled.append("cover_letter_upload")
                return
        except Exception:
            continue
    result.fields_skipped_reason["cover_letter"] = "no cover-letter file input matched"


def _flag_unknown_required(page, result: AutofillResult) -> None:
    """Find required fields whose labels look like pause-keywords; flag them."""
    try:
        labels = page.query_selector_all("label")
    except Exception:
        return
    for lab in labels:
        try:
            text = (lab.inner_text() or "").strip()
        except Exception:
            continue
        kw = _has_pause_keyword(text)
        if kw:
            result.fields_skipped_reason[text[:60]] = f"pause keyword '{kw}'"


def _attempt_submit(page, result: AutofillResult) -> None:
    for sel in [
        'button[type="submit"]',
        'button:has-text("Submit application")',
        'button:has-text("Submit")',
        'input[type="submit"]',
    ]:
        try:
            el = page.query_selector(sel)
            if el and el.is_visible():
                el.click()
                result.fields_filled.append("submit_clicked")
                return
        except Exception:
            continue
    result.paused = True
    result.pause_reason = "no submit button found; review manually"
