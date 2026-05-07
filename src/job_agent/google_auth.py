"""Google OAuth flow shared by Sheets and Drive exporters.

Setup (one-time, by the user):

  1. https://console.cloud.google.com -> create a project
  2. APIs & Services -> Library -> enable "Google Sheets API" and "Google Drive API"
  3. APIs & Services -> Credentials -> Create credentials -> OAuth client ID ->
     Application type = "Desktop app" -> Create -> Download JSON
  4. Save the downloaded file as `credentials.json` in the project root
  5. Run `job-agent setup-google` once. A browser tab opens, you grant access,
     and a refresh token is cached at `data/google_token.json` (gitignored).

Subsequent runs reuse the cached token. We request the *narrowest* scopes:
  - `spreadsheets`: read+write only the spreadsheets you reference
  - `drive.file`: read+write only files this app creates (we never see other Drive files)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Scopes are intentionally minimal. `drive.file` means the app sees ONLY the
# files it has created (or that the user opened with the app) — not your
# entire Drive. `spreadsheets` is per-doc.
SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.file",
]


@dataclass
class GoogleClients:
    sheets: object              # googleapiclient.discovery.Resource
    drive: object               # googleapiclient.discovery.Resource


class GoogleAuthError(RuntimeError):
    pass


def _import_google():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as e:
        raise GoogleAuthError(
            "Google API libraries not installed. Run:\n"
            "    uv pip install -e \".[google]\"\n"
            f"(import error: {e})"
        ) from e
    return Request, Credentials, InstalledAppFlow, build


def get_credentials(*, credentials_path: str | Path, token_path: str | Path,
                    interactive: bool = True):
    """Return a valid `Credentials` object, running the browser OAuth flow if needed."""
    Request, Credentials, InstalledAppFlow, _ = _import_google()
    cred_file = Path(credentials_path).expanduser()
    tok_file = Path(token_path).expanduser()
    creds = None
    if tok_file.exists():
        creds = Credentials.from_authorized_user_file(str(tok_file), SCOPES)
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        tok_file.parent.mkdir(parents=True, exist_ok=True)
        tok_file.write_text(creds.to_json(), encoding="utf-8")
        return creds
    if not interactive:
        raise GoogleAuthError(
            f"no valid Google token at {tok_file} and interactive=False; "
            "run `job-agent setup-google`"
        )
    if not cred_file.exists():
        raise GoogleAuthError(
            f"missing OAuth client credentials file: {cred_file}\n"
            "Download it from Google Cloud Console -> Credentials -> OAuth client ID -> Desktop app."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(cred_file), SCOPES)
    creds = flow.run_local_server(port=0, prompt="consent")
    tok_file.parent.mkdir(parents=True, exist_ok=True)
    tok_file.write_text(creds.to_json(), encoding="utf-8")
    return creds


def build_clients(*, credentials_path: str | Path, token_path: str | Path,
                  interactive: bool = False) -> GoogleClients:
    _, _, _, build = _import_google()
    creds = get_credentials(credentials_path=credentials_path,
                            token_path=token_path, interactive=interactive)
    sheets = build("sheets", "v4", credentials=creds, cache_discovery=False)
    drive = build("drive", "v3", credentials=creds, cache_discovery=False)
    return GoogleClients(sheets=sheets, drive=drive)
