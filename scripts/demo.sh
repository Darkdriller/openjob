#!/usr/bin/env bash
# demo.sh — narrated end-to-end demo of the job-agent pipeline.
#
# Runs the whole flow on TWO jobs so the audience can watch the live
# progress without waiting an hour. Uses the Claude SDK backend so the
# prompt-caching story is visible (cold first call, cached subsequent calls).
#
# Total time: ~3-4 minutes.
#
# Usage:  ./scripts/demo.sh
#         ./scripts/demo.sh --backend claude_subprocess   # use claude -p instead
#         ./scripts/demo.sh --jobs 3                      # demo on top N matched

set -euo pipefail

BACKEND="claude_sdk"
N=2

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --jobs)    N="$2"; shift 2 ;;
    *) echo "unknown flag: $1" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." &>/dev/null && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
JOB_AGENT="$ROOT/.venv/bin/job-agent"

# Tex tools (for resume bibtex multi-pass)
if [[ -d /Library/TeX/texbin && ":$PATH:" != *":/Library/TeX/texbin:"* ]]; then
  export PATH="/Library/TeX/texbin:$PATH"
fi

# Pretty printing
RED=$'\033[31m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'
BLUE=$'\033[34m'; BOLD=$'\033[1m'; DIM=$'\033[2m'; OFF=$'\033[0m'

banner() {
  echo ""
  echo "${BOLD}${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${OFF}"
  echo "${BOLD}${BLUE} $* ${OFF}"
  echo "${BOLD}${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${OFF}"
}

step() { echo "${BOLD}${GREEN}▸${OFF} ${BOLD}$*${OFF}"; }
note() { echo "  ${DIM}$*${OFF}"; }

# ----------------------------------------------------------------------------
banner "openjob demo — $(date +%H:%M:%S)"
step "configuration"
"$PY" -c "
from job_agent.config import load_config, load_facts
cfg = load_config('config.yaml')
fb = load_facts('facts.yaml')
print(f'  user:           {cfg.user.name} ({cfg.user.city}, {cfg.user.country}, {cfg.user.student_status})')
print(f'  resume:         {cfg.resume.latex_path}')
print(f'  ai backend:     ${BACKEND}')
print(f'  drive api:      {cfg.drive.api.enabled}  (folder_id={cfg.drive.api.folder_id or \"<root>\"})')
print(f'  sheets:         {cfg.tracking.sheets.enabled}  (id={cfg.tracking.sheets.spreadsheet_id})')
print(f'  boards:         greenhouse={len(cfg.targets.boards.greenhouse)}, lever={len(cfg.targets.boards.lever)}, ashby={len(cfg.targets.boards.ashby)}')
print(f'  facts:          {len(fb.facts)} fact records, {len(fb.experience)} experience entries, {len(fb.projects)} projects')
print(f'  honest skills:  {sorted(fb.honest_skills_lower)}')
"

# ----------------------------------------------------------------------------
banner "STEP 1/3 — collect jobs from configured boards (no AI, no Sheet writes)"
step "running run-once"
note "hits Greenhouse / Lever / Ashby JSON endpoints, dedupes, scores, gates by visa+location+min_score"
"$JOB_AGENT" run-once 2>&1 | grep -vE "^.\\\\bullet" | head -20

# ----------------------------------------------------------------------------
banner "STEP 2/3 — top of the queue"
step "matched (above min_score=40)"
"$JOB_AGENT" queue --status matched --limit 5

step "next ${N} jobs we will process for the demo"
JOB_IDS=$("$PY" -c "
from job_agent.db import connect, list_jobs
with connect() as conn:
    jobs = list_jobs(conn, decision_status='matched', limit=$N)
    if not jobs:
        jobs = list_jobs(conn, min_score=20, limit=$N)
print(','.join(str(j.id) for j in jobs))
")
note "selected job IDs: ${JOB_IDS}"
if [[ -z "$JOB_IDS" ]]; then
  echo "${RED}no jobs to demo against — expand targets.boards in config.yaml${OFF}" >&2
  exit 1
fi

# ----------------------------------------------------------------------------
banner "STEP 3/3 — tailor + cover letter + Drive + Sheet for ${N} jobs"
step "this is the expensive part: ${BACKEND} backend, LaTeX compile with bibtex, .docx render, Drive upload, Sheet upsert"
note "watch the per-step lines: tailor → cover → drive → csv → sheet"
echo ""

TS=$(date +%Y%m%d_%H%M%S)
LOG="$ROOT/data/demo_${TS}.log"
"$PY" -u scripts/batch_apply.py --job-ids "$JOB_IDS" --ai-backend "$BACKEND" 2>&1 | tee "$LOG" | sed -E "s/^(\[.*\])/${BOLD}${YELLOW}\1${OFF}/; s/^(.*tailor:)/  ${GREEN}\1${OFF}/; s/^(.*cover :)/  ${GREEN}\1${OFF}/; s/^(.*drive :)/  ${BLUE}\1${OFF}/; s/^(.*sheet :)/  ${BLUE}\1${OFF}/"

# ----------------------------------------------------------------------------
banner "RESULT"

step "files generated locally"
"$PY" -c "
from pathlib import Path
import os
out = Path('output/applications')
ids = '${JOB_IDS}'.split(',')
# Find folders modified today
today_folders = sorted([p for p in out.iterdir() if p.is_dir()], key=os.path.getmtime, reverse=True)[:int('${N}')]
for f in today_folders:
    files = sorted(p.name for p in f.iterdir() if p.is_file())
    print(f'  {f.name}/')
    for fn in files:
        size = (f / fn).stat().st_size
        print(f'    - {fn:<28} {size:>9,} bytes')
"

step "Drive folders"
"$PY" -c "
import csv
ids = set('${JOB_IDS}'.split(','))
with open('data/applications.csv') as fh:
    for r in csv.DictReader(fh):
        if r['job_id'] in ids:
            print(f'  job {r[\"job_id\"]:>3} ({r[\"company\"][:25]}): {r[\"drive_link\"]}')
"

step "Google Sheet"
"$PY" -c "
from job_agent.config import load_config
cfg = load_config('config.yaml')
sid = cfg.tracking.sheets.spreadsheet_id
print(f'  https://docs.google.com/spreadsheets/d/{sid}/edit')
"

step "what the audience can do in the Sheet"
note "tick the 'applied' checkbox once they manually submit the application"
note "set the 'outcome' dropdown (pending / interview / offer / rejected / ghosted)"
note "add notes — re-running the pipeline tomorrow will preserve all of these"

echo ""
echo "${BOLD}${GREEN}done — full log at ${LOG}${OFF}"
