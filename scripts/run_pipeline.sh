#!/usr/bin/env bash
# run_pipeline.sh — one command that runs the whole job-agent pipeline:
#
#   1. collect from configured boards (Greenhouse / Lever / Ashby)
#   2. re-rank everything against the user's profile + visa + location
#   3. tailor resume + cover letter for every matched job
#   4. upload to Google Drive
#   5. upsert one row per job in the Google Sheet
#
# Manual edits in the Sheet (applied checkbox, outcome dropdown, notes) survive
# subsequent runs.
#
# Usage:
#   ./scripts/run_pipeline.sh                       # process all `matched` jobs
#   ./scripts/run_pipeline.sh --min-score 30        # broader threshold
#   ./scripts/run_pipeline.sh --limit 25            # cap how many to ship
#   ./scripts/run_pipeline.sh --backend claude_subprocess
#   ./scripts/run_pipeline.sh --collect-only        # discover + rank, no AI
#   ./scripts/run_pipeline.sh --skip-collect        # use existing queue
#   ./scripts/run_pipeline.sh --dry-run             # show what would happen, change nothing
#
# Backgrounded form (survive shell exit):
#   nohup ./scripts/run_pipeline.sh > data/pipeline.log 2>&1 &

set -euo pipefail

# ---------- defaults ----------
BACKEND="claude_sdk"      # claude_sdk | claude_subprocess | stub | codex
SELECTOR="--status matched"
LIMIT_FLAG=""
COLLECT="yes"
SHIP="yes"
DRY_RUN="no"

# ---------- arg parse ----------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend|--ai-backend)
      BACKEND="$2"; shift 2 ;;
    --status)
      SELECTOR="--status $2"; shift 2 ;;
    --min-score)
      SELECTOR="--min-score $2"; shift 2 ;;
    --job-ids)
      SELECTOR="--job-ids $2"; shift 2 ;;
    --limit)
      LIMIT_FLAG="--limit $2"; shift 2 ;;
    --collect-only)
      SHIP="no"; shift ;;
    --skip-collect)
      COLLECT="no"; shift ;;
    --dry-run)
      DRY_RUN="yes"; shift ;;
    -h|--help)
      sed -n '2,30p' "$0"; exit 0 ;;
    *)
      echo "unknown flag: $1" >&2; exit 2 ;;
  esac
done

# ---------- locate project root ----------
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." &>/dev/null && pwd)"
cd "$ROOT"

# ---------- pick the venv python ----------
PY="$ROOT/.venv/bin/python"
JOB_AGENT="$ROOT/.venv/bin/job-agent"
if [[ ! -x "$PY" ]]; then
  echo "fatal: virtualenv missing at $PY (run: uv venv --python 3.11 && uv pip install -e '.[dev,google,ai_sdk]')" >&2
  exit 1
fi

# ---------- ensure tex tools are findable for bibtex multi-pass ----------
if [[ -d /Library/TeX/texbin && ":$PATH:" != *":/Library/TeX/texbin:"* ]]; then
  export PATH="/Library/TeX/texbin:$PATH"
fi

# ---------- timestamp-ed log directory ----------
TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$ROOT/data/runs/$TS"
mkdir -p "$LOG_DIR"
echo "==> log dir: $LOG_DIR"
echo "==> backend: $BACKEND"
echo "==> selector: $SELECTOR ${LIMIT_FLAG}"

# ---------- step 1: collect + rank ----------
if [[ "$COLLECT" == "yes" ]]; then
  echo ""
  echo "===================================================="
  echo " STEP 1/3 — collect + rank"
  echo "===================================================="
  "$JOB_AGENT" run-once 2>&1 | tee "$LOG_DIR/01_run_once.log"
fi

# ---------- step 2: show queue snapshot ----------
echo ""
echo "===================================================="
echo " STEP 2/3 — queue snapshot (top 20 matched)"
echo "===================================================="
"$JOB_AGENT" queue --status matched --limit 20 2>&1 | tee "$LOG_DIR/02_queue.log"

if [[ "$SHIP" == "no" ]]; then
  echo ""
  echo "==> --collect-only: stopping here. Tailor/upload skipped."
  exit 0
fi

# ---------- step 3: tailor + ship ----------
echo ""
echo "===================================================="
echo " STEP 3/3 — tailor + Drive + Sheet"
echo "===================================================="

if [[ "$DRY_RUN" == "yes" ]]; then
  echo "==> dry-run: would invoke:"
  echo "    $PY scripts/batch_apply.py $SELECTOR $LIMIT_FLAG --ai-backend $BACKEND"
  exit 0
fi

# shellcheck disable=SC2086  # we want $SELECTOR to split into flag + value
"$PY" -u scripts/batch_apply.py $SELECTOR $LIMIT_FLAG --ai-backend "$BACKEND" \
  2>&1 | tee "$LOG_DIR/03_batch_apply.log"

echo ""
echo "===================================================="
echo " DONE — full log at $LOG_DIR"
echo "===================================================="
echo "Sheet:  $(grep -m1 spreadsheet_id config.yaml | awk '{print $2}' | tr -d \"'\\\"\" \
            | xargs -I{} echo https://docs.google.com/spreadsheets/d/{}/edit)"
