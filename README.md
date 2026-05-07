# job-agent

Local, zero-cost AI job application autopilot for a master's student.

Reads a LaTeX resume + a verified facts file, finds relevant jobs, filters by
location and visa fit, tailors the resume **without** changing its structure or
inventing facts, generates a cover letter, saves the package to a Google Drive
sync folder, logs every application to a CSV (and SQLite), and autofills
applications in the browser. Pauses before final submit by default.

## Status

> **Automatic job application is not working yet.** The `autofill` command and
> the browser-automation pipeline (Playwright form filling, click-through to
> submit, captcha handling, multi-step ATS flows) are scaffolded but **not
> functional**. Treat them as a planned future feature.
>
> What does work today: collecting jobs from configured Greenhouse / Lever /
> Ashby boards, scoring them against your config, and generating tailored
> resumes + cover letters. Submitting the application is currently a manual
> step you do yourself in the browser, using the generated PDFs.
>
> Anything below that mentions `autofill`, `mark-submitted`, or browser-driven
> submission is documenting the *intended* end state, not the current one.

## Quick start

```sh
uv venv --python 3.11
uv pip install -e ".[dev]"
cp config.example.yaml config.yaml      # then edit
cp facts.example.yaml facts.yaml         # then edit (this is the only source of truth for claims)
job-agent init                           # creates data/ and SQLite db
job-agent ingest-url <url>               # ingest a single posting
job-agent queue                          # see what's ready to review
job-agent generate <job-id>              # tailored resume + cover letter
job-agent export <job-id>                # copy to Drive folder + update CSV
job-agent autofill <job-id>              # opens browser, pauses before submit
```

For browser autofill: `uv pip install -e ".[browser]" && playwright install chromium`.

For LaTeX compile: install MacTeX or BasicTeX so `latexmk` is on PATH.

### Run with embeddings (semantic scoring)

The default scorer is keyword-coverage. Switch on the embedding scorer
(BAAI/bge-m3 against your `facts.yaml`):

```sh
docker compose up embeddings -d         # ~30-60s on first boot to warm bge-m3
# in config.yaml:
#   scoring: { engine: "embedding" }
#   embeddings: { backend: "tei" }      # already the default
job-agent rank                          # re-score the queue using cosines
job-agent inspect <id>                  # see matched_facts + gaps
```

The breakdown (matched_facts, gaps, optional rubric output) lives in the new
`job_score_breakdown` table. Visa, language, location-country, and
excluded-keyword hard gates run first via the disqualifier engine and short-
circuit jobs to `decision_status=rejected_by_disqualifier`.

To run without docker, install `[scoring]` extras and set
`embeddings.backend: "local"` (slower; downloads bge-m3 on first use).

## Safety defaults

- Pause before final submit.
- Pause on visa, sponsorship, salary, demographic, legal-attestation fields.
- Reject any tailored resume whose section order, macro shape, or PDF compile differs from the baseline.
- Reject any generated text containing claims not backed by `facts.yaml`.
- Never store passwords. Use the user's existing browser session via Playwright persistent profile.

## Layout

```
src/job_agent/
  config.py        # config + facts loaders
  db.py            # SQLite schema and helpers
  models.py        # dataclasses
  claim_check.py   # deterministic anti-hallucination gate
  collectors/      # greenhouse, lever, ashby, manual url
  filtering/       # location, visa, ranking
  resume/          # latex guard + tailoring + compile
  cover_letter/    # template + generator
  exporters/       # drive folder + csv tracker
  autofill/        # playwright browser automation
  ai/              # backend abstraction (stub, claude_code, codex)
  prompts/         # prompt templates
  cli.py           # click CLI
  runner.py        # one-shot + scheduled daemon
tests/             # pytest (unit + integration + e2e)
examples/          # sample resume + mock_form.html
data/              # local SQLite + audit log (gitignored)
output/            # tailored .tex/.pdf per application (gitignored)
```

## Setup

1. **Python**: `uv venv --python 3.11 && uv pip install -e ".[dev]"`.
2. **LaTeX**: install `tectonic` (preferred — `brew install tectonic`) or MacTeX/`latexmk`.
3. **Browser autofill** (optional, only needed for `autofill`):
   `uv pip install -e ".[browser]" && playwright install chromium`
4. **Google Drive Desktop**: install and pick a sync folder; put its absolute path
   in `drive.sync_folder` in `config.yaml`.
5. **AI backend** (optional): set `ai.backend` to `claude_code` or `codex` once
   you have the corresponding CLI installed and authenticated. The default
   `stub` backend produces a valid, structurally-identical resume PDF and a
   fact-anchored cover letter without any AI calls.

## Daily flow

```sh
job-agent run-once          # collect from configured boards + score everything
job-agent queue             # see what's ready
job-agent inspect <id>      # show why a job matched
job-agent generate <id>     # tailored resume + cover letter (compiled to PDF)
job-agent export <id>       # copy to Drive folder + update CSV
job-agent autofill <id>     # opens Chromium, fills basic fields, pauses before submit
job-agent mark-submitted <id>
```

## What the agent will refuse to do

- Add a project, employer, technology, or metric not in `facts.yaml`.
- Change resume section order, macro shape, or structure.
- Submit a form without your final approval (unless you opted in for that site).
- Auto-answer visa, sponsorship, salary, demographic, or clearance questions.
- Compile a tailored resume that fails LaTeX compilation.

## Troubleshooting

- **"no LaTeX engine found"** → install tectonic or latexmk.
- **"drive sync folder not found"** → install Google Drive Desktop and create
  the folder named in `drive.sync_folder`.
- **First tectonic run is slow** (~1 min) — it's downloading TeX packages on
  demand. Subsequent runs are seconds.
- **Resume looks unchanged** — with `ai.backend: stub` no rewrites are applied,
  but you still get a clean, claim-checked PDF copy of your canonical CV.
  Switch to `claude_code` or `codex` for actual tailoring.

## Privacy & secrets

- `config.yaml` and `facts.yaml` are gitignored.
- `examples/user_resume/` is gitignored by default — move your canonical
  resume out if you want to commit it.
- `output/`, `data/`, `.browser_profile/` are gitignored.
- The agent never stores passwords. Browser autofill uses Playwright's
  persistent context so your existing logins stay in your own profile.
