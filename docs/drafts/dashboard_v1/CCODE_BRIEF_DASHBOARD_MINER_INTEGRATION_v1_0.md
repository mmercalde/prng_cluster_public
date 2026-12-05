# CLAUDE CODE BRIEF — Web Dashboard RANGE-MINER Integration (v1.0)

**Host:** VM101 (`~/distributed_prng_analysis`), run as `michael`, venv `source ~/venvs/torch/bin/activate`
**Load first:** the tfm-project-facts skill. Read live source before every claim.

## ⚠ MID-RUN CONSTRAINT — governs everything below

Gate-12 attempt 3 (`distributed_config_t1_d606edbe`) is **executing from this tree right now**.
Until Michael declares the run terminal and evidence gathered:

- **Phase A only** (read-only investigation + scratch drafting).
- **Do NOT modify, create, or delete ANY file inside the repo tree** — tracked or untracked.
  Draft everything in `~/dashboard_work/` (outside the repo).
- **Do NOT touch** the coordinator, workers, sampler (pid 30397), watcher (pid 30402),
  the concurrency TSV, or any `logs/gate12_*` file. Reading them is fine; writing is not.
- **Miner ledger access is read-only URI mode only**: `file:/home/michael/miner_staging/miner_ledger.db?mode=ro`
  (the sampler's pattern). Short-lived connections; never hold a transaction open.
  The same-named ledger at the **repo root is STALE** — never read it for run state.

## Objective

Add RANGE-MINER visibility to `web_dashboard.py` (Flask, port 5002) as a **new, additive data
source**. PWC/ZMQ remain in the pipeline as flag-selectable oracles — existing dashboard views
and data paths must remain byte-for-byte functional. Nothing is removed or demoted (§0 rule).

## Phase A — investigation (NOW, read-only). Deliverable: `~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md`

One falsifiable question: **what is the minimal additive seam through which the dashboard can
render miner run state, and what does each surface authoritatively provide?**

1. **Map the dashboard as-built.** `web_dashboard.py` (2,259L): route table, the data-refresh
   model (server-side poll vs per-request), how `/api/progress` and the workers view source data
   today, where a new tab/route and API endpoint slot in with zero disturbance to existing routes.
2. **Map the ledger schema live.** `sqlite3 "file:...mode=ro" '.schema stripes'` — confirm columns
   (`run_id, stripe_id, seed_start, seed_count, state, claimed_by, phase, family_name,
   survivors_total, …`) against actual DDL. Identify how "current run" is determined (newest
   run_id? WATCHER artifact?) — do not guess, trace it.
3. **Map the event surfaces.** Where `[MINER-SESSION]` WORKER_REGISTERED/DISCONNECTED/RECONNECTED
   and `[S172-BP] summary` records land (which log, format stability, the grep-stable contract at
   `range_miner_coordinator.py:~4862`). Confirm the manifest key that yields `staging_dir` →
   ledger path (the sampler derives it; reuse that derivation, cite file:line).
4. **Propose the design** (in the doc, not in code):
   - New route `/miner` + `/api/miner` returning: per-run stripe census by state and phase
     (pending/claimed/staging/done/failed), eligible-worker count with `obs_status` semantics
     (**an unmeasurable count is UNOBSERVED, never 0**), active worker IDs, recent session
     events, latest `[S172-BP]` metrics if the run is terminal.
   - Config: ledger path derived from manifest (no hardcoding — rule #1), poll interval,
     graceful `UNAVAILABLE` rendering when the ledger is absent/locked (VIR-3: PASS/FAIL/
     UNAVAILABLE, never a silent empty table).
   - Explicit non-goals: no writes anywhere, no coordinator imports that construct objects with
     side effects, no changes to existing routes/templates, no sampler replacement (the TSV
     remains the certification evidence — the dashboard is operator convenience, not authority).
5. **Verification plan** (VIR-1/2/5): how the new endpoint proves execution (row counts vs a
   direct sqlite3 query), clean control (empty/absent ledger → UNAVAILABLE), fault injection
   (locked db file), and that a running certified attempt is unaffected (before/after `ps`,
   ledger mtime untouched by dashboard reads is not provable — instead prove connection is
   mode=ro by attempting a write in a test and asserting it raises).

## Phase B — implementation (ONLY after Michael declares the run terminal)

Apply the reviewed design to `web_dashboard.py` in the repo, single seam, additive. Smoke test
against the just-finished attempt-3 ledger (real data, zero risk). No commits — deny rules stand;
Michael commits + dual-pushes. Session changelog entry required.

## Report

Write Phase A findings to `~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md` with file:line anchors
for every as-built claim, declared searched surfaces (code AND docs/ — VIR-6 addendum), and any
`[UNVERIFIED]` markers where a surface was unreachable. Michael reviews before Phase B; Beta
review if any production-adjacent seam turns out to be touched.
