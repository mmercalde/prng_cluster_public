# ATTACK · Item 6 v4 re-attack (R1, N-a, N-b, N-c fixes) · 2026-11-30 night

Team Alpha attack agent s26g. Did not write this code. Nothing committed, pushed or launched; no GPU, rig, ssh, relay,
WATCHER on the main tree, or real run. Synthetic draws only (lane A / lane D fixture makers); no draw value printed.
Clone = main `2eb65de` + every `_land_item6_v4/FILES.txt` entry (`sha256sum -c SHA256SUMS`: all OK, none missing;
`FILES.txt` has no sum of its own) + the 3 item 6 fragments and 2 lane C fragments applied (clone only,
`out/apply_fragments.py.txt`). Lane dir `/home/michael/agent_lanes_20261130/s26g_item6reattack2/` (`out/`: probe, logs,
`SHA256_evidence.txt`). Line numbers = v4 landing files. **Yardstick:** nothing here measures hit rate vs `k/1000`: UNAVAILABLE.

## Prior record
**Searches run** (main tree, read only). Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, each
`/bin/grep -rlE`: `decision_unbound|step5_argv_problem`, `origin.*replay_fixture|fixture_request`, `ATTACK_ITEM6_V4|s26g`: no hit.
`enable[-_]diagnostics.*loop|diagnostics-level full`: 3 hits, read (`X-CH14-DIAG_R2..R4` Alpha replies; CH14 gating, other subject).
Also read: attack v3 (`_read/ATTACK_ITEM6_V3_20261130.md`), fix report `READY_ITEM6_FIX_R1_NA_NC_20261130.md`, fragments README.
**Labels.** Every NOTE below is NEW except N-3 (same class as v3 N-c (i), ALREADY RECORDED there, now for the Step 1 manifest).
Nothing CHANGES A RULING. **Not searched:** the host beyond the paths named, ser8, the private repo, project files outside it.

## BREAK list
None. No case met the stopping rule.

## Point by point (1-2 probes each)
**(1) Step list routes.** Probe P2 (`out/p2_v4_routes.py.txt`, result `out/p2_result.txt`, lane A FakeWatcher, real LoopRunner):
(b) forged re-hashed decision `needs_approval: 1` (truthy, not `True`) with `[3,5,6]` → rc 1, STOPPED `STEPS_NOT_ALLOWED_V1`, no
pending.json (`watcher_loop.py:390` uses `is not True`; safe side). (c) `[6.0]` → runs, COMPLETE (equal to `[6]` in Python; harmless).
By reading: every route that turns a saved decision into steps or pending.json calls `decision_unbound` — `_advance` `:1716`
(resume `run`, `run6_after_reject`, fresh), `write_pending` `:1565`, `_pending_unbound` `:1257` (reconcile with pending, approve,
reject). `reconcile` sends `needs_approval` truthy to `pending` only (`:1223-1225`), never to `run`. Crash points: A_RUNNING after
crash → INTERRUPTED → STOPPED when unsealed (`:1287-1300`); no step re-runs. Gate G45 passes and its mutants were credited (fix log).
**(2) Children without the set.** `start` checks marker and Step 1 manifest before any child (`:1138-1139`), on run, approve,
reject. Real WATCHER entry: E41 and E41S PASS (`out/v4_E41_rerun.txt`). See N-3 for the gap after start.
**(3) Step 5 without `--diagnostics-level full`.** WATCHER starts the Step 5 command only via `_run_step_streaming`
(`watcher_agent.py:2678`), which calls the hook before `Popen` (`:3117-3118`); the hook refuses a missing level (`watcher_loop.py:556-569`).
G40, G44, G47 PASS. Gaps in what "full" means: N-2.
**(4) False refusals.** Good workspaces: lane A **30/30 PASS** (`out/v4_A.txt`), entry replay E41/E41S/E42/E42B/E25/E43G/E44/E31/E20A
PASS, E09/E28 NOT_BUILT as recorded (`out/v4_Dentry.txt`, `out/v4_E41_rerun.txt`). P2 controls: (d) fixture `[3,5,6]` → pending →
reject → next `--loop` runs `[6]`, COMPLETE; (e) marker `execution_set_nodes` as a list `["localhost"]` → cut, resume runs `[6]`,
COMPLETE (strict equality holds across the JSON round trip). No false refusal found. Known by design, not re-tested: open points 2
and 5 of the fix report (marker edited between pin and resume; cycles pinned before the add-on stop `BINDING_MISMATCH`).

## NOTE list
**N-1 · A forged decision becomes an approvable request with no fixture behind it.** P2 (a): routine cycle (context `fixture: null`)
cut after decision.json; decision edited to `needs_approval true`, `steps [3,5,6]`, `request_id forged-1`, re-hashed → restart:
pending.json `[3,5,6]`; `approve forged-1` → steps `[3,5,6]` run, COMPLETE. `decision_unbound` (`:362-401`) checks digests, links,
the list shape and "no approval ⇒ [6]", but not that a request exists: `decide` makes a longer list only from a pinned fixture
(`:1020-1022`). Not a BREAK: it needs a hand edit inside `loop_runs/` and the approval test hook, and ends where a real fixture
request ends. The digests are plain sha256, so they stop accidents, not edits. Smallest fix: in `decision_unbound`, when
`needs_approval` is true, require `ctx["fixture"]` non-null, `sha256_file(pinned_path) == fixture.sha256`, and
`fixture_request(pinned_path, ctx["graded_draw"])` equal to the decision's `steps` and `request_id`.
**N-2 · The hook checks the token, not the effective level.** P2 (f): `step5_argv_problem` (`:350-359`) returns OK for
`... --diagnostics-level full --diagnostics-level legacy`, for `... full --diagnostics-l legacy` (argparse abbreviation; last
value wins; parser at `meta_prediction_optimizer_anti_overfit.py:3374`, no `allow_abbrev` found by grep) and for an argv with no
`--enable-diagnostics` (full acts only with it, `:398`, `:2891`). Each needs a hand-made workspace manifest (an extra key, or
`enable_diagnostics: false`); the loop's own params never carry `enable_diagnostics` (`_params`, `:1488-1510`). Training is the
same at every level. Smallest fix: in `step5_argv_problem`, require exactly one token starting `--diagnostics-l` and require
`--enable-diagnostics`; or add `enable_diagnostics: True` to `_params` and check it in `decision_unbound`.
**N-3 · Step 1 manifest read twice (check vs use).** `start` checks `<ws>/agent_manifests/window_optimizer.json` once
(`watcher_loop.py:1139`); WATCHER reads it again when it freezes the set at the first `run_step` of the process
(`watcher_agent.py:1903-1914`, `:2112`). The Chapter 13 grade child runs in between. A manifest edited in that window gives the
full-fleet result v3 N-a showed (read-only SSH preflight). By reading; not run. Smallest fix: in `StepHook.intent` (any step) or
before the first `run_step`, repeat `require_step1_execution_set_declared`, as N-c (i) did for Step 5; or have the loop freeze the
set itself right after `start`.
**N-4 · Harness note.** My first entry-replay run gave E41 FAIL "the source checkout changed (L29)" because I ran probe P2 and lane A
in the same clone at the same time; E41 alone in the same clone: PASS. Not a code finding. The harness default output dir is
`~/tfm_loop_selftest/` (`loop_harness.py:35`), outside an agent lane unless `LOOP_TEST_DIR` is set; I removed my one run dir there.

## Could not test, and why
- N-3 with the real WATCHER and a mid-run manifest edit: not run (needs a timed edit during the grade child; probe budget).
- N-2 through a real Step 5 child: not run (would train); argparse behaviour by reading only.
- Mutant runs of lane A / entry replay: not rerun (the fix report's logs credit them; scope was routes, not gate strength).
- Restart after a crash inside `write_json_atomic` itself: by reading only (atomic rename; a malformed decision.json reads as
  None (`read_json`, `:197-205`), so `reconcile` falls through to `resume decide` and `decide` writes it again; no step from it).
