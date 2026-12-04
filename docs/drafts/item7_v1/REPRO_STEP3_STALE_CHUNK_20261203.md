# REPRO — Step 3 with `--step2-apply` off scores a stale chunk (s82r) — 2026-12-03

An independent reproducer for the Step 3 stale-chunk fault, written and run on the worktree at
HEAD `e67ea98` without reading any fix. The test file is `tests/test_step3_stale_chunk_repro.py`
(sha256 `6f9fc82b4a5d5e0eda9b01594ed66c55eea2eeac353eb241915a9c44e53b52d5`). One new test file and
this note; nothing else was created or changed. No commit.

## Prior record

**The searches run** (all in this worktree, HEAD `e67ea98`, 2026-12-03):

1. `grep -rn -i -E "stale|scoring_chunks|chunk_0" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md` — the governance trail, the chapters and the audits.
2. `grep -n -i -E "stale|scoring_chunks" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`
3. `grep -rn -i -E "stale chunk|scoring_chunks" docs/exchange/` — both directions and the ledger.
4. `grep -rn -l -i "stale chunk|stale-chunk|stale_chunk" docs/` and `grep -rn -l -i "step2-apply|step2_apply" docs/`
5. Read in full: `docs/TODO_CONSOLIDATED.md` section 0 (the row on this fault), `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` section 3, `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md` (Q2), `docs/BACKLOG.md` section 15, and the code files cited below.

**Every document found that decides, authorises, schedules or records the subject:**

- `docs/TODO_CONSOLIDATED.md:74` — the row "Step 3 with `--step2-apply` off can score a stale chunk on a rig". Records the mechanism, the fix direction ("leave the rig out of dispatch when its copy fails, or check chunk bytes in off mode; coordinator-path code, Beta before commit"), and the runbook check P15b as the until-then catch. Status: OPEN.
- `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` section 3 — the same mechanism, **CONFIRMED (by reading; not run on a rig)**, plus its limits and the P02c/P15b/P15c checks.
- `docs/drafts/item7_v1/REPORT_STEP0_6_READINESS_CHECK_20261203.md` row 4 — the readiness check that raised it.
- `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md` Q2 and `X-ITEM4-STEP2_R2_BETA_REVIEW.md` Q1 — Beta's recorded mechanism, with fleet execution **UNAVAILABLE**; the on arm was fixed by item 4b.
- `docs/drafts/item4_v1/READY_ITEM4B_20261129.md`, `READY_ITEM4B_FIX1_20261129.md`, `ATTACK_ITEM4B_FIX1_20261129.md` — the on-arm fix (a failed chunk transfer drops the node from dispatch, worker refuses other bytes, aggregate refuses missing/stale/foreign results). Off mode is untouched by item 4b.
- `docs/BACKLOG.md` section 15 — the Step 3 validation floor ("Phase 6") is three contracts stale; a related weakness of the same wall, not the chunk fault itself.
- `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:151-159` — the recorded shared Step 3 input paths.
- `tests/test_item4b_input_binding.py`, `tests/test_item4c_history_binding.py` — the on-arm suites. The off arm had no suite.
- `docs/TODO_CONSOLIDATED.md:63` — the recorded B-2 race: two Step 2/3 runs on one host share `/dev/shm/prng/stepN` (see "other paths" below).

**Labels:** the mechanism is ALREADY RECORDED (row, runbook section 3, Beta Q2) and the on-arm
fix is ALREADY RECORDED (item 4b). NEW: an executable off-mode reproducer — the row itself says
"not reproduced on a rig" and the runbook's confirmation is by reading only; this test reproduces
the off arm end to end on one machine, no rig. CHANGES A RULING: none.

**What was not searched:** the rigs and Proxmox hosts (not contacted; no ssh, per the task
limits), the ser8 archives, the private repository's other branches, the live run trees
(`~/skipsw_run_*`, the main tree), other agents' worktrees, and host state.

## The four points of the claim, one by one

| # | Point | Verdict |
|---|---|---|
| 1 | A failed chunk copy to a remote node is hidden and the node still gets jobs | **CONFIRMED BY TEST** |
| 2 | The worker scores whatever `scoring_chunks/chunk_NNNN.json` it finds, no byte check | **CONFIRMED BY TEST** |
| 3 | The coordinator checks the output's shape only | **CONFIRMED BY TEST** (localhost branch); remote branch CONFIRMED BY READING ONLY |
| 4 | The aggregator does not compare the row count or the seeds with the NPZ | **CONFIRMED BY TEST** |

**Point 1 — CONFIRMED BY TEST.** The real shell ran its own lines: off mode copies chunks with
`scp -q … 2>/dev/null || true` and then prints success unconditionally
(`run_step3_full_scoring.sh:444`, `:447`). The test's `scp` stub returned 1 and copied nothing;
the shell still printed `✓ Chunks distributed to stubrig` and finished with exit 0 and
`STEP 3 COMPLETE`. In off mode only the ramdisk filter applies to the node list (`:406-408`) —
the chunk copy does not remove a node from dispatch — and the real
`ScriptsCoordinator.assign_jobs_to_nodes` (`scripts_coordinator.py:730-754`) gave the node the
job. (The on arm drops the node on a failed copy, `run_step3_full_scoring.sh:421-442`; that half
is item 4b's and is not under test here.)

**Point 2 — CONFIRMED BY TEST.** The job names `scoring_chunks/chunk_0000.json`, a name that
repeats from 0 on every run (`generate_step3_scoring_jobs.py:232`, `:239`). Off-mode jobs carry
none of the binding arguments — the generator adds `--scorer-config-json` only under on
(`:263-266`) — so the worker's byte check never arms (`full_scoring_worker.py:640-648`) and it
loads whatever sits at the path (`:707-710`, `load_survivors_with_metadata` at `:176-183`). The
real worker `main()` ran against a stale chunk of the same name holding different seeds and
scored those seeds with exit 0 and no complaint anywhere.

**Point 3 — CONFIRMED BY TEST.** The real `ScriptsCoordinator._check_output`, localhost branch
(`scripts_coordinator.py:1232-1272`), accepted the foreign-seed output: exists, non-empty, valid
JSON, non-empty list — nothing else. The remote branch (`:1274-1298`) is even weaker (exists and
starts with `{` or `[`) and is **CONFIRMED BY READING ONLY**: it needs ssh, which this task
forbids.

**Point 4 — CONFIRMED BY TEST.** The real Phase 5 aggregation heredoc appended every row with a
`seed` key from the run dir's `chunk_*.json` files with no comparison against the input
survivors (`run_step3_full_scoring.sh:668-680`), and the real Phase 6 validation checked only the
keys and the feature count (`:778-816`, checks at `:795-806`) and printed `✅ VALIDATION PASSED`.
The stale seeds reached `survivors_with_scores.json` with the shell exiting 0.

## The test

`tests/test_step3_stale_chunk_repro.py`, three cases, one fake "rig" (a temp tree) per run,
synthetic seeds and histories only (no real draw file is read or written), CPU only, no ssh to
any machine, no GPU.

**Real code driven, and what is stubbed.** Real: `run_step3_full_scoring.sh` end to end (its own
Phases 1-6, including the exact scp/echo lines named above); the real
`generate_step3_scoring_jobs.py`; the real `full_scoring_worker.py` `main()` in a CPU child
(only `setup_gpu_environment` is blanked so the real scorer runs on CPU instead of the card);
the Phase 5 aggregation and Phase 6 validation heredocs cut verbatim out of the shell; the real
`ScriptsCoordinator.load_config` / `load_jobs` / `assign_jobs_to_nodes` / `_check_output`.
Stubbed, and why: `ramdisk_preload.sh` (the real one writes `/dev/shm/prng`, shared live state —
this suite never writes there and checks that it did not), `ssh` and `scp` (transport; a knob
makes the chunk push fail in Case A), and the coordinator's per-job executor (the real one ssh's
`distributed_worker.py`, which would bind a GPU and read `/dev/shm/prng/step3`; the stub runs the
real planning and then the real worker per assignment, with the job's hard-coded ramdisk history
paths mapped to a private stand-in — the rig's ramdisk histories verified in the preload, so
that substitution does not change the fault, which is that the *chunk* copy failed and nothing
noticed).

**Case A** stages a stale `chunk_0000.json` (different seeds, same name) on the fake rig, makes
the chunk copy fail, and runs the whole shell. The assertions encode the fault being ABSENT, so
they are RED today: the shell must refuse a failed copy; no success line for the failed node;
the failed node gets no jobs; the worker scores this run's seeds; the coordinator refuses the
foreign-seed output; the aggregate equals the input seed set and row count (the runbook's P15b
form). All six are red today.

**Case B** feeds the real aggregation and validation heredocs a result file with seeds from
nowhere, and one with a row missing, and asserts validation refuses. Both red today; the control
with correct rows passes (B0).

**Case C** is the same run with a working copy: everything passes, and must stay green when the
fault is fixed.

The suite records `Z.worktree_unchanged` (git status equal before and after) and
`Z.dev_shm_prng_unchanged` — both green.

## Run record

Exact command, from the worktree root, nothing set in the shell:

```
python3 -B -u tests/test_step3_stale_chunk_repro.py --keep
```

Output (verbatim; also saved at `logs/test_step3_stale_chunk_repro/full_run_20261203.txt`,
sha256 `bf514f09fcb3cdff60c19777bb2ab520821591aaf46ffb61e2a180eeb976ee7b7`; exit code 1):

```text

=== Case A: a failed chunk copy, a stale chunk of the same name, scored, nothing fails. Assertions encode the fault being ABSENT (RED today).
[FAIL] A1.shell_refuses_failed_copy observed: shell rc 0; the shell printed STEP 3 COMPLETE -- a failed chunk copy changed nothing
[FAIL] A2.no_success_line_for_failed_node observed: the shell printed '✓ Chunks distributed to stubrig' although its scp returned 1 (run_step3_full_scoring.sh:444, :447)
[FAIL] A3.failed_node_gets_no_jobs observed: real assign_jobs_to_nodes gave stubrig ['full_scoring_0000'] -- the node is still in the config and still dispatched (off mode, :406-408)
[FAIL] A4.worker_scores_this_runs_seeds observed: the real worker main() scored [99001, 99002, 99003] from scoring_chunks/chunk_0000.json -- the stale chunk's seeds ([99001, 99002, 99003]), not this run's ([1001, 2002, 3003]); rc of the worker run: 0
[FAIL] A5.coordinator_refuses_foreign_seed_output observed: real _check_output accepted the output: success=True, error=None, failure_mode=None -- shape only, no seed comparison
[FAIL] A6.aggregate_equals_input_seed_set observed: survivors_with_scores.json holds [99001, 99002, 99003] (3 rows) -- the stale seeds passed aggregation and validation with the shell exiting 0

=== Case B: an aggregate with foreign or missing seeds passes validation today. Assertions encode refusal (RED today).
[PASS] B0.control_correct_rows_pass observed: aggregate rc 0, validation rc 0, seeds [1001, 2002, 3003]
[FAIL] B1.validation_refuses_foreign_seeds observed: aggregate rc 0, validation rc 0, survivors written: True with seeds [77701, 77702, 77703] -- no comparison with the NPZ (run_step3_full_scoring.sh:668-680, :796-806)
[FAIL] B2.validation_refuses_missing_seeds observed: aggregate rc 0, validation rc 0, survivors written: True with 2 of 3 rows -- row count is not compared either

=== Case C: a good run -- the copy works, the worker scores this run's chunk. GREEN today and must stay green.
[PASS] C1.shell_completes observed: shell rc 0
[PASS] C2.worker_scores_this_runs_seeds observed: worker scored [1001, 2002, 3003]
[PASS] C3.aggregate_equals_input_seed_set observed: survivors_with_scores.json holds [3003, 1001, 2002] (3 rows)
[PASS] C4.coordinator_accepts_correct_output observed: real _check_output success=True, error=None, failure_mode=None
[PASS] Z.worktree_unchanged git status --porcelain equal before/after
[PASS] Z.dev_shm_prng_unchanged /dev/shm/prng listing before == after (this suite never writes it)
SUMMARY 5/15 gates in 11 s (Case A and Case B are RED today by design: the fault they assert absent is present; Case C must be green)
```

The reds are the point: Case A and Case B assert the fault is absent, and every red names the
observed behaviour at that link. When a fix lands (stop the node on a failed copy, or check
chunk bytes in off mode, as the TODO row directs), the same test turns green without changes.
Case C guards the good path.

## What could not be exercised without a rig

- The real ssh/scp transport (stubbed; the task forbids ssh).
- A worker subprocess on a rig reading the real `/dev/shm/prng/step3` (the job's hard-coded
  ramdisk paths are mapped to a private stand-in; the real ramdisk is shared live state).
- GPU scoring (CPU only; `setup_gpu_environment` blanked).
- The real coordinator's `run()` executor and `distributed_worker.py` (would bind a GPU).
- The remote branch of `_check_output` (`scripts_coordinator.py:1274-1298`); the localhost
  branch (`:1232-1272`) was exercised and is the stronger of the two.

## Every other path by which Step 3 could score rows that are not this run's

1. **The retry on localhost** — `scripts_coordinator.py:1300-1330`. When a remote job fails, it
   is retried on localhost, which reads the launch tree's chunk (path mapping `:578-598`; the
   generator rewrote that chunk this run). So a rig whose stale chunk is unreadable self-heals
   with the correct rows, silently; when the stale chunk IS readable there is no retry and the
   stale rows are scored (Case A). CONFIRMED (no-retry half by test; retry half by reading).
2. **A leftover `full_scoring_results` folder** — Phase 5 reads only the dir Phase 4 picked
   (`run_step3_full_scoring.sh:511`, `:580`), so other runs' folders are not globbed. But the
   run id is second-granular (`scripts_coordinator.py:472`): two runs in the same second share a
   dir name, and if the coordinator died before creating its dir, the newest leftover dir would
   receive this run's pulled files and be aggregated together with whatever it already held.
   UNVERIFIED (mechanism by reading; not executed).
3. **The pull-back from the rig** — `run_step3_full_scoring.sh:535-536`: a failed pull prints
   `(no results from $NODE)` and continues, so a rig that scored rows can contribute nothing and
   the aggregate silently holds fewer rows than the jobs. CONFIRMED (the acceptance of fewer
   rows is Case B2; the pull-failure half by reading of `:536`).
4. **Stale forward/reverse survivors files** — `generate_step3_scoring_jobs.py:255-261`: the
   jobs name `<remote base>/<basename>` with the same name-reuse and no byte check as the
   chunks. The three-run runbook passes neither flag (shell defaults empty). CONFIRMED by
   reading (same mechanism as the chunks; not executed).
5. **Wrong ramdisk histories** — `generate_step3_scoring_jobs.py:240-241` name
   `/dev/shm/prng/step3/<name>`. This path IS guarded in off mode: the preload verifies the
   copies by sha256 (`ramdisk_preload.sh:92-119`) and unverified nodes are dropped from dispatch
   (`run_step3_full_scoring.sh:406-408`; `scripts_coordinator.py:560-574`). The recorded B-2
   race (`docs/TODO_CONSOLIDATED.md:63`) — a concurrent Step 2/3 run on the same host replacing
   the copies after verification — is fixed after the Step 0-6 run. CONFIRMED for the guard.
6. **Error rows still aggregate** — Phase 5 appends every row with a `seed` key, error rows
   included (`run_step3_full_scoring.sh:675-678`). CONFIRMED by reading.
7. **A stale chunk with an index at or above this run's chunk count** is never named by a job
   (jobs name only the chunks the generator wrote). CONFIRMED by reading (also runbook section 3
   "Limits").
8. **The on arm** (`--step2-apply on`) is guarded — worker refuses other bytes
   (`full_scoring_worker.py:640-652`), the shell drops nodes whose copy failed
   (`run_step3_full_scoring.sh:421-442`), the aggregate refuses missing/stale/foreign results
   (`:601-621`) — and is covered by `tests/test_item4b_input_binding.py` and
   `tests/test_item4c_history_binding.py`. Not this test's scope. CONFIRMED by reading and by
   those suites.

**Already in place as the until-then catch:** the runbook's P15b (scored seed set equals the NPZ
seed set, same row count) and P15c (rig-side chunk hashes), after Step 3. They detect the rows
this fault produces; they do not prevent them.

**Limits of this repro, plainly:** one machine, one chunk, one fake node, synthetic data. It
shows the path is open and that nothing along it fails; it says nothing about how often the path
is taken on the real fleet, or what the rows do downstream — the TODO row records that wrong
rows reach Step 5 with no error and that the size is unmeasured. This note makes no claim about
what the pipeline learns from such rows.
