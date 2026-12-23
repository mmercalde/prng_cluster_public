# READY D4: row B166 (d4, checkpoint-folder lock), landing preparation with the five ruled changes (s557a)

Base: ffdec6d21a755b3bac158caca93aa2f76d173315 (worktree HEAD checked first: equal). Main at start: the same.
Proof and scratch folders: `/home/michael/s557a_scratch` (`base0/` a clone at BASE, `vchk/` and `vchk2/` apply checks,
`mut/` the mutant tree copies, `bt/` pytest temp roots, `t/` TMPDIRs, `dbs*/` discovery-boundary scratch, `collect/`,
`tools/`, `logs/`, `idx_pkg` and `idx_s550a` temporary git index files). The worktree holds the package, uncommitted.

Team Alpha build agent s557a, box `kamrui`, CPU only. No commit, push, branch, pipeline run, GPU, rig, ssh or network.
No real dataset, pointer, draw file, ledger or receipt opened; every run used synthetic fixtures. Nothing here
measures hit rate.

## Prior record

**Searches run** (worktree at BASE + package). Terms: `B166|s557a|s552b|GAP-3|RecursionError|start time not recorded`.
- `grep -c -i -E` over `docs/PROJECT_FILE_CATALOG.md` (0), `docs/TODO_CONSOLIDATED.md` (row B166 `:426`, B169),
  `docs/BACKLOG.md` (0), `docs/LEADS.md` (0).
- `grep -l -i -E` over `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
  `docs/*_AUDIT.md`: no hit on these terms.
- `docs/exchange/`: the X-B123-SETTINGS R1-R5 pairs and `LEDGER.md`, as READY_s550a and ATTACK_s552b list them.
  Not read again here.
- `docs/drafts/`: `k3_b189_landing_prep_20261222/` (proof-list form); `b183_landing_prep_20261222/` is not on main.

**Documents that decide, authorise, schedule or record the subject:** `docs/TODO_CONSOLIDATED.md:426` row B166;
`RULING_1340.txt` part B items 8-11; `RULING_1524.txt` item 1; `READY_s550a.md`; `ATTACK_s552b.md` (GAP-1..3,
NIT-1..2, "For the owner" 1-6).

| Item | Label |
|---|---|
| GAP-1, GAP-3, NIT-1 fixes; GAP-2 test; NIT-2 docstrings | ALREADY RECORDED (ATTACK_s552b; ruled RULING_1524 item 1); the changes are NEW |
| The s418a sweep case `published-trial settings file` changed stop line | NEW (see Stopped on 1) |
| The WOB discovery-boundary hunk added | NEW (registration of GAP-3, step 8 of the brief) |
| Partition limit, check-then-write window, L1-L5, Limit U, forkserver, relative root | ALREADY RECORDED (READY_s550a stated limits) |
| `_D4_THIS_COMMIT`, named-study preflight | ALREADY RECORDED (READY_s550a "Stopped on" 2 and 1) |

**Not searched:** the host, ser8 archives, the private repository, project files outside the repository, `logs/`.

## What B166 does (ten lines)

1. Each Step 1 run takes an exclusive lock on its checkpoint folder (`checkpoint.lock`, a Linux OFD lock), fresh or resume.
2. The lock is held until the process ends. A child forked or exec'd after the take does not keep it (O_CLOEXEC).
3. A second process on a held folder is refused at once, non-zero, naming the holder from its holder record.
4. A checkpoint root that is not on a local filesystem is refused before anything is created. There is no override.
5. Before each Step 1 write after the take, the run checks that it still holds the lock. If it lost it, it stops.
6. Optuna storage writes of the run's study go through a guarded storage wrapper that runs the same check.
7. Every refusal names a B148 cause token and ends with the ruled sentence (`STOP_SENTENCE`, LOCK:143).
8. Storage faults at the folder, the lock file or the holder record are a named storage refusal, not a traceback.
9. Steps 2-6 readers take no lock. `write_row_run_binding` uses a per-process temp name.
10. d3's F2 limit test and the three B160 `..._until_d4` probes now assert the closed behaviour.

## The rulings

- `RULING_1340.txt` item 8: "(a) Fix all four (Q3, Q4, Q5, Q7) in one Claude fix round ... This is one more round by
  the owner's yes; it is the last." Item 9: "(b) No round 6. The package lands after the Claude attack and its proof;
  Beta reads it after commit. The record says so in plain words." Item 10: "(c) The refusal sentence: Beta's sentence
  as written, cause token kept, the behaviour tested apart from the English." Item 11: "(d) The partition limit ...
  a named limit in the row; `n_parallel > 1` is its own later job."
- `RULING_1524.txt` item 1: "B166: your recommendation is taken. In the landing prep: fix GAP-1 (catch the
  `RecursionError`, give the storage refusal), fix GAP-3 (the guard call before the settings-pair loop), fix NIT-1,
  land GAP-2's test, NIT-2 in the same prep. Each fix turns s552b's test green. A Claude agent that wrote none of it
  checks those five changes. No Beta round, as ruled 1:40 PM. Then the proof and the landing command."

## How the package was applied

`git apply --check` then `git apply` of `package_s550a.diff` on BASE: clean. None of its 29 paths changed between
s552b's base `8c2aabe` and BASE (`git diff --name-only 8c2aabe HEAD` against `landing_paths.txt`: empty). No hunk
placed by hand. `docs/TODO_CONSOLIDATED.md` is not in the package. s552b's tests moved to `tests/` with path fixes
only: `REPO` (`tests/test_d4_attack_s552b.py:27`, `tests/test_d4_attack_s552b_q7.py:15`), the tracer path
(`tests/s552b_driver.py:33`) and two docstring path mentions. The scratch tools `tool_mutants.py` and `tool_sweep.py`
are not shipped.

## The five changes

**1. GAP-1** `utils/checkpoint_folder_lock.py:435-438`. On a re-take, a `RecursionError` from the holder-record reread
gives `CheckpointLockStorageError` (`checkpoint_lock_storage_error`); the text names `RecursionError` as the cause.
Test `tests/test_d4_attack_s552b_q7.py:118` (was strict xfail; now asserts the storage refusal, the cause named,
the lock still held).
Red: `FAILED ...::test_retake_with_a_deeply_nested_own_record_is_named` / `E RecursionError: maximum recursion depth
exceeded while decoding a JSON array from a unicode string`; `2 failed, 9 passed in 0.20s` (with NIT-1).
Green: `11 passed in 0.16s`.

**2. GAP-3** `window_optimizer_bayesian.py:1285-1288`. `guard_run_write("published-trial settings file")` in
`write_published_trials_record`, right before the pair loop (`:1289`). The WOIF check (WOIF:4709-4711) stays.
Test `tests/test_d4_attack_s552b.py:153`, renamed from `..._lets_the_pair_land` to
`test_q4_loss_inside_the_study_snapshot_stops_at_the_pair_check`. The expected stop line is now
`published-trial settings file`, and no pair file may change.
Red: `AssertionError: ['[B123-D4-LOCK] coverage record (prng_analysis.db): REFUSED ...']`; `1 failed, 15 deselected
in 2.00s`. Green: `1 passed, 15 deselected in 1.96s`.

**3. NIT-1** `utils/checkpoint_folder_lock.py:362-364`. If `/proc` gives a start time but the record's
`process_start_ticks` is null: "pid N alive, start time not recorded; holder unknown". The other holder texts are
unchanged. `STOP_SENTENCE` is not touched (LOCK:143; pinned by `test_refusal_texts_end_with_the_ruled_sentence...`).
Test `tests/test_d4_attack_s552b_q7.py:145` (was strict xfail; now also asserts the new wording).
Red: `AssertionError: holder record {... "process_start_ticks": null} (pid 1792492 is now another process: the record
is from an earlier holder; ...)`. Green: in the same `11 passed in 0.16s`.

**4. GAP-2** `tests/test_d4_attack_s552b.py:185` `test_q5_second_candidate_protected_when_loss_follows_the_first_check`
landed as s552b wrote it. It passes: `16 passed in 36.06s` (whole file, final tree). s552b measured that it kills
MQ5-once-before-loop. s557a did not run that mutant again.

**5. NIT-2** three docstrings, tests only: `tests/attack_s411a/test_s411a_lock_unit.py:268-269`,
`tests/test_step1_b123_d4_s409a_lock.py:9`, `tests/test_step1_b123_s370a_round.py:173`. No "WATCHER escalates" or
"never-retry" is left in them (`grep -n -i`).

**Registration (brief step 8).** GAP-3 adds 4 lines to `window_optimizer_bayesian.py`, which `G-NONSCREEN` compares
with the anchor `549b73a`. d4's WOB entry (`tests/test_discovery_boundary.py:1960-1977`) gets one more hunk,
`(1254, 0, 1284, 4)`, and the 8 landed starts after it move by 4. The anchor does not move. The exact comparison
stays. The hunks were recomputed with s550a's tool, with d4's own entries left out, and checked by replay. The result
equals the hand arithmetic. WO and WOIF are unchanged. Red: `FAIL G-NONSCREEN [NS-text] window_optimizer_bayesian.py
differs from 549b73a ...`, `MUTANTS 82/83`, `SENTINEL: FAIL`. Green: `MUTANTS 83/83 DETECTED`,
`COMPLETION SENTINEL: PASS`. The two other gates READY_s550a names (threshold, SR-1) give the same lines as on BASE.

## Mutants (each in a fresh copy of the tree, `~/s557a_scratch/tools/mutants.py`, `logs/mutants.jsonl`)

| Mutant | Removes | Test | Result |
|---|---|---|---|
| M-GAP1 | the `except RecursionError` branch | q7 `:118` | KILLED (`1 failed`, RecursionError traceback) |
| M-NIT1 | the null-start-time branch | q7 `:145` | KILLED (`1 failed`, "is now another process") |
| M-GAP3 | the `_d4_guard_p(...)` call | attack `:153` | KILLED (`1 failed`, stops at `coverage record`) |
| M-GAP3 | the same | `test_s418a_p1_runs.py -k published-trial` | KILLED (`1 failed, 17 deselected`) |

## Suites (final tree, CPU only, NEW only; 7 lanes; pytest form unless marked)

| File | READY_s550a | s557a |
|---|---|---|
| tests/test_step1_b123_d4_s550a_r5.py | 18 passed | 18 passed in 13.97s |
| tests/test_step1_b123_d4_s434a_launch.py | 105 passed | 105 passed in 153.93s |
| tests/test_step1_b123_published_trial_config.py | 530 passed, 650 warnings | 530 passed, 650 warnings in 721.92s |
| tests/attack_s411a/test_s411a_item8.py | 1 passed | 1 passed in 1.21s |
| tests/attack_s411a/test_s411a_lock_unit.py | 13 passed | 13 passed in 1.17s |
| tests/attack_s411a/test_s411a_runs.py | 6 passed, 1 xfailed | 6 passed, 1 xfailed, 2 warnings in 15.16s |
| tests/attack_s418a/test_s418a_lock_unit.py | 33 passed | 33 passed in 4.95s |
| tests/attack_s418a/test_s418a_p1_runs.py | 18 passed | first run `1 failed, 17 passed` (Stopped on 1); after the case update `18 passed in 37.86s` |
| tests/attack_s418a/test_s418a_proc_locks.py | 2 passed | 2 passed in 8.81s |
| tests/attack_s428a/test_s428a_mutant_killers.py | 2 passed | 2 passed in 0.31s |
| tests/attack_s393a/test_attack_s393a_merge.py | 7 passed | 7 passed, 6 warnings in 17.40s |
| tests/attack_s397a/test_resume_overlap.py | 2 passed | 2 passed in 5.12s |
| tests/attack_s397a/test_s397a_attack.py | 11 passed | 11 passed, 6 warnings in 20.30s |
| tests/test_step1_b123_d4_s409a_lock.py | 59 passed | 59 passed, 4 warnings in 69.24s |
| tests/test_step1_b123_d4_s424a_ofd.py | 33 passed | 33 passed in 9.64s |
| tests/test_step1_b123_d4_s434a_m10.py | 3 passed | 3 passed in 2.19s |
| tests/test_step1_b123_s370a_round.py | 6 passed | 6 passed, 6 warnings in 23.34s |
| tests/test_discovery_boundary.py (script) | MUTANTS 83/83; SENTINEL PASS | MUTANTS 83/83 DETECTED; SENTINEL PASS |
| tests/test_s172_threshold_propagation.py (script) | GATES 3/5 · 1 FAIL · 1 UNAVAILABLE; MUTANTS 3/3 | the same; FAIL is `G-MINER-UNCHANGED`; BASE `ffdec6d` gives the same lines |
| tests/test_step1_search_record_stage1.py (script) | SENTINEL FAIL, as BASE | SENTINEL FAIL, 5 PASS / 41 FAIL lines; BASE `ffdec6d` the same after path normalising |
| tests/test_d4_attack_s552b.py (added) | — (s552b: part of 25 passed, 2 xfailed) | 16 passed in 36.06s |
| tests/test_d4_attack_s552b_q7.py (added) | — | 11 passed in 0.16s |

s552b's two files together: before the changes `9 passed, 2 xfailed` and `16 passed` (= s552b's 25 passed, 2 xfailed);
after, 27 passed. Every other count equals READY_s550a's. `git diff --check` on the package: clean.

## Stated limits (by name; none built here)

- **Partition limit** (owner 1:40 PM item 11): in a parallel run (`n_parallel > 1`), the shared study and the history
  backfill come before the take, so the lock does not guard them. `n_parallel > 1` is its own later job.
- **Check-then-write window**: a loss between a check and its write lets that one write cluster land. GAP-3 narrows
  it at the settings pair. The window that remains there runs from `:1288` to the first `mkdir` at `:1290`.
- L1-L5, Limit U (row B169), forkserver not exercised in Beta's sandbox, relative root resolved again after a
  `chdir`: as READY_s550a states them. Named-study preflight before the take: READY_s550a "Stopped on" 1.
- **No Beta round 6:** "No round 6. The package lands after the Claude attack and its proof; Beta reads it after
  commit." (owner 2026-12-22 1:40 PM item 9; 3:24 PM item 1: "No Beta round, as ruled 1:40 PM.")
- Still to happen before landing: the check of these five changes by a Claude agent that wrote none of them
  (3:24 PM item 1), then the targeted proof (`PROOF_LIST_D4.md`).

## What the owner lands by hand

- `package_d4_land.diff` (32 paths, `landing_paths.txt`: 29 of s550a plus the three added test files).
- `docs/TODO_CONSOLIDATED.md`: the lead replaces row B166 with the text in `todo_row_b166.txt` and adds its
  "Brought current" line. The proof runner refuses a tree without that row edit.
- This folder.

## Deliverables (this folder)

`package_d4_land.diff` (BASE → final tree, every d4 path, no to-do file; applies on BASE, and the result equals the
worktree byte for byte on all 32 paths, `vchk/`); `last_changes_only.diff` (BASE + `package_s550a.diff` → final
tree: 10 paths; applies there, equal on all 32 paths, `vchk2/`); this file; `todo_row_b166.txt`; `PROOF_LIST_D4.md`
(112 lines) and `run_d4_proof.sh` (usage `NEW_ROOT OUT BASE_SHA`; `bash -n` clean; not run); `landing_paths.txt`;
`SHA256SUMS` (does not list itself).

## For the owner

1. **The s418a sweep case** (Stopped on 1): accept the updated expectation, or ask for it back with GAP-3 stated
   as a limit instead. Recommendation: accept. It is the same behaviour s552b described, seen by one more test.
2. **Proof size.** The rule gives 112 lines. 96 of them are in group A, because the three Step 1 files are named by
   many tests. The runner defaults to half the cores at once. On VM101 the memory rule of 12-21 3:37 PM may call for
   `PAR=2`.
3. **`_D4_THIS_COMMIT`**: unchanged, READY_s550a "Stopped on" 2. The lead replaces it with d4's sha in the next commit.

## Stopped on

1. **A sixth test-file change.** GAP-3 also changes the expectation of
   `tests/attack_s418a/test_s418a_p1_runs.py::test_p1_a_loss_after_a_post_publication_check_lets_one_write_land_then_stops[published-trial settings file]`.
   s552b names only its own measurement test. The file is a file of s550a's package. A loss right after the first
   (WOIF) check now stops at the second check of the same name, and no pair file lands. Changed: the case's stop line
   and allowed files (`:75-82`), and the pair assertion now holds in every case (`:119-121`). There is no code
   change beyond GAP-3. I made the change because without it the package is red, and I report it here. No case now
   puts a loss right after the second check alone: the tracer selects a check by its name, and the two share one
   name. Nothing else stopped.
