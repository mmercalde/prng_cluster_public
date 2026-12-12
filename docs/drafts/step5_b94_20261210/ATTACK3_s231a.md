# s231a: third attack on the B94 package (round 2), 2026-12-10

I found no break in the three round 2 fixes. I stopped the compare runner at every one of its file operations in 44 scenarios, 59,944 cases. No write error, interruption or kill left a valid sidecar beside a model it does not describe. The same harness on the round 1 code finds 1,124 such cases.

Two things should go into the round 2 reply before it is sent:
1. **The package's tests have gaps.** 7 of my 23 mutants pass them. Two of those undo the Q4 fix for the last child, or for a child killed by a signal. The code is right there. My test file catches all seven.
2. **One statement in `READY_s206a.md` is wrong.** A reader of the per-run summaries does exist: `training_health_check.py --regrade`. It counts a stopped run as a compare run.

CPU only, stub children except where stated. I changed nothing in the code under attack; nothing was committed, pushed or launched. Nothing here measures pool hit rate.

## Prior record

**Searches run**
- `/bin/grep -rlE "fault injection|n-th file operation|stopped run|--regrade|compare_models_summary.*incomplete"` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (covers the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md` and `docs/exchange/`. Eight files match. I opened only the `--regrade` hit (row B23, `TODO_CONSOLIDATED.md:232`); the other seven were not read.
- `/bin/grep -n B94` in `TODO_CONSOLIDATED.md` (row `:304`) and `docs/exchange/DEFERRED.md` (Q8, `:37`).
- `/bin/grep -rnE "compare_models_summary|compare_summary|restore_error"` over all `*.py`, `*.sh`, `*.json`.

**Read**
- Whole: Beta's review R1, `READY_s214a.md`, `READY_s206a.md`.
- In part: `ATTACK_s180a.md`, `ATTACK2_s183a.md`, the round 1 request (its first lines only).

| Item | Label |
|---|---|
| Q4, Q6/N1 and the winner copy, as attacked here | ALREADY RECORDED (Beta R1; `READY_s206a.md` section 4) |
| Test gaps (section 6) | NEW |
| `--regrade` counts a stopped run (section 2) | NEW |
| A failed file-existence check can delete the baseline model (section 1) | NEW |
| The short time in which a failed child's own pair is still in place (section 1) | NEW as a count; on round 1 too |
| Q8/A3, N2, N3, the child's last error lines, exit code 3 | ALREADY RECORDED |

Nothing here CHANGES A RULING.

**Not searched:** the hosts, ser8 archives, the private repository, project files outside the repository.

## 0. The package applies cleanly

- On current main (`513224a`) and on `1d6e2f1`: `git apply --check` is clean on both. Main changed only documents in between.
- All 21 hashes in `SHA256SUMS_s214a` match, in the builder's worktree and in mine after applying.

## 1. Q4: the per-child rollback

`attack3_fault_harness_s231a.py` runs the real compare runner, counts every file operation it makes (look-up, open, read, write, delete, replace, folder, time stamp, permission), and fails the n-th, for every n. Four faults: an error once; an error after which the disk stays full; an interruption; a kill where no handler runs. Writes are also cut off half way.

**Scenarios:** the failed child is first, third or last. It wrote a pair, no sidecar, a cut-off sidecar, a cut-off model, or deleted the model files. Also: all fail, two fail, all succeed with each winner. Each with step2_apply on and off.

| On disk after the fault | Round 1 code (55,717 cases) | This package (59,944 cases) |
|---|---|---|
| Valid sidecar beside a wrong, partial or missing model, after a write error, interruption or kill | **1,124** | **0** |
| The same, after a failed existence check (below) | 94 | 38 |

- **Beta's two cases** are among these, at every child position: an interruption just after the rollback, and a full disk during the rollback write. Round 1 breaks; the package leaves no sidecar.
- **A really full disk** (a small private file system filled up, not an injected error) gives the same result for the rollback and the winner copy: no sidecar, outcomes recorded (`test_really_full_disk`).
- **Rerun after a stop:** the next run takes the half-written model as its baseline. There is still no valid sidecar, and the good copy stays in the first run's folder (`test_rerun_after_a_stopped_rollback`).

**The 38 cases: THEORETICAL, older than round 2.** `os.path.exists` answers "no" when the look-up itself fails with an I/O error.
- If that happens once on the baseline model (`:297`, `:410`) or on its backup (`:514`), the runner deletes the model as "not there before" and then puts the sidecar back.
- When it happens at `:297`, the baseline model was never backed up in this run.
- Round 1 has the same 38 cases. Main does not have this restore code. I know of no real occurrence.

**Open, not a wrong pair.** Between the child's exit and the clear (`:418-482`), a stop leaves the failed child's own sidecar beside its own model. The two match, so by reading Step 6's hash check would accept them. Step 5 has ended with an error by then.
- Round 1 has this too (1,588 cases; 2,144 here, because the records are written in this window).
- An error while archiving (`:443`) is also not named in the summary, because only the put-back steps are covered by `restore_error`. The child's exit code and failure cause are on disk.

## 2. Q6: the failure record

| Check, after every fault | Result |
|---|---|
| Summary readable | always (round 1: 308 unreadable) |
| Every exited child's return code on disk, and each failed child's cause | always, with one exception: a fault inside the first write after a child exits loses that child's outcome only. The earlier ones stay |
| Stopped run marked `incomplete`; finished run not | always |
| `restore_error` names the error | in every put-back step where a single error occurred. If the disk stays full it cannot be written and is printed instead |
| `restored_baseline_sha256` equals what is on disk | always |

**Is the early record ever taken for a finished one?**
- **Step 6, WATCHER, the health check during a run, the console:** no. None reads the per-run file. The health check reads only `compare_models_summary_latest.json`, which a stopped run does not write (`test_stopped_run_leaves_the_winner_pointer_alone`).
- **`training_health_check.py --regrade`: yes** (`:1849-1856`). This offline, read-only report reads every summary in a folder and ignores `incomplete`. A stopped run is counted as a compare run. If it stopped in the winner copy, its named winner can be matched to later reports (`:1889-1897`).
  - It affects report columns only, no run decision. On round 1 a stopped run left no record, so this is new.
  - `READY_s206a.md` says "no production code searches for the per-run summaries". Correct that, or skip records that carry `incomplete` (one line in `training_health_check.py`, outside this package).

## 3. The winner copy

The harness finds no wrong pair here either, for all four winners, with the switch on and off.

**Is it right not to refuse when the last child's sidecar differs from its archived copy? Yes.** I built the cases where it matters:

| Case | Without refusing (package) | With refusing |
|---|---|---|
| Another process wrote its own pair after the archive step | The winner's pair is right. The other process's sidecar bytes are lost | The run stops; by reading, the other process's pair stays in place |
| The same, and the winner has no sidecar | No sidecar. Round 1 left a wrong pair | The run stops |
| The winner is the last child and its archived sidecar was damaged after it was scored | The good canonical copy is deleted and the damaged one put in place | The good pair would survive |

- The third case is the only one where refusing is better. It needs a file damaged within one run, which is the N2 family. Round 1 gives the same result, so the fix adds no loss.
- If the damage is a cut-off file, it cannot be parsed. If one character of the recorded hash changed, Step 6 rejects the pair by hash (by reading, `prediction_generator.py:600-605`).

## 4. Runs without a fault

**Compare on, no failed family:** 15 cases of my own, every file, exit code, child command line and printed line compared with round 1 (`logs/s231a_normal_runs.log`).
- **13 are byte-identical**, including ties, a NaN score, no sidecars, level full with the pointer, and a family in skip state.
- **2 differ, both for the better:** the last child's sidecar is a link (round 1 wrote the winner's sidecar into the link's target), or is read-only (round 1 and main stop with a permission error). So "ends with the same files as before" in `READY_s214a.md` has these two exceptions. I know of no family that does either.

**Compare on, with a failed family:** 5 of 6 cases are identical to round 1. The sixth is A4: the failed last child's sidecar is now gone, as the builder reported.

**Compare off, real fits, package against main:**
- Between round 1 and round 2, only the compare runner and its two new helpers changed. The compare-off code is identical to round 1.
- lightgbm, xgboost, catboost: the same files and contents. The only differences are the code file's own hash and fields that also vary between two runs of main (times, run ids; for catboost also its own log and model files).
- neural_net: unseeded fits differ even between two runs of main. With the same seed line added for both codes, main and the package give identical weights and r2, two runs each.

The real-fit compare gates in `test_ch14_diag_land_defaults.py` were not run here; the brief leaves them to the landing proof.

## 5. What Beta may ask next

**None of N2, N3 or Q8/A3 is easier to reach through the new code.** My tests for all three give the same result on round 1 and on the package.

| Stays open | State |
|---|---|
| Q8/A3 | A family marked "cannot win" still wins if it is the only one that succeeded and its score is NaN. Lines unchanged |
| N2 | A copy that silently writes wrong bytes is not noticed, in all three put-back steps |
| N3 | A failed child that leaves its model as a link: the rollback writes into the link's target. For the sidecar the winner copy now handles a link correctly |
| The child's last error lines | Owner ruling 10:50: a separate small change after the package lands |
| Step 5 exit code 3 | Not in this package |

Beta may also raise the `os.path.exists` case and the failed child's own pair (section 1).

## 6. Tests and mutants

| Suite (fresh clone, current main + package) | Result |
|---|---|
| `test_b94_compare_failure_paths.py` | 26 passed |
| `test_b94_pair_restore.py` | 67 passed |
| `test_r19_score_carryover.py` | 17 passed |
| `test_step5_old_vmap_guard.py` | 33 passed |
| `test_flag_model_binding.py` | 60 passed |
| `test_ch14_diag_land_defaults.py` | **not run**, by the brief |

**My own mutants** (`mutate_s231a.py`, 23, none from the builders' lists) against the two B94 suites: **16 killed, 7 survived**, control green.

| Survivor | What the package's tests miss | My test that catches it |
|---|---|---|
| Q4-1 sidecar cleared after the first model file | a failed catboost child: its model is the first file put back | `test_gap_enospc_in_every_childs_rollback` |
| Q4-2 sidecar kept when the child was killed by a signal | only positive exit codes are tested at the fault point | same |
| **Q4-3 the last child's sidecar not cleared** | the rollback fault is never placed on the last child | same |
| Q6-4 summary copied over the old one, not replaced | a kill during the summary write itself | `test_gap_killed_while_the_record_is_replaced` |
| WC-2 a dangling sidecar link stays | link case | `test_gap_dangling_sidecar_link_of_the_last_child` |
| WC-4 cleared only if the winner has a sidecar | late writer, winner without a sidecar | `test_winner_copy_over_another_process_leaves_no_wrong_pair` |
| WC-5 the winner's `.pt` file not put back | a family with two model files | `test_gap_winner_with_two_model_files` |

**Recommendation:** add these tests to `tests/test_b94_pair_restore.py` before sending. They pass on the package as it is, so no code changes.

**My attack suite** (`test_s231a_attack3.py`, 31 cases) on the package: 23 passed, 8 red. The reds are the `--regrade` case, the two losses in section 3, and the five open cases of Q8/A3, N2 and N3. On round 1: 27 red.

## 7. Files

- In this folder: `attack3_fault_harness_s231a.py`, `attack3_normal_runs_s231a.py`, `attack3_compare_off_s231a.py`, `attack3_nn_seeded_s231a.py`, `mutate_s231a.py`, `test_s231a_attack3.py`, `SHA256SUMS_s231a`.
- Logs: `logs/s231a_*` in this worktree (git-ignored). Scratch clones under `/tmp/s231a` are deleted.

Ready for Beta round 2, because no fault I could inject breaks the three fixes, provided the reply corrects the `--regrade` statement and the seven missing test cases are added or disclosed.
