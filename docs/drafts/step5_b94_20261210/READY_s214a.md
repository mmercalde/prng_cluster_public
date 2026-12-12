# s214a: B94 round 2, the winner copy, 2026-12-10

A write error or an interruption while Step 5 copies the winner's files back no longer leaves a valid sidecar beside a partial model.
This adds one fix to s206a's package, which fixed Team Beta's two LIVE objections. Everything else from s206a is unchanged.

The change is six lines in `meta_prediction_optimizer_anti_overfit.py` and new tests in one test file.
Base for the diff is `1d6e2f1`; this worktree is at `3f1d274`, which differs from it only in documents.
Nothing was committed, pushed or launched. No GPU, no rig, no relay.
Nothing here measures pool hit rate.

## Prior record

**Searches run**
- `/bin/grep -rlE "winner copy|winner.s (files|sidecar)|Restored winner"` over `PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (covers the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md` and `docs/exchange/`. One hit: `CHAPTER_6_AUDIT.md:138`, which describes the copy and records no fault.
- `/bin/grep -n B94 docs/TODO_CONSOLIDATED.md` (row at `:302`).
- Read: `READY_s206a.md`, whole; Beta's review, positions table, Q1-Q5 and the test list; `ATTACK_s180a.md`, the lines on sidecars.

**Documents that decide the subject**
- The lead's brief s214a: fix the winner copy in this round.
- `READY_s206a.md` section 4, where the gap was found and reproduced.
- `X-B94-COMPARE_R1_BETA_REVIEW.md`, Q4: the same kind of fault in the per-child rollback.

| Item | Label |
|---|---|
| A valid sidecar can be left beside a partial model in the winner copy | ALREADY RECORDED (`READY_s206a.md` section 4) |
| The hash refusal used for Q4 would stop runs here that complete today (section 2) | NEW |

Nothing here CHANGES A RULING.

**Not searched:** the hosts, ser8 archives, the private repository, project files outside the repository.

## 1. Table for the round 2 reply

Code lines are in `meta_prediction_optimizer_anti_overfit.py`; tests are in `tests/test_b94_pair_restore.py`.

| Beta position | What changed | Code | Test |
|---|---|---|---|
| Finding 1: the request missed the owner's 10:50 ruling | Nothing to build. The reply should say so: the child's last error lines are a separate change after this package lands | none | none |
| Q4 LIVE: archive and hash-check the failed child's sidecar, then clear it before any checkpoint is restored or removed | Done by s206a, in that order, with step2_apply on and off | `:478-491`, the clear is `:482` | the tests below |
| Q4: interruption just after the rollback | Old checkpoint is back, no sidecar, outcome recorded | same | `:198` (on, off) |
| Q4: ENOSPC during the rollback write | Partial checkpoint, no sidecar, outcome and error recorded | same | `:218` (on, off) |
| Q4, also covered | Error while removing a file; damaged archive copy (nothing canonical is touched); real SIGKILL in the write | same | `:234`, `:254`, `:320` |
| Q6/N1 LIVE: keep the child outcomes whatever happens to the restore | The summary is written when each child exits, before a failed child is undone, and before the final files are put back | `:171-189`, `:415-418`, `:478`, `:507`, `:550` | `:281`, `:298`, `:320`, `:345`, `:357`, `:422` |
| Q6: record the restoration error when possible | New field `restore_error`: the stage, the error, and the folder with the good copies | `:191-200`, used at `:479`, `:510`, `:553`, `:567` | `:218`, `:281`, `:345`, `:408` |
| Q6: N2, N3 | Not changed; Beta found neither in current operation | none | none |
| Q8 THEORETICAL (A3) | Not changed, stays open on B94. F5 does **not** exclude every non-finite family from winning | none | none |
| Q1, Q2, Q3, Q5, Q7: no objection | The code for Q2 and Q5 is untouched. Q1 and Q3: the undo block moved below the summary record, so the record is on disk first | `:445-492` | the suites in section 3 |
| **Found by Alpha, not asked by Beta:** the winner copy could leave a valid sidecar beside a partial model | The last child's sidecar is removed first, the model files are copied next, the winner's sidecar comes last | `:553-562`, the clear is `:557-558` | ENOSPC `:493`, interruption `:504`, SIGKILL `:518`, the rest `:536`, `:550`, `:566`, `:585` |

## 2. How the winner copy behaves now

- **If it stops while a model file is written,** there is no sidecar. Step 6 then stops on the missing sidecar (`prediction_generator.py:465-467`).
- **If the last write, the sidecar itself, is cut off,** the model files are whole and the cut-off sidecar cannot be parsed.
- **The error is recorded** in `restore_error`, through s206a's existing code, with the winner's archive folder named. After a SIGKILL there is no `restore_error`, but the record written just before the copy is on disk and marked `incomplete`.
- **Nothing puts the good copies back automatically,** as in the two other restores.
- **A run that completes ends with the same files as before.**

**One difference from the Q4 fix.** The Q4 clear refuses to remove a sidecar that does not match its archived copy. I first used the same check here. It stopped a run that completes today, and the first attack's test `test_u1_sidecar_changed_after_archive` caught it. The old copy always overwrote that sidecar without a check, so the new clear does not refuse either. If Beta or the lead prefers the refusal, it is a one-line change, and that attack test and `:550` would need to change.

## 3. Tests

CPU only, one clone per suite. Children and workers in the B94 tests are stubs.

| Suite | Result | Log in `logs/` |
|---|---|---|
| `test_b94_compare_failure_paths.py` | 26 passed | `suite_b94_failure.log` |
| `test_b94_pair_restore.py` | 67 passed (42 before) | `suite_b94_pair.log` |
| `test_r19_score_carryover.py` | 17 passed | `suite_r19.log` |
| `test_step5_old_vmap_guard.py` | 33 passed | `suite_vmap.log` |
| `test_flag_model_binding.py` | 60 passed | `suite_flag.log` |
| `test_ch14_diag_land_defaults.py --part compare` | 36/36 gates, 2/2 mutants | `suite_ch14_compare.log` |
| `test_ch14_diag_land_defaults.py --part single` | 104/104 gates, 13/13 mutants | `suite_ch14_single.log` |

The last two run the real Step 5 command line with real CPU fits. Both needed one extra file under `data/` in their clone, as in s206a's runs.

**New tests on s206a's code:** 17 fail, 50 pass (`new_tests_on_s206a_code.log`).
- Red there: ENOSPC (8 cases: four winners, switch on and off), interruption (4), SIGKILL (4), and an error while clearing the sidecar (1).
- Green on both: the 42 existing cases, the 6 cases of a copy that completes, the cut-off sidecar, and the archived-copy mismatch. These guard what must not change.

**Mutants:** control green in both runs.
- `mutate_s214a.py`, for this fix: **13 of 13 killed** (`mutants_s214a.log`).
- `mutate_s206a.py`, unmodified, on this code: **33 of 33 killed** (`mutants_s206a_on_s214a.log`).

**s206a's own probe** (`probe_winner.log`): on s206a's code the sidecar names lightgbm and does not match the model file; on this code there is no sidecar.

**The two earlier attack suites** give the same red tests as on s206a's code: `test_s180a_attack.py` 6 of 28, `test_s183a_attack2.py` 6 of 42.

**Which gates changed:** 25 cases were added to `tests/test_b94_pair_restore.py` and no existing test was edited. The other five test files are byte-identical to s206a's.

## 4. Left open

Not in this round, by the brief:
- Q8/A3, N2 and N3.
- The last lines of each child's error output (owner 10:50), after this package lands.
- Step 5's exit code 3.

Also open:
- A5, A6, A7, A9, A10, and P1, P2 from the two attacks.
- An attack by an agent that did not write these fixes, required before the next Beta round (`CLAUDE.md`).
- Suites I did not run, which belong in the full proof: `test_ch14_diag_wave1.py`, `test_ch14_diag_wave2.py`, `test_benching_switch.py`, `test_r16_holdout_window.py`, `test_s115_step5_split_seed.py`, and `mutate_s187a.py`.

## 5. Files

- `package_s214a.diff`: the full package against `1d6e2f1`, new files included. It leaves out itself, the hash lists and `package_s206a.diff`, which it replaces.
- `SHA256SUMS_s214a`: the hash of every package file and of the diff.
- Logs are in `logs/` of this worktree. They are git-ignored.
