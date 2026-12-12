# s206a: B94 fixes after Team Beta's round 1, 2026-12-10

Beta's two LIVE objections (Q4 and Q6/N1) are fixed, with fault tests.
One similar gap that was already on main is **not** fixed and needs the lead's decision (section 4).

Only Step 5's compare runner and one test file changed. Base `1d6e2f1`; this worktree is at `da96766`, which differs only in `docs/TODO_CONSOLIDATED.md`.
Nothing was committed, pushed or launched. No GPU, no rig, no relay. The staging folder was only read.
Nothing here measures pool hit rate.

## Prior record

**Searches run**
- `/bin/grep -n B94` in `docs/TODO_CONSOLIDATED.md` (row at `:298`) and in the main tree's `docs/exchange/DEFERRED.md` (Q8 at `:37`).
- `/bin/grep -lrE "restore_error|per-child rollback|failed child.s sidecar|compare_models_summary.*(incomplete|partial)|baseline_backup"` over the project file catalog, `TB_RULING_*` (covers the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, `BACKLOG.md`, `LEADS.md` and `docs/exchange/`: no hit in this worktree, which does not hold the R1 request and review.
- `/bin/grep -rnE` for `compare_models_summary_` in all `*.py` and `*.sh`: no production code searches for the per-run summaries. The health check reads only the `_latest` file, which is still written once, at the end.
- Read: Beta's review and the request, whole; `PACKAGE_s187a.md`, whole; `ATTACK_s180a.md:84-105`; `ATTACK2_s183a.md:60-129`; `RELAY_PROTOCOL.md:1-60`.

**Documents that decide the subject**
- `X-B94-COMPARE_R1_BETA_REVIEW.md`, Q4, Q6, Q8 and Finding 1.
- Row B94, with `OWNER_RULING_lead_recommends_20261207.txt:4` and `OWNER_RULING_open_questions_20261209.txt:13-15`.
- `OWNER_RULING_four_track_lanes_20261209.txt:100-102` (owner, 10:50).

| Item | Label |
|---|---|
| Fix A: failed child's sidecar stays while its checkpoint is undone | ALREADY RECORDED (Beta R1 Q4) |
| Fix B: a restore error loses the failure record | ALREADY RECORDED (N1; Beta R1 Q6) |
| "rc N, no output captured" is not enough | ALREADY RECORDED (owner 10:50) |
| The winner copy has the same kind of gap (section 4) | NEW in this thread's records |

Nothing here CHANGES A RULING.

**Not searched:** the hosts, ser8 archives, the private repository, project files outside the repository.

## 1. Table for the round 2 reply

Code lines are in `meta_prediction_optimizer_anti_overfit.py`; tests are in `tests/test_b94_pair_restore.py`.

| Beta position | What changed | Code | Test |
|---|---|---|---|
| Finding 1: the request missed the owner's 10:50 ruling | Nothing to build. The reply should say so: the child's last error lines are a separate change after this package lands | none | none |
| Q4 LIVE: archive and hash-check the failed child's sidecar, then clear it before any checkpoint is restored or removed | Done, in that order, with step2_apply on and off | `:478-491`, the clear is `:482` | the tests below |
| Q4: interruption just after the rollback | Old checkpoint is back, no sidecar, outcome recorded | same | `:198` (on, off) |
| Q4: ENOSPC during the rollback write | Partial checkpoint, no sidecar, outcome and error recorded | same | `:218` (on, off) |
| Q4, also covered | Error while removing a file; damaged archive copy (nothing canonical is touched); real SIGKILL in the write | same | `:234`, `:254`, `:320` |
| Q6/N1 LIVE: keep the child outcomes whatever happens to the restore | The summary is written when each child exits, before a failed child is undone, and before the final files are put back | `:171-189`, `:415-418`, `:478`, `:507`, `:550` | `:281`, `:298`, `:320`, `:345`, `:357`, `:422` |
| Q6: record the restoration error when possible | New field `restore_error`: the stage, the error, and the folder with the good copies | `:191-200`, used at `:479`, `:510`, `:553`, `:562` | `:218`, `:281`, `:345`, `:408` |
| Q6: N2, N3 | Not changed; Beta found neither in current operation | none | none |
| Q8 THEORETICAL (A3) | Not changed, stays open on B94. F5 does **not** exclude every non-finite family from winning | none | none |
| Q1, Q2, Q3, Q5, Q7: no objection | The code for Q2 and Q5 is untouched. Q1 and Q3: the undo block moved below the summary record, so the record is on disk first | `:445-492` | the suites in section 3 |

## 2. How it behaves now

- **In-between records are marked.** Until the last write, the summary has a field `incomplete` that says how far the run came. A finished run's summary has neither `incomplete` nor `restore_error`, so its fields are the same as in round 1.
- **A failed write cannot damage the record.** Each write goes to a `.tmp` file that then replaces the summary.
- **An in-between write that fails is only a warning.** The last write still raises, as before.
- **The restore error itself still ends Step 5 with an error**, as before.
- **After an interrupted rollback there is no sidecar, and the checkpoint can be partial.** Step 6 stops on a missing sidecar (`prediction_generator.py:465-467`). The good copies stay in the run's `_b94_pre_child` and `baseline_backup` folders. Nothing puts them back automatically.

Side effect: A4 from the first attack is closed. A failed last child no longer leaves its sidecar in place when the winner has none.

## 3. Tests

CPU only, one clone per suite. Children and workers in the B94 tests are stubs.

| Suite | Result | Log in `logs/` |
|---|---|---|
| `test_b94_compare_failure_paths.py` | 26 passed | `suite_b94_failure.log` |
| `test_b94_pair_restore.py` | 42 passed (18 before) | `suite_b94_pair.log` |
| `test_r19_score_carryover.py` | 17 passed | `suite_r19.log` |
| `test_step5_old_vmap_guard.py` | 33 passed | `suite_vmap.log` |
| `test_flag_model_binding.py` | 60 passed | `suite_flag.log` |
| `test_ch14_diag_land_defaults.py --part compare` | 36/36 gates, 2/2 mutants | `suite_ch14_compare.log` |
| `test_ch14_diag_land_defaults.py --part single` | 104/104 gates, 13/13 mutants | `suite_ch14_single.log` |

- The last two run the real Step 5 command line with real CPU fits. CatBoost fails there because there is no GPU, so the compare part also runs the failed-child block with a real child.
- Both needed one extra file under `data/` in their clone, as in s187a's and the lead's runs.
- `--part single` had not been run for this package before.

**New tests on the round 1 code:** 23 fail, 19 pass (`logs/new_tests_on_old_code.log`). The 18 existing tests are among the 19. The other is the new half-way test for a successful last child, which guards code that round 1 already had right.

**Mutants** (`mutate_s206a.py`, `logs/mutants_s206a.log`): **33 of 33 killed, control green.**
- Fix A: 5. Fix B: 18.
- The ten mutants of `mutate_s181a.py`, with their search text updated. The old script no longer matches the code.
- My first run left two survivors. Both were gaps in the tests, not in the code, and each got a test (`:396`, `:422`).

**The two earlier attack suites**, on the round 1 code and on this code:

| Suite | Round 1 | Now | Now passing |
|---|---|---|---|
| `test_s180a_attack.py` (28) | 7 fail | 6 fail | A4 |
| `test_s183a_attack2.py` (42) | 7 fail | 6 fail | N1 |

Nothing that passed before fails now. The N1 case `directory_left` is still red because the run stops at the first child, while the test looks for the fourth child's record. The first child's outcome is now kept.

**Which gates changed, and why**
- `tests/test_b94_pair_restore.py`: 24 cases added. No existing test in it was edited, and the half-way test Beta named is unchanged (`:119`).
- No other test file changed. The other five hash the same as in the round 1 package.
- The existing half-way test no longer detects a missing sidecar clear in the final block, because fix A now clears that sidecar earlier. The new test at `:396` covers it.

## 4. Decision for the lead: the winner copy

**The copy of the winner's files can leave a valid sidecar beside a partial model.** This is at `:553-557`. The sidecar is copied second, before `.pth`, `.txt` and `.json`. If the disk fills while the model is written, the winner's sidecar is left beside a partial model file.

- I reproduced it with a stub on main, on the round 1 package and on this code; all three behave the same (`probe_winner_s206a.py` in this folder; arguments: the code file and a new work folder).
- Beta did not raise it, and the brief limits this round to fixes A and B, so I left it. With fix B, the child outcomes and the error are now recorded when it happens.
- Step 6 rejects the mismatch when the sidecar records the checkpoint's hash (Beta's reading, `prediction_generator.py:570-604`).

**My recommendation is to fix it in this round:** clear the sidecar first and copy it last, as the refusal path already does. It is a few lines and one test. Otherwise, tell Beta about it in the round 2 reply.

## 5. Left open

- Q8/A3, and N2, N3.
- The last lines of each child's error output (owner 10:50), after this package lands.
- Step 5's exit code 3.
- A5, A6, A7, A9, A10, and P1, P2 from the two attacks.
- An attack by an agent that did not write this fix, required before the next Beta round (`CLAUDE.md`).
- Other suites that run the compare: `test_ch14_diag_wave1.py`, `test_ch14_diag_wave2.py`, `test_benching_switch.py`, `test_r16_holdout_window.py`. I did not run them, nor `test_s115_step5_split_seed.py` or `mutate_s187a.py`. They belong in the full proof.

## 6. Files

- `package_s206a.diff`: the full package against `1d6e2f1`, new files included. It leaves out itself and the hash list.
- `SHA256SUMS_s206a`: the hash of every package file and of the diff.
- Logs are in `logs/` of this worktree. They are git-ignored.
