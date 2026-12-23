# READY: B179, no final grade before the target draw exists

Task s584a, 2026-12-22. Team Alpha build agent (Claude), on the Kamrui, CPU only. No commit, push, pipeline run, GPU, rig or ssh.
**State: built. One point is stopped on (section 6): one existing test turned red because of this change and needs a decision.**

Base: 9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f

Proof and scratch folder: `/home/michael/s584a_scratch` (one folder; clones `new`, `base`, `main_2eb65de`; `logs/` holds every output named here). Nothing else was left on the machine.

## Prior record

Lead's search: `~/b179_build_inputs/PRIOR_RECORD_B179.md` (all lead checksums OK). Its labels stand. Nothing here changes a ruling.

Searches I added, at BASE_SHA:
- `grep -rlE "B179|before the target (row )?exists|graded before staging"` over the catalog, `docs/TB_RULING*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, TODO, BACKLOG, LEADS and `docs/exchange`.
- `B179` in `docs`, `tests`, `scripts`.
- The state names in every `.py` file outside `docs`.
- `git diff 7e99095 HEAD --stat -- pool_contract.py tests/`: empty. Neither changed between the brief's base and BASE_SHA.

| Item | Label |
|---|---|
| The defect; row at `docs/TODO_CONSOLIDATED.md:443` now (the brief says `:441`) | ALREADY RECORDED |
| Option (a), every state with a target; no switch | ALREADY RECORDED (owner 2026-12-19 11:08 PM; 2026-12-22 6:58 PM) |
| The loop refuses an abstention that was graded early | ALREADY RECORDED (lead, by reading). Now shown by a run: P09 is red on BASE |
| A bad target takes other paths today (Codex stop 3) | ALREADY RECORDED. The brief decides it, see section 1 |
| A mutant of `test_grading_code_gates.py` no longer dies | NEW, section 6 |

Not searched: VM101, SER8, the private repository, project files outside the repository.

## 1. What changed

`pool_contract.py` (26 lines added, 3 removed; most of it text):

| Lines | Change |
|---|---|
| 20-22 | Module docstring, state list: `PENDING` covers every record with a valid target |
| 137-139 | Comment above `FINAL_STATES`. The tuple itself is unchanged |
| 1316-1328 | New helper `_hold_until_target(g, record, gidx, identity)`, conditions as in brief section 3 |
| 1357-1360 | `grade_record` calls it on the result of `_grade_one` |
| 1528 | `grade_ledger` calls it once per ledger line, after the B133 conversion, before `ledger_line`, `line_sha256` and `first_for_key` are set |

There is no switch. Target-level grades, K3, Chapter 13 and the loop are not touched.

`tests/test_b179_no_final_before_target.py` (new, 451 lines): P01 to P12 and six mutants.

**Codex stop 3 (a bad target).** I made no choice here. The helper holds only a valid target, so a bad target keeps the grade it has today: `ERROR_MALFORMED`; `ERROR_SEAL_DAMAGED` for a receipted first record; `SUPERSEDED` for a second line. P11 checks all three.

## 2. New tests, BASE and NEW

Command: `python3 -u tests/test_b179_no_final_before_target.py`, venv `~/venvs/torch`. Logs `b179_base.log`, `b179_new.log`.
BASE: `GATES 4/12 PASS`. NEW: `GATES 12/12 PASS`. As pytest in NEW: `12 passed`.

| Id | BASE | What BASE did | NEW |
|---|---|---|---|
| P01 | red | early grade `ABSTAINED` | green, release exit 0, `not_counted` |
| P02 | red | early grade `ERROR_VALUE` | green, release exit 0, `not_counted` |
| P03 | red | early line final | green |
| P04 | red | line 2 `SUPERSEDED` early | green |
| P05 | green | control: seal damaged stays | green |
| P06 | green | control: target present, 12 states, live and replay | green |
| P07 | red | no held lines | green |
| P08 | red | early lines counted `ABSTAINED`, `SUPERSEDED` | green |
| P09 | red | `check_grade` stops: `grade_not_counted` | green |
| P10 | green | stated limit, exit 3 | green |
| P11 | green | control: no valid target | green |
| P12 | red | replay abstention final early | green |

P01 on BASE stops at its first assertion, the early grade. It does not reach the release there. P10 shows the exit 3 that an early final line causes.
P09 uses Chapter 13's real sealed block and result builder and the loop's real `check_grade`. The cycle context is built by hand; it is not a whole loop run.

## 3. Mutants

Command: the same file with `--mutants`. `MUTANTS 6/6 KILLED`, each at an assertion with its own tag (`b179_mutants.log`).

| Mutant | Killed by |
|---|---|
| MP1 hold only `ABSTAINED` | P02 |
| MP2 hold in `grade_ledger` only | P12 |
| MP3 hold in `grade_record` only | P01 |
| MP4 hold when the target exists | P06 |
| MP5 hold `ERROR_SEAL_DAMAGED` | P05 |
| MP6 `first_for_key` true on a held `SUPERSEDED` | P04 |

## 4. Section 5 suites

NEW is a clean clone at BASE_SHA with `package_b179.diff` applied by `git apply`; both files compared byte for byte with this worktree. BASE is a clean clone.

| Suite | NEW | Verdict |
|---|---|---|
| `tests/test_grading_code_gates.py` | all gates pass; 1 mutant survives | **NEW-ONLY RED**, section 6. BASE: all pass, all killed |
| `tests/test_grading_link.py` | 61 passed, 1 failed (G61) | RED-SAME-AS-BASE |
| `tests/test_stage_release_k3.py` | gates 13/13; control KX0 crashes | RED-SAME-AS-BASE. KX0 loads an old `pool_contract` with no `key_grade_lines` |
| `tests/test_c13_audit_result_g.py` | 9 passed, 1 failed (GA2) | RED-SAME-AS-BASE. GA2 needs `G_BASE_ROOT`; given a clone of `2eb65de` it passes in NEW and BASE |
| `tests/test_registry_ll_register.py` | 8 of 9 (`test_ll_argv_behaviour`) | RED-SAME-AS-BASE, known |
| `tests/test_step23_auto_proof.py` | 13 failed, 8 passed | RED-SAME-AS-BASE, same 13 names, host name |
| `tests/test_loop_wiring.py` | C01-C04 and W05 pass; W01-W04, W06 stop | **INCOMPLETE**, same in BASE |
| `tests/test_loop_entry_replay.py` | 0 of 12: ten stop in setup, E09 and E28 `NOT_BUILT` | **INCOMPLETE**, same in BASE |
| `scripts/todo_landing_check.py` | exit 1 | Expected: C1, the to-do file is not updated. The lead edits row B179 at landing |
| `tests/attack_s439a/test_attack_s439a.py` | 172 passed, 6 skipped | PASS |
| `tests/attack_s445a/test_attack_s445a.py` | 238 passed, 2 xfailed | PASS |
| `tests/attack_s450a/test_attack_s450a.py` | 46 passed, 4 xfailed | PASS |
| `tests/test_attack_s474a.py` | 13/13 | PASS |
| `tests/test_b183_ledger_header.py` | 18 passed | PASS |
| `tests/test_b183_reader_survey.py` | 11 passed, 3 xfailed | PASS |
| `tests/test_b189_attack_s529a.py` | 57 passed, 2 xfailed | PASS |
| `tests/test_k4_outcome_known_backfill.py` | 75 passed | PASS |
| `tests/test_lost_receipt_b193.py` | 14/14 | PASS |
| `tests/test_outcome_known_k125.py` | 11 passed | PASS |
| `tests/test_proof_select.py` | 287 passed | PASS |
| `tests/test_seal_damaged_b133.py` | 56/56 | PASS |
| `tests/test_u1_attack_s483a.py` | 29 passed | PASS |
| `tests/test_u1_attack_s489a.py` | 71 passed | PASS |
| `tests/test_u2_walk.py` | 17/17 test functions | PASS |
| `tests/test_walk_forward_gate_core.py` | 27/27 test functions | PASS |
| `tests/test_walk_forward_gate_loop_hook.py` | 12/12 test functions | PASS |
| `tests/test_watcher_loop_lane_a.py` | 30/30 gates | PASS |
| `tests/test_why_report_flags.py` | 32 passed | PASS |
| `tests/test_switch_check.py` | 15/15 | PASS |
| `tests/test_registry_repair.py` | 5/5 | PASS |
| `tests/test_b39_s149_no_alias_write.py` | 4 passed | PASS |
| `tests/test_b106_finalizer_alias_guard.py` | 20 passed | PASS |
| `tests/test_b107_trial_end_flush.py` | 26 passed | PASS |
| `tests/test_watcher_dispatch_nollm_notify.py` | 35 passed | PASS |
| `tests/test_watcher_retries_zero_r18.py` | 32 passed | PASS |
| `tests/test_benching_switch.py` | 30 passed | PASS |
| `tests/test_r19_score_carryover.py` | 17 passed | PASS |

**What stopped the INCOMPLETE suites:** `make_loop_workspace` refuses with `OFFLINE_CHECK_FAILED: node 'localhost' declares worker_hostname 'zeus-ubuntu-vm' but this machine reports 'kamrui'`. The gates stop at their `[SETUP]` check, before their own assertions. **The lead needs to run both files on VM101.** No suite stopped on a missing dataset file.

**How they ran.**
- Four long files were split by gate or test function into 3 or 4 processes of the same file: `u2_walk`, the two `walk_forward_gate` files, `loop_wiring` (and `watcher_loop_lane_a`, five in all). `test_loop_entry_replay.py` is timing-sensitive, so it ran whole.
- Two departures from "one test file at a time": BASE `loop_wiring` ran beside the extra mutant run below, and two of my runners may have overlapped on `watcher_loop_lane_a` (30/30 both times).
- Memory peak for the whole job was 2.8 GiB of 4, file cache included. Nothing was killed.
- `test_switch_check.py` makes a git commit in its own throwaway repository, inside my scratch folder (owner ruling 2026-11-25 19:26, quoted in that file). No commit was made in any TFM tree.

**Extra check, not in the brief:** the other suites' own mutants, in NEW, to see if the hold hides any more of them.
@@MUT@@

## 5. Stated limits

1. An early final line already in a grade file is not repaired. Its release still waits (P10).
2. A line made final on a third version that holds the target still makes K3 wait (brief section 6, `test_attack_s474a.py` A07).
3. An early abstention is now `PENDING`, so it is treated like any other pending seal. If its ledger line is damaged before the target exists, it becomes `ERROR_SEAL_DAMAGED` with a notice. By reading, not run.
4. Each new version without the target adds one `PENDING` line per held record, as for any pending pool today.
5. The two loop suites are not proved on this machine.
6. Nothing here measures hit rate. No count in a hit rate changes.

## 6. Stopped on

**`tests/test_grading_code_gates.py`, gate U1, mutant "pending graded as miss" (list at `:648` area, `("pending graded as miss", ...)`).**
- Old value: `KILLED`, exit 0. New value: `SURVIVED`, exit 1. All its ordinary gates pass in both trees.
- Why: the mutant makes `_grade_one` return `GRADED_MISS` for a target that is not there. `GRADED_MISS` is a final state, so the new hold turns it back into `PENDING`, and U1 sees the right answer. The mutated line is no longer the only guard.
- U1 itself still works. With the same mutant and a hold that lets `GRADED_*` through, U1 fails on "pending" (`u1_double.py` in the scratch folder).
- I did not edit the test (brief section 4).

Decision needed, one of:
- (i) **Recommended:** change that one mutant in the test so it also weakens the hold. The test keeps its meaning, and production code stays as the brief fixed it.
- (ii) Leave `GRADED_HIT` and `GRADED_MISS` out of the hold. The old mutant dies again, but the code then differs from the brief ("in `FINAL_STATES`") and loses the second guard.
- (iii) Accept the red as known. Then every later proof carries it.
