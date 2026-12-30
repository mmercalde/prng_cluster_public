# READY s929a — the fix round on s922a's package (the approved full rerun after a regime day, practice only, with the sealed write-back)

Base: 9691f25ce190afaf4a60a8361cef4758ec5ded0d (`git rev-parse --short=7 HEAD` = `9691f25`, checked first). Main: not read (no network).
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s929a_inputs`: OK, exit 0, no output.
Proof and scratch folders: `/tmp/s929a_work/` (test trees `t_*`, private git index and objects `git/`, logs `logs/`), removed at the end of this job (see the last section). Nothing else.
Package: `docs/drafts/m1_regime_rerun_s929a/package_s929a.diff` on `9691f25`. It is s922a's package (`work_s922a.diff`), with `proposed_s927a.diff` on top and the corrections of this round. `git apply --check` is clean in a fresh `git archive HEAD` tree, and the applied files are byte-identical to the tree the tests ran in.
No commit, push, branch, stash, clone, `git remote` or `git config`. No network, no ssh, no real dataset, pointer, draw, ledger or key file, no GPU, no real step. No read or command was refused.

## Prior record

**Searches run** (read only, in this worktree on `9691f25`; scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`):
`grep -rlEi 'B236'`, `'sealed.write.back'`, `'wal_checkpoint|db-wal'`, `'regime_rerun|s922a|s927a'`, `'B213|B214'`; `grep -n` of rows B161, B203, B204, B213, B214, B236 and B241 in `docs/TODO_CONSOLIDATED.md`. The hits were read at those rows. Also read in full: the order `s922a_body.md`, the attack `ATTACK_s927a.md` (with its own Prior record), `proposed_s927a.diff` and the two attack test files.

**Documents found:** B236 (`docs/TODO_CONSOLIDATED.md:635`); B161 and its register, "before it is turned on: B203 and B204 … B213 and B214" (`:562`); B203 OPEN, "B161's sealed write-back waits on this row and on B204" (`:604`); B204 done (`:605`); B213 and B214 OPEN, "proposed: before `--sealed-write-back` is turned on (owner's call)" (`:615-616`); B241 (`:640`). WAL hazards are recorded only for the miner's ledger (`docs/exchange/from_beta/X-0001_R1_BETA_REVIEW.md:165`, `docs/exchange/to_beta/X-STEP1-CREDIT-WAL_…`). No document records s922a or s927a except the to-do list's own mention.

| Item | Label |
|---|---|
| BREAK-1, GAP-1, NIT-7, question 8 | ALREADY RECORDED (ATTACK_s927a), corrected here as proposed |
| GAP-2, the `-wal` folded in before the copy and in the copy | NEW way of correcting a recorded finding (ATTACK_s927a GAP-2) |
| GAP-3, the write-back only with the regime switch on | ALREADY RECORDED (ATTACK_s927a GAP-3; B161 register `:562`, B203 `:604`). The order settles it ("that line holds"), so the change keeps the ruling and does not change it |
| NIT-1, NIT-5 | ALREADY RECORDED (ATTACK_s927a), corrected here |
| GAP-4, NIT-2, NIT-3, NIT-4, NIT-6 | ALREADY RECORDED (ATTACK_s927a; GAP-4 for Step 1 also in map A4); stated as limits |
| B213 and B214 closed by this package | ALREADY RECORDED as decided (order point 6) |

**Not searched:** the ruling files under `logs/` (git-ignored), the host, SER8, the Kamrui, the private repository, project files outside the repository, any practice run of the owner's, the map `MAP_s892a.md` (not among my inputs).

## What TFM can do with this that it cannot do now

Today a regime day in a practice workspace ends in a request, and a yes to it answers `REGIME_DISPATCH_UNAVAILABLE`. With this package:

- **The approved full rerun runs.** Steps 1 to 5 run in a copy beside the workspace. The copy starts with no survivors and one new search opened for this approval (`opened_reason regime_shift`). The new window, Step 2 settings, database, rows and model then go live by item 26's own copies and renames, and Step 6 seals that draw with the new model.
- **A rerun that fails, is stopped or is killed before its seal leaves the old model.** The old files and the old checkpoint are put back and `[6]` seals with the old model, by the road a rejection takes.
- **The sealed grade is written back in practice** (`--sealed-write-back on`), but only in a cycle whose context has the regime switch on.

**What turns it on:** `loop_regime_search.mode` set to `replay` in the practice workspace's `watcher_policies.json` (it ships `off`). Each rerun also needs one yes from a person, given by the existing road `--approve-loop <cycle> --request-id <id>`. Everything here is for practice only. Outside practice, the refusal and the grade command are the same as on `9691f25`.

## The corrections of this round, one by one

| # | Correction | Where (lines in the applied tree) | Red before (package alone) → green after |
|---|---|---|---|
| 1 | **BREAK-1**: the recovery of a rerun that is put back records no retrain cooldown | `agents/watcher_loop.py:2414-2416` (`_reconcile_approval`, the RUNNING block: `undone` → `cooldown: "not_due (the rerun is put back)"`) | `test_undone_rerun_records_no_retrain[copying back]`, `[before the seal]` (s927a A6): red `'recorded_by_recovery'`, green |
| 1 | **GAP-1**: the COPIES line is written before the copies beside | `:3670-3671` (`_regime_back`) | `test_kill_after_the_copies_beside_before_the_journal_line` (s927a A1): red (`.prng_analysis.db.promote` and others left), green |
| 1 | **NIT-7**: a Chapter 13 without `--sealed-write-back` is not refused | `:3252` | `test_chapter13_without_the_write_back_flag_is_not_refused`: red (run answers 2, PRACTICE_AUDIT_REQUIRED), green |
| 1 | **Question 8**: the two hard-to-read lines in plain form | `:42` (`from contextlib import closing, nullcontext`), `:3571-3573` | No behaviour changes, so no red is possible. Covered by every rerun case |
| 2 | **GAP-2**: `fold_wal`, `PRAGMA wal_checkpoint(TRUNCATE)`, before the copy is made and in the copy before the copying back; a plain refusal only if bytes stay | `fold_wal` `:276-285`; called at `:3627` (`_regime_clone`, under the workspace claim that `approve` holds) and at `:3665` (`_regime_back`, before the sums are taken) | `test_wal_of_a_killed_writer[sealed]`: red on the package alone (the committed row is lost; `KeyError step1_trial_history`); the attacker's refusal would also be red there, because `approve` answers 1. Green. `[undone]`: green before and after (see below) |
| 3 | **GAP-3**: `--sealed-write-back on` only when `ctx.get("regime_policy")` | `:1550` (`grade_argv`) | `test_practice_with_the_switch_off_grades_as_before` (s927a's comparison as a case) and the changed `test_outside_practice_the_command_and_the_refusal_are_as_before`: both red, both green |
| 4 | **NIT-5**: a readback that fails after the seal leaves nothing beside the live files | `:4319-4320`: `_regime_close(undo=False)` moved before the readback's `if why:`, for a sealed class only (no net line) | `test_readback_that_fails_after_the_seal_leaves_nothing_beside`: red (`.survivors_with_scores.step2_binding.json.*` left), green |
| 5 | **NIT-1**: one `PUT_BACK` journal line when the old files are put back | `:3697` (`_regime_close`) | `test_kill_in_a_rerun_and_the_same_command[*]`, four cases, with the added assertion: red (`['REMOVED','CLONE','COPIES','REMOVED']`), green |

Logs: red `logs/red_s929a.log` (13 failed, 1 passed) and `logs/red_s929a_2.log`; green `logs/new_s929a.log`, `logs/new_s929a_2.log`.

**GAP-2, the way back (asked: can anything open the live database between the renames and `_regime_close`?).** By reading, nothing in TFM can. Between `_promote` (`:3672`) and `_regime_close` (`:4320`, or `:2431` on recovery), the loop runs Step 6 in the live workspace, the seal, its readback, the random control pools and the attribution. `prediction_generator.py` has no `database_system` import and no `prng_analysis.db` (grep). The programs that open that database are Step 1's (`window_optimizer*.py`, `agents/watcher_agent.py` Step 1 and loop-back paths, `utils/step1_search_ledger.py`, `utils/run_finalizer.py`), which in a rerun run only inside the copy (`_working_in`), and Chapter 13's write-back (`chapter_13_orchestrator.py:418-420`), which runs only at a grade. The rerun's own grade comes before the approval; the next grade comes after `_regime_close`, both after an approve and after a recovery. So no code was added there.

I first added a fold in `_regime_close(undo=True)` and tested it with a second writer killed on the rerun's database. It turned out to be wrong: once the fold changes the rerun's database, item 26's `_put_back` treats it as "a file of anyone else" (`agents/retrain_check.py:168`) and leaves it live behind the old model. Without the fold, the rerun's `-wal` would mix into the old database (shown red: `s929a_note` gained "the rerun's side"). So I took the fold out again and state it as a limit (L-WAL below). The `[undone]` case (writer killed before the rerun, rerun killed before its seal) shows that the live database reads as before, row included, after the undo. It is green on the package alone too, because there the main file is put back with the old `-wal` still beside it. It shows that the fold costs nothing on the undo road.

**Off and outside practice, the same as on `9691f25`.** The attacker's `test_s927a_off.py` (a practice loop of 3 draws, switch off) ran in BASE (`9691f25`) and in NEW. The dumps are equal once ids, times, sums and the pytest folder number are set aside (`logs/off_compare.txt`, `same = True`; dumps `logs/off_base.json`, `logs/off_new.json`). The dump covers the file names, the grade command's tail, Chapter 13's `s140b` and sealed keys, and the `[B161]` lines. Outside practice: `test_outside_practice_…`, lane A 40 of 40, `test_loop_real_mode` 83 passed.

## Planted faults of this round (two), each caught

| Fault | Planted | Caught by |
|---|---|---|
| F1 | no `fold_wal` before the copy (`:3627` removed) | `test_wal_of_a_killed_writer[sealed]` (`logs/fault_F1.log`) |
| F2 | write-back without the switch (`ctx.get("regime_policy") and` removed at `:1550`) | `test_outside_practice_…` and `test_practice_with_the_switch_off_grades_as_before` (`logs/fault_F2.log`) |

## The points of the order `s922a_body.md`, where each is met

| Point | Met by | Test |
|---|---|---|
| Decided 1: practice only; elsewhere the refusal stays, word for word | `:3510`, `:4297`, `:2430` (`practice_request`), `c13_interface :1532-1533` | `test_outside_practice_the_command_and_the_refusal_are_as_before`; lane A 40/40; `test_loop_real_mode` 83 |
| Decided 2: one person's yes per rerun, one search, no automatic next one | `approve` (`:4290-4325`); the search is opened in `_regime_clone` `:3640-3650` | `test_approved_rerun_seals_with_the_new_window` (one search, `regime_shift`); s927a A4 (a second yes is refused) |
| Decided 3: the new window stands alone, the copy starts empty | `_regime_clone` copies manifests, policies and database only | `test_approved_rerun…` (`survivors` not handed on), `test_second_rerun_replaces_the_first_search` (`found == [[], []]`) |
| Decided 4: no comparison with the old model before the seal | no comparison is called in `run_steps`' rerun road | `test_approved_rerun…` (no `retrain.json` in the rerun's cycle) |
| Decided 5: failed, stopped or killed before the seal → `[6]` with the old model | `_reconcile_approval :2430-2436`, `_regime_close :3685-3698` | `test_failed_rerun_seals_with_the_old_model[*]`, `test_kill_in_a_rerun_and_the_same_command[*]`, `test_undone_rerun_records_no_retrain[*]`, `test_kill_after_the_copies_beside…`, `test_wal_of_a_killed_writer[undone]` |
| Decided 6: B213 and B214 closed | see the rows section below | `test_g30…`, `test_g31…` |
| Decided 7: `loop_regime_search` ships `off`; no new switch, queue, lock, service or gate; no reader of the sealed grades | no policy file changed; the write-back reuses B161's flag | `test_practice_with_the_switch_off_grades_as_before`; the off comparison |
| Care 1: held-back draws left out of Steps 3 and 5 | `_regime_clone :3633-3637` | `test_retrain_behind_a_rerun_is_compared` |
| Care 2: Correction 2, a Step 3 refusal ends the rerun as failed | `run_steps`: step failure → `A_FAILED` → `[6]` old model | `test_failed_rerun_seals_with_the_old_model[step 3 refuses]` (stand-in result) |
| Care 3: a rerun and `_watcher_retrain` never in one cycle | `run_steps`: `_watcher_retrain` only `if not approval and steps == [6]` | `test_approved_rerun…` (no retrain record in the rerun's cycles); the failed cases (`game.record(cycle) is None`) |
| Care 4: random control and attribution as in every cycle | not touched | `test_approved_rerun…` (`attribution:` lines, three `random control, seal:` lines) |
| Write-back: the command, a database that is a link or outside, rows after a rerun | `grade_argv :1550`, `grade :3150-3153` | `test_write_back_in_the_practice_loop` (now with the switch kept on), `test_write_back_refuses_a_database_outside[link, hard link]` (now with the switch on) |

## Every new stop or refusal, with who meets it (s927a's table, brought up to date)

| # | Where | Who meets it | What |
|---|---|---|---|
| S1 | `run_steps :3524-3531` | a person's yes to a regime request in practice | any exception in `_regime_clone`, now including `fold_wal`'s OSError, gives `(False, 1, "regime_not_started")`, then `A_FAILED` and `[6]` with the old model |
| S2 | `:3600-3604` | the same | an OSError, ValueError, KeyError or LoopRefusal in `_regime_back`, now including `fold_wal` on the copy, gives `(False, 5, "regime_not_copied")` |
| S3 | `grade :3150-3153` | a practice cycle **with the regime switch on** whose `prng_analysis.db` is a link, a hard link or lies outside (narrowed by GAP-3) | `c13_database_outside`; the cycle stops STOPPED |
| S4 | `_regime_prev_tag :3297` | regime cycles behind an earlier one | an earlier regime cycle that is APPROVED_COMPLETE, FAILED or INTERRUPTED counts as no earlier rejection (NIT-6, unchanged) |
| S5 | `_reconcile_approval :2430-2436` | a practice regime cycle in INTERRUPTED or FAILED | unsealed: put back (one `PUT_BACK` line), then `run6_after_reject`; sealed: clean up, then the ordinary branches |
| S5a | `:2414-2416` (BREAK-1) | a practice regime cycle killed while RUNNING, still unsealed | the cooldown is not recorded; the approval says `"not_due (the rerun is put back)"` |
| S6 | `approve :4297` | practice | `REGIME_DISPATCH_UNAVAILABLE` is no longer reached in practice |
| S7 | `approve :4319-4320` (NIT-5) | a practice regime yes whose seal class is sealed | `_regime_close(undo=False)` before the readback's verdict; a failed readback then stops the cycle with nothing left beside |
| S8 | `chapter_13_orchestrator.py:153-159` | write-back on | B214: six required keys, integers below 2**63, `generation_id` as text, `generation_artifact_sha256` a sha |
| S9 | `chapter_13_orchestrator.py:518-525` | write-back on, a counted grade, and the save fails | one `[B213]` warning, then the same raise |
| S10 | `scripts/practice/run_practice_loop.py:438` | the practice runner's `cycle_for` | `decision_unbound(..., allow_full=bool(ctx.get("regime_policy")))` |
| S11 | `grade_argv :1550` (GAP-3) | practice cycles **whose context has the regime switch on** (was every practice cycle) | `--sealed-write-back on` when Chapter 13 knows the flag |
| S12 | `fold_wal :276-285` (new) | a rerun whose live database, or whose copy's database, has a `-wal` that still holds bytes after a TRUNCATE checkpoint (another program holds it open) | OSError "… still holds rows that are not in prng_analysis.db after a checkpoint: another program has the database open; close it and approve again", which goes through S1 or S2 |
| S13 | `:3252` (NIT-7) | a Chapter 13 without `--sealed-write-back` | no longer refused; it grades without the write-back |

## Limits (not changed, stated)

- **GAP-4, in the attacker's words, with what follows and no verdict:** Steps 1, 2 and 4 of the rerun see the held-back draws; only Steps 3 and 5 leave them out. Step 1 reads the frozen dataset in full, and Step 2 gets the cycle's own pinned histories. Item 26's next check holds back draws that the rerun's model never saw, so `_live_seen` does not refuse (`test_retrain_behind_a_rerun_is_compared`). But the window and the Step 2 pin were chosen by looking at those same draws. Item 26's floor (75 hits at 300 numbers on the held-back draws) is therefore judged on draws that the window and the pin have seen, so it is easier to pass than on unseen draws. This is a prediction about hit rate, not a measurement. The measurement that would settle it: the same rerun with Steps 1 and 2 given histories without the held-back draws, and the floor on those draws compared between the two.
- **NIT-2:** Step 4's output is not copied back. Steps 5 and 6 do not read it (B123).
- **NIT-3:** every rerun searches the same seeds `[seed_start, seed_start + chunk_seeds)`, with `seed_start` from the manifest (0).
- **NIT-4:** Step 0's `trse_context.json` is not copied into the copy, so a real Step 1 there writes no TRSE history line.
- **NIT-6:** a failed or interrupted rerun counts as no earlier rejection for the next request.
- **L-WAL (new, from GAP-2's way back):** if a program outside TFM writes the live database between the renames and `_regime_close` and is killed there, and the rerun is then undone, its `-wal` lies beside the old database that is put back and its rows mix in. Nothing in TFM writes it in that span (see above), and no code was added for it.
- **L-NIT5 (new):** a readback that fails **without** a sealed class (unsealed, partial or foreign seal) still leaves the old files beside the live ones. That is on purpose: a person deciding that stopped cycle may still need them.
- **L-fold:** `fold_wal` runs under the loop's workspace claim. A reader or writer outside TFM that holds the database open makes the checkpoint leave bytes, and the rerun is then refused (S12), with the old model sealing `[6]`.
- From s927a, still true: the old files stay beside the live ones as `.<name>.before` and `.promote` until `_regime_close`; the regime journal `swap-regime-<cycle>.jsonl` lies in the cycle folder, so item 26's `recover` and `unfinished` do not read it.

## Rows

- **B213: partly met.** The warning is met: `test_g30_b213_save_fails_after_a_counted_grade` (`tests/test_b161_sealed_write_back.py:1041`), green, 59 passed in that file. Not met: the R1 Q6 test of the public cycle path, in which a fresh grade file for the same grade adds a missing credit. Neither s922a nor this round wrote it.
- **B214: met.** `test_g31_b214_contributor_fields_whole` (six cases, `:1083`), green.
- **B203: OPEN.** The write-back runs in practice only, and only with the regime switch on (`grade_argv :1550`). Nothing reads the sealed grades.

## Program lines by file (comments and blank lines not counted; tests not counted)

| File | Added | Removed | s922a's package alone |
|---|---|---|---|
| `agents/watcher_loop.py` | 145 | 12 | 127 / 10 |
| `chapter_13_orchestrator.py` | 14 | 4 | 14 / 4 |
| `scripts/practice/run_practice_loop.py` | 1 | 1 | 1 / 1 |
| **Total** | **160** | **17** | 142 / 15 |

160 added program lines is under the limit of 170. Tests: `tests/test_practice_loop_item54.py` +530 −0 (of which s929a: 8 new cases, 13 parametrised runs, and changes to 3 existing cases), `tests/test_b161_sealed_write_back.py` +55, `tests/test_b140_loop_staged_name.py` +4 −1 (s929a: `("fold_wal", "OSError")` in the list of raise sites; it is caught in `run_steps` and said once). No new test file.

## Test runs (one at a time, foreground)

Every run was in the NEW tree `/tmp/s929a_work/t_new` (`git archive HEAD` + the package), under `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0`, with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tests:/tmp/s929a_work/guard`. The extra `guard` folder holds only a `sitecustomize.py` that turns any start of `cluster_notify.sh` into `true`. It was never triggered, and `/usr/local/bin/cluster_notify.sh` does not exist on this box. Each run had `timeout 530`. Peak memory was at most 769 MB (b161). Nothing was killed for memory.

| File | Result | Log |
|---|---|---|
| `test_practice_loop_item54` whole, 95 cases in 9 parts | 95 passed. In part 8, `test_write_back_refuses_a_database_outside[*]` was red after GAP-3 (no write-back without the switch); the test now turns the switch on, and both cases are green | `logs/i54_new_p01..p09.log`, `p08b` |
| `test_b161_sealed_write_back` | 59 passed | `logs/b161_new.log` |
| `test_watcher_loop_lane_a` (script form) | 40 passed, 0 failed | `logs/lane_new.log` |
| `test_retrain_histories` | 257 passed | `logs/rh_new.log` |
| `test_b140_loop_staged_name` | 38 passed, 151 subtests (red first on the new raise site in `fold_wal`; list brought up to date) | `logs/b140_new.log` |
| `test_practice_streams` | 33 passed | `logs/streams_new.log` |
| `test_practice_random_control` | 34 passed | `logs/rc_new.log` |
| `test_loop_attribution` | 1 passed | `logs/attr_new.log` |
| `test_loop_real_cycle`, 168 cases in 3 parts | 168 passed (the short-time-limit cases were green this time) | `logs/lrc_new_q1..q3.log` |
| also named by a changed function: `test_b179_no_final_before_target`, `test_loop_real_mode` | 13 passed, 83 passed | `logs/b179_new.log`, `logs/lrm_new.log` |

No red was left on NEW, so no comparison with a tree without the package was needed for one.

**Path check before every run:** each file was grepped for `/home/michael` and `distributed_prng_analysis`, and for dataset, pointer, ledger and seal names. Every hit lay inside a temporary folder the test makes itself (`tmp_path`, `WORK` under the test tree's own `data/`), was a made-up file name, or was a comment (lane A `:1578`, `:1793`). All of them ran. The git checkout for the tests was a `.git` file in each test tree pointing at this worktree's gitdir, with a private index and object folder under `/tmp/s929a_work/git`, as in `gitenv15.sh`.

## What was not run, and why

- The forbidden files of the order: not run.
- `test_retrain_swap` and `test_sequence_alignment_s909a`: not on this round's list (s922a ran them).
- Any real step, search, training, card, rig, other machine, Beta or Gemini: not allowed here.
- The B213 R1 Q6 test: not written (see Rows).

## Every point of this job: done or not

1. BREAK-1, GAP-1, NIT-7 and question 8 as proposed; A1 and A6 as cases, red then green: **done**.
2. GAP-2 by folding, with a refusal only when bytes stay; the way back answered (nobody in TFM opens the database there, file and line above); the killed-writer case, both endings: **done**. The fold on the way back was tried and taken out, with the reason above.
3. GAP-3, the write-back only with the regime switch on; s927a's comparison as a case, and the comparison run in BASE and NEW: **done**.
4. NIT-5: **done** with no net line, for a sealed class only; the unsealed case is stated as limit L-NIT5.
5. NIT-1: **done**, one line.
6. Limits GAP-4, NIT-2, NIT-3, NIT-4, NIT-6 stated: **done**.
7. At most 170 program lines: **done**, 160.
8. Two planted faults, each caught: **done**.
9. The test list, one file at a time: **done**, all green.
10. `package_s929a.diff`, this page, logs, `SHA256SUMS`: **done**. Test trees and the scratch folder removed: **done** (last step of the job).

## Things to know about how this job ran
- To build it, I applied the package to the program and test files of this worktree. Once `package_s929a.diff` was written and checked to equal that diff, I put those files back to `HEAD` (`git checkout -- <the six files>`). `git status` now shows only this folder.
- The first red run (`logs/red_s929a.log`, 122 s) went past the tool's 2-minute wait, and the tool moved it to the background by itself. I started nothing else until it ended. Every later run had a long enough wait and stayed in the foreground.
- Removed at the end: `/tmp/s929a_work` (all test trees, the private git index and objects, scratch) and `/tmp/s929a_pkg0.diff`. Pytest's own `tmp_path` folders under `/tmp/pytest-of-michael/` are left as pytest leaves them; pytest keeps only the last three. No process of mine is left running.
