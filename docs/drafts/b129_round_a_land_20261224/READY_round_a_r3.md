## Prior record

**Searches run** at `56515f3`: `grep -rl -- '<name>'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`.

| Name | Files |
|---|---|
| `take-over-window` | 3: `TODO_CONSOLIDATED.md` (row B129, `:405`), the Alpha request and the Beta review of `X-B109-LIMITS_R1` |
| `idle WATCHER` | 1: the Alpha request of `X-B109-LIMITS_R1` |
| `_loopback_claim`, `loopback_stopped`, `_loopback_refused`, `STEP1_SEARCH_LOOKUP_FAILED` | 0 |

**Read:** `ATTACK_s721a.md` and its probes, `READY_s719a.md`, `READY_s716a.md`, `DELTA_FOR_ATTACK.md` of s719a, `RULING_lines_4470_4480.txt`. `OWNER_POINTS.md`, the brief of s704a and `READY_s704a.md` were not read again.

| Item | Label |
|---|---|
| B1, G1, G2, N1 to N5 | ALREADY RECORDED: `ATTACK_s721a.md` |
| The seven round A items | ALREADY RECORDED: row B129 (3), (5) to (10); ruling line 4476 |
| The three test-only proposals go into the package | ALREADY RECORDED: advisor 2026-12-23 6:34 PM, as my brief quotes it |
| The other worker-kill lines | ALREADY RECORDED: `READY_s716a.md:62`; to-do text below |
| Limits L15 to L17 | NEW |
| r2: A1, A2, N6, N7, N8 (L18 to L20, N7, N8) and what s731a did not run | ALREADY RECORDED: `ATTACK_s731a.md` (s731a labels them NEW there) |
| r3: the base moved to `b7c5e93`, where B35 r3 is landed | NEW (documents only; s741a) |

CHANGES A RULING: none. **Not searched:** VM101, SER8, the rigs, the private repository, `logs/`, project files outside the repository, the ruling file outside the lines I was given.

# s727a: loop-back round A, fix round 1 of 2 (r2: s731a's findings added by s736a, 2026-12-24; r3: refitted to B35 on main by s741a, 2026-12-24)

**Attacked once since this fix, by s731a, which wrote none of it: "BREAK 0, GAP 2, NIT 3. B1 and G1 are closed. Ready for Beta: yes, with A1 and A2 as stated limits." Nobody else but the author has attacked this fix. B1 and G1 are fixed, and all 26 planted faults of s721a are caught by a behaviour test (15 before); s731a's own ten faults in the changed lines: 3 caught (L19).** The switch stays off.

Base: b7c5e937406c26d4aa9eed63fa8958b56e7a4204 (r3, s741a), which holds B35 r3, then B119 (`package_b119_land.diff`, `manifest_edit.diff`, `tests_only_s467a.diff`, `proposal_b35_manifest_test.diff`). base b7c5e93, main b7c5e93 (the worktree's HEAD; main itself was not read). s727a built on 56515f30759a9bc398cfed7923cc916233be817c, then B35 r3, then B119; each of the 11 files B35 r3 changes has on `b7c5e93` the bytes B35 r3 gives, and the six diffs apply on `b7c5e93` in order (s741a).
STOPPED-MEMORY: none. `SHA256SUMS_lead`: all files OK.
Proof and scratch folders: none left. Scratch was `/tmp/s727a.xlqO` on this host, removed at the end of this job.

**Main moved, no overlap.** `git diff --name-only 665e8b4 HEAD` gives 57 files. None is touched by B35, B119 or either package. Every diff applied without a refit. (s727a, at `56515f3`; for `b7c5e93` see the Base line.)

## Files

| Diff | State |
|---|---|
| `package_A-W_s727a.diff` | whole package from the base; replaces s719a's |
| `package_A-G_s727a.diff` | whole package from the base; replaces s716a's. **Only its test file changed**; the launcher and the witness script are the same bytes |
| `hand_landed_s727a.diff` | `agents/watcher_agent.py` and `gate12_launch.sh` |
| `delta_since_s719a.diff` | this round only |

Both packages were applied to the base in both orders, and the delta to s719a's tree: each result equals the tested tree byte for byte. The hand-landed diff gives the same two files. The launcher is landed with or after the witness script.

## What changed

Lines are `agents/watcher_agent.py` with the package applied.

**B1 (`:4311`, `:4657`).** After the claim's answer, and before Step 1 is noted or started, WATCHER reads the halt file again. If it is there, no step runs, nothing is noted, the halt file keeps its text and the exit code is 1.

| Case, start from Step 1 with the right name | s719a | Now | Base |
|---|---|---|---|
| One start; the owner halts between the first look and the claim | Step 1 runs beside the halt file | no step, halt | no step, halt |
| Two starts at once; the first takes the window and halts | the second runs Step 1 | no step, both halted | no step, both halted |

s721a's `probe_fourth.py` and `probe_third.py` show the same, before and after (3 of 3 for the second case).
One difference from the base stays: the base also notes the window as failed. Here the halt has already closed it, so no new note is written.

**What is still open after B1:** a halt file that appears between the new read and the start of the Step 1 child is not seen until that step ends. The base has this gap before every step. When the window's own owner closes its window by halting, that halt cannot fall there: WATCHER writes the halt file (`:2372`) before the log line that closes the window (`:2399`), so once the claim sees a closed window the file is there. It can fall there in one order (s731a, N6): the owner passes its window between the first look and the claim and then halts at Step 6, after the new read. Step 1 then starts beside that halt file; the base runs no step, because it halts on its older reading of the window. The other cases are a person's halt or another run's.

**G1 (`:4193`).** A start from Steps 2 to 5 with `--take-over-window` whose first look-up fails is refused: exit 3, no step, no halt file, and the text and the log line name the reason. This also holds for the option without a value, and for a start from Step 6.

**G2.** One new behaviour test for each of the 11 faults, each red with the fault planted and green without it. None needed a new mechanism. For G3 (a pid used again), a pid cannot be reused on demand, so the test gives the witness's `/proc` reader a later start time.

| Fault | Test | Fault | Test |
|---|---|---|---|
| W2 | `g_run_without_its_lock_still_blocks` | G1 | `g_it_looks_twice` |
| W3 | `g_lock_is_tried_again` | G2 | `g_watcher_ends_during_the_last_look` |
| W6 | `g_survivor_file_is_checked_by_hash` | G3 | `g_a_pid_used_again_is_not_watcher` |
| W7 | `g_step_run_twice_is_named_once` | G4 | `g_a_failed_ss_is_not_nobody` |
| W11 | `g_name_is_for_the_first_window_only` | G7 | `s_witness_hash_is_in_the_evidence` |
| W13 | `g_a_wrong_name_is_told` | | |

**The three proposals** are in A-W, unchanged. Nothing else in the old attack files was changed.

## Switch off: equal to the base, yes

The builders' 28 comparisons and s721a's eleven cases, rerun: all equal. The control with the switch on differs, as it should.

## Tests

One test process at a time. "Red before": the new WATCHER tests on s719a's tree give 3 red, which are the two B1 cases and G1.

| File | Result |
|---|---|
| `test_watcher_b109_round_a.py` | 117 passed (31 gates, 57 mutants, 28 switch-off comparisons, 1 coverage check) |
| `test_gate12_b109_round_a.py` | 41 passed |
| `test_watcher_b109_loopback.py` | 219 passed, its 136 mutants among them |
| `test_why_report_flags.py`; `test_attack_s467a_b143_b144.py` | 32; 26 passed. The recorded lines of round A were made again from the final file |
| `test_watcher_b143_b144.py`; `_proposal`; `s451a`; `s478a`; `s488a` | 61; 3; 15; 27 (+1 expected failure); 4 (+1) passed |
| `test_b35_step2_pin_default.py`; `test_b35_attack_s566a.py` | 87; 28 passed |
| B119's seven files (`compare_k_folds`, `s548a`, `s453a`, `s463a`, `s468a`, `s477a`, `s484a`) | 7, 9, 10, 9, 17 (+1), 25 (+3), 17 passed |
| `test_b136_step5_all_families_failed.py` | 210 passed, run in three parts of 70 |
| `attack6_s220a.py`; `attack6_aux_s220a.py`; `attack5_s211a.py` | 28 red; 0 red; 55 red. **No new red** against s719a with the proposals |

s719a's log had one red more in `attack5`, `test_two_hand_runs_take_the_same_dead_window`. s719a called it random; it was green here.

**Path rule:** no file I ran names a path into `/home/michael/distributed_prng_analysis` or a real dataset, pointer, ledger or seal file. The hits are files in temporary folders, or plain text (`logs/grep_paths.txt`). The two round A test files had their first run before I made this grep; s721a had checked their earlier versions.

**Not run:**
- `test_stage4_miner_launch.py`. Rerun it after the launcher is committed.
- The three suites that need VM101: `test_gate12_cleantree_admission.py`, `test_gate12_gpu_gate.py`, `test_s172_d6_liveness_gate.py`.
- `test_gate12_concurrency_sampler.py` and `test_cache_policy_v7.py`: s721a ran them, and the launcher is the same file.
- Five files that B119 changes and round A does not: `test_ch14_diag_land_defaults.py`, `test_flag_model_binding.py`, `test_r19_score_carryover.py`, `test_step5_old_vmap_guard.py`, `test_watcher_applied_record.py`. The builders did not list them either.

## Two sentences corrected

- **N1, limit L11, now reads:** The name does not say which search. If the named process has moved on to a new window, that window is taken, **provided the new search has the same PRNG and the same modes as this start**. With others the start does not see that window: it takes nothing and is not refused. WATCHER does not check whether the named process is at work.
- **N2, the 28 reds of `attack6`:** all are comparisons with commit `3f1d274`. 20 are red because of what B143 and B35 changed (exit codes, log lines). **The other 8 also have a second cause:** since B35 the test rig names each Step 2 study by the clock, so they would be red against any WATCHER. s721a measured this.

## Limits

L1 to L10 and L12 to L14 of the earlier READYs stand, and L11 as worded above.

- **L15 (G1).** Without the option, a start from Steps 2 to 5 whose look-up fails still goes on, takes nothing and sends no text, as on the base. Only WATCHER's log has a line.
- **L16.** With the option, a failure after the look-up when no running WATCHER has the window does not refuse the run. It goes on and the window stays open, as before.
- **L17 (B1).** The gap between the new read and the start of the step, above.
- **N3.** A step whose child could not be started also counts as work done.
- **N4.** The text to the person says "the later steps have no recorded result"; "not scored" is only in WATCHER's log.
- **N5.** If the owner replaces its search between the first look and the claim, a start from Step 3 notes the closed old search and runs Steps 3 to 5 beside the owner without a word; a start from Step 1 halts. No second search is opened.

s731a's findings, in its own words (`ATTACK_s731a.md`, "Findings"). Not fixed: they are stated limits.

- **L18 (A1, GAP, new in this fix): an approved request is used up although nothing ran.** If the new read stops the run before any step has run, the request is archived as failed. A halt that is seen a moment earlier, at the top of the loop, leaves it pending. Approved request for Steps 1 to 3, no other WATCHER: halt before the run (all three versions): no step, the request stays pending, `--approve` exits 4. Halt after the first look, base and s719a: Step 1 runs, archived as failed, exit 1. Halt after the first look, with the fix: no step, archived as failed, exit 1. Cause: the new stop (`:4657-4661`) does not set `safety_start_blocked`, which the callers read (`:5287`, `:5822`). The poll does the same and texts "Pipeline failed for approved request". Effect: the approval must be given again. No data is lost. The halt must fall between two reads, so it is rare. Probe: `probe_after_stop.py`.
- **L19 (A2, GAP, new in this fix): most of what the new read promises has no test.** Seven of s731a's ten faults in the changed lines turn no behaviour test red. The code is right today, but a later change could undo it unseen. The most important one is F5: the new read could be limited to starts with the option, and nothing would notice. Not caught: F2 (the new read ignores a shutdown request), F3 (it ignores the disk and memory check), F4 (`blocked_by` is set after a shutdown request too), F5 (it happens only when the option was given), F6 (it comes before the refusal), F9 (it is left out when the search is complete), F10 (it throws away a window that must be judged). Caught: F1, F7, F8 (`logs/faults_ten.txt`). F6 and F10 were judged by reading, not measured in a run. `test_why_report_flags.py` was not run on these ten.
- **L20 (N6).** "The halt of the window's own owner cannot fall there" held only when the owner closes its window by halting. It does not hold if the owner passes its window between the first look and the claim and then halts at Step 6, after the new read. By run: Step 1 starts beside that halt file; the base runs no step, because it halts on its older reading of the window. s731a: "That order of events is very unlikely." The sentence under B1 is corrected. Log: `logs/owner_gap.txt`.

Notes (s731a, NIT, new in this fix):

- **N7.** The log says "Safety halt detected" after a shutdown request (`:4658`). The rest of the line names the shutdown. Exit code 0 and no `blocked_by`, as on the base.
- **N8.** A complete search with a halt in that instant now exits 1. The base stops cleanly with 0. No step runs in either case.

## What s731a did not run

- `test_ch14_diag_land_defaults.py`: not run; it runs real Step 5 training on a made-up fixture.
- `test_flag_model_binding.py`: 49 passed, 11 cases left out, because they fit small real models.
- Not rerun: the other round A mutants, the mutants of `test_watcher_b109_loopback.py`, the three old attack files (`attack5_s211a.py`, `attack6_s220a.py`, `attack6_aux_s220a.py`), and the B35, B136 and B143/B144 files.
- `test_why_report_flags.py` on its ten planted faults (F1 to F10).
- F6 and F10: judged by reading, not measured in a run.
- No real Step 1, coordinator, fleet or Telegram. Halts and races were placed by stand-ins at chosen moments: they show what can happen, not how often.

## To-do row, as text (the lead gives the number)

> | Bxxx / Gate 12 launcher, the other worker-kill lines (from B129 item 5; `READY_s716a.md:62`, checked by s721a) [track A; lane WATCHER] | `gate12_launch.sh` section 5 no longer kills workers. The other kill lines stay by ruling. The builder's words: "`:203-205` (clean slate before the launch, also WATCHER and Step 1 on VM101) and the abort paths at `:323-325`, `:351-353`, `:398-400` and `:433-435` use the same pattern and reach another run's workers too." and "So a launch beside another run still stops that run's workers at `:203`, before section 5 is reached." | OPEN, no build ordered | `docs/drafts/loopback_round_a_fix1_s727a/READY_s727a.md`; 2026-12-24: `docs/drafts/round_a_request_s736a/READY_round_a_r2.md` (s731a's findings added) |

## Next

Attacked by s731a, which did not write this (`ATTACK_s731a.md`). One fix round is left and is not used. Beta, before commit, for both packages: `X-B129-ROUND-A_R1_ALPHA_REVIEW_REQUEST_loopback_round_a.md`.
