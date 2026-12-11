# ATTACK 4 s197a on B109 fix round 3 (s193a) (2026-12-10, base 9d17f3a)

## Prior record

**Searches run**
- `READY_s193a.md` and `ATTACK3_s192a.md` (this folder), read in full
- `/bin/grep -lE "B109|step1_loopback|window_started|loopback_run_passed"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`: only the to-do list (rows B94 `:294`, B109 `:309`, B129 `:329`, read in part)
- `/bin/grep -rlE "B109|step1_loopback" docs/exchange`: `to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md`, not read
- `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:34-52` (main tree)

| Item | Label | Record |
|---|---|---|
| WATCHER may open a search with nobody present, once B109 lands with its limits working | ALREADY RECORDED | Ruling file, 09:54; `CLAUDE.md` section 1 rule 3 |
| A person clears an escalation halt | ALREADY RECORDED | Ruling file, 10:00, answer 6 |
| Torn line directly before the note, then a kill (BREAK 1) | ALREADY RECORDED by reading; run here | `READY_s193a.md`, "BREAK 7's three lost notes" |
| Log cannot be written: traceback, no text (BREAK 2) | ALREADY RECORDED by reading; run here | `READY_s193a.md`, Open 8 |
| A start beside a running WATCHER leaves the window alone | ALREADY RECORDED as a design choice | `READY_s193a.md`, fix 2 table |
| That this start is silent, and also happens beside a dead or idle WATCHER (BREAK 3) | NEW | |
| Low disk already at start: no text | ALREADY RECORDED by reading; run here | `READY_s193a.md`, Open 7 |
| Two WATCHERs on one search | ALREADY RECORDED; BREAK 6 is a new case of it | `READY_s193a.md`, "left out" 4 |
| A stop set in the last moment before the transaction | ALREADY RECORDED; BREAK 7 is the longer lock wait | `attack2_s187c.py`, `test_fact_stop_after_last_check` |
| BREAKs 4, 5, 8, 9 | NEW | |

**Not searched:** the host, ser8, the private repository. The other documents above were searched by keyword only.

## Verdict

**Ready to go to Beta as a build that lands with the switch off. Not ready to be switched on.**

- **The limits hold.** I found no sequence with more than N loop-backs without a counted pass.
- **Fix 1 holds** with the real compare runner, on main and with the B94 package.
- **Fix 2 closes the cases it was built for, but "it never ends without a word" is not yet true.** Four silent ends remain (BREAKs 1 to 4). Each needs a full disk, a second WATCHER, or a kill in a short gap.
- **Switch off equals main 9d17f3a** in all 40 cases.

If the lead wants Beta to review the code only once, do round 4 (items 1 to 4 of section 8) first. They look like small changes.

## 1. Applied work

The diff applied to 9d17f3a without conflicts. All four sha256 values equal those in `READY_s193a.md`. The three changed files are identical in 1d6e2f1 and 9d17f3a.

## 2. BREAKs

Line numbers are `agents/watcher_agent.py`. All assume the switch is on.

| # | Break | Severity | Test in `attack4_s197a.py` |
|---|---|---|---|
| 1 | **A full disk at the note, then a kill in the next run: the window is lost without a word** | Medium | `test_real_full_filesystem_at_the_note`, `test_torn_line_directly_before_the_note_and_a_kill` |
| 2 | **The decision log stays unwritable: traceback, no halt, no text** | Medium, same with the switch off | `test_disk_stays_full_at_the_note` |
| 3 | **A start beside a live process id is silent, or passes over the window** | Medium | `test_start_beside_a_note_of_a_live_pid` (4), `test_idle_daemon_open_search_window_is_not_skipped` |
| 4 | Killed between the `escalate` line and the halt file: the window is gone, nobody is told | Low | `test_kill_anywhere_failing_window_*` (6 of 15 red) |
| 5 | A window whose pass is recorded is halted at the next start | Low, safe side | `test_kill_anywhere_passing_window_is_not_halted` (2), `test_torn_proceed_of_a_passed_window` (2) |
| 6 | One WATCHER's pass settles another WATCHER's failing window | Low | `test_note_of_one_watcher_not_settled_by_another` |
| 7 | A search can open after a person set the stop file, while WATCHER waits for the ledger lock | Low | `test_stop_set_while_waiting_for_the_ledger_lock` |
| 8 | Another entry named `best_model*` hides a real pass | Low, safe side | `test_stray_entry_does_not_hide_a_real_pass` (3) |
| 9 | The pass check looks only at the file name in the sidecar, not its path | Low | `test_sidecar_names_a_file_outside_the_folder` (3) and 3 more |

**1. Full disk, then a kill.** I ran this on a really full file system (a small tmpfs):
1. The note is cut short after 100 bytes. The run ends with a traceback.
2. Space is freed. The next start writes its note directly behind the cut line, so neither can be read.
3. That run is killed after a Step 1 with 0 own survivors. The search is complete.
4. The third start does nothing: no child, no halt, no text.

So the build's open case does not need two unrelated faults: the full disk creates the cut line itself. **Minimum fix:** start the note on a new line if the log does not end with one.

**2. Log stays unwritable.** `OSError: No space left on device` leaves `run_pipeline`. Step 1 did not run, so no window is lost. With the switch off, the same thing happens at the first `proceed` line (`test_fact_disk_stays_full_switch_off`).

**3. "Still running" only means the process id exists** (`:1099-1105`, `:3841`). I tried four cases with a complete search. All four starts ended with only a log line:

| The WATCHER that wrote the note | Reachable today |
|---|---|
| Hangs in a step | Yes |
| Is suspended (SIGSTOP) | Yes |
| Was killed, but its parent has not collected it (zombie) | Only if a program starts WATCHER and does not wait for it; matters for B129 |
| Had its run stopped by a halt file, then lives on as a daemon | Only in test mode with auto-approve (`:4680-4694`) |

- **With the search open**, the second start writes its own note over the first and runs Step 1. In the idle-daemon case it went through all five steps, so the unjudged window was passed over. It would also start beside a hung WATCHER (by reading; the same code path).
- **A reused process id holds:** the start time is compared, and the window is judged.
- **Minimum fix:** send a text and do not start Step 1 while the other process lives. Treat a zombie as dead.

**4. Order of the halt.** The `escalate` line is written first (`:2056`), then the halt file (`:2190`). The line already settles the window (`:1084-1085`). A SIGKILL or SIGTERM in between leaves no halt file. If the search is complete, the next start is silent. If it is open, Step 1 runs again. Main has the same order (these lines are unchanged), but only this build promises no silent end. The gap contains only log and print lines, so it is short.

**5. A passed window is halted.** `loopback_run_passed` is written before the `proceed` line, and only the second one settles the window. If WATCHER dies between them, the next start says "the later steps have no recorded result", although the pass is in the log. **Minimum fix:** let the pass record settle the window too.

**6. Two WATCHERs.** A is in Step 5 when B starts. B notes its window and is killed after a Step 1 with 0 own survivors. A's `proceed` settles B's note, because the lines do not say which WATCHER wrote them. B's failing window is lost.

**7. Stop during the lock wait.** The last stop check comes before the transaction, which can wait up to 30 s for the ledger. A stop file set in that time does not prevent the new search. Nothing is launched afterwards.

**8 and 9. The pass check.**
- A folder, a broken link or an unreadable file named `best_model*` makes all hashes unreadable, so no pass is counted. The live folder has none today.
- The path is cut to its last part (`:1128`), so a sidecar naming a file elsewhere is matched to a file in the model folder. A sidecar naming itself also passes. The real Step 5 writes the true path (`meta_prediction_optimizer_anti_overfit.py:1513`), so I know of no real way to this.
- If something still writes the model after Step 5 exits, the recorded hash is not the final one.
- A Step 5 left over from a killed WATCHER can finish during the next run's Step 5. If every family of that Step 5 failed and it exited 0, the pass is counted. Exit code 3 closes this.

## 3. What holds

**Fix 1**

| Attack | Result |
|---|---|
| Real compare runner, main and B94 package; every failing family had already written its model and sidecar | No pass when all fail, a pass when one trains. 10 of 10, for `.cbm`, `.pth`, `.txt`, `.json` |
| Named file missing, broken link, link to the same bytes, sidecar is a list, empty name, names the folder, names an unchanged model of another type | Not counted, and the next failing window halts |
| First model ever | Counted |
| Sidecar new, model byte-identical | Not counted. This errs toward a halt |
| Skipped as fresh | Not counted (build's gate, re-run) |
| Pass record in a normal run | Written once, both files with hashes before and after, its own hash correct |

A health retry still writes the pass record twice and still lifts the limit (earlier BREAKs 5 and 8). The B94 package does not contain exit code 3.

**Fix 2: kills.** I killed WATCHER before and after every child, log line, halt file and text, with the search complete (SIGKILL and SIGTERM) and open (SIGKILL). Outside BREAK 4's gap, the table in `READY_s193a.md` is what happens.

| Other cases | Result |
|---|---|
| Disk full once at the note, cut at 5 lengths | Step 1 does not run; halt and text; the next start goes on and loops back correctly |
| A Step 1 that outlives its killed WATCHER and publishes during the next run's Step 1 | Not counted as that run's own: halt |
| Low disk at a failing Step 1, 3 or 5 | Halt and one CRITICAL text. Once the halt is cleared and disk is free, the next start loops back |
| Halt cleared while the disk is still low | "Cannot start", no text; the window is kept |

**Silent with the switch on and off alike:** low disk between two steps of a window that is not failing, and low disk already at start.

## 4. The operator change

- **Exactly once: holds.** Stopped after Steps 1, 2, 3 or 4, by halt file or shutdown request: one halt, one text, then the next start runs (8 of 8).
- **Continuing avoids it: holds** in 12 combinations, in one go or in pieces, and also with the switch turned off for that run.
- **It can halt a window that has passed:** BREAK 5.
- **The halt text sends the person onto a path without loop-back.** It says `--start-step 2`. If that run passes Step 5, the pass is not counted (earlier BREAK 6). If Step 5 exits 3, WATCHER halts, and after clearing, the next start from Step 1 does not take the window up (`test_fact_step5_failing_after_a_hand_continue_never_loops_back`).

## 5. Limits

- **Random sequences:** 60 of 60 stayed within the limit, 12 starts each in real processes, with N = 2 or 3. They mixed kills, stops, cut lines, hand runs, completed searches and passing and failing windows. The longest run of uncounted loop-backs was N, never more.
- **Stop file:** in those sequences no search was opened after a person's stop file appeared. BREAK 7 is the one exception I could build.
- **Not covered:** health retries, which are off as shipped.

## 6. Switch off

40 of 40 cases equal main 9d17f3a, and both controls behave. The other 6 failures in that file are the known ones from the first attack, not off-cases.

## 7. Suites and mutation check

| Suite | Result |
|---|---|
| `test_watcher_b109_loopback.py` | 119 of 119 |
| `attack3_s192a.py` | 42 passed, 10 failed: the same 10 tests as in `READY_s193a.md` |
| 20 named suites (the one above included), one clone each | 17 pass, 3 red |
| `test_pwc_backup_stage3`, `test_seed_domain_cursor_amendment` | Red with the same failure lines on clean main |
| `test_s172_miner_seed_start` | `G-R5-ROUTES` and `G-E2E` red on both |

**Twelve mutants of mine** in round 3's code, each against all 44 gates: 8 red, 4 survive. The first eight each aim at one of round 3's new gates: four of those gates catch their mutant, two mutants are caught by other gates, two survive. The last four aim at no particular gate: two are caught, two survive. The survivors:

| Survives every gate | Meaning |
|---|---|
| An escalation no longer ends `window_started` | No gate checks "halts exactly once" when the search goes on past Step 1. My `test_ordinary_stop_halts_exactly_once` covers it |
| The start time is not compared | The pid-reuse gate replaces the function it should test |
| A pass is counted although the hashes before could not be read | No gate |
| The model is hashed only before a run's first Step 5 | No gate with two Step 5 runs in one start |

## 8. Still open

**For round 4, before the switch is turned on, most important first**
1. Start the note on a new line (BREAK 1).
2. A start beside a live WATCHER: send a text, do not start Step 1, treat a zombie as dead (BREAK 3, and it covers most of BREAK 6).
3. Write the halt file before the `escalate` line, or settle the window only once the halt file exists (BREAK 4).
4. Let the pass record settle the window (BREAK 5).
5. Try to leave a halt file and send a text when the log cannot be written (BREAK 2).
6. Step 5's exit code 3 (B94 Q4). It is in neither package. Until it lands, an all-families-failed Step 5 never loops back.
7. Earlier breaks, see below.

**Can wait until after Beta**
- BREAKs 7, 8 and 9.
- Gates for the four surviving mutants.
- Low disk between steps and at start (same as main).
- The other open items in `READY_s193a.md`: the Step 3 trigger with the real Step 3 script, a Step 1 where no trial completes, the halt file of the losing WATCHER, hashes on Step 5 loop-backs.

**Earlier breaks: required before the switch is ever turned on?**

| Break | Required | Why |
|---|---|---|
| 4, an old failure replaces a search that has since passed | **Yes** | It throws away a good search, and nobody asked for it |
| 5, health retries lift the limit | **Yes, as a guard** | Not reachable with 0 retries as shipped, but one setting away, and the code's default is 2 if the key is missing (`ATTACK3_s192a.md`). Refusing the switch while retries are above 0 is enough |
| 6, a pass after a restart at a later step is not recorded | **Yes** | The new halt text sends people onto exactly this path |
| 8, the pass record lacks step and run number, and can be written twice | No | The hashes are there now. Do it together with 5 |
| 9, one failed log write halts a passing Step 5 | No | Errs toward a halt with a text |
| 10, "nothing was closed or opened" can be false | No | Wrong text, correct state. Worth fixing with round 4 |
| 11, the ledger accepts a search that is no longer current | No | Needs a narrow race; WATCHER checks first |

## Limits of this attack

- Child processes, fleet and dataset checks were stubbed. The compare runner was real, its families were not.
- The hung, suspended, zombie and daemon cases used real processes, but not a real `--daemon` run.
- BREAKs 5 (cut line), 6 and 7 use injected faults. I did not measure how often any break occurs.
- No pipeline, rig, GPU job or relay was started, nothing was committed, and no build code was changed. Nothing here measures hit rate.

## Files (sha256)

- `attack4_s197a.py` `cf3cb119f72a8b64d88dd4b1bc31e02fee2c02a0bb15bc2958450edd7e81f410`
- `mutcheck4_s197a.py` `e2d3245a10f751bee9e0643e01eef582ab60d5ee5d25eace884f049ace9e2087`
- B94 runner used: `logs/s197a/b94/meta_prediction_optimizer_anti_overfit.py` `1bd400ce0f04e4488c5c3d4eadca0d438b7341cf5c368c4014e769c6e644e7b7`
- `logs/s197a/` (git-ignored): `attack4_final.log` `6c71d26bc8e40e5ed62026eb6f19503d363d624482a474fb9917e8d6c003d5c2`, `a4_2.log` (kills, search complete) `d496cfe8d006a5816299744bcf4e8c62847b79988147ea7031ccb29a08e6cea6`, `a4_3.log` (kills, search open) `27d065c3a068961048e2dd9ba0100ec0814e44bb06df286cee7b4bdaa0588d97`, `a4_5.log` (60 random sequences) `eef91ea0a370b6e8811ec301c27027402f185ef678e5686bb7b8774dac8285e7`, `a4_tmpfs.log` `06c140dffa2966dfdb9aeaacb0e66ed36318a800a1c39ca08ab31db075f3c070`, `mutants.txt` `40fe7b9b09578a490693e70c94a983007d90d778ac4a38a14a104ad9ff707304`, `suites.txt` `b419aeb983372b3a07e16b483a82aed33d7529f4c6c6ba09292f0eecace1dddc`, `suites/work_off_vs_9d17f3a.log` `0bfee93ae6f53a6e8c9c6868288dbb2b4d7c84bc8ee9e959a05a669d4d5f0b4c`, `suites/work_attack3_s192a.log` `62a1c9801f013aef3af188d7a09045d4b1335846d5471ea2b1fcc418e9ea6999`

## How to run

- Main file: `ATTACK4_B94=<B94 runner> python3 -m pytest -q -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack4_s197a.py`. Expected: 28 failed, 94 passed, 1 skipped (the 28 are the red tests of section 2)
- Full file system test: `ATTACK4_TMPFS=<empty folder> unshare -Urm sh -c 'mount -t tmpfs -o size=64k tmpfs $ATTACK4_TMPFS && python3 -m pytest -q -s -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack4_s197a.py -k real_full'`. Expected: 1 failed
- `ATTACK4_SEEDS=60` runs all 60 random sequences; the default is 24.
