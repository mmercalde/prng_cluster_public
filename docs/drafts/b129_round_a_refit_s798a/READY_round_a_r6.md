## Prior record

**Searches run** by s798a at `ebb6f68`, scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, as `/bin/grep -rlE -- "<term>" S`; the terms and hits are in `REPORT_s798a.md` in this folder. The searches of r5 (at `6f70b93`), r4 (at `c7f34e3`) and s756a (at `231006a`) stand.

| Item | Label |
|---|---|
| Round A refitted behind items 25, 7, 45 and 17: two hunks whose context alone moved | NEW (documents only) |
| Round A's own test keeps its WATCHER hunks word for word; two of those strings must follow the refit | NEW; for the lead (a change to two added lines) |
| `tests/test_stage4_miner_launch.py` pins item 45's launcher sum; package A-S moves it to round A's launcher | NEW; item 45's own READY asks for this run at the next launcher landing (`docs/drafts/m1_item45_two_tests_20261224/READY_lw45.md`, point 6, as given to s798a) |
| Rows B227 (L21) and B228 (the other worker-kill lines) | ALREADY RECORDED as text: r5 L21 and `REPORT_s760a.md` open item 2; `READY_round_a_r3.md` "To-do row, as text"; numbered here |
| Everything else of r5 | ALREADY RECORDED: r5, which stays at `docs/drafts/b129_round_a_land_20261224/READY_round_a_r5.md` |

CHANGES A RULING: none. **Not searched:** VM101, SER8, the rigs, the private repository, `logs/`, the owner's ruling file, project files outside the repository, main after `ebb6f68`. No dataset, pointer, draw, ledger or key file was opened.

# Loop-back round A: READY r6 (s760a's r5, refitted behind M1 items 25, 7, 45 and 17 by s798a, 2026-12-24; documents only, no added or removed line of round A changed)

**Round A's two packages, after fix round 2 of 2. Attacked after that round by s756a, which wrote none of it: "BREAK 0, GAP 3, NIT 3." With the switch off, s756a found no difference in 420 cases. A safety halt read just before Step 1 leaves an approved request pending when nothing was done. Three things stay open, and they are stated below as limits, in the attacker's sense: an approved request is still used up after a step skipped as fresh and a halt, on main today and with loop-back on or off (L21); a step that ran can be counted as "nothing was done" (L24); and three faults in the changed lines turn no behaviour test red (L25). The switch stays off.**

Base: ebb6f688efc8799fb95d4d133ac5dfed2c719c78, then items 25, 7, 45 and 17 in this order: `package_i25_on_item20.diff`, `package_i7_on_item25.diff`, `package_i45_land.diff`, `package_lw45.diff`, `package_i17_land.diff` (s798a's inputs). base ebb6f68, main ebb6f68 (the worktree's HEAD; main itself was not read). The landing's real base is main after item 17; the lead writes its sha in `HAND_LANDING.md`. r4 was built on `c7f34e3` plus B119's four diffs; s756a attacked it on `231006a` plus the same four diffs. Between `231006a` and `6f70b93` two commits landed: the fetch transport (`c33d31d`, no file of this package) and B119 (`6f70b93`). On that base the s749a diffs do not apply: item 45 put two methods (`_safety_ok`, `_write_shared_halt`) right after `_loopback_refuse_start`, and its list `B97_HUNKS` right after `B143_B144_HUNKS`, so one hunk of `agents/watcher_agent.py` and one of `tests/test_why_report_flags.py` lost their context. s798a refitted those two hunks: `package_A-W_s798a.diff`, `package_A-G_s798a.diff` and `hand_landed_s798a.diff` hold the same added and removed lines, in the same order, as s749a's (`PLUS_MINUS_PROOF.txt`, sha256 of both lists); A-G then A-W apply with no offset and no fuzz, the other order gives the same tree, and the hand diff gives the same two files (`APPLY_CHECK_s798a.txt`). Eight of the 11 files equal s749a's byte for byte; `agents/watcher_agent.py`, `gate12_launch.sh`, `tests/test_watcher_b109_loopback.py` and `tests/test_why_report_flags.py` differ by item 45's lines only. Package A-S (new) brings `tests/test_stage4_miner_launch.py` and the recorded Stage 4 patch to round A's launcher (`STAGE4_CHECK.txt`).
STOPPED-MEMORY: none in s749a, s756a, s760a or s798a.
Proof and scratch folders: none left by s749a (`/tmp/s749a.kUH8`), s756a (`/tmp/s756a.dBsi`), s760a (its `git archive` trees under `/tmp`, removed at the end) or s798a (`/tmp/s798a.ji6T`, removed at the end). The landing proof's folders are named in `HAND_LANDING.md` in this folder.

## Files

| Diff | State |
|---|---|
| `package_A-W_s798a.diff` | whole WATCHER package; s749a's lines, two hunks refitted (context only) |
| `package_A-G_s798a.diff` | whole Gate 12 package; s749a's lines, its hunk headers renumbered (they applied with offset 14) |
| `hand_landed_s798a.diff` | `agents/watcher_agent.py` and `gate12_launch.sh`; the watcher hunk refitted as in A-W |
| `package_A-S_s798a.diff` | new: `BASE_SHA256` and two texts in `tests/test_stage4_miner_launch.py`; hunk 4's header in `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff` |
| s749a's three diffs | stay, by path, in `docs/drafts/b129_round_a_land_20261224/` |

B119 is on main, so B119's four diffs are no longer applied first. The launcher is landed with or after the witness script, and with A-S (the Stage 4 test pins its sum); `HAND_LANDING.md` lands all 13 files in one hand commit.

## What is built (row B129 of the to-do list, items of the list "before switch-on")

Lines are `agents/watcher_agent.py` with the package applied, read again on `6f70b93` by s760a where they are cited below (on the refit tree they move: for example `:4612` is `:4663`, `:4661-4662` is `:4712-4713`, `:5289` is `:5340`, `:5824` is `:5895`; s798a, by matching each cited line); the item table of the Beta request (`X-B129-ROUND-A_R1_ALPHA_REVIEW_REQUEST_loopback_round_a.md`, "What is built and what is not") stands for the rest.

| Item | State |
|---|---|
| (3) a start from Step 0 | Step 0 runs; a refusal at Step 1 names Step 0 as done, exit 1 |
| (5) exit code and request; Gate 12 | a refusal after work is a failed run, exit 1, request archived with `work_done`; exit 3 and pending only when nothing was done. Gate 12 section 5 releases only on the witness script's 0; otherwise exit 1, no `pkill` |
| (6) a window never scored | halt with the existing text, no loop-back (limit L1) |
| (7) take-over by name | `--take-over-window <pid:start-time>`, re-read under the lock (limit L11) |
| (8) full disk; idle WATCHER | a lock file per WATCHER process (limits L4, L5, L7, L8) |
| (9) refusal after work | the run lists the steps whose child it started and the searches it replaced |
| (10) the offer fits the range | the offer is 2 up to the window's last step, at most 5 |

**Fix round 2 (s749a), `:4661-4662`.** When the run has started no step's child and replaced no search, the stop after the claim's read gets main's marker `safety_start_blocked` and the stop's error text. The two readers (`:5289`, the poll; `:5824`, `--approve`) then leave the request pending; `--approve` exits 4.

## Switch off

**Unchanged.** s749a: 28 of 28 equal against s727a. s756a: 420 cases of its own (5 forms of "off", 12 events, 7 routes), each against HEAD plus B119 and against s727a: 0 differences in child commands, files, texts, log lines, output, exit code, search state and request. The control with the switch on differs in 66 of 84 cases. The 28 comparisons with the WATCHER before round A show equal behaviour for corresponding commands only: the old parser refuses `--take-over-window 12:34` with exit 2, round A accepts it and ignores it with the switch off (Beta's measurement).

## Tests

As s749a and s756a ran them, one test process at a time, on their trees. **Not rerun on the refit tree** (s798a runs no test); `tests/test_why_report_flags.py` is expected red there in `test_argv_builders_unchanged` until the two strings are decided ("Open for the lead"):

| File | s749a | s756a |
|---|---|---|
| `test_watcher_b109_round_a.py` | 139 passed | 139 passed |
| `test_watcher_b109_loopback.py` | 219 passed | 219 passed (four parts, one after the other) |
| `test_gate12_b109_round_a.py` | 41 passed | 41 passed |
| `test_attack_s467a_b143_b144.py`; `s478a` | 26; 27 passed, 1 expected failure | the same |
| `test_why_report_flags.py` | 32 passed | 32 passed |
| `attack5_s211a.py`; `attack6_s220a.py`; `attack6_aux_s220a.py` | 55 red, 37 passed; 28 red, 44 passed; 23 passed | the same; the 83 red names equal s727a's, and the failure text too except a run-time stamp and its digest in four (`attack_s756a/run_logs/reds_compare.txt`; the 83 by name: `KNOWN_REDS_83.txt`) |

**Owed on VM101:** `tests/test_loop_entry_replay.py` and `tests/test_loop_wiring.py`. The landing proof list names the rest (`PROOF_LIST_round_a.md`).

## Limits

All limits of `READY_round_a_r3.md` and of the Beta request stand word for word: L1 to L17, L20, N3 to N5, N7, and "One difference from the base". L11 is the process name (Beta's Q3, no objection). The rows that changed in r4 stand as r4 wrote them: L18 and L19 closed, N8, "Silent stop", the switch-off comparison, the ruling line (4478, 2026-12-22). r5 corrects L21 and L22 and adds L24, L25, N9 and N3a. Old and new text: `CHANGES_r5.md`.

- **L21 (corrected from s756a A1).** An approved request is used up although no child was started, when a step of the request is skipped as fresh and a safety halt is then seen at the top of the loop, before the next step. The request is archived as failed, `--approve` exits 1, and the approval must be given again. Measured by s756a, with the halt placed by a stand-in:

  | Skipped as fresh, then a halt | Loop-back on | Loop-back off | HEAD without the package |
  |---|---|---|---|
  | Step 0, request 0 to 3 | lost | lost | lost |
  | Step 2, request 2 to 3 | lost | lost | lost |
  | Steps 2 to 4, request 2 to 5 | lost | lost | lost |

  **L21 is on main today and does not need loop-back.** s727a has it too. The column "HEAD without the package" was run with loop-back off only. Cause, by reading: the check at the top of the loop (`:4609-4615`; `:4660-4666` on the refit tree, where item 45 made the check `self._safety_ok()`) gives the request the pending marker only `if not step_started` (`:4612`; `:4663` there), and `step_started` is set once the loop reaches a step (`:4642`), whether or not the step started a child. Evidence: `attack_s756a/run_logs/stops_new_loop1.txt`, `stops_new_loop0.txt`, `stops_main_loop0.txt`.

- **L22 (corrected from s756a N2): three forms.** The window's WATCHER died before judging its window, and a halt appears after the lookup. No step runs, and the request is archived as failed, in each of three forms: (a) the window's own survivors were enough but nothing judged it: the window is noted as failed and the top of the loop sees the halt; (b) too few survivors: no such note is written, and the request is still used up; (c) a failing safety check and no halt file: WATCHER writes the halt file and sends a CRITICAL text, and the request is used up. **L22 needs loop-back on.** Its code came with B109, which is on main. s756a did not run L22 on HEAD without the package.

- **L23.** A shutdown request after the lookup: no step runs, the request is archived as failed, and `--approve` exits 1. Left as it is, by the brief of s749a.

- **N3a (restates N3 of r3 for this route).** A Step 0 child that cannot be started also uses up the request: by run, exit 1, archived, halt file written (s756a). So "what is left" after fix round 2 is L21 to L25 and N3a, not "L21 to L23".

- **L24 (s756a A2, GAP): a step that ran can count as "nothing was done", and is then run twice.** "Work" is read from the step's answer: not `skipped`, not `blocked_by` (`:4646-4648`). After a child has run, that answer can be a JSON file that `_find_results` (`:3350`) picks up. Step 0 has no file of its own there, so it takes the newest `results/step0_*.json`, `results/*_results.json` or `results/results.json`. With a made-up `results/x_results.json` holding `"skipped": 2`, and the same with `"blocked_by": "x"`, s756a measured: Step 0's child ran, the halt came, the request stayed pending with exit 4, and the second dispatch ran Step 0 again. That is an approval used twice. s727a misread the same way, but archived the request, so nothing ran twice; main has no such list. **What is not known:** s756a had to make the file up. A text search of the code found no program that writes such a file into `results/`. The real `results/` folder was not looked at. **Needs loop-back on.** Possible fixes named by s756a, not built: state it as a limit, or let `run_step` say itself that it launched a child. Evidence: `attack_s756a/run_logs/stops_new_loop1.txt`, `stops_old_loop1.txt`.

- **L25 (s756a A3, GAP): three faults in the changed lines turn no behaviour test red and change what happens to an approval.** By run (s756a), against the 39 round A gates and the five B143 files:

  | Fault | Effect, by run | 39 round A gates | Five B143 files |
  |---|---|---|---|
  | X1: the marker is also set after a shutdown request | `--approve` gives 4 and pending instead of 1 and archived. L23 has no test on the approval routes | green | green |
  | X8: the work list outlives the run | a daemon that did one request archives the next stopped one, though nothing ran | green | green |
  | X11: a settled window counts as work | the request is archived; P8 says log notes are not work | green | green |
  | X7: the daemon never starts the request again | pending for ever in the same daemon | green | red (`s478a`) |
  | X9: a step whose child failed is not work | no effect found in s756a's three approval cases | green | green |

  X2 to X6, X10 and X12 turn a round A gate red. `test_attack_s467a_b143_b144.py` was red in every one of these runs only because the fault tree could not reach git; with git it passes 26 of 26 on the real file. `test_why_report_flags.py` pins the text of these lines, so an edit to them should turn it red; that was not run. The faults were not run against the loop-back file. The approval effects (X1, X8, X11) **need loop-back on**. Evidence: `attack_s756a/run_logs/faults_a.txt`, `faults_b143_files.txt`, `harm_*.txt`.

- **N9 (s756a N1, test mode only): the person is not told.** After the new stop the last text is "WATCHER auto-approved r1"; nothing says the request did not run. s727a sent "Pipeline failed". If the check fails only at that one read in every start, 8 cycles gave 8 starts and 8 "auto-approved" texts. Main's own check at the top of the loop does the same. s749a's delta note said this; r4 did not.

## The condition proposed in r4, and what it would not close

r4 proposed one condition at `:4612`: `if not step_started or (_lb and not any(_lb["work"].values())):`. It is not built and not tested, and it changes a line of B143. By reading only (s756a): `_lb` exists only when loop-back is on and the request's range includes Step 1 (`:4588-4594`). So it would close L21 for a skipped Step 0 with loop-back on, and L22. **It would not close L21 with loop-back off, nor any request that starts at Step 2 or later.** It would also carry L24 (A2) to the top of the loop. Both fix rounds are used; building any of this needs the owner's word (proof routine item 4: fix, or state as a limit).

## For the owner (one list, proof routine item 4)

Each to be fixed or stated as a limit; none is built:
1. L21: on main, needs no switch. Row B227.
2. L24 (A2), the approval effects of L25 (X1, X8, X11), and L22: they need loop-back on. Added to row B129's list "before switch-on" as items (15) to (17).
3. N9: a text to the person when an approved request did not run.

## Landing

Ready with the switch off after the lead's decision on the two strings ("Open for the lead") and the to-do edit remade on main after item 17. Landing record: s760a's folder `docs/drafts/b129_round_a_land_20261224/` as it is, and this folder, `docs/drafts/b129_round_a_refit_s798a/` (commands in `HAND_LANDING.md`, proof list in `PROOF_LIST_round_a.md`, both here). Reviews: Beta, `docs/exchange/from_beta/X-B129-ROUND-A_R1_BETA_REVIEW.md` (no LIVE objection to landing A-W with the switch off or A-G in either position); attacks by Claude agents that wrote none of it: s721a, s731a, s756a. Beta has not seen fix round 2, s756a's attack or this refit. What in Beta's review rested on the old launcher and WATCHER bytes: `REPORT_s798a.md`, section 6.

## Annex: the earlier limits, word for word

From the Beta request `docs/exchange/to_beta/X-B129-ROUND-A_R1_ALPHA_REVIEW_REQUEST_loopback_round_a.md`, section "Stated limits" (lines 182 to 207 there). L18 and L19 were closed by fix round 2 (r4); N8 and "Silent stop" were reworded by r4, whose text follows this list. Their `:line` citations are to the trees of those READYs.

- **L1** (s704a). Item 6 sees "scored" as soon as one seed of the window's interval has a scored row, also from an older search. A loop-back searches the same interval again, so a window that follows one can still be thrown away as before. Which search a row belongs to is round B (items 1, 2).
- **L2** (s704a). If Step 3 did run and scored none of the window's seeds, WATCHER now halts for a person, in this path only.
- **L3** (s704a). A step whose child could not be started at all counts as work, because `run_step` reports it like a failed child. Only a repeated Step 1 can reach a refusal after that. (s721a N3 and s727a N3 say the same.)
- **L4** (s704a; s716a: now for every window). A process that is in a later run holds its lock, so it still blocks its older window until that run ends.
- **L5** (s704a). With the switch on and no lock file possible, a full disk blocks as on the base. That is logged at the start of the run.
- **L6** (s704a). The descent of the real coordinator from WATCHER was read in the code and not run. s721a ran the witness against WATCHER's own Step child on a free port: pass; same port, another WATCHER pid: refused.
- **L7** (s716a). If an idle WATCHER starts a new run in the same instant as another start looks at its lock, both can take the window up. The ledger still lets only one of them open a new search. s721a: both run Step 3 of one window; no second search.
- **L8** (s716a). An idle WATCHER that could not make its lock file still blocks, as on the base. The refusal text names this case.
- **L9** (s716a). When the launcher gives up, its own WATCHER may still be alive. It is not stopped, as on main; it can bind later, and no fleet is released to it.
- **L10** (s716a). The witness looks twice and then the release starts. A coordinator that ends in that moment is not seen.
- **L11** (s727a's wording, after s721a N1). The name does not say which search. If the named process has moved on to a new window, that window is taken, provided the new search has the same PRNG and the same modes as this start. With others the start does not see that window: it takes nothing and is not refused. WATCHER does not check whether the named process is at work. See Q3.
- **L12** (as s721a ran it). An ordinary start beside a take-over: both write a note and both run Steps 3 to 5; no second search.
- **L13** (as s721a ran it). A read that fails after the note: the text says nothing was taken although the note is there; exit 3.
- **L14** (s719a, `R/s719a/READY_s719a.md`). "A take-over that cannot get the lock within 10 s is refused."
- **L15** (s727a). Without the option, a start from Steps 2 to 5 whose look-up fails still goes on, takes nothing and sends no text, as on the base. Only WATCHER's log has a line.
- **L16** (s727a). With the option, a failure after the look-up when no running WATCHER has the window does not refuse the run. It goes on and the window stays open, as before.
- **L17** (s727a, corrected by N6). A halt file that appears between the new read and the start of the Step 1 child is not seen until that step ends. The base has this gap before every step. When the window's own owner closes its window by halting, that halt cannot fall there. It can in one order, L20.
- **L18 (A1, s731a): an approved request is used up although nothing ran.** If the new read stops the run before any step has run, the request is archived as failed. A halt seen a moment earlier, at the top of the loop, leaves it pending. Approved request for Steps 1 to 3, no other WATCHER, halt after the first look: base and s719a run Step 1, archived as failed, exit 1; with the fix no step runs, and the request is still archived as failed, exit 1. Cause: the new stop (`:4657-4661`) does not set `safety_start_blocked`, which the callers read (`:5287`, `:5822`). The poll does the same and texts "Pipeline failed for approved request". Effect: the approval must be given again. No data is lost. s731a: "The halt must fall between two reads, so it is rare." Evidence: `R/attack2/logs/after_stop.txt`. See Q1.
- **L19 (A2, s731a): most of what the new read promises has no test.** Seven of s731a's ten faults in the changed lines turn no behaviour test red: F2 (the new read ignores a shutdown request), F3 (it ignores the disk and memory check), F4 (`blocked_by` is set after a shutdown request too), F5 (it happens only when the option was given), F6 (it comes before the refusal), F9 (it is left out when the search is complete), F10 (it throws away a window that must be judged). The code is right today, but a later change could undo it unseen. s731a calls F5 the most important. F6 and F10 were judged by reading. Evidence: `R/attack2/logs/faults_ten.txt`. See Q2.
- **L20 (N6, s731a).** If the owner passes its window between the first look and the claim and then halts at Step 6, after the new read, Step 1 starts beside that halt file; the base runs no step, because it halts on its older reading of the window. s731a: "That order of events is very unlikely." Evidence: `R/attack2/logs/owner_gap.txt`.
- **N4** (s721a, s727a). The text to the person says "the later steps have no recorded result"; "not scored" is only in WATCHER's log.
- **N5** (s721a, s727a). If the owner replaces its search between the first look and the claim, a start from Step 3 notes the closed old search and runs Steps 3 to 5 beside the owner without a word; a start from Step 1 halts. No second search is opened.
- **N7** (s731a). The log says "Safety halt detected" after a shutdown request (`:4658`). The rest of the line names the shutdown. Exit code 0 and no `blocked_by`, as on the base.
- **N8** (s731a). A complete search with a halt in that instant now exits 1. The base stops cleanly with 0. No step runs in either case.
- **Silent stop** (s727a, `DELTA_FOR_ATTACK.md` place 2; s731a section 2). The new stop writes no line in the decision log and sends no text. With too little disk or memory between the reads: no step, exit 1, no halt file, no text to a person; the base is as silent, after Step 1.
- **One difference from the base** (s727a). When the new read stops a start, the base would also have noted the window as failed; here the halt has already closed it, so no new note is written.

From `READY_round_a_r3.md`, "Limits":

- **N3.** A step whose child could not be started also counts as work done.

From r4 (`fix2/READY_round_a_r4.md`, "Limits that changed"), word for word:

| Limit | Old | New |
|---|---|---|
| L18 (A1) | An approved request is used up although nothing ran, when the new read stops the run before any step | Closed for the new read. What is left is L21 to L23 |
| L19 (A2) | Seven of s731a's ten faults turn no behaviour test red | Closed: all seven turn a test red |
| N8 | A complete search with a halt in that instant exits 1; the base stops cleanly with 0 | The direct command: the same. `--approve`: exit 4, and the request stays pending |
| Silent stop | The new stop writes no line in the decision log and sends no text | The same, but `--approve` now prints the reason and "The request stays pending." |
| Switch-off comparison | "All equal", WATCHER equals the base | Equal for corresponding commands; four of the 28 give the name only to the new parser |
| Approval of P1 to P11 | ruling line 4476, 2026-12-23 | ruling line 4478, 2026-12-22 |

In the row L18 above, "What is left is L21 to L23" is r4's text, kept as a record; r5 corrects it under N3a.

## Open for the lead (s798a)

**Decided by the lead, 2026-12-24 2:18 PM: the two strings follow the refit.** The change is in `package_A-S_s798a.diff`; `tests/test_why_report_flags.py` then has sha256 `bee74017418c6fd8689f7c65d43fe135b17c1b9404af5bc9299af3753bae7c38`, the value named below. The text below is s798a's, as he wrote it.

**Two strings of round A's own test.** `tests/test_why_report_flags.py` keeps round A's hunks of `agents/watcher_agent.py` word for word (`B109_ROUND_A_HUNKS`) and undoes them in `test_argv_builders_unchanged`; `_b109_round_a_undo` asserts that each hunk, with its context, is found once. Recorded hunk 7 still carries its old trailing context, lines 1353-1354 of the file on the refit tree:

    '     def _loopback_log_unwritable(self, step, err):',
    '         """A file WATCHER needs (the decision log, the history) cannot be written, or another system',

On the refit tree those two lines follow `_loopback_refuse_start` no longer; `_safety_ok` does. s798a's own text check (`EMBEDDED_CHECK.txt`) finds hunk 7 zero times, so the assert is expected to fire. With the two strings changed to

    '     def _safety_ok(self):',
    '         if configured_halt():',

all 22 recorded hunks are found once and the undo gives item 45's WATCHER byte for byte. That changes two added lines of the package, so s798a wrote no diff for it. Choices: take the two strings (file sha256 `bee74017...`; renew `landing_sha256.txt` and `SHA256SUMS`), or land as delivered and state the red.

## What changed from r5 (old and new)

See `CHANGES_r6.md` in this folder: each sentence of r5 that changed, word for word, with the new one.
