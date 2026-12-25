## Prior record

**Searches run** at `231006a`: `grep -rlE -- "<term>" S`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` covers the requests).

| Term | Files |
|---|---|
| `safety_start_blocked` | Alpha request and Beta review of X-B129-ROUND-A R1 |
| `loopback_stopped` | the same Alpha request |
| `before the first step\|pre-step halt` | the same Beta review |
| `stays pending\|approval pending` | those two, and the Alpha request of X-B109-LIMITS R1 |
| `X-B129-ROUND-A` | those two, `DEFERRED.md`, `LEDGER.md` |
| `L21\|L22` | five X-ITEM6-PLAN files, from their names another subject; text not read |
| `s749a\|s756a` | none |
| `skipped step\|step was skipped\|freshness.*(approval\|halt)` | `TODO_CONSOLIDATED.md`, X-ITEM6-PLAN R1 review and R2 request, X-DESIGN-1219 R1 review; the matching text was not read |
| `_find_results` | the WATCHER KPI proposals and ruling, audits of chapters 4, 5 and 7; text not read |

**Read:** Beta's review; `fix2/` READY, delta note and delta; `docs/drafts/b143_b144_landing_20261222/READY_s527a.md:100-120,172-184`; `round_a/prev/points/OWNER_POINTS.md` (P1 to P11); the limits in `request/READY_round_a_r3.md`. In `round_a/attack1` and `attack2` I only searched for "skipped" and "results file", and read s731a's fault runner.

| Item | Label |
|---|---|
| A1: approvals are also lost after a skipped Step 2 to 5, and with loop-back off | NEW as measured cases. L21 (s749a) records only a skipped Step 0. B143's table has "halt after a step: exit 1" and does not mention skipped steps |
| A2: a step that ran can be counted as "not run" | NEW |
| A3: three faults that no behaviour test catches | NEW |
| N1: the person gets no text that the request was not run | ALREADY RECORDED in part: READY "Silent stop"; delta note, row 2 |
| N2: L22 describes one of its three forms | NEW |
| N3: the READY's base is no longer main | NEW |
| L21, L22, L23; N3 of `READY_round_a_r3.md` (a child that cannot start counts as work) | ALREADY RECORDED; run again here |

CHANGES A RULING: none. **Not searched:** VM101's live files, SER8, the rigs, the private repository, `logs/`, the owner's ruling file, project files outside the repository.

# s756a: attack on round A, fix round 2

**The fix does what it says: a safety halt just before Step 1 leaves the request pending, and one later dispatch does the work once. I found no BREAK. With the switch off nothing changed. Two things in the READY need correcting: L21 is wider than written, and the one-condition change would not close all of it.**

BREAK 0, GAP 3, NIT 3. Base 231006a, main 231006a (the worktree's HEAD; main itself was not read). `sha256sum -c --quiet SHA256SUMS_lead`: 333 of 333 OK. STOPPED-MEMORY: none (highest peak 201,404 kB). No read or command was refused.

The tree: HEAD, B119's four diffs, then A-W and A-G of s749a. It equals s727a's tree plus the delta byte for byte, and the 11 hashes in `fix2/logs/apply_checks.txt` match.

## Findings

### A1 (GAP): L21 is too narrow, and the proposed condition would not close it
The READY says: Step 0 is skipped and the halt is seen before Step 1. By run, the request is also archived as failed, with no child started:

| Skipped as fresh, then a halt | Loop-back on | Loop-back off | HEAD without the package |
|---|---|---|---|
| Step 0, request 0 to 3 | lost | lost | lost |
| Step 2, request 2 to 3 | lost | lost | lost |
| Steps 2 to 4, request 2 to 5 | lost | lost | lost |

- **L21 is on main today and does not need loop-back.** s727a has it too. HEAD was run with loop-back off only.
- **L22 needs loop-back on.** Its code came with B109, which is on main. I did not run L22 on HEAD without the package.
- **The condition in the READY, by reading only:** `_lb` exists only when loop-back is on and the request's range includes Step 1 (`agents/watcher_agent.py:4588-4594`). So it would close L21 for a skipped Step 0 with loop-back on, and L22. It would not close L21 with loop-back off, nor any request that starts at Step 2 or later. It would also carry A2 to the top of the loop.
- **"What is left is L21 to L23"** leaves out N3 of the third READY: a Step 0 child that cannot be started also uses up the request (run: exit 1, archived, halt file written).

Smallest action: correct the text of L21 and of the proposal. Evidence: `logs/stops_new_loop1.txt`, `stops_new_loop0.txt`, `stops_main_loop0.txt`.

### A2 (GAP): a step that ran can count as "nothing was done", and is then run twice
"Work" is read from the step's answer: not `skipped`, not `blocked_by` (`:4646-4648`). After a child has run, that answer can be a JSON file that `_find_results` picks up. Step 0 has no file of its own there, so it takes the newest `results/step0_*.json`, `results/*_results.json` or `results/results.json`.

With a made-up `results/x_results.json` holding `"skipped": 2`, and the same with `"blocked_by": "x"`: Step 0's child ran, the halt came, the request stayed pending with exit 4, and the second dispatch ran Step 0 again.

- **s727a:** the same misreading, but the request was archived, so nothing ran twice. Main has no such list.
- **Why not a BREAK:** by the letter of the brief this is an approval used twice. But I had to make the file up. A text search of the code found no program that writes such a file into `results/`. I did not look into the real folder. The lead may class it otherwise.

Smallest action: state it as a limit, or let `run_step` say itself that it launched a child. Evidence: `logs/stops_new_loop1.txt`, `stops_old_loop1.txt`.

### A3 (GAP): three of my 12 faults turn no behaviour test red and change what happens to an approval

| Fault | Effect, by run | 39 round A gates | Five B143 files |
|---|---|---|---|
| X1: the marker is also set after a shutdown request | `--approve` gives 4 and pending instead of 1 and archived. L23 has no test on the approval routes | green | green |
| X8: the work list outlives the run | A daemon that did one request archives the next stopped one, though nothing ran | green | green |
| X11: a settled window counts as work | The request is archived; P8 says log notes are not work | green | green |
| X7: the daemon never starts the request again | Pending for ever in the same daemon | green | red (`s478a`) |
| X9: a step whose child failed is not work | No effect found in my three approval cases | green | green |
| X2 to X6, X10, X12 | | red | not run |

`test_attack_s467a_b143_b144.py` was red in every one of these runs only because my fault tree could not reach git; with git it passes 26 of 26 on the real file. `test_why_report_flags.py` pins the text of these lines, so an edit to them should turn it red; I did not run that. I did not run these faults against the loop-back file. Evidence: `logs/faults_a.txt`, `faults_b143_files.txt`, `harm_*.txt`.

### NITs
- **N1. The person is not told (test mode only).** The last text is "WATCHER auto-approved r1"; nothing says it did not run. s727a sent "Pipeline failed". If the check fails only at that one read in every start, 8 cycles gave 8 starts and 8 "auto-approved" texts. Main's own check at the top of the loop does the same. The delta note says this, the READY does not.
- **N2. L22 has three forms.** "The window is noted as failed" is true only if its own survivors were enough but nothing judged it. With too few survivors no such note is written. With a failing check and no halt file, WATCHER writes the halt file and sends a CRITICAL text. All three use up the request.
- **N3. The READY's base is `c7f34e3`; HEAD is `231006a`.** Outside `docs/drafts`, four files changed in between: `CLAUDE.md`, the to-do list, `utils/dataset_release.py` and its test. The diffs apply unchanged.

## The seven points of the brief

**1. The delta note.** Rows 1, 2, 3 and 6: confirmed, with A1, A2 and N1. Rows 4 and 5: the 139 tests pass, including s731a's seven faults. Row 7: `test_why_report_flags.py` passes; I did not run `regen_hunks.py`.

**2. A run that did something and says nothing was done.** Each on `--approve` and the poll:

| Before the stop | Request | Second dispatch |
|---|---|---|
| Dead WATCHER's window settled in this run | pending | Steps 1 to 3 once; no second settle line |
| Dead WATCHER's window, Step 1 had published nothing | pending | Steps 1 to 3 once |
| Window judged as failing (L22, three forms) | archived | none |
| Window taken over by a start at Step 2, check false at the top (main's marker) | pending | Steps 2 and 3 once; no second take-over line |
| Step 0 skipped by the real freshness branch | pending | a second "proceed" line for Step 0. My retry had Step 0 stale, so it ran Steps 0 to 3, each once |
| Step 0's child cannot be started | archived | none |
| Step 0 ran, odd results file | pending | **Step 0 twice (A2)** |

A log line for a settled or taken-over window does not count as work under P8, so "pending" is right there.

**3. Pending for ever.** The real `run_daemon`, 8 cycles:
- A halt file or failing check that stays: one start, then the daemon pauses. The request waits, with no time limit, as on main.
- Lifted in cycle 4: started once more, done once.
- A complete search: after the halt is lifted it is archived as failed, with a failure text; no step runs.
- Production mode: the daemon starts nothing and sends one "PENDING APPROVAL" text.

**4. L21 and L22:** A1 and N2.

**5. Switch off: unchanged.** 420 cases of my own (5 forms of "off", 12 events, 7 routes), each against HEAD plus B119 and against s727a: 0 differences in child commands, files, texts, log lines, output, exit code, search state and request. Control, switch on: 66 of 84 cases differ from HEAD plus B119, so the comparison sees differences. No case halts right after the look, so with the switch on s749a equals s727a in all 84.

**6. Tests:** A3 for the faults. The 83 reds (55 and 28) have the same names as on s727a's tree. The failure text is the same, except for a run-time stamp and its digest in four of them (`logs/reds_compare.txt`).

**7. The READY against Beta's review.** Beta's Q1 list is met: marker and error passed on, failure path kept after work, direct exit 1 kept, shutdown separate, pending state, no failure notice, one retry. Q2's seven cases are there. Q3, N4, the ruling line 4478 and the 28-case wording follow Beta. "Only `docs/exchange/` changed" between `b7c5e93` and `c7f34e3` is true. To correct: L21, L22, the proposed condition, "what is left is L21 to L23", and the base.

## Tests run on this tree

| File | Result |
|---|---|
| `test_watcher_b109_round_a.py` | 139 passed |
| `test_watcher_b109_loopback.py` | 219 passed (four parts, one after the other) |
| `test_gate12_b109_round_a.py` | 41 passed |
| `test_attack_s467a_b143_b144.py`; `s478a` | 26 passed; 27 passed, 1 expected failure |
| `test_why_report_flags.py` | 32 passed |
| `attack5_s211a.py`; `attack6_s220a.py`; `attack6_aux_s220a.py` | 55 red, 37 passed; 28 red, 44 passed; 23 passed |

## What the lead should know about how I worked

- **One file I ran does not fit the path rule strictly.** `attack6_s220a.py:283-290` reads every tracked file under 5 MB outside `docs/` and `tests/` in my archive tree, to look for the words "take-over". That includes tracked CSV and NPZ files and `agents/data/fingerprint_registry.db`. My path search did not show it, and I read that test only as I started the file. It prints file names only on a hit. The brief asked for this file's reds.
- Some old tests read earlier versions with `git show` or `git ls-files`. They got this worktree's git folder through `GIT_DIR`, read only; the test trees held no `.git`.
- The halts in my probes are placed by stand-ins, as in Beta's and s749a's. They show what can happen, not how often.
- Not run: `test_loop_entry_replay.py`, `test_loop_wiring.py`, B119's own files, the B35 files.
- Scratch was one folder, `/tmp/s756a.dBsi`, removed at the end. `probes/run.sh`, `part.sh` and `mut.py` need it to be rebuilt.

## Landing

Ready after B119, with the switch off, once the READY's text is corrected. A1 is on main already. A2 and the approval effects in A3 need loop-back on, so they are worth settling before it is switched on.
