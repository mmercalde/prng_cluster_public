STOPPED-MEMORY: `tests/test_discovery_boundary.py` was killed at the 4 GB limit, once on each tree (peak 4.0 GB; the job's memory counter shows the kills). Its 28 gates had finished; its planted-fault part had not. I did not run it again.

# l157a: attack on items 43 and 35 as one package (lu43)

Base `376c101` (first command printed `376c101`). I wrote none of the package.
Result: **1 BREAK, 8 GAP, 2 NIT. Not ready for Gemini, and not ready to land ON.**

- **The function works.** A failed window is followed by exactly one next search, up to 3, then a halt. That held in every kill, stop and two-start test. Both BREAKs of the attack before are fixed.
- **What stops it:** a full run after a new draw now predicts from the old draws without telling him (BREAK 1), and three suites that cover the changed files have gates that are red only with the package (GAP 1).

Nothing here measures hit rate. W = `agents/watcher_agent.py` with the package applied. "Main" = the same file on the base.

## Prior record

Searches (this worktree). S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`

| Command | Result |
|---|---|
| `grep -rlE 'step1_loopback\|X-B109-LIMITS\|round B\|B175' S` | 20 files; I read names only, apart from the to-do list |
| `grep -rnE 'next search\|used up\|search complete\|SEARCH_COMPLETE' S` | nothing that decides what follows a finished range |
| `grep B109, B129, B175` in `docs/TODO_CONSOLIDATED.md` | row B175 in full; long parts of B109 and B129, not all |
| `ls docs/drafts` for the item names | three older B109/B129 folders |

| Item | Label |
|---|---|
| BREAK 1, old draws up to Step 6 | NEW as a finding. That a search keeps its own dataset version is item 43's design |
| GAP 1 to 5 | NEW |
| GAP 6, faults not caught | NEW |
| GAP 7, an ordinary stop needs a person | ALREADY RECORDED: row B109, owner 2026-12-10 10:50, "keep the halt for now. Revisit after B109 has run unattended." Not in the READY |
| GAP 8, a text sent twice | ALREADY RECORDED: READY "Limits", `READ_l149a.md` GAP 5 |
| CHANGES A RULING | none proposed |

Not searched: VM101, SER8, the rigs, `logs/` with the owner's ruling file, the private repository.

## What I could not do

- **No full list of what starts WATCHER.** One combined search (callers of the pipeline, readers of the policy, command flags) was refused by the permission rules. I did not repeat it another way. Point 3 covers the routes I could run.
- **Practice and replay were not run.**
- **Not run:** `tests/test_step1_search_record_stage1.py` (line 152 uses the repository's own dataset), `tests/test_watcher_fixes_r14_r15_r17_b21.py` (line 116 reads a stored real pointer), `tests/test_why_report_auto.py` (needs an output argument), `tests/test_flag_model_binding.py`, `tests/test_gate12_b109_round_a.py`, `tests/test_watcher_llm_integration.py`, `tests/test_s172_run4_routing_patch.py`, `tests/run4_prelaunch_provenance_check.py`, the loop and practice suites, and the rest of the landing proof.

## BREAK

**1. A full run after a new draw predicts from the old draws, and nobody is told.** W:1652, W:3197, W:5146.
Run: `test_new_draw_after_the_search_was_opened`, `test_is_he_told_that_the_draws_are_old`. A search was opened on draws V1; then V2 with one more draw was published; then a start from Step 1 to 6.

| | Main | Package as shipped |
|---|---|---|
| Start | refuses Step 1 (dataset differs), halts, sends a CRITICAL text | runs Steps 1 to 6 |
| Draws in Step 1 and Step 6 | none | **V1 in both** |
| What he is told | the refusal | no text, nothing printed; two INFO lines name the V1 file, none says a newer one exists |

- The switch sets the pin for the whole run, so Step 6 uses the search's version too. A next-draw pool then leaves out every draw published since the search was opened.
- It lasts as long as the search. Only a loop-back or a search he opens moves to the newest draws.
- Keeping one version for the search itself is meant. The effect on Step 6 is not in the READY.
- Not measured: the real Step 6 program. I saw the file WATCHER hands to it, not what it writes.
- Effect on hit rate: not known. The test would be pools from V1 against pools from V2 on the same later draws.

## GAP

1. **Suites that pass on main are red with the package.** They run in the repository folder and read the shipped policy, or compare source text.

   | Suite | Red only with the package |
   |---|---|
   | `tests/test_watcher_safety_repairs.py` | R1-B |
   | `tests/test_watcher_followup_repairs.py` | F1-A, F1-B, F1-C, F1-E |
   | `tests/test_discovery_boundary.py` | G-NONSCREEN (`window_optimizer.py` text) |

   In the first two, WATCHER now looks up the dataset pointer before the step that the test replaces. On a tree with a real pointer and database they would read those. The READY names two suites it left out; the first two in this table are not among them.
2. **The new test file fails by itself.** `python3 -m pytest tests/test_b175_step1_child_manifest.py`: 9 failed, 3 errors, 76 passed. It imports `test_watcher_b109_loopback` without adding `tests/` to the path. With `PYTHONPATH=tests`: 88 passed.
3. **A run meant as a single one starts up to three more searches.** With `--end-step 1`, one chunk, one trial and his seven pins, main runs Step 1 once. The package runs it four times: his search is closed and three searches without pins follow. There is no option to turn it off for one run. Setting `mode` to `off` during a run does not stop that run.
4. **A search whose range is used up by a passing window gets no next search.** The next start stops cleanly, with no text. Main does the same. If the last window fails, the next search is opened. The READY does not say this, though the item's title says "a search that ends".
5. **A database that stays busy ends the run, and he is not told why.** W:4762, W:4933. The old halt is gone and the window is kept, which is right. But a direct run sends no text. An approved request is used up as `failed_by_watcher`, its text gives no reason, and the next poll does not go on. The next search then waits for a start that nobody makes.
6. **15 of 23 planted faults are not caught** (point 11). Those that matter most: his pins stay on after a restart, the next search starts at the range's beginning, only the newest missed text is made up for.
7. **After an ordinary stop or kill the next start halts for a person.** A stop in Steps 1 to 4 (or a kill in Step 5) of a good window, then the same command: the package halts with a CRITICAL text; main runs on. Recorded as the owner's choice, now live on every run.
8. **A text can come more than once.** Killed right after the text, twice: he got the same one three times.

## NIT

1. If the sender was down for several searches, the late texts arrive newest first (3 of 3, 2 of 3, 1 of 3).
2. The close-only branch (W:1487) still runs only in tests, and its second look for a stop has no test (P22).

## Points 1 and 2: the findings before this one, run again

| Finding | Now | By |
|---|---|---|
| Attack BREAK 1, stop when the wait runs out | fixed, halt file and SIGTERM; his halt text stays | `test_stop_in_wait` (old probe); pinned route: `test_database_wait_resumes` |
| Attack BREAK 2, unscored window counted as passed | fixed: no pass recorded, 3 of 3 stays used | `test_skipped_step3_then_a_pass` |
| Attack GAP 1, killed before the link | not fixed, stated | old probe |
| Attack GAP 2, he is not told | fixed | `test_is_he_told`, 3 of 3 |
| Attack GAP 3, look and use are two reads | not fixed, stated | old probe |
| Attack GAP 4, Step 5 that trained nothing | not fixed, stated | old probe |
| Attack GAP 5, take-over dropped with retries | not fixed, stated | old probe |
| Attack GAP 6, health line not seen by the test | fixed | gate on F19 |
| Attack GAP 7, five faults | fixed: F01, F04, F07, F15, F18 are in the suite | round B faults, 66 passed |
| Attack GAP 8, shorter run's window | not fixed, stated | old probe |
| Read GAP 1, stop on the automatic route | fixed | `test_database_wait_resumes` |
| Read GAP 2, text lost after a stop | fixed | `test_notice_after_committed_stop` |
| Read GAP 3, no "n of limit" | fixed: "loop-back 1 of 3" | `test_the_text_he_gets` |
| Read GAP 4, only a command flag | fixed: read from the policy; this is also what causes BREAK 1 | `test_restart_without_the_flag` |
| Read GAP 5, a started sender counts as told | not fixed, stated | reading |
| Read GAP 6, faults not in the repository | changed: one was added; see point 11 | P22 |

Old probes: 62 of 62, 46 of 46, 26 of 30. The 4 red ones compare the shipped policy, which is now ON.

## Point 3: what an ordinary run does now, shipped files on both sides

| Start | Main | Package |
|---|---|---|
| Steps 1 to 3, Step 1 keeps too few | goes on, success | up to 3 next searches, then a halt |
| Step 1 only | success | the same loop |
| Steps 0 to 1 | success | the same loop |
| Steps 1 to 5, every model fails | halt | up to 3 next searches, then a halt |
| Start at Step 2, 3 or 5 | the same on both | the same on both |
| Approved request, by command or by the poll | done | the same loop, then `failed` |
| Poll in test mode | done | **also loops: a test run is not spared** |
| His pinned single window | one run | three more searches without his pins |

- **The limit that holds:** 3 for each chain, across restarts. After the limit each new start runs one window and halts again. A Step 5 pass or a search he opens sets it back to 0.
- **Off for good:** `mode` to `off` in `watcher_policies.json`, from the next run on. **Off for one run:** not possible, except by a start after Step 1.
- `--dry-run` was not tested. I found no code in the pipeline run itself that treats a dry run differently.

## Point 4: the long walk, shipped settings, real dataset check

| Step | Searches opened | Used | End |
|---|---|---|---|
| Four windows fail in one run | 3 | 3 | halt |
| He clears it, the next fails | 0 | 3 | halt |
| The next passes Step 5 | 0 | 0 | success |
| The next fails, then one passes | 1 | 0 | success |

- Each ended search told once, with "loop-back n of 3".
- **Kills around the opening:** six places, each twice. Always 3 searches, one open, halt at the limit.
- **Two starts at once:** 16 times, one next search each time. The loser wrote a halt file in 1 of 16; main with the switch on did so in 1 of 12, so it is not new.
- **Stop or kill at Steps 1 to 5:** never two open searches. See GAP 7 for who must restart it.

## Point 5: the first start after the landing

| State of the machine | Package | Main |
|---|---|---|
| Old search, same draws | runs | runs |
| Old search, a newer draw published | **runs on the old draws** | refuses and halts |
| Old search, its file gone | halts, names it | halts |
| Old search finished; no search; no database | clean stop, no text | the same |
| Old failure note, old log lines, a torn line | runs | runs |
| A loop-back search from before the package | tells it once more, runs | runs |

## Points 6 and 9: off is off

- With `mode` off: 12 of 12 routes equal (commands, texts, log lines, output, exit); with the older probes 18 of 18 and 24 of 24; the package's own comparisons pass.
- A restart without the flag keeps the successor's settings (4 trials) and the child's check.
- **With the shipped settings it is not the same as main.** That is the purpose; the unplanned part is BREAK 1.
- The pin follows `mode`: `step1_manifest_pin` false leaves the loop on. A wrong value turns the whole loop off with an ERROR line.

## Point 7: the changed tests

None weaker without a reason. Each changed file has as many tests as on main and at least as many asserts.
- The shipped-policy test now asks for `on`; it had to change.
- Two cases changed their answer from "loop" to "halt": a hand run whose Step 3 file lacks some of the window's survivors (`tests/test_watcher_b109_loopback.py`, `short_at_step3`; `tests/test_watcher_b109_round_a.py`, 59 dropped). That follows from round B's rule.

## Points 8 and 11: planted faults

23 faults, none from the package's list, against its behaviour tests. Tests that compare source text were left out, since any edit turns them red. The faults not caught were also run against the two older files, except P22.

| Fault | Result |
|---|---|
| P02 marked as told though the sender did not start | caught: `test_watcher_entry_follows_ended_searches_to_limit` |
| P03 one notice silences all later ones | caught: the same test |
| P10 old BREAK 2 put back | caught: `test_skipped_step3_cannot_reset_limit` |
| P14 next search on the old freeze | caught: `test_successor_uses_the_new_release_in_the_same_process` |
| P16 the version's bytes not checked | caught: `test_restart_refuses_invalid_search_version` |
| P19 the child does not check the bytes | caught: `test_child_refuses_unusable_pin` |
| P21 a wait that runs out halts again | caught: `test_database_wait_resumes` |
| P23 the child is not told to check | caught: `test_stable_handoff_and_applied_argv` |
| P01 a sender that could not start counts as told | **not caught** |
| P04 only the newest missed text is made up for | **not caught** |
| P05 the pin stays on after the run | **not caught** |
| P06 the pin also in runs that start later | **not caught** |
| P07 a text value for the pin accepted | **not caught** |
| P08 database busy before Step 1, stop not seen | **not caught** |
| P09 every database error counts as busy | **not caught** |
| P15 his pins stay after a restart | **not caught** |
| P17 next search starts at the range's beginning | **not caught** |
| P18 finished search, reason lost | **not caught** |
| P20 a named old version stays after a restart | **not caught** |
| P11, P12 Step 3's count kept | not caught; by reading each covers the other |
| P13 settings not carried over | not caught; by reading they are loaded again at Step 1 |
| P22 close-only path | not caught; only tests reach it |

The code itself does the right thing for P04, P07, P09 and P17 by my own probes.

## Point 10: the withdrawn test

None. The search for the four phrases in the added lines finds nothing.

## Point 12: is the READY true as worded?

True by my runs: it applies on this base and the hashes of all ten files match; 149, 139, 219, 32, 26 and 61 tests pass; stop and timeout; pass accounting; the notice; the persistent setting.

| Sentence | Why not |
|---|---|
| "The integrated Step 1 path has no known technical blocker" | BREAK 1, GAP 1, GAP 2 |
| the command for `test_b175_step1_child_manifest.py`, "Exit 0. 88 passed" | only with `tests/` on the path |
| "Two forbidden suites reference these files" | more do, and two of those are red |

**Left open:**
- W:5146, W:3197: the pin covers Step 6 (BREAK 1).
- W:4762, W:4933: a busy database, no text, request used up.
- W:3360: a finished range, no next search, no text.
- W:5116: the switch is read once per run, no way out for one run.
- W:4973: late texts in the wrong order.
- `tests/test_b175_step1_child_manifest.py:1174`: import without the path.
- The six stated limits in the READY.

## Point 13: the smallest part that does the job

| Hunk | Needed | Why |
|---|---|---|
| Policy `mode: on`, `step1_manifest_pin` read from the policy | yes | the order: it lands ON |
| `_locked_followup_params`, the automatic open | yes | the next search |
| `_loopback_check_after_db_wait`, `_loopback_db_busy`, deferred end | yes | old BREAK 1 |
| `verify_scores`, `step3_counted` | yes | old BREAK 2 |
| `_loopback_replay_notices`, `_report_ended_search` | yes | he is told |
| Round B's count, link, late pass and settle hunks | yes | as the attack before found |
| Successor settings loaded again at Step 1 | yes | restart without the flag |
| Search version for Step 1 and the child's check | yes | item 43 and row B175 |
| Search version for the later steps' dataset (W:3038, W:3183, W:3197) | not for this requirement | the source of BREAK 1 |
| Close-only branch, closed-notice look, manual command text | no | only tests reach it |
| `--step1-manifest-pin` flag | no | the policy does it now |
| Ledger: link lookup, reason of a finished search | yes | whose count it is; what he is told |

## What TFM can do now that it could not do before

With this package WATCHER goes on by itself after a failed window: it opens the next search on the newest draws, up to three times, across kills and restarts, and tells him. It does not go on by itself after a range is used up, after an ordinary stop, or after a busy database.

## How it was run

- Two trees in one temporary folder, `/tmp/l157a_JM8glV`; test files one at a time, two threads. Highest peak of the finished files: 0.21 GB.
- Fixed paths: the files I ran make their data in pytest's or `tempfile`'s folders (`test_b175_step1_child_manifest.py:26-52` publishes made-up versions there). The three suites of GAP 1 run in the tree itself, which holds no pointer and no search database.
- `test_preflight_cleanup_r1_fixes.py` is red the same way on both trees (this machine's name), and so are two tests of `test_watcher_applied_record.py`.
- Some tests ask git for old versions. For those `GIT_DIR` pointed at this worktree, for reading.
- One rig error of mine: my first run of the walk halted because my temporary root lacked `agent_manifests`. Fixed and run again; the tables use the second run.
- Clean-up: `/tmp/l157a_JM8glV`, with both trees and all scratch files, was removed at the end. I touched no folder of another job. Nothing was committed, staged or pushed.

Files: `probes/` (what I wrote), `logs/` (facts, one JSON line each, and the fault lists).
