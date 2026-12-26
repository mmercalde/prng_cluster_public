# M1 items 43 and 35: ready to land, switched ON

Base: `c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1` (main) with items 26, the join, 27, 19 and 4 beneath, in that order; the finisher writes the full sha of main at the landing here: 201b9dcb555fb9a49226a49e25a63bc3b00ef279.
**The package is now `66d0da86…`** (13 files, l221a). It is l210a's (`c5cc01b8…`) with the "Next" line corrected and l218a's GAP-1, NIT-1 and NIT-2 closed; three files differ (W, T and `tests/test_why_report_flags.py`). l210a's is s866a's (`45b31c63…`) with l208a's correction (a corrected history is also refused when the published pointer could not be read at the start), the record in `tests/test_why_report_flags.py` that goes with it, and two corrected tests: `tests/test_step1_random_screen.py` and `tests/test_s172_run4_routing_patch.py`. l210a changed no program.
Proof and scratch folders: none kept (`/tmp/s855a_t` and s866a's scratch, l210a's and l221a's, removed).
W is `agents/watcher_agent.py` with the package; the line numbers here are those of this package.

## Prior record

**Searches** (s855a): `grep -nE '^\| *(B109|B129|B175|B210) / '` and `grep -niE 'item 43|item 35|items 43'` in `docs/TODO_CONSOLIDATED.md`; `docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md:90-150`; item 59's landing set; the request, the review and all builders' and readers' papers of this package, in full or by search. I did not search the rest of the record set again: the request (its S1 to S6) and `READY_l179a.md` hold those searches.

| Item | Label |
|---|---|
| The next search by itself, at most 3; the child's check; the old Step 2 pin | ALREADY RECORDED: rows B109, B129, B175, B210 |
| It lands ON | CHANGES A RULING (B109, 2026-12-11, "The switch stays off"), by the owner's word of 2026-12-24 as `READY_l161a.md` gives it |
| A used-up range gets a next search | CHANGES A RULING (`docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:217-219`), same source |
| The child no longer reads the pointer afresh | CHANGES A RULING (B175, 2026-12-19), by the owner's words of 2026-12-25, 6:09 PM (`--b175-words B175_WORDS.txt`) |
| A corrected draw history stops an open search | ALREADY RECORDED: main does it today, and his condition "dataset validity protections remain in force" keeps it |
| B129 (11)(a) holds only on the older sieve route | NEW |
| After a corrected history the text names Step 1 | ALREADY RECORDED (`READ_l218a.md`, section 3); the advisor, 2026-12-25, 10:38 PM: "yes, into the package" |
| The same while the version is not compared yet | ALREADY RECORDED (`READ_l218a.md`, GAP-1); closed by l221a |
| The text on a window that an earlier WATCHER left unjudged also names Step 2 then | NEW (l221a); closed with GAP-1 |

**Not searched:** `logs/` with the ruling files, VM101, SER8, the rigs, the private repository.

## What TFM can do now

- **It goes on to the next search by itself** when a window has failed (too few own survivors at Step 1 or 3, or every model family failed at Step 5) or when a search has used up its range. The next search takes the newest draws.
- **It counts.** At most three next searches in a chain, also across restarts. If the window after the third fails too, WATCHER halts and sends a text. A window that passes Step 5, or a search he opens, starts the count again.
- **Step 1 uses exactly the dataset version that WATCHER froze.** A search finishes on the version it was opened on. Steps 2 to 5 read that search's draws (the two history files Step 1 split from them); only Step 6 uses the version that was the newest when the run began.
- **A corrected draw history stops the search** (`STEP1_SEARCH_VERSION_CORRECTED`). An ordinary new draw does not. This also holds when the published pointer cannot be read at the start: Step 1 finishes on the search's own version, and the first later step that can read the pointer refuses the corrected history (W:1681-1699, W:1730-1733).
- **An old Step 2 result cannot pass for a new one** after a read error (row B210, closed).

- **A halt names a start that works.** After a corrected history, and while this run could not yet compare its search's version with the published one, the text and the printed block name Step 1 (W:1702-1708, used at W:2751, W:2817 and W:4954; T `test_halt_for_a_corrected_history_names_step_1`, `test_a_run_forgets_its_search_and_an_unjudged_window_names_its_start`). Every other halt names its own step as before. No step is refused or allowed differently.

**It lands ON.** Off: `step1_loopback.mode` to `"off"` in `watcher_policies.json:229`. There is no option for a single run. A run that ends before Step 5 never opens a next search.

## The owner's six conditions (2026-12-25, 6:09 PM)

W = `agents/watcher_agent.py`, O = `window_optimizer.py`, T = `tests/test_b175_step1_child_manifest.py`. From s864a's `CONDITIONS.md`, with condition 4 as s866a and l208a built it.

| # | Condition | Line | Test | Holds |
|---|---|---|---|---|
| 1 | The dataset's identity is kept through the whole search | W:1631, W:1663, W:1749, W:3477; O:1413, O:2040 | T `test_open_search_restart_by_chunk`, `test_finished_split_and_study_inputs_use_locked_version` | yes |
| 2 | No newer data slips in during a run | W:3658, W:4323; O:2086, O:2427 | T `test_child_runs_on_watcher_version`, `test_child_refuses_unusable_pin` | yes |
| 3 | An ordinary new draw does not end a search | W:1751 to W:1755 | T `test_only_a_corrected_history_stops_an_open_search` (ordinary), `test_later_steps_use_the_runs_own_version` | yes |
| 4 | His stop and the dataset checks stay in force: stop flag | W:5321, W:1477 | T `test_stop_at_locked_search_close` | yes |
|   | missing or damaged version | W:1631 to W:1665; O:2040 to O:2091 | T `test_restart_refuses_invalid_search_version` | yes |
|   | **corrected history** | **W:1693 to W:1698; late: W:1730 to W:1733** | **T `test_only_a_corrected_history_stops_an_open_search`, `test_pointer_unreadable_at_the_start_hides_no_correction`** | **yes (s866a, l208a)** |
| 5 | The next search takes the newest draws | W:965, W:5113, W:5315 | T `test_successor_uses_the_new_release_in_the_same_process` | yes |
| 6 | Order in time through scoring, training and grading | O:1413, O:1433; W:3344 (the note) | T `test_steps_3_and_5_take_the_searchs_histories`, `test_later_steps_use_the_runs_own_version`; the grade: `tests/test_grading_link.py` G07, G08, G35 (read, not run) | yes |

A withdrawn version has no line, and main has none: only a version that was never published can be withdrawn, so no search can stand on one.

**When a corrected history stops a search:** Step 1 is not started, WATCHER halts and sends one text with the reason and the two commands. The loop-back does **not** open a new search by itself; WATCHER waits for him. He runs `python3 -m agents.watcher_agent --step1-search-close <id> --search-reason "<why>"`, then `--step1-search-open` with a range and a reason, clears the halt and starts from Step 1. The text names `--step1-search-status`, which prints the search's id whole.

## Which command

| When | Command |
|---|---|
| No search is open yet | `python3 -m agents.watcher_agent --step1-search-open` with its range and reason. Without an open search Step 1 stops cleanly |
| First start, and the start after a used-up range | `python3 -m agents.watcher_agent --run-pipeline --start-step 1 --end-step 6` |
| After a halt | Log the clear, then `python3 -m agents.watcher_agent --clear-halt` alone. Then the start above, or the one the halt text names (`--start-step 2` when Step 1 had already finished) |
| After `STEP1_SEARCH_VERSION_CORRECTED` | Close the search, open the next, and start at Step 1, as the text says |
| After a halt that came while the published pointer could not be read | Start at Step 1, as the text says. With an ordinary new draw that start goes through; with a corrected history it is refused (l221a, whole runs with stand-ins) |
| After "3 of 3" | Clear the halt, open the next search by hand, then the first start |

The first real run needs the owner's yes. No real run has used this yet.

**An ordinary stop in the middle of a window halts the next start from Step 1 and needs a person.** That is his choice of 2026-12-10, kept.

## Gemini, X-M1-ITEM43 R1 (on l168a's package), and what l179a did

- **Q1, objection (LIVE):** a short run could wipe out a failed window, a passed window did not reset the count, and two starts on a used-up range halted each other. All three fixed.
- **Q2, objection (LIVE):** the same wiped-out window, seen from a run of Steps 1 to 1, 2, 3 or 4. Fixed: the note of the failed window stays.
- **Q3, objection (LIVE):** after two next searches the first command was refused because of its old version file. Fixed: the start looks back over the whole chain.
- **Q4, objection (LIVE):** a window passed with the switch off did not set the count to 0. Fixed.
- **Q5, no objection:** the owner's stop is kept at every step of the opening. Nothing to do.
- **Q6, objection (LIVE):** the request left out some differences from main, and older tests switch off the rule for short runs. The differences are now stated in `READY_l179a.md`; the new tests keep the rule on; the older tests are unchanged.

The final package was read by l184a: **BREAK 0, GAP 2, NIT 2, ready to land switched on.** Gemini has not seen l179a's corrections. s866a's change was read by l201a; its GAP-1 is closed by l208a. l208a's and l210a's changes were read by l218a: **BREAK 0, GAP 1, NIT 2, ready for the proof**; its GAP-1 and both NITs are closed by l221a. Both papers are in the records. **Nobody but its builder has read l221a's change** (15 lines in, 4 out in W; words of a halt only).

## Limits, in l184a's words

- **GAP 1** (known): "Two starts on a failed window within milliseconds: the loser's halt file stops the winner." No search is lost; "WATCHER stands still until a person clears the halt."
- **GAP 2** (new): "A start takes its own new search for another start's." It needs a failed read of the database directly after a good write. The text then says that another start goes on, though nobody is working; the next start goes on with the search.
- **NIT 1:** "If the loser's second look fails, it still halts the winner."
- **Corrected history:** it is looked for when a run first prepares Step 0 or 1, and, if the pointer could not be read then, before each later step until it can be. A correction published later in a run is seen at the next run's start.
- **A start at a later step is never compared with the search** (l218a). The halt texts no longer lead a person there, but one who types `--start-step 4` himself still gets it; and if such a run halts, its text names its own step, because that run prepared no search. The text of a refused start beside another WATCHER still offers `--take-over-window` with a later step next to Step 1 (W:4748-4753); it is no halt and was not changed.
- **A pointer without the lineage field** looks like a correction and stops the search (safe side).
- **Changed draws under the same lineage name** are not seen; the release program refuses such a version.
- **`tests/run4_prelaunch_provenance_check.py`**, the check by hand that was written for Run 4, makes its own settings without `log_file` and `step1_manifest_pin` (`:80-85`) and calls `run_pipeline` (`:155`). By reading, it stops with an error while the switch is on. It is no part of WATCHER and no test file; l210a did not change it.
- **NIT 2:** "Two corrected lines, and a restart that names a version from the middle of the chain, have no behaviour test."

## Rows of the list

**B210:** closed. **B175:** closed. **B109:** switched on. **B129**, what is still open of "BEFORE SWITCH-ON":

- **(11)(a) Every trial of a Step 1 pruned: WATCHER halts instead of opening the next search.** l184a found this by reading. I looked at its lines: **true on the older sieve route, not with the shipped settings.** The shipped route (RANGE-MINER) prunes nothing; there a window without survivors gets its next search. Details in `REPORT_s855a.md`.
- **(11), the rest:** GAP 1 above; the other recorded red tests were not matched one by one.
- **(4)** A program that writes `survivors_with_scores.json` between Step 3 and the count can close a good search; no test drives the trigger with the real Step 3 script.
- **(15)** A step that ran can count as nothing done; it needs a result file that no known program writes.
- **(16)** Three faults that no test notices; the code has none of them.
- **(17)** An approved request can be used up though no step ran; somebody has to ask again.

These are stated as limits. Whether one of them is fixed first is the owner's call.

## The package on `56a15b1`

13 files, `package_i43_35_land.diff`. l179a's diff no longer applied: item 59 had changed the same places. Three things moved:

1. **W, the poll of an approved request:** item 59's call of `run_pending` stays; the mark for test mode goes around it (W:6034, W:6043).
2. **`tests/test_attack_s467a_b143_b144.py:238`:** only the context. The changed line is l179a's.
3. **`tests/test_why_report_flags.py:3153-3168`:** the word-for-word record of point 1 follows it.

**Checked as text:** with the recorded lines of rounds B and B175 taken out again, W is main's file exactly. **Run on this package by l221a:** lines 1 to 6 of `PROOF_LIST_i43_35.md`, all green (138, 32, 232, 219, 139 and 26 passed). The two tests that l210a corrected were not run again. l179a's and l184a's results are on `0d4f19c` and `534cc49`, before item 59.

**Behind 26, the join, 27, 19 and 4** the package of this folder applies without a shift (l210a, and l221a on its 13 files, on `c6ed5ce`). Without one of 26, the join or 27 it applies with a shift; make the sums of `landing_list.txt` anew then.

## Three tests that behaved differently on SER8 (l210a)

- **`tests/test_step1_random_screen.py`:** the new option `--require-parent-manifest` was all. The one list names it now, with its check. 24 of 24 gates, 76 of 76 planted faults.
- **`tests/test_s172_run4_routing_patch.py`:** W:5295 asks the settings for `log_file`, and W:5316 for `step1_manifest_pin`, both only with the switch on. Only the test's made-up settings lack them; every program builds `WatcherConfig`, which has both (W:470, W:489). The two gates have them now and run in a temporary folder of their own, because with the switch on `run_pipeline` opens `prng_analysis.db` in the working folder. 25 of 26, the same one open as on main (`G-UNPINNED-IDENTICAL`).
- **`tests/test_step1_search_record_stage1.py`:** nothing became blind. SER8's two logs differ only in times, folder names and memory. It is red there because that tree has no published dataset. With a made-up one it is green with and without the package: 46 of 46 gates, 45 of 45 planted faults. Not changed.

## To land

`HAND_LANDING_i43_35.md`, one commit by the owner's hand. First the proof (`PROOF_LIST_i43_35.md`), on the landing base.

**Nothing here measures hit rate.** TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
