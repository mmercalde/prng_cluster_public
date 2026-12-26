# l181a: the join of loop and approver, fitted to the corrected item 26

Base: 534cc49830 (checked first; `package_s841a.diff` is in it). Input sums: no fault.
Order: `package_i59_land.diff`, `package_l177a.diff`, then `package_l181a.diff`, which **replaces** `package_l178a.diff`.
Proof and scratch folder: `/var/tmp/l181a` (removed). Nothing staged, committed or pushed.

**The two packages did not work together.** The runner called `retrain_check._live_recipe`, which the corrected item 26 no longer has (`run_practice_loop.py:186` of l178a). With the switch at `watcher`, the practice run ended with a program error before the first draw: 13 tests failed. That is fixed, and no fault was found in item 26's files.

## Prior record

**Searches**, `grep -rlniE` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, files found: `retrain_check|retrain_swap` 0; `_live_seen|_live_recipe` 0; `prepare_retrains|install_live_model` 0; `practice loop|run_practice_loop` 5; `cooldown_graded_draws` 4. The hits were not opened, except the first lines of rows B225 and B234. Read: `READY_l177a.md`, `READY_l178a.md`, `PAGE_l176a.md`.

| Item | Label |
|---|---|
| One training for each retrain; the first model needs Step 5's own record; 300 draws left out | ALREADY RECORDED (`READY_l177a.md`) |
| The missing function; the test that ran itself again | NEW |
| Rows | B225, B234 (ALREADY RECORDED) |
| Ruling changed | none by this fit; those of `READY_l178a.md` stay |

**Not searched:** `logs/` with the ruling files, `docs/drafts`, git history, the host, other machines, the private repository.

## What TFM can do now that it could not

With both packages in, a practice run retrains itself, and each new model is compared with the model that is really live, from the first retrain on. Shown with stand-ins for Steps 3, 5, 6 and the vote program. The loop, Chapter 13, WATCHER, the approver and item 26's check functions are the real ones.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## Point by point

Tests are in `tests/test_practice_loop_item54.py`; `runner` is `scripts/practice/run_practice_loop.py`.

**1. Test lines.** `FULL_RETRAIN` is one pair of Steps 3 and 5, then Step 6. The cap test needed no change.

**2. The first model** (runner `:161`, `:176`, `:248`). Set-up keeps Step 5's record byte for byte in the private folder. The runner puts those bytes into `models/reinforcement`; l178a wrote a changed copy. `test_three_retrains_in_the_loop` uses the real `_live_seen` and the real pause of 50:

| Retrain, after graded draw | Live model it meets | Has it seen any of the 300? |
|---|---|---|
| 3 | the first model | no |
| 54 | the one from retrain 1 | no |
| 105 | the one from retrain 2 | no |

I also computed the first held-back draw for every start from 1,506 and from 2,290 draws, 300 draws long. It never moves back, so a model that went live cannot have seen the next 300.

**3. The 300 draws left out.** The test's first model is made up, but its histories come from the real `held_back` and `build_histories`, with the full 300 and 1,506 or 1,507 draws. No smaller hold-back was needed.

**4. All answers once**, `test_every_answer_once_through_the_loop`, one run, pause of 1:

| Answer | The same cycle seals with | Next retrain |
|---|---|---|
| not comparable (full path in the record) | the old model; nothing trained | next draw |
| passed (80 against 90) | the new model | after Chapter 13's pause |
| broken (74) | the model that was live | next draw |
| worse (79 against 90) | the model that was live | refused, cap of 3 reached |

`retrain.json`, WATCHER's decision and the check's journal hold the same outcome, reason and counts. Each draw is sealed, graded and released once. "The same minute" was not timed: it is the same cycle, and all seven draws took under a minute with stand-ins.

**5. What is kept** when the run is over. `store` is `watcher_trigger_approvals/` in the workspace.

| What | File |
|---|---|
| Hits of both models at 20, 100, 300; answer; reason | `loop_runs/<cycle>/retrain.json`; the same in `store/state.json` and in the `CHECK` line of `store/swap-<approval>.jsonl` |
| The four families' scores | `store/training-<approval>/compare_models_summary_<run>.json`, `score_best_effort` |
| Chapter 14's reports | the same folder: `<family>_diagnostics.json`, `training_diagnostics.json` |

- "Not comparable" has a reason but no hits: nothing voted. It is not in the journal, only in the other two.
- The test writes the report names itself, taken from the source of Step 5 (`meta_prediction_optimizer_anti_overfit.py:923`, `:1245`, `:4349`). A real Step 5 was not run.
- **Missing: Chapter 14's own verdict on each training.** The health check runs only in `run_pipeline` (`agents/watcher_agent.py:4830`), not on this way. Smallest way, nothing built: after the run, `python3 training_health_check.py --regrade <the training folders> --out <new file>`. I read that option but did not run it.
- The vote files go with the clone. Totals and the files' sums stay, so hits per draw cannot be counted again.

## One thing to know before landing

l178a already stopped before the first draw when a retrain input was missing. That stop now also names a first model that item 26 would refuse: no recipe, a full path, draws of the 300 seen, or no `step5_identity`. It uses item 26's own functions and acts only at `watcher`. Without it the run would go on for hours with every retrain refused. If the lead sees this as a new gate, `live_model` (runner `:192`) can be cut back to the recipe alone.

## What I ran

One test file at a time, two threads, no training, no GPU. Highest memory 596 MB.

| File | Result |
|---|---|
| `test_practice_loop_item54.py` | 65 passed, in parts (41, 21, 3, and the two long ones together) |
| `test_retrain_histories.py` | 228 passed |
| `test_watcher_trigger_approval.py` | 248 passed |
| `test_watcher_loop_lane_a.py` | 30 passed, as a script (pytest collects nothing) |
| `test_b140_loop_staged_name.py` | 35 passed |
| `test_why_report_flags.py` | 32 passed |
| `test_walk_forward_gate_loop_hook.py` | 17 passed, scratch in `/var/tmp` |

**Five planted faults, all caught**, file restored and compared: record written anew, the loop's full-path record used, no look at the 300 draws, no look at the model's name, first model not installed.

**A test fault fixed:** in the kill test, a child process that met an error went on with the rest of the test file, and its children did the same. It now always ends.

**Fixed paths:** none of the seven files uses the real tree. Two comments in `test_watcher_loop_lane_a.py` (`:1451`, `:1666`) name old work folders. Their `daily3`, pointer and ledger names lie in temporary folders: `test_practice_loop_item54.py` through `tmp_path`, `test_retrain_histories.py:29`, `test_watcher_trigger_approval.py:22`, `test_b140_loop_staged_name.py:69`, `test_watcher_loop_lane_a.py:50` (`WL_SELFTEST_DIR` set to scratch), `test_walk_forward_gate_loop_hook.py:30` (`U3_TEST_TMP` set to scratch).

**Not run:** real Steps 3, 5, 6, the real clone program or vote program through the loop, a card, real data, a run of 300 draws.

## Size

Against l178a: 28 program lines added and 12 removed, all in the runner. `watcher_loop.py` and `watcher_trigger_approval.py` are unchanged from l178a.

## Limits

The limits of `READY_l177a.md` and `READY_l178a.md` stay, except "a recipe that is there but different is not named at the start": it is now. A retrain killed during its training keeps no reports.

## What forbids "on", and which run turns it on

- An attack by another agent, then the owner's landing. The switch lands at `person`.
- The first model must be made with the packages in the clone, the two recipe flags and the histories of `READY_l177a.md`, point 8.
- The second practice run turns it on, with the owner's yes, in its own workspace only, set before the first draw. Settings and commands are in `READY_l178a.md`, "The practice run's file".
