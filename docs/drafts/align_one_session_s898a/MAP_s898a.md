## Prior record
- **Searches** (worktree `1238a39`): `grep -l` / `grep -rl` for `one session`, `separate session`, `never pooled`, `combined-session`, `next_draw_key`, `calendar.sessions`, `next midday`, `item 16` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (with requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `exchange/`, `drafts/`; `git grep` for `session`, `next_draw_key`, `time_order_key`, `deliver_skip_range`, `random.*pool` in `*.py`.
- **ALREADY RECORDED:** one session per search (`docs/BACKLOG.md` §5); evenings a separate stream, never pooled (row B7); evening grading (row B131); a whole-date release stops the loop (`docs/drafts/item7_v1/VERIFY_BETA_R2_ITEM7_20261201.md:117`, Q8c); the positions fault (s893a, s896a). **NEW:** this map; the kernel's range is not saved; variable-skip survivors have no single skip. **CHANGES A RULING:** nothing beyond s896a's list.
- **Not searched:** hosts, ser8, the private repository, `logs/`, every real dataset, pointer, draw and ledger. Item 16's unlanded work was not seen.

# s898a: one session for each run, through the whole loop
**Take (B). For practice use form B2, a file with one session. For real draws use form B1, where the run names its session.** Input sums OK. Marks: *run* = shown by `check_s898a.py` on made-up draws; the rest is by reading. Line counts are estimates; nothing was built.

| Step (a midday run) | One-session file (B2) | Two-session file, run named "midday" (B1) |
|---|---|---|
| Step 1 window (`range_miner_worker.py:868`, filter `:907`) | Works for a pinned midday trial (*run*); an evening trial finds 0 rows and errors (*run*) | Works per trial; the options are fixed at three (`window_optimizer.py:214-220`): 4 lines |
| Train and holdout files (`utils/dataset_histories.py:60`; Step 1's own split `window_optimizer.py:1386`, `:2018`; `watcher_loop.py:1451`) | Works | About 15 lines; three builders must filter alike |
| Steps 2, 3, 5 | 2 and 5 work; 3 needs the positions fix (s896a) | Same, once the histories are filtered |
| Step 6 target (`prediction_generator.py:2185-2187`) | **Refuses**: after a midday it wants that evening (*run*, `next_draw_key`): 1 line | Works for a midday target. An evening target needs an abstention |
| Step 6 vote (`:1307-1317`) | Positions fix, 10 lines | Plus 5 lines: count own-session rows |
| Seal and loop target (`watcher_loop.py:2108-2115`) | 1 line | Practice: works. Real: see 4 |
| Release of an **evening** draw | Does not occur | Practice: one draw at a time, so the loop runs a cycle for it. An `ABSTAINED` grade is released and the loop goes on (`run_practice_loop.py:29`; `stage_release.py:1505`) |
| Grade (`pool_contract.py:1001`) | Works: next midday accepted (*run*) | Works |
| Miss streak, triggers (`pool_contract.py:2667`) | Works | Works; an abstention is neither a hit nor a miss |
| Retrain histories, item 59 (`watcher_dispatch.py:587`) | Works | 1 line |
| Item 26, last 300 draws (`retrain_check.py:437`, `:555-563`) | Works: 300 middays (*run*) | **Stops**: only 150 of the 300 are midday (*run*), and one abstention is an error. 12 lines and a decision |
| Walk-forward gate (`walk_forward_gate.py:220`: only `pooled`) | "Pooled" is then the one session; practice does not run the gate | Needs a decision; its apply switch is off |
| Random control pools | None in the loop. The grader's control uses only the pool size (`e2e_grader.py:767`) | Same |
| Practice stream | The generator accepts it (*run*). **Setup refuses it** (`run_practice_loop.py:134`, *run*); `:151` would refuse next | Works today |

## 1. The smallest build of (B)

| Practice (B2) | Lines | Real draws (B1), in addition | Lines |
|---|---|---|---|
| `scripts/practice/run_practice_loop.py` (`generate`) | 3 | `utils/dataset_histories.py` | 8 |
| `scripts/practice/play_once.py` (its calendar) | 1 | `window_optimizer.py` (split, options) | 8 |
| `pool_contract.py` (`next_draw_key` takes the sessions) | 5 | `window_optimizer_bayesian.py` (save the kernel's range) | 4 |
| `agents/watcher_loop.py` (`pin`) | 1 | `chapter_13_diagnostics.py` (the due draws) | 4 |
| `prediction_generator.py` (target, vote) | 11 | `scripts/diagnostics/e2e_vote_harness.py` | 6 |
| `survivor_scorer.py` (stride, single and batch) | 25 | `agents/retrain_check.py` | 12 |
| `full_scoring_worker.py` (skip, anchor, holdout) | 35 | `agents/watcher_dispatch.py` | 1 |
| Switch: `full_scoring.json`, `run_step3_full_scoring.sh`, `generate_step3_scoring_jobs.py` | 8 | Again: `watcher_loop.py`, `prediction_generator.py`, `pool_contract.py` | 17 |
| **10 files** | **89** | **7 more files** | **60** |

- **Untouched:** NPZ, miner, kernels, Steps 2 and 5, grader, release tool, ledger, triggers.
- **Why B2 for practice:** B1 needs those 7 files first and spends every second cycle on an abstention. **Why B1 for real:** a real release must end on an evening (`stage_release.py:584`), so a midday-only version cannot be published.
- **Where B1 names the session:** the workspace marker. The window config is rewritten by each Step 1 and describes a trial, not the run.
- Four test files name `next_draw_key` (`test_practice_loop_item54`, `test_item54_inputs`, `test_watcher_loop_lane_a`, `test_u2_walk`); its two-session default must stay as it is.

## 2. Way (A)
About 11 files and 135 lines: the histories keep session labels (`dataset_histories`, `window_optimizer`, `watcher_loop`: 17); `generate_step3_scoring_jobs.py` attaches each survivor's session (12); Step 3 (65); Step 6 (18); harness and item 26 (15); the switch (8). The session comes from `published_trials[]` in `optimal_window_config.json`, joined by trial number, window and generation (`window_optimizer_bayesian.py:658`, `:1575`). The trial number alone is not enough, because it can repeat across runs. The entry can say "unavailable"; that survivor must then abstain.

## 3. The evening draws (row B131)
- **Practice:** a second, evening-only stream in its own workspace works after B2, with its own window, model and pools.
- **Real:** (B) does not close B131. A date is published whole, so no pool can be sealed between its midday and its evening. That design is still needed.
- **Two runs in one workspace would collide:** one claim, one ledger binding (`watcher_loop.py:569`), the same arm name (their miss streaks would mix), the same model folder, window config and survivor accumulator.
- **Two workspaces** separate all of that, but not the card (the claim is per workspace, `:524`). For real draws they share one pointer, one `stream_id` and one primary arm, and the release waits for that arm only (`stage_release.py:1582`).

## 4. The real loop
The schedule fits: after a whole date the next target is the next midday (*run*). **Main's loop does not carry it yet.** It takes the latest draw, the evening, as the graded one, while the seal was for the midday (*run*: not equal), so `watcher_loop.py:2113` would refuse. Chapter 13 also grades only the latest draw (`:316`). Naming the run's session cures both, and lets the evening be recorded as not counted. This belongs in item 16's work.

## 5. s896a's list of five files, about 75 lines
- **Too long for practice:** `dataset_histories.py` and `e2e_vote_harness.py` fall away with a one-session file.
- **Too short:** it misses the schedule (`pool_contract`, `watcher_loop`, `run_practice_loop`, `play_once`) and the switch's road to the worker (three files). For real draws it also misses item 26, Chapter 13, Step 1's own split and the dispatch.
- **Corrected:** 10 files and 89 lines for practice. s894a's 18 lines are separate and still land first.

## 6. The recomputed skip

| Needed | Saved where |
|---|---|
| Window size, anchor | NPZ `window_size`, `offset` |
| Trial's session | Not in the NPZ; `published_trials[]`, or the run's one session under (B) |
| Range the kernel searched | **Not saved with the survivor.** The miner uses a code default, [0, 16] (`range_miner_worker.py:1294`), while the row keeps the requested pair. PWC uses the pair. Only a switched-on delivery is recorded |

- **With the right range it is exact:** 240 of 240 comparisons with the kernel's loops agree (*run*).
- **With the wrong range it is not:** of 3,313 chance survivors made at [0, 16], 470 got another skip at [3, 60]. Comparing the match count with the saved `forward_matches` exposes all but 6 (*run*). So Step 3 should make that check and refuse a mismatch.
- **`play_once` is exact now for constant-skip survivors:** it requests 0 to 16, the same as the default. Real draws need the range saved (4 lines, in the table).
- **Variable-skip survivors** (`skip_mode`) have no single skip, so this does not cover them. s896a does not say so. Both modes are on by default and in `play_once` (`:376`).
- **Cost, one CPU core** (*run*): 1,000 survivors at most 0.2 s (window 50, skips 0 to 250). 1,000,000 survivors 0.8 s (window 12) or 3.3 s (window 50), skips 0 to 16.

## Questions for the owner
1. May survivors found with a variable skip abstain, counted and named, until their own skip list is kept? Recommendation: yes; any single skip would vote a wrong output.
2. For real one-session runs, should item 26 hold back the last 300 draws of that session (300 days, not 150)? Recommendation: yes; its floor of 75 was set for 300 draws.

**Limits:** no test file and no whole loop was run. The check ran once in a `git archive HEAD` tree in `/tmp`, removed after, capped at 3 GB. Nothing was blocked. Nothing here measures hit rate.

ONE SESSION: (B) practice 10 files, about 89 lines; (B) real 7 more files, about 60 lines; (A) 11 files, about 135 lines; recomputed skip exact no (the kernel's range is not saved; yes for constant-skip survivors where it is known, as in play_once); one-session practice file accepted today no; questions for the owner 2
