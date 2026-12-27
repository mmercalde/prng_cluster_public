# READY s915a: correction 2, fix round two, the last (practice only)

**BLOCKED, for Michael to decide: 8 of the 9 kinds of folder in point 2 were not run.** I sent one command that ran eight comparisons side by side and also took a line out of my own results file. The auto mode check refused it ("Destructive or Unwanted Actions"). By the order I stopped that step and did not try it another way. Run before that: `clone_none`, the kind that was missing. **So "real draws unchanged, whole" is not yet proven on this package.** What to run is at the end.

**What TFM can do now that it could not with s912a:** a retrain of a folder without a marker, which is every real retrain of item 26, gets its jobs, reaches Step 5's fit and votes as before the package.

Base: 72128a7d7302fee50e40621003cbb8838ba2b8e4 (`git rev-parse --short=7 HEAD` printed 72128a7), then `package_s915a.diff`, then `console_limitation.diff`; both apply without a shift. **They belong together:** one loop test reads the console's setting. Inputs: `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0. Proof and scratch folder: `/home/michael/s915a_work` on the Kamrui, removed at the end.

## Prior record
- Searched in the worktree with `grep -rnE` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`: `sequence_alignment|[Cc]orrection 2`; `without a (workspace )?marker|has no marker` and the like (no hit); `_retrain_<|retrain_check\.py`. The first also over `docs/drafts`.
- Found: `CHAT_BETA_MESSAGES_20261224.md` messages 48 to 56; `TODO_CONSOLIDATED.md` B235 (item 26) and B240 (failed target written as zero, without the setting).
- **ALREADY RECORDED** (order, s913a, s914a): BREAK 4, GAP 1 to 3, NIT 1, s914a's fault 2. **NEW:** s913a's line for Step 5 noticed the changed text, not the behaviour; two of s913a's scripts used seeds without a hit. Nothing **CHANGES A RULING**.
- Not searched: git history, the hosts, SER8, the private repository, project files outside the repository.

## The list (T, L, P, C: test files, see `PATH_TABLE_s915a.md`)
1. **BREAK 4: done.** `utils/sequence_alignment.py` `setting_of`: a source without a marker is off. Three tests in a clone made by the real `_make_clone` and `make_loop_workspace.py create` (only `git` is a stand-in): job maker, Step 5's main up to the fit, the harness's own main. All three red on s912a with "its source ... has no marker", green now. The wrong assertion in `test_a_damaged_marker_is_never_off` is put right.
   **An aligned practice whose marker was deleted, then a retrain:** stops in `agents/retrain_check.py` `_live_seen`, before the clone and any training: "one of the two models, the live one or this retrain's, is made with survivors that keep their place behind the window (sequence_alignment) and the other is not; they are not compared". Behind it, by hand: placed rows get no jobs, bare rows do not vote beside the live model's record. Limit: bare rows and a new record without the rule fit each other, so only that first look stops them.
2. **Partly done.** `clone_none`: 74 files, 27 byte for byte, 47 equal except clock, run ids and program sums, **0 different**. The same comparison on s912a: 60 of 74 different, so it sees BREAK 4. **Not run: none, old_practice, real, unreadable, list, clone_old, clone_real, clone_unreadable.** s913a's numbers for them are of the older package s909a. Done once each:
   - `safeguard.sh` 3 of 3, live files unchanged; `no_real_mode.py`: policies equal, no switch on.
   - `five_cycles.py`: protected and not lost; both planted faults seen.
   - `other_roads.py`: all rows as they should be. `sizes.py`: 100,000 survivors 2.3 s constant, 13.4 s variable; 20,000 against 20,001: 0 places differ; vote: 0 of 200 differ.
   - `console.py` and `damaged_marker.py`: point 5 and 8.
   - Loop with the setting off, two sessions, base against package (P's test, s914a's comparison): 202 data files, 0 different apart from its named fields.
3. **Done:** `STOPS_s915a.md`. 37 new stops, 1 can be met without the setting: a marker that is there and cannot be read. **To know before landing: the first real retrain check afterwards is refused once more, "the recipe has changed", because four program files change.** That rule is on main already.
4. **Done.** The 17 lines are `tests/test_sequence_alignment_lines_s913a.py`; two were fitted (Step 6, now through its own main without sealing; Step 5, see NEW). **20 planted faults in 19 files (18 as ordered, the scorer's second one, and `attribution_cycle.py`): 20 noticed** (`logs/faults.txt`; it has 21 lines because Step 5's fault stands there twice, before and after its line was fitted). Row 25: s909a's test looked for a class `Step1Screen`, which does not exist, and skipped the check. It now uses `ScreenPlan`, and the screen's refusal is run.
5. **Done.** Two runs, one marker cut off: both shown, the reason stands in what was left out (C, red before, green after). It is in `console_limitation.diff`, since it changes a line of that patch.
6. **Done.** All 14 tests pass on the fixed package, in six runs by test name, 5.5 minutes together, 1.13 GB. No sum line of its own was left in it.
7. **Done.** `asks_for_alignment` is gone, with the two test lines.
8. **Done.** Damaged marker: job maker and Step 5 stop and name the file. Step 5's log line in a folder with an old practice marker: the same without and with the package (`logs/step5_logformat_*.log`). Step 6 without sealing, two sessions, placed rows: refused, no prediction (L).
9. **Done.** 29 rows, each with a test or "read only".

**Chain** (`chain_worlds.py`, 160 worlds, my own start numbers): 107,823 comparisons, 0 different, 0 refused.

## Tests, one file at a time, in a tree with git
| File | Result | File | Result |
|---|---|---|---|
| T `test_sequence_alignment_s909a` | 99 | `test_e2e_vote_harness` | 16 gates, 18 mutants |
| L `..._lines_s913a` | 17 | `test_e2e_vote_ordering` | 6 gates, 3 mutants |
| P `test_practice_loop_aligned_s911a` | 14 | `test_e2e_miss_report` | 7 gates, 5 mutants |
| `test_loop_attribution` | 1 | `test_step1_screen` | 15 mutants |
| `test_retrain_histories` | 257 | C `test_console_o2_practice` | 17, 12 skipped |
| `test_play_once` | 59 | `test_console_map_practice` | 12, 2 skipped |
| `test_practice_random_control` | 34 | `test_console_random_control` | 7, 3 skipped |
| `test_practice_loop_item54` (5 parts) | 74 | `test_console_run_story` | 5, 2 skipped |
| `test_watcher_loop_lane_a` | 40 | `test_retrain_swap` | **63, 1 red** |

- **The red:** `test_step6_loads_cpu_fixture[None]`, "Found no NVIDIA driver". The same red with the same text without the package.
- **Skipped, 19:** they need `node`, which is not on this machine. The page's JavaScript was therefore not run.
- Paths: every hit stays in made-up folders. `test_e2e_vote_harness` names `~/tfm_worktrees/e2e-map` as a fallback for a tree without LL-1; this tree has it. Highest peak: 1.13 GB. Nothing passed 3 GB.
- **What went wrong:** one call with six test files passed the shell's two minutes and was moved to the background. Its files ran one after the other, nothing ran beside it, and I waited for it.
- **Scripts changed** (`logs/scripts/`): `clone_none` added; seeds without a hit left out in two; real places in `damaged_marker.py`; two faults fitted, one added.

## Limits
- s912a's section "What an edited file can still do" stands unchanged, and so do its other limits, except the console's import and `asks_for_alignment`.
- A marker that is a link to nothing: Step 5 reads it as off (`.exists()`), Steps 3 and 6 refuse it. Read, not run, not changed: not on the list.
- Owed on SER8: the six files that the order names. Fits are stand-ins here.

## Lines (`count2.py`): 515 in 19 files, before 521
`utils/sequence_alignment.py` 281 (284), `agents/watcher_loop.py` 24 (27); all others as in s912a: `prediction_generator.py` 40, `full_scoring_worker.py` 39, `generate_step3_scoring_jobs.py` 21, `run_practice_loop.py` 20, `meta_prediction_optimizer_anti_overfit.py` 17, `play_once.py` 15, `e2e_vote_harness.py` 14, `survivor_scorer.py` 10, `loop_attribution.py` 8, `retrain_check.py` 6, `retrain_swap.py` 6, `pool_contract.py` 3, `e2e_miss_report.py` 3, `e2e_step5_ranker.py` 3, `step1_screen.py` 3, `random_control.py` 1, `attribution_cycle.py` 1. Beside it the console patch: `import_practice.py` 6 (3), not counted before.

## To finish point 2 (about 2 minutes, one after the other, under 1.3 GB)
`OLD` and `NEW` are `git archive 72128a7` trees without and with the two patches; `S` is a writable copy of `logs/scripts/` with an empty folder `logs` in it; `T` is an empty folder whose full path contains `s913a_tmp`:
`source ~/venvs/torch/bin/activate; S/q1.sh OLD NEW T none old_practice real unreadable list clone_old clone_real clone_unreadable`

FIX ROUND 2: BREAK 4 closed yes, red before and green after yes; real draws unchanged in 1 kind of folder with clone_none (8 kinds not run, blocked), files compared 74, different 0 (none); new stops 37, met without the setting 1 (a marker that cannot be read: Steps 3, 5, 6, harness, attribution); safeguard 3 of 3; five cycles yes; planted faults noticed 19 of 19 files (20 of 20 faults); console import goes on yes; loop test 14 passed, sealed numbers 1600, different 0; chain 107823, different 0; program lines 515, files 19; tests green 17 files, red 1 (test_retrain_swap, one case: no NVIDIA driver, the same without the package); not done: eight of the nine kinds of folder in point 2, blocked by the auto mode check; package sum 18c0f6f7ffd8
