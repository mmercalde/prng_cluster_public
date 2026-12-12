# TFM session handoff 2026-12-04, addendum 7 (written 16:58 PST)

Read after addendum 6. Newer; wins where they differ. Main is `56c5ee7` (origin and public match; owner landed it 16:13).

## Landed since addendum 6 (all by the owner's hand)

| Commit | What |
|---|---|
| `166d911` | exchange X-DISCOVERY-BOUNDARY R2 (Beta reviewed nothing: the lead's request listed no searches) |
| `700b2f2` | exchange X-DISCOVERY-BOUNDARY R3 (Q1 OBJECTION LIVE, Q2-Q4 NO OBJECTION, Q5 SUGGESTION, Finding 2 false mutant credit) |
| `56c5ee7` | discovery boundary code, 16 files, from `~/tfm_worktrees/land-s95` (includes fix pass 4 and the branch-read record in `BRANCH_FILE_LINEAGE_20261204.md`) |

Fix pass 4 (`20261204-134258-s95g-boundary-fix4`, 15.9 min, $4.01 would-have-cost): size check by `os.stat` before any
open (`utils/discovery_boundary.py:198-269`), `draw_history.size_bytes` 257537 in `configs/discovery_boundary.json`,
strict mutant credit. Boundary 28/28 gates, 83/83 mutants; screen 16/16, 15/15; random screen 23/23, 64/64. Read by the
lead (module diff, hashes). **Beta has not read fix pass 4.** The thread has used its three rounds.
**Owed: a courtesy note to Beta describing fix pass 4.**

The lead tried to type `land` for `land-s95` at 14:18 after the owner's "Agree"; the session's permission system
refused it. Commits and pushes stay with the owner in this session: post the command, he types `land`.

## Owner's words since addendum 6 (verbatim, all appended to the ruling file)

- 13:28 "Yes to the beta round" (one more round, R3, with the request corrected)
- 14:17 "Agree and let's get this running" (land the boundary code although Beta has not read fix pass 4)
- 16:12 "#1 sure. #2 GPU go" (1 one-off past the 50,000-survivor cap for screen trial 1; 2 GPU go for the Bayesian arm)
- 16:36, on speed: "we have already solved the speed fix- remember range miner?"
- 16:55: "does range miner accept the same parameters as self-play ? that definitly is the way to go as the sytem is
  already designed- BUT the question is where is self-play goin to run- if its on the main gpu then tfm is wating- we
  will determine that later-"
The 16:36 and 16:55 lines are NOT yet in the ruling file: append them.

## Screen trial 1, Bayesian arm: DONE, 30 of 30 COMPLETE (16:15 to 16:55)

Folders (keep all): inputs `~/screen1_inputs` (prefix sha256 `a682d322...77d6`, 257537 bytes; settings sha256
`3a272a60...`; grader copy); arm trees `~/screen1_bayes_20261204`, `~/screen1_random_20261204` (git worktrees of main at
`56c5ee7`); staging `~/screen1_bayes_staging_20261204`, `~/screen1_random_staging_20261204`. Study
`window_opt_1796429748` in the Bayesian tree's `optuna_studies/`. Scripts and reports in `~/tfm_worktrees/_read/s91/`:
`screen1_names.sh`, `screen1_funcs.sh`, `screen1_bayes_launch1.sh`, `screen1_bayes_rest.sh`, `screen1_bayes_rest2.sh`,
`arm1_final.txt` (the per-trial table), `launch001.txt`.

Smoke (launch 1) checks, all passed: entry admission, `[P0.5] dataset FROZEN` on the prefix (4402 records), one local
node, `[STEP1 SCREEN] ... ON (DEVELOPMENT)`, `[DISCOVERY BOUNDARY] screen run inside [0, 4402)`, 1 COMPLETE trial with
`step1_screen`, survivors reached the scorer (TODO-SCREEN-5), worker `explicit_shutdown`.

Measured, development data, not a counted result:
- 30 COMPLETE. 18 trials had 0 survivors (value 0). 12 had survivors.
- Over the 12: 138 hits against 126.05 expected at k/1000 (pool 20, 600-draw blocks; fewer voters where survivors < 20).
- Tries 1-15: 4 with survivors, 43 hits vs 35.67. Tries 16-30: 8 with survivors, 95 hits vs 90.38.
- Best single value: try 20 (window 11, anchor 2620, both sessions, skip 4-155, thresholds 0.38 / 0.31): 17 hits vs 11.89.
- Time per launch: 23 to 178 s, median about 30 s; the arm took about 40 min of wall time including the stop.
- Card: about 2.5 GB of 12 GB used; hybrid-reverse stripe in launch 1: 5.4 s compute, 21.9 s sending results.
- Seed range per try: `[0, 2^26)`, 1/64 of the seed space.

## Three gaps found by the run (none has a TODO row yet)

1. A fresh worktree has no `optuna_studies/` folder: launch 1's first attempt failed before any GPU work
   (`sqlite3.OperationalError: unable to open database file`). Created in both arm trees. Log kept at
   `logs/screen/launch_001_try1_no_optuna_dir/`.
2. `schemas/field_mappings.json` is git-ignored (`.gitignore:41`, `*.json`) and untracked, so a fresh worktree lacks it:
   launch 1 printed `New results format failed` with a traceback after the trial completed. Copied into both arm trees
   before launch 2.
3. **Step 1 defect on main, NEW (no record found in `docs/TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`; S149 appears
   only in old changelogs):** the S149 per-trial save (`window_optimizer_bayesian.py:232-296`) writes
   `bidirectional_survivors_all.npz` and `bidirectional_survivors_binary.npz` with `os.replace`, over the D3.5
   finalizer's symlinks, whenever the in-memory accumulator is not empty at the save callback. The D6.2 flush clears it
   only when at least `PRNG_FLUSH_EVERY` (default 10) new records arrived
   (`window_optimizer_integration_final.py:307`, `:766`). So a trial with 1 to 9 survivors leaves regular files and the
   finalizer fails closed (`utils/run_finalizer.py:1407`, `PublicationError`). Launch 6 (4 survivors) hit it:
   `[S149-CKPT] Trial 5: NPZ checkpoint written (1,175 total, +4 new seeds)`, then the traceback. Trial 6 is COMPLETE in
   the study; its 4 survivors were not published. The two files were moved (not deleted) to
   `logs/screen/launch_006/s149_regular_files_moved_aside/`. Launches 7-30 ran with `PRNG_FLUSH_EVERY=1` (an existing
   setting) and published normally (14,508 rows current after launch 30).
   Not checked: whether a count-objective run fails the same way (the code path is the same; UNVERIFIED by a run).
   The fix is Step 1 launch-path code: prior record first (why S149 exists: `docs/SESSION_CHANGELOG_20260321_S149.md`,
   `_S152.md`), then Beta before commit. Do not remove the save without that record.

## Random arm: NOT started. Needs the owner's GPU go (the go was per arm).

Run it with `PRNG_FLUSH_EVERY=1`, from `~/screen1_random_20261204`, runbook section 6
(`docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md:355`), seeds 1001-1030, one fresh study per launch.

## Still to do

- Random arm (on his go), then section 7 of the runbook: the two arms side by side.
- One landing with: TODO rows for the three gaps; runbook corrections (the two folder/file steps, the flush setting, the
  measured time per launch, the `staging empty` check that never prints); the trial's result note.
- Courtesy note to Beta on fix pass 4.
- U-34 and speed: the owner's direction is that RANGE-MINER's persistent workers are the answer (use the existing
  design; the trial's launch-per-try driver is the opposite). Where selfplay runs (VM101's card or the rigs) is his
  decision, deferred by him.
- LL-12 and LL-14 rework; the 13 heavy branch files; row A9; the S149 fix.
- No check-ins are scheduled.
