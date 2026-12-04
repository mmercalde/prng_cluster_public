# X-DISCOVERY-BOUNDARY R1 - Team Alpha pre-commit code review request

2026-12-04 PST. Round 1 of a new thread. Written by Alpha (lead). One round is planned
(owner 12:05, item 2 of the lead's numbered list, "one Beta round on the boundary after fix pass 2":
"#1 yes. #2 yes #3 yes #4 how large is the backup?", `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt`).

Review class: **BEFORE COMMIT**. Step 1 launch path: hop 3 of every Step 1 run, the cheap-screen plan and
its study check (CLAUDE.md "Beta reviews").

Base: main `549b73a`. Nothing of this is committed.

Candidate: uncommitted files in `/mnt/scratch/tfm_worktrees/s95a` (a clone at `549b73a`).
**All file:line anchors below are in that tree.** Read there; do not write there.

| sha256 | file |
|---|---|
| 4b4ce9279fddf665bf673b3ecf8eecdb2ce77d8fb162fde113df04943d3a82ed | utils/discovery_boundary.py (new, 208 lines) |
| f9c721a4ef1b3810f0f27abda44d361c017e6c4982fb4d7ac47039e2fa4588c8 | configs/discovery_boundary.json (new) |
| a08780c388ac21f6716bf1f18eab54d729a8ef63d83b8cb0551ea3f6342edbf3 | window_optimizer_integration_final.py (+12, one guarded block `:3786-3797`) |
| 1c2db148b70f3ce6483bcee8ddee3a1769ec6c3ee7472fa29de6177750e24ba8 | utils/step1_screen.py (+16 -7) |
| 3da12f930a6847391e64647821c941a35cb6c15d23cd532b11290e5298abc527 | scripts/make_discovery_prefix.py (new, 205 lines) |
| e31f60759cb0a78092567d69355e54ebd81b4c5bf2b061ce7f6b38ab1690a766 | tests/test_discovery_boundary.py (new, 1422 lines) |
| 2d1e475adfd5fc80ec645b3110201f735b314796a67b780182d07a60d40c15b2 | tests/test_step1_random_screen.py (+37, fixture only) |
| ecb98f2dcea82aa82fa3b7134aebd0542950ea345e8528934acb7ee7a88ba850 | .gitignore (+4: `!configs/discovery_boundary.json`, added by the lead after the proof) |
| 5a629bfec10e4062f5b0767f593f0015471bdf6a9444f6f24e090f3507b05f54 | docs/drafts/item6_v1/READY_S95A_DISCOVERY_BOUNDARY_20261204.md (new) |
| 7be163284f83d7ad45d93a33f9ace631fe42a47d63e7038aa44bb1f0493f0f59 | docs/drafts/item6_v1/ATTACK_s95x_DISCOVERY_BOUNDARY_20261204.md (new) |
| 1120ebb7e5a0da2d2995d2ce5eabbdf8788fcfdae31c7275fae219ade4245c15 | tests/attack_s95x/probe_s95x.py (new) |

No file is in the owner-by-hand set. No miner, worker, coordinator or kernel file is changed. The WATCHER
manifest and the parameter registry are not changed.

## Prior record

**Searches.** By the build and attack agents on `549b73a`, 2026-12-04, listed with their hits in the READY
note and the attack report ("Prior record" in each). The lead did not re-run them. The lead read all of
`utils/discovery_boundary.py`, all of `scripts/make_discovery_prefix.py`, the settings file, the whole diff
of the three tracked code files, the attack report and both fix-pass sections of the READY, and checked the
eleven sha256 values above on disk.

**What already decides or records this subject.**
- Owner, 2026-12-04 04:02, verbatim, to the lead's numbered questions (4: discovery reads `[0, 4402)` only):
  "# 2 ye #3 yes #4 i agree".
- `docs/TODO_CONSOLIDATED.md:98`: the boundary is DECIDED and "Not enforced in code yet: no discovery play
  reads real history until a refusal exists". This candidate is that refusal, for the Step 1 screen.
- Your X-SELFPLAY-DESIGN R1 Q4 point 1 ("a trusted preparation step [that] supplies a verified permitted
  derivative") and R2 Q3. The lead's decision in fix pass 1 follows it: discovery is given a prefix file and
  never the full history.
- Your X-RANDOM-SCREEN R1 Q4: the dataset boundary is separate from the random sampler. This is it.

**Labels.** The refusal: ALREADY RECORDED as wanted (TODO `:98`, your R1 Q4). NEW: the settings file and its
schema v2; the prefix tool; the study check now counting PRUNED trials; the boundary record in the saved
screen record. CHANGES A RULING: none. The number 4402 is the owner's and is not under review.

**Not searched.** ser8 archives, the private repository, the rigs, project files outside the repository.

## What the candidate does

1. **One refusal, screen runs only.** `MultiGPUCoordinator.optimize_window` calls
   `enforce_screen_run` once, inside `if _s1_screen_cfg is not None:`
   (`window_optimizer_integration_final.py:3786-3797`), after the screen plan and the hooked anchor domain
   are built and before the sampler swap and the search. A run without a screen objective never calls it.
   There is no switch that turns it off for a screen run.
2. **One source.** `configs/discovery_boundary.json` (`utils/discovery_boundary.py:53`) is the only file
   read. It names the prefix history (sha256, 4402 rows) as `draw_history` and the full history as
   `source_history`, provenance only. The module reads no environment, argv or flag (`:33-38`,
   `resolve_settings` `:109-121`). The earlier test seam `TFM_DISCOVERY_BOUNDARY_EXTRA` is removed
   (attack s95x A1-A3, LIVE). Tests set the module attribute `SETTINGS_PATH` in their own process.
3. **Prefix only.** A loaded history with more rows than `end_exclusive` is refused (`:185-208`), so the
   full parse, the last-row load and the post-search train/holdout copies cannot hold a row past the
   boundary. The prefix is cut by `scripts/make_discovery_prefix.py`, which refuses unless its output's
   sha256 equals the settings file's, never overwrites, and refuses an output folder inside any git work
   tree (`:112-129`, `:149-181`).
4. **Traced readers.** `trace_reachable` (`:129-160`) walks every window size and session option of the
   hooked domain at its highest anchor and refuses the first sieve window or selection block that reaches
   an index at or past the end; `selection_end_max` above the end is refused; a Step 0 context built on
   more rows is refused (`:162-183`).
5. **Study binding.** The screen study tag gains the dataset sha256 and the settings-file sha256
   (`window_optimizer_integration_final.py:3792-3793`). `screen_study_check` now refuses an untagged study
   holding COMPLETE or PRUNED trials or any trial with intermediate values (`utils/step1_screen.py:497-515`;
   attack C1).
6. **One read.** `build_screen_plan` hashes and parses the same single read of the dataset
   (`utils/step1_screen.py:440-445`; attack B1). Only screen runs call it.
7. **Saved record.** The screen record saved to `window_optimization_results.json` and copied to
   `optimal_window_config.json` carries `discovery_boundary` = end, settings sha256, dataset sha256 and
   settings file (`utils/step1_screen.py:203-207`; attack E1).

## Evidence

- Fresh-copy proof on the final bytes, three clones at `549b73a` side by side, CPU, synthetic fixtures only
  (`/tmp/s95e_lanes2/{db,screen,rscreen}.log`, each ending `COMPLETION SENTINEL: PASS`, read by the lead):
  `tests/test_discovery_boundary.py` 24/24 gates, 56/56 mutants; `tests/test_step1_screen.py` 16/16, 15/15;
  `tests/test_step1_random_screen.py` 23/23, 64/64.
- Attack s95x (an agent that did not write the code), one round, on fix pass 1: A1-A3 BREAK LIVE (the env
  seam), B1, C1, D1 BREAK THEORETICAL, E1 a record gap. Fix pass 2 (s95e) answers each; the probe rerun
  shows each former BREAK as HELD (READY, "Fix pass 2", "Per attack item"). The probe's B1/B2 lines are
  explained there: its swap hook no longer fires; gate G-PLAN-ONE-READ does the swap.

**Not run.** Any GPU, rig or real-draw run. No attack pass after fix pass 2 (the owner's rule: one attack
round per fix). The other Step 1 suites of the s90p proof were not re-run for this candidate. The `.gitignore`
line was added after the proof; `git check-ignore` then reports the settings file as not ignored
(`.gitignore:187`), checked by the lead.

## Known and left open

- The worker hashes the dataset at `miner/range_miner_worker.py:1005` and loads it at `:1034` (two opens);
  the domain, P0.5 and the coordinator residues each reopen the path. Unchanged; the per-trial residue
  sha256 cross-check narrows it. Worker code was out of scope.
- A seam that read `/proc/self/environ` would pass the two in-process no-environment checks; only the
  child-process check would catch it, and mutants do not reach that check.
- The prefix tool does not detect a folder made a work tree only through `GIT_DIR` / `core.worktree`. Its
  `--settings` flag chooses the file the tool checks against; a run still reads only `SETTINGS_PATH`.
- The study check refuses at the first trial of a resume, not when the study loads.
- When the canonical history grows, the settings file still names the old source; the prefix rows are the
  same rows, but the tool is refused until the settings file names the new source.
- Not covered: selfplay's own reader (`selfplay_window`, replay), the walk-forward driver (TODO-SCREEN-3),
  TODO-SCREEN-2, -4, -5, -6, -7, the post-search TRSE append, operator warm-start values.

## Questions

Please keep to cases that can happen on this system as it runs today, and read only the sections and line
ranges you need. Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL`) / `SUGGESTION` /
`NEEDS EVIDENCE`.

- **Q1.** One source. Can anything other than `configs/discovery_boundary.json` (an environment variable,
  a CLI flag, another file, a WATCHER parameter) supply or widen the boundary of a screen run on this system
  today (`utils/discovery_boundary.py:33-38`, `:53`, `:65-121`, `:185-208`)?
- **Q2.** Readers. With the prefix rule in force, is there a reader in a screen run's process, or in a
  worker it starts, that can see a draw at index 4402 or later of the full history
  (`utils/discovery_boundary.py:129-208`; READY "Reader coverage" rows 1-14)?
- **Q3.** Other runs. For a Step 1 run without a screen objective, is anything changed
  (`window_optimizer_integration_final.py:3786-3797`; `utils/step1_screen.py:188-207`, `:440-445`)?
- **Q4.** Study binding. The first screen trial resumes one bayesian study across 30 one-trial launches.
  Can `screen_study_check` (`utils/step1_screen.py:497-515`) refuse that correct resume, or accept a study
  whose trials were made on another dataset or boundary file?
- **Q5.** The prefix tool (`scripts/make_discovery_prefix.py:60-205`). Can it write a file the settings do
  not name, overwrite one, or leave real draws where git on this system would pick them up?
- **Q6.** The open items above: may they wait, each with a to-do row, while the first screen trial (a
  development run on VM101's card alone, not a counted result) runs on the prefix file?
- **Q7.** The tests: do G-NO-ENV, G-PLAN-ONE-READ, G-STUDY-PRUNED, G-TOOL-REPO and G-NONSCREEN show what the
  READY says they show, or is there a gap that matters?
