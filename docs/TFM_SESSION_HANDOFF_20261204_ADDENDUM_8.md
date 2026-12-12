# TFM session handoff 2026-12-04, addendum 8 (17:31 PST)

Newer than addendum 7 and wins where they differ. Main is at `56c5ee7`. Nothing was committed after it.

## Screen trial 1: both arms finished

Development data on the discovery prefix `[0, 4402)`. It is not a counted result and carries no verdict.

| | Bayesian arm | Random control arm |
|---|---|---|
| tries complete | 30 of 30 | 30 of 30 |
| tries with no survivors | 18 | 26 |
| tries with survivors | 12 | 4 |
| pool hits, tries with survivors | 138 | 27 |
| expected by chance | 126.05 | 24.40 |
| hits / expected | 1.09 | 1.11 |

- Random arm: started 17:07, loop ended 17:24:59 at K=30, no STOP line. 30 one-trial studies in `~/screen1_random_20261204/optuna_studies/`, logs `logs/screen/rand_001..030`, sampler seeds 1001 to 1030. Report: `~/tfm_worktrees/_read/s91/arm2_final.txt`.
- Random arm tries with survivors: K=2 (W11, 19 survivors, 13 hits vs 11.31), K=4 (W7, 8941 survivors, 11 vs 11.89), K=18 (W9, 1 survivor, 2 vs 0.6), K=29 (W7, 1 survivor, 1 vs 0.6).
- Checks: 30 of 30 worker logs show explicit_shutdown; 0 tracebacks; 0 "no records reached the scorer"; 0 S149 checkpoint lines (run with `PRNG_FLUSH_EVERY=1`); root NPZ names are still the finalizer's symlinks; `git status` clean; port 5700 free; no worker or optimizer process left.
- Time per try: 23 to 93 s, mostly about 33 s.
- What the numbers show, with limits: the guided search landed on windows that had survivors three times as often (12 vs 4). Hits per expected hit were the same in both arms, about 1.1, and that is on only 12 and 4 scored windows. At `[0, 2^26)` seeds most windows are empty, so the quick score mostly measured "any survivors". Settling measurement: the same trial at a larger seed range (RANGE-MINER persistent workers), judged on draws outside the prefix.

## Owner words since addendum 7 (all in the ruling file, 56 lines)

- 17:07: GPU go for the random arm; the screen is "basicaly a baby version of range- miner"; wants ideas to use RANGE-MINER as selfplay "as a seperate script or code as its designed"; RX 6600 rigs mostly brute force, ML on the 3080 Tis (design is for both).
- 17:14: selfplay runs when TFM has finished Steps 0-6 and its pools and is idle waiting for new draws or WATCHER direction.
- 17:16: "the operting contract is tenative- we are in development".
- 17:18: "this is a desgn decision- needs to goto beta also- also do we need to clone range miner so that it stays seperate?"
- 17:22: asked whether the master to-do list is up to date and what is pending.

## Pending, in order

1. Prior-record reading for the selfplay design: `PRIOR_RECORD_U34_MULTI_TRIAL_20261204.md`, `RECONCILIATION_SELFPLAY_20261203.md`, `PRIOR_RECORD_LL12_LL14_20261204.md`, November selfplay design docs.
2. Beta design request (one round, proper Prior record, owner's words verbatim): RANGE-MINER as selfplay engine; rigs sieve, 3080 Tis ML; selfplay only when the pipeline is idle; clone or not. Lead's position, not a decision: one engine, no clone; selfplay is a separate caller script with its own books and data.
3. One documents landing for the owner's hand: screen trial 1 result (B38), S149 defect row, two missing-file gaps (`optuna_studies/`, `schemas/field_mappings.json`), runbook corrections (`PRNG_FLUSH_EVERY=1`, measured time, staging-empty check), owner's selfplay direction, hash `56c5ee7` in the boundary row, courtesy note to Beta on fix pass 4, strict mutant credit in other suites.
4. S149 code fix (prior record `docs/SESSION_CHANGELOG_20260321_S149.md`, `_S152.md`; Beta before commit). U-34 fix. LL-12/LL-14. 13 heavy branch files still to be read by the lead. Row A9. Item 7 Lane 1 (A1). Runs 1-3 of Steps 0-6 (owner go, rig PSU, stale-chunk fix first).
5. Check the 16:10 auto-save run.

Standing: nothing deleted without the owner's yes; the 282 GB image stays; commits are by the owner's hand (`owner_land.py`, he types `land`).
