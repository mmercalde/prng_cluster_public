# TFM session handoff 2026-12-10, addendum 43

Written 04:10 PST, 11 Dec 2026. Michael is asleep. Follows addendum 42; where they differ, this governs. The cumulative morning list in addendum 42 stands, with the changes below.

## Two attacks finished (reports read in full by the lead)

**s246a on B123 fix round 2: not ready for Beta.**
- Holds: every kind of damage to the settings file itself reads "unavailable" with no study opened; an intact file is never blocked by junk elsewhere; WATCHER null-count path halts once, known counts decide as main (26 sets); Beta Q2, Q4, Q5, Q7 hold 41/41; none of the restated cases was weakened.
- Breaks (true threshold 0.50 in the tests):
  - One wrong threshold in the rows' own run record: 0.71 published, no warning, no rival needed (`window_optimizer_bayesian.py:690`, `:628`). Reached when the settings file is missing or a checkpoint is resumed.
  - A damaged record rules its own trial out by a number inside itself, so a look-alike's 0.31 is published (`:628`); same when the record's window contradicts the trial's parameters; when one outside fact is forged or stale (`:592-610`); when the run record is gone and a checkpoint id is shared (`:662`).
  - Settings file or its folder gone while its sha256 record remains: reads the study (`:839`).
  - Impossible thresholds (NaN, infinite, -50) published as they stand (`:809`).
  - Two handler texts built unguarded (`window_optimizer_integration_final.py:2785`, `:2809`).
- Tests: `tests/test_s246a_breaks.py` 49 failed, 6 passed; holds 29 passed; in worktree `20261211-031030-s246a`.

**s247a on the one-dataset F1/F2 fixes: not ready for Beta, nothing high.**
- Holds: a pinned history that is replaced and stays replaced ends exit 3, nothing merged; default mode equals main (46 cases: 43 equal, 3 stop on both sides); the 9 mutant kills are real.
- Breaks: B3 a good pinned run fails when a rig does not answer the new read after the jobs, even a rig that got no job (medium; one lost ssh call is enough); B4 "no answer" is recorded as a mismatch; B2 the default-mode record names bytes some jobs did not open; B6/B7 a pinned run passes with no record; B8 two checks lost from the restated tests; B1 (replaced and put back) and B5 (older results folder with a later date, same on main) stay as named open points.
- **Fact for Michael:** every normal route (WATCHER pipeline `agents/watcher_agent.py:508`, Chapter 13 triggers, the item 6 loop by default `agents/watcher_loop.py:1540`) uses default names, so today they only warn on a mismatch, and nothing reads the warning or the new record. Only `--loop-histories pinned` and WATCHER given paths in another folder fail.
- Report `docs/drafts/one_dataset_b2_20261210/ATTACK_s247a.md` in worktree `20261211-031031-s247a`. Real rigs not tested.

## Launched 04:05 (inside existing rulings)

| Agent | Job |
|---|---|
| s248a | B123 fix round 3. Principle from the 23:55 ruling: the study lookup publishes a trial's settings only when every stored fact about it agrees; damage is never evidence for anything. Also reports, as information only, what the study-lookup fallback costs and what would be lost without it |
| s249a | One-dataset: fixes B2, B3, B4, B6, B7, B8; default mode stays as main; prepares the default-mode-fails change as a separate unapplied diff for Michael's yes |

## Changes to the morning list

- **B123 (item 4), added question:** a surviving sha256 record without its settings file reads "unavailable"? Lead: yes (briefed so, marked to be confirmed).
- **B123, lead's observation for Michael:** three build rounds and two attacks, and every remaining break is in the study-lookup fallback (used only when the settings file is missing). A simpler rule would be "no settings file, no settings: unavailable". That would change what a reader gets for older runs, so it is his decision; s248a reports what would be lost before he is asked.
- **One-dataset (item 6):** unchanged question (default-mode mismatch fails the step?), with the new fact that all normal routes are default mode. Lead: yes, after B3 is fixed, otherwise a silent rig fails every normal run.

## Overnight rule

Land nothing, send no relay. B94 build not started. Next check about 05:00.
