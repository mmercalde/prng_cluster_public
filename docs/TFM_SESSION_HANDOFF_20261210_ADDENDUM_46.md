# TFM session handoff 2026-12-10, addendum 46

Written 06:40 PST, 11 Dec 2026. Follows addendum 45; where they differ, this governs. The complete morning list is in addendum 45; item 4(d) is answered below.

## CLEAR TO LAND (06:33)

No `scripts_coordinator.py` process is running and the one agent now running (s251a) is briefed to start none. Main is `345da3d` with exactly the six exchange files unlanded. Michael can run:

```
python3 scripts/owner_land.py --exchange X-B94-COMPARE
python3 scripts/owner_land.py --exchange X-6P2-SCRAPER
```

## One agent finished (report read in full by the lead)

**s248a, B123 fix round 3.** Worktree `20261211-035823-s248a/docs/drafts/step1_b123_20261210/` (`READY_s248a.md`, `package_s248a.diff`, `SHA256SUMS_s248a`).
- A study supplies settings only when the run record, parameters, result, state, times and the study's seed range all agree; otherwise "unavailable" with a reason. A damaged record cannot rule its own trial out; contradicting outside facts block the match. A sha256 record without its settings file, or a settings folder that is a file or dead link, reads "unavailable" (marked to be confirmed by the owner). Impossible thresholds refused in the run record, the settings file and a `--config-file` replay. Handler texts guarded.
- **Addition not asked for:** each run record now stores the sha256 of its own content (without it a wrong row number or checkpoint id cannot be noticed).
- Tests: s246a breaks 49 passed, 6 failed (stated limits); s246a holds 29; s240a breaks 18 passed, 3 failed (stated limits); s240a holds 41; build file 331 passed; package mutants 117/117; stage 1 46/46 and 45/45; random screen 24/24 and 76/76.
- Still possible, each needing a finished look-alike trial: clock set back with file and digest lost; file, digest and source study all lost; run record gone plus a wrong count or seed range (by reading). A damaged but finite score would be published as it stands (by reading).
- Process limit exceeded twice (about 9, and 10 in the random screen); 17 GB stayed available.

**What the study lookup costs (for Michael's keep-or-drop decision):**
1. About 105 lines for the lookup; about 85 more check a trial's stored facts, which the run's own trial needs anyway.
2. With no settings file it helps in three cases: Step 1 killed just after publication (`window_optimizer_integration_final.py:4214`), the settings write fails (`:2808`), or someone deletes both the file and its digest.
3. Dropping it loses those settings and the `--config-file` replay. Survivors and pools would not change.
4. Resumed checkpoints use the same lookup (`window_optimizer_bayesian.py:851`), so removing the 105 lines would make their rows "unavailable" too.
5. No generation on disk can use the lookup yet: no landed code writes run records.
- **Lead recommendation: keep it.** Dropping it would also blank resumed checkpoints, and the rule now in place (publish only when every stored fact agrees) is the one the ruling asks for. Reassess after s251a.

## Running

s251a (since 06:33): attack on B123 fix round 3. Targets: the all-facts-agree rule, the new self-digest (including good records reading as damaged after a round trip through storage, and records with no digest), over-refusal of healthy runs and clean resumes, the builder's unreproduced cases, threshold boundaries.

## Rule

Land nothing (Michael lands), send no relay without his go. B94 option D build not started. Next check about 07:20.
