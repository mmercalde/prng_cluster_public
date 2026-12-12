# TFM session handoff 2026-12-10, addendum 45

Written 05:50 PST, 11 Dec 2026. Follows addendum 44; where they differ, this governs.

## One agent finished (report read in full by the lead)

**s250a, last attack on the one-dataset build (package s249a): ready for Beta, nothing must change first.**
- No new way found for a pinned run to pass on other draws. A rig that ran jobs is never left off the read list (14 cases). Empty or cut answers are "no answer"; a missing or non-hash line is "mismatch"; none counts as a match. Nothing in the repository reads the new record, so `matched: null` breaks no reader. Default mode equals main (46 cases: 43 equal, 3 stop on both sides).
- Small breaks, all still ending exit 3 with nothing merged: "copies are gone" is reported as a mismatch (a rig reboots during its jobs); WATCHER's alert text is cut at 600 characters (`agents/watcher_agent.py:163`); a harmless `.tmp` file left on a full disk.
- **Fault on main today, not from this package:** in default mode, a left-over result file on a rig that lost one ssh call after a job is merged with exit 0, so the result can hold rows scored from two histories (`run_step3_full_scoring.sh:821-822`; 3 of the agent's tests are red on main). Pinned mode stops that run. Prior record not yet searched by the lead; it needs its own to-do row.
- If the optional default-mode switch is applied, 12 normal-run situations newly fail (silent or rebooted rig, replaced or removed copies or default files, unwritable record, no manifest). Every failure text says what happened; none says what the operator should do next.
- One finding inside an earlier limit: with localhost alone, all 3 jobs opened other draws and the default-mode record still said `matched: true` (`test_default_record_put_back`).
- Report `docs/drafts/one_dataset_b2_20261210/ATTACK_s250a.md` in worktree `20261211-045509-s250a`. Real rigs unverified.

## Running

s248a (B123 fix round 3, since 04:05; no report yet).

## One-dataset lane: what is ready

Package `package_s249a.diff` (worktree `20261211-035822-s249a`), attacked three times (s232a, s247a, s250a). Next steps need Michael: go for its Beta relay; the default-mode question. Before a relay the lead still owes: staging clone, relay request naming open points B1, B5, 2b and the main-tree fault, and the fresh-copy proof before any landing.

## Morning list for Michael (complete, replaces earlier lists)

1. **Land** `python3 scripts/owner_land.py --exchange X-B94-COMPARE` and `--exchange X-6P2-SCRAPER`, after "clear to land" (an agent is still running tests).
2. **B109:** land the package plus one test file and the patch file? The test edit is outside Beta's reviewed bytes. Lead: yes, no full proof rerun.
3. **B94 Q4:** option D (each family keeps its sidecar until the parent publishes the winner's)? And the one-line `--regrade` fix in the package? Lead: yes, yes.
4. **B123:** (a) ruling covers the settings file too; (b) no digest counts as damaged; (c) a hash record without its file reads "unavailable". Lead: yes to all. (d) Keep or drop the study lookup: waits for s248a's note. Round 2 to Beta needs a new go.
5. **Scraper:** REV9 is ready to read (worktree `20261211-021709-s244a`, sha `ba57afd8...`). Open: source independence, the `miner/` import, Q10(b) (does the release wait, who reconciles).
6. **One-dataset:** go for its Beta relay? Default-mode mismatch fails the step? Lead: yes to both; with the switch, add a "what to do" line to each failure first.

## Rule

Land nothing, send no relay until he answers. B94 build not started. Next check about 06:35.
