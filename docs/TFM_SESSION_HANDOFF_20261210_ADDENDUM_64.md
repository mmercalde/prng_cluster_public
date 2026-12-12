# TFM session handoff 2026-12-10, addendum 64

Written 2026-12-11 at 09:05 PST (`date` on VM101 read 09:04:52 one step before). Follows addendum 63; where they differ, this governs. Main `336063b`, clean. Correction: addendum 63 says "about 09:06"; it was written at about 09:03.

## s269a finished: B137 sized (report and the interim and question sections read; read-only, nothing run)

File: `~/.local/state/api-agents/worktrees/20261211-085810-s269a/docs/drafts/b137_20261211/SIZE_B137_s269a.md`, sha256 `dd576b094319140707dd9552691910d5e58f1d2c6420227a7307b8b08aaeffc1`. Holds row texts for B137, B135, B129, B109.

- **Size:** about 370 to 510 production lines in `scripts_coordinator.py`, `run_step3_full_scoring.sh` and one new helper; tests 660 to 1,020 lines; none hand-landed. Expected 3 to 4 build rounds, 3 attacks, 1 to 2 Beta rounds; one to two working days (estimate from two earlier packages).
- **Order:** the one-dataset package lands first (B137 rewrites its after-jobs check).
- **Run time:** at today's 13 jobs a dead rig holds 3 jobs, about 45 s to re-score on localhost; at 50 jobs about 3 minutes; a cut connection can add up to about 210 s (computed, not measured).
- **Design:** results pulled into a holding folder, rig checked before any file is accepted; a dead rig's files set aside, localhost re-scores, check runs again; at most one re-score round; closes B135.
- **Found:** main already stops (exit 1, rows missing) when a rig dies after finishing some jobs and is still down at the pull; localhost has 1 GPU for these jobs, not 2; `--step2-apply on` needs no B137 for proof but a dead rig's missing files still stop those runs; it can be split: the job record and the pull by name are about a third of the work and close B135 alone.
- **Interim facts (no recommendation, as ordered):** 40 to 80 lines in `agents/watcher_agent.py` (hand-landed) plus a setting and tests; must act before the halt file (`:2230-2246`); exit 3 also means mismatch, so it needs the manifest record or a new exit code to tell this failure apart; needs its own count of 1 kept across a WATCHER restart (a failed Step 3 is not a B109 loop-back, `:4117-4118`); the loop (`agents/watcher_loop.py:1795-1817`) and dispatch (`agents/watcher_dispatch.py:279`) routes are separate. Cost: one more full Step 3 (about 105 to 110 s at 13 jobs). Leaves unsolved: a rig that returns and dies again, B135, the job record, hand starts; it throws away the other machines' good work.
- **Five owner questions with the agent's recommendations** (put to Michael at 09:05): (1) rig on which other draws were seen: stop; (2) cover `--step2-apply on`: yes; (3) re-score on localhost only: yes; (4) check again = localhost and the two history files, not rigs already accepted: yes; (5) Telegram text when a run finishes without a rig: yes, with the next WATCHER change.

## s266a finished: console fixes (report read in full)

Worktree `20261211-082545-s266a`, `docs/drafts/console_o2_20261211/READY_s266a.md`. All six s263a breaks fixed, each with a test. `live/` fixed in the package (new `cache_swap.sh`, used by the copy script and the runbook's copy and undo; kill-tested at every file step); limit: do not start the receiver during a copy. `o2_validate.py` (Beta-reviewed) has 5 new lines (closed list of "absent" setting names); the 44 real records still verify in a temp rebuild. Suites: 465 passed on the package, 450 on main; 16 new tests; s263a's attack file 6 passed. **New, not fixed:** the console counts `live/` toward its 100 MB limit while the receiver may store 2 GB; above 100 MB the console shows no historical record (reproduced); row text written, marked "Before the receiver is switched on" (`ROW_B111_s266a.md`). The old s258a runbook must not be used again.
- **s271a launched 09:04** (attack, budget 3): `cache_swap.sh` first, runbook followed literally on a stand-in, the validator lines, the three display breaks, the 100 MB problem, suites. First line says ready to land or not.

## Agents at 09:04 (from `ps`)

Running: s253a (B94), s254a (B123), s268a (one-dataset attack), s270a (REV9), s271a (console attack).

## Handoff export (owner 09:00, C)

One file staged so far (addendum 63). Waiting for his answer on whether duplicates and old files should be checked too.
