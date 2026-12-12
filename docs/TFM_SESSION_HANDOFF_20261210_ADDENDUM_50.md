# TFM session handoff 2026-12-10, addendum 50

Written 07:50 PST, 11 Dec 2026. Follows addendum 49; where they differ, this governs. Main clean at `176137a`.

## Owner 07:28 (verbatim in the ruling file, with a lead note giving the reasons he asked to be recorded)

Persistent workers, yes to all four:
1. "The 180-second recovery budget restarts after each completed trial. Record that this changes the certified cumulative rule, and why." Changes `docs/TFM_PROJECT_FACTS_SKILL.md` 2.32 section 14 ("cumulative across all episodes"). Why: a healthy worker in a long study would leave once small losses add up to 180 s; the restart is tied to a `trial_complete` with the worker's own allocation id and an unseen run id, which an orphan never receives.
2. "Rig workers recompile kernels every trial; the 3080 Ti keeps its kernels. Record the 4-of-4 warm / 0-of-8 cold fault lead as the reason." Lead L-7, `docs/LEADS.md:507`, tally `:590-592`, open.
3. "First build: a failed commit ends the study, and a worker that dies between trials is not replaced. Both name the cause."
4. "Send the design note to Beta as its own exchange, after the current queue. Include the rig starter in the build order."

Gate test: "bring the three run-sheet questions as one batch once you have checked the ruling file. It stays queued behind the per-swap check, as ruled yesterday. Building the older-model arm and the four smaller items is fine when a lane is free."

## Ruling file check for the gate questions

Lines 53-72 of `OWNER_RULING_four_track_lanes_20261209.txt`: 10:23 "queue the 300-draw test"; 10:18 "Do not start the card timing run until this is answered." No answer recorded to s193c's Q1 (cadence), Q2 (November thr3030 survivors; changes ruling R4) or Q3 (pools filled to exactly 100 distinct numbers). Batch sent to Michael at 07:50.

## B109: staged for landing

- s252a fresh-copy run at `176137a` (read by the lead): BASE `tests/test_why_report_flags.py` 32 passed, mutants 25/25; NEW (package + extra test) 32 passed, 25/25, `tests/test_watcher_b109_loopback.py` 219 passed twice. `watcher_policies.json:203` `"mode": "off"`. Record: `FRESH_COPY_s252a.md`.
- Staging folder `~/tfm_worktrees/b109-20261210` now holds: the four Beta-reviewed files (hashes `ae56091b`, `ccf50bd5`, `55925c6d`, `d9cf81af` unchanged), `tests/test_why_report_flags.py` (`0364c5a3...`, outside Beta's bytes), and 40 files in `docs/drafts/watcher_b109_20261210/` including `watcher_agent_s216a.diff` (the test needs it), `FIX_s241a.md`, `PROOF_s234a.md`, `FRESH_COPY_s252a.md`.
- The four tracked files are identical between `a1f7597` (the clone's base) and `176137a`, so the staged copies apply to current main.
- **Landing command for Michael:** `bash ~/tfm_worktrees/_briefs/20261210/land_b109.sh` (lists all 45 files, calls `owner_land.py --worktree b109-20261210 ... -m "..."`). It refuses while any `scripts_coordinator.py` process runs; one agent test was running one at 07:48, so a refusal with PROCESS-RUNNING just means run it again.
- After the land: X-B109-LIMITS is closed for the switch-off package; the switch-on list goes to row B129; master-list notes owed.

## Running

s253a (B94 option D), s254a (B123 fix 4), s255a (one-dataset). Budget in use 18 of 24.

## Owed by the lead, in order

1. After s253a/s254a/s255a: attack agent each; relays one at a time (one-dataset R1, B94 R3, then B123 R2 with a fresh go, then U-34 design R1).
2. When a lane is free: U1b (older-model arm) and the four gate-test items; update the U-34 design note with the 07:28 rulings and the rig starter before its Beta request.
3. Master-list staging for last night and this morning; Console O2 batch.
