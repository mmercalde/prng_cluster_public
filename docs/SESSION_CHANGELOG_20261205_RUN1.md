# Session changelog - 2026-12-05 - Step 0-6 run 1, its fix list, and the day's owner rulings

Written by agent s109d (docs task) from the handoff files in `logs/e2e_session/` (main tree, git-ignored), the two run
trees and the agent reports named below. All times PST. No draw value appears here.

## Prior record

Searches: see `docs/drafts/item7_v1/RESULT_STEP0_6_RUN1_20261205.md` "Prior record" (same clone, same scope), plus
`grep -c` in `docs/TODO_CONSOLIDATED.md` for each ruling file name and topic (`19q`, `item7_3q`, `s105a`, `runs123`,
`runbook_fix_now`, `run1_window`, `make_cut`, `Google Drive`, `2026-02-26`, `A3-`, `s106a`, `s106x`, `run06r1`,
`tfm_gate_state`): none found except `fixpass` (`:88`, `:275`, other subjects) and `6-P2` (`:71-72`, `:112`, `:202`,
`:242`, `:424`, `:539`). Documents that decide this day's work: the ruling files in the table below. Label for every entry:
NEW to the repository (the rulings are in the git-ignored handoff only). Not searched: hosts, CTs, ser8, the private
state repository, Telegram history.

## Owner rulings and goes (verbatim files in `logs/e2e_session/`)

| Time | File | What the owner decided |
|---|---|---|
| 13:52 | `OWNER_RULING_item7_19q_20261205.txt` | Item 7 Lane 1: the lead's choices on s103b's 19 questions ("i agree with your choices-proceed"); three additions (R1 backup-list entry for `/home/michael/tfm_gate_state`, R8 skipped-draw counter, R12 proof test) |
| 14:30 | `OWNER_RULING_runs123_20261205.txt` | Go for run 1 after the Zeus storage work and s104a; cap one-off if the volume gate refuses; run 1's window not in slice B; re-arm netconsole; runbook text fixes deferred (superseded 18:02); OC values accepted; run 3 decided after runs 1 and 2 |
| 16:04 | `OWNER_RULING_item7_3q_20261205.txt` | s104a's three: pass test becomes `block_signflip` (per_draw_exact kept as a setting); `skipped_draws` kept in journal shape (a) and sealed record, hidden in the masked shape; back up `tfm_gate_state` except sealed per-try results |
| 17:52 | `OWNER_RULING_item7_s105a_3q_20261205.txt` | s105a's three: exact independent cross-check of the `block_signflip` p-value; `skipped_draws` hidden from the chooser even under full release; backup keeps only `declaration.json` and `arms_file.json` per try |
| 18:02 | `OWNER_RULING_runbook_fix_now_20261205.txt` | Fix the runbook now, before run 1; launch only after s106a and s106x finish |
| 18:18 | `OWNER_RULING_run1_window_20261205.txt` | Run 1 window: V1 post-B cut `[14453, 18068)`, anchor 1434, window 12, midday; run-local version name; `make_cut.py` as runbook P07a text plus a TODO row to land it as a reviewed script; runs 1 and 2 are shake-out runs; OQ-4 strict; run 2 same cut and anchor. Known: dataset ends 2026-02-26 (scraper 6-P2 not built) |
| 18:28 | `OWNER_RULING_fixpass_during_run1_20261205.txt` | The item 7 fix pass for s106x's A3-1..A3-4 may run during run 1 if it does not conflict (lead's conditions: nice, at most 4 lanes, CPU only, no `/dev/shm/prng`, no W/G self-test sections until run 1 ends) |
| 19:21-19:22 | `OWNER_GO_run06r1_20261205.txt` | "proceed" (P10); volume gate REFUSE recorded; cap one-off for run 1 only |
| 19:45 | `TODO_ROWS_PENDING_20261205.md:1`, `:5` | "add these required fixes"; yes to enabling linger on the three CTs |
| 19:48 | `OWNER_GO_run06r1b_20261205.txt` | "b) Recommended": start run 1 fresh in a new tree; halt flag cleared by the lead at the owner's choice |
| 20:20 | `TODO_ROWS_PENDING_20261205.md:8` | Telegram messages "totally out of context" (row R1-4) |
| 20:34 | `TODO_ROWS_PENDING_20261205.md:9` | Step 5 health grading on the fix list (R1-5) |
| 20:35 | `OWNER_RULING_B21_on_20261205.txt` | "you can mark the "B21" as on." Lands with the next landing set (s109b), in effect from run 2; not applied to the running run 1 |

## What was done

**Item 7 Lane 1 (walk-forward gate v1, CPU).** s104a answered three questions (ruled 16:04); s105a built them and raised
three more (ruled 17:52); s106a built the exact cross-check (`READY_ITEM7_CROSSCHECK_20261205.md`, sha256
`2ece128e…8b2`; two owner questions open: the settings 16 and `1e-12`, and whether the G19 bound at
`agents/walk_forward_gate.py:1383-1384` reads the same tolerance); s106x attacked it
(`ATTACK3_ITEM7_LANE1_20261205.md`, sha256 `7df9a1b1…d3d9`; four NEW findings A3-1..A3-4, three MEDIUM, one LOW).
s109e runs the fix pass (task brief `s109e-item7-fixpass`).

**Runbook for the three Step 0-6 runs.** s104p/s104p2 wrote the prior record and the questions ruled at 14:30; s107d
revised the runbook (section 13b); s106p proposed the run 1 window (ruled 18:18); s108d wrote the RUN 1 WINDOW revision
(section 13c; P07a cut script sha256 `7ba5afb8…ea41`). Pre-launch records 18:42: P02b code hashes on the three CTs and
VM101, P03 netconsole proof on .121/.155/.163 (`run06r1_20261205/logs/run06/p02b_*.txt`, `p03_ncproof.txt`).

**Run 1, first attempt (run06r1).** Cut made 19:17; P10 REFUSE 19:22 (one-off given); P11 19:27; launch 19:29:46;
Steps 0 and 1 passed (12,323 bidirectional rows); Step 2 exit 4 at 19:39:51: 75 of 100 CT trials had no survivors hash.
Cause: login linger off on the CTs. Fix 19:45: `loginctl enable-linger michael` in CT100 on all three hosts.

**Run 1, second attempt (run06r1b).** Fresh tree 19:48; cut 19:49 (same sha256 `6a4d1a9c…b31b`); P10 REFUSE 19:50
(one-off); launch 19:51:34; Steps 0-5 passed (Step 2 100/100 trials; P15b seed sets equal; Step 5 flagged CRITICAL three
times by legacy grading, retries 2/2); Step 6 refused at 20:38:51 (exit 1; Step 5 sidecar holdout window 1000, not 723).
After-checks P13-P16 20:45; evidence hashed 20:46. Full record:
`docs/drafts/item7_v1/RESULT_STEP0_6_RUN1_20261205.md`.

**Fix list R1-1..R1-7** (lead, 19:47, prior-record search 21:12): `TODO_ROWS_PENDING_20261205.md`. Build agents launched
21:16: s109a (`r16-holdout`), s109b (`watcher-fixes`: watcher_agent.py, training_health_check.py, watcher_policies.json),
s109c (`preflight-cleanup`: preflight_check.py, gpu_cleanup.py), s109e (item 7 fix pass), s109d (this docs task).

## Files written by this task (clone `/home/michael/tfm_worktrees/s109d/repo`, nothing committed)

- `docs/drafts/item7_v1/RESULT_STEP0_6_RUN1_20261205.md` (new)
- `docs/SESSION_CHANGELOG_20261205_RUN1.md` (new, this file)
- `docs/TODO_CONSOLIDATED.md` (rows added and updated)
- `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` (s108d's copy plus the linger check and halt-flag step)
- `docs/REMOTE_NODE_SETUP_CHECKLIST.md` (linger requirement)
- `docs/drafts/item7_v1/READY_DOCS_RUN1_20261205.md` (report, with sha256 of each)

## Still open at the end of the evening

R1-2..R1-7 (R1-6 blocks run 2); B21 landing; the halt flag `/tmp/agent_halt` from 20:38 (owner's call); s106a's two
questions; the A3-1..A3-4 fixes; landing `make_cut` as a reviewed script; the Google Drive backup (decided, not set up;
no ruling file found: UNVERIFIED beyond the lead's task text); dataset end 2026-02-26 (scraper 6-P2).
