# X-M1-ITEM47 R1: Alpha review request. CODE review before commit: WATCHER switches a rig on that its check could not reach, off as shipped

## Prior record

**Searches run** (s813a, 2026-12-24, in a worktree at `cbe9799`). `/bin/grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` includes the requests). Counts are files.

| Term | Files | Opened for this request |
|---|---|---|
| `M1 item 47\|M1-ITEM47\|X-M1-ITEM47\|M1-47` | 0 | |
| `rigpower` | 1 | row B170 of `docs/TODO_CONSOLIDATED.md` |
| `RIG_POWER_CONTROL_TUYA_REFERENCE` | 4 | row B170; three Beta reviews, where it is only a line of a `git status` listing (see "Earlier Beta answers") |
| `rig_power` | 0 | |
| `_power_on_missing_rigs\|_stop_signal\|RIG_OUTLETS` | 0 | |
| `l083a\|l090a\|l098a\|l107a\|l113a` | 0 | |
| `outlet` | 3 | `X-RIG-GPU-PROBE_R1_BETA_REVIEW.md:140`, its request (not opened), row B170 |

Also, in `docs/exchange/from_beta/` (`/bin/grep -rlniE`): `rigpower|rig power|RIG_POWER_CONTROL|tuya|outlet|power[- ]on|bring-up|smart.?plug` 5 files; `by itself|autonomous|unattended|without a person|no person` 18 files, of which `X-B129-ROUND-A_R1`, `X-B109-LIMITS_R1` and `X-LOOP-OVERVIEW_R1` are about WATCHER and were read at the hits. No file name under `docs/exchange/` holds `M1-ITEM47`: this is a new thread. Row B129 was read at its power sentence; row B170 whole. `docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md` was read at "GPU power supplies" (`:22-28`), "Rules of use" (`:123-130`) and "Known behaviour" (`:132-134`).

**What already records the subject.** Rows are named; their line numbers move with every landing that edits the to-do list (line at `cbe9799` in brackets).

| Where | What |
|---|---|
| `docs/TODO_CONSOLIDATED.md` row B129 (`:448`) | WATCHER as the autonomous operator; "for an unattended fleet start on the Tuya script switching the rig GPU power supplies" |
| row B170 (`:486`) | the power reference brought in line with the owner's helper; "`status` exits 0 when both reads fail" stated as a known gap |
| `docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md:125-130` | the rules of use: `on` only with Michael's go (rule 1), tell him each time (rule 4), what follows an `on` (rule 5), stop at a refusal (rule 6) |
| no row | M1 item 47 has no row yet (`TODO_ROW.md` beside this request) |

**Labels.**

| Item | Label |
|---|---|
| WATCHER switches a rig on by itself, only after its check stopped a step for that rig and its outlet read OFF; off as shipped | ALREADY RECORDED as the owner's requirement (2026-12-23 5:15 PM; released 2026-12-24 11:42 AM, code and tests only; 11:45 AM "Tfm already DOES THIS"; READY_l107a:169); NEW to you |
| An exception to rule 1 of the reference for WATCHER | NEW text, not edited (READY_l107a:166-176); the reference changes only with the owner |
| G1 to G6, N1 to N5 of the read l113a | ALREADY RECORDED (`attack/ATTACK_l113a.md:33-46`) |
| The findings of l098a | ALREADY RECORDED (`attack/ATTACK_l098a.md:32-45`) |
| The refit onto the base (two hunks, context only) | NEW (s813a, `refit/APPLY_CHECK.txt`) |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling files under `logs/`, the hosts, VM101 outside the worktree (so not the power helper), SER8 archives, the private repository, project files not in the repository, `docs/drafts/` as a whole, the briefs of l083a, l090a and l107a, and the probe and output folders of the attacks (not among s813a's inputs).

## Request

- **Review class: BEFORE COMMIT.** The package lets WATCHER switch rig power, and it sits in `run_step`, the launch path of the runs that count.
- **Base commit:** `35531b135e199c796aa21ee42aa4db2a6ee84354`. Every "the base" below means this commit. It holds B129 loop-back round A (`cbe9799`).
- **Built on `4128f4f`** by l083a and l090a; l107a refitted it onto `8b4c015` and made fix round 2 of 2, after attack l098a (READY_l107a:6, :44-57). Round A changed `agents/watcher_agent.py`, `tests/test_why_report_flags.py` and `tests/test_attack_s467a_b143_b144.py`. On `cbe9799`, `package_l107a.diff` applies with offsets in WATCHER (70, 104, 104, 104, 217 lines) and fails in two hunks of the test files by context only: round A put its own undo line at the place where the package puts its line. s813a wrote `refit/package_i47_on_main.diff`: the same 1367 added lines, in the same order, no removed line (a `cmp` of the two lists, `refit/APPLY_CHECK.txt` point 3); it applies on `cbe9799` with no offset and no fuzz. The clone script checks the six "before" digests on whatever base it is given.
- **Review clone:** `~/tfm_worktrees/i47-beta-r1-s813a-20261224` on VM101, made by `mk_i47_beta_r1.sh --base <the base>` (`git clone --shared`). HEAD is the base, no remote, the package applied and not committed: `git status` shows five changed files and one new one.
- **Records in that clone:** `docs/drafts/m1_item47_beta_r1_20261224/`, with `i47/` (the package as built, the delta of the last round, READY), `refit/` (the package on the base, its apply check) and `attack/` (l098a, and the read l113a). Every record path below starts there.
- **Boundary:** write nothing except your review file. Run anything under a temporary directory, with a HOME that holds no power helper. Contact no rig, outlet, helper or message route. Synthetic data only.
- **Who did what:** written by l083a, l090a and l107a (Claude agents; the names in its own header, `tests/test_why_report_flags.py:630`). Attacked by l086a (named by the read, not among these records), l098a on l090a, and read by l113a on l107a; none of them wrote any of it. This request is by s813a, which ran no test and no program of the repository.

Nothing here measures hit rate. It brings a rig back that WATCHER's own check found missing, and nothing more.

## What it is

When WATCHER's check before a step stops the step because a rig does not answer, and that rig's outlet reads OFF, WATCHER switches the rig on with the owner's existing power helper, tells him before and after, and runs the same check again until it lets the step go on or a time limit ends. The check is the one WATCHER has today; nothing else decides. It never switches anything off.

Line places are in the tree of the base with the package (`agents/watcher_agent.py` unless another file is named).

- **The setting.** `watcher_policies.json:209-213`, section `rig_power`: `"mode": "off"`, `"time_limit_seconds": null`, and the helper's two paths. `read_rig_power_policy` (`:1249-1256`) gives the section only when `mode` is `"on"`; absent or unreadable is off. With `mode` on and no number above 0 as the limit, nothing is switched and he is told (`:2671-2673`).
- **What the check saw.** `_note_check` (`:1265-1274`), called right after the check (`:2608`), keeps the check's own list of machines it could not reach and forgets the `on` of any rig the check reached. It never raises.
- **The connection.** In `run_step` (`:2843-2845`), only when the check did not pass and the run is not the loop's replay (`_loop is None`), `_power_on_missing_rigs` is asked; its answer takes the place of the check's answer. The rest of `run_step` is unchanged.
- **`_power_on_missing_rigs`** (`:2645-2755`). Every silent machine must be a rig of the run's own frozen set with an outlet in `RIG_OUTLETS` (`:1261-1262`, `:2699-2702`); Zeus is not in it. A rig whose `on` was already called and that no check has reached since is not switched again (`:2703-2706`). One `status` call (`:2708`); each rig must have exactly one line, naming its own switch, reading OFF (`:2709-2714`). Then per rig: look for a stop, tell him, look again, `on` (`:2717-2725`); `on` counts only on the helper's "OFF -> ON (confirmed via ...)" line, and `NOT CONFIRMED` or a non-zero exit is a failure (`:2686-2696`, `:2722`). Then the same check again, at the WATCHER poll interval, until it passes, stops being a hard stop, or the limit ends (`:2726-2737`). Every helper call runs inside the one limit (`:2677-2684`). Any failure ends in one last message and the step stays stopped (`:2738-2755`).
- **A stop.** `check_stop` (`:2663-2668`) asks main's `probe_halt` (both places of item 45's stop file) and the signal handler's own mark `_stop_signal` (`:2643`, set first in `_graceful_shutdown`, `:5224`; nothing sets it back).
- **Tests.** `tests/test_watcher_rig_power_m47.py` (1013 lines, new); the package's blocks registered in `M47_BLOCKS` (`tests/test_why_report_flags.py:636`) and taken out by `_m47_undo` (`:805`) in the two history tests (`tests/test_why_report_flags.py:2069`, `tests/test_attack_s467a_b143_b144.py:238`); the loop harness gets a HOME without the helper (`tests/fixtures/loop_replay/loop_harness.py:209-210`).

**It is off.** `rig_power.mode` is `"off"` on the base and in the package (`watcher_policies.json:211`); then `_power_on_missing_rigs` returns at its third line (`:2650-2652`) and the step is stopped as on main. Even with the mode on, the shipped `time_limit_seconds: null` switches nothing. READY_l107a:76 and the read (`attack/ATTACK_l113a.md:115-117`): with the shipped settings, output, answers, log and messages equal to the commit in 831 and 832 lines; with the blocks taken out WATCHER is the commit's file. s813a checked the last by text on the base: `refit/APPLY_CHECK.txt` point 5 a.

**Switching off is not in it.** The helper is called with `status` and `on` only (`:2708`, `:2722`); no `off` and no `cycle` (READY limit 11). The owner's words of 2026-12-23 5:15 PM name "on/off"; the conditions released on 12-24 are `on` only (READY_l107a:169).

**What he reads before the setting is on:** READY_l107a:27-42 (the page, 14 points), and the limits (READY_l107a:149-164). The read found the page not wholly true and four things missing (`attack/ATTACK_l113a.md:84-104`).

## Files

Hashes and line counts on the base (`cbe9799`), before and after `git apply` of `refit/package_i47_on_main.diff` (s813a).

| File | +/- | Lines after | sha256 before | sha256 after |
|---|---|---|---|---|
| `agents/watcher_agent.py` | 150/0 | 6154 | `6b97418a136ed2e1edd3dfefeb0f8845407945b52e39d41ede743988673899d9` | `6500b36d0d9f77ddae9eeff4e29ec6fc6e5e045832b1a5e14a4ecd24eab0c2a5` |
| `tests/fixtures/loop_replay/loop_harness.py` | 3/0 | 632 | `cafd700bc62bb58f3f1100e6d61cee78a67d7148cebe10a8c7d085e52201e13c` | `662ea2d145101492b4ab652cd9804b5f048889063e80aa8fce0b86ad04e43df6` |
| `tests/test_attack_s467a_b143_b144.py` | 1/0 | 251 | `2d6aec889e992160c1cdda9dcfdf15b02e8fa6a16180be340ca6861c3024a021` | `230bdbac8c16f121ee0c9ca4c74e982b5367c033abeb0fbdfed88068ffe67730` |
| `tests/test_why_report_flags.py` | 194/0 | 2409 | `bee74017418c6fd8689f7c65d43fe135b17c1b9404af5bc9299af3753bae7c38` | `433ea9bb21f07e440c12c89311846c3ea3d032f5c240fca13a843e12477d2cbe` |
| `watcher_policies.json` | 6/0 | 224 | `b987dc62a0ca7b028e03cdceb695bb113bf8925fcf96efbcac8aa7a107b5e58d` | `936b3916fe7bf2ee541c3435ac9a4e23e4a623d94b145253a5afecce77beaae6` |
| `tests/test_watcher_rig_power_m47.py` | 1013/0 | 1013 | new | `c73bd9da4ebccddd2849d50f10145184f59a85603fcf8ed4b81bbbed2799c309` |

| Record | sha256 |
|---|---|
| `refit/package_i47_on_main.diff` (what you review; applies on the base) | `19ee6ee7e091df9286d3ae068e5919845f2fc721d2f0df85c64b60b98d7e5f83` |
| `refit/APPLY_CHECK.txt` (the apply check and the proof of the added lines) | `9c4eb997f45fe3b813449e9978e1c015db3c4792bfdabaf628da1e4c10c81573` |
| `i47/package_l107a.diff` (the package as built on `8b4c015`) | `2ec6525fd9eaf258230a2e55ba34151cba9cc06ca80f6cd5e8e5caa186eea4e3` |
| `i47/delta_l107a.diff` (the last fix round alone) | `fc9b4fea9ce022b618e92b32cdc614c1ffb15e873f1716999de9fc2a70a41b5f` |
| `i47/READY_l107a.md` | `276f48107d6247642084362d8f9ef81a6d62277a3e0a0427a12504aa24c81a98` |
| `i47/SHA256SUMS` | `747644eca758a566c7177b962762fbf34811c6d144330843558b3d4ebb8faa40` |
| `attack/ATTACK_l098a.md` | `e235d734c3757b056fb5983ea708df7a7351e84c44ccf9e9f00e5bfcfda31c21` |
| `attack/ATTACK_l113a.md` | `81923028c96581732bb5e36334a66320c02c0d9eb740977063d7f5206c2aced4` |

READY_l107a:3 names `8b4c015` as its base (the read's N5). That is the commit it was built and proved on; the base of this request is the one above.

**Where round A meets this package** (`refit/APPLY_CHECK.txt` point 5; by reading and by text scripts of s813a, no test run). Round A's change to WATCHER is in other places (its nearest hunk ends about 30 lines before the package's first block). Taken out by `_m47_undo`, WATCHER on the base with the package is the base's file byte for byte; each of round A's 22 recorded hunks stands once in WATCHER with the package as without it, so the two undo lines work in either order. No mutant anchor of round A's suites changes its count. Round A does not touch `_graceful_shutdown` or `run_daemon`'s start-up.

## The attacks

### l098a, on package l090a

- **Result line,** `attack/ATTACK_l098a.md:21`: "**BREAK 0, GAP 6, NIT 5.** Both earlier breaks are closed."
- **What became of its findings** (READY_l107a:61-77; the read checked each, `attack/ATTACK_l113a.md:48-64`):

| # | Finding, in short | Now |
|---|---|---|
| G1 | a shutdown request lost in the daemon, a rig then switched on | fixed: the handler's own mark (`:5224`, `:2665`); the read: nothing switched after a stop, start-up included, save the instant of page point 12 |
| G2 | rigs switched on for steps that use no rig | stated on the page (point 3) and in the settings text (`watcher_policies.json:210`) |
| G3 | the last message can be false | fixed for the cases found then; the read's G1 and G5 are left |
| G4 | seven faults not caught | fixed: 7 of 7 caught |
| G5 | item 54 breaks two tests | changed: a one-line call is fine; the read's G2 is left |
| G6 | more limits | stated (READY limits) |
| N1 | second rig, "not known" after a confirmed `on` | fixed |
| N2 | cause of a crash, time limit | fixed for names ending in Error and Exception; the read's N1 |
| N3 | wording about keys | fixed (READY limit 5) |
| N4 | red under `/tmp` | the test no longer uses the tree's own path |
| N5 | disk and memory not looked at in the wait | stated (page point 13) |

### l113a, the last read, on package l107a

- **Result line,** `attack/ATTACK_l113a.md:22`: "**BREAK 0, GAP 6, NIT 5.** The lost shutdown request is closed: in no run was a rig switched on after a stop was on record, except in the instant that point 12 of the page names. No wrong outlet was switched. With the shipped settings nothing differs from the commit."
- This was fix round 2 of 2. What becomes of its gaps: not decided yet. Each stands below as its own line, none as a stated limit; they go to the owner in one question together with your answers.
- **One line each** (places in the tree with the package):

| # | Finding, in short | Place |
|---|---|---|
| G1 | a stop that also reaches the helper (Ctrl-C to the group) is told as a failure of the helper, and he is sent to the outlet | `:2686-2696`, `:2747-2748` |
| G2 | READY's list for item 54 misses two cases: a changed `check_all(step, ...)` line before the block of `_note_check`, and a call over two lines | `:2607`; `tests/test_why_report_flags.py:668`, `:792` |
| G3 | the page is not wholly true (points 1, 12) and misses four things: (a) the setting off does not stop a switch under way, (b) cards without power need a restart, (c) rule 5 after `on` is not done, (d) rig-6600 does not always start | READY_l107a:27-42 |
| G4 | 9 of 22 new planted faults caught by no test, among them F1 (the mark set last) and F2 (the mark used up by the first look) | `tests/test_watcher_rig_power_m47.py`; `:5224`, `:2665` |
| G5 | "Next" is wrong when the setting itself is the fault (no limit; helper missing) | `:2747-2750` |
| G6 | three tests at 1.5 s and one at 1 s, not 2 s as READY says; one red on a busy machine | `tests/test_watcher_rig_power_m47.py:212`, `:295`, `:558`, `:949` |
| N1 | of a crash only names ending in Error or Exception pass; a line after the traceback is passed on instead of the cause | `:2690-2693` |
| N2 | with item 45's setting, a stop file whose clearing could not be confirmed is told as "cannot be looked up" | `:2668` |
| N3 | SIGTERM to a WATCHER that is not the daemon ends it at once, without a last message: the handler is installed only in `run_daemon` | `:5269` |
| N4 | a key printed in pieces still passes (READY limit 5) | `:2692-2694` |
| N5 | READY's `Base:` line names `8b4c015` | READY_l107a:3 |

## Earlier Beta answers on this subject

| Review | Answer | This package |
|---|---|---|
| `X-RIG-GPU-PROBE_R1_BETA_REVIEW.md:140`, `:143` | the owner-only deployment, netconsole arming and recovery outlet are "appropriate"; a fresh pre-proof and live recorder sample "before bring-up" | departs: WATCHER brings a rig up with no person present and does not arm the kernel recorder (the read's G3 c; reference rule 5). That review was about the probe controller, not WATCHER |
| `X-B109-LIMITS_R1_BETA_REVIEW.md:52` (Q6) | "There is no check of human presence" (of the operator take-over) | the same fact here: WATCHER cannot know that someone works at a rig that is off (page point 5) |
| `X-B129-ROUND-A_R1_BETA_REVIEW.md:90` (Q2) | a shutdown before Step 1: no child, exit 0 | follows, by reading: a stop during the switch or the wait ends in `LoopbackStopped` and the step stays stopped (`:2665-2668`, `:2755`); not run here |
| `X-B129-ROUND-A_R1_BETA_REVIEW.md:5` (finding 1) | a safety halt before the first step leaves an approval pending | not reached: the package returns the check's own answer to `run_step`, which handles a stop as on main (`:2846`) |
| `X-LEDGER-RELEASE_R1`, `X-PWC-CACHE-RESET_R1`, `_R2` | the reference appears only as an untracked file in a `git status` listing (`:32`, `:36`, `:37`) | no answer on the subject |
| `X-RIG-GPU-FAULT_R2_BETA_REVIEW.md:58` | "observed surviving-rig power" in a fault report | no answer on the subject |

No Beta review answers rig power switching by WATCHER, `rigpower` or rule 1 of the reference.

## Test results

No test was rerun for this request. What READY_l107a:90-146 says, one test process at a time (highest memory 518 MB):

| File | Result |
|---|---|
| `tests/test_watcher_rig_power_m47.py` | 146; on the commit 109 red, 37 green; on l090a refitted 25 red; on l107a 0 red |
| `test_why_report_flags`, `test_attack_s467a_b143_b144`, `test_watcher_halt_persistence`, `test_watcher_applied_record`, `test_watcher_dispatch_nollm_notify`, `test_watcher_b109_loopback`, `test_watcher_loop_lane_a` | 32, 26, 59, 45, 35, 219, 30 pass |
| `test_step2_recheck_inputs_s109f`, `test_preflight_cleanup_r1_fixes` | 41 of 42, 21 of 29, the same on the commit |
| planted faults | 27 of 27 (READY); the read: 13 of its 22 (G4) |

All of these are on `8b4c015` (READY) or `f6f5ec3` (the read). **None was run on the base with round A**, and round A's own suites (`tests/test_watcher_b109_round_a.py`, `tests/test_gate12_b109_round_a.py`) were run by neither. **Not run** (READY_l107a:145): `test_loop_wiring`, `test_loop_entry_replay`, `test_why_report_auto`, `test_switch_check`, `test_proof_select`, most of the history guard. These are for the landing proof.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. A rig switched on after a stop is on record.** The last look for a stop before `on` is `:2720`; `on` is `:2722`. READY page point 12 and limit 1 name that instant. Can a rig be switched on after a stop is on record at any other moment: during the message at `:2719`, during the `status` call (`:2708`), during the daemon's start-up before its handler exists (`:5269`; READY limit 2), or by a second rig after the first (`:2717`)?

**Q2. The wrong outlet, or a reading that is not a clear OFF.** The outlet is chosen by the rig's `node_id` in `RIG_OUTLETS` (`:1261-1262`) for the endpoints of the run's frozen set (`:2699-2702`); the reading must be exactly one line of that rig with its own switch and OFF (`:2709-2714`); `on` names the rig, not the switch (`:2722`). Can an outlet other than the silent rig's own be switched, or one whose reading was not a clear OFF?

**Q3. His own stop reaches the helper (the read's G1).** A Ctrl-C at the terminal reaches WATCHER and the helper together; the helper's exit (-2) is raised as "did not succeed" (`:2686-2696`) and "Next" says "look at the rig and its outlet" (`:2748`). What should he be told then?

**Q4. The setting turned off while WATCHER is switching (the read's 4 a).** The setting is read once per stopped step (`:2650`); with two rigs the second is still switched on after the setting went off (`:2717-2725`). Only the stop file or the handler's mark ends it (`:2665`). Is that enough, given page point 5 (someone at the rig)?

**Q5. The shutdown mark.** `_stop_signal` is set in one place, first in the handler (`:5224`), read in one place (`:2665`) and never set back. The read's F1 (set last) and F2 (used up by the first look) go red in no test (`attack/ATTACK_l113a.md:129-130`). Is the mark a sound sign of a stop, and must a test hold each of the two?

**Q6. What WATCHER leaves undone after a rig came up.** Rule 5 of the reference (`docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md:129`) asks, after `on`: arm the kernel recorder again, stop `rig-power-telemetry.service`, check that CT100 runs. WATCHER does none of these. Does the check that follows (`:2732`, the same `check_all`) see any of them, and which not?

**Q7. While the setting is off.** With `mode` off: `_note_check` runs after every check (`:2608`), `watcher_policies.json` is read once more at every stopped step (`:2650`, `:1249-1256`), the handler sets its mark (`:5224`), and the loop harness runs with another HOME (`tests/fixtures/loop_replay/loop_harness.py:209-210`). Does anything differ from main while the setting is off, in output, answers, files or timing?

READY_l107a:178-187 holds the builder's own eight questions; they stand in the record and are not asked again here.

## Not asked

Item 54 and the order of the two landings (READY_l107a:81-88), the text for the reference document (READY_l107a:166-176), the first real `status` output (page point 14), the first real switch and turning the setting on (each the owner's own yes), and the GPU power supplies rule (`docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md:26`). Your review is independent and not binding; the owner decides.
