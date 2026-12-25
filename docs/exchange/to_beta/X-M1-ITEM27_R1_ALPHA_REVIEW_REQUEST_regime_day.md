# X-M1-ITEM27 R1: Alpha review request. CODE review before commit: a regime day in the loop is written up for a person (replay only, shipped off), and a lost decision no longer seals a draw twice

## Prior record

**Searches run** (s807a, 2026-12-24, in a worktree at `8b4c015`). `/bin/grep -rl -i -F -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/drafts` (`TB_RULING_*` includes the requests). Counts are files.

| Term | Files | Opened for this request |
|---|---|---|
| `item 27`, `ITEM27` | 0, 0 | |
| `loop_regime_search` | 0 | |
| `seal_without_decision` | 0 | |
| `double seal`, `sealed twice` | 0, 0 | |
| `CYCLE_RECORD_UNREADABLE` | 0 | |
| `s797a`, `s802a`, `s805a`, `s807a` | 0 each | |
| `READY_i27`, `m1_item27` | 0, 0 | |
| `test_b140_loop_staged_name` | 2 | `docs/exchange/to_beta/X-M1-ITEM17_R1_ALPHA_REVIEW_REQUEST_release_status.md:82`, `:146`; `docs/exchange/from_beta/X-M1-ITEM17_R1_BETA_REVIEW.md:26`, `:30` (item 17's test file) |
| `shown_text` | 1 | the same item 17 request, `:185` |

Also: no file name under `docs/exchange/` holds `ITEM27`, so this is a new thread. `grep -nE '^\| B(35|129|140|166|175|202|22[3-9]|23[0-9]) ' docs/TODO_CONSOLIDATED.md`: B35 `:345`, B140 `:451`, B175 `:486`, B202 `:513`, B223 `:212`, B224 `:534`, B226 `:535`, B230 `:536`, B225 `:537`, B231 `:538`; B227 to B229 and B232 have no row and are reserved. These numbers move when item 17 lands; the rows are named.

**What already records the subject** (rows are named, numbers move with every landing).

| Where | What |
|---|---|
| `CLAUDE.md`, "The learning loop", point 5 | a regime change is answered by a new window search (Steps 1 to 3), not more training |
| `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:471` | `c13_result.json` present, no `decision.json`: "recompute the decision". This package narrows it where a seal is found or a record may not be read (owner's yes below) |
| `docs/drafts/item6_v1/READY_ITEM6_LANE_A_20261130.md:226` | "A STOPPED cycle blocks the loop with no clearing command" |
| rows B175, B35 | the Step 1 child digest and the open hash items; approval waits on them (READY limit 1) |
| row B140 and X-M1-ITEM17 R1 | loop messages that name a staged version; item 17 closes it and lands first; this package stands on it |
| `configs/walk_forward_gate.json:6` | `"apply": "off"` on main |

**Labels.**

| Item | Label |
|---|---|
| A regime day in replay is graded and written up as a full-rerun request for a person | NEW to you (M1 item 27) |
| B2, the double seal after a lost `decision.json` | ALREADY RECORDED as a finding (`attack/ATTACK_s776a.md:44-48`), main's; fixed here on the owner's yes, 2026-12-24 12:14 PM |
| The new refusal and stop states after a lost `decision.json` | NEW to you (READY_i27_s807a, "What it does when `decision.json` is lost") |
| Limits 1 to 34 of the READY | NEW to you; each finding of an attack or read is named below with what happened to it |
| The comment `tests/test_b140_loop_staged_name.py:872` names a READY that was never written | NEW (READY_i27_s807a, "Files"); not changed |
| Anything that changes a ruling | none. The plan row `:471` is narrowed by the owner's yes, not overruled |

**Not searched:** the owner's ruling files under `logs/`, the hosts, SER8 archives, the private repository, project files not in the repository, the briefs of every round, the attacks' and reads' `out_*` files, logs and probes, and s792a's read itself (its findings stand in `i27/READY_i27_s797a.md:144-155` and `attack/READ_s802a.md`).

## Request

- **Review class: BEFORE COMMIT.** It changes the WATCHER loop's restart rule (`reconcile`) and adds a route to a full-rerun request; the loop is on the launch path of runs that count once real mode exists.
- **Base commit:** `c72540e3bd1280c4d78203f8b63880cf7452d542`, main once item 17 has landed. Every "the base" below means this commit.
- **Built on the base.** s807a: on a `git archive` tree of `8b4c015` with item 17's `package_i17_s801a.diff` (sha256 `1fca1630f28d2a8dd3b3fadcfa60ce56039d6c5b4f1a9fcd907168c5a43fed1c`) applied, `git apply --check -v` of the package passes with no moved hunk, and the five files it makes have the "after" sums below. The clone script checks the five "before" digests again on whatever base it is given.
- **Review clone:** `~/tfm_worktrees/i27-beta-r1-s807a-20261224` on VM101, made by `mk_i27_beta_r1.sh --base <the base>` (a `git clone --shared`). HEAD is the base, no remote, the package applied and not committed.
- **Records in that clone:** `docs/drafts/m1_item27_beta_r1_20261224/`, with `i27/` (package, the delta of the last round, two READYs, REPORT_s805a) and `attack/` (three attacks and the read s802a). Every record path below starts there.
- **Boundary:** write nothing except your review file. Run anything under a temporary directory. Synthetic data only.
- **Who did what:** built by Codex (lb27). Fix round 1 by Gemini (g922a); fix round 2 by Claude (s768a); the printed words by s783a; the double-seal fix by s787a and s797a, on the owner's yes of 2026-12-24 12:14 PM; the refit behind items 45 and 17, item 27's sites on item 17's list and three planted faults by s805a. Attacked by l031a (on lb27), s762a (on g922a) and s776a (on s768a); read by s792a (of s787a) and s802a (of s797a). None of them wrote what it attacked or read. This request is by s807a, which ran no test and no program of the repository.

Nothing here measures hit rate. No search can start: approval is refused before any step but 6 runs.

## What it is

Every line place below is in a `git archive` tree of `8b4c015` with item 17 and the package applied, read by s807a.

**Off as shipped.** `watcher_policies.json:201-204` adds `loop_regime_search` with `"mode": "off"`. `replay_regime_policy` (`agents/watcher_loop.py:1276-1283`) answers only when the workspace marker says `replay` and the section says `replay`; otherwise the cycle carries no `regime_policy` (`:1944-1946`) and the regime route is not entered (`check_and_decide` `:2174`). The loop still accepts replay workspaces only (`:298-299`).

**With the switch on (replay).** On a newly counted grade where Chapter 13 reports a regime shift (`regime_trigger` `:1296`, `regime_grade_eligible` `:1286`), the loop writes a full-rerun request for steps 1 to 6 (`FULL_REPLAY_STEPS` `:64`) that waits for a person (`_regime_waiting_msg` `:2090-2093`) and prints two command lines (`_regime_action_hint` `:2063-2077`). A day on which nothing can be proposed (policy changed or another node, `_regime_hold` `:2095-2101`; histories not pinned) is graded, noted and sealed `[6]` (`REGIME_NOT_PROPOSED` `:2149`). The request names an earlier rejected one it replaces (`_prior_rejected_regime` `:2010-2036`, `_regime_prev_tag` `:2080-2088`). Result and audit that disagree are noted, and the day goes on (`:2122-2126`).

**No search can start.** Approval of a full request prints the two lines and writes the refusal `REGIME_DISPATCH_UNAVAILABLE`, and the request keeps waiting (`approve` `:2650-2654`); `run_steps` refuses the full list again (`:2242-2243`). A rejection before the next draw seals `[6]` once; the approve line after the draw marks the request `APPROVAL_STALE` (`:2644-2649`, `:1774-1778`).

**The double-seal fix (s787a, s797a).** `reconcile` (`:1542`) first refuses a `decision.json` that is there but may not be read (`:1562-1567`). When `decision.json` is lost or damaged, with no `approval.json` (`:1568-1570`) and no `pending.json`, it asks `_seal_without_decision` (`:1594`, `:1679-1713`), which asks the existing `seal_class` (`:920`) before the decision is made again, with or without `pre_seal.json`:

| State | Now | Without the package (READY, "Both records lost"; s797a and s802a) |
|---|---|---|
| nothing sealed | decides again, `[6]` once | the same |
| finished seal, abstained too | `STOPPED/grade_without_decision` | sealed twice |
| partial seal; a ledger cut below the size `pre_seal.json` notes (`:939-943`) | `STOPPED/partial_seal` | sealed twice, or `step_failed` |
| seal from another dataset version, `pre_seal.json` there | `STOPPED/readback_mismatch` | second seal, `COMPLETE` |
| `pre_seal.json` damaged; ledger or receipts without read right; a first day's ledger gone; with nothing sealed, receipts of another size (`:1690-1695`) | start refused `CYCLE_RECORD_UNREADABLE`, nothing written (`_record_refused` `:1715-1725`) | sealed twice, or a crash |

s802a: two ledger lines for one draw in 0 of 855 cases with `decision.json` lost (main: 252). With `pre_seal.json` lost too and the ledger unable to show the seal, Step 6 runs again in 16 of 52 cases (READY limit 27). After a stop every later start is refused `LATEST_CYCLE_STOPPED` (`:1553-1554`); the loop can go on only in a new workspace, which the stop text says (`:1707-1712`).

**What is not built.** Starting the full rerun: it waits on B175 and B35 (READY limit 1). With the shipped thresholds the trigger cannot fire in a loop that runs only Step 6 (READY limit 2, `chapter_13_triggers.py:385`).

**Owner rulings, as the records quote them:** the owner's "Yes" of 2026-12-24 12:14 PM to fixing the double seal in this package (READY_i27_s797a, "The five points"; the ruling file was not read by s807a).

## Where the package meets item 17

This package stands on item 17. Item 17 adds a last check of every printed line, `shown_text` (`agents/watcher_loop.py:613`), and a test that lists every message site of the file (`tests/test_b140_loop_staged_name.py:809`, the list, and `:924-925`). In this tree every new printed line of item 27 goes through it: `self.out` is wrapped at `:1407`, and every refusal, the unreadable-record refusal with its error text among them, is printed through it at `:2790`. s805a refitted two hunks (the import block, `import shlex` after item 17's `import re`, `:29-30`; and `watcher_policies.json`, the section before item 25's keys) with no added or removed line changed (`i27/REPORT_s805a.md`, point 1), and put item 27's sites on item 17's list: four under `COVERED` (`:826-831`), the rest under `NO_VERSION_VALUE` (`:872-883`), and two tests, `test_item27_the_record_that_must_be_put_right` (`:484`) and `test_item27_the_lines_of_a_regime_request` (`:517`), with `test_8_item27_the_last_check_taken_away` (`:960`) showing both red without the check. Two effects outside replay, which the loop refuses today, are READY limits 32 and 33.

## Files

Hashes and line counts after the package, on `8b4c015` with item 17 applied (s807a, `git apply` in a `git archive` tree). The "after" sums equal REPORT_s805a, point 1, tree 2.

| File | +/- | Lines | sha256 before | sha256 after |
|---|---|---|---|---|
| `agents/watcher_loop.py` | 444/27 | 2791 | `247a886c58555f9b9f289bd8c12d3f40042176b0ca9c2753ba232633ca8c575a` | `357d25c479873c601e2f8acabb817524c2fc2a2cf1208ccfec80c6b7b015fbb1` |
| `tests/test_watcher_loop_lane_a.py` | 887/8 | 2998 | `9f14fece7ef95e1f97f27bddb103ec1a922975cc094e777956ff909e6fbc0a48` | `81c5d3309d5ea50c7d100a7d8137d206d34405f6540de2b3df5f1d52f1e928cf` |
| `tests/test_loop_entry_replay.py` | 232/46 | 854 | `7701314d314fe9d0dddc8b65ffd06ff943fc8fbcac2cf1fc94c9c949111e80ee` | `5708548c02d72cbffb82688128b94b73ca518ad702953f79738b5fff2d69e393` |
| `watcher_policies.json` | 4/0 | 222 | `b987dc62a0ca7b028e03cdceb695bb113bf8925fcf96efbcac8aa7a107b5e58d` | `70db205118f4eadce14aa11cfcbc773827f9edb9e0477878a0d4f5fbf840ef33` |
| `tests/test_b140_loop_staged_name.py` | 91/4 | 993 | `c9f439d20e26f123ebf9d6eaa93bed8ae2d104a37f860ab2c20f099db4f33dff` | `097dfac9313e67109af127cb7e4c06ca5943b98fcd20d78cc5d53a8b798988f3` |

| Record | sha256 |
|---|---|
| `i27/package_i27_on_17.diff` (what you review) | `8fb183de307307895b3f57d91fcb7af5c6506ec8e8a4d3007030975cd16a8852` |
| `i27/delta_since_s797a.diff` (test lines of the last round alone) | `645966c2e8f896f6efc27dbec477ab514d4a2b609113320150d8af6c976a0230` |
| `i27/READY_i27_s807a.md` | `30f7a56d0d1570cb5eee2c8b792683f266ac247cb4b2dfe15446123ceb2b736c` |
| `i27/REPORT_s805a.md` | `228dbb279426e9a7ca48431de54f6007394c5008671f6189fba3c1021e838ea0` |
| `i27/READY_i27_s797a.md` (the round before, with s792a's findings) | `8d4e78bb5d8e50d2874231fd4fcca562a33446378ae4f61023dfdd0c27b26002` |
| `i27/SHA256SUMS` | `28de871a497f070fd78659465ad43d39b40226c5a674e37d0818e8be0b596813` |
| `attack/ATTACK_l031a.md` | `7ec4d4c84ec9feb5b439182822f85b745e1eeed2a01489768f36302c6127cf35` |
| `attack/ATTACK_s762a.md` | `691ed9ec3d065fc223b50cfad537d23edc07f0c0be3de4c55d27dc5a162d7554` |
| `attack/ATTACK_s776a.md` | `c067a6c864d7124ca7a080387919964d88058fed899de16b3266364fe6d85f6c` |
| `attack/READ_s802a.md` | `3f300a3fe3250cdbd861ef82b15bdf8372d5359fd3f0c4f969c6d8da7564868f` |
| `attack/SHA256SUMS` | `5164799d66d8f286738786ea69c94564b6a1452f98ebf3671871f85140b104da` |

The `out_*` files, logs and probes of the attacks, the reads and s805a are not among the records. Where a finding names one, that is its writer's evidence as it names it.

**Where to look:** in `agents/watcher_loop.py`, `read_json` `:210-218`, `shown_text` `:613`, `seal_class` `:920` (the boundary check `:939-943`), `replay_regime_policy` `:1276-1283`, `_cycle_dirs` `:1382-1387`, `self.out` `:1407`, `reconcile` `:1542-1610` (the early look `:1562-1567`, the new call `:1594`), `_decision_binding` `:1636`, `_decision_refused` `:1652-1663`, `_reconcile_seal` `:1665`, `_seal_without_decision` `:1679-1713`, `_record_refused` `:1715-1725`, `_reconcile_approval` `:1727-1779`, `_prior_rejected_regime` `:2010-2036`, `_regime_action_hint` `:2063-2077`, `_regime_hold` `:2095-2101`, `_replay_decision` `:2103-2170`, `check_and_decide` `:2172`, `run_steps` `:2239-2243`, `approve` `:2632`, `reject` `:2683`, `main_entry`'s refusal `:2790`. In `tests/test_watcher_loop_lane_a.py`, G48 `:1970`, G49 `:2331`, G50 `:2563`, planted faults MA63 to MA76 `:248-300`. In `tests/test_loop_entry_replay.py`, E09 `:586`. In `tests/test_b140_loop_staged_name.py`, `:484`, `:517`, `:809-884`, `:960`.

## The attacks and the reads

### l031a, on lb27 (on `53e23ae`)

- **Result line,** `attack/ATTACK_l031a.md:22`: "**Result: BREAK 2, GAP 7, NIT 5.** I found no way to start Step 1 or a full rerun. With the switch off, valid input gives the same results as before. With the switch on, two ordinary situations end the loop, and it does not start again by itself."

### s762a, on g922a (on `6f70b93`)

- **Result line,** `attack/ATTACK_s762a.md:24`: "**Result: BREAK 6, GAP 5, NIT 4. Not ready for Beta.** Three breaks are in the code and three are in the tests. No search can start, no draw is lost to a kill or counted twice, nothing leaks, and off is off."

### s776a, on s768a (on `d563a51`)

- **Result line,** `attack/ATTACK_s776a.md:20`: "**Result: BREAK 2, GAP 4, NIT 5.** One break is in this package's printed text. The other is main's own. The six old breaks are closed. No search can start, off is off, and nothing leaks."

### s792a, read of s787a

- Its file is not among the records. Its findings, as `i27/READY_i27_s797a.md:16` lists them: B1, G1 to G5, N1 to N3. **BREAK 1** (B1: with `pre_seal.json` lost as well, the draw was still sealed twice, 72 of 243 cases) was fixed in s797a, with G1 (an unreadable `decision.json` stopped the workspace for good) and G3 (the refusal did not always name the file) (`READY_i27_s797a.md:24`, `:37`). G2, G4 and N1 to N3 are stated (READY limits 23 to 26, 20).

### s802a, read of s797a (on `ebb6f68`)

- **Result line,** `attack/READ_s802a.md:16`: "**Result: BREAK 0, GAP 3, NIT 5. Two runs the brief asks for were blocked:** the four suites, and the new pairs of point 2. Nothing I found holds the package, but this read is not complete without them."
- What happened to each: **G1** (three of its six planted faults passed G50) fixed by s805a: MA74 to MA76 caught by G50, G50 green without them (`i27/REPORT_s805a.md`, point 3). **G2** (the READY's last row too wide; a cut ledger stops for good) stated, READY limit 30 and the READY's table. **G3** (two older copies put back) run by s805a, stated as READY limit 28. **N1, N2** corrected in the READY ("Tests"). **N3** line numbers renewed. **N4, N5** stated, READY limits 31 and 30. Its blocked runs were run by s805a: the four suites and the both-records-lost pairs (READY, "Tests" and "Both records lost").

### Closed, in short

l031a B1, B2 (`ATTACK_s762a.md:24`, `:91`); l031a G4 and s762a B3, G2 (printed commands and exits: `ATTACK_s776a.md:70`, then the words of s783a); l031a G6 (the conflict is now noted, `:2122-2126`; `ATTACK_s762a.md:102`); l031a N1 (not on the hand-landed list), N4 (`ATTACK_s762a.md:105`); s762a B1 to B6 (`ATTACK_s776a.md:67-71`); s762a G1 (`ATTACK_s776a.md:94`), G3 and G4 (`ATTACK_s776a.md:68-69`); s776a B1 (the words of s783a); s776a B2 (fixed by s787a and s797a, read by s792a and s802a; what is left is READY limits 27 to 31); s792a B1, G1, G3; s802a G1; every line-number NIT.

### Still open, one line each, with what happened to it

| # | Finding, in short | What happened |
|---|---|---|
| s776a G1, s792a | An older cycle folder this user may not read crashes the loop on a regime day | stated, READY limit 17 (and 8) |
| s776a G2 | A hand-edited decision with a fixed hash seals `[6]` without a word | stated, READY limit 12 |
| s776a G3 | `approval.json` carries no hash; its reader is main's | stated, READY limit 13 |
| s776a G4 | 6 of 18 planted faults caught by no test (X01, X03, X06, X07, X08, X12) | stated, READY limit 18 |
| s776a N1 | A policy change at the last moment before `decision.json` leaves a request that can only be rejected | stated, READY limits 19 and 5 |
| s776a N2, s792a N3 | A record that is a JSON list, number or string crashes the loop | stated, READY limit 20 |
| s776a N3 | A forged link is printed as it stands, line breaks included | stated, READY limit 21 |
| s776a N4 | Lane A's G03 unsteady on both trees | stated, READY limit 22; the package does not touch it |
| s792a G2 | With the switch off, `{}` or another cycle's `decision.json` completes a sealed cycle without a word (main the same) | stated, READY limit 23 |
| s792a G4 | A rejected day with a lost `decision.json` ends `COMPLETE_RECOVERED` | stated, READY limit 24 |
| s792a N1, N2 | "start --loop again" needs the same flags; `make_loop_workspace.py` needs `create` | stated, READY limits 25 and 26 |
| s802a G2, N5 | A cut ledger stops the workspace for good | stated, READY limit 30 |
| s802a G3 | Two older copies put back: Step 6 runs again | stated, READY limit 28 (3 of 3, with and without the package) |
| s802a N4 | A refusal asks for records that never existed | stated, READY limit 31 |
| l031a G1 | 22 of its 32 planted faults caught by no test | not measured again: s776a reran only "the eight older faults planted in new text" (`ATTACK_s776a.md:94`) |
| l031a G2, G3 | The shipped thresholds cannot fire in a Step-6-only loop; cooldown hides a regime | stated, READY limits 2 and 3 |
| l031a G5, s762a N2 | Each regime day after a rejection proposes again; the link can name a very old rejection | stated, READY limits 4 and 9; the request names the rejection it replaces (`:2080-2088`) |
| l031a G7 | "the brief says Codex may not build this class of change (its [E6]); this build is Codex's" | the class of change was the words of lb27's brief. The owner's yes of 2026-12-24 12:14 PM covers the double-seal fix; everything else of the package ships off (`watcher_policies.json:203`). For the owner |
| l031a N3 | On a clean workspace approval first says `RESERVATION_MISSING` | not named again by a later attack or READY |
| l031a N5 | The old E09's three Step 1 selection legs exist nowhere now | not named again; E09 is the regime route's gate (`tests/test_loop_entry_replay.py:586`) |
| s762a G5 | Two of the builder's runners could not finish (no `base27/`) | those runners are not in the package; not named again |
| s762a N3 | The start line names neither the mode nor the policy file | stated, READY limit 10 |

Each "stated" is open to your objection under Q1 to Q7 or on its own.

## Test results

No test was rerun for this request. What the records say, one file at a time in `git archive` trees, CPU only. **s805a** ran behind items 45 and 17 (`2de7765` with item 45's and item 17's packages; its five files equal the "after" sums above), highest memory 557 MB. **s797a** ran on `e221909` with its own package, before the refit; those rows have not run behind items 45 and 17.

| Suite | Package | Without it | Source |
|---|---|---|---|
| `test_watcher_loop_lane_a.py` | 33 of 33 | 30 of 30 (G0, G1, G2, G4 groups, s797a) | s805a |
| Lane A planted faults MA63 to MA76 | 14 of 14 caught, each in one run | not there | s805a |
| `test_walk_forward_gate_loop_hook.py` | 17 | 17 | s805a |
| `test_dataset_histories.py` | 60 | 60 | s805a |
| `test_why_report_flags.py` | 32 | 32 | s805a |
| `test_watcher_halt_persistence.py` | 59 | not stated | s805a |
| `test_watcher_trigger_approval.py` | 88 | not stated | s805a |
| `test_b140_loop_staged_name.py` | 38 | 35 | s805a |
| `test_walk_forward_gate_apply.py` | 77, 1 skipped | 77, 1 skipped | s797a |
| `test_b179_no_final_before_target.py` | 13 of 13 | 13 of 13 | s797a |
| `test_b183_ledger_header.py`, with git history | 18 | 18 | s797a |
| `test_watcher_dispatch_nollm_notify.py` | 35 | 35 | s797a |
| `test_watcher_retries_zero_r18.py` | 32 | 32 | s797a |
| `attack2_item7/test_io_apply.py` | 16, 1 red | 16, the same red | s797a |
| `test_attack_s519a.py` | 7 of 7 | 7 of 7 | s797a |
| `test_proof_select.py` | 287 | 287 | s797a |
| `test_walk_forward_gate_blind.py`, one case left out | 225 | 225 | s797a |
| `test_watcher_b109_loopback.py` | 219 | 219 | s797a (item 45 has since changed this file) |

- **Both records lost:** the 52 cases of REPORT_s805a point 4, in the READY ("Both records lost").
- **Ordinary restarts:** 101 cases (63, 19 and 19) byte for byte equal to main once times, process numbers, hashes and folder names are replaced (s802a point 4, on s797a's package).
- **Off is off:** 30 scenarios on both trees, 99 differences, all process numbers and run times, measured by s776a on s768a (`ATTACK_s776a.md:79`), before the double-seal fix; 19 regime days with the switch off equal to main (s797a, s802a). Not measured again behind items 45 and 17.
- **Not run in any round** (READY, "Still to run in the landing proof"): `tests/test_loop_entry_replay.py` with this package (its harness clones; s776a ran it green on s768a); `test_b136_step5_all_families_failed.py`; `test_step3_history_guard.py`; one case of `test_walk_forward_gate_blind.py`. These are for the landing proof, `tests/test_loop_entry_replay.py` first.

## Stated limits

READY_i27_s807a, "Limits", 1 to 34. In short: 1 approval never starts the rerun; 2 and 3 the trigger cannot fire with shipped thresholds, cooldown; 4 and 9 the link; 5 a request saved before a policy change (`trigger_approver` in the same file); 6 damaged evidence or a second matching request stops the loop; 7 node list edited during a cycle; 8 the link says `unknown`; 10 and 11 the start line and the printed Python; 12 and 13 an edited decision, `approval.json` without a hash; 14 MA57 tests nothing; 15 a late rejection stops the loop, as the text says; 16 a stale request costs that draw's counted grade; 17 an older folder that cannot be read; 18 six uncaught faults; 19 a policy change at the last moment; 20 a record of the wrong JSON type crashes; 21 a forged link; 22 G03 unsteady; 23 `{}` or another cycle's decision with the switch off; 24 a rejected day with a lost decision; 25 and 26 the flags and `make_loop_workspace.py`; 27 both records lost, 16 of 52 sealed again without a word, 2 with two lines; 28 two older copies put back; 29 a `pre_seal.json` damaged for good; 30 the cut ledger; 31 a refusal that asks for records that never existed; 32 and 33 outside replay, about 1 in 100 request ids hidden and the label of a released path; 34 made-up draws only. Say if any is wrong.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. Both records lost: the day sealed again without a word.** With `decision.json` and `pre_seal.json` both lost, `_seal_without_decision` (`agents/watcher_loop.py:1679-1713`) calls `seal_class` (`:920`) with no boundary. When the ledger cannot show the seal (its line dropped whole or damaged, a first day's ledger damaged, emptied or gone, or a first seal from another dataset version), it returns `UNSEALED`, Step 6 runs again and the day ends `COMPLETE` with no word to a person: 16 of 52 cases, 2 of them with two ledger lines for the draw (READY limit 27). With `pre_seal.json` whole and the ledger and receipts both put back to an older copy, the same happens, with and without the package (limit 28). Is a stated limit enough?

**Q2. The stop that a cut ledger makes for good.** A ledger cut below the size `pre_seal.json` notes counts as an unexplained seal in `seal_class` (`:939-943`), so `_seal_without_decision` stops the workspace for good with `partial_seal` (`:1699-1712`), though the file could be put back; after a kill before any decision, a ledger without its last line end does the same (main: `step_failed`) (READY limit 30). Should such a ledger be refused, so that it can be put back, instead? And, with `pre_seal.json` lost, should a receipts file longer than the ledger explains be noticed (`:1690-1695`, which looks only while `pre_seal.json` is there)?

**Q3. An older folder that cannot be read.** On a regime day `_prior_rejected_regime` (`:2010-2036`) walks the older cycle folders through `_cycle_dirs` (`:1382-1387`) and `read_json` (`:210-218`, whose `is_file` at `:213` is outside its `try`). A folder this user may not read ends every start with a `PermissionError` (`ATTACK_s776a.md:52`); main does not walk there (READY limit 17). Is a stated limit enough for landing with the switch off, or must it be a refusal before landing?

**Q4. Records a person can change.** A `decision.json` edited into a "policy changed" or "other node" note, with `decision_sha256` recomputed (`:395-397`) and `pending.json` removed, passes `_decision_refused` (`:1591`, `:1652-1663`) and `_reconcile_seal` (`:1665`) and ends `COMPLETE sealed` with no word (limit 12). With the switch off, `{}` or another cycle's `decision.json` completes a sealed cycle without a word, on main too (`:1588-1593`; limit 23). `approval.json` is read before every other record (`:1568-1570`), and `_reconcile_approval` (`:1727-1779`) acts on its `state` with no hash (limit 13). Does this package make any of these worse, and which belong to this package and which to main?

**Q5. After a lost `decision.json`.** Is each new state the right one: `STOPPED/grade_without_decision` for a finished or abstained seal, `STOPPED/partial_seal`, `STOPPED/readback_mismatch` for a seal from another dataset version, and the refusal `CYCLE_RECORD_UNREADABLE` (nothing written) for the cases of `:1684-1698`? Can a cycle still be completed on a guess: with `approval.json` present, `reconcile` goes to `_reconcile_approval` (`:1568-1570`) before the new check, which completes a sealed cycle with `dec` as read at `:1730`, possibly `None` (`:1755-1759`; limit 24); and limits 29 and 31?

**Q6. What a person is told, before and after the draw.** The waiting text (`_regime_waiting_msg` `:2090-2093`, `_regime_prev_tag` `:2080-2088`, `_regime_action_hint` `:2063-2077`), the refusal after approval (`:2650-2654`), the unreadable-record refusal (`:1715-1725`, which carries the error text, and whose warning about a seal comes after "start --loop again", limit 31), the stop text (`:1707-1712`) and the later refusal `LATEST_CYCLE_STOPPED` (`:1553-1554`, "operator decides", which does not repeat "new workspace"). Before the next draw and after it, does each tell a person what to do, and does any lead a person to the move that stops the loop (limit 15)? All of them pass item 17's `shown_text` (`:1407`, `:2790`); outside replay it can hide a request id (limit 32).

**Q7. Off.** With `loop_regime_search.mode: off` (`watcher_policies.json:201-204`; `replay_regime_policy` `:1276-1283`), does anything differ from main beyond the double-seal fix? Places that run whatever the switch: `import shlex` (`:30`), `validate_steps(..., allow_full=...)` (`:406`, `:1639`), the full-list check in `run_steps` (`:2242-2243`), the conflict note (`:2122-2126`, reached only through `_replay_decision` from `check_and_decide` `:2174`), and `_seal_without_decision` (`:1594`, by design). The off measurements predate the refit (Test results).

## Not asked

Starting the full rerun (B175, B35), real mode, item 17's own review (X-M1-ITEM17 R1) beyond "Where the package meets item 17", and item 45 (landed). Your review is independent and not binding; the owner decides.
