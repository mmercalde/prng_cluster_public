# X-M1-ITEM59 R1 - Alpha review request to Gemini: a retrain that Chapter 13 asks for trains on the histories of the version it was graded on (M1 item 59, the cut to the request route; rows B129, B175)

**Base: `16b1e35c5f96b47183c636a2ac045a73233a0820`, not main's head.** Main's head when this was written is `1965846e4886f8b75b5f44b0763b8305bd457f61`. Since `16b1e35`, main changed one of the package's eight files: `chapter_13_orchestrator.py`, by M1 item 20 (`496fa25`; 34 lines added, 15 removed; `git diff 16b1e35 1965846 -- <the eight files>` shows nothing else). One context line of item 59 is among item 20's lines, the first line of `run_cycle` (item 20 added an argument, `held_lock`), so the package stops there on main and applies whole on `16b1e35`. The lead and the launcher decided that Gemini reads it on `16b1e35`; the refit onto main is one text job for its builder after item 25 has landed, with no new round.

**An open point, as a question (Q1):** item 20 moved `self._last_sealed_grading = diagnostics.get("sealed_grading")` inside its lock (main `chapter_13_orchestrator.py:440-455`, the assignment at `:444`). Item 59's `_request_approval` (this copy `chapter_13_orchestrator.py:400-411`) reads that value at `:408`, later in the cycle, when a trigger asks for approval (this copy `:605`, `:612`, `:619`, `:630`; on main those calls are at `:601-626`, after the lock is released).

Drafted by one Team Alpha agent (Claude, task s775a), 2026-12-24. It wrote none of the code under review. Codex built the package (cx-lg59 on `b7c5e93`; refit onto `16b1e35` as `package_lr59.diff` in the job cx-lr43); a Claude agent attacked it (l046a, on cx-lg59). Gemini reviews it in Beta's place, under the owner's yes quoted under "Request". The fix rounds of this item are used up (CLAUDE.md, proof routine item 4); what is left goes to the owner as fix or limit.

## Prior record

**Searches run**, 2026-12-24, on main `1965846e4886f8b75b5f44b0763b8305bd457f61` unless a line says otherwise. "The record set" means `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.

- S1 `/bin/grep -nE '^\| (B109|B119|B129|B135|B137|B175|B179|B224|B226|B209) ' docs/TODO_CONSOLIDATED.md`: rows at `:408`, `:418`, `:428`, `:434`, `:436`, `:474`, `:478`, `:522`, `:523`, `:508`. Read their first 160 characters.
- S2 `/bin/grep -n 'M1' docs/TODO_CONSOLIDATED.md | /bin/grep -E '\b(25|59)\b'`: 16 lines, each another use of the numbers (dates, sizes, row numbers). **No row of its own for item 59.**
- S3 `git grep -nE 'ITEM59|ITEM25|item 59|retrain_histories|run_pending|publish_request_binding' HEAD -- <the record set>`: no hit. **No request, review or ruling for item 59 is on main.**
- S4 `/bin/grep -nE '\b(25|43|59)\b' docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: `:51`, `:64` ("Reuse the existing dataset authority for 42/43/59"), `:90` ("42 + 43 + 59 | One identity requirement, shared implementation owner"), `:105` (59 among four off-main package comparisons), `:122` (stage B, 43). Read as lines.
- S5 `ls docs/exchange/to_gemini docs/exchange/from_gemini` and `git grep -nE 'ITEM25|ITEM59|ITEM18' HEAD -- docs/exchange/GEMINI_LEDGER.md`: the three Gemini threads on main are B123-D3, B179 and B39; the ledger has no line for item 59.
- S6 `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` (the review route, quoted under "Request"). Read.
- S7 the commits since the review base: `for c in $(git rev-list 16b1e35..1965846); do git diff-tree --no-commit-id --name-only -r $c -- <the 8 files>; done`. Only `496fa25` (M1 item 20) touches one of them, `chapter_13_orchestrator.py`. Its diff for that file was read whole (49 changed lines).
- S8 the relay on both bases: `docs/exchange/GEMINI_RELAY_PROTOCOL.md` has the same blob on `16b1e35` and on `1965846` (`8238184…`); `docs/exchange/` has no change between them. **The same check on the relay script itself could not be run by the drafting agent** (its session refuses any command that names it); the clone script checks it before the copy is used.
- The builders' and the attacker's prior records are in the records folder (`READY_lg59.md`, `READY_lr43.md` and `ATTACK_l046a.md`, first sections).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:90` | Item 59 with 42 and 43: one identity requirement; reuse `derive_histories()` and the existing dataset authority |
| `docs/TODO_CONSOLIDATED.md:428` (row B129) | WATCHER as the autonomous operator, owner 2026-12-10; the request route serves it |
| `docs/TODO_CONSOLIDATED.md:474` (row B175) | The Step 1 child handed the parent's frozen manifest digest (item 43's row, per `READY_lr43.md`, "Prior record") |
| `docs/TODO_CONSOLIDATED.md:418`, `:436` (rows B119, B137) | The two landings the refit `package_lr59.diff` was made over (`READY_lr43.md`) |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route: Codex-built code gets a Claude attack and a Gemini review |
| `CLAUDE.md` section 1 rule 3 | WATCHER may start a run by itself within its registered switches; agents never do |

**Labels**

| Item | Label |
|---|---|
| One version for train and holdout in a retrain | ALREADY RECORDED (strategy `:90`; `READY_lg59.md`, "Prior record") |
| The cut to the request route | ALREADY RECORDED (`READY_lg59.md`, "Cut table"; `ATTACK_l046a.md` section 2) |
| The attack's BREAK 1 to 5, GAP 1 to 11, NIT 1 to 4 | ALREADY RECORDED (`ATTACK_l046a.md`); NEW to the master list |
| Points 1, 2 and 4 of the attack closed before the switch goes on | ALREADY RECORDED as the advisor's order (2026-12-24 9:08 AM, given in the lead's brief); not on main |
| `tests/test_watcher_b109_loopback.py` run once with Optuna before landing | ALREADY RECORDED (`READY_lr43.md`, "Limits and landing proof"; advisor 2026-12-24 10:52 AM, given in the lead's brief) |
| Item 20's lock and item 59's later read of the sealed grade (Q1) | NEW (a question, read by s773a, not settled) |
| The code of the package | NEW |
| A row of its own for item 59 on the master list | none found (S2); text in `TODO_ROW.md` beside this request, not in the copy |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted as the lead's brief and item 18's request give it, not read by the drafting agent), the earlier rounds of item 59 (lf59, attack l017a, `COMPARISONS_l024a.md`), the attack's probe file and outputs, the builders' scratch (`/tmp/lg59-*`, `/tmp/lr4359.*`), item 43's package and its attacks, B119's records, and the M1 table the strategy refers to.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items; **item 59 was not one of them.** The advisor, not the owner, widened it on 2026-12-23 3:48 PM, under the owner's delegation, to every M1 item with a checked brief and no builder. The owner was told and could overturn it. **The advisor, not the owner, named item 59.**
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT. The package changes WATCHER's three approval entries (`agents/watcher_agent.py`), the request dispatcher (`agents/watcher_dispatch.py`) and Chapter 13's approval request (`chapter_13_orchestrator.py`, `chapter_13_triggers.py`), which decide what WATCHER launches for Steps 3, 5 and 6 and on which histories. Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `16b1e35c5f96b47183c636a2ac045a73233a0820`** (B137, an ancestor of main). This review copy is a clone of main, checked out at `16b1e35` without a branch, with `package_lr59.diff` applied and nothing committed. The build script refuses any other base, refuses a base that is not an ancestor of main's head, checks that the relay's files are the same on `16b1e35` and on main's head, and checks the sha256 of every file below.
- **The diff under review is `package_lr59.diff`** in the records folder (42,452 bytes, 26 hunks in 8 files).
- The package was built as `package_lg59.diff` on `b7c5e937406c26d4aa9eed63fa8958b56e7a4204` (`READY_lg59.md`) and attacked there by l046a on `c7f34e3` (only `docs/` changed between them, per the attack). It was refit onto `16b1e35` as `package_lr59.diff` (`READY_lr43.md`), because B119 (`6f70b93`) changed `agents/watcher_agent.py`, `tests/test_attack_s467a_b143_b144.py` and `tests/test_why_report_flags.py`. The refit changed the two history tests' undo steps (`READY_lr43.md`, "Competing hunks"); the builder reports that every other added and removed line matched lg59 exactly.
- Measured by the drafting agent (s775a) in `git archive` trees after `git init`, with `git apply --check -v --whitespace=error-all`:
  - On `16b1e35`: **all 26 hunks apply in place**, none moved. After `git apply`, the eight files hash exactly as `READY_lr43.md` lists them under "Item 59 alone" (table below). Five of the eight also equal `READY_lg59.md`'s list; `agents/watcher_agent.py` and the two history tests differ by B119 and the refit.
  - On `1965846` (main): `chapter_13_orchestrator.py` hunk 1 (`@@ -397,6`, the new `_request_approval` placed before `run_cycle`) **does not apply**: its last context line is `def run_cycle(self) -> Dict[str, Any]:`, which item 20 made `def run_cycle(self, held_lock: Optional[contextlib.ExitStack] = None) -> Dict[str, Any]:` (main `:402`).
- **No test has been run on this copy** with this exact tree by the drafting agent; the builder's runs are under "Proof".

### Files in the copy (package applied on `16b1e35`)

| File | Lines | Package (hunks) | sha256 in this copy |
|---|---|---|---|
| `agents/watcher_agent.py` | 5701 | 4 | `cdbb09851acddb6bc98af8dc85008880c935c1b807a7576367526bf4481ff65c` |
| `agents/watcher_dispatch.py` | 1285 | 9 | `16a97fa04daf3d385dcfa0c8e32f2ac262b8cbfe125220a6900b543c2902245b` |
| `chapter_13_orchestrator.py` | 1526 | 3 | `5a510ccb62815d0f411aad2ad1eb9d8cb954439e52fc3fad52cc77f0c2eabc55` |
| `chapter_13_triggers.py` | 1090 | 5 | `8f67ec837efb371ca1bd140c039e9777fcbcb4b55b4311d12c89cc54bc7c414f` |
| `tests/test_attack_s467a_b143_b144.py` | 249 | 1 | `fe6895286336ded62a317337c886d2dd0a463286fa56dd6b806e8a605d49eeb6` |
| `tests/test_retrain_histories.py` (new) | 249 | 1 | `08fd61539cb14d6f25be88fef26e9aa9b28bf10aefa6c0701dd8d512ba37e630` |
| `tests/test_why_report_flags.py` | 1481 | 2 | `463f49140b8ee86f391e2f11ea2322d229f1cb6d0b8293697630e0d3065928a4` |
| `watcher_policies.json` | 216 | 1 | `f5f1ce380700196b52e59eb23cc5ad041a94503c64924001fe30d7df325c8576` |

Line numbers in this request are those of this copy, unless "main" is named.

Records, in `docs/drafts/item59_gemini_r1_20261224/`:

| File | What it is | sha256 |
|---|---|---|
| `package_lr59.diff` | The package, against `16b1e35`. Read this first | `3354f0dc0bea6d4106959fb44271930165b37eee0422f414ec50f87c28e48af4` |
| `READY_lg59.md` | The builder's report on the last fix round (Codex, cx-lg59, on `b7c5e93`) | `631622734df25cf5e298beca95ceecf497d7e56a367a41060d96646b95914d3a` |
| `READY_lr43.md` | The refit onto `16b1e35` of items 43 and 59 (Codex, cx-lr43); item 59's part is "Item 59 alone" | `24c012dbafb1aeed434eb26a7d32e585fb528a203ac127e9eb33df44cbbdb392` |
| `ATTACK_l046a.md` | Attack on the last fix round (Claude agent l046a) | `ba75de9925cabdce08c1aa41eef32541a2aa4cd4da6dace1ce2a420b43c8b199` |

`second_59_after_43.diff` (item 59 on top of item 43) and item 43's own package are not in this copy. Please reach your own answers from the code first; the attack report is one reader's opinion.

## What is built

- **The switch, off by default.** `watcher_policies.json:17-22`, `"retrain_histories": {"mode": "off", "pool_grades": null, "primary_arm": null}`. Read by `enabled_policy` (`agents/watcher_dispatch.py:305`); `run_pending` (`:403`) takes the old range dispatch when it is off.
- **Three WATCHER entries hand over the request:** the two approval calls (`agents/watcher_agent.py:5054-5056`, `:5584-5586`) and `--retrain-request FILE` with the dispatch entry (`:5301`; dispatcher `:502`, `dispatch_learning_loop`).
- **Chapter 13 writes the version into the request:** `_request_approval` (`chapter_13_orchestrator.py:400-411`) calls `publish_request_binding` (`agents/watcher_dispatch.py:357`) with the cycle's sealed grade, and the manager stores it as `retrain_grade` for the step list [3, 5, 6] only (`chapter_13_triggers.py:488`, `:514-515`, `:641`, `:725-727`).
- **One build of both histories per attempt:** `_request_dataset` (`agents/watcher_dispatch.py:386`), `_dispatch_bound_request` (`:458`), `_request_step_params` (`:422`), `_verify_request_histories` (`:450`); the grade condition `_checked_grade` (`:327`) and `_grade_reference` (`:349`); B109's window, `_continue_request_window` (`:485`).
- **Tests:** `tests/test_retrain_histories.py` (new; `:106`, `:134`, `:170`, `:198`, `:213`), and the two history tests' undo steps (`tests/test_why_report_flags.py`, `tests/test_attack_s467a_b143_b144.py:237-240`).

## What is not built (the builder's own limits)

- The Step 5 manifest does not declare `holdout_history`, and `step2_apply` is unset in the Step 3 manifest; the enabled route refuses by name before a child starts (`READY_lg59.md`, "Limits and activation proof"; `agent_manifests/reinforcement.json`, `agent_manifests/full_scoring.json`, not in the package).
- The whole chain with real Step 3 workers, Step 5 fits and Step 6 is unproved; it is B129's activation run, after the owner's yes (`READY_lg59.md`, same section).
- Step 4 and Step 2 are outside the request route; item 26's per-swap comparison is outside the cut.

## Stated limits (the attacker's own sense)

The attacker's result (`ATTACK_l046a.md`, "Result"): **BREAK 5, GAP 11, NIT 4.** "The cut is complete. With the switch off, the package behaves as main does. With it on, the route does not work with the one manifest line: it needs two more settings, and the package names only one of them. Every step gets the right histories, but a retrain can still train on scores made from another version." "The switch ships off." Its table "For the advisor" says, for each finding, state, cut or rule:

1. **BREAK 1**, Step 5's `step2_apply`: "accident", "state: the route needs three settings, not one".
2. **BREAK 2**, two requests share the score file: "accident, also on main", "rule".
3. **BREAK 3**, request file ignored while off: "on purpose", "rule".
4. **BREAK 4**, loop-back window left open: "accident", "cut the window part, or state as a limit before both switches are on".
5. **BREAK 5**, traceback on a damaged grade file: "accident", "goes if the grade part is cut; otherwise state".
6. GAP 1 and GAP 3 (used or halted request on dispatch), GAP 4 (a daemon that froze another version: "restart WATCHER"), GAP 5 (26 of 32 faults not caught), GAP 6 and GAP 7 (unclear or silent refusals), NIT 1 to 4: "state".
7. GAP 2 (other step lists unbound): "on purpose (exact list)", "state".
8. GAP 8 and GAP 9 (Step 4, halt file, health check), GAP 10 (B35's test pins the manifests), GAP 11 (the grade condition): "rule".

**Before the switch goes on** (advisor, 2026-12-24 9:08 AM, as the lead's brief gives it): points 1, 2 and 4 of that attack, read here as BREAK 1, BREAK 2 and BREAK 4, must be closed. The switch stays off in this package.

## Proof

All numbers are CPU only, one test file at a time, on made-up files. No real Step 3, 5 or 6 ran anywhere.

| Run | Who, on which base | Result |
|---|---|---|
| `tests/test_retrain_histories.py` | builder cx-lg59, `b7c5e93`; l046a, `c7f34e3`; cx-lr43, `16b1e35` | 14 passed, all three (on main: exit 4, the file is new) |
| `tests/test_attack_s467a_b143_b144.py` | same three | 26 passed, all three; main 26 |
| `tests/test_why_report_flags.py` | cx-lr43, `16b1e35` | 32 passed; main 32 (cx-lg59: `::test_argv_builders_unchanged`, 1 passed) |
| `tests/test_watcher_dispatch_nollm_notify.py`, `test_watcher_b143_b144.py`, `test_watcher_b143_b144_proposal.py` | cx-lg59; l046a | 35; 61; 3 passed |
| `tests/test_watcher_b109_loopback.py` | cx-lr43, `16b1e35`: main, item 43 alone, both orders of 43 and 59 | 69 failed, 150 passed in each; 219 cases, 0 outcome differences from main. Optuna was not installed in that copy (`optuna=False`); two failure texts shown, `ModuleNotFoundError: No module named 'optuna'` and an `AssertionError`, the same on main. Item 59 alone: not run |
| Off is off: 157 made-up scenarios | l046a, `c7f34e3` | 153 identical to main; the other four: two tracebacks name the new function, `--help`, an unreadable `watcher_policies.json` (main runs, the package refuses) |
| Planted faults | builder cx-lg59: 5; cx-lr43: 4; l046a: 32 | 5 of 5; 4 of 4; 6 of 32 caught (GAP 5) |

**Before landing** (advisor, 2026-12-24 10:52 AM, as the lead's brief gives it; `READY_lr43.md`, "Limits and landing proof"): `tests/test_watcher_b109_loopback.py` runs once with Optuna installed. Not run by anyone: anything on main `1965846` or with item 20 present; the landing proof on `docs/PROOF_CORE_LIST.md`; `tests/test_b35_step2_pin_default.py` with the manifest line (GAP 10).

## Other packages on the same lines

- **Item 43** changes `agents/watcher_agent.py`, `tests/test_attack_s467a_b143_b144.py` and `tests/test_why_report_flags.py`, three of this package's files (`READY_lr43.md`, "SHA-256"). It is reviewed on its own. The builder made both orders (`second_59_after_43.diff`, `second_43_after_59.diff`) and reports both give the same files.
- **Item 25** (the trigger approver, with its part b) changes four of this package's files: `agents/watcher_dispatch.py`, `chapter_13_orchestrator.py`, `chapter_13_triggers.py` and `watcher_policies.json`. Its part b is with Gemini in its own thread (X-M1-ITEM25B R1). Item 59's refit onto main comes after item 25 has landed.

## Scope

In scope: whether, with the switch off, every entry behaves as on `16b1e35`; whether, with it on, a request carries one version from Chapter 13 to Steps 3, 5 and 6 and each step gets that version's histories; whether every refusal comes before the first child and names its input; whether the tests compare what they say; the attack's open findings as fix-or-limit questions; the open point of item 20's lock (Q1). All of it can be answered by reading.

Out of scope: item 43's own changes, item 25 and its part b, item 20's lock itself, the manifests and the Step 3 and 5 code the package does not change, the B129 switch-on list beyond the fix-or-limit questions, the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This change governs which histories a retrain that Chapter 13 asked for is trained and checked on. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Item 20's lock and the sealed grade.** On main, item 20 sets `self._last_sealed_grading` inside the lock (main `chapter_13_orchestrator.py:440-455`, `:444`); the daemon takes the lock before the cycle and the cycle releases it after the save (main `:710-719`, `:402`). Item 59's `_request_approval` reads the value at `:408` of this copy, from the trigger calls at `:605-630`, which on main come after the lock is released. When the package is refit onto main, can the value read at `:408` differ from the grade this cycle saved under the lock? Does anything item 59 publishes (`agents/watcher_dispatch.py:357`) need to happen while the lock is held? Out of scope: item 20's lock itself.

**Q2. Is off still off?** With `"mode": "off"` (`watcher_policies.json:19`), read `enabled_policy` (`agents/watcher_dispatch.py:305`), `run_pending` (`:403`), `dispatch_learning_loop` (`:502`), the three WATCHER entries (`agents/watcher_agent.py:5054-5056`, `:5301`, `:5584-5586`), `_request_approval` (`chapter_13_orchestrator.py:400-411`) and `chapter_13_triggers.py:514`, `:641`. Can any exit code, message, archive or step call differ from `16b1e35` other than the four the attack names (section 8)? BREAK 3 (`--retrain-request FILE` ignored while off) is on purpose (`tests/test_retrain_histories.py:191-193`): fix, or limit?

**Q3. One version from Chapter 13 to Step 6.** Read `publish_request_binding` (`agents/watcher_dispatch.py:357-385`), `_request_dataset` (`:386-402`), `_dispatch_bound_request` (`:458-484`), `_request_step_params` (`:422-449`) and `_verify_request_histories` (`:450-457`). With the switch on, does each of Steps 3, 5 and 6 get the histories of the version the request names, and is a change to a history between steps refused before the next step? BREAK 2 (two requests share `survivors_with_scores.json` and `models/reinforcement`): is this package the place to close it, given that main has the same exposure?

**Q4. The three settings (BREAK 1, GAP 10).** The route needs `holdout_history` declared in the Step 5 manifest and `step2_apply` on in Steps 3 and 5 (`ATTACK_l046a.md` section 3); the preflight checks Step 3's (`agents/watcher_dispatch.py:422-449`) and not Step 5's. Should the preflight refuse before Step 3 when Step 5's setting would refuse Step 3's rows? Out of scope: the manifests' contents.

**Q5. The loop-back window (BREAK 4).** Read `_continue_request_window` (`agents/watcher_dispatch.py:485-501`) against main's `run_pipeline` in `agents/watcher_agent.py`. With B109's loop-back also on, is the window left open after a full success? Cut the window part, or state it as a limit before both switches are on?

**Q6. The grade condition and refusals (GAP 11, BREAK 5, GAP 6).** Read `_checked_grade` (`agents/watcher_dispatch.py:327-348`) and `_grade_reference` (`:349-356`). Does the condition that the version has a governing grade with a checked seal follow from the requirement (strategy `:90`), or add to it? Does a grade-file line that is valid JSON but not an object (BREAK 5) or a null `pool_grades` (GAP 6, the shipped value) reach a traceback on any entry?

**Q7. Do the tests hold the code where it is right?** `tests/test_retrain_histories.py:106`, `:134`, `:170`, `:198`, `:213`, and the undo steps in `tests/test_why_report_flags.py` (package hunks at diff lines 808-889) and `tests/test_attack_s467a_b143_b144.py:237-240`. The attack's faults caught: 6 of 32 (section 10). Which of the uncaught, if any, must be held by a test before the switch goes on?
