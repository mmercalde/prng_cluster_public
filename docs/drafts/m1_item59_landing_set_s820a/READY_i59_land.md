# M1 item 59: landing set (s820a, 2026-12-24)

## Prior record

**Searches run** (s820a, worktree HEAD `7569cf9`, first command `git rev-parse --short=7 HEAD` printed `7569cf9`). "The record set" = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (the `TB_RULING_*` glob also covers `docs/TB_RULING_REQUEST_*`).

- S1 `/bin/grep -rlE 'ITEM59|item 59|retrain_histories|run_pending|la59|lo59|l123a|l114a' <the record set>`: no file. No row, ruling, request or review of item 59 is on main.
- S2 `/bin/grep -rlE 'B233|i59|item59' <the record set> docs/drafts` (this folder left out): no file. Row number B233 is free; B229 to B232 are taken (B229 by another landing, per the brief; B230 to B232 are on main at `docs/TODO_CONSOLIDATED.md:548`, `:550`, `:551`).
- S3 `git ls-tree -r --name-only HEAD -- docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts/item59_gemini_r2_20261224 docs/drafts/item59_gemini_r1_20261224 docs/drafts/m1_item59_test_20261224 | grep -ci 59`: 0. None of the paths this set lands is taken.
- S4 `/bin/grep -n 'item 26' docs/TODO_CONSOLIDATED.md`: row B225 (`:549`) only.
- S5 the records of item 25 part b's landing set (`i59/model/`), round A's hand landing (`docs/drafts/b129_round_a_refit_s798a/HAND_LANDING.md`, `PROOF_LIST_round_a.md`, `PROOF_RECORD.md`), item 9's landing set (`docs/drafts/m1_item9_landing_set_s803a/`), `scripts/owner_land.py:20-35`, `:80-92`, `scripts/gate12_parity_gate.py:174-185`.
- S6 the Beta requests of items 6, 27 and 47 on main (`docs/exchange/to_beta/X-M1-ITEM6_R1_*`, `X-M1-ITEM27_R1_*`, `X-M1-ITEM47_R1_*`), `/bin/grep -noE` for the eleven package paths.
- S7 every code place cited below, opened on a `git archive 7569cf9` tree with part b and this package applied.

**Documents that decide or record the subject:** the owner's word of 2026-12-24 5:42 PM (as the brief gives it; the ruling file is `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, not read here); his yes to the last round, 4:20 PM, and the advisor's 4:22 PM reading (`READY_la59.md`, "Prior record"); the strategy handoff `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:90` (one dataset version per retrain; as cited by READY_la59 and the R2 request); rows B129, B175 and B225 of `docs/TODO_CONSOLIDATED.md`; item 25 part b's landing set, which lands first and writes points (1) to (7) into row B225.

**Labels.**
- The package, the switch shipped off, the 468-case comparison, the configuration order, the stated limits GAP 1, 2, 3, 5 and NIT 1, 2: ALREADY RECORDED (`READY_la59.md`, "READY", "Configuration order", point 8).
- l123a's BREAK 1, GAP 2 to 9, NIT 1 and 2: ALREADY RECORDED (`ATTACK_l123a.md`, "Break", "Gaps and nits"). l123a GAP 1 (R3-SCAN): ALREADY RECORDED, closed by cx-lo59 (`READY_lo59.md`).
- The three refusal defects as item 26's work before the switch goes on: ALREADY RECORDED as the owner's word of 5:42 PM; NEW to the repository (row B225 points 8 to 10, row B233).
- Row B233 and the landing set itself: NEW. CHANGES A RULING: none.

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner ruling file), project files outside the repository, the packages of items 6, 24, 27, 43 and 47 (only the Beta requests of 6, 27 and 47 on main), item 25 part b's own ledger diff (`exchange/gemini_ledger_i25b.diff`, not given), the R1 round's records (`READY_lg59.md`, `READY_lr43.md`, `ATTACK_l046a.md`, `package_lr59.diff`, not given), the builders' and attackers' scratch and probes, and the relay's own test files (not opened).

## The refit behind item 54 (the TFM lead, 2026-12-24, 8:41 PM)

Item 54 (the test lottery) lands first and changes three of these files too. The package here is made anew on main `376c101` plus item 54's package (`git apply -3`, then `git diff`). Everything below was written before; where it differs, this section holds. The table under "What lands" and `landing_paths.txt` hold the refit's sums.

1. **One place clashed:** `tests/test_why_report_flags.py`, two lists of expected lines beside each other. Both are kept whole, item 54's first.
2. **One change of the program, made by the lead after both Gemini reviews:** `agents/watcher_dispatch.py` loaded `utils.gate_reservation` as soon as WATCHER was loaded (`from utils.gate_reservation import ReservationError` at its top). `tests/attack2_item7/test_gate_core.py` puts a stand-in of that module in place later and went red (5 of 40, found in the landing proof on SER8). The module is loaded where a refusal is caught now: a small function `_retrain_refusals()` gives the same exceptions to the same five `except` lines. What is refused, and how, is unchanged.
3. **Tests on the joined tree, VM101, one file at a time, CPU:** `attack2_item7/test_gate_core` 39 passed and 1 skipped (5 red before), `test_retrain_histories` 120, `test_why_report_flags` 32, `test_attack_s467a_b143_b144` 26, `test_b140_loop_staged_name` 35, `test_watcher_trigger_approval` 232, `test_watcher_dispatch_nollm_notify` 35, `test_watcher_halt_persistence` 59, `test_item54_inputs` 67, `test_practice_loop_item54` 46, `test_watcher_safety_repairs` 21 of 21.
4. **For the proof:** SER8 proved the package before this refit, 109 files. What the refit touches is the files with new sums and the tests that import `agents/watcher_dispatch.py`.

**Renewed 9:06 PM for the one line that item 54 got at the end** (`lp54_guard.diff`, in `tests/test_why_report_flags.py` only). Every `+` and `-` line of the package here is the same as before; the sum of that test file and of the package are new. Run on the joined tree with items 54, 59 and 47, 9:07 PM: `test_why_report_flags` 32, `test_attack_s467a_b143_b144` 26, all passed.

## The two lines of test_switch_check.py (the TFM lead, 2026-12-25; one path more, 31 in all)

Approved by the owner on 2026-12-24, 9:29 PM ("must be properly isolated so it cannot modify the actual development repository"); Beta agrees that it lands with this item, without a review round (9:34 PM). On 2026-12-24, 9:00 PM, a test run on the Kamrui with `GIT_DIR` set let the made-up repository of `tests/test_switch_check.py` write into the shared clone (`core.bare` turned to `true`; put back at 9:30 PM). `sh()` hands the caller's surroundings to git. Two lines right behind `sys.dont_write_bytecode = True` take every `GIT_` name out of them, the rule of `scripts/proof_select_measured.py:36`. No program changes. Tried by the advisor on scratch clones of `e08f9ba` under pytest with `GIT_DIR` set: the old file changed the clone, the new one changed nothing. **Its proof:** the file once on VM101, plain and once with `GIT_DIR` of a scratch clone.

The package here is made on main `e08f9ba` (item 54 is on it); all its other `+` and `-` lines are as before.

## What lands

Base: main `7569cf91bf116aca399faae009f5898c01c10da6` **plus item 25 part b** (`docs/drafts/m1_item25b_landing_set_s810a/package_i25b_land.diff`, sha256 `111955dc…`). The package is `package_i59_land.diff` (sha256 in `SHA256SUMS`): `i59/pkg/package_i59_on_25b.diff` (`c151a973…`) and then `delta_since_la59.diff` (`5cab7f0d…`, the corrected R3-SCAN count), made as one diff on a `git archive 7569cf9` tree with part b applied.

Proved (s820a, `git apply --check -v --whitespace=error-all` then `git apply`, no offset, no fuzz, each on a fresh `git archive 7569cf9` tree after `git init`):
- HEAD + part b + `package_i59_on_25b.diff` + `delta_since_la59.diff` = HEAD + `package_lo59.diff`: `diff -rq` of the two trees, no difference.
- HEAD + part b + `package_i59_land.diff` = HEAD + `package_lo59.diff`: `diff -rq`, no difference.
- The eleven files then hash as READY_lo59 lists them, 11 of 11 (`diff` of the lists: none).

| File | On `7569cf9` | After part b and item 59 (sha256) | Lines |
|---|---|---|---|
| `agents/watcher_agent.py` | modify (`6b97418a…`) | `61d6c7159b733cee8e7c35ff8fc710d89c3eedd768341785c4e38f110b58da4c` | 6066 |
| `agents/watcher_dispatch.py` | modify (part b: `6340a8e5…`) | `9096026b1e897415ee66c7d424a4a3a1f31307cb46b9969486ba8236250ea897` | 1402 |
| `agents/watcher_trigger_approval.py` | modify (part b: `283d2a1a…`) | `362ade373ffa6c495197ca1b51d06a800963f7cd3cc553b65b16c117a4112744` | 1031 |
| `chapter_13_orchestrator.py` | modify (part b: `0e66480f…`) | `b1f81dff35d012c876a794f21c087714bab6ebc73eeea2f6f1d91d7acb17dae0` | 1606 |
| `chapter_13_triggers.py` | modify (part b: `a4b7ae86…`) | `9a71fd5481d448b298bbe4974b1666a47aa799f5b6d227380ab6b02622205bbf` | 1238 |
| `tests/test_attack_s467a_b143_b144.py` | modify (`2d6aec88…`) | `57f298df0193f25271b219ee6ea5d9e107eddbda0cd52803e572d1045f8e77f2` | 251 |
| `tests/test_watcher_trigger_approval.py` | part b's; item 59 does not change it | `86fbff8a9eaecfbdb63ec0eff7fb001d50e8f53b8b26a86ab7769eb1dff136d9` | 2529 |
| `tests/test_why_report_flags.py` | modify (`bee74017…`) | `31f9e61265b466c75dbbb74584a99ddeccf422299aca7f9957132733bdf96785` | 2482 |
| `watcher_policies.json` | modify (`b987dc62…`) | `648cd144c2a1198e8485204d0d4d2dc7dbc9126e54ce29643d8ac26b78101f84` | 223 |
| `tests/test_retrain_histories.py` | new | `e595742142a15e9ef0f29b213df18971af5faa401f0ef474b346d4fb301d29ed` | 956 |
| `tests/test_watcher_safety_repairs.py` | modify (`f9530041…`) | `c402b51e6b0fa714eed99b08e20b05acd356d92c565d1188deecee38f2ca151b` | 681 |

Ten files change in this package; the eleventh is part b's test, listed because READY_lo59 lists it. Line counts are `grep -c ''`.

**B196 and item 50 land before this one.** Neither touches a file of this package (their path lists, `i59/before/`: B196 changes `agent_manifests/reinforcement.json`, `meta_prediction_optimizer_anti_overfit.py`, four test files and documents; item 50 changes `.gitignore`, `models/model_factory.py`, `prediction_generator.py`, four test files and documents). Both change `docs/TODO_CONSOLIDATED.md` and `docs/exchange/GEMINI_LEDGER.md`, as this set does. Two of B196's files are cited by this READY, not changed by it: `agent_manifests/reinforcement.json` (the overlap limit, `:192`) and `tests/test_b35_step2_pin_default.py` (configuration step 2, `:433`); their line numbers may move.

## What it does, in six sentences

1. When the switch `retrain_histories.mode` is on, Chapter 13 writes the dataset version and the draw it graded into the retrain request (`chapter_13_orchestrator.py` `_request_approval`; `agents/watcher_dispatch.py` `publish_request_binding`).
2. Each attempt of that retrain builds the training and holdout histories once, from that version, under Step 1's reservation rule, and Steps 3, 5 and 6 each get that version's histories (`agents/watcher_dispatch.py` `_request_dataset`, `_dispatch_bound_request`, `_request_step_params`).
3. The frozen dataset file is hashed again before each step, and a file that changed stops the retrain (`_verify_request_histories`, `agents/watcher_dispatch.py:485`; called before each step at `:637-638`, then the halt check at `:639`).
4. A refusal before the first step spends neither WATCHER's approval nor the cooldown: a repairable one keeps the approval and is tried again at the next look, a permanent one closes it and lets a fresh, valid request run for the same draw (`agents/watcher_trigger_approval.py:875-883`; table "Refusal disposition" in `READY_la59.md`).
5. A stop (halt) before the first step keeps the approval, and the four person paths leave the person's request pending and say that no step ran (`agents/watcher_dispatch.py:425`, `:516`, `:589-596`).
6. With the switch off, as shipped, WATCHER and Chapter 13 do what they did before, and `--retrain-request FILE` is refused with exit 2 and one line (`agents/watcher_dispatch.py` `retrain_option_error`; `agents/watcher_agent.py:5634`).

## It lands off

`watcher_policies.json:17-20`: `"retrain_histories": {"_description": …, "mode": "off"}` (opened on the final tree). **Nobody switches anything on with this landing.** `trigger_approver.retrain` stays at `person` (item 25; row B225), and WATCHER approves nothing before item 26 exists.

**What forbids "on" today, and which run turns it on.** A bound retrain is refused while `step2_apply` is not `on` in Steps 3 and 5 (`agents/watcher_dispatch.py:439-483`); the walk-forward gate's first real test (row B203) decides that switch. And WATCHER may approve nothing before item 26 is in. Item 25 part b, this item and item 26 are switched on together, in the first practice run in which WATCHER approves a retrain.

What "off" was measured against: the 468 made-up scenarios of l114a's probe, run on item 25 part b alone, on the item 59 tree with the switch off, and on main (`READY_la59.md`, point 8; `ATTACK_l123a.md` section "8 and 12"). 448 of 468 were the same byte for byte; the other 20 differed only in the traceback frames of a crash forced on purpose (they name the new function), and were the same with those frames removed. Exit codes, printed text, calls, notices and file contents were the same in all 468. `person` and `watcher` were both covered; times, ids and process numbers were masked. `--help` shows the new option. This is a measurement on made-up inputs, not on real data.

## Who built, attacked and reviewed it

- **Built** by Codex: cx-lg59, the refit onto `16b1e35` in cx-lr43, cx-ly59, cx-lz59, cx-la59; the R3-SCAN correction in cx-lo59.
- **Attacked** by Claude agents that wrote none of it: l046a (the round before R1), l114a (rounds ly59 and lz59: three breaks, all closed in la59), l123a (round la59: BREAK 1, GAP 9, NIT 2; "READY FOR GEMINI: no").
- **Reviewed** by Gemini in Beta's place (owner 2026-12-23 10:31 AM; the advisor named item 59, 2026-12-23 3:48 PM, as row B233's text gives it): X-M1-ITEM59 R1 on `package_lr59.diff` (Q1 NO OBJECTION; Q2 OBJECTION (LIVE), fixed: `--retrain-request` is now refused while off; Q3 to Q7 OBJECTION (THEORETICAL)); R2 on the final package (sha256 of the review `6fc924b4`): Q4 no objection; Q1, Q2, Q3, Q5 and Q6 objections called THEORETICAL.
- **Owner:** yes to the last round 2026-12-24 4:20 PM; 5:42 PM: "Yes. Proceed with item 59 as proposed. Land it switched off, correct the existing test, and transfer the three refusal defects to item 26 as mandatory pre-activation requirements."
- Gemini's reviews are not binding; Beta did not review this item.

## Before the switch goes on: the three refusal defects, item 26's work

The owner, 2026-12-24 5:42 PM: **"transfer the three refusal defects to item 26 as mandatory pre-activation requirements."** They go into row B225 as points (8) to (10), after part b's (1) to (7), each with a test in item 26's build (`todo_edit.diff`). Places opened on the final tree:

- **(8) Each new reason of a refusal is told, with what he can do** (l123a BREAK 1 and GAP 3). The notice goes once per approval and the reason is not compared (`agents/watcher_trigger_approval.py:883`, `notice_once` at `:396`; the log line is left out too, `agents/watcher_dispatch.py:616-624`); when Step 3 is blocked before its child, the notice says only "The first step did not reach launch." (`agents/watcher_trigger_approval.py:879`).
- **(9) Nothing is built again for the same refusal** (l123a GAP 2). A kept refusal builds both histories again at every look and leaves a folder each time (`agents/watcher_dispatch.py:505`, `tempfile.mkdtemp`); l123a's estimate was about 340 MB a day at a 30 s look, on 18,000 made-up rows.
- **(10) An error that is not on the list is told, not retried without a word** (l123a GAP 4). Today it is retried at every look with a traceback in the log and no notice (`agents/watcher_trigger_approval.py:856-858`).

None of the three can act while `retrain_histories.mode` is off: the kept-refusal path is only on the bound route (`agents/watcher_dispatch.py:598-604`).

## Every other stated limit, one sentence each

From READY_la59, "READY" (places opened on the final tree; la59's own numbers were a few lines off, l123a NIT 2):
- GAP 1: WATCHER accepts two different version identities in the grade authority and the request binding when each passes its own check (`agents/watcher_trigger_approval.py:664-667`, `agents/watcher_dispatch.py:389` `_request_dataset`).
- GAP 2: a hand-made person request can name a version without proving its release through `release_status` (`agents/watcher_dispatch.py:389`; `utils/dataset_release.py:578`).
- GAP 3: a bound request first approved by a person after the switch was turned off takes the old unbound route (`agents/watcher_dispatch.py:407` `run_pending`).
- GAP 5: two explicit dispatches of the same pending file at once can both start (`agents/watcher_dispatch.py:1236` `dispatch_learning_entry`).
- NIT 1: the history folder is created before the step settings are checked, so a settings refusal leaves a folder (`agents/watcher_dispatch.py:505`; l123a GAP 2: one at every look, point 9 above).
- NIT 2: the field `retrain_grade` carries the version, snapshot and target (`agents/watcher_dispatch.py:392-394`).
- Two overlapping retrains can share Step 3's scores and the live model folder (`agent_manifests/full_scoring.json:127`, `agent_manifests/reinforcement.json:192`); two WATCHER approvals cannot overlap, one claim guards them (l123a section 7).
- Chapter 13's standalone `--execute` and the other step lists keep their old routes (`chapter_13_triggers.py:877`, `:1185`; `agents/watcher_dispatch.py:598`).
- Recovery uses item 25's boot identity; an ambiguous launch is held for the owner (`agents/watcher_trigger_approval.py:553` `_reconcile`, notice at `:597-600`); after a child intent, launch failure and reconciliation are item 25's (`:860`, `:887`).

From l123a, the points that stay (besides BREAK 1, GAP 2, 3 and 4 above, and GAP 1, closed by cx-lo59):
- GAP 5: a kept approval that ran no step can still be used up by a reboot, a policy edit or a request change, and a fresh request for that draw is then refused as `CYCLE_ALREADY_APPROVED`, with no notice after a reboot (`agents/watcher_trigger_approval.py:583`, `:677`).
- GAP 6: with the switch on, `--approve` no longer asks whether a loop-back window forbids the start; it matters once `step1_loopback` is also on (`agents/watcher_dispatch.py:407`, the bound route).
- GAP 7: a refusal followed by a new request gives one message per request (6 requests, 6 messages; `notice_once`, `agents/watcher_trigger_approval.py:396`).
- GAP 8: 11 of l123a's 26 planted faults and 8 of l114a's 14 are not caught by the package's tests (`ATTACK_l123a.md` section "11 and 14").
- GAP 9: a kill between the launch note and the child's first journal line holds every later retrain, also after a reboot, and the notice asks him to "reconcile the existing approval", for which no command was found; item 25 alone does the same (`agents/watcher_trigger_approval.py:597-600`).
- NIT 1: Chapter 13's manager writes the old request back after a stop, over a newer one that arrived during the build (`chapter_13_triggers.py:763`).
- NIT 2 (line numbers in READY_la59 a few lines off) is a records point only; the places above are the final tree's.

From Gemini R2, read at their lines by the lead, 2026-12-24 6:37 PM; all hold, none acts with the switch off and a sound policy file:
- Finding 2: approving and dispatching read `watcher_policies.json` in the working folder, also when Chapter 13 was started with another file by `--policies` (`chapter_13_triggers.py:750` against `:586`, `:704`; `agents/watcher_dispatch.py:409`, `:417`), so with two files that say different things a request with a version could take the old route. No program or script of the repository starts Chapter 13's manager with another file (`grep` for `--policies`).
- Finding 3 widens l123a GAP 5: every way of closing a kept approval that ran no step writes a new reason (`agents/watcher_trigger_approval.py:428-436`), after which a fresh request for that draw is refused as `CYCLE_ALREADY_APPROVED` (`:670-677`); a restart closes it without a notice (`:582-583`).
- Finding 5: a damaged policy file makes the person's approval end as failed instead of staying (`agents/watcher_dispatch.py:409-412` lacks the mark that `:419-421` sets). This one can act with the switch off, but only while the file is damaged.
- Finding 6: ten planted faults that must be caught before the switch goes on: M04, M07, M08, M14, M18, M20, N11, N17, N26, N27.
- Finding 4: the three refusal defects lie in `agents/watcher_trigger_approval.py` and `agents/watcher_dispatch.py`, so item 26 must be allowed to change these files, not only its own new one.
- Finding 1: documents that the request's prior record did not name (`docs/WATCHER_POLICIES_REFERENCE.md:107-168`; rows B97, B203, B204 and B227; item 25's READY). None changes a point of this package.

**Findings 2, 3, 5 and 6 are closed in item 26's build, together with points (8) to (10): it is the same function, and 25 part b, 59 and 26 go on together.**

## Order of settings for a later switch-on

Nobody switches anything on with this landing. When the owner decides to, after item 26's points (1) to (10) of row B225 are built and tested, in this order (`READY_la59.md`, "Configuration order", and l123a section 9):

1. Step 5 manifest: declare `holdout_history` in `default_params` beside `lottery_data`; confirm Step 3 declares `train_history` and `holdout_history` and Step 6 `lottery_history` (`agents/watcher_dispatch.py:439`; `agent_manifests/full_scoring.json`, `reinforcement.json`, `prediction.json`).
2. `step2_apply` = `"on"` in the Step 3 and Step 5 manifests, Step 3's `config` and `survivors` set to the verified pair, Step 5's `step2_config` to the same pin. These also change ordinary runs, and the B35 test `tests/test_b35_step2_pin_default.py:433` goes red with them (measured by cx-la59 and l123a).
3. Chapter 13 in its actionable mode with `--pool-source sealed` and the intended `--dataset-pointer` (and `--sealed-arm` where needed); legacy mode, its default, gives no binding.
4. For automatic approval: item 26's `agents.watcher_retrain_grade.read_trigger_authority` in place (absent on main), and `trigger_approver.retrain` = `watcher` (shipped `person`; the setting l123a found not named in la59's list). Without the reader WATCHER waits as `AUTHORITY_UNAVAILABLE`.
5. `retrain_histories.mode` = `"on"` in `watcher_policies.json`, last. Changing the policy file closes any approval waiting at that moment (l123a GAP 5).

The manifest edits (steps 1 and 2) are under `agent_manifests/`, which `scripts/owner_land.py` refuses (`:87`): they land by the owner's hand, separately.

## Landing order and what to check first

Named to land before this one: B196, item 50, item 25 part b, items 6, 24, 27, 43 and 47. On the main of that moment (`M`):

1. **Code lines.** `git diff --stat 7569cf9 M -- agents/watcher_agent.py agents/watcher_dispatch.py agents/watcher_trigger_approval.py chapter_13_orchestrator.py chapter_13_triggers.py tests/test_attack_s467a_b143_b144.py tests/test_watcher_trigger_approval.py tests/test_why_report_flags.py watcher_policies.json tests/test_retrain_histories.py tests/test_watcher_safety_repairs.py` must show only part b's five files, with part b's sums (its `landing_paths.txt`). Anything more means a landing moved a line of this package. Found on main by reading the Beta requests: **item 47** changes `agents/watcher_agent.py`, `tests/test_attack_s467a_b143_b144.py`, `tests/test_why_report_flags.py` and `watcher_policies.json` (its file table, `X-M1-ITEM47_R1_ALPHA_REVIEW_REQUEST_rig_power_on.md:78-82`, base sums equal to `7569cf9`'s); **item 27** changes `watcher_policies.json` (`X-M1-ITEM27_R1_ALPHA_REVIEW_REQUEST_regime_day.md:96`) and `agents/watcher_loop.py`, which `agents/watcher_trigger_approval.py` imports; M1 item 6's request names none of the eleven. Items 24 and 43 have no request on main; the lead says three of the eight change `agents/watcher_agent.py` (47 is one).
2. **The package.** On a fresh `git archive M` tree after `git init`: `git apply --check -v --whitespace=error-all package_i59_land.diff`. If a hunk fails or moves, the package is refitted (context only) and its `+` and `-` lines compared, as round A's was (`docs/drafts/b129_round_a_refit_s798a/PLUS_MINUS_PROOF.txt`); the eleven sums then change and are recorded again. The undo blocks in `tests/test_why_report_flags.py` and `tests/test_attack_s467a_b143_b144.py` are where item 47 and this package meet first.
3. **The to-do.** `todo_edit.diff` is valid on `7569cf9` plus part b's to-do edit as rebuilt there (`ref/todo_edit_25b_on_HEAD.diff`; part b's own diff no longer applies on `7569cf9`). Once any other landing rewrites the top line, redo it by hand as part b's READY says: the last landing's "at this commit" gets its sha, its row's "this commit" too, this set's top line goes on top, row B233 goes after the last row (B232 or a later one), and row B225 gets the two changes of this diff. `<LEAD: part b sha>` (three places) is part b's landing sha.
4. **The Gemini ledger.** `ledger_edit.diff` applies while X-M1-ITEM9 is the last line (`7569cf9`). B196, item 50 and part b each add lines first; then the X-M1-ITEM59 R1 line (byte for byte the `+` line of the relay's `gemini_ledger.diff`) and the R2 line go last.
5. **Paths taken.** `git ls-tree -r --name-only M -- docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts/item59_gemini_r2_20261224 docs/drafts/m1_item59_test_20261224 docs/drafts/m1_item59_landing_set_s820a | grep -c 59` must print 0.

## Records not on main

The R1 request and review name `docs/drafts/item59_gemini_r1_20261224/` (`package_lr59.diff`, `READY_lg59.md`, `READY_lr43.md`, `ATTACK_l046a.md`); the R2 request names `delta_since_r1.diff`, `delta_since_r1_tests.diff`, `r1_refit_on_25b.diff`, `package_i59_on_25b.diff` and `test_correction_safety_repairs.diff` in `docs/drafts/item59_gemini_r2_20261224/`; READY_lo59 names `package_lo59.diff` and `delta_since_la59.diff` in `docs/drafts/m1_item59_test_20261224/`. None of these was given to s820a except `package_i59_on_25b.diff`, `package_lo59.diff` and `delta_since_la59.diff`, whose bytes land as this folder's `package_i59_land.diff` (not the same bytes: one diff of the two). They are not landed; those cites do not resolve on main. Lead, 2026-12-24: they are not landed; the bytes of the package are in this folder.

## READY

The package is ready to land at `off`, on `7569cf9` plus item 25 part b, after the targeted proof in `PROOF_LIST_i59.md` (not run here), as ONE commit by the owner's hand (`HAND_LANDING_i59.md`; `agents/watcher_agent.py` is hand-landed, `scripts/owner_land.py:86`). Paths: `landing_paths.txt`.

Base: `7569cf91bf116aca399faae009f5898c01c10da6` plus item 25 part b (`package_i25b_land.diff`, `111955dc7ea83c969c8ea549d541405ed026ca74e5d5befc052461b6b416092c`).
Proof and scratch folders: none left (s820a's test trees `/var/tmp/s820a_t.*` and scratch `/var/tmp/s820a_scr` are removed at the end of the job).

Nothing here measures hit rate.
