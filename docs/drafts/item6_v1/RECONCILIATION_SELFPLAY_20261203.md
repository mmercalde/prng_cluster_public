# Selfplay reconciliation: what exists, what is landed, what is missing (2026-12-03)

TFM | 2026-12-03 20:35 PST | Prepared by Claude (Team Alpha lead) for Michael, on Team Beta's request relayed by him at 20:19.
**An inventory, not a design.** No code was changed. Nothing here is a ruling. Main = origin = public = `2aa1d7c`.
Owner, 20:40 PST, word for word: "Give it to Beta via relay. It should go in the repo also. We also need to fix the master todo list as it is false." and, of the unlanded selfplay and practice-stream work, "And it needs landed!"

## Prior record

**Searches run**
- Four read-only Opus agents on VM101 at `2aa1d7c` (subscription route, reports in `~/.local/state/api-agents/runs/20261203-2021*-s91[a-d]-recon/report.md`): (a) all branches and worktrees, each code file compared with main; (b) the 18 learning-loop rows, the cheap screen and Brief II against main; (c) the 117 owner files in `logs/e2e_session/` for approvals, limits and answers to open questions; (d) every route by which a setting reaches Steps 1-6.
- Lead, in full: project docs `NOTE_ALPHAGO_LOOP_FOR_SELFPLAY_20261121.md`, `TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`, `NOTE_TEST_LOTTERIES_AND_SEPARATION_20261127.md`, `NOTE_CH14_PROPOSAL_OWNER_CORRECTION_20261129.md`; repo `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md`, `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`, `docs/drafts/item7_v1/REPORT_SELFPLAY_SCORING_20261201.md`; branch notes `READY_LOOP_SELFPLAY_20261123.md` (selfplay-nn), `DESIGN_PRACTICE_STREAMS_20261123.md` (practice-streams), `PLAN_CH14_LEARNING_LOOP.md` (ch14-learn); Beta `X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md` (relay, 20:17) and Beta's chat addendum of the same evening.
- Lead spot-checks on the public clone at `2aa1d7c`: the screen and anchor flags in `window_optimizer.py:1855-1883`; `utils/step1_screen.py` present; no `step1_objective` in `agent_manifests/window_optimizer.json`; `record_event` absent from `modules/learning_telemetry.py`; `selfplay_orchestrator.py:245`, `:737`, `:886-939`; `scripts/diagnostics/e2e_walk_forward.py:812-834`, `:1254-1256`; no hits for `rca-gate`, `rca_trigger_mode`, `parameter_vocabulary`, `setting_applier`, `learner_queue`, `observed_skip` in any `.py`.

**Labels:** every status below is ALREADY RECORDED at its source; this document only gathers them. NEW as written facts: the cheap screen has no WATCHER manifest entry; the corrections in section 7. CHANGES A RULING: none.

**Not searched:** ser8 archives; the rigs; live state files on VM101; owner files that missed the agents' keyword search; whether files marked PARTLY differ in behaviour or only by later edits; gate and mutant counts are as the notes record them, not re-run. Not yet read by the lead, named by Beta in X-SELFPLAY-DESIGN R1 finding 1: `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`, `docs/DAILY3_CONSUMER_CONTRACT_v1.md:437-453`, `logs/e2e_session/OWNER_RULING_selfplay_contract_not_binding_20261123.txt`.

## 1. Designed and approved

| What | Owner's words or ruling | Record |
|---|---|---|
| Selfplay is separate, AlphaZero-like, continuous | "self play WAS designed to be seperate- and it was actually supposed to perform kil alpha -one ... I expected to to run continuosly" (11-24 15:34) | project doc `TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md` |
| It finds windows of opportunity | "why couldnt we just let an ml run through plays finding these widdows of opportunity" (11-24 15:37) | same |
| It reports; WATCHER applies | "I think it should be reporting rather than changing the main code. Watcher or ml or nn needs to actually make changes." (11-24 10:04) | `OWNER_RULINGS_pending_list_20261124.txt:2` |
| Any window; selfplay and ML adjust settings | "The sieve and /or ml / watcher needs to be able to choose any window." / "ultimately self play and ml need to be able to adjust these" (11-23) | `OWNER_DIRECTION_any_window_20261123.txt:1`, `OWNER_DIRECTION_ml_adjusts_window_20261123.txt:1` |
| Thousands of tries; the cheap screen | "Why cant the learner try thousands? We have a lot of compute" / "Sure." (11-23 20:17, 20:20) | `OWNER_GO_cheap_screen_20261123.txt:2-3` |
| Pruning: do not finish paths that look like failures | "pruning was someting like the alpha -go policy- it should be implemented still" (11-21 09:21) | project doc `NOTE_ALPHAGO_LOOP_FOR_SELFPLAY_20261121.md` |
| The gate is walk-forward on back draws | "self-play or walk forward was that gate or test on backdraws" (11-24 15:46) | owner-intent doc; `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10-29` |
| A route to hand WATCHER a proposed window | "4a. Yes" (11-24 10:10) | `OWNER_RULINGS_pending_list_20261124.txt:13` |
| The gate approves, not a person | "I don't want to be manually approving" (11-30 13:02) | `OWNER_RULING_no_manual_approval_20261130.txt:1` |
| Steps 1-6 as a callable script; test lotteries | "Steps 1-6 are almost a callable script ... watcher the inteligence"; the "test lottery" idea (11-27) | project doc `NOTE_TEST_LOTTERIES_AND_SEPARATION_20261127.md` |
| Practice streams teach how to learn | "Thus allowing TFM to 'learn HOW to learn'" (11-29) | `docs/research/chapter14/NOTE_OWNER_SELFPLAY_CORRECTION_20261129.md` |
| Promotion keeps the winner's changes | "Yes" to `promote_lineage = keep`, flipping only when landed, with his yes then (11-23 19:23) | `OWNER_RULING_defaults_20261123.txt:3,8,10` |
| Free range; Monte Carlo | "its supposed to be free range to find things"; "Monte Carlo=a large number of random plays" (12-03) | X-SELFPLAY-DESIGN R1 request |
| Room to learn | "I don't want TFM cornered into a box only able to learn or discover one thing." (12-01 07:16) | `OWNER_RULING_item7_q1_gate_slice_20261201.txt:1` |

**Limits he has set**
- The gate may apply only `step2_apply` and `step2_config` to start; "Not yet: selfplay directly" (`OWNER_RULING_item7_q7_allowlist_20261201.txt:2`).
- A pass is applied through the gate's active-settings file; code defaults stay unchanged (`OWNER_RULING_item7_q12_apply_and_gpu_20261201.txt:2`).
- The gate never starts a fleet or GPU run; those wait for his go (`OWNER_RULING_item7_q11_launch_20261201.txt:1-2`).
- Every default flips only when its work lands, with his yes at the time.

## 2. Coded and tested

**On main (all default off)**

| Piece | Commit | Notes |
|---|---|---|
| Cheap screen: `--step1-objective screen_hits / screen_rank` | `bd5eb56`, 11-24 | Recorded 15/15 gates, 13/13 mutants |
| Brief II: any-window anchor domain and holdout guard | `bd5eb56` | Recorded 18/18 gates, 12/12 mutants |
| Walk-forward driver with `selfplay_window` | `50cd683` | Nothing calls `selfplay_window` but its self-test |
| Hit-rate grader; settings-comparison harness (LL-4) | `76234eb` | |
| Vote harness; miss report | `f7227e3` | |
| Feature manifest and Step 6 schema check (LL-1); per-seed sieve features (LL-2); Step 5 column list (LL-3) | `7cac105`, `7f4505a` | |
| Chapter 13 loads models as Step 6 does (LL-6) | `c16f990`, `2384024` | |
| Signed attribution (LL-7); "what to extract" report (LL-8) | `43caf0b`, `a85adb1` | |
| Selfplay trains the NN (lane 1) | `5c0e8d2` | |
| Chapter 14 diagnostics waves 1-2 | `ba1d73e` | |
| Item 6 loop, replay workspaces only; K3 practice-only release; applied-settings record | `62b3ad7` | |
| Step 0-6 fixes: Step 2-3 batch, hash policy, stale chunk | `2b71e40`, `aa29a31`, `b7f2a8c` | |

**On branches only**

| Piece | Branch | Recorded tests |
|---|---|---|
| Selfplay proposer (LL-14) | `selfplay-nn` `1338194` | part of 10/10 gates, 34/34 mutants |
| Lineage and promotion (LL-13) | same | same |
| Hit and rank validation on walk-forward blocks, NN included (LL-12) | same | same |
| Trend incident record (CD-17) | same | same |
| Practice-stream library | `practice-streams` `f2c3b1e` | 21/21 gates, 37/37 mutants |
| Step 2 pieces: NN refit switch, parity compare, feature contract | `step2-repair` `930fa8b` | per its notes |
| Step 2 diagnostic harness | `pwc-offset` `9809d7e` | 21/21 gates |

All test figures are CPU fixtures. None is a hit rate on real draws.

## 3. Unlanded, and why

| Piece | Why |
|---|---|
| Selfplay lane 3 (LL-12, 13, 14, CD-17) | Moved from item 3 to item 6 on 11-27 so item 3 stayed small. Item 6's plan left it out and said it gets its own plan. That plan was never written. The branch code no longer fits main: lane 1 changed `selfplay_orchestrator.py`, and the validator imports two functions main does not have. |
| Practice-stream library | It is to-do item 8, recorded as not started, with no place in the build order. Q2 to Q5 were never asked. |
| Step 2 branch pieces | Item 4 was rebuilt on main instead. The NN refit switch is "piece C", not started. |
| Step 2 diagnostic harness | Its own question, land or keep as a draft, was never answered. |
| `tests/test_ll_wave2.py` | Replaced by new tests at landing. |

Five of the eleven work branches are now fully on main: `ch14-diag`, `anchor-brief2`, `e2e-map`, `e2e-vote`, `e2e-grader`.

## 4. Genuinely missing (no code on main or any branch)

| Missing | Plan row |
|---|---|
| Selfplay making its own survivors. The sieve half is switched off and calls a coordinator flag that no longer exists; on any failure it falls back to the configured survivors file (`selfplay_orchestrator.py:245`, `:886-939`; audit B14). | January two-phase design |
| A hit score inside selfplay's own loop. It scores by R squared on survivor rows and opens no draw file. | LL-12 (branch) |
| One list of everything the learner may change, with bounds | LL-15 |
| An applier that puts an approved change into a run and records it | LL-16; item 7 |
| The learner choosing windows through that applier | LL-17(a) |
| Selfplay requested automatically; a queue of proposed Step 1 runs | LL-18 |
| Continuous, restartable running | none |
| A trimmed, verified dataset for discovery, and the reserved-draws file | Beta R1 Q4 (LIVE); item 7 plan v3 B.2b |
| The runner that takes a test lottery through Steps 1-6 and the grader | PRAC-3; item 6 |
| The item 7 gate: allowlist, active-settings file, journal, rollback, stop file | item 7 plan v3 |
| Attribution gate on graded hits; regime trigger; per-seed skip shape | LL-9, LL-10, LL-11 |
| A WATCHER manifest entry for the screen objective, so WATCHER can pass it | cheap screen section 9 (draft diff only) |

## 5. The three cheap-screen questions

From `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md` section 10.4.

| # | Question | Status |
|---|---|---|
| Q1 | May Step 1's search score a window by its own pool hits or rank on the draws right after it, for a screen run only, default unchanged? | Partly answered. "#1 yes" (11-24 10:04) approved lining up the screen comparison run, and the code landed default off. No ruling names the objective switch itself. |
| Q2 | The screen picks windows by hits on draws before the held-back range. Is that allowed? | Answered. "Regarding #1 yes-ill follow your discretion." (11-24 11:11). The lead's rule: selection blocks before the held-back block only, never on it. |
| Q3 | Should the screen setting go into the parameter registry so WATCHER or an agent may propose it, or stay operator-only? | Open. |

Other open questions found: selfplay lane Q2 (which rule promotes), Q5, Q6; practice streams Q2 to Q5; learning-loop plan Q1, Q2, Q6 (count evening draws), Q7 (approve windows in batches).

## 6. Getting selfplay's findings into operational TFM

**Today no automatic route exists.** Every route starts with a person typing a command.

| Kind of finding | Route today | Missing |
|---|---|---|
| Step 1 window or sieve setting | By hand: the seven-key warm-start pin through WATCHER `--params` (`agents/watcher_agent.py:510-541`), one run | An automatic route; not on the gate allowlist |
| Step 2 or 3 scoring setting | By hand: `step2_apply`, `step2_config` | The gate (planned for exactly these two keys); selfplay as a requester |
| Step 5 model setting or column list | By hand: declared `--params` keys | An automatic route |
| Learned policy (filter, weight, mask) | Written by hand through `chapter_13_acceptance.py --promote`; read only by selfplay | Any reader in Steps 1-6 |
| Trained model | Only the pipeline's own Step 5 rebuild | A route for a selfplay-trained model |
| A rule that picks a strategy by conditions | None | Everything |

- **Records of what a run used:** the applied-settings record (off by default), the Step 1 pin record, the loop's child journal, checkpoint digests.
- **Undo:** nothing on main. Rollback and the stop file exist only in the item 7 plan.

## 7. Corrections to what the lead said earlier on 2026-12-03

1. **The cheap screen and Brief II are on main** (`bd5eb56`, 2026-11-24, default off). The lead said twice that evening that they were unlanded. The owner-intent document of 11-24 says "not landed" because it was written hours before the landing.
2. **The window range is no longer 0 to 100 only.** With `--derived-anchor-domain` on, Step 1 can place a window anywhere the data allows.
3. **Beta's R1 Q4 objection is about reuse, not about anything running today.** No selfplay run has read a reserved draw.

## 8. Shortest path to a continuous selfplay loop

Built from the existing designs only. Each step is a landing or a connection of something that exists, except where marked NEW CODE.

| # | Step | Uses | Needs from the owner |
|---|---|---|---|
| 1 | Run 1 of the Step 0-6 runs | Runbook on main | GPU supplies on; the go |
| 2 | Fix the dataset boundary for discovery: one reserved-draws file and a trimmed dataset copy | Item 7 plan B.2b; `utils/step1_screen.py` already refuses its confirmation blocks | Agree the reserved range (11-24: held-back block from index 14454; 12-01: gate slices by date) |
| 3 | First real screen run: a few hundred windows, random, scored by hits, on one card or the fleet | Cheap screen on main; Brief II on main | Answer screen Q1; the go for the GPU run |
| 4 | Confirm the screen's one declared winner once on held-back development draws | Walk-forward driver, grader, `compare_settings` on main | none |
| 5 | Land the small lane 3 pieces: trend record (CD-17), lineage fields (LL-13); land the practice-stream library | Branches `selfplay-nn`, `practice-streams`, rebuilt on main | Yes to land |
| 6 | Give selfplay the hit score through `selfplay_window` (LL-12), reworked for main | Branch validator as reference | Selfplay lane Q2 (which rule) |
| 7 | Replace selfplay's dead sieve stub with a call to today's Step 1, failing closed (NEW CODE, small) | Step 1 under WATCHER | none |
| 8 | Continuous, restartable running, with a queue of proposed runs (LL-18) (NEW CODE) | Screen resume by study; `request_selfplay` exists | Standing rule on what it may start by itself |
| 9 | Hand findings to the gate and apply them (LL-15, LL-16, item 7) | Item 7 plan v3; the pin route | Widen the allowlist beyond the two Step 2 keys |
| 10 | Practice streams through the test-lottery runner | Practice library; project note of 11-27 | Practice Q2 to Q5 |

Steps 2 to 4 give the first real answer to "does choosing windows by hits find windows that hit later", using code that is already on main. Steps 5 to 8 make it selfplay. Step 9 is where findings reach the running pipeline, and it is item 7.

## 9. The two Beta answers of 2026-12-03

- **Chat Beta** (owner consultation): the vision. Memory of all plays, four kinds of knowledge to hand over, reuse the existing walk-forward, production must consume approved knowledge.
- **Relay Beta** (`docs/exchange/from_beta/X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md`): Q1 no objection; Q2, Q3, Q5 suggestions; Q4 objection, LIVE: reusing the walk-forward data path with an untrimmed history would give discovery the draws past its seal. Keep lineage and the trend record; drop the one-field proposer as the main search. Finding 1: the request's prior record missed three governing records (named under "Not searched" above). Finding 2: the old outer coordinator call is already audit B14.
- They do not contradict each other. Neither mentions the cheap screen or the 18-row plan.

## 10. To-do corrections owed (owner 20:40: the master to-do list "is false")

Rows of `docs/TODO_CONSOLIDATED.md` at `2aa1d7c` that state less than the record shows:

| Row | Says | Record shows |
|---|---|---|
| `:82` item 8 | "Practice streams NOT STARTED ... the practice stream itself (K6) is not built" | The library is built and self-tested on branch `practice-streams` `f2c3b1e` (21/21 gates, 37/37 mutants recorded), not landed. Not built: the runner through Steps 1-6 (PRAC-3), the switch register (PRAC-4), the scout. Q1 yes; Q2 to Q5 open. |
| `:44`, `:61`, `:209`, `:210` lane 3 | "not built" / "NOT BUILT" | Built and self-tested on branch `selfplay-nn` `1338194` (10/10 gates, 34/34 mutants recorded), not landed; it needs rework to fit main after `5c0e8d2`. |
| section 0 | no row | Cheap screen and Brief II: LANDED `bd5eb56`, default off; never run on real draws; no WATCHER manifest entry for `step1_objective`; screen Q1 partly answered, Q3 open. |
| section 0 | no row | The learning-loop rows LL-1 to LL-18 with today's status (section 2 and 4 above). |
| section 0 | no row | CD-17: main calls `record_event` (`selfplay_orchestrator.py:1408`), the method does not exist, and the error is swallowed (`:1415-1416`). |

## 11. Waiting on the owner's hand

- The relay left three files in the main tree for round 1: `docs/exchange/LEDGER.md` modified; the request and Beta's reply untracked.
- Cost of the evening's agents (subscription route, would-have-cost at API rates): $2.38 + $3.63 = $6.01. API credits unchanged at $4.00 available.

## 12. After Beta's round 2 (2026-12-03 21:00 PST)

Beta reviewed this file at sha256 `61d9617ff106b50072f27caa62399724678a9e8416a2a5cbd76254f34f463cbc` (sections 1 to 11 above, unchanged). Its review is `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md`, landed with round 1 at `c513ffc`. Positions: Q1, Q2, Q4, Q5 SUGGESTION; Q3 OBJECTION, LIVE. Beta's reviews are not binding. The corrections below are accepted by the lead; where a line above disagrees, this section governs.

**Corrections to the inventory (Q1)**
- Section 2 heading "all default off" is too broad. The harnesses are explicit tools; defaults are per switch.
- Section 2 omits two landed pieces: the seal-and-grade link `d1dfa3f` and the outcome-known log K1, K2, K5 `2eb65de`.
- The cheap screen had a later fix: `4075a8b` (refuses a repeated date and session; recorded 16/16 gates, 15/15 mutants). Checked by the lead on the public clone.
- Both Brief II keys are in the WATCHER manifest. `step1_objective` and `screen_config` are in neither the manifest nor the registry. Checked by the lead (`agent_manifests/window_optimizer.json:66-67`, `:277-278`).
- LL-5: main has a development emitter in the vote harness that writes `ranked_predictions.jsonl`; Chapter 13 reads `predictions/ranked_predictions.json`. The operational producer is open.
- LL-16: the N1 applied-settings record is on main; the item 7 applier is open.
- LL-17(b): the screen CLI is on main; the WATCHER route is open.
- Section 4, hit score: read "missing from the integrated main path", not "missing".
- Section 6: WATCHER can already dispatch a supplied `selfplay_retrain` request (`agents/watcher_dispatch.py:564-574`), and the Chapter 13 request writer exists (`chapter_13_triggers.py:863-918`); nothing applies a finding. The manual promotion parser drops the transforms, parent and fingerprint. Not re-checked by the lead: UNVERIFIED.

**Corrections to the open questions (Q2)**
- Screen Q1: the hits-only development objective counts as answered within the 2026-11-24 scope. Not ruled: rank as a selection objective; the GPU launch go.
- Lane 3 Q2 splits in two: the discovery score is a design choice; the promotion rule is already set by item 7 (beat the incumbent and k/1000).
- Add: item 8's place in the order; the gate's result-release policy; any direct selfplay intake or new apply keys.

**The live objection (Q3) and what it changes in section 8**
- Step 3 as written cannot run. The screen needs `--derived-anchor-domain`, and that flag refuses any strategy other than bayesian (`window_optimizer.py:2059-2085`, checked by the lead). Either both arms use the Bayesian route and differ only in objective, or the existing random sampler (`window_optimizer_bayesian.py:1023-1047`) is connected through the screen path and proved first. Not ruled by the owner.
- Step 2 is harder than written. Beta: a cap at index 14454 still admits the two slices reserved for the item 7 gate, A `[4402,9428)` and B `[9428,14453)`, and cutting the middle out shifts draw positions. Use a verified eligible contiguous prefix, or bring another bounded input to review. The slice numbers are Beta's: UNVERIFIED by the lead.
- Run 1 does not wait for any of this. Artifacts made from the full history are not eligible for discovery until their input horizons are proved.
- Before continuous running: one report-only play, with a new Step 1 result bound to its arm and origin, and a failed sieve recorded as a failed play.

**Landing the branch work (Q4)**

| Piece | Disposition | Review class |
|---|---|---|
| Trend record (CD-17) | Rebuild on main with an explicit write-failure diagnostic, observe-only | After commit |
| Lineage fields (LL-13) | Port as optional fields, old promotion behaviour the default | After commit while inert; before commit once a counted path trusts it |
| Practice-stream library | Rebuild as an opt-in tool; keep full stream, truth and seeds outside the learner's workspace | After commit for the isolated tool |
| Hit validator (LL-12) | Rework first: it imports two functions main does not have | Before commit once it counts |
| Proposer (LL-14) | Rework first: an optional research tool, not the main search | Before commit once it counts |

**Records still to carry into the working conclusions (finding 1):** `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`, `docs/DAILY3_CONSUMER_CONTRACT_v1.md:437-453`, `OWNER_RULING_selfplay_contract_not_binding_20261123.txt`, the K6 section of `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:156-162`, `OWNER_RULING_step06_three_runs_20261203.txt`. Not yet read by the lead.

**Owner, 21:04 PST, word for word:** "#1 yes ,1st thing tomorrow we run run 1. Is everything straightener out and in the repo and on the master todo list? We need a new chat window with  this new task."

**To-do list:** corrected in the same landing as this file (`docs/TODO_CONSOLIDATED.md`), with Beta's Q5 wording.
