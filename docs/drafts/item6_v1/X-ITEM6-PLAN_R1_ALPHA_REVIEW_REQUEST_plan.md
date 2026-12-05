# X-ITEM6-PLAN R1 - plan review: item 6, loop wiring (Steps 1-6 as one loop under WATCHER)

**DRAFT. NOT SENT.** Drafted by agent s21a, 2026-11-30, for the Alpha lead. To send: the lead checks it, the owner says
yes, the lead copies it to `docs/exchange/to_beta/` unchanged or amended, and runs the relay
(`docs/exchange/RELAY_PROTOCOL.md` §2). The owner's yes and its time go on the next line before sending.
Owner's yes: _(not given)_

Review class: **plan review** (no code). The code that follows is before-commit class (WATCHER and the launch path,
CLAUDE.md "Beta reviews") and will come back as its own request. Base: main `d1dfa3f` (grading link landed). Not
binding: Beta is an independent reviewer; Michael decides (CLAUDE.md opening; `AGENTS.md` §2).

Under review:
1. **P6** = `~/tfm_worktrees/sub/20261129-105544-s15a_plan_item6/docs/drafts/loop_v1/PLAN_ITEM6_LOOP_WIRING_20261129.md`
   (2026-11-29, written at `4135951`).
2. **PREP** = `~/tfm_worktrees/sub/20261130-100421-s21a_item6prep/docs/drafts/item6_v1/ITEM6_PREP_20261130.md`
   (2026-11-30). PREP §2 lists what in P6 is stale against `d1dfa3f` and item 4c; PREP §3 sets the order against the
   outcome-known log plan; PREP §4 is the N1 proposal. Where PREP and P6 differ, PREP is the current text.

Also named, not under review: **POK** = `~/tfm_worktrees/sub/20261129-105544-s15c_plan_outcomelog/docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md`
(outcome-known log plan, unsent) and **P22** = `~/tfm_worktrees/sub/20261129-105544-s15b_plan_r22/docs/drafts/r22_v1/PLAN_R22_NN_SETTINGS_20261129.md`
(R-22, unsent; runs alongside item 6, RUL `OWNER_RULING_docs_sync_20261129.txt:2`).

`RUL/` = `/home/michael/distributed_prng_analysis/logs/e2e_session/` (git-ignored).

This is wiring. It is not a hit-rate result. TFM's hit rate against `k/1000` on unseen draws is not measured here;
item 7's walk-forward gate measures it.

## Prior record

### Searches run (worktree at `d1dfa3f`, read only, 2026-11-30)

Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, each as `/bin/grep -rlE "<p>" $S`.

| # | Pattern | Hits |
|---|---|---|
| S1 | `item 6\|loop wiring` | TODO_CONSOLIDATED; CHAPTER_13_LIVE_FEEDBACK_LOOP; PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_0; from_beta X-SELFPLAY-NN_R1, X-ITEM4-STEP2_R1; sync/2, 3, 4; six to_beta files (incidental) |
| S2 | `R-22` | CHAPTER_CORRECTIONS_REPORT_20261111; TODO_CONSOLIDATED; sync/1-4 |
| S3 | `outcome.known` | TODO_CONSOLIDATED; X-GRADING-LINK_R2 request and review; sync/2 |
| S4 | `observation console` (case-insensitive variants) | none |
| S5 | `parameter_change_history\|applied values\|what WATCHER applied` | CHAPTER_13_AUDIT; CHAPTER_13_LIVE_FEEDBACK_LOOP (+ v1_1) |
| S6 | `X-ITEM6` | sync/2 `:138` only ("X-ITEM6 R1 not sent") |

P6's own searches (P6 `:17-31`) were run at `4135951`; they are not repeated here. PREP §Prior record has the full list.

### Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Item 6 is pos 5, after the grading link; smallest version of each link, runs drive changes | RUL `OWNER_RULING_architecture_reference_20261128.txt:2-3`; `docs/TODO_CONSOLIDATED.md:47` |
| Item 6 content: one draw identity for grade and next rerun; controlled replay first; live waits on 6-P2 | `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:63` (via P6 `:49`) |
| Approval and dispatch in a controlled replay; KPI actions audit-only under BOOTSTRAP | same `:64`; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:31,88-140` (via P6 `:50`) |
| Routine sequence open (`[3,5,6]` vs range); approve runs nothing; cooldown never reset | X-LOOP-OVERVIEW R1 `:49`; `docs/CHAPTER_13_AUDIT.md` B5, B6, B7 (via P6 `:51-53`) |
| Step 0 switches (a), (b) inside item 6; lane 3 in item 6 | `docs/TODO_CONSOLIDATED.md:37,47` |
| Grading link landed; counted live use needs outcome-known writer and grade-before-release | `docs/TODO_CONSOLIDATED.md:41`; your `X-GRADING-LINK_R2_BETA_REVIEW.md:58` |
| Audit-only triggers still reach the approval call; close before the counted route uses the orchestrator | `docs/TODO_CONSOLIDATED.md:44`; your R2 Q4 |
| Step 6 re-read after W2 | `docs/TODO_CONSOLIDATED.md:45`; your R2 Q3 |
| `.previous_diagnostics.json` written in place | `docs/TODO_CONSOLIDATED.md:43` |
| Item 4c lands strict before the first counted `on` run | `docs/TODO_CONSOLIDATED.md:39-40`; RUL `OWNER_RULING_item4c_compare_failure_20261130.txt` |
| Your reading of the order: item 6, then item 7 | `docs/exchange/sync/3_BETA_REPLY_SEQUENCE_20261129.md:41-47` |
| Observation Console is a REQUIRED research track; nothing delays the build order | RUL `OWNER_RULING_observation_console_20261130.txt:2-4` (no tracked line yet) |
| Chapter 13 change history never written | `docs/CHAPTER_13_AUDIT.md:197` |

### Labels

| Item | Label |
|---|---|
| P6 design (pinned context, `--loop`, list approval, cooldown record, Step 0 switches, gates L01-L16) | as P6 `:72-86` labels them; no change |
| P6 anchors moved by the grading link (PREP §2.1 A1-A3, A9-A10) | NEW as a list; subjects ALREADY RECORDED |
| Orchestrator cannot take the loop's ledger, grades or known-log path (PREP A5) | ALREADY RECORDED (POK K2); NEW as a P6 blocker |
| Grade uses the pointer at grade time, not the pinned version (PREP A6) | NEW |
| Sealed cycle with no counted grade fires no trigger, so only `[6]` runs until known lines exist (PREP A8; `chapter_13_orchestrator.py:404-419`) | NEW as an item 6 fact; code landed `d1dfa3f` |
| Order: outcome-known K1 + K2 + K5 before item 6 lane A (PREP §3) | NEW (proposal) |
| 4c's `--step3-binding` and strict rule as they meet P6 (PREP §2.2) | NEW |
| N1 durable applied-values record (PREP §4) | NEW, **proposal, the owner has not decided** |
| CHANGES A RULING | none |

### Not searched

The host outside the paths named; ser8 archives; the private repository; project files outside the repo
(`claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`; your console proposal in `~/tfm_inbox/from_beta/`). The 4c
worktree was read as an uncommitted diff under active edit.

## What the plan does (one paragraph)

One cycle per released draw D: pin one context (dataset version, target, settings, commit); grade the pool sealed
for D; read Chapter 13's decision; if a retrain is pending, stop and wait for a person; else run the approved step
**list** (not range) with the pinned context; Step 6 seals the pool for D+1 every cycle; repeat when the next
version appears (P6 §1, §3.2). New mode `--loop`, new switches all default off, so default runs are byte-identical
(P6 §4, L01). No daemon change, no auto-approve, no new learning (P6 `:133-135`). PREP §3 changes one thing: the
cycle waits on a **candidate** pointer and grades before release, with the outcome-known writer and orchestrator path
flags built first.

## Facts the plan rests on (read, not run)

| Fact | Anchor |
|---|---|
| Both approval paths run `run_pipeline(min(steps), max(steps))` | `agents/watcher_agent.py:3869`, `:4345` |
| `dispatch_learning_loop` runs a list but with no params, pin or context | `agents/watcher_dispatch.py:268-270`, `:344` |
| Dataset freeze is per process; `clear_frozen_dataset` exists | `miner/dataset_authority.py:594`, `:632` |
| `STEP_6_ONLY` exists, no trigger picks it; regime → `FULL_PIPELINE` | `chapter_13_triggers.py:75-76`, `:299`, `:316`, `:454-456` |
| Step 6 seal flags, default off | `prediction_generator.py:1379-1390`, checks `:1426-1436` |
| Orchestrator passes only pool source, pointer, arm | `chapter_13_orchestrator.py:135-147`, `:1153-1162` |
| Grader resolves the pointer at grade time; default ledger, grades, known-log paths | `chapter_13_diagnostics.py:70-74`, `:214` |
| No known line → `ERROR_SEAL_UNPROVEN`; nothing writes the log | `pool_contract.py:900-911`, `:497-502` |
| No counted grade this cycle → triggers skipped | `chapter_13_orchestrator.py:404-419` |
| Step 5 writes the training-input record by default | `meta_prediction_optimizer_anti_overfit.py:3455`, `:3596-3598` |
| WATCHER applied retry values go to the console logger only | `agents/watcher_agent.py:2965-2996`, `:335-339` |

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

Q1. **Smallest loop.** Is P6 v1 (`--loop` mode, controlled replay, stop at each pending approval, no daemon, no
auto-approve; P6 §3) the smallest version that meets your overview `:63-64`? Is anything in it not needed for the
first run, or missing for it?

Q2. **Order with the outcome-known log.** PREP §3 puts K1 (writer) + K2 (orchestrator path flags) + K5 (order check)
of POK before item 6 lane A, because without them a sealed loop grades nothing as counted and so fires no trigger
(`chapter_13_orchestrator.py:404-419`). Do you agree with that order, or should item 6 v1 prove the `[6]`-only
cycle first and add K1/K2 after?

Q3. **Grade before release.** PREP A6 and §3 N-c: the cycle grades D against a candidate pointer that names the
pinned version, then releases, then seals D+1. Is this consistent with rule C and with your X-6P2 R1 Q6 ("authorized
truth input independently of general consumer visibility")? Is anything in P6's pinned context (P6 §3.1) not enough to
show that the grade, the release and the next seal used one draw identity?

Q4. **Routine and regime routes.** P6: every cycle `[6]`; routine retrain `[3,5,6]` as a list (Step 4 out); regime
`[1..6]` (Step 0 in front under switch (a)), Step 1 only in an operator-opened search (P6 §3.3). With item 4c landed,
`[5]` without `[3]` under `--step2-apply on` would be refused (PREP §2.2). Any objection to these lists, or to the
strict 4c failure stopping the cycle with no seal for D+1 (PREP Q-b)?

Q5. **Gates.** Are L01-L16 (P6 §6) with PREP's corrections (A7: L15 writes known lines through K1; A9: baseline
`d1dfa3f` or the 4c landing commit) enough for a plan to proceed to code? Which gate is missing?

Q6. **Open counted-route items.** Your R2 Q4 (audit-only triggers reach approval) and Q3 (Step 6 re-read), and the
`.previous_diagnostics.json` in-place write (`docs/TODO_CONSOLIDATED.md:43-45`): should any of these be inside item 6
v1, given that the loop runs the orchestrator every cycle, or can they wait until before the first counted run?

Q7. **N1 (proposal, owner not decided).** If the owner adds it: a durable, default-off record of the values WATCHER
put on each step's argv (key, value, old value, source, applied yes/no, time, run and cycle id, argv sha256), written
once in `run_step` after the manifest filter (PREP §4). Is that the right write point and field set to show "what
autonomy changed"? Answer only on the design; whether to build it is the owner's.
