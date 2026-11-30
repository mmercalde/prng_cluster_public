# X-ITEM6-PLAN R1 - plan review: item 6, loop wiring v2 (Steps 1-6 as one loop under WATCHER, with N1)

Sent by the Alpha lead 2026-11-30 11:23 PST. Drafted by agent s21b. The plan is in the tree at `docs/drafts/item6_v1/PLAN_ITEM6_v2_20261130.md`.
Owner's yes: 2026-11-30 11:21 PST ("#1 yes", logs/e2e_session/OWNER_RULING_land_auth_4c_outcomeK_20261130.txt).

Review class: **plan review** (no code). The code that follows is before-commit class (WATCHER and the launch path,
CLAUDE.md "Beta reviews") and comes back as its own request. Base: main `d1dfa3f` (grading link landed). Not
binding: Beta is an independent reviewer; Michael decides (CLAUDE.md opening; `AGENTS.md` §2).

Under review: **PLAN** = `docs/drafts/item6_v1/PLAN_ITEM6_v2_20261130.md` (written in worktree
`/mnt/scratch/tfm_worktrees/sub/20261130-105710-s21b_item6planv2`; sha256 at send time). It replaces v1 (P6,
`~/tfm_worktrees/sub/20261129-105544-s15a_plan_item6/docs/drafts/loop_v1/PLAN_ITEM6_LOOP_WIRING_20261129.md`) and
takes in the prep report (PREP, `~/tfm_worktrees/sub/20261130-100421-s21a_item6prep/docs/drafts/item6_v1/ITEM6_PREP_20261130.md`),
which lists every stale point of v1 (A1-A11). Every line number in PLAN is main `d1dfa3f`.

Also named, not under review: the outcome-known log plan (POK,
`~/tfm_worktrees/sub/20261129-105544-s15c_plan_outcomelog/docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md`);
its K1+K2+K5 build in progress (`~/tfm_worktrees/sub/20261130-105235-s22a_outcomeK`, uncommitted); item 4c fix 2 in
progress (`~/tfm_worktrees/sub/20261130-100421-s12s_4cfix2`, uncommitted). Names from those two are UNVERIFIED in PLAN.

`RUL/` = `/home/michael/distributed_prng_analysis/logs/e2e_session/` (git-ignored).

This is wiring. It is not a hit-rate result. TFM's hit rate against `k/1000` on unseen draws is not measured here;
item 7's walk-forward gate measures it.

## Prior record

### Searches run (worktree at `d1dfa3f`, read only, 2026-11-30)

Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, each as `/bin/grep -rlE "<p>" $S`.

| # | Pattern | Hits |
|---|---|---|
| S1 | `item 6\|loop wiring` | TODO_CONSOLIDATED; CHAPTER_13_LIVE_FEEDBACK_LOOP; PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_0; from_beta X-SELFPLAY-NN_R1, X-ITEM4-STEP2_R1; sync/2, 3, 4; seven to_beta files (incidental) |
| S2 | `outcome.known` | TODO_CONSOLIDATED; X-GRADING-LINK_R2 request and review (`:60`); sync/2 |
| S3 | `append_outcome_known\|K1\|sealed-ledger` | from_beta X-W1-RUNNER_R1 `:81` only (unrelated "W1") |
| S4 | `step3.binding\|step3_binding` | none |
| S5 | `[Oo]bservation [Cc]onsole` | none |
| S6 | `applied values\|watcher_applied\|what WATCHER applied\|parameter_change_history` | CHAPTER_13_AUDIT `:196-197`; CHAPTER_13_LIVE_FEEDBACK_LOOP (+ v1_1) |
| S7 | `X-ITEM6` | sync/2 `:138` only ("X-ITEM6 R1 not sent") |
| S8 | `pinned pointer\|candidate pointer\|daily3_candidate` | none |
| S9 | `sealed-arm\|sealed_arm` | X-GRADING-LINK_R2 request; from_beta X-GRADING-LINK_R1 |
| S10 | `ls RUL/ \| grep 20261130`; four rulings read in full | below |

PREP's and P6's own searches are in their Prior record sections and are not repeated.

### Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Build order 4c → K1+K2+K5 → item 6 (+K3 in parallel) → item 7; item 6 passes `--sealed-arm` and the K2 paths; L15 writes known lines through K1 | RUL `OWNER_RULING_outcome_log_before_item6_20261130.txt:1-2` (no tracked line yet) |
| N1 durable WATCHER-applied-values record: approved, inside item 6, default off, off byte-identical, never a draw value | RUL `OWNER_RULING_watcher_applied_record_20261130.txt:1-2` (no tracked line yet) |
| 4c lands strict; option 2 follow-up | RUL `OWNER_RULING_item4c_compare_failure_20261130.txt:1-3`; `docs/TODO_CONSOLIDATED.md:39-40` |
| Observation Console required; reads item 6's records; nothing delays the build order | RUL `OWNER_RULING_observation_console_20261130.txt:2-4` (no tracked line yet) |
| Item 6 pos 5, NEXT; Step 0 switches; lane 3 | `docs/TODO_CONSOLIDATED.md:46`, `:173`, `:35` |
| Item 6 content: one draw identity for grade and next rerun; controlled replay first; approval and dispatch in replay; KPI actions audit-only | your `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:63-64` (via P6 `:49-50`) |
| Counted live use needs the outcome-known writer and grade-before-release; audit-only triggers reach approval; Step 6 re-read | your `X-GRADING-LINK_R2_BETA_REVIEW.md:54`, `:60`; `docs/TODO_CONSOLIDATED.md:41`, `:44`, `:45` |
| `.previous_diagnostics.json` written in place | `docs/TODO_CONSOLIDATED.md:43` |
| Chapter 13 change history never written | `docs/CHAPTER_13_AUDIT.md:196-197` |
| Your reading of the order | `docs/exchange/sync/3_BETA_REPLY_SEQUENCE_20261129.md:41-47` |

### Labels

| Item | Label |
|---|---|
| P6 design (pinned context, `--loop`, list approval, cooldown record, Step 0 switches) | ALREADY RECORDED (P6 `:72-86`) |
| Re-anchoring to `d1dfa3f` | ALREADY RECORDED (PREP §2.1) |
| A4 `--sealed-arm`, A5 K2 paths, A7 known lines through K1 | ALREADY RECORDED (owner ruling above); design NEW |
| A6 per-cycle pinned pointer | NEW |
| A8 triggers only after a counted grade, at the loop | NEW (code fact landed, `chapter_13_orchestrator.py:407-419`) |
| A10 Step 6 gets Step 5's scored file | NEW at the loop (binding landed, `prediction_generator.py:1118-1150`) |
| A11 open counted-route items as preconditions, not built | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:39-45`) |
| 4c `step3_binding` and "no `[5]` alone under on" | NEW as item 6 design |
| N1 lane and gates N01-N08 | ALREADY RECORDED (ruling); design NEW |
| CHANGES A RULING | none |

### Not searched

The host outside the paths named; ser8 archives; the private repository; project files outside the repo
(`claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`; your console proposal in `~/tfm_inbox/from_beta/`). The K1+K2+K5
and 4c worktrees were read as uncommitted diffs under active edit.

## What the plan does

One cycle per newly published draw D (PLAN §1, §3.2): pin one context and write a pointer file naming the pinned
version; grade D with Chapter 13 on the cycle's own ledger, grade file and known-log, the primary arm named, against
the pinned pointer; act on a pending request only if this cycle wrote a counted grade, and then stop for a person;
run the step list with the pinned context; Step 6 seals D+1 from the scored file Step 5 trained on, into the same
ledger; record the cycle. New mode `--loop`; every switch default off, so default runs are byte-identical (L01).
Lane N adds the owner-approved durable record of values WATCHER put on each step's argv, and of values offered and
dropped, default off (PLAN §3.5). No daemon change, no auto-approve, no new learning. Counted-route preconditions are
listed, not built (PLAN §7).

## Changes from v1 (P6), each tied to PREP

| PREP | v1 | v2 (PLAN section, gate) |
|---|---|---|
| A1-A3, A9 | anchors at `4135951` / grading draft | all at `d1dfa3f` (PLAN §2) |
| A4 | grade call had no `--sealed-arm` | arm required, passed (§3.2; L17) |
| A5 | `--loop-ledger-dir` reached Step 6 only | ledger, grades, known-log passed to Chapter 13 by K2 flags (§3.2; L18) |
| A6 | `--dataset-pointer <ctx>`, re-resolved at grade time | per-cycle pinned pointer (§3.4; L19; owner Q6) |
| A7 | L15 expected a counted grade with no known writer | L15 fixture writes known lines through K1 (L15) |
| A8 | triggers "decide each cycle" | pending request read only after a counted grade this cycle (§3.2; L20) |
| A10 | `--survivors-scored` unspecified | the file named by Step 5's `training_input`; `off` refused (§3.2; L21) |
| A11 | not listed | preconditions P1-P7 (§7) |
| 4c | `step2_apply, step2_config` only | plus `step3_binding`; no `[5]` without `[3]` under `on`; strict Step 5 failure stops the cycle (§3.3; L12, L22, L23) |
| N1 | absent | lane N, gates N01-N08 (§3.5, §6.2) |

Each gate in PLAN §6 states how it is shown red on the code before item 6. Three parity gates (L01, L16 `on`, N01)
cannot be red on the old code by construction; PLAN says so and shows their red by a named mutant.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

Q1. **Smallest loop.** Is PLAN §3 (`--loop`, controlled replay, stop at each pending approval, no daemon, no
auto-approve) the smallest version that meets your overview `:63-64`? Is anything in it not needed for the first
replay run, or missing for it?

Q2. **One ledger, one draw identity.** With K2's paths, `--sealed-arm` and the per-cycle pinned pointer (§3.2,
§3.4; L17-L19), is anything left by which Step 6 could seal into one ledger or version and Chapter 13 grade
another, or grade D against a version other than the one pinned?

Q3. **Trigger rule.** §3.2 A8: the loop reads `pending_approval.json` only after a counted grade written this
cycle, and refuses to start while a request it did not record is pending (L20). Does that match the landed
orchestrator rule (`chapter_13_orchestrator.py:407-419`) and your R2 Q4 point that audit-only triggers still reach
the approval call (precondition P2)?

Q4. **Step 6 input and 4c.** §3.2 A10 and §3.3: Step 6 gets the scored file named by Step 5's `training_input`;
under `on` Step 5 gets this cycle's `step3_binding`, `[5]` without `[3]` is refused, and a strict Step 5 failure
seals nothing that cycle. Any objection to these, given your R2 Q3 re-read finding (precondition P3)?

Q5. **Gates.** Are L01-L24 and N01-N08 (PLAN §6) enough for the plan to go to code, and is each "red on old code"
column a real red, not a variable check? Which gate is missing?

Q6. **Preconditions.** PLAN §7 lists P1-P7 as preconditions of a counted run, not built in item 6. Should any of
them be inside item 6 v1, given that the loop runs Chapter 13 every cycle (P4) and acts on approval requests (P2)?

Q7. **N1 design.** Owner approved N1 (ruling above); answer on design only. Are the two write points (`run_step`
after argv is built, before dispatch, `agents/watcher_agent.py:2647-2650`; and `_build_retry_params`
`:2844-2996`), the field set, the dropped-value reasons and the redaction rule (§3.5; N03, N04) right to show "what
autonomy changed, and when", with nothing in TFM deciding from it?

Q8. **Crash safety of N1.** Is reusing the grading link's append pattern (`file_lock`, `close_open_tail`, one
fsynced write, `_fsync_dir`; `pool_contract.py:319-381`) with gate N05 (cut at every byte, kill under lock)
enough, and is "a write failure never changes the step" (N07) the right rule?
