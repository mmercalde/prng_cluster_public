# PLAN · Item 6, loop wiring · 2026-11-29

Team Alpha task agent s15a. PLANNING ONLY. No code was written. Nothing was committed, pushed or launched.
No GPU, rigs, ssh, WATCHER run or relay. No draw values were read.
Code anchors are at main `4135951` (this worktree) unless marked *grading draft*. Those are
`~/tfm_worktrees/_land_grading_v1`, which is not landed.

## Prior record

### 1. Searches run

Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.
The main tree is `/home/michael/distributed_prng_analysis`: `4135951` plus uncommitted
`CLAUDE.md`, `AGENTS.md`, `TODO_CONSOLIDATED.md` and the new Beta reviews.

```
/bin/grep -rlE 'item 6|loop wiring' $S
/bin/grep -rlE 'pinned context|one pinned|common draw identity' $S
/bin/grep -rlE 'clear_frozen_dataset|second, conflicting dataset freeze|DatasetFreezeError' $S   # no hits
/bin/grep -rlE 'dispatch_learning_loop' $S
/bin/grep -rlE 'min\(steps\)|contiguous runner|includes Step 4|\[3, ?5, ?6\]' $S
/bin/grep -rlE 'new_draw\.flag' $S
/bin/grep -rlE 'target-date|target_session|target-session' $S                                  # no hits
/bin/grep -rlE 'regime re-?run|new window search' $S
/bin/grep -rnE 'run_loop_cycle|loop_runs/|--loop\b' $S                                          # no hits
/bin/grep -rnE 'Frozen ONCE PER WATCHER PROCESS|freeze.{0,40}once per process' $S
/bin/grep -rnE 'STEP_6_ONLY|step_6_only' $S
/bin/grep -rnE 'routine (re-?run|sequence)' $S
ls logs/e2e_session/ | grep OWNER_RULING                                                         # 25 files; 4 read in full
```

Also read: `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` (all of it),
`X-GRADING-LINK_R1_BETA_REVIEW.md` (positions and findings), the lines of `X-SELFPLAY-NN_R1` and
`X-ITEM4-STEP2_R1` that name item 6, `docs/drafts/loop_v1/AUTONOMY_SWITCH_MAP_20261123.md` (all of it),
`DESIGN_LL2_WATCHER_ROUTE_20261125.md` (summary), `docs/TODO_CONSOLIDATED.md` §(b),
`docs/CHAPTER_13_AUDIT.md` B1-B12, `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` (head and §1), and
the grading drafts `READY_GRADING_CODE/SYNC/FIX3_20261128.md`. Code read: `agents/watcher_agent.py`,
`agents/watcher_dispatch.py`, `chapter_13_triggers.py`, `chapter_13_orchestrator.py`,
`miner/dataset_authority.py`, `utils/step2_config.py`, `trse_context_io.py`, and the
grading-draft CLIs.

### 2. Documents that already decide, authorise, schedule or record this subject

| Subject | Where |
|---|---|
| Item 6 is fifth in the order, after the grading link. Build the smallest version of each link, and let runs drive changes | `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2-3` |
| Beta's overview is the current architecture reference | same file `:1` |
| Item 6 content: one draw identity for the grade and the next authorised rerun; histories from the pinned dataset version; live operation waits on 6-P2; a controlled replay can prove the wiring first | Beta `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:63` |
| Item 6 can wire approval and dispatch in a controlled replay. KPI-driven actions stay audit-only under BOOTSTRAP | same `:64`; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:31,88-140` |
| The routine-sequence question is open: the trigger asks `[3,5,6]` but WATCHER runs a range | same `:49`; `docs/CHAPTER_13_AUDIT.md` B6 |
| The `--approve` commands of Chapter 13 run nothing | `CHAPTER_13_AUDIT.md` B5 |
| WATCHER-run retrains never reset the cooldown | `CHAPTER_13_AUDIT.md` B7 |
| The appended draw does not reach the Step 3/5 histories | `CHAPTER_13_AUDIT.md` B2 |
| Nothing requests selfplay | `CHAPTER_13_AUDIT.md` B10 |
| Post-Step-6 autonomy trigger: whether it is wanted needs a ruling | `TODO_CONSOLIDATED.md` §(b) row 1 |
| Step 0 two switches, built inside item 6 | `TODO_CONSOLIDATED.md` §(b) last row (`:134`) |
| Step 0 repair is the first piece of item 6 (landed) | `TODO_CONSOLIDATED.md:133`; commit `435a46b` |
| Selfplay lane 3 moves to item 6 | Beta `X-SELFPLAY-NN_R1_BETA_REVIEW.md:34` |
| Step 6 reads Step 3's scored rows (W2). Built in the grading link | `OWNER_RULING_grading_link_20261128.txt`; `X-ITEM4-STEP2_R1_BETA_REVIEW.md:39` |
| The grading link leaves this open: how WATCHER fills `--target-date/--target-session` (item 6) | *grading draft* `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md:200-201` |
| Release rule C: each new draw is graded against sealed pools first, then released | `OWNER_RULING_next_work_20261126.txt:7-12` |
| A person approves each change for now | `CLAUDE.md` learning loop, point 9; `CHAPTER_13_AUDIT.md` S1; switch map G18 |
| A Step 1 search is opened only by the operator | `agents/watcher_agent.py:2416-2428`; `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` |
| Run dataset is frozen once and a pointer change must not alter a running run | `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45-64` |
| Execution set frozen once per process | `docs/CHAPTER_12_AUDIT.md:56` |
| Switch reach: WATCHER passes only keys declared in the manifest; `null` stays off argv | switch map §1 REACH; `DESIGN_LL2_WATCHER_ROUTE_20261125.md` point 6 |
| G6 (drivers have no reach route), G7-G9 (apply and prove), G12 (halt in `/tmp`), G18 | `AUTONOMY_SWITCH_MAP_20261123.md` §4 |

### 3. Labels for what this plan raises

| Item | Label |
|---|---|
| Approval runs the step list, not the range (B6) | ALREADY RECORDED (Ch13 audit B6; Beta overview `:49`) |
| The executor records the retrain, so the cooldown works (B7) | ALREADY RECORDED (Ch13 audit B7) |
| Grade before seal, then seal for the next draw, one draw identity | ALREADY RECORDED (Beta overview `:62-63`; release rule C) |
| WATCHER fills `--target-date/--target-session` from the pinned context | ALREADY RECORDED as open (grading draft `:200-201`); the design here is NEW |
| Step 0 switches (a) and (b) | ALREADY RECORDED (`TODO_CONSOLIDATED.md:134`) |
| Controlled replay before live operation | ALREADY RECORDED (Beta overview `:63`) |
| **A second run in one WATCHER process cannot use a new dataset version.** The freeze is process-wide, and a different identity raises `DatasetFreezeError` (`miner/dataset_authority.py:594-623`). So a long-lived loop cannot take in a new draw today | **NEW** (no hit in scope) |
| `dispatch_learning_loop` calls `run_step(step)` with no params and no pin, and drops its `request` argument (`agents/watcher_dispatch.py:268,344`) | **NEW** as a loop fact (the function is cited in Ch13 audit B6 only as "handles a list correctly") |
| No trigger produces a per-draw pool. `STEP_6_ONLY` exists (`chapter_13_triggers.py:76,456`), but no trigger selects it. With no trigger, no next pool is sealed | **NEW** |
| The pinned loop context file (`loop_runs/<cycle_id>/context.json`) and the `--loop` mode | **NEW** |
| Regime route runs Steps 1-6 (Chapter 13 already maps REGIME_SHIFT to FULL_PIPELINE `[1..6]`, `chapter_13_triggers.py:297-302,316,454-455`) | ALREADY RECORDED in code. Whether that matches "Steps 1-3" is owner question Q1 |
| Daemon wiring, selfplay request producer (B10), history refresh (B2), KPI-driven actions | ALREADY RECORDED. **Deferred** out of v1. Not changed |
| CHANGES A RULING | **None.** Human approval stays (S1/G18). Operator-only search opening stays. The P0.5 freeze stays inside each cycle. BOOTSTRAP stays audit-only |

### 4. Not searched

The host outside the main tree and the named worktrees. The ser8 archives. The private
repository. Project files not in the repository: `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`
and Beta's overview v1.0 itself. I found the overview at `~/tfm_inbox/beta_docs/` but did not read it;
I read Beta's review of it. Also not searched: live run state and the rigs.

---

## 1. What item 6 must make true (plain words)

One **cycle** = one released draw D. In order:

1. **Pin** one context: dataset version, target draw, settings identities, commit.
2. **Grade** the pool sealed for D (Chapter 13, sealed source).
3. **Decide.** Chapter 13 triggers say: nothing, routine retrain, or regime change. Any retrain waits for a person's approval.
4. **Run** the approved steps, in list order, each with the pinned context.
5. **Seal** the pool for draw D+1 (Step 6). This happens every cycle, retrain or not.
6. **Repeat** when the next draw is published.

Yardstick: none of this is judged by hits yet. Item 6 proves the wiring runs. Item 7's
walk-forward gate on back draws measures hit rate against `k/1000`.

## 2. Facts that shape the design (measured or read, no verdict)

| # | Fact | Anchor |
|---|---|---|
| F1 | `run_pipeline` walks a contiguous range `start..end` | `agents/watcher_agent.py:3288` |
| F2 | Both approval paths call `run_pipeline(min(steps), max(steps))`, so `[3,5,6]` also runs Step 4 | `:3869` (daemon test-mode), `:4345` (`--approve`) |
| F3 | `dispatch_learning_loop` runs an explicit list, but with no params, no pin bundle and no context. Its scope parser refuses Step 0 | `agents/watcher_dispatch.py:298-312,305,344` |
| F4 | The P0.5 dataset freeze is per process, and a different identity raises | `miner/dataset_authority.py:594-623`; `clear_frozen_dataset` `:632-638` (tests are its only callers today) |
| F5 | The execution set is frozen once per WATCHER process | `agents/watcher_agent.py:2094`, `_ensure_execution_set` `:1927` |
| F6 | Step 1 runs only inside an operator-opened search; otherwise it is a clean stop | `:2416-2445`, open `:840-895` |
| F7 | Chapter 13 maps the actions `LEARNING_LOOP → [3,5,6]`, `FULL_PIPELINE → [1..6]` and `STEP_6_ONLY → [6]`. Regime triggers pick FULL_PIPELINE | `chapter_13_triggers.py:450-457,297-302,316` |
| F8 | Chapter 13's own approve path runs nothing (`watcher_agent=None`) | `chapter_13_orchestrator.py:149`; `chapter_13_triggers.py:603` |
| F9 | The cooldown reset exists only in the two Chapter 13 executors. WATCHER's paths never write it | `chapter_13_triggers.py:619-621,690-692`; `increment_run_counter` `:704-712` |
| F10 | Step 6 sealing needs `--seal-pool-ledger --target-date --target-session [--seal-k]`, and W2 uses `--survivor-source scored --survivors-scored`. All default to off | *grading draft* `prediction_generator.py:1225-1244` |
| F11 | Chapter 13 grading on sealed pools: `--pool-source sealed --dataset-pointer`, with a one-cycle mode `--once` | *grading draft* `chapter_13_orchestrator.py:1071,1098-1102`; diagnostics CLI `:1184-1196` |
| F12 | Step 2 settings reach Step 3/5 only with `--step2-apply on`. No manifest declares it, so WATCHER cannot pass it today | `run_step3_full_scoring.sh:128-189`; `meta_prediction_optimizer_anti_overfit.py:3436-3459`; `grep step2 agent_manifests/*.json` → none |
| F13 | WATCHER passes only manifest-declared keys. A `null` value is omitted from argv | switch map §1 REACH; `prediction.json:180-182` |
| F14 | No code publishes a new dataset version (verifiers only). Live publication is 6-P2 | `scripts/verify_dataset_publication.py`, `scripts/provision_dataset_fleet.py`; TODO §(b) 6-P2 row |
| F15 | `run_pipeline` returns `None` on a normal end, so a caller cannot tell success from a halt | `agents/watcher_agent.py:3201-3471` (no return after the loop) |

## 3. Smallest first version (v1)

**One new WATCHER mode, `--loop`. It runs one cycle per published draw, in a controlled replay.
It stops at the first approval it needs and at any failure.** No daemon change. No new trigger
logic. No new learning.

### 3.1 The pinned context (`LoopContext`)

Built once at cycle start and written to `loop_runs/<cycle_id>/context.json`, plus its sha256. Never under `/tmp`.

| Field | Source |
|---|---|
| `cycle_id`, `started_utc`, `repository_commit` | new; `git rev-parse HEAD` as Step 1 open does (`watcher_agent.py:873-876`) |
| `dataset`: version_id, sha256, manifest_sha256, lineage_id, absolute path | `p05_freeze_dataset()` after `clear_frozen_dataset()` (F4); same four fields as Step 1 open (`:868-871`) |
| `graded_draw` = latest draw key in the frozen dataset; `target_draw` = next key | *grading draft* `pool_contract.latest_draw_key` `:170`, `next_draw_key` `:178` |
| `step2_config_sha256` (only when `step2_apply on`) | `utils/step2_config.load_pinned` `:304` |
| `step0_context_identity` (if a Step 0 context exists) | `trse_context_io.load_accepted_context` `:221` |
| `step1_search_id` (if one is open) | `select_step1_search` (`watcher_agent.py:2401`) |
| `sealed_ledger`, `pool_grades`, `seal_k`, `arm_id` | loop settings (§4) |

Each step in the cycle gets the context as the **same** `params` dict (dataset keys, target keys,
ledger paths). After each step the loop reads back what the step stamped: the Step 6 sealed record's
`dataset_sha256` and target, and the Step 5 sidecar's Step 2 identity. If a stamp does not match the
context, the cycle stops. This is the G9 "effective value read back" idea, applied only to the
loop's own keys.

### 3.2 One cycle

```
run_loop_cycle(ctx):
  1  grade   : chapter_13_orchestrator.py --once --pool-source sealed --dataset-pointer <ctx>
               (subprocess; grades ctx.graded_draw; triggers may write pending_approval.json)
  2  decide  : read pending_approval.json
               none          -> steps = [6]
               pending       -> write loop_runs/<id>/pending.json (request_id -> context sha),
                                print PENDING_APPROVAL, stop the loop (exit 0, state WAITING_APPROVAL)
  3  run     : for step in steps: run_step(step, ctx.params, _pin_bundle=None)
               (stop on success False / None / halt, exactly as dispatch_learning_loop F-2)
  4  check   : read back stamps vs ctx; mismatch -> stop
  5  record  : loop_runs/<id>/cycle.json (steps run, results, grade states, seal record sha)
loop: wait for the pointer to name a newer version (poll; --loop-max-cycles N; halt file ends it)
```

An approved retrain is run by a person with `watcher_agent.py --approve --approve-steps list`.
That uses the context saved for that request (`loop_runs/<id>/pending.json`). It runs the list, then
Step 6 seals the next pool, and the executor records the retrain in the cooldown state (B7). Then
the person restarts `--loop`.

### 3.3 Routine and regime

- **Every cycle, no trigger:** `[6]`. The pool for D+1 is sealed with the current model. This is the
  "pool every draw" link that no trigger provides today (NEW, §Prior record 3).
- **Routine retrain (trigger LEARNING_LOOP, approved):** `[3,5,6]` as a list. Step 4 is not run.
  Today's range runs it (F2).
- **Regime change (trigger FULL_PIPELINE, approved):** `[1,2,3,4,5,6]`, and `[0,1,…,6]` when Step 0
  switch (a) is on. Step 1 runs only if the operator has opened a search on the cycle's dataset (F6).
  If none is open, the cycle stops with `STEP1_NO_OPEN_SEARCH` and prints the open command. v1 does
  not open searches.
- **Fact for Q2:** a routine `[3,5]` re-run reads the same `train_history.json`/`holdout_history.json`
  Step 1 wrote (Ch13 audit B2). The new draw reaches Step 6 (and its grade) only through the frozen
  dataset. v1 does not change this. A run will show whether the freshness gate skips 3 and 5.

## 4. Switches (each default leaves today's outputs byte-identical)

| Switch | Where | Default | On |
|---|---|---|---|
| `--loop` (mode) + `--loop-max-cycles N` (default 1) + `--loop-poll-seconds` | `agents/watcher_agent.py` `main()` mode chain (beside `--daemon`, `:4401`) | absent: no code path runs | runs §3.2 |
| `--loop-arm-id`, `--loop-seal-k`, `--loop-ledger-dir` | same | absent | ledger `loop_runs/sealed_pools.jsonl`, `seal_k` = manifest `pool_size`, arm = `active` |
| `--approve-steps range\|list` | `--approve` branch `:4312-4357` and `_poll_pending_approval` `:3863-3870` (read from `watcher_policies.json` `approval_step_mode` for the daemon) | `range` (today) | `list` → `dispatch_learning_loop` with params |
| `--approve-record-retrain off\|on` | same two places | `off` | writes the cooldown reset after a successful run (B7), via the existing `CooldownState` (`chapter_13_triggers.py:106-130`) |
| `dispatch_learning_loop(..., params=None, allow_step0=False)` | `agents/watcher_dispatch.py:268-312,344` | `None`/`False`: same call `run_step(step)` | passes the context and accepts 0 |
| `--regime-step0 off\|on` (Step 0 switch a) | loop and `--approve-steps list` route | `off` | prepends 0 on FULL_PIPELINE |
| `--rule-a-cap on\|off` (Step 0 switch b) | `window_optimizer_bayesian.py:665-679`, `window_optimizer_integration_final.py:3002-3046` | `on` (today) | cap off in both Rule A paths; recorded with the search |
| Manifest keys (owner hand-lands, `null` default, so argv is unchanged, F13) | `agent_manifests/prediction.json`: `seal_pool_ledger, target_date, target_session, seal_k, survivor_source, survivors_scored`; `full_scoring.json` + `reinforcement.json`: `step2_apply, step2_config` | `null` | the loop fills them from the context |

Using `--rule-a-cap off` changes the S122 Rule A policy. The TODO row records that as an owner call.
The switch is built off.

## 5. Files and functions to change

| File | Function / place | Change |
|---|---|---|
| `agents/watcher_loop.py` (new) | `LoopContext.build`, `run_loop_cycle`, `run_loop`, `_wait_for_new_version`, `_read_back_check` | the whole cycle; bound to `WatcherAgent` like `bind_to_watcher` (`agents/watcher_dispatch.py:817`) |
| `agents/watcher_agent.py` | `main()` mode chain `:4312`, `:4401`; argparse block (dispatch group, `:4074-4095`) | `--loop*`, `--approve-steps`, `--approve-record-retrain` |
| `agents/watcher_agent.py` | `--approve` branch `:4312-4357`; `_poll_pending_approval` `:3863-3870` | under `list`: `dispatch_learning_loop(scope=steps_…, params=ctx)`; under `range`: unchanged line |
| `agents/watcher_agent.py` | `run_pipeline` `:3201-3471` | **unchanged** (it stays the operator path) |
| `agents/watcher_dispatch.py` | `dispatch_learning_loop` `:268`, parse `:298-312`, call `:344` | optional `params`, `allow_step0`; default call identical |
| `miner/dataset_authority.py` | none | v1 calls `clear_frozen_dataset()` (`:632`) only at cycle start inside `--loop` (its docstring allows "a process that genuinely starts a new run in-process") |
| `chapter_13_triggers.py` | none in v1 | the loop reads `pending_approval.json`; the cooldown record uses `CooldownState` |
| `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py` | Rule A sites `:665-679`, `:3002-3046` | Step 0 switch (b) |
| `agent_manifests/{prediction,full_scoring,reinforcement}.json` | `default_params` | `null` keys (owner by hand; `scripts/owner_land.py:87` HAND_LANDED_DIRS) |
| `tests/test_loop_wiring.py` (new) + `tests/fixtures/loop_replay/` | — | gates below, synthetic only |

**Not touched in v1:** `run_daemon` `:3643`; `chapter_13_orchestrator.py`; the selfplay request
producer (B10); history refresh (B2); KPI actions (BOOTSTRAP).

`watcher_agent.py`, `agent_manifests/` and the Rule A files go into the owner_land hand-landed set
(memory, owner_land). WATCHER and the launch path are before-commit review class (CLAUDE.md, Beta reviews).

## 6. Gates, each with a mutant

All gates run on CPU with synthetic draws. The replay fixture publishes dataset versions and a
pointer into a temp folder under the worktree. Steps 1-5 are stubbed by a fake `run_step` that
records argv and writes fixture outputs. Step 6 and Chapter 13 grading run for real (the
grading-link code). The suite runs only after the grading link lands.

| Gate | Passes when | Mutant (weaker code) that must fail it |
|---|---|---|
| L01 default parity | with no new switch: argv of every step, `run_pipeline` path, `--approve`, daemon approval and the files written are byte-identical to `4135951` (stubbed run) | `--approve-steps` default flipped to `list` |
| L02 list not range | approved `[3,5,6]` under `list` runs exactly 3,5,6 in that order | `list` still calls `run_pipeline(min,max)` (runs 4) |
| L03 one context per cycle | every step in a cycle receives the same dataset sha, path and target; `context.json` sha is in `cycle.json` | context rebuilt between steps |
| L04 pointer moves mid-cycle | pointer moved between steps → later steps still get the frozen path; Step 6 seal carries the cycle's dataset sha | re-resolve the pointer per step |
| L05 next cycle takes the new draw | cycle 2 after a new version freezes it (no `DatasetFreezeError`); target = next key | no `clear_frozen_dataset` at cycle start |
| L06 grade before seal | in each cycle the grade for D is written before the seal for D+1; seal target ≠ any row in the cycle's dataset | seal before grade; or target = graded draw |
| L07 target filled from context | Step 6 argv carries `--target-date/--target-session` = `ctx.target_draw` | target from wall-clock date |
| L08 pool every cycle | no trigger → `[6]` runs and one sealed line is appended | no-trigger cycle runs nothing |
| L09 regime route | FULL_PIPELINE runs `[1..6]`; with `--regime-step0 on`, `[0..6]`; with no open search, the cycle stops with `STEP1_NO_OPEN_SEARCH`, no seal, no halt file | regime mapped to `[3,5,6]`; or Step 0 always prepended |
| L10 no autonomous retrain | pending request → loop stops `WAITING_APPROVAL`; no step 3/5 runs; file stays `pending` | loop auto-approves when `test_mode` is false |
| L11 cooldown recorded | `--approve-record-retrain on` → `runs_since_retrain = 0`, `last_retrain_at` set; next cycle N_DRAWS does not fire | record skipped |
| L12 stop on failure | a step with `success False` ends the cycle: no seal, `cycle.json` says which step, loop does not start the next cycle | continue after failure |
| L13 halt | halt file between steps and between cycles stops the loop | halt checked only at loop start |
| L14 read-back check | a Step 6 stub that stamps a different dataset sha stops the cycle | read-back skipped |
| L15 two-cycle replay | two published synthetic draws → two grades (first `ERROR_MISSING` or `NO_POOL` per grading rules, second graded on the first cycle's seal), two seals, one counted grade | second cycle re-seals the first target |
| L16 Step 0 switch (b) | `--rule-a-cap off` lifts the cap in both Rule A paths and is recorded; `on` is byte-identical | only one Rule A path honours it |

Mutants are killed as the grading link counts them: the gate passes unmutated, fails mutated, and
the mutated path ran (`tests/test_grading_link.py:1458-1500`, grading draft).

## 7. What can run in parallel (one worktree per agent)

| Lane | Agent | Files | Depends on |
|---|---|---|---|
| A | code: loop module + CLI + context | `agents/watcher_loop.py`, `watcher_agent.py` (`--loop` only) | grading link landed (F10, F11) |
| B | code: approval list + cooldown | `watcher_agent.py` (`--approve`, `_poll_pending_approval`), `watcher_dispatch.py` | none; merge with A by a sync agent (same file, separate hunks) |
| C | code: Step 0 switches a and b | Rule A files; the Step 0 hook in lane A's route | Step 0 repair (landed `435a46b`) |
| D | tests: replay fixture + L01-L16 | `tests/test_loop_wiring.py`, fixtures | this plan only (written blind to A-C, as in the grading link) |
| E | manifest fragments (text only, owner lands) | `agent_manifests/*.json` fragments in `docs/drafts/loop_v1/` | none |
| F | attack agent (did not write A-C) | read + run D | A-D synced |

Then: sync agent → attack → one Beta round (before-commit class) → lead fresh-copy proof (full list,
parallel lanes, owner rule 2026-11-29) → owner lands. After that the first real loop run on the rigs
is a run the owner starts (`nohup`, hard rule 3). Its results drive v2 (daemon, B2 history refresh,
B10 selfplay requests).

## 8. Open owner questions (each with a recommendation)

1. **Regime sequence.** CLAUDE.md says a regime change means "a new window search (Steps 1-3)". The
   code maps it to Steps 1-6 (F7). Pools need Steps 5-6 after the new search.
   *Recommend:* keep `[1..6]` (Step 0 in front under switch a). Steps 1-3 are the new search;
   4-6 retrain on it and seal the pool.
2. **Routine sequence.** (Beta overview `:49` leaves it open.) *Recommend:* every cycle `[6]`, and
   `[3,5,6]` only when a trigger fires and you approve it. Step 4 stays out of the routine. Let the
   first runs show whether `[3,5]` change anything while the histories are unchanged (B2).
3. **Who approves in the loop.** *Recommend:* the loop stops at each pending request. You run
   `--approve --approve-steps list`, then restart `--loop`. No auto-approve, and no daemon in v1.
4. **Data for the first loop run.** Live draws need 6-P2 (F14). *Recommend:* prove v1 on a replay
   of back draws published one at a time into a separate pointer. That needs your choice of the
   start date. It is development data under rule C, not a counted test.

## 9. Limits of this plan

- Every anchor was read, not run. No suite was run.
- The grading-draft anchors may shift when the grading link lands (Beta R1 holds two LIVE objections,
  `X-GRADING-LINK_R1_BETA_REVIEW.md` positions table). Lane A starts only after it lands.
- UNVERIFIED: whether Step 3/5 freshness skips a routine re-run on an unchanged history. Gate L08 and
  the first runs will show it.
- UNVERIFIED: whether keeping the execution set frozen for the whole process (F5) is right for a
  long loop. v1 keeps it. If a rig changes state mid-loop, the run will show it.
