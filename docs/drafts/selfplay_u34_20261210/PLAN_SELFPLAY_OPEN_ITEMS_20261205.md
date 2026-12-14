# Plan: the open selfplay items (task s103i-selfplay-open-items)

2026-12-05. Team Alpha agent. Read-only clone `/home/michael/tfm_worktrees/s103i` at `1637ebe` (`git rev-parse --short HEAD`). Nothing committed, nothing pushed, no GPU, no pipeline run. The tracked tree is unchanged (`git status --porcelain` shows only `?? _scratch/`).

New files:
- this report;
- `docs/exchange/to_beta/X-SELFPLAY-ENGINE_R2_ALPHA_ANSWER_Q3_draft.md`;
- scratch scripts in `_scratch/s149/`, `_scratch/q3/` and `_scratch/ll/`.

Five research sub-agents ran in parallel in the foreground. I re-checked their key anchors myself (section "Verification").

## Prior record

**Searches run**, all at `1637ebe` unless a path says otherwise:

- **To-do rows:** `grep -n` in `docs/TODO_CONSOLIDATED.md` for rows B37–B50, U-34, LL-12, LL-14 and "amendment". The rows read were :65, :82, :86, :109, :127, :165 and :191–198.
- **Beta exchange:** `docs/exchange/to_beta/X-SELFPLAY-ENGINE_R1_…request` and `from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md`, read in full. `…_R1_CHAT_BETA_20261204.md`, also read in full. X-SELFPLAY-DESIGN R1/R2.
- **S149 (B39):** `docs/SESSION_CHANGELOG_20260321_S149.md:58-75`, `…20260322_S152.md`, `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE5_D3_5.md:284-311, :743`, the D6.1/D6.2 comments in `window_optimizer_integration_final.py`. A grep of `docs/exchange` for S149, PublicationError, root aliases and PRNG_FLUSH_EVERY found no Beta text on them.
- **U-34:**
  - `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:174-191`, `docs/drafts/item6_v1/PRIOR_RECORD_U34_MULTI_TRIAL_20261204.md`, the A6 gates in `tests/test_s172_defect_a_transport_recovery.py`.
  - A grep of `docs/` for backend-owned, worker lifecycle, multi-trial, U-34, stays up and launch_fleet_manual.
  - PWC source: `persistent_worker_coordinator.py`, `persistent/pwc_worker_service.py`.
- **Q3:**
  - `agents/watcher_loop.py`; every flock, lockf and O_EXCL in the repo.
  - A grep of `docs/` for preempt, fleet lease, lease file, idle and foreground.
  - Screen-trial logs under `~/screen1_*_20261204/` (read-only). The screen Optuna databases (read-only).
- **LL-12/14:**
  - `docs/drafts/item6_v1/PRIOR_RECORD_LL12_LL14_20261204.md` (149 lines, read in full), `RECONCILIATION_SELFPLAY_20261203.md` §3, §4, §8, §12, `docs/drafts/loop_v1/READY_LOOP_SELFPLAY_20261123.md:300-330`, `docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md:142-144, :231-235`.
  - Branch `origin/selfplay-nn` (`1338194`), read with `git show` and never checked out.
- **Operating contract:**
  - `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`, `CLAUDE.md:58-60, :83`, `AGENTS.md:50`, `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`, `docs/BACKLOG.md:567-592`, `docs/TB_RULING_RUN4_ROUTING_PATCH_REVIEW_R2_APPROVED.md:36-52`.
  - Owner files in `/home/michael/distributed_prng_analysis/logs/e2e_session/` (grep for continu, 24/7 and selfplay; `OWNER_RULING_s90_landing_20261204.txt` sha256 `d6307c49…`, :50-58).

**Labels:**

| Finding | Label |
|---|---|
| B39 mechanism traced. The S149 callback fires when 1 to `PRNG_FLUSH_EVERY-1` raw records are left unflushed at trial end. A CPU demo reproduces the PublicationError | NEW (the row said "not traced, UNVERIFIED") |
| The S149 writer is the twin that D6.1 missed. D6.1 moved the S152 flush off the root aliases but never looked at the Bayesian callback | NEW |
| PWC does **not** keep workers across trials. It builds and stops a coordinator per `run_trial_persistent` call (`persistent_worker_coordinator.py:2796, :2809, :3008-3009`). Chapter 9 :1301 says otherwise | NEW (a doc/code mismatch) |
| A stale worker with the same `worker_id` would be admitted today. There is no run or allocation field in REGISTER (`miner/range_miner_protocol.py:80-89`; `worker_id` = `hostname:gpuN`, `range_miner_worker.py:1890`) | NEW in code terms. Beta raised the risk |
| No outside cancel path for a Step-1 miner trial. No idle or pending state published by WATCHER. No claim on port 5700, the GPU or `/dev/shm` | NEW |
| Main lacks all three functions the LL-12 validator imports, shown by an AST check on CPU. None of the three acceptance flags exist on main | ALREADY RECORDED (row A3). The run is new evidence |
| The LL-12 branch validator has no check against the discovery boundary | ALREADY RECORDED in general (TODO :109). Line detail NEW |
| Amendment item 2, "meant to run continuously" (`CONTRACT…:22-23`), is repeated in `CLAUDE.md:58`, `AGENTS.md:50`, overview :43, :76, :96, :108 | ALREADY RECORDED. Idle-time CHANGES A RULING (Beta agrees, R1 :22) |
| The owner's own 24 November words for item 2 are not in any primary file on this host. The cited `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md` was not found (`find`); they exist only as a quote in `RECONCILIATION_SELFPLAY_20261203.md:22` | NEW (UNVERIFIED from a primary source) |
| Stale pointers: A3 and B11 cite "item 6 row (:67)", which is now :82. Beta cites B-2 at :77; it is now :86 | NEW, small |

**Not searched:** the private repository, ser8, the rigs, the live ledgers, Optuna internals, the claude.ai project docs. The branch suite `tests/test_selfplay_loop.py` was not run: it needs the old e2e worktrees and run H.

---

## A. S149 fix (row B39)

**What decides it**
- S149's purpose is to stop data loss at the end of a run (`docs/SESSION_CHANGELOG_20260321_S149.md:58-75`).
- D3.5 §7.1a says a regular file at an alias path fails closed and "must stop the run" (`docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE5_D3_5.md:284-311`, gate F39 `:743`). This is binding.
- D6.1 already moved the S152 flush off the aliases (`window_optimizer_integration_final.py:396-423`, gate G-NO-ALIAS-COLLISION `tests/test_s172_d6_1_flush_durability.py:1360-1424`).

**What is broken (verified)**
- **The writer.** `window_optimizer_bayesian.py:232-300`, inside the Optuna per-trial callback, writes when `survivor_accumulator['bidirectional']` is non-empty (`:233-235`). It writes to bare names in the run root and uses `os.replace` (`:281-292`), which swaps out the finalizer's symlink itself.
- **The flush gate.** The D6.2 flush runs only when `new_since_last >= _FLUSH_EVERY` (`window_optimizer_integration_final.py:762-767`; `_FLUSH_EVERY` default 10, `:307`). When it does run, it empties memory (`:831-838`).
- **So** a trial that ends with 1–9 unflushed raw records leaves them in memory. S149 writes regular files, and `_bootstrap_root_aliases` raises (`utils/run_finalizer.py:1406-1412`).
- **The setting.** `PRNG_FLUSH_EVERY=1` flushes every non-empty chunk, so S149 sees an empty list. This is not a complete workaround: a failed flush keeps the records in memory (`:769-781`, `:850-856`), and S149 then fires anyway. That second point is a code reading only (UNVERIFIED by a run).
- **Log confirmation.** `~/screen1_bayes_20261204/logs/screen/launch_006/optimizer.out` (sha256 `caa1b017…`): `[S149-CKPT] … +4 new seeds` at :100, then the traceback `finalize_run :1709 → _bootstrap_root_aliases :1407 → PublicationError` at :146-161.
- **CPU demo.** `_scratch/s149/b39_demo.py` uses the real callback and the real bootstrap. With 0 records the aliases stay intact; with 4 records the bootstrap raises.

**Fix plan (recommend option A: remove the S149 block, or pass `survivor_accumulator=None` at `window_optimizer_bayesian.py:989`)**
- **Nothing reads the S149 output.** Resume reads only the D6.2 checkpoint (`recover_checkpoint`, `window_optimizer_integration_final.py:1057`). Step 2 refuses anything that is not the finalizer symlink (`utils/step2_input_check.py:9-20`).
- **Rejected options:**
  - Redirect the write to another path. That duplicates D6.2 with 2–4 of the 24 required fields.
  - Make the finalizer tolerant. D3.5 forbids it.
- **Size:** 1 source file, plus 1 new gate. The gate runs the callback with a non-empty accumulator over a temp root that holds the aliases, then checks both are still symlinks and the bootstrap passes, with a mutant that restores the block. It would sit beside G-NO-ALIAS-COLLISION in `tests/test_s172_d6_1_flush_durability.py`.
- **Re-run:**
  - `test_s172_phase5_d3_5_finalizer.py` (F38/F39)
  - `test_s172_d6_1_flush_durability.py`
  - `test_s172_d6_2_checkpoint_reconciliation.py`
  - `test_hash_policy_b1_b6.py`
  - `test_step1_random_screen.py` (both wrap `create_incremental_save_callback`)
- **Then** the runbook's `PRNG_FLUSH_EVERY=1` can go back to the default.

**Depends on:** Beta before commit (Step-1 launch path; B39 says so). No owner question, no GPU. One real screen launch with the default threshold and 1–9 survivors is the end-to-end proof.

## B. U-34 fix, option (b), after the PWC §7 investigation (row B37, Beta Q2)

**What decides it**
- Part B §7: lifecycle is "owned inside the backend"; the PWC investigation comes "FIRST"; "adopt the RESPONSIBILITY, never the code"; Phase-7 needs backend-owned startup (`docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:176-191`).
- Gate A6: an explicit shutdown exits with zero reconnects (`tests/test_s172_defect_a_transport_recovery.py:1207-1238`, registered at :2125-2132).
- Beta Q2 (SUGGESTION, `:42-48`): (b), scoped to one authorized study or allocation; keep A6 and add a distinct trial completion; bind workers to the current allocation; test a stale worker with the same ID.

**What is broken or missing (verified)**
- **Every terminal state sends `MinerShutdownMessage`** (`miner/range_miner_coordinator.py:10706-10710`). The worker treats it as terminal (`range_miner_worker.py:2884-2891`).
- **There is one frame type for both "trial over" and "stop".** The protocol's `reason` field exists but is never read (`range_miner_protocol.py:182-184`).
- **The backend has no spawn, respawn or reap code** (grep of `miner/*.py` for Popen, subprocess, respawn and spawn found nothing). Workers come from `scripts/launch_fleet_manual.sh` (STOPGAP) or `gate12_launch.sh`, which uses a host-wide `pkill`.
- **The worker's first connect makes one attempt** (`:2279-2280`).
- **Its recovery budget is cumulative and anchored on 180 s** (`:1915-1921`). An idle wait between trials would eat that budget.
- **Nothing binds a worker to a study.** `--run-nonce` and the release barrier are used once per launch.
- **PWC section-7 findings** (source read, the draft of the §7 brief):

| Responsibility | PWC | RANGE-MINER today | What (b) needs |
|---|---|---|---|
| startup | per trial, inside the backend (`persistent_worker_coordinator.py:1157-1305`, :2796, :2809) | operator scripts only | a backend-owned allocation, opened once per study |
| stagger / readiness | stagger constants :117-119; ready gate :1708-1745 | `STAGGER=3` in the script; sentinel and barrier; 180 s admission | keep admission unchanged; move stagger and release into the backend |
| scoped respawn | `_ensure_worker_alive` per-node lock (:1748-1767) | none | optional; only between trials |
| planned shutdown | worker `_shutdown_requested` (`pwc_worker_service.py:187-192`) | one frame for both | separate `trial_complete` from `shutdown` |
| orphan cleanup | launch token on argv, token-scoped reap, 15 s grace (:258-300, :1804-1830) | host-wide `pkill` | `allocation_id` on argv; token reap; a worker idle bound |

PWC itself stops its workers after every trial (`:3008-3009`). So §7 supports backend-owned startup, readiness and reaping, but **gives no precedent for surviving a trial end. That part of (b) is new design.**

**Fix plan**
1. **A new `trial_complete` frame,** with a protocol version bump.
   - On `trial_complete`, the worker drops unsent results, closes, and waits to re-register, with its own idle budget that is not charged to `_recovery_spent_s`.
   - `shutdown` keeps A6 unchanged.
2. **An `allocation_id`,** minted by the backend and put on the worker's argv and in REGISTER.
   - `_serve_register` refuses a mismatch next to `_execution_set_admission` (`:11710-11713`).
   - Assignment requires frozen membership AND the current allocation.
3. **Late work.** Stripe ids are run-prefixed and unknown stripes are rejected without touching the ledger (`:4011-4020`). This needs a gate only.
4. **Reaping** by allocation token when the study stops, within a declared bound. The worker idle bound is the backstop after a crash. Both numbers feed the Q3 release bound (item C).
5. **Coordinator lifetime.** Keep one coordinator per trial; this stays inside the certified "one active trial per coordinator" boundary. The allocation may hold the 5700 listen socket through the existing `context["listen_sock"]` hook (`:9648-9654`).

- **Files:** `miner/range_miner_protocol.py`, `miner/range_miner_worker.py`, `miner/range_miner_coordinator.py`, one new `miner/` allocation module, the miner branch of `window_optimizer_integration_final.py`, and `scripts/launch_fleet_manual.sh`. The estimate is about 400–700 lines with tests (UNVERIFIED).
- **New gates** (names proposed):
  - A6-TC1: `trial_complete` gives zero recovery attempts and the same identity re-registers.
  - A6-TC2: a final shutdown after `trial_complete` still exits.
  - A9: a stale worker with the same id and an old allocation is refused (plus a mutant).
  - A10: a late result for a prior-run stripe is rejected.
  - A11: the idle bound expires and the process exits.
  - A12: the study-stop reap finishes within the bound.
  - A13: two committed trials run in one process, with N worker starts, not 2N.
  - A14: the idle wait does not charge the recovery budget.
- **SR-1:** add `RangeMinerCoordinator._serve_register` to `DECLARED_CHANGED` in `tests/test_s172_r1_drain_remedy.py:2129` and `tests/test_s172_mp1_drain_attribution.py:1407`, with FIELD-style provenance. Add new defs to mp1 `DECLARED_ADDED` (:1443) and to R-1's added check (:1066).
  - `tests/test_s172_admission_stall.py:502-520` asserts no def is added or removed. Whether it is green at `1637ebe` is UNVERIFIED.
- **NO-TOUCH surfaces stay byte-identical:** mp1 :1348-1356, attempt6 :4387-4390, h1h2 :3529-3532, defect-A admission surfaces :2066-2075, and A8's budget of 180.
- **Beta's speed measurements** (`:44`):
  - On CPU loopback: worker starts per study, registrations per trial, and the mechanical gap between trials.
  - On one VM101 card: the real idle time between trials.
  - On the fleet: kernel launches per trial (no counter exists in `miner/`, grep) and work per hour.

**Depends on:**
- Michael: accepting that A6 gains a third, non-terminal outcome, and the PHASE7_PREREQUISITES "long-lived" question (`:85-97`; whether that covers the worker process is UNVERIFIED).
- A short §7 brief written first. Section B above is its draft, including the Chapter 9 :1301 correction.
- Beta before commit (worker, coordinator and launch path).
- The rig code sync (protocol and worker must match).
- GPU runs that Michael launches.

## C. Beta Q3, OBJECTION LIVE: release bound, claim, resume records

The answer is drafted separately: `docs/exchange/to_beta/X-SELFPLAY-ENGINE_R2_ALPHA_ANSWER_Q3_draft.md`.

**Measured (no GPU),** from screen trial 1's logs (`_scratch/q3/timing.py`):
- Wall time per launch: 23 / 33 / 178 s (min / median / max), Bayes arm.
- Longest stripe in a launch: up to 22.6 s.
- Teardown: 0.001 s.
- Coordinator summary line to process end: up to 10.6 s.

**What is broken or missing:**
- There is no external cancel (no `import signal` in the coordinator or Step-1 files: `grep -c` = 0).
- `serve_timeout` has no limit (deliberate).
- Abort cleanup can take up to 600 s, then executor waits with no limit of their own (`range_miner_coordinator.py:628-630`, `:10673-10740`).
- No claim exists on port 5700, the GPU or `/dev/shm`. The only exclusion is `EADDRINUSE` (`:9650-9654`).
- WATCHER's claim is per workspace and is not passed to children (`agents/watcher_loop.py:412-445`).
- No idle or pending record is published.
- Optuna RUNNING trials are never failed after a crash (no `fail_stale_trials`).
- Selfplay has no resume.

**Fix plan:**
- A cooperative cancel (a new terminal class) in the miner backend.
- Host-level flock claims per resource class, with a foreground demand record checked under the claim.
- A WATCHER-published idle record.
- Fencing by allocation token.
- A play record with one score and one sampler update.

**Size:**
- Coordinator cancel: 1–2 miner files plus gates. This overlaps B's reaping.
- The claim library: a new module plus `flock(1)` wrappers in 3–4 shell launchers and `ramdisk_preload.sh`.
- WATCHER idle record: `agents/watcher_loop.py` plus gates.
- The runner's play record: in the new runner.

**Measurement:** 20 or more repeats for each arrival case on one card.

**The owner decision it needs, stated plainly:** *When a new draw arrives while selfplay is using a GPU, the rigs or the RAM disk that TFM also needs, may TFM wait at all? If yes, up to how many seconds?*
- "Zero" means selfplay runs unattended only on hardware the cycle never uses.
- Otherwise, Alpha proposes starting at 60 s for Step 1 on the 3080 Ti, to be measured and then accepted by Michael.
- Steps 2–5 get no bound until they can be stopped cleanly.
- Until Michael answers, shared-resource selfplay is manual only.

**Depends on:** the operating-contract choice (item E); U-34 (b)'s reaping bounds; Beta before commit (backend cancel, arbitration); a GPU for the measurement.

## D. LL-12 / LL-14 rework (rows A3, B11)

**What decides it**
- LL-12 and LL-14 are defined at `docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md:142, :144`, and ordered at :231, :235.
- Beta X-SELFPLAY-DESIGN R2, "Rework first" (`docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:55-56`; R1 :71 drops the one-field proposer as the primary search).
- Owner: "And it needs landed!" (`OWNER_RECORD_selfplay_evening_20261203.txt:6`).
- The promotion rule belongs to item 7 (`OWNER_RULING_no_manual_approval_20261130.txt`).

**What is broken or missing (verified):**
- An AST check of the branch imports against main (`~/venvs/torch/bin/python3 -I _scratch/ll/check_imports.py`) finds three missing:
  - `selfplay_orchestrator.survivors_to_xy`
  - `inner_episode_trainer.fit_predict_neural_net`
  - `selfplay_orchestrator.resolve_step5_mirror`

  All are missing on main.
- Main's `chapter_13_acceptance.py` has none of `--selfplay-validation`, `--hit-evidence` or `--active-file`; its CLI is at :1119-1140.
- The branch suite pins old e2e worktree paths (`tests/test_selfplay_loop.py:92-95`) and sha256 values that no longer match main's in-tree `scripts/diagnostics/` tools.
- **The branch validator has no discovery-boundary refusal.** `seal_from` defaults to None, which means the whole declared dataset is used, unsealed.

**Fix plan:**
- **Port the pure pieces** (spec, ledger, rules, report, pins; about 350–400 of 798 lines) into a new report-only module.
- **Rewrite against main:**
  - X/y through `survivors_to_xy_step5` and `input_profile`;
  - the NN arm through `TrainerConfig` and `_train_fold_subprocess`;
  - walk-forward through `selfplay_window` (`scripts/diagnostics/e2e_walk_forward.py:812`);
  - Beta R1 Q4 scoring (one declared k, paired targets);
  - a mandatory boundary refusal through `utils/discovery_boundary`;
  - mandatory `seal_from` on real history.
- **LL-14:** port as an optional proposer (default `inherit`), with no weight move and `attribution_prior` deferred.
- **Retire with a record:** the branch acceptance hunks, `hit_rate_shadow` as a promoter, the branch X/y helpers, G-LINEAGE and G-TREND (superseded by `test_c13_lineage_ll13.py` and `test_selfplay_trend_record.py`).
- **Gates:**
  - Ported: G-PROPOSER, G-HITVAL, G-RANK, G-INSAMPLE, G-WF, G-NN-SHADOW, G-MIRROR.
  - New: G-INHERIT-INERT, G-BOUNDARY, G-SEAL, G-PAIRED-K, each with mutants.
- **Size:** 6–8 files (2 new modules, small hunks in `selfplay_orchestrator.py` and `policy_conditioned_episode.py`, 1 suite, 1 READY note). `chapter_13_acceptance.py` is untouched in this phase.

**Depends on:**
- Beta after commit, while it stays a report-only tool. Beta before commit for anything in `chapter_13_acceptance.py`, shared trainer or walk-forward code, or item 7's input.
- Answers to B11 Q5 (does the walk-forward driver call it?) and Q6 (candidate from selfplay, or operator JSON first?).
- The selfplay runner (for Q6 "from selfplay").
- Item 7's gate before anything is promoted.
- A GPU only for NN training at real scale.

## E. Operating-contract wording (item 2 of the 2026-11-24 amendment)

**Where the wording lives:**
- `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:22-23` ("Selfplay is meant to run continuously…") and :294.
- `CLAUDE.md:58-60`.
- `AGENTS.md:50`.
- `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:43, :76, :96, :108`.

**Owner words, 2026-12-04:** "…thats the time for self play to run-when TFM has done its work and is idle waiting for new draws or directin from watcher" (17:14, `OWNER_RULING_s90_landing_20261204.txt:53`); "the operting contract is tenative- we are in development" (17:16, `:54`).

**Interactions:**
- Items 1 and 3 of the amendment (grading and data rules), and the discovery boundary `[0, 4402)`, do not change.
- The idle-time launcher falls under the Run-4 operator-origin constraint. It must not populate `_operator_pin_params` or `_pin_bundle` without review (`docs/TB_RULING_RUN4_ROUTING_PATCH_REVIEW_R2_APPROVED.md:50`; `docs/BACKLOG.md:590-591`).

**Wording options for Michael** (each also records "Tentative: we are in development, owner 2026-12-04 17:16"):
- **(A)** "Selfplay runs when TFM has finished its cycle and is waiting for new draws or for WATCHER. On resources the TFM cycle never needs, it may run at any time. Triggers may start or redirect it, under the same rule."
- **(B)** "Selfplay runs only when TFM is idle. Unattended selfplay on shared resources waits until Michael accepts a measured release time; until then such runs are started by hand."
- **(C)** Keep "continuously" and add a note: "owner 2026-12-04: tentative; idle-time use under study (B41)".

**Files the owner or lead would edit:** contract :22 and :294 (plus a v1.3 line), `CLAUDE.md:58`, `AGENTS.md:50`, overview :43, :76, :96 and :108. Under (C), the contract only.

**Alpha's recommendation:** (B) now, moving to (A) when the Q3 bound is accepted. (B) is the only option consistent with Beta's LIVE objection without new code.

**Also:** Michael is asked to supply the 24 November owner-intent document so its words can be filed under `logs/e2e_session/`. They are not in any primary file here.

## Recommended order

Inside agreed order (3) for selfplay. Runs 1–3 of Steps 0–6 and the rig code sync stay ahead, as recorded (`docs/TODO_CONSOLIDATED.md:58`).

1. **A: S149 fix.** Small, independent, CPU-testable, no owner question. It removes a screen-run failure and the `PRNG_FLUSH_EVERY=1` workaround. Beta before commit.
2. **E: owner picks the wording** (no code). This decides whether Q3 needs a bound at all.
3. **C: send the Q3 answer** once the owner answers section 0 of the draft.
4. **B: write the §7 brief, then send the U-34 (b) design note to Beta,** in one exchange with C's cancel and reaping bounds, because they share the allocation token and the bounds.
   - Then build on CPU loopback, run an attack agent, get Beta before commit, do the rig sync, a two-trial run on one VM101 card, then the fleet measurement.
5. **D: LL-12/14 report-only tool,** CPU only. It can run in parallel with step 4 once Q5 and Q6 are answered or defaulted. Real-history plays wait for the boundary refusal and the runner.
6. **Unattended selfplay on shared resources:** only after B and C are proven and Michael has accepted the bound.

## Proposed to-do row text (not edited; for the lead)

- **B39, append:** "[2026-12-05 s103i] Mechanism traced. The S149 callback (`window_optimizer_bayesian.py:232-300`) writes when 1 to `PRNG_FLUSH_EVERY-1` raw records remain unflushed (`window_optimizer_integration_final.py:762-767, :831-838`). Reproduced on CPU (`_scratch/s149/b39_demo.py` in s103i). Nothing reads the output; resume uses D6.2. Proposed fix: remove the block + one gate; Beta before commit. Plan `PLAN_SELFPLAY_OPEN_ITEMS_20261205.md` §A."
- **B37, append:** "[2026-12-05 s103i] PWC §7 source read: PWC also stops workers per trial (`persistent_worker_coordinator.py:2796, :2809, :3008-3009`; Chapter 9 :1301 says otherwise). Cross-trial survival is new design. A same-id stale worker is admitted today (no allocation field in REGISTER). Fix plan §B: `trial_complete` frame, `allocation_id`, token reap, gates A6-TC1/2, A9–A14; owner decision on A6's third outcome."
- **B41, append:** "[2026-12-05 s103i] Q3 answer drafted (`docs/exchange/to_beta/X-SELFPLAY-ENGINE_R2_ALPHA_ANSWER_Q3_draft.md`), not sent. Needs the owner's answer: may TFM wait at all for selfplay to release shared resources, and for how long (proposed start 60 s for Step 1 on the 3080 Ti, to be measured). Until then shared-resource selfplay is manual only."
- **New row B41a / order (3), selfplay:** "Operating-contract wording: amendment item 2 ('meant to run continuously') against owner 2026-12-04 17:14 and 17:16. OPEN: owner picks (A), (B) or (C) (plan §E). Then one wording landing: contract :22, :294; CLAUDE.md:58; AGENTS.md:50; overview :43, :76, :96, :108. The idle-time launcher is under BACKLOG §22 (Run-4)."
- **A3 and B11:** correct "item 6 row (:67)" to ":82". **Row B-2:** Beta's citation ":77" is now :86 (informational).

## Verification

Anchors I re-read myself:
- `window_optimizer_bayesian.py:232-236, :281-283`
- `window_optimizer_integration_final.py:307, :762-767`
- `range_miner_coordinator.py:9650-9654, :10706-10710`
- `range_miner_worker.py:2884-2891`
- `agents/watcher_loop.py:422-424`
- `CONTRACT…:22-23`
- `grep -c "import signal"` (0 in the three Step-1 and coordinator files)

Sub-agent runs:
- the B39 CPU demo;
- the LL-12 import AST check;
- the screen-log timing script;
- one CPU gate suite, `tests/test_s172_admission_liveness.py`: rc 0, 129 s, loopback; not touched by us, run only to read the timing of the abort path.

Everything else here comes from the sub-agents' source reads. Statements marked UNVERIFIED were not checked. No hit rate was measured or claimed.
