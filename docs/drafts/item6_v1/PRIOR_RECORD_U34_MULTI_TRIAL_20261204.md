# PRIOR RECORD + OPTIONS · U-34: miner workers exit after every trial, so a multi-trial Step 1 run has no fleet for trial 2 (s95d, read-only, 2026-12-04)

Base: main `549b73a`, worktree `/mnt/scratch/tfm_worktrees/s95d`. No code changed, nothing launched, no rig or GPU touched.
Subject: within one Step 1 process, RANGE-MINER workers exit at the end of every trial, so trial 2 has no worker. Owner
2026-12-03, of selfplay: "its supposed to be free range to find things"; "Monte Carlo=a large number of random plays"
(quoted in `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md:34`, and in
`docs/exchange/to_beta/X-SELFPLAY-DESIGN_R1_ALPHA_REVIEW_REQUEST_selfplay_free_range.md:58`). The yardstick is
pool hits against `k/1000` on unseen draws. Nothing here is judged by whether a seed is found.

## Prior record

### 1. Searches run (all on `549b73a` unless the path says otherwise)
- `grep -rn -i "U-34\|U34" docs --include=*.md -l` (whole `docs/`, incl. `docs/drafts/`, `docs/exchange/`).
- `grep -n -i "U-34\|second trial\|trial 2 has no worker\|relaunch.*worker\|worker.*relaunch" docs/TODO_CONSOLIDATED.md`;
  `grep -n -i "persistent" docs/TODO_CONSOLIDATED.md`; `grep -n -i "multi-trial\|launch code\|window_trials\|random.*screen\|X-RANDOM-SCREEN\|screen study\|chunk" docs/TODO_CONSOLIDATED.md`;
  `grep -n -i "backend-owned\|launch_fleet_manual\|worker-launch\|worker launch" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md`.
- `grep -n -i "U-34\|second trial\|relaunch\|persistent.*worker\|persistent GPU\|multi-trial\|one active range-miner trial"` over
  `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`; `ls docs/TB_RULING_* docs/PROPOSAL_*` filtered for
  persist/worker/multi/trial/selfplay/random/screen.
- `grep -rln -i -E "U-34|second trial|trial 2 has no|worker-launch mechanism|worker launcher|supervisor|relaunch.{0,20}worker|worker.{0,30}between trials|persist.{0,20}across trials"`
  over `docs/exchange docs/TB_RULING_* docs/PROPOSAL_* docs/BACKLOG.md docs/LEADS.md docs/CHAPTER_* docs/*_AUDIT.md`.
- `grep -rln -i "one active range-miner trial\|one trial per coordinator\|single-trial coordinator\|ephemeral coordinator" docs`;
  `grep -rln -i "backend-owned startup\|backend-owned worker\|backend-owned launcher" docs`.
- `grep -rn -o -E "window_trials[\"']?[:= ]+[\"']?[0-9]+" docs ~/skipsw_launch_i.sh` (values other than 1).
- `grep -rn -i -E "one-trial launch|chained launch|launch per (trial|window)|N launches|separate launches" docs/drafts docs/exchange docs/TODO_CONSOLIDATED.md`.
- Run logs on this host (outside the repo): `grep -o -m1 -E -- '--trials [0-9]+'` over
  `~/distributed_prng_analysis/logs/*.log`, `~/skipsw_run_*/logs/*.log`, `~/stage4_run_miner/logs/*.log`; then
  `grep -E "Trial [0-9]+ (finished|failed)|TC_|Traceback"` in the four miner logs with `--trials > 1`;
  `grep SESSION_END ~/skipsw_run_i/logs/miner_workers/zeus-ubuntu-vm_gpu0.log`.
- Code read: `miner/range_miner_coordinator.py`, `miner/range_miner_worker.py`, `miner/range_miner_protocol.py`,
  `window_optimizer_integration_final.py`, `window_optimizer_bayesian.py`, `utils/step1_sampler.py`, `window_optimizer.py`
  (argparse), `scripts/launch_fleet_manual.sh`, `~/skipsw_launch_i.sh` (outside the repo).
- `/mnt/scratch/tfm_worktrees/s95b/docs/drafts/item6_v1/CHECK_SCREEN_TRIAL_READINESS_20261204.md` §2 B-1 (another worktree; not on main).

### 2. Documents that decide, authorise, schedule or record the subject

| Document, section | What it says | Label |
|---|---|---|
| `docs/drafts/item7_v1/U34_MINER_SECOND_TRIAL_20261203.md` (all, agent s86r) | By reading: no, workers do not serve trial 2; mechanism items 1-5; YES-WITH-CONDITION only with a relaunch and release between trials; not tested by a run | ALREADY RECORDED (the mechanism) |
| `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:382`, `:1153`, `:1270` | U-34 row: "run 3 as a multi-trial search needs new launch code" | ALREADY RECORDED |
| `docs/drafts/item7_v1/READY_STEP3_STALE_CHUNK_LANDING_20261203.md:54`; `READY_RUNBOOK06_SINGLE_20261203.md:82`; `CHECK_RUNBOOK06_THREE_RUNS_20261203.md:124` | U-34 listed as answered by reading / kept UNVERIFIED | ALREADY RECORDED |
| s95b `CHECK_SCREEN_TRIAL_READINESS_20261204.md` §2 B-1 (line 127), §3 line 146, §6 line 218 | U-34 applied to the cheap screen: BLOCKS an N-window study per arm; workaround = Bayesian arm as N chained `--resume-study` launches, random arm as N one-trial studies with seeds 1..N (owner Q2); rigs not recommended | ALREADY RECORDED (in a worktree draft, not on main) |
| `docs/TFM_PROJECT_FACTS_SKILL.md:1409-1412`; `docs/TB_NOTE_AMENDMENTS_COMMITTED_GATE12_REQUEST.md:23-25` | Certification boundary: "one active range-miner trial per coordinator process", reconnect within that lifetime; concurrent `run_id`s and mid-trial continuation after coordinator death NOT certified | ALREADY RECORDED; governs option (c) |
| `docs/TFM_PROJECT_FACTS_SKILL.md` §2.54 (`:2872-2918`), esp. `:2916-2918` | "RANGE-MINER still has no worker-launch mechanism — the fleet is hand-started via `scripts/launch_fleet_manual.sh`"; the Phase-7 soak (50 trials) has NOT run | ALREADY RECORDED |
| `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md` §7 (`:174-191`) | Owner constraint, accepted by Beta as binding (Aug 2026, before the 2026-11-11 authority ruling): RANGE-MINER is a standalone Step-1 backend selected by one flag, so "worker lifecycle is owned inside the backend — not by WATCHER, Chapter 13, self-play or any caller-specific layer"; "Final Phase-7 certification requires backend-owned startup"; separate brief, not started | ALREADY RECORDED; **an option that puts worker lifecycle in a caller (selfplay, a driver script, WATCHER) CHANGES A RULING** (owner). The owner's own words were not located; the text is the brief's restatement [UNVERIFIED wording] |
| `scripts/launch_fleet_manual.sh:1-23` | "STOPGAP"; Beta requires a backend-owned launcher; the script "does not supervise, restart, health-check or reap anything"; delete it once the backend owns startup | ALREADY RECORDED |
| `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:1508-1515` | Same as above; Chapter 9 says "Tracked as open in `docs/TODO_CONSOLIDATED.md:92`" (that line number is stale; the row is now `:297`) | ALREADY RECORDED (stale cross-reference noted) |
| `docs/TODO_CONSOLIDATED.md:297` | Row: "RANGE-MINER has no worker-launch mechanism; the fleet is hand-started", REVIEW, blocks "unattended operation" | ALREADY RECORDED. It does not name the per-trial exit |
| `docs/TODO_CONSOLIDATED.md:295` | Phase-7 soak, 50-trial WATCHER run, NOT RUN; the 2026-08-04 soak failed | ALREADY RECORDED. **The consequence that the soak as written would end at trial 2's admission timeout is NEW** (see §3) |
| `docs/TODO_CONSOLIDATED.md:171` (B32) + `docs/drafts/miner_skip_switch_v1/PLAN_MULTITRIAL_SWITCHED_SEARCH.md` §6 D1-D7 | Multi-trial switched search, planning only; its launch line uses `"window_trials": N` in one launch (`:59`); grep for shutdown/relaunch/exit finds nothing | ALREADY RECORDED (the plan); **that the plan's single N-trial launch hits U-34 is NEW** |
| `docs/TODO_CONSOLIDATED.md:93`, `:96`, `:97` | Cheap screen (miner route required); random sampler landed `07e018b`, "never resumed"; `step1_trial_history` `INSERT OR IGNORE` loses a second arm's rows at the same `seed_start` | ALREADY RECORDED; bear on option (d) |
| `docs/TODO_CONSOLIDATED.md:527` (§5 SUPERSEDED) | "TCP worker persistence across trials; ephemeral coordinator benchmark" (TM S163) superseded as PWC-only | ALREADY RECORDED as superseded for PWC. Worker persistence across trials **for the miner** is NEW |
| `docs/TODO_CONSOLIDATED.md:531` (§5) | rrig6600c `GCVM_L2_PROTECTION_FAULT` "attributed to the PWC launch storm; avoided, not eliminated" | ALREADY RECORDED; bears on per-trial relaunch on rigs |
| `docs/PWC_BACKUP_OWNER_RULINGS_20261119.md:49-50` | `n_parallel > 1` switched off by ruling on the miner path; parallel trials are a separate parked job (half-range) | ALREADY RECORDED; every option here keeps `n_parallel = 1` |
| `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` §2.7 (`:248-257`, via the B32 plan M2) | A search owns one study; each chunk attempts `trials_per_chunk` trials; resume with `n_parallel == 1` | ALREADY RECORDED; chained one-trial launches of one study fit it for TPE only |
| `docs/exchange/from_beta/X-RANDOM-SCREEN_R1_BETA_REVIEW.md:64`, `:66` | Each arm in a fresh output root with its own database; keep the explicit warm-start pin optional and report how many trials came from each sampler | ALREADY RECORDED; binds option (d) for random |
| `docs/exchange/to_beta/X-RANDOM-SCREEN_R1_ALPHA_REVIEW_REQUEST_random_sampler_screen.md:102` | "An explicit `--warm-start-*` pin is enqueued first under random too" | ALREADY RECORDED; used in option (d) |
| `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:4-5` (via FF `:40`) | Agent launching adopted in principle only; nothing built | ALREADY RECORDED; a driver is still Michael-launched (rule 3) |
| `docs/PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md` | Persistent GPU workers for **NN training** (Step 5), not the miner | Not this subject (keyword hit only) |
| `docs/exchange/` hits `X-STEP1-CREDIT-WAL_R1/R2`, `X-MINER-SKIP-SWITCH_R3`, `X-PWC-SHUTDOWN_R*` | Keyword hits (sampler connection, study selection, PWC reap); read at the hit | Not this subject |

**To-do row:** no row in `docs/TODO_CONSOLIDATED.md` names U-34 or the per-trial worker exit (grep for `U-34`, `second trial`,
`relaunch` returns nothing). The nearest rows are `:297` (no worker-launch mechanism), `:295` (soak) and `:171` (B32). A row
is owed; it is NEW.

### 3. Label per item this note raises
| Item | Label |
|---|---|
| Mechanism (workers exit after each trial; nothing relaunches them) | ALREADY RECORDED (U-34 note) — re-anchored below, plus one measured log line (run I) |
| No recorded miner run ever completed a second trial in one process; every multi-trial miner launch on record ended at trial 0 for other causes | NEW |
| Phase-7 soak and the B32 plan, as written, would hit U-34 at trial 2 | NEW (consequence of a recorded fact) |
| Options (a)-(d) | (a) inside the backend: NEW, consistent with the Part B §7 constraint; (b), (c): NEW; (d) as a caller that starts workers: CHANGES A RULING (Part B §7 owner constraint) |
| Random arm as N one-trial studies (seeds 1..N) | ALREADY RECORDED (s95b B-1, owner Q2) |
| Random arm as one seeded study via driver-drawn tuples pinned with `--warm-start-*` | NEW |
| Per-trial relaunch on rigs re-exposes the recorded launch-storm fault class | NEW (consequence of `TODO_CONSOLIDATED.md:531`) |

### 4. Not searched
The host beyond the paths named above (no `~/distributed_prng_analysis/logs/e2e_session/` content other than a `grep` for
the owner's two quotes, which found no ruling file), ser8 archives, the private repository, project files not in the
repository, the rigs (powered down; not touched), `docs/` outside the scopes listed in §1, and Optuna internals.

---

## 1. Mechanism (re-read on `549b73a`)

1. **Per-trial coordinator.** The Step 1 miner branch (`window_optimizer_integration_final.py:2063-2077`) calls
   `run_trial_miner(...)` once per Optuna trial (`:2120`). `run_trial_miner` (`miner/range_miner_coordinator.py:12436`)
   builds a new coordinator every call (`build_coordinator`, `:12593`; defined `:12379`) and runs `serve_trial`
   (`:12705`). `serve_trial` is "Single-trial … Runs one trial to a terminal state" (`:9443-9451`).
2. **Listen socket per trial.** Unless the caller passes `context['listen_sock']`, `serve_trial` binds its own socket with
   `SO_REUSEADDR` (`:9648-9656`) and closes it at teardown (`:10725-10729`). The hook exists for tests
   (`:9453`) and is threaded through `run_trial_miner` (`:12513`, `:12666`).
3. **Shutdown frame at every terminal state.** Teardown sends `MinerShutdownMessage` to every registered worker
   (`:10706-10710`), shuts down and closes every connection (`:10714-10724`). Present since Phase 4 (`git log -S` →
   `f1e0c7c`).
4. **Worker exits on that frame.** `_dispatch` on `"shutdown"` sets `explicit_shutdown` and `_stop`
   (`miner/range_miner_worker.py:2886-2891`); `serve_forever` returns with no reconnect (`:2634-2650`, comment "This is the
   branch A6 gates"), calls `shutdown()` (`:2666-2667`); `main` returns 0 (`:3076-3079`). Reconnect happens only on a
   transport loss with `_stop` clear (`:1749-1754`, `_recover_session` `:2750-2775`), inside a run-scoped budget anchored
   on the 180 s admission timeout (`:1781-1809`).
5. **First connect has one attempt.** With no timeout, `connect()` calls `socket.create_connection` once (`:2279-2280`), so a
   worker started before the coordinator listens fails and exits.
6. **Nothing in Step 1 starts workers.** The only `range_miner_worker` reference in `window_optimizer_integration_final.py`
   is the `load_residue_window` import (`:294`). The fleet comes from `scripts/launch_fleet_manual.sh` (local worker
   `nohup` at `:347`), called once per launch by the run launchers (`~/skipsw_launch_i.sh:372`), with one release step
   per launch (`~/skipsw_launch_i.sh:523`).
7. **Trial 2's fate.** Its coordinator waits up to `worker_admission_timeout` (default `DEFAULT_WORKER_ADMISSION_TIMEOUT
   = 180.0`, `:417`; threaded `:12678-12679`), then fails the trial `TC_WORKER_ADMISSION_TIMEOUT` (`:10281-10296`). How a
   failed trial propagates through Optuna (stop the study or record FAIL and continue) was not traced [UNVERIFIED].
8. **Measured once:** run I's local worker log ends with `SESSION_END … "classification": "explicit_shutdown"` at
   2026-11-26T22:58:47Z, its only `SESSION_END` line (`~/skipsw_run_i/logs/miner_workers/zeus-ubuntu-vm_gpu0.log:4`,
   outside the repo). Run I had one trial, so this shows the exit, not trial 2.

Why chunking does not rescue the random arm today: a random study refuses `--resume-study` (`utils/step1_sampler.py:79-80`),
and a fresh study is always named `window_opt_<unix time>` (`window_optimizer_bayesian.py:772-773`, `:876-879`). The
Bayesian arm can be chained (`--resume-study --study-name`, `window_optimizer_bayesian.py:775-836`), with `--trials` read as
the study total and refused once met (`window_optimizer_integration_final.py:1662-1675`).

## 2. Recorded multi-trial miner runs, and how trial 2 got workers

**No recorded RANGE-MINER run completed more than one trial in one process.** Every rig miner run whose log is on this host
ran `--trials 1`, with a fresh fleet per launch:

| Runs | Log | `--trials` | Workers |
|---|---|---|---|
| Gate 12 attempts and later rig runs, 2026-08-09 → 2026-11-15 (incl. Run 4) | `~/distributed_prng_analysis/logs/gate12_2026*.log` (17 WATCHER logs) | 1 each | fleet launched per run (`*_fleet.log` beside each) |
| Stage 4 miner, 2026-11-21 | `~/stage4_run_miner/logs/gate12_20261121_133719.log` | 1 | per launch |
| Skip-switch runs A-D and threshold runs (thr4738, thr4738n, thr3838, thr3030), 2026-11-22 | `~/skipsw_run_*/logs/gate12_20261122_*.log` | 1 each | each launcher calls `launch_fleet_manual.sh` (e.g. `~/skipsw_launch_off.sh:372`); geometry `window_trials 1` (`docs/RESULT_SKIP_SWITCH_RIG_RUNS_20261122.md:63`). Which tree is "run H" was not mapped [UNVERIFIED] |
| Run I, 2026-11-26 | `~/skipsw_run_i/logs/gate12_20261126_145405.log` | 1 | `docs/drafts/anchor_v1/RUNBOOK_RUN_I_20261123.md:99`, `:307` |

Miner launches that asked for more than one trial, all ended at or before trial 0, so trial 2 was never reached:

| Log (host) | `--trials` | Outcome |
|---|---|---|
| `logs/phase7_soak.PREV_20260804_1723.log` | 50 | Trial 0 failed, `MinerIngressError` (threshold provenance) `:119-133` |
| `logs/phase7_soak.log` (2026-08-04 18:08) | 50 | Trial 0 failed, same error `:120-134`; WATCHER still printed "Step 1 PASSED" `:180` |
| `logs/partb_prodshape.log` (2026-08-05) | 2 | Trial 0 failed, same error `:130-144` (`docs/S172_STAGING_PART_B_REPORT.md:308-310` notes the 2-trial run "has not run" as intended) |
| `logs/gate12_prodshape_20260807_180116.log` | 8 | log ends at the `EXEC CMD` line (`:43`); no trial recorded (cited in `docs/CLAUDE_CODE_REPORT_OPTUNA_TO_FULL_SWEEP_PIVOT.md:343`) |

The 2026-08-07 manual-launch brief expected 25 workers to stay up across 50 trials ("a worker dying mid-soak is an abort
trigger", `docs/CLAUDE_CODE_INSTRUCTIONS_MANUAL_FLEET_LAUNCH.md:132-138`), which the code does not do. Other `--trials > 1`
logs on the host (`s162_*`, `s163_3trial_300k`, `s158b_*`, `isolation_test_*`) predate the miner (PWC era) [UNVERIFIED by
content; dated by name only].

## 3. Options

Common to all: `n_parallel = 1` stays (`PWC_BACKUP_OWNER_RULINGS_20261119.md:49`). Sizes are estimates by reading, not
measured. Every option that changes coordinator, worker or launch-path code is a **before-commit Beta class** (CLAUDE.md,
"Beta reviews"), and gets an attack agent first.

### (a) The backend starts its local worker(s) per trial
- **What:** inside `run_trial_miner` (the backend, not the caller), after the listen socket binds and before admission,
  spawn the local node's worker process(es) (`range_miner_worker.py --host 127.0.0.1 --port …`), and reap them after
  `serve_trial` returns. Rig workers per trial would need the same over `ssh` plus the attempt-6 sentinel/release barrier
  per trial (`launch_fleet_manual.sh:151-155`, `:338-347`; `~/skipsw_launch_i.sh:141-144`, `:523`).
- **Touches:** `miner/range_miner_coordinator.py` (`run_trial_miner`), new spawn/reap helper in `miner/`, tests. No worker
  change.
- **Class:** coordinator + launch path → Beta before commit. It is the "backend-owned startup" that Part B §7 names
  (`CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:176-191`), so it fits the owner constraint; Beta's §7 condition
  (investigate PWC's `startup()` first, adopt the responsibility, not the code) applies.
- **Size:** local-only, small to medium (≈150-300 lines with tests). With rigs, medium to large (ssh dispatch, per-host
  release, reaping, per-run CuPy cache policy `launch_fleet_manual.sh:168-185`).
- **Risk:** per-trial process start, GPU init and kernel compile on every trial (overhead UNVERIFIED). On rigs, 24
  launches per trial re-create the launch pattern the GCVM_L2 fault was attributed to (`TODO_CONSOLIDATED.md:531`). A
  spawned worker that fails to connect is invisible until the 180 s admission timeout.

### (b) The worker survives a trial end and waits for the next coordinator
- **What:** distinguish "trial over" from "daemon over". E.g. an optional field on `MinerShutdownMessage` (or a reason
  string) that the coordinator sets at trial end and clears on the last trial; the worker, on "trial over", closes the
  session and re-enters a connect loop (retry on refused) for a bounded idle wait, then re-registers the same identity
  with the next coordinator. Unknown fields are filtered by `from_dict` (`CLAUDE.md` §6, protocol invariants), so an
  old worker reading a new frame exits as today (fails safe).
- **Touches:** `miner/range_miner_worker.py` (`_dispatch` `:2886-2891`, `serve_forever` `:2634-2667`, first-connect retry
  `:2279-2280`, a new idle-wait budget distinct from the §14 recovery budget `:1781-1809`), `miner/range_miner_protocol.py`
  (`MinerShutdownMessage` `:182`), coordinator teardown (`:10706-10710`) and `run_trial_miner` (pass "last trial"), tests.
- **Class:** worker + coordinator → Beta before commit. It changes the meaning of gate A6 (Defect A: an explicit
  shutdown never reconnects, `range_miner_worker.py:1749-1754`), which was certified; owner and Beta must agree to that.
- **Size:** medium (≈150-250 lines plus A6-variant gates: last-trial exits, mid-study exits on idle timeout, a stray worker
  from another run is refused by the frozen execution set).
- **Risk:** the idle gap between trials (Step 1 finalize/ingress on VM101, then the next bind) must fit inside the
  worker's wait; its length is UNVERIFIED. A worker left alive after a crashed study must time out by itself, or it
  "poisons the next run's admission" (`CLAUDE_CODE_INSTRUCTIONS_MANUAL_FLEET_LAUNCH.md:145-147`). The fleet is still
  hand-started once per study, so `TODO_CONSOLIDATED.md:297` stays open. Warm workers avoid repeated GPU init and the
  launch-storm pattern on rigs.

### (c) One coordinator for the whole study
- **What:** build the coordinator once per Step 1 process and call a per-trial serve that keeps the listen socket and
  worker connections, sending no shutdown frame between trials.
- **Touches:** `serve_trial` teardown and admission (`:9443-10730`), `run_trial_miner` and its per-trial staging/ledger
  setup (`:12585-12600`), the Step 1 miner branch (`window_optimizer_integration_final.py:2072-2120`), tests; likely the
  per-stage admission rule (`docs/PROJECT_FILE_CATALOG.md:165`: `expected_workers` live at every stage).
- **Class:** coordinator → Beta before commit; it operates outside the certified boundary "one active range-miner trial per
  coordinator process" (`TFM_PROJECT_FACTS_SKILL.md:1409-1412`) only in the sequential sense, which no run has exercised.
  Re-certification scope would be the owner's call.
- **Size:** large (the certified serve loop is ~1,300 lines; per-trial state, staging and fail-closed paths all assume one
  trial).
- **Risk:** highest. A fault in trial k's teardown leaks state into trial k+1; the certified Gate-12 evidence no longer
  describes the code path.

### (d) An outer driver that chains one-trial launches
- **What:** a script (Michael-launched, `nohup`) that runs N launches of `window_optimizer.py` directly (WATCHER cannot pass
  `step1_objective`/`screen_config`, `TODO_CONSOLIDATED.md:93`), each with `--trials 1` (or the study total for TPE),
  and raises and releases the fleet for each launch as the run launchers do today.
  - **TPE arm:** one study, chained: launch i uses `--resume-study --study-name S --trials i` (refusal at `done >= trials`,
    `window_optimizer_integration_final.py:1662-1675`).
  - **Random arm as one seeded study (NEW):** the driver draws the N parameter tuples itself from one seeded
    `optuna.samplers.RandomSampler(seed=S)` over the same search space (read from the committed bounds, not retyped) and
    passes tuple i to launch i as an explicit `--warm-start-*` pin (`window_optimizer.py:1848-1861`; enqueued as trial 0,
    `window_optimizer_bayesian.py:916-931`; "enqueued first under random too",
    `X-RANDOM-SCREEN_R1_ALPHA_REVIEW_REQUEST…:102`), under `--optuna-sampler optuna_random_control
    --optuna-sampler-seed S+i` so each study records random. The study is then the driver's manifest: `(S, N, i,
    tuple_i, study name_i, results JSON_i, NPZ_i)`, reproducible from `S`. Beta R1 Q6 asks that pinned trials be
    reported as such (`X-RANDOM-SCREEN_R1_BETA_REVIEW.md:66`); every trial here is pinned, so the manifest says so.
    The simpler recorded form (s95b B-1, owner Q2): N fresh one-trial studies with seeds 1..N, no pin; each is the first
    random draw under its seed. Both give N independent draws; the pinned form makes the draw sequence one seeded object.
  - Each launch needs its own output root and database (`TODO_CONSOLIDATED.md:97`; `X-RANDOM-SCREEN_R1_BETA_REVIEW.md:64`).
- **Touches:** a new script under `scripts/`; no production Python.
- **Class:** launch path for runs that count → Beta before commit. **If the driver starts workers, it is a caller-layer
  owner of worker lifecycle and CHANGES A RULING** (`CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:176-178`); as a
  stopgap like `launch_fleet_manual.sh`, it needs the owner's explicit yes.
- **Size:** small to medium (≈150-300 lines of shell/Python, plus a dry-run test with stubs).
- **Risk:** per-launch overhead (process start, P0.5 gate, kernel compile, admission, finalizer) times N, UNVERIFIED;
  the same rig launch-storm exposure as (a); N output roots to bind and compare. No change to certified code.

### (e) What the record already proposes
- **Backend-owned startup** (Part B §7, `:174-191`; FF §2.54 `:2916-2918`; `TODO_CONSOLIDATED.md:297`): a separate brief,
  never written. Option (a) is its per-trial form; (b) is complementary (it keeps started workers useful across trials).
- **s95b B-1 workaround**: chained Bayesian launches, random as seeds 1..N, rigs not recommended (§2 line 127, §6 line 218).
- **U-34 note**: YES-WITH-CONDITION by relaunch and release between trials, called "new launch orchestration".
- **PWC's model** (workers kept alive between trials, `CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:1301`; `pwc.startup()` with
  respawn-on-dead-heartbeat, Part B §7 `:182-184`): the responsibility to adopt, not the code.
- Nothing in the record proposes (c).

## 4. Recommendation

- **One card (VM101 3080 Ti), now:** run the first screen study as (d) with no code change to the miner, in the recorded
  s95b form (TPE chained; random as seeds 1..N, or the pinned one-seed form if the owner wants the draw sequence as one
  object). It needs the owner's yes because a per-launch worker start is a caller owning worker lifecycle, against the
  Part B §7 constraint. It measures the one unknown everything else depends on: per-launch overhead against trial
  time.
- **One card, durable:** build (a) local-only inside `run_trial_miner`. Small, inside the backend, consistent with the
  owner constraint, and it makes `window_trials = N` work on one card for continuous selfplay. Beta before commit;
  attack agent first.
- **Rigs, continuous:** (b), together with backend-owned initial startup (the never-written §7 brief). Per-trial relaunch
  of 24 rig workers, by (a) or (d), repeats the launch pattern the recorded GCVM_L2 fault was attributed to
  (`TODO_CONSOLIDATED.md:531`) on every window; warm workers avoid it. (b) changes certified gate A6's meaning; owner and
  Beta decide. Not (c): largest change, outside the certified evidence, nothing it gives that (b) does not.
- **Owed regardless:** a to-do row for U-34 (none exists); a dated note on rows `:295` (the soak as written ends at trial
  2) and `:171` (B32's single N-trial launch); Chapter 9's stale pointer `TODO_CONSOLIDATED.md:92` → `:297`.
- **The measurement that settles U-34 by run:** `window_trials = 2` on a released fleet, one card is enough; expect
  `SESSION_END explicit_shutdown` after trial 1 and `TC_WORKER_ADMISSION_TIMEOUT` on trial 2. Michael's launch.

## 5. UNVERIFIED
- How a failed miner trial propagates through Optuna (continue or stop the study).
- Per-launch overhead of a one-trial launch; the idle gap between trials inside one Step 1 process.
- Which `~/skipsw_run_*` tree is "run H".
- That the pre-miner `--trials > 1` logs are PWC (dated by name only).
- The owner's own words behind the Part B §7 constraint (only the brief's restatement was found).
- Line-count sizes in §3 (estimates by reading).

## 6. Not searched
See Prior record §4: host paths other than those named, ser8 archives, the private repository, project files outside the
repository, the rigs, and Optuna internals.
