# VERIFY · The UNVERIFIED points of the Step 0-6 readiness report (2026-12-01)

Team Alpha agent, read-only, worktree `20261201-104305-s35b_verify06` at `32335aa`. No GPU, no ssh, no network, no
step dispatched, no commit, nothing written in `~/distributed_prng_analysis`. No draw value was read into this
document or printed. Subject: `~/tfm_worktrees/sub/20261201-100356-s34a_step06ready/docs/drafts/item7_v1/REPORT_STEP0_6_TEST_RUN_READINESS_20261201.md`
(read in full; called "the readiness report" below), points B7, B2, B11, B12, B14, B13.

**Yardstick.** Nothing here is a verdict on TFM. These are facts about whether the steps run in order under WATCHER
and hand over their files. A single 0-6 pass is one frozen pass; hit rate against `k/1000` needs grading on draws the
sieve never saw.

## Prior record

**Searches run** (worktree `32335aa`; `/bin/grep`, so `.json` is not skipped):

| # | Command | Scope |
|---|---|---|
| P1 | `/bin/grep -l -E -i "start-step 0\|--start-step 0\|0→6\|0-6 run\|Step 0.*Step 1.*launch"` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`; same pattern `-rl` over `docs/exchange/` |
| P2 | same scopes, `"192\.168\.3\.120 192\.168\.3\.154\|REMOTE_NODES\|Main-tree coupling\|bare-metal.*Step [23]\|Step [23].*bare-metal\|execution set.*Step [23]"` | as P1 |
| P3 | same scopes, `"reinforcement_engine_config.*(prediction\|Step 6)\|TODO-E2E-5"` | as P1 |
| P4 | same scopes, `"persistent_workers\|enable_vmap\|STEP5-VMAP-GUARD\|NNNormalisation\|scaler.*refus"` | as P1 |
| P5 | same scopes, `"evaluate_results\|file_exists\|skip_on_fail\|--no-llm"` | as P1 |
| P6 | same scopes, `"count-only\|survivor_source\|seal_pool_ledger\|ERROR_SEAL_UNPROVEN"` | as P1 |
| P7 | `"retry_on_localhost\|retried on localhost\|localhost retry"`; `"rig_profile"`; shared-key patterns; `"seq 1 40"`; `"--k 20 --k 20"` | as P1, plus `docs/drafts/e2e_v1/`, `docs/drafts/anchor_v1/`, `docs/*.md` for the bind loop |
| P8 | `/bin/grep -rn -i "remote_base_path\|REMOTE_BASE" docs/ --include=*.md`; `/bin/grep -n "TODO-E2E-5"` | `docs/` |

Hits were opened and the surrounding text read before use.

**Documents found that already record these subjects:**
- `docs/CHAPTER_12_AUDIT.md:26-30`, `:70`: all seven manifests declare `evaluation_type: file_exists`, so the
  heuristic and LLM evaluators are not reached; a failed step whose output file already exists was reported PASSED
  (B1 there; the R-1 `step_failed` branch now covers non-zero exits).
- `docs/CHAPTER_4_AUDIT.md:64` (Q6) and `docs/CHAPTER_9_AUDIT.md:162` (O-6): `run_step3_full_scoring.sh` REMOTE_NODES,
  `ramdisk_preload.sh`, `scripts_coordinator.py`, `run_scorer_meta_optimizer.sh` push IPs and
  `ml_coordinator_config.json` read the bare-metal addresses and are not consumers of the resolved execution set.
- `docs/CHAPTER_3_SCORER_META_OPTIMIZER.md:1146-1150`, `:1531`: Step 2 collection uses `ml_coordinator_config.json`,
  dispatch uses `distributed_config.json`, neither is the execution set (audit F9).
- `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:158` ("Main-tree coupling": localhost jobs `cd` to the main tree,
  `REMOTE_BASE`), `:246-247` (the Step 6 command WATCHER builds, `--k 20 --k 20`).
- `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:438`: failed `scripts_coordinator` jobs are retried once, on localhost.
- `docs/CHAPTER_7_AUDIT.md:44-47`, `:175` (B1) and `docs/CHAPTER_7_PREDICTION_GENERATOR.md:213`, `:982-983`, `:1388-1394`:
  `forward_survivors.json`/`reverse_survivors.json` are count-only stubs since S166 (`8ebdf99`); on them Step 6's default
  dual-sieve path raises `ValueError`; how `--config` is read.
- `docs/drafts/e2e_v1/READY_H3_STEP3_HARNESS_20261123.md:575-579` (TODO-E2E-5): Step 4's output is opened by no Step 5 family.
- `fcd2aeb` (2026-11-28, Step 5 old persistent-worker/vmap path refuses; Beta X-STEP5-VMAP-GUARD R1-R3) and `8128dcb`
  (2026-11-26, Step 6 refuses an NN without its scaler or `y_mean/y_std`); `docs/TODO_CONSOLIDATED.md:36`.
- `docs/RUN4_LAUNCH_CHECKLIST.md:418`, `docs/CLAUDE_CODE_REPORT_GATE12_FAILURE_FORENSICS.md:580`: the 40-iteration bind
  loop before release.

**Labels for each item this document raises:**

| Item | Label |
|---|---|
| B14: every step is graded by file existence; `--no-llm` changes no decision | ALREADY RECORDED (`CHAPTER_12_AUDIT.md:26-30`); the per-step table and the dry check D1 are new evidence for it |
| B2: Steps 2-3 read bare-metal addresses from `distributed_config.json` / `ml_coordinator_config.json` / the script | ALREADY RECORDED (`CHAPTER_4_AUDIT.md:64`, `CHAPTER_9_AUDIT.md:162`, `CHAPTER_3...:1146-1150`). The readiness report labelled it NEW; that label is an error |
| B2: what a mismatch does (silent localhost fallback or a loud stop) | NEW as a traced sequence; each part is recorded (`CHAPTER_9...:438`) |
| B2: WATCHER cannot be told the rig profile through `--params`, so WATCHER always uses the `proxmox` endpoints while Steps 2-3 use bare metal | NEW |
| B7: timing of the run I launcher with Step 0 in front (measured TRSE time) | NEW |
| B7: keys declared by more than one step manifest reach every one of those steps | NEW |
| B11: the Step 6 command carries `--config reinforcement_engine_config.json` | ALREADY RECORDED (`MAP_E2E...:246`, `CHAPTER_7...:1391`) |
| B11: Step 6 reads none of the values Step 4 writes | NEW |
| B12: neither refusal fires on the manifest defaults | NEW (verification) |
| B13: with the default `survivor_source`, Step 6 raises on run-I-shaped Step 1 output and writes no pool | ALREADY RECORDED (`CHAPTER_7_AUDIT.md:44-47`, B1). The readiness report's B13 line "Defaults write an unsealed pool" does not account for it |
| Anything that changes a ruling | none (`CHANGES A RULING`: none) |

**Not searched:** the host beyond the read-only files named below; the rigs and Proxmox hosts (no ssh); the ser8
archives; the private repository; project files that are not in the repository (session handoffs after 2026-11-21);
`docs/exchange/` beyond the P1-P6 file counts (22 hits for P4, 6 for P5, 10 for P6; not opened).

Read-only host files used: `~/skipsw_launch_i.sh`; `~/skipsw_run_i/logs/gate12_20261126_145405.log` (timestamps and
structural lines only); `~/skipsw_run_i/logs/gate12_20261126_145405_evidence.txt` (release lines);
`~/skipsw_run_i/logs/stage4/params.json` (key names only); `distributed_config.json` in `~/skipsw_run_i`,
`~/skipsw_run_thr3030` and the main tree (hostname and `script_path` only); the shape (type, length, key names) of
`~/skipsw_run_i/forward_survivors.json` and `reverse_survivors.json`; key names of two NN checkpoints (D4).

## Summary

| Point | Result |
|---|---|
| B7 | **VERIFIED**, with one launcher line to change and the bind time as an estimate. A single `--start-step 0 --end-step 6` call carries Step 1's search and pins and gives Steps 2-6 their manifest defaults. Bind estimated at ~13-15 s after WATCHER starts, against the launcher's 40 s wait |
| B2 | **VERIFIED.** Steps 2 and 3 address `.120/.154/.162` from three sources. Under a Proxmox boot their remote jobs fail and rerun one by one on localhost; WATCHER proceeds if every rerun succeeds, and stops (escalates) if any fails |
| B11 | **VERIFIED** that the file reaches Step 6 as `--config`. Step 6 reads none of Step 4's values from it |
| B12 | **VERIFIED**: neither the `fcd2aeb` refusal nor the `8128dcb` refusal is set off by the manifest defaults |
| B14 | **VERIFIED.** Steps 1-6 proceed if the step reported no failure and its output file exists and passes its content rule; otherwise they escalate. Step 0 always proceeds. No step is retried by evaluation; only Step 5's training-health check re-runs Step 5. `--no-llm` changes no decision |
| B13 | **REFUTED as the readiness report states it.** Seal flags off put no seal flag on argv. But with the default `survivor_source` and Step 1 output shaped like run I's, Step 6 raises before writing anything; WATCHER escalates. With `survivor_source: scored` it writes `predictions/next_draw_prediction.json` and a history copy, unsealed (by reading; not run) |

## B7. The run I launcher with WATCHER starting at Step 0

**Result: VERIFIED** (mechanism by code reading and dry check D2; timing by measurement plus run I's own log; the
combined bind time is an estimate).

1. **What has to change in the launcher.** `~/skipsw_launch_i.sh:510` passes `--start-step 1 --end-step 1`. That line
   is the only one that names the steps. Its header (`:73-77`) says `--end-step 1` is mandatory because Step 2 would hit
   the converter and `mv` the finalizer's symlink; the readiness report records that as repaired in `4135951` (its B8).
   The header text is stale on that point. Nothing else in the launcher depends on the start step.
2. **The order the launcher uses.** Fleet started parked with `RELEASE_DEADLINE=900` (`:371`); sentinel, liveness and
   cache gates (`§2.5-2.7`); WATCHER started under `nohup` (`:509`); then up to 40 one-second polls for a listener on
   5700 (`:521`); release only after the bind (`§5`).
3. **What WATCHER does before the Step 1 coordinator binds, with `--start-step 0`.**
   - The execution set is frozen at the first `run_step`, i.e. at Step 0 (`agents/watcher_agent.py:2112`). It is built
     from Step 1's declared params (`_step1_declared_params`, `:1894-1928`), so it is the same set a Step 1 start would
     freeze.
   - Step 0 preflight (`:2117`): ssh and GPU probe of the set's nodes. In run I the Step 1 preflight took 1.4 s
     (`gate12_20261126_145405.log:26-29`).
   - Step 0 P0.5 (`:2135-2150`, then `:2278`): `trse.json` declares `lottery_data`, so the dataset is frozen here and the
     on-node digest check runs. The freeze is once per process (`p05_freeze_dataset`, `:898-913`); Step 1 later
     compares its search record with this same frozen version (`:2466-2485`).
   - TRSE itself: **3.76 s and 4.07 s** on CPU on run I's frozen dataset (dry check D5). Timeout 1 minute
     (`:4198`). A timeout or non-zero exit is graded `skip_on_fail` → proceed (B14).
   - Evaluation is file-based, no LLM call (B14), then `time.sleep(1)` at the end of the loop.
   - Then Step 1 as in run I: from WATCHER start to `EXEC CMD` 3 s, first `WORKER_REGISTERED` at +6 s
     (`gate12...log:9`, `:45`, and the 14:55:49 registrations).
   - Estimate: 6 s + ~1.4 s + ~1 s + ~4 s + 1 s ≈ **13-15 s** to bind, against 40 s.
4. **If the bind does not happen in 40 s**, the launcher prints `COORDINATOR NEVER BOUND`, kills the parked workers
   locally and on the three CTs, and exits 1 (`:533-541`). **It does not stop WATCHER.** WATCHER would go on to Step 1
   with its fleet killed. Nothing in Step 0's path at HEAD comes near 40 s in the measured parts; the worst case is a
   hung TRSE held to its 60 s timeout.
5. **Step 1's needs in one 0→6 call.**
   - Open search: WATCHER looks it up itself at Step 1 (`:2402-2531`), not from `--params`. No open search is a clean
     stop without a halt file (`:3378-3390`). The id is written into the step's params (`:2514`) and checked on the built
     argv (`:2657-2671`). The start step plays no part.
   - Pins: the CLI moves the seven warm-start keys out of ordinary params into the operator channel (`:4455`); they are
     captured once at pipeline start (`:3286`) and applied only when `step == 1` (`_step1_explicit_pin`, `:723-732`;
     `:2240`). Step 0 never sees them; Step 1 gets them as in run I.
6. **Steps 2-6 params.** Each step keeps only the keys its own manifest declares (`:2208-2215`). Of run I's 12 ordinary
   keys only `prng_type` is declared by another step (Step 3, same value `java_lcg`). So Steps 2-6 run on their
   manifest defaults; their exact argv is in D2. **New hazard:** keys declared by more than one manifest reach every
   step that declares them: `lottery_data` (Steps 0, 4, 5), `output` (0, 1, 2), `config` (3, 6), `survivors` (2, 3, 5),
   `trials` (2, 5), `study_name` (1, 2), `train_history`/`holdout_history` (2, 3), `step2_apply` (3, 5),
   `prng_type` (1, 3). Example: a `lottery_data` added for Step 0 would also replace `train_history.json` in Steps 4
   and 5. A 0→6 `$PARAMS` should carry none of these unless it means all of them.
7. **Fleet through Step 6.** The preflight runs before every step and blocks hard on ssh failure
   (`:2117-2130`; `PREFLIGHT_HARD_FAILURES` and `classify_preflight_failure`, `:460-479`). The P0.5 on-node digest check also runs for Steps 4, 5 and 6,
   because they declare `lottery_data`/`lottery_history` (`:2278`). The rigs must stay up and reachable until Step 6
   ends. Step timeouts: Step 1 none, Step 5 360 min, Steps 2, 3, 4, 6 120 min (`:4198`, `WatcherConfig`).
8. **B2 meets B7.** In one call, Steps 2-3 start right after Step 1 on the same boot target. Run I's rigs were in
   Proxmox (`gate12...log:23-25`, re-pointed to `.122/.156/.164`). Steps 2-3 would then address the bare-metal IPs (B2).

**Still open (small):** the bind time with Step 0 in front is an estimate. It is settled by the first such run's own
log (WATCHER start to first `WORKER_REGISTERED`); no separate check is needed before it.

## B2. Addresses used by Steps 2 and 3

**Result: VERIFIED** (code reading). Facts are ALREADY RECORDED (Prior record); the mismatch sequence is traced here.

**Step 2, `run_scorer_meta_optimizer.sh`** (`set -euo pipefail`, `:15`):

| Use | Source | Key | Where |
|---|---|---|---|
| Code push (`scp` of three `.py` files) | written in the script | `192.168.3.120 .154 .162` | `:192-196`; failure prints `FAILED on <ip>` and continues |
| Job dispatch | `scripts_coordinator.py` with no `--config` → default `distributed_config.json` | `nodes[].hostname` | `:201`; `scripts_coordinator.py:1144`, `:430-448` |
| Result collection | `MultiGPUCoordinator('ml_coordinator_config.json')` | `nodes[].hostname` | `:243`; `coordinator.py:313` |

**Step 3, `run_step3_full_scoring.sh`** (`set -e`, `:59`):

| Use | Source | Key | Where |
|---|---|---|---|
| Local interpreter | `distributed_config.json` | `localhost` node's `python_env` | `:110-118` |
| `REMOTE_NODES` (mkdir, chunk `scp`, result pull) | `distributed_config.json` | `nodes[].hostname` ≠ `localhost` | `:140-147`, `:354-390`, `:449-462` |
| Ramdisk preload | `distributed_config.json` | `nodes[].hostname` | `ramdisk_preload.sh:26-33` |
| Job dispatch | `distributed_config.json` (off), or `step3_dispatch_nodes.json` derived from it (`--step2-apply on`) | `nodes[].hostname` | `:400-426` |
| Job file paths | `generate_step3_scoring_jobs.py` | absolute `/home/michael/distributed_prng_analysis/...` for every node, localhost included | `generate_step3_scoring_jobs.py:155`, `:239-242`; localhost jobs run with `cwd` = that path (`scripts_coordinator.py:893`); main-tree coupling ALREADY RECORDED (`MAP_E2E...:158`) |

Both config files list `localhost` plus `192.168.3.120/.154/.162` (worktree, `~/skipsw_run_i`, `~/skipsw_run_thr3030`,
main tree). None of these processes freezes an execution set: the set is process-local (`execution_set.py:903-905`
returns the list untouched when none is frozen), only `window_optimizer.py` and WATCHER's `run_step` freeze one, and
WATCHER passes only a copy of its environment to the child (`watcher_agent.py:3113`).

**WATCHER's own endpoints.** WATCHER chooses the profile from Step 1's declared params; `rig_profile` is not in
`window_optimizer.json` `default_params`, so a `--params` value is dropped, and `resolve_execution_set` falls back to
`rig_profiles_config.json` `default_profile: "proxmox"` (`execution_set.py:583`). So under WATCHER the preflight and
Step 1 use `.122/.156/.164` while the Step 2-3 scripts use `.120/.154/.162`. With the committed files, one boot target
cannot serve both.

**What a mismatch does:**
- **Rigs in Proxmox (run I's state).** WATCHER's preflight passes (it checks the CTs). In the scripts, pushes, chunk
  copies and preloads to `.120/.154/.162` fail and are printed or swallowed (`|| true`). Each remote job's
  `ssh michael@<ip>` (no `ConnectTimeout`, `scripts_coordinator.py:898`) fails, and every failed job is rerun once,
  serially, on localhost (`:741`, `:1068-1110`; localhost has 1 GPU in `distributed_config.json`, 2 in
  `ml_coordinator_config.json`).
  - If every rerun succeeds, `scripts_coordinator.py` exits 0 (`:1190`), the script continues, and WATCHER proceeds on
    the output file. The only trace is stdout (`Retrying N failed jobs on localhost`, `[DEBUG] SSH returncode`).
    **Silent as far as WATCHER's decision goes**, and the step runs on one or two local GPUs.
  - If any rerun fails, `scripts_coordinator.py` exits 1, `set -e` stops the script, WATCHER sees a non-zero exit and
    escalates. **Loud.**
  - Step 2 adds a second wall: collection must return all `TRIALS` trials by default (`MIN_COLLECTED=${MIN_COLLECTED:-$TRIALS}`,
    `:69`), else exit 4 with no `optimal_scorer_config.json`. Loud.
  - A localhost-only run may also exceed WATCHER's 120-minute timeout for Steps 2-3; that is a timeout → escalate.
    How long it would take is UNVERIFIED.
- **Rigs in bare-metal Ubuntu.** WATCHER's Step 0 preflight fails ssh to the CTs and blocks hard. Step 0 is
  `skip_on_fail`, so WATCHER moves on; Step 1's preflight then blocks and WATCHER escalates. Loud, before any GPU work.

## B11. Step 4's `reinforcement_engine_config.json` as Step 6's `--config`

**Result: VERIFIED** for the hand-over (code reading and dry check D2). Step 6 reads none of Step 4's values.

- Step 4 argv under WATCHER: `adaptive_meta_optimizer.py --window-results optimal_window_config.json --lottery-data train_history.json --mode full --apply` (D2).
  With no `--config` it loads `adaptive_meta_optimizer_config.json` (tracked) or falls back to built-in defaults
  (`:1130-1137`); both name `target_file: reinforcement_engine_config.json` (`:156`; tracked file `output`).
- With `--apply` and `--mode full` it writes that file relative to the working directory (`update_target_config`,
  `:994-1055`, `:1171-1173`). WATCHER starts children without `cwd=`, so it lands in the run tree. A new file has the
  `survivor_pool` key (`:1016-1024`), which is WATCHER's content rule for this name (`watcher_agent.py:187`), so Step 4
  is graded proceed.
- Step 6 argv: `--config reinforcement_engine_config.json` (`prediction.json` default; D2).
- Step 6 reads it with `PredictionConfig.from_json` (`prediction_generator.py:146-207`): the `prediction` section, or
  the whole file when there is none. Step 4's file has no `prediction` section. The values Step 4 writes
  (`model.hidden_layers`, `training.epochs`, `survivor_pool.max_pool_size`, `_meta_optimizer`) are not keys
  `PredictionConfig` reads; `/bin/grep` finds no reader of them in `prediction_generator.py`. The `prng` section is
  empty in a new file, so PRNG type and mod come from `optimal_window_config.json`, else `java_lcg`/1000 (`:150-165`).
  An unreadable or absent file gives a warning and the defaults (`:1438-1442`), so the hand-over cannot fail Step 6.
- Net: the file reaches Step 6. Step 6 runs on its own defaults plus the CLI flags (`--k 20`, models dir). Together
  with TODO-E2E-5 (Step 5 does not read it either), Step 4's output changes nothing downstream at HEAD.

## B12. Step 5 manifest defaults against `fcd2aeb` and `8128dcb`

**Result: VERIFIED: neither refusal is set off by the defaults** (code reading, dry checks D3 and D4).

- **`fcd2aeb`** refuses when `--persistent-workers` is on (`meta_prediction_optimizer_anti_overfit.py:3488-3492`;
  also `_s96b_use_persistent_workers` at `:1697`, `:1871`, and `:2297`, set only from that flag at `:3637`).
  `reinforcement.json` has `persistent_workers: false`; WATCHER omits a false boolean, so the flag never reaches
  argv (D2). `--enable-vmap` is passed and, per the guard's help text, has no effect with workers off.
  Compare-models children are built without either flag (`:263-320`). Dry check D3: with `--persistent-workers` the
  script exits 1 with the refusal text; with the manifest's flags it passes the guard and fails later only because the
  test input was missing.
- **`8128dcb`** refuses in Step 6 only when the model is `neural_net` and the checkpoint lacks a usable input scaler
  or `y_mean/y_std` (`prediction_generator.py:469-520`). No manifest default touches this. Every NN trial and final fit
  Step 5 runs passes `--normalize-features` (`meta_prediction_optimizer_anti_overfit.py:284-286`, `:2029-2040`,
  `:2727-2737`), and `train_single_trial.py` saves `y_mean`, `y_std` always and `scaler_mean`/`scaler_scale` when
  normalising (`:798-818`). The compare winner is restored by copying its archived `best_model.*` files
  (`:395-403`). D4: two existing NN checkpoints (run H, 11-23; a March compare child) both carry all five keys. Whether
  an NN wins is data-dependent; if it does, the refusal is not expected to fire.
- Not part of B12, recorded for completeness: with `--step2-apply on`, any failed compare child fails Step 5
  (`:362-369`, `883f39d`), as the readiness report says.

## B14. How `evaluate_results` treats each step (with or without `--no-llm`)

**Result: VERIFIED** (code reading and dry check D1). ALREADY RECORDED in substance (`CHAPTER_12_AUDIT.md:26-30`).

The decision order (`agents/watcher_agent.py:1217-1388`):
1. A Step 1 clean stop (`no_open_search`, `search_complete`) ends the run before evaluation; no halt file (`:3378-3390`).
2. If the step returned `success: False` (non-zero exit, timeout, exception, or any pre-dispatch block) and the
   manifest is not `skip_on_fail` → **escalate** (`:1255-1281`).
3. All seven manifests are `evaluation_type: file_exists`, so every step returns from the file branch (`:1288-1351`):
   **proceed** if the `success_condition` file exists, is at least the minimum size and passes its content rule;
   otherwise **escalate**, or **proceed** for a `skip_on_fail` manifest (Step 0 only).
4. The LLM and heuristic evaluators (`:1381-1388`) are never reached for Steps 0-6. **`--no-llm` changes no decision.**
   It only stops the LLM router from being set up at start (`:1175-1181`).
5. Escalate writes the halt file (`WatcherConfig.halt_file` `/tmp/agent_halt`, `:1824`), sends the notifications and
   stops the run. The run I launcher refuses to start while that file exists.
6. **Retry** never comes from `evaluate_results`. The only retry is Step 5's post-proceed training-health check
   (`:3425-3480`): `RETRY` re-runs Step 5 up to `max_retries` from `watcher_policies.json` (default 2, `:3049-3064`);
   `SKIP_MODEL`, an exhausted retry count, or `PROCEED` go on to Step 6.

| Step | File checked (`success_condition`) | Content rule (`FILE_VALIDATION_CONFIG`, `:164-191`) | Proceeds when | Escalates when |
|---|---|---|---|---|
| 0 | `trse_context.json` | ≥ 50 bytes, non-empty JSON | always (`skip_on_fail`) | never |
| 1 | `optimal_window_config.json` | keys `window_size`, `offset` | exit 0 and file valid | non-zero exit, a pre-dispatch block (lookup failure, mismatch, id not routed, P0.5, preflight), or file absent/invalid |
| 2 | `optimal_scorer_config.json` | key `residue_mod_1` | same | same (the script's exits 2, 3, 4, 5 included) |
| 3 | `survivors_with_scores.json` | list of ≥ 50 rows | same | same |
| 4 | `reinforcement_engine_config.json` | key `survivor_pool` | same | same |
| 5 | `models/reinforcement/best_model.meta.json` | keys `model_type`, `feature_schema` | same, then the training-health check | same |
| 6 | `predictions/next_draw_prediction.json` | ≥ 50 bytes, non-empty JSON (no name pattern matches it) | same | same; Step 6's exits 1, 3 (signal gate), 4 (NN refusal) and 5 (seal refusal) all escalate |

D1 shows exactly this table on synthetic files, with `use_llm=False`. Two side facts: a step that exits 0 without
writing, over an older valid file, is graded proceed (the R-1 branch only covers `success: False`); and Steps 2-6 are
skipped as fresh when their output is newer than their inputs (`check_output_freshness`), which also grades proceed.
A fresh run tree avoids both.

## B13. What Step 6 writes with the seal flags at their defaults

**Result: REFUTED as the readiness report states it** ("Defaults write an unsealed pool"). Code reading plus the live
shape of run I's files; not run.

- `prediction.json` defaults `seal_pool_ledger`, `seal_k`, `target_date`, `target_session`, `survivor_source`,
  `survivors_scored` are all null; WATCHER skips nulls, so none reaches argv (D2). Without `--seal-pool-ledger` no seal
  code runs (`prediction_generator.py:1429`, `:1473`, `:1521`, `:1583`).
- With no `survivor_source`, the config default is `intersection` (`:137`, `:201`). Step 6 then reads
  `--survivors-forward` and `--survivors-reverse` (`:1501-1510`). A Step 1 run through the miner path writes them as
  count-only stubs (`window_optimizer_integration_final.py:3885-3893`). Run I's files have exactly that shape: a JSON
  object with the keys `note` and `survivor_count` (132 and 131 bytes). `generate_predictions` sends them to
  `compute_dual_sieve_intersection` (`:703`), whose `_coerce_seed_list` iterates the object's keys and calls `int()` on
  them (`survivor_scorer.py:214-223`, `:236`): `ValueError`. Only `NNNormalisationError` is caught there (`:1573`), so
  Step 6 exits non-zero **before `_save_predictions`**: no pool, no history copy. WATCHER escalates (B14). This is
  `CHAPTER_7_AUDIT.md` B1.
- With `survivor_source: scored` and `--survivors-scored survivors_with_scores.json` (W2, landed `d1dfa3f`), Step 6
  reads Step 3's rows. It refuses unless the model sidecar's `data_context.training_input` binds that file
  (`:1119-1160`); Step 5 records it by default (`--record-training-input` default `on`, `:3474`, passed to every compare
  child, `:319-320`, `:3551`). When it gets through, it writes `predictions/next_draw_prediction.json` and
  `predictions/history/predictions_<timestamp>.json`, both relative to the run tree (`:1014-1069`). No ledger record and
  no seal. Not run end to end through WATCHER: **STILL UNVERIFIED** for that route.
- Smallest check for the scored route: one CPU run of `prediction_generator.py --survivor-source scored --survivors-scored <run H survivors_with_scores.json> --lottery-history <frozen dataset> --models-dir <a run H Step 5 output with a recorded training_input>`
  in a scratch copy, output to scratch, checking only the exit code and the file names written. It needs a Step 5
  sidecar recorded after the 11-29 default change, which run H's (11-23) is not; so in practice it is settled by the
  first 0-6 run's Step 6 exit, given `survivor_source: scored` in `$PARAMS`.

## What this changes in the readiness report's checklist (facts, for the owner)

- **B14's decision "LLM on or `--no-llm`"** has no effect on any decision at HEAD.
- **A 0-6 test run needs `survivor_source: scored` and `survivors_scored: survivors_with_scores.json` in `$PARAMS`**
  for Step 6 to write a pool on miner-path Step 1 output; with the defaults it escalates at Step 6. That is an owner
  decision (a recorded, flag-selectable configuration; the default stays the baseline).
- **The boot target cannot satisfy both WATCHER and the Step 2-3 scripts with the committed files.** Under Proxmox,
  Steps 2-3 run localhost-only (if every rerun succeeds) or stop. Making the Step 2-3 scripts follow the execution set
  is the recorded open item O-6 (`CHAPTER_9_AUDIT.md:162`); whether to run the test before that is the owner's call.
- The single-call `--start-step 0 --end-step 6` form works with the run I launcher if only `:510` changes, provided
  `$PARAMS` carries no key shared between step manifests unless it is meant for all of them (B7 item 6).

## Evidence files

`docs/drafts/item7_v1/verify_step06_evidence/` (in this worktree):
- `dry_checks.md`: how D1-D5 were run and their results.
- `step5_guard_with_persistent_workers.log` sha256 `d898c107415a5d5d70a50f25b1762583f89cc51c4e52b900ba410885a6ad93b9`
- `step5_guard_manifest_defaults.log` sha256 `7927e9da15971fa343ba74cdf228ddd8b563c955f9be54742e64c6948cc65edd`
- `trse_step0_timing.txt` sha256 `19df924bc24a556d09bd651554c8b5c9eed37e382c1588f337129503af9a1eb6`
- `SHA256SUMS` for the three files above.

No test suite was run. Nothing was committed.
