# REPORT · How close is a Step 0-6 test run? (2026-12-01)

Team Alpha agent, read-only, worktree at `32335aa`. No GPU, no ssh, no network, no run, no commit. Live-tree
files were only listed (`ls`) or read as run records; the Step 1 search ledger was read with
`?mode=ro&immutable=1` (no `-wal` file exists beside it). No draw value was read or printed.

Owner question (2026-12-01 10:02 PST), verbatim: "How close are we to running a test run-step 0-6".

**Yardstick.** This report gives no verdict on TFM. A single 0-6 pass is **one frozen pass**. It is not a
measurement of the learning loop (CLAUDE.md, "The learning loop"). What it can show is whether the steps run
in order and hand over their files. Hit rate against `k/1000` needs grading on draws the sieve never saw.

## Prior record

**Searches run** (worktree `32335aa`; `/bin/grep` wherever `.json` matters):

| # | Command | Scope |
|---|---|---|
| S1 | `sed -n 1,145p`, `145,177p`, `228,248p docs/TODO_CONSOLIDATED.md` | build order §0, OPEN §3(a), §3(d) |
| S2 | `grep -n "^## \|^### L-" docs/LEADS.md` and the status lines of L-6, L-7, L-9 | LEADS |
| S3 | `/bin/grep -rn -i "survivor.volume\|survivor_volume"` | code + docs (drafts and tests excluded) |
| S4 | `/bin/grep -rlni "gpu launch policy\|delegated fleet"` over `docs/*.md docs/drafts/*.md`; `ls docs \| grep -i "polic\|DELEGATED"` | docs |
| S5 | `/bin/grep -n -i "step 4\b\|adaptive_meta\|ml_meta"`, `"red\b.*suite\|stale test"` on `docs/TODO_CONSOLIDATED.md` | to-do |
| S6 | `/bin/grep -rn "nohup\|--loop \|make_loop_workspace.py create" docs/drafts/item6_v1/*.md` | item 6 drafts |
| S7 | Subagent (Explore), read-only: `/bin/grep -rniE 'run-pipeline\|--start-step\|0→6\|1→6\|end-to-end\|full pipeline'` and `'end-step 6\|Steps? [01].?6'` over `docs/`, root and `docs/` `SESSION_CHANGELOG_*`, `TFM_SESSION_HANDOFF_*`, `TODO_CONSOLIDATED`, `LEADS`; `ls` of `docs/drafts/{e2e_v1,loop_v1,item6_v1,step2_wiring_v1,item7_v1,anchor_v1,step0_record_v1}`; `watcher_decisions.jsonl` in `~/skipsw_run_i`, `~/skipsw_run_thr3030` | docs + run trees |
| S8 | Code read: `agents/watcher_agent.py`, `agents/watcher_loop.py`, `scripts/make_loop_workspace.py`, `agent_manifests/*.json`, `run_scorer_meta_optimizer.sh`, `run_step3_full_scoring.sh`, `utils/step1_search_ledger.py`, `config_manifests/survivor_volume.cap`, `distributed_config.json`, `rig_profiles_config.json` | code |
| S9 | `ls -la` of the main tree's step outputs, `.s172_accumulator/current`, `prng_analysis.db*`; read-only query of `step1_search` and `step1_search_event`; `cat` of three `logs/e2e_session/OWNER_RULING_*` files; read of `~/skipsw_launch_i.sh` | host, read-only |

**Documents found that already decide, schedule or record this subject:**
- `docs/TODO_CONSOLIDATED.md` §0 (build order; item 6 row `:55`; item 7 row `:57`), §3(a) (Run 4, Brief I,
  soak, `use_range_miner`, L-2, red S172 suites `:149-177`), §3(d) (Step 2 row `:232`, Step 3/5 rows),
  `:375` ("first full 0→6 run with TRSE", an open to-do).
- `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md` §7 (`:755-773`, preconditions P1-P7 of a counted loop run).
- `docs/drafts/item6_v1/PROBE_OFFLINE_D_20261130.md` (WATCHER cannot run any step fleet-offline with default files).
- `docs/drafts/NOTE_STEP2_INPUT_AND_ZERO_BIDIRECTIONAL_20261122.md` (0 rows in the live generation; what Steps 2-3 do then).
- `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md`, `RESULT_E2E_GRADE_RUNH_20261123.md` (Steps 3-6 on run H by harness).
- `docs/drafts/anchor_v1/RUNBOOK_RUN_I_20261123.md` (the last fleet Step 1 launch pattern).
- `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:4-5` (agent launching adopted in principle, nothing built).
- `docs/RIG6600_RESET_CAUSE_20261122.md` (PSU fix; no load run since).
- `logs/e2e_session/OWNER_RULING_item7_q12_apply_and_gpu_20261201.txt`, `..._item7_q9_regime_20261201.txt`.

**Labels:**
- Every blocker in §3 is **ALREADY RECORDED** (each is cited), except the three below.
- **NEW:** (a) the main tree's Step 1 search ledger has no open search, so WATCHER Step 1 would stop cleanly
  at once (§3 B3). (b) Steps 2 and 3 read rig addresses from `distributed_config.json` directly, not from
  WATCHER's execution set (§3 B2). (c) The answer to the owner question is assembled here; no earlier
  document answers it.
- **CHANGES A RULING:** none.

## 1. What exists today for one 0-6 pass

**The command.** One WATCHER call, owner-started, `nohup`, never `tmux` (CLAUDE.md §1 rule 3):

```
cd <run tree>; source ~/venvs/torch/bin/activate
nohup env PYTHONPATH=. python3 agents/watcher_agent.py --run-pipeline \
  --start-step 0 --end-step 6 --params "$PARAMS" > logs/run_0_6.log 2>&1 &
```

- **Step 0 is accepted.** `--start-step` is a plain `int` with no range check (`agents/watcher_agent.py:4058-4069`;
  its help text "1-6" is stale). The loop walks `current_step` from `start_step` to `end_step`
  (`:3338`). `STEP_SCRIPTS[0]` is `trse_step0.py` (`:415`). Step 0 has its own resolve-once and
  context-identity freshness path (`:2135-2161`) and a 1-minute timeout (`:4198`).
- **Every step goes through the execution-set freeze and the preflight first** (`:2112-2117`). With the
  default files the set is the full fleet; with the rigs down the preflight blocks HARD on
  `SSH unreachable` before any step, even Step 6 (`PROBE_OFFLINE_D_20261130.md`, leg W-1). So a plain
  `--run-pipeline` cannot run **any** step on VM101 alone. Only the item 6 loop workspace declares a
  local-only set (`scripts/make_loop_workspace.py:14-18`, `:270`).

**What each step launches at HEAD** (`STEP_SCRIPTS` `:414-422`, `STEP_MANIFESTS` `:425-433`; `.sh` → `bash`,
else `python3` `:2560-2563`):

| Step | Script | Reads (manifest defaults) | Writes | Where it runs |
|---|---|---|---|---|
| 0 TRSE | `trse_step0.py` | `daily3.json` (frozen by P0.5, `:1018-1080`) | `trse_context.json` | VM101 CPU, "~5s" (`:4197`) |
| 1 sieve | `window_optimizer.py`, `use_range_miner: true`, `use_persistent_workers: false` (`window_optimizer.json` default_params; landed `6d75f71`) | `daily3.json`, `trse_context.json`, an **open Step 1 search** (`--step1-search-id` must be in the built command, `:2620-2633`) | `.s172_accumulator/<generation>` NPZ + `bidirectional_survivors_binary.npz` symlink, `bidirectional_survivors.json`, `optimal_window_config.json`, `train_history.json`, `holdout_history.json` | **Fleet** (RANGE-MINER, 25 GPUs; workers hand-started with `scripts/launch_fleet_manual.sh`, TODO §3(a) row "no worker-launch mechanism") |
| 2 scorer meta | `run_scorer_meta_optimizer.sh` (trials 100) | the NPZ, checked by `utils/step2_input_check.py` (`:80`, `:106`); train/holdout | `optimal_scorer_config.json`, `scorer_meta_results.json` | **Fleet** (`scp` to nodes `:194`, `scripts_coordinator.py` `:199-201`) |
| 3 full scoring | `run_step3_full_scoring.sh` | NPZ, `optimal_scorer_config.json`, train/holdout; `step2_apply` null (off) | `survivors_with_scores.json` | **Fleet** (`ssh`/`scp` to `REMOTE_NODES` read from `distributed_config.json`, `:140-386`) |
| 4 ML meta | `adaptive_meta_optimizer.py` (`apply: true`) | `optimal_window_config.json`, `train_history.json` | `reinforcement_engine_config.json` (`adaptive_meta_optimizer.py:996`, `:1173`), `optimization_results/meta_optimization_results.json` | VM101 CPU (`MAP_E2E_THIN_PATH_20261122.md` summary 3) |
| 5 anti-overfit | `meta_prediction_optimizer_anti_overfit.py` (`compare_models: true`, 20 trials, `diagnostics_level: full`, `step2_apply` null) | `survivors_with_scores.json`, `train_history.json` | `models/reinforcement/best_model.*` + `.meta.json` sidecar | VM101 3080 Ti (MAP summary 3); timeout 360 min (`:4198`) |
| 6 prediction | `prediction_generator.py` (`k` 20, `pool_size` 20; `seal_pool_ledger`, `seal_k` null) | `reinforcement_engine_config.json`, `models/reinforcement`, `forward_survivors.json`, `reverse_survivors.json`, `daily3.json` | `predictions/next_draw_prediction.json`; no seal unless the seal flags are set | VM101 CPU |

**State of the main tree today** (`ls -la`, `/home/michael/distributed_prng_analysis`): the `current`
generation is from 2026-11-19 19:28 and its NPZ is 4,398 bytes; the 11-22 note records **0 bidirectional rows**
in it (`NOTE_STEP2_INPUT_AND_ZERO_BIDIRECTIONAL_20261122.md` summary 2). Step 2-6 outputs there date from
March 2026 (`optimal_scorer_config.json` 03-11, `survivors_with_scores.json` 03-11, `best_model.*` 03-06,
`next_draw_prediction.json` 03-07). `reinforcement_engine_config.json` is absent. A test run belongs in a
separate run tree, as run H and run I were (`~/skipsw_run_thr3030`, `~/skipsw_run_i`).

## 2. What has run before

| Step | Last real-data run | Run / label | Outputs | Record |
|---|---|---|---|---|
| 0 | 2026-03-13 (context timestamp); refreshed once at the Step 0 landing 2026-11-28 (owner rule 4, `OWNER_RULING_step0_build_20261128.txt`; live `trse_context.json` mtime 11-28 18:59) | S138/S139 `--start-step 0 --end-step 1` | main tree `trse_context.json` | `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md:156-160`. Whether `trse_step0.py` actually ran in that launch is UNVERIFIED (S141 records a freshness skip, `SESSION_CHANGELOG_20260314_S141.md:49`) |
| 1 | 2026-11-26 ~14:54-14:59 PST | **run I**, WATCHER `--start-step 1 --end-step 1`, 12,155 bidirectional rows | `~/skipsw_run_i/` | `~/skipsw_run_i/watcher_decisions.jsonl:1` (step 1, proceed, 2026-11-26T22:59:04); `~/skipsw_run_i/logs/gate12_20261126_145405.log:253-266`. Not in the repo docs; the last run recorded there is **run H**, 2026-11-22, 12,156 rows, `~/skipsw_run_thr3030` (`MAP_E2E_THIN_PATH_20261122.md`) |
| 2 | 2026-03-11 | S137 smoke, WATCHER 1→3 | main tree `optimal_scorer_config.json` | `docs/SESSION_CHANGELOG_20260311_S137_FINAL.md:104,114`; no WATCHER Step 2 on current survivors (`TODO_CONSOLIDATED.md:232`) |
| 3 | 2026-11-24 (harness); full run H Step 3 on 2026-11-23 | walk-forward `02_target_hits` block 0; `data/e2e_runH/step3_full/` | `~/tfm_worktrees/e2e-map/data/...` | `docs/drafts/loop_v1/READY_WF_TARGET_HITS_BLOCK0_20261124.md:1,11`; `docs/drafts/e2e_v1/READY_H3_STEP3_HARNESS_20261123.md:501-530` |
| 4 | 2026-11-23 | run H, direct CLI, CPU; output read by nothing | `~/tfm_worktrees/e2e-map/data/e2e_runH/step45/step4/` | `READY_H3_STEP3_HARNESS_20261123.md:575-579` |
| 5 | 2026-11-24 (walk-forward); full run H 2026-11-23, 4 families | as Step 3 | `e2e-map/data/e2e_runH/step45/<family>/` | `READY_WF_TARGET_HITS_BLOCK0_20261124.md:11-13`; `READY_H3...:580` |
| 6 | 2026-11-24 (walk-forward vote); full pools 2026-11-23 | harness calling `PredictionGenerator` | `~/tfm_worktrees/e2e-vote/data/e2e_runH_vote_followup/` | `READY_H6_VOTE_HARNESS_20261123.md:448` |

Steps 3-6 in November ran through harnesses and direct calls, not through WATCHER. Run H's counted grade was
22 of 904 against 17.91 expected, p 0.1925, a measured null for one configuration
(`RESULT_E2E_GRADE_RUNH_20261123.md:3-6`; LEADS L-9 OPEN).

**End to end under WATCHER:**
- **0→6 in one run: never.** The only 0→6 is S123 (2026-03-07), "in two passes (Step 0→1 escalated at
  threshold gate…; resumed from Step 2)", a 100k-seed smoke on `daily3.json`
  (`docs/SESSION_CHANGELOG_20260307_S123.md:106`, `:118`).
- **1→6 in one command: S109, 2026-02-23** (`docs/SESSION_CHANGELOG_20260223_S109.md:24-26`). Step 2's first
  run was killed and re-run (`:40-56`); whether in the same invocation is UNVERIFIED. Dataset not named (UNVERIFIED).
- Since March 2026, no WATCHER run has gone past Step 1. `TODO_CONSOLIDATED.md:375` still lists "first full
  0→6 run with TRSE". All item 6 loop work (11-30, 12-01) used synthetic draws with Steps 0-5 stubbed
  (`tests/test_loop_entry_replay.py:16`; `PROBE_OFFLINE_D_20261130.md:4`).

## 3. Blockers between today and a 0-6 run

| # | Blocker | Evidence | Who clears it |
|---|---|---|---|
| B1 | Pipeline launches are the owner's own. Agent launching is adopted in principle only; nothing is built | CLAUDE.md §1 rule 3; `PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:4-5` | **Owner act** |
| B2 | Fleet up and reachable. Current power/boot state is UNVERIFIED (no ssh here). Rigs need the power button after an outage (`TFM_SESSION_HANDOFF_20261121.md:140-142`); rig-6600 had no load run since its PSU fix (`RIG6600_RESET_CAUSE_20261122.md`, "Limit"). Steps 2-3 read node addresses from `distributed_config.json`, which holds the bare-metal IPs (`.120/.154/.162`) by design (CLAUDE.md §3); under a Proxmox boot the CT addresses are `.122/.156/.164`. How runs H/I reached the rigs for Steps 2-3 is not recorded, because they never ran Steps 2-3 through the shell scripts (UNVERIFIED). Netconsole re-arm is still owed (TODO §3(a)). Rig GPU fault leads L-6, L-7 OPEN | listed | **Fleet on** (owner) + a check of which boot target matches `distributed_config.json` |
| B3 | **No open Step 1 search** in the main tree. The last two searches (`s1s-caa313…`, `s1s-735cf5…`, the two halves) completed 2026-11-20. WATCHER Step 1 would stop cleanly with `no_open_search` (`:3378-3390`; `step1_search_clean_stop_values` `:773-775`). Run I opened its own search in its run tree (`RUNBOOK_RUN_I_20261123.md:108`, `:363`) | `prng_analysis.db` tables `step1_search`, `step1_search_event` (read-only) | **Owner act**: `--step1-search-open` with range, reason and params |
| B4 | **Geometry choice.** Under the Run 4 pins every RANGE-MINER run since August published 0 bidirectional rows. With 0 rows Step 2 "would run, score every trial −1.0"; Step 3 "would make 0 jobs and exit 1"; nothing reaches Steps 4-6. Runs H and I (threshold 0.30/0.30 class, anchored) gave 12,156 and 12,155 rows | `NOTE_STEP2_INPUT_AND_ZERO_BIDIRECTIONAL_20261122.md` summary 2, 5 | **Decision** (owner): which Step 1 configuration the test uses |
| B5 | Survivor-volume gate before the Step 1 launch. Cap 50,000 per phase, owner-raised 2026-11-19. It is a standalone script, not inside WATCHER | `config_manifests/survivor_volume.cap`; `scripts/survivor_volume_gate.py`; run I ran it (`RUNBOOK_RUN_I:351`) | Owner runs it (part of the launch) |
| B6 | Run 4 / Brief I acceptance. Run 4 attempt 3 credited clean 2026-11-15; no acceptance record committed. Owner 2026-11-23: the G-PROD-SHAPE re-run is "paperwork not as a gate". **Not a blocker** for a test run | TODO §3(a) rows 1, 6 | — |
| B7 | Step 1 path: RANGE-MINER is the WATCHER default (`6d75f71`, owner 2026-11-20). The fleet is hand-started and has to be released after the coordinator binds (`~/skipsw_launch_i.sh` §4-5, `:509-520`). A 0→6 launch puts Step 0 in front of that sequence; whether the run I launcher works unchanged with `--start-step 0` is UNVERIFIED. The Phase-7 soak has not run | TODO §3(a) "Phase-7 soak", "no worker-launch mechanism" | **A fix or a decision**: run 0-1 then 2-6 as two passes (S123's form), or adapt the launcher |
| B8 | Step 2 through WATCHER: REPAIRED `4135951` (no converter, no `mv`; exits 3 on a bad input). Never run on current survivors through WATCHER. The "converter trap" warning in `~/skipsw_launch_i.sh:73-77` predates the repair | `TODO_CONSOLIDATED.md:232`; `run_scorer_meta_optimizer.sh:1-13` | **Fleet on**, then verify on the first run |
| B9 | Step 2 → Steps 3/5: `--step2-apply` default off (`full_scoring.json`, `reinforcement.json` `step2_apply: null`). Off is the baseline; Step 2 then changes nothing downstream. On is item 7's first acceptance case | TODO §0 item 4 row | **Decision** (owner): off for the first test (recommended) or on |
| B10 | Step 3 on the fleet: never run through `run_step3_full_scoring.sh` on current survivors. Validation floor `< 46` against a 91/89 contract; manifest says 26 GPUs, frozen set is 25 (not blocking) | TODO §3(d) rows | Fleet on; verify |
| B11 | Step 4: no open row. Its 11-23 output was "read by nothing". Under WATCHER its `reinforcement_engine_config.json` is Step 6's `--config`; that this hand-over works today is UNVERIFIED | `READY_H3_STEP3_HARNESS_20261123.md:575-579`; `prediction.json` default `config` | Verify on the first run |
| B12 | Step 5: four families via `compare_models`; NN refused without its scaler (`8128dcb`); old persistent-worker/vmap path refuses (`fcd2aeb`) — manifest has `enable_vmap: true`, `persistent_workers: false`; whether the refusal fires on these defaults is UNVERIFIED. Under `--step2-apply on`, any failed compare-models child fails Step 5 (`883f39d`); the softer option 2 is not built | TODO §0 rows "Step 5", "Item 4c" | Verify; owner already ruled the follow-up |
| B13 | Step 6 seal and grading. Defaults write an **unsealed** pool. A sealed real-stream pool grades `ERROR_SEAL_UNPROVEN` (not counted): K3 runs practice streams only, there is no real intake (6-P2 not built) | TODO §0 rows "Grading link", "Outcome-known log"; `scripts/stage_release.py:34-36` | Build (6-P2, item 7 live route); until then grade on back draws by the walk-forward grader |
| B14 | WATCHER decisions. The LLM is on by default (`localhost:8080`, `:379`); `--no-llm` uses heuristics. S123's 0→6 stopped at an escalation after Step 1 (`S123.md:106`). How today's `evaluate_results` treats each step's output is UNVERIFIED | listed | **Decision** (owner): LLM on or `--no-llm` for the test |
| B15 | Known red tests on these steps: root `test_prediction_generator.py` 19 pass / 12 fail (pre-existing, owner's call); red S172 suites (`d6_production_adapter` 0/9, `d0` 0/12, `d6_threshold_path` 1/17, `d4` 4/8); RXP flake | TODO §0 row "not placed"; TODO §3(a) row "Red S172 suites" | Not a launch blocker; owner's call on fix or retire |

## 4. The smallest honest test runs

**4A. Now, no fleet — Steps 3 to 6 on run H by the recorded harness route.** This is the only route with a
real-data record for Steps 3-6. It runs on VM101 alone, in a worktree, and grades on back draws the sieve never
saw. Command file: `docs/drafts/loop_v1/runH_commands/00_base.sh` (owner go, then foreground `--check-only`,
then the script starts the real run under `nohup` itself):

```
cd <worktree>; CORES=<n> W=<workers> STAGE=smoke bash docs/drafts/loop_v1/runH_commands/00_base.sh
```

- Duration: the 11-24 block-0 run took about 12:32-13:45 PST, ~73 min
  (`READY_WF_TARGET_HITS_BLOCK0_20261124.md:11`). Its pins (dataset sha256, grader sha256 `fe5ac3b`) are from
  2026-11-23/24; whether they still match at `32335aa` is UNVERIFIED and the script refuses if not.
- Shows: Steps 3, 5 and 6 run on 12,156 real survivors and their pools are graded against `k/1000` on unseen
  draws (development evidence). Does **not** show: Steps 0, 1, 2 or 4, WATCHER, the fleet, or the shell scripts.

**4B. Now, no fleet — the item 6 loop on a replay workspace.** Landed at `62b3ad7`, replay only, every cycle
labelled `DEVELOPMENT_DATA` (`agents/watcher_loop.py:281-282`). v1 allows Steps 3, 5, 6 only
(`:60`); Step 6 runs every cycle, 3 and 5 only on an approved request. Sequence
(`scripts/make_loop_workspace.py:8-45`; flags as in `tests/fixtures/loop_replay/loop_harness.py:592-598`):

```
python3 scripts/make_loop_workspace.py create --source ~/distributed_prng_analysis --workspace <WS> --execution-set-nodes localhost
python3 scripts/make_loop_workspace.py import-checkpoint --workspace <WS> --scored <file> --sidecar <file> --model <file>
python3 scripts/make_loop_workspace.py publish --workspace <WS> --history <back-draw file> --upto <N>
cd <WS>; nohup python3 agents/watcher_agent.py --loop --loop-watch-pointer <marker's pointer> --loop-runs-dir <WS>/loop_runs \
  --loop-ledger-dir <WS>/loop_ledger --loop-primary-k 20 --loop-seal-k 20 --loop-max-cycles 1 > loop.log 2>&1 &
```

- Open point: `import-checkpoint` needs a sidecar whose `data_context.training_input` names the scored file's
  sha256. Run H's Step 5 ran on 11-23, before `--record-training-input` defaulted on (owner 11-29), so a
  run H checkpoint may be refused (UNVERIFIED). A Step 3 child inside the loop would call
  `run_step3_full_scoring.sh`, which reaches for the rigs (B2); in the tests Steps 0-5 were stubs.
- Duration: UNVERIFIED (no real-data loop run recorded).
- Shows: predict, seal and grade on a replayed stream, under WATCHER. Does **not** show: Steps 0-2 or 4, the fleet,
  or a counted grade.

**4C. Full 0-6 with the fleet** (smallest form: one Step 1 trial on a run-I-size slice, `--step2-apply` off).
In a fresh run tree, not the main tree, following `~/skipsw_launch_i.sh` and `RUNBOOK_RUN_I_20261123.md`:

1. Owner powers the rigs and confirms boot target, CT reachability and netconsole (B2).
2. `python3 -u scripts/survivor_volume_gate.py --params @<volume params>` (B5).
3. `PYTHONPATH=. python3 agents/watcher_agent.py --step1-search-open --search-range-start <s> --search-range-end <e> --search-reason "<why>" --params "$PARAMS"` (B3).
4. Pass 1, Steps 0-1, with the run I launch sequence (fleet parked, WATCHER up, release):
   `nohup env PYTHONPATH=. python3 agents/watcher_agent.py --run-pipeline --start-step 0 --end-step 1 --params "$PARAMS" > logs/p1.log 2>&1 &`
5. Pass 2, Steps 2-6, fleet still up for Steps 2-3:
   `nohup env PYTHONPATH=. python3 agents/watcher_agent.py --run-pipeline --start-step 2 --end-step 6 --params "$PARAMS2" > logs/p2.log 2>&1 &`

- Duration, by step: Step 0 ~5 s (`:4197`); Step 1 ~10 min on run I's slice (`RUNBOOK_RUN_I_20261123.md:31`,
  `:547`); Step 5 ~36 min for four families on run H (directory mtimes 11:21-11:57, from the subagent, so
  approximate); Steps 2, 3, 4, 6 through WATCHER on the fleet: UNVERIFIED.
- Shows: the steps run in order under WATCHER on real data and hand their files over. Does **not** show: hit
  rate. The pool is unsealed by default, and a sealed one grades `ERROR_SEAL_UNPROVEN` (B13). It can be graded
  afterwards on back draws by the walk-forward grader.

**This is one frozen pass.** One window, searched once, trained once. It is not a measurement of the learning
loop (CLAUDE.md, "The learning loop"; `TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md`).

## 5. Checklist to the full 0-6 test run

1. **Owner:** choose the Step 1 configuration that yields rows (B4), `--step2-apply` off or on (B9), and LLM on
   or `--no-llm` (B14).
2. **Alpha (read-only, VM101):** write the run-tree runbook: a copy of the run I launcher for pass 1 with
   `--start-step 0`; pass 2 command; the B2 address check; pins re-read at launch. Dry checks only.
3. **Owner:** power the rigs; confirm boot target matches the addresses Steps 2-3 will use; re-arm netconsole (B2).
4. **Owner:** run the survivor-volume gate and open the Step 1 search in the run tree (B5, B3).
5. **Owner:** start pass 1 (Steps 0-1) under `nohup`; check survivors > 0 and the generation is credited.
6. **Owner:** start pass 2 (Steps 2-6) under `nohup`.
7. **Alpha:** read the run records: each step's exit, file hand-overs (B8, B10-B12), the pool written; report
   facts only.
8. **Alpha, then owner go:** grade the pool on back draws with the landed grader (B13). Counted live grading
   waits for item 7's live route.

## Not searched

- Session handoffs after 2026-11-21 (they are project documents, not in the repository) and the 11-21 addendum
  in full; `CLAUDE_CODE_REPORT_*` beyond the names; changelogs S1-S99 beyond the subagent's grep.
- The main tree's `logs/e2e_session/` beyond the three ruling files named; `~/stage4_run_*` records.
- The rigs, the Proxmox hosts and their current power/boot state (no ssh allowed); the ser8 archives; the
  private repository; project files outside the repository.
- No test suite was run.
