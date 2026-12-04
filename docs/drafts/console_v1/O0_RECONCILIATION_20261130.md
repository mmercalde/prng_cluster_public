# Observation Console — Phase O0 source reconciliation

Team Alpha task agent, 2026-11-30. Read only. No code, no design build, no test suites.
Worktree commit `d1dfa3f`. Paths are relative to the repository root unless they start with `~` or `/`.
`MAIN:` means the main tree `/home/michael/distributed_prng_analysis`, which was read but not written.

Subject: Beta's proposal `~/tfm_inbox/from_beta/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_PROPOSAL_v1_0.md`
(sha256 starts `e0112e52b3725c26`, which matches the ruling file). Owner ruling:
`MAIN:logs/e2e_session/OWNER_RULING_observation_console_20261130.txt` (2026-11-30 07:22). The console is a
required, separate research track. SER8 is the host. It must not delay the build order.

Yardstick: TFM is judged only by whether its pools hit more often than `k/1000` on draws the sieve never saw.
A console shows evidence. It decides nothing.

---

## Prior record

### Searches run

Pattern P = `dashboard|visualiz|telemetry|observer|TensorBoard|tensorboard|replay|flight recorder|observation console`.
All greps are `/bin/grep -iE` (the shell `grep` skips `.json`).

1. `grep -ciE P` on each of `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`,
   `docs/TODO_DISPLAY_AND_VISUALIZATION.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `CLAUDE.md`, `AGENTS.md`, then
   `grep -niE P` on each to read the hits.
2. `grep -rliE P docs/CHAPTER_* docs/PROPOSAL_* docs/TB_RULING_* docs/*_AUDIT.md docs/exchange/` (62 files hit,
   ranked by count). Read the hits in the top files: CHAPTER_14 and its audit, CHAPTER_11 and its audit,
   CHAPTER_13_LIVE_FEEDBACK_LOOP(_v1_1), CHAPTER_9, PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3,
   PROPOSAL_Step7_PostPipeline_Export_v1_1, PROPOSAL_Unified_Agent_Context_Framework_v3_2_6,
   PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1, PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.
3. `grep -liE 'dashboard|visualiz|telemetry|observer|observation|monitor|tensorboard|replay|display'
   MAIN:logs/e2e_session/*` (169 files; 5 hits, all read).
4. `ls ~/dashboard_work`; read `CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md` and
   `DESIGN_DASHBOARD_MINER_v1.md` (sections 0-2.5, 6, 7).
5. `grep -rliE 'ser8'` over docs (152 files); read `docs/MCP_TOOLS_REGISTER_20261119.md` and
   `docs/drafts/ser8_mcp_cluster_status/cluster_status.py`.
6. `grep -rniE 'rocm-smi'` over LEADS, BACKLOG and `docs/REGISTER_GPU_FAULT_PRIOR_WORK.md`;
   read `scripts/rig_gpu_recorder.py:1-70, 165-182`.
7. Code: three read-only Explore agents covered the dashboard files, the progress files and the artifact writers
   (sections 2 and 4). I spot-checked their key lines myself (listed where used).
8. `ls` and dates (no contents) of live artifacts in MAIN: `predictions/`, `diagnostics_outputs/`, `optuna_studies/`,
   `models/reinforcement/`, `telemetry/`, `watcher_requests/`, `/tmp/cluster_progress.json`.

### Documents that already decide or record the subject

| # | Record | What it says |
|---|---|---|
| R1 | `docs/TODO_DISPLAY_AND_VISUALIZATION.md:5` | Terminal display and post-run plots. Status PENDING since 2025-12-06 (`docs/PROJECT_FILE_CATALOG.md:530`). |
| R2 | `docs/TODO_CONSOLIDATED.md:164-165` (also `:88-89`) | Chapter 14 Phase 4 dashboard charts (4.1-4.8) OPEN; Phase 5 TensorBoard OPEN, optional. |
| R3 | `docs/drafts/ch14_v1/PLAN_CH14_DIAGNOSTICS.md:137-142, :230-231, :303` | Alpha plan, 2026-11-25 brief `MAIN:logs/e2e_session/TASK_CH14_DIAG.txt:2`. A read-only `/training` web page (CD-21, about 5 h, wave 3) "is worth building, but only after wave 1". TensorBoard (CD-22) "not worth building now". Q7 to the owner. I found no owner answer to Q7 (UNVERIFIED that none exists). |
| R4 | `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md` §10.1 | TensorBoard is human-only by design. `docs/CHAPTER_14_AUDIT.md:288-290`: deferred, not prohibited; no `/training` route; no `SummaryWriter`. |
| R5 | `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP_v1_1.md:1054-1071` (same text `CHAPTER_13_LIVE_FEEDBACK_LOOP.md:1427`) | Extension #4 "Convergence Dashboards": deferred. "No control authority. No parameter mutation. Observability only." "Autonomy does not require dashboards. Dashboards support trust, audit, and debugging." Extension #1 (`:999`) is offline replay of history through Step 6, also deferred. |
| R6 | `docs/CHAPTER_11_FEATURE_IMPORTANCE_VISUALIZATION.md`, `docs/CHAPTER_11_AUDIT.md` | Feature charts and `/features` tab. Audit records that the visualizer is not called by the pipeline. |
| R7 | `~/dashboard_work/CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md`, `~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md` (2026-08-10, not in repo) | Prior dashboard research outside the public repo. Phase A done. Phase B (`/miner` + `/api/miner`, ledger opened `mode=ro`, UNOBSERVED never 0) "NOT started" (`:649`). Finding F-A: the WATCHER log is block-buffered and was "byte-frozen ... 31+ minutes" during a run (`:20-24`). Finding F-B: the dashboard's live path shows zeros under a miner run (`:124-171`). Indexed at `docs/TODO_CONSOLIDATED.md:321`. |
| R8 | `docs/TODO_CONSOLIDATED.md:233`; `docs/TODO_MASTER_S163KARG.md:49-51` | "Web dashboard auto-start with WATCHER", waits on OWNER. |
| R9 | `docs/TODO_CONSOLIDATED.md:269` | Threshold heatmap (Display 2.1, 2.2) OPEN. |
| R10 | `docs/PROPOSAL_Step7_PostPipeline_Export_v1_1.md:15, :231-233` | Export of chart data and `charts/*.png` from `web_dashboard.py` functions. |
| R11 | `docs/PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md:247, :271, :281` | Selfplay writes learning telemetry; "Telemetry may inform diagnostics, not sole input to promotion". |
| R12 | `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:54` | Class A1 "Read-only telemetry on VM101 and the CT100 workers — no state change". Adopted in principle only (CLAUDE.md §6 note). |
| R13 | `docs/MCP_TOOLS_REGISTER_20261119.md` | SER8 already runs MCP server `cluster-status` (`~/mcp/cluster_status.py`) in the Claude desktop app. Three of its six actions change state (`pve_start`, `pve_stop`, `reboot_rig`). Built-in rule: "no `rocm-smi` or any other GPU monitoring read". Owner aim: no "rats nest of mcp controls that no one knows about". |
| R14 | `docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:399-401` (from `docs/SESSION_CHANGELOG_20260120.md:34-37`); `docs/LEADS.md:445-447`; `scripts/rig_gpu_recorder.py:172-177` | GPU polling is a recorded fault factor. Jan 2026: `watch -n 0.5 rocm-smi` blamed for SMU exhaustion; rule recorded "rocm-smi 10+ s apart". Nov 2026: a 1 Hz metrics read coincided with an SMU 0xFFFFFFFF on rrig6600b; the recorder gained a passive mode with no SMU-backed reads. |
| R15 | `scripts/rig_gpu_recorder.py:1-35` | A 1 Hz fleet recorder already exists on VM101: sysfs only, `logs/rig_gpu_recorder/*.jsonl`, OBSERVED/UNOBSERVED, missing fields are null and named, never 0. |
| R16 | `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:1290-1292, :1344-1356` | Dashboard binds `0.0.0.0:5002`; PWC drives it through `ProgressWriter`. |
| R17 | Memory `watcher-kpi-hit-rate-top20`; `docs/WATCHER_KPI_CALIBRATION_FINDINGS_S176.md` | Two hit-rate quantities: backtest Top-20 recall vs live per-draw `exact_hits/pool_size` (`chapter_13_diagnostics.py:531`). |
| R18 | `docs/TODO_CONSOLIDATED.md` §0 (lines 30-53) | Build order. Grading link landed `d1dfa3f`; until the outcome-known log writer exists, "every live sealed grade is `ERROR_SEAL_UNPROVEN` (not counted)". Item 6 NEXT; item 7 NOT BUILT; practice streams NOT STARTED. |
| R19 | `docs/PROPOSAL_ZMQ_SQLITE_COORDINATOR_S158D_v1_0.md` | Cited by Beta. Legacy job coordinator; not an observation channel. |
| R20 | `AGENTS.md:105` | Tools, monitoring scripts and the dashboard are after-commit review class, not before-commit. |

### Labels for each part of Beta's proposal

| Beta item | Label | Why |
|---|---|---|
| Separate research track, required | ALREADY RECORDED | Owner ruling 2026-11-30 07:22. Needs its tracked TODO line at the next landing (ruling file, line 4; CLAUDE.md rule 8). |
| Terminal progress display | ALREADY RECORDED | R1, R9. |
| Reuse the Flask dashboard | ALREADY RECORDED | R7 (Phase A design), R10, R16. |
| Quadrant 2 neural diagnostics | ALREADY RECORDED | R2, R3 (CD-21 `/training` page covers loss, importance, layer/gradient health, health history). Beta's Q2 is the same page. |
| TensorBoard | ALREADY RECORDED | R3, R4. Alpha plan says not now. |
| Convergence / learning curves, read-only | ALREADY RECORDED | R5 Extension #4, deferred. Beta's "no control authority" rule matches R5 word for word in intent. |
| Replay mode (visual) | NEW | R5 Extension #1 is computational replay through Step 6, a different thing. Beta itself separates the two (proposal §10). Visual replay of recorded events is not recorded anywhere I searched. |
| Fleet strip | ALREADY RECORDED in parts | R12 (class A1), R15 (recorder), R7 (ledger view). |
| Fleet strip cadence "GPU utilization every 2-5 s, temperature every 5 s" (Beta §9) | CHANGES A RULING (needs the owner) | Conflicts with the recorded rule "rocm-smi 10+ s apart" (R14) and with SER8's own `cluster-status` rule "no GPU monitoring read" (R13). Beta labelled its cadence "design candidates", so the fix is cheap: the strip reads R15's existing JSONL, adds no new GPU read. |
| SER8 as host | ALREADY RECORDED (ruling 2026-11-30, item 2) | — |
| Off-host console, independent store | NEW | Not found in any searched record. |
| Four-quadrant layout | NEW | — |
| 1,000-cell candidate landscape | NEW | Must follow the draw-value rule (section 7). |
| Observation envelope with dataset class synthetic/historical/live | NEW | No writer today carries such a field (section 2). |
| Missing never shown as zero | ALREADY RECORDED as a project rule | R7 (`obs_status`, "UNOBSERVED, never 0"), R15. |
| SSE / ZMQ PUB-SUB transport | NEW | R19 is a job coordinator, not telemetry. Beta says not to revive it; agreed. |
| Observer acceptance and overhead tests | NEW | — |
| Change to any owner ruling | NONE, except the cadence row above | — |

### What was not searched

- SER8 itself (not reachable from VM101 under this brief): its `~/mcp/`, disks, Python, browsers, any archives,
  and whatever else runs there (e.g. local LLM). Everything SER8-side in this note is UNVERIFIED (section 8).
- The private repository beyond this clone; project files that are not in the repository; the host's systemd and cron.
- The rigs (no ssh by brief).
- `~/dashboard_work` beyond the two dashboard files (the rest is the Gate-12 brief corpus).
- `docs/exchange/` was covered by grep only; I read no full Beta exchange file for this subject.
- I did not read every hit in the 62-file list. Lower-count hits (mostly CHAPTER_13_IMPLEMENTATION_PROGRESS and
  TB_RULING files with 1-4 hits) were not opened. A keyword count is not a finding; none of them is cited above.

---

## 1. The owner's question first: "how is the code performing after autonomy?"

To answer it, the console must show five things. Here is what exists today.

| Needed | Exists today? | Evidence | What produces it |
|---|---|---|---|
| Pool hit rate vs `k/1000` over time, on unseen draws | **Mechanism yes, data no.** Grade lines carry `membership_hit`, `baseline_p`, `in_hit_rate` (`pool_contract.py:741-757`). Diagnostics expose hits vs expected hits for the primary arm (`chapter_13_diagnostics.py:275-310`). But the default pool source is `legacy` (`chapter_13_diagnostics.py:65-69`), sealing needs `--seal-pool-ledger` (`prediction_generator.py:1589`), and `predictions/outcome_known.jsonl` has no production writer (only `pool_contract.py:497` builds the line), so every live sealed grade is `ERROR_SEAL_UNPROVEN` (R18). MAIN has no `sealed_pools.jsonl` or `pool_grades.jsonl` today (`ls`, this session). | Outcome-known log writer (plan written, unsent, R18) → first counted live grades. Item 6 runs it in the loop. |
| Counted vs uncounted grades | **Yes.** `state` (12 values) and `in_hit_rate` per line. "Counted" = primary arm, decided at read time, not stored on the line. Live vs replay is not written on the line; only `frozen_check = "not_applied:replay"` hints at it. | `pool_contract.py:741-757`; `chapter_13_diagnostics.py:275-310` | Already landed `d1dfa3f`. |
| Which model and settings made each pool | **Partly.** Each sealed pool has `config_id` (sha256 of settings), `settings.sidecar_sha256`, `model_type`, `source_commit`, `source_tree_dirty`, `w2_input` (`pool_contract.py:269-296`; `prediction_generator.py:1284-1328`). No hash of the weights file. The sidecar's own record of weights is the W3 `checkpoint_sha256` (`training_diagnostics.py:232-238`), only when W3 binding is on. | Landed. Joining pool → sidecar → W3 identity is a console join, not new code. |
| What WATCHER applied, and when | **Partly.** Durable: `watcher_decisions.jsonl` (`agents/watcher_agent.py:1208`; `agents/watcher_dispatch.py:807`), approval archives (`agents/watcher_agent.py:3950`), `acceptance_decisions.jsonl` (`chapter_13_acceptance.py:628, :883`), `learned_policy_active.json` (`:848`). **Not durable:** applied LLM parameter values go only to the console logger (`agents/watcher_agent.py:2975-2996`; `logging.basicConfig` at `:335`, no FileHandler found by grep). `.parameter_change_history.json` (`chapter_13_acceptance.py:173`) has no production caller (agent grep; UNVERIFIED by me). | Item 6 (WATCHER runs the loop). The gap "applied values are not written" is not on the build order as far as I found. |
| Regime-change signals | **Yes, with one weakness.** Flags `REGIME_SHIFT_POSSIBLE`, `HIGH_WINDOW_DECAY`, `HIGH_SURVIVOR_CHURN` in `post_draw_diagnostics.json` (`chapter_13_diagnostics.py:1109`); trigger `REGIME_SHIFT` (`chapter_13_triggers.py:298, :315`); root cause `regime_shift` (`chapter_13_orchestrator.py:850`, archived `:964`). Weakness: decay and churn compare against `.previous_diagnostics.json`, written in place with no lock (`chapter_13_diagnostics.py:1114`; TODO `docs/TODO_CONSOLIDATED.md:43`). Sealed cycles fire no triggers without a counted grade (`chapter_13_orchestrator.py:410-420`). | Already recorded TODO row 43 (atomic write under lock). |
| Walk-forward results (item 7 gate) | **Development only.** Per-origin `hits`, `expected_hits`, `p_one_sided`, `lift_point`, all labelled DEVELOPMENT (`scripts/diagnostics/e2e_walk_forward.py:1315-1335, :1522`). | Item 7 (standing gate) — NOT BUILT. |

**Measured fact, no verdict:** the newest live Step 6 output in MAIN is dated 2026-03-07
(`predictions/history/`, 19 files; `predictions/next_draw_prediction.json`). The newest Step 5 sidecar is 2026-03-06.
Selfplay telemetry is 2026-02-23. Chapter 13 approval files are 2026-02-11. So there is no autonomous-run record from
the last eight months for a console to show. A console built today would show an honest empty state for "after
autonomy". The first real data arrives with the outcome-known writer and item 6.

---

## 2. Inventory of artifacts a read-only console could show

"Atomic" = temp file + rename. "Append+fsync" = append-only under lock with fsync (crash-safe, not rename).
"In place" = `open(..., 'w')` directly; a reader can see a half-written file.

### Dataset class
No writer has a synthetic / historical / live field. Nearest proxies: `draw_source` in Ch13 diagnostics
(`external` / `dataset_pointer`; `synthetic` from `synthetic_draw_injector.py:253`), `dataset_sha256` and
`dataset_version_id` on pools, `DEVELOPMENT` vs `COUNTED` on the walk-forward grader. Practice streams are not
started (`docs/TODO_CONSOLIDATED.md:49`). So Beta's envelope field must be derived by the observer, with "unknown"
as a legal value.

### Run ids do not line up
Four schemes: `step5_<local ts>` (sidecar `agent_metadata.run_id`), `s5-<UTC>-<hex8>` (W3 / Ch14,
`training_diagnostics.py:139`), `S88_<utc>` (compare-models, `meta_prediction_optimizer_anti_overfit.py:225`),
`selfplay_%Y%m%d_%H%M%S` (`selfplay_orchestrator.py:555`). Ch13 uses `cycle_id` and `run_id`. They only join when
W3 binding is on. The observer must join by sha256 (sidecar, record, pool), not by run id.

### Quadrant 1 — candidate pools (production: aggregate only; see section 7)

| Artifact | Writer | Format | Identity | When | Write |
|---|---|---|---|---|---|
| `predictions/sealed_pools.jsonl` | `pool_contract.py:396-399` via `prediction_generator.py:1589` | JSONL `tfm.e2e.pool.v1` | `arm_id`, `config_id`, `dataset_sha256`, `target{date,session,combined_index}`, `pool_sha256`, `record_sha256`, `settings.sidecar_sha256`, `model_type`, `source_commit`, `generated_at_utc` | Step 6 with `--seal-pool-ledger` | append+fsync, fcntl lock |
| `predictions/sealed_pools.receipts.jsonl` | `pool_contract.py:409` → `:306` | JSONL | `ledger_line`, `line_sha256`, `record_sha256`, `durable_utc` | after ledger fsync | append+fsync |
| `predictions/next_draw_prediction.json`, `predictions/history/predictions_<ts>.json` | `prediction_generator.py:1063, :1068` (checked) | JSON | `metadata.{model_type, timestamp, pool_size, k, ...}`, `agent_metadata.parent_run_id`; no checkpoint hash | Step 6 | **in place** |
| `survivors_with_scores.json` + `.step2_binding` | `run_step3_full_scoring.sh:497, :510` | JSON | sidecar: `config_sha256`, `aggregate_sha256` | Step 3 aggregate | in place |

### Quadrant 2 — neural learning and model diagnostics

| Artifact | Writer | Format | Identity | When | Write |
|---|---|---|---|---|---|
| `models/reinforcement/best_model.meta.json` | `meta_prediction_optimizer_anti_overfit.py:1434` (checked), also `:3165`, `:3247` | JSON `schema_version` 3.4.0 | `model_type`, `checkpoint_path`, `data_context.fingerprint_hash`, `agent_metadata.run_id`, `parent_run_id`, `optuna.study_name`, optional `step5_identity` | end of Step 5 | **in place** |
| `best_model.{pth,json,txt,cbm}` | `:1351`, `:1372-1380`; NN `os.rename` `:2777` after `os.remove` `:2776` | native | none inside except NN hyperparameters (`train_single_trial.py:800-817`) | Step 5 | rename with a gap / in place |
| W3 `diagnostics_outputs/<run>/<model>/identity.json` | `training_diagnostics.py:245, :277` | JSON `w3/1` | `run_id`, `model_id`, `checkpoint_sha256`, `report_sha256`, `published_at` | Step 5 final | **atomic** (`:196-205`) |
| `diagnostics_outputs/{model}_diagnostics.json`, `training_diagnostics.json` | `training_diagnostics.py:679, :700, :704`; copy `train_single_trial.py:107` | JSON 1.1.0 | `model_type`, `generated_at`, `status`; at level full: `diagnostics_run_id`, `binding_model_id` | after training | in place |
| per-epoch curve | in memory; only last 10 rounds saved as `round_data_sample` (`training_diagnostics.py:516-517`) | inside the above | — | — | — |
| `diagnostics_outputs/training_health_log.jsonl` | `training_health_check.py:1124-1125` | JSONL | `report_run_id`, `model_type`, `logged_at`, `health_check_version` | each check (off by default) | append, no fsync |
| `diagnostics_outputs/why_report_flags.jsonl` + `why_report_{attachments,attempts,notified}.jsonl` | `training_health_check.py:1506`; `why_report_flags.py:97` | JSONL | `flag_id`, `model_type`, W3 fields when bound, `report_sha256` | N consecutive critical | append |
| `data/why_reports/<flag>/<UTC>/...` | `why_report_runner.py:94, :584, :586, :711`; `attribution_cycle.py:654-680` | JSON/log/NPZ | keys not read (UNVERIFIED) | per flag | in place |
| `diagnostics_outputs/compare_models_summary_<run>.json` | `meta_prediction_optimizer_anti_overfit.py:394, :401` | JSON 1.0.0 | `run_id` `S88_<utc>` | `--compare-models` | in place |
| Optuna `optuna_studies/step5_<model>_<feat10>_<data10>.db`, `window_opt_<epoch>.db`, `scorer_optimizer.db` | `meta_prediction_optimizer_anti_overfit.py:1883-1915`; `window_optimizer_bayesian.py:703-704`; `run_scorer_meta_optimizer.py:110-111` | SQLite (or journal) | study name encodes model, feature hash, data fingerprint | Step 1, 2.5, 5 | Optuna-managed, live DB |
| `feature_importance_step4.json` | `meta_prediction_optimizer.py:586` | JSON | `model_version`, `timestamp` | Step 4 | in place |
| `feature_importance_step5.json`, drift history | no production writer found (`feature_importance.py:80`, `feature_drift_tracker.py:67` uncalled) | JSON | — | — | — |

No TensorBoard files exist (no `SummaryWriter` in tracked code; R4).

### Quadrant 3 — selfplay laboratory

| Artifact | Writer | Format | Identity | When | Write |
|---|---|---|---|---|---|
| `learned_policy_candidate.json`, `policy_history/<policy_id>.json` | `selfplay_orchestrator.py:1653-1655, :1670-1672` | JSON | `policy_id`, `episode_id`, `parent_policy_id`, `fingerprint`, `status`, optional `run_storage_id`, `nn_arm` | per candidate | **atomic** |
| episode record (`--episode-record`) | `selfplay_orchestrator.py:1529-1538` | JSON | `run_id`, `run_storage_id`, `run_finished`, `config`, `episodes[]` | each episode | **atomic** |
| `telemetry/learning_health.jsonl` | `modules/learning_telemetry.py:662` | JSONL 1.1.1 | `type`, `run_id`, `host`, `pid`, `data{model_type, fitness, policy_id}` | each episode / emission / promotion | append |
| `telemetry/learning_health_latest.json` | `modules/learning_telemetry.py:759-763` | JSON | snapshot | after each append | **atomic** |
| `learned_policy_active.json` | `chapter_13_acceptance.py:848` | JSON | `policy_id`, `promoted_at`, `promoted_by`, `episode_id` | promotion | in place |

### Quadrant 4 — learning evaluation

| Artifact | Writer | Format | Identity | When | Write |
|---|---|---|---|---|---|
| `predictions/pool_grades.jsonl` | `pool_contract.py:1248/1256` → `:306` | JSONL `tfm.e2e.pool_grade.v1` | `state`, `in_hit_rate`, `record_sha256`, `arm_id`, `target`, `membership_hit`, `k_distinct`, `baseline_p`, `seal_durable_utc`, `outcome_known_utc`, `grade_key`, `graded_at_utc` | each sealed Ch13 cycle | append+fsync, lock |
| `predictions/outcome_known.jsonl` | **no production writer** (`pool_contract.py:497` builds the line only) | JSONL | `date`, `session`, `known_utc` | — | — |
| `post_draw_diagnostics.json` | `chapter_13_diagnostics.py:1109` (checked) | JSON 1.0.0 | `run_id`, `draw_id`, `draw_source`, `data_fingerprint`, `sealed_grading{primary_arm, summary_current, counted_due, miss_streak}` | each Ch13 cycle | **in place** |
| `.previous_diagnostics.json` | `chapter_13_diagnostics.py:1114` (checked) | JSON | as above | right after | **in place, no lock** (TODO `:43`) |
| `diagnostics_history/<ts>_diagnostics.json` | `chapter_13_diagnostics.py:1128` (`shutil.copy`) | JSON | as above | each cycle | copy |
| `chapter13_cycle_history.jsonl` | `chapter_13_orchestrator.py:529` | JSONL | `cycle_id`, `started_at`, `outcome`, flags, triggers; **no pool, model or arm id** | each cycle end | append |
| `acceptance_decisions.jsonl` | `chapter_13_acceptance.py:628, :883` | JSONL | `proposal_id` / `candidate_id`, `result`, `reason`, `timestamp` | each validation | append |
| `retrain_history.json`, `.chapter13_cooldown_state.json` | `chapter_13_triggers.py:191, :129` | JSON | `triggers[]`, `last_updated` | triggers | in place |
| walk-forward `run_record.json`, `origin_N/origin_summary.json`, `origin_N/per_draw_hits.jsonl`, `table.json` | `scripts/diagnostics/e2e_walk_forward.py:1315-1335, :1522`, helper `:153-156` | JSON/JSONL | label `DEVELOPMENT`, dataset sha256, `arm_id`, `role`, `n_graded`, `hits`, `expected_hits`, `p_one_sided`, `lift_point` | per origin | **atomic** |
| grader `per_draw.jsonl`, `summary.json`, `SHA256SUMS` | `scripts/diagnostics/e2e_grader.py:1098-1156` | JSON | `mode` COUNTED/DEVELOPMENT, input sha256s | per grader run | fresh dir (`exist_ok=False`, `:1089`), files in place |
| walk-forward `selftest_summary.json` | `scripts/diagnostics/e2e_walk_forward_selftest.py:1079` | JSON | `label` DEVELOPMENT, pins, `gates[]`, `passed`, `total` | end of selftest | in place |

### Fleet strip

| Artifact | Writer | Format | Identity | When | Write |
|---|---|---|---|---|---|
| `logs/rig_gpu_recorder/rig_gpu_<ts>.jsonl` | `scripts/rig_gpu_recorder.py:216` (header `:1-35`) | JSONL | `host`, own `hostname`, host_ts, recv time, status OBSERVED/UNOBSERVED, `missing[]` | 1 Hz while the recorder runs | append, flushed per line |
| `/tmp/cluster_progress.json` | **two writers, two schemas.** `progress_display.py:719-737` (`ProgressWriter`, in place, errors swallowed; keys incl. `nodes`, `updated_at`, `trial_stats`) and `agents/watcher_agent.py:3178-3197` (atomic rename; 7 keys, no `nodes`) | JSON | no run id; only `step_name` / `trial_num` | per chunk (PWC/ZMQ) or per matched log line (WATCHER) | mixed |
| `/tmp/prng_active_worker_gpu{N}.json`, `/tmp/prng_gpu_bus_map_gpu{N}.json` | `persistent/active_job_state.py:36, :121` | JSON `s173_active_worker.v1` | `host`, `pid`, `worker_id`, `gpu_id`, `job_id` | per chunk | atomic; **not wired** into `pwc_worker_service.py` (grep), live use UNVERIFIED |
| miner ledger `<staging>/miner_ledger.db` | `miner/range_miner_coordinator.py:1197-1213` | SQLite WAL | `run_id`, `stripe_id`, `state`, `worker_id` | continuous | DB |
| `daemon_state.json` | `agents/watcher_agent.py:3595` | JSON | `pid`, `state`, `last_event_at`, `cycles_completed` | each daemon poll | atomic |

The miner never writes `/tmp/cluster_progress.json` (grep of `miner/`), so the current dashboard cannot see a
miner run (R7 F-B). `/tmp/cluster_progress.json` does not exist on VM101 now (`ls`).

### Event stream

| Artifact | Writer | Format | Identity | Write |
|---|---|---|---|---|
| `watcher_decisions.jsonl` | `agents/watcher_agent.py:1208`; `agents/watcher_dispatch.py:807` | JSONL | `step`, `run_number`, `action`, `confidence`, `timestamp`; dispatch rows `run_id`, `dispatch_type`, `status` | append |
| `watcher_history.json` | `agents/history/analysis_history.py:363` | JSON | `runs[]` | in place |
| `watcher_training_incidents.jsonl` | `agents/watcher_agent.py:1771` | JSONL | `type`, `model_type`, `severity`, `timestamp` | append |
| `watcher_requests/archive/*` | `agents/watcher_agent.py:3950`; `agents/watcher_dispatch.py:785` | JSON | request + `status`, `approved_at`, `approved_by` | write then unlink / move |
| `pending_approval.json` | `chapter_13_triggers.py:442` (+ `:532/:543/:567`); rewritten `agents/watcher_agent.py:3835/3895/3916` | JSON | `request_id`, `created_at`, `status` | in place |
| `llm_proposals/<ts>_proposal.json` | `chapter_13_llm_advisor.py:458` | JSON | `draw_id`, `fingerprint`, `archived_at` | in place |
| WATCHER log | console only (`agents/watcher_agent.py:335`) | text | — | block-buffered, frozen 31 min in a run (R7 F-A) |

A root-level `watcher_agent.py` (1,863 lines) also exists with its own progress writer (`watcher_agent.py:1468-1487`).
Which one runs is not checked here (UNVERIFIED); the skill names `agents/watcher_agent.py`.

### Atomicity summary
There is no shared atomic-write helper; at least 12 modules each have their own (agent grep). Not atomic and
likely to be polled: `best_model.meta.json`, every `*_diagnostics.json`, `next_draw_prediction.json`,
`post_draw_diagnostics.json`, `.previous_diagnostics.json`, `survivors_with_scores.json`, the `ProgressWriter`
copy of `/tmp/cluster_progress.json`. A reader that hits a JSON error must say "unreadable now", retry later,
and never show zero.

---

## 3. Existing dashboard code

Line counts: `web_dashboard.py` 2,259; `progress_display.py` 738 (an older 621-line copy sits at
`agents/progress_display.py`); `progress_monitor.py` 336; `feature_visualizer.py` 1,422.

### `web_dashboard.py`

| Route | Line | Class |
|---|---|---|
| `/`, `/workers`, `/stats` | `:1943`, `:1951`, `:1958` | read-only |
| `/plots`, `/plot/<plot_type>` | `:1965`, `:2111` | read-only **with caveats**: `study` name from the query string goes unchecked into `os.path.join` (`:1503`, `:1820`); `optuna.load_study` on `sqlite:///` of the live `optuna_studies/` (`:1447-1893`) may create or touch the DB (UNVERIFIED for Optuna's behaviour; see memory note on sqlite `mode=ro` sidecars) |
| `/features` | `:2033` | read-only (reads cwd-relative files) |
| `/settings` | `:2090` | page is read-only; its buttons POST to admin routes (`:1252-1306`) |
| `/api/progress`, `/health`, `/api/export-history` | `:2097`, `:2105`, `:2209` | read-only |
| `/api/settings` POST | `:2163` (write `:2182` → `:86`) | **exclude** |
| `/api/settings/reset` | `:2188` | **exclude** |
| `/api/clear-progress` | `:2198` (`os.remove` `:2203`) | **exclude** |
| `/shutdown` | `:2225` (`os._exit(0)` `:2228-2233`) | **exclude** |

Other facts:
- Binds `0.0.0.0:5002`, no auth (`:2259`). `__main__` runs `fuser -k 5002/tcp` (`:2238-2239`).
- Full-page reload every 2 s, hard-coded (`:601`); the saved `refresh_interval` is never applied.
- Import side effect: creates `/tmp/prng_plots` (`:125-129`).
- GPU panel is dead: `get_cluster_gpu_stats` is imported (`:32`) then stubbed to `{}` (`:59-60`).
- Values go into HTML through f-strings (`:2137-2152`), so query strings can inject markup.
- Reads `nodes`, `total_seeds`, `seeds_completed` (`:1366-1368`), which the WATCHER writer never emits (R7 F-B).

**Reusable read-only:** the Plotly chart functions (Optuna history, importance, param plots) when fed a **copied**
study DB; the progress reader `read_progress` (`:1337-1355`, already tolerates bad JSON). **Not reusable as is:**
the app object (admin routes, port kill, `0.0.0.0`, 2 s reload).

### `progress_display.py`
Rich terminal classes `SimpleProgress` (`:80`), `ClusterProgress` (`:138`), `PipelineProgress` (`:308`),
`WatcherProgress` (`:397`) only print. `ProgressWriter` (`:625`) writes `/tmp/cluster_progress.json` in place
(`:719-737`). A console must never import or instantiate `ProgressWriter` (its `__init__` reads then writes, `:641-650`).

### `progress_monitor.py`
Read-only. Polls every 0.5 s (`:331`), runs `tail -300` on the newest `logs/s*.log` (`:70`). Keys on `updated_at`
(`:288`), which the WATCHER writer does not set. Fine to run on VM101 by hand; not a SER8 component.

### `feature_visualizer.py`
14 `generate_*_chart` functions and `get_feature_summary_html` (`:42-1201`). Library calls are read-only; only its CLI
writes `--output` (`:1272`, `:1415`). Reusable as is on copied files. Two of its inputs have no production writer
(section 2, Quadrant 2).

### Other GPU readers (exclude from the console)
`gpu_monitor.py` (`rocm-smi` over ssh `:53-54`, hard-coded hosts `:169-170`, fake zeros on error `:156-158`);
`gpu_data_collector.py:61-66` (paramiko, `AutoAddPolicy`); `modules/system_monitor.py:95, :118, :148`. All conflict
with R13 and R14. SER8's `cluster_status.py` has admin actions (`reboot_rig` `:161`, `pve_start/stop`); the console
must not import it or share its process.

---

## 4. Beta's ten open questions (§15)

1. **Which artifacts suffice without new instrumentation?** For aggregate views: the sealed pool ledger, grades,
   Ch13 diagnostics and cycle history, acceptance decisions, selfplay episode records and telemetry, walk-forward
   outputs, W3 identity records, WATCHER decisions, and the rig recorder JSONL (section 2). Not sufficient: per-epoch
   training curves (only the last 10 rounds are saved, `training_diagnostics.py:516-517`); applied WATCHER parameter
   values (not durable, `agents/watcher_agent.py:2975-2996`); any dataset-class label; live progress during a miner
   run (`/tmp/cluster_progress.json` is not written by the miner).
2. **What dashboard parts are reusable?** Chart functions and `feature_visualizer.py`, fed copies. Exclude
   `/api/settings` POST, `/api/settings/reset`, `/api/clear-progress`, `/shutdown`, the `/settings` page JS, the
   port kill and the 2 s reload (section 3). Outdated assumption: the `nodes` schema (R7 F-B).
3. **Does the Chapter 14 plan cover some views?** Yes. CD-21 `/training` (R3) is Quadrant 2: loss per family,
   named importance, layer and gradient health, health-check history. It is planned for after wave 1 and reads
   files only. The console should host CD-21's view rather than build a second one. Owner Q7 (TensorBoard) is open.
4. **Are progress records atomic and identified?** No. `/tmp/cluster_progress.json` has two writers, one in
   place, one atomic, with different keys and no run id (section 2, Fleet). Ch13 diagnostics, the sidecar and the
   Step 6 canonical file are in place. The pool ledger, grades, W3, selfplay and walk-forward outputs are crash-safe.
5. **Which records suffice for visual replay?** Append-only, time-stamped JSONL: `pool_grades.jsonl`,
   `sealed_pools.jsonl` + receipts, `chapter13_cycle_history.jsonl`, `acceptance_decisions.jsonl`,
   `telemetry/learning_health.jsonl`, `watcher_decisions.jsonl`, `rig_gpu_recorder/*.jsonl`. Snapshot files
   (`post_draw_diagnostics.json`, `.previous_diagnostics.json`) are overwritten; only `diagnostics_history/` keeps
   copies. Tracked copies of four logs in git are January 2026 history, not live state.
6. **Can the first prototype run entirely on SER8 on fixtures and copies?** Yes for the code; nothing above needs a
   live connection. Whether SER8 has the Python, Flask and Plotly to run it is UNVERIFIED (section 8).
7. **Lowest-cost way to observe without GPU sync?** Read files that are already written, after they are closed,
   from a copy. For the GPU strip, read the rig recorder's JSONL (sysfs only, no GPU context,
   `scripts/rig_gpu_recorder.py:8-11`); add no new `rocm-smi` or `nvidia-smi` poll (R14). Copy with a pull from SER8
   (e.g. `rsync` of closed files) or a push from VM101 at a slow cadence; which one is an O3 design choice.
8. **Prior dashboard research outside the public repo?** Yes: `~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md`
   (R7) and its brief; the SER8 `cluster-status` MCP server (R13); the CH14 plan's CD-21 (R3, in repo but under
   `docs/drafts/`). None supersedes Beta's proposal; R7 F-A and F-B and R14 constrain it.
9. **Licensing?** See section 6. UNVERIFIED.
10. **What should set the overhead budget?** Measure, per Beta. The things to watch are the ones with a record of
    harm: GPU sensor reads on the rigs (R14), sqlite opens on live DBs (memory note: `mode=ro` created WAL
    sidecars in `~/miner_staging`), and VM101 CPU during Step 5. A baseline needs repeated runs without the
    observer first; none exists today (UNVERIFIED that any VM101 throughput variance record exists).

---

## 5. Things that look like findings but are status

- The `.previous_diagnostics.json` non-atomic write is **ALREADY RECORDED** (`docs/TODO_CONSOLIDATED.md:43`).
- "No live counted grade yet" is **ALREADY RECORDED** (R18).
- The dashboard's miner blindness is **ALREADY RECORDED** (R7, `docs/TODO_CONSOLIDATED.md:321`).

New and not on the build order as far as I found (each is a status for the owner, not a fix proposal):
- **N1.** Applied WATCHER parameter values are logged to the console only and not written durably
  (`agents/watcher_agent.py:2975-2996`, `:335`). A console cannot show "what WATCHER applied" from records.
- **N2.** `/tmp/cluster_progress.json` has two writers with incompatible schemas and no run id (section 2).
- **N3.** `web_dashboard.py` query-string study names reach `os.path.join` unchecked and HTML unescaped (section 3).
- **N4.** No record carries a dataset class (synthetic / historical / live).

---

## 6. Licensing

Read nothing on the web, per brief. No local copy of any of the projects was found or searched for.
- LizGoban: Beta says GPLv3. UNVERIFIED.
- Minigo / Minigui, KataGo, CloudyGo: Beta names no licence. UNVERIFIED.
- Flask, Plotly, Optuna are already used in this repo (`web_dashboard.py` imports). Their licences are UNVERIFIED here.
Safe rule for now: borrow ideas, copy no external code, until someone reads the licence files.

---

## 7. Proposed smallest O1 scope

Goal of the first page: answer the owner's question honestly, including "no data yet".

**Copy these to SER8 (closed files only, read-only on SER8):**
1. `predictions/sealed_pools.jsonl`, `sealed_pools.receipts.jsonl`, `pool_grades.jsonl` → Quadrant 4 hit rate vs
   `k/1000`, counted vs not counted, by arm. Today these do not exist in MAIN, so the page shows "no sealed
   pools yet", which is the true answer.
2. `chapter13_cycle_history.jsonl`, `diagnostics_history/*.json`, `acceptance_decisions.jsonl` → regime flags and
   event timeline.
3. Walk-forward output directories (`run_record.json`, `origin_*/origin_summary.json`, `table.json`) → Quadrant 4,
   stamped DEVELOPMENT.
4. `telemetry/learning_health.jsonl`, selfplay episode records, `policy_history/` → Quadrant 3.
5. `models/reinforcement/best_model.meta.json`, `diagnostics_outputs/*/*/identity.json`,
   `diagnostics_outputs/*_diagnostics.json`, `training_health_log.jsonl`, `why_report_flags.jsonl` → Quadrant 2
   (the CD-21 content).
6. `watcher_decisions.jsonl`, `watcher_requests/archive/` → event stream.
7. `logs/rig_gpu_recorder/*.jsonl` → fleet strip, when the recorder has run.
8. Copies of finished Optuna `.db` files → existing Plotly charts.

Show for every panel: source file, its sha256, copy time and file mtime. Mark "not available", "unreadable",
"stale" and "DEVELOPMENT" in words.

**Never read live from production paths:**
- Any Optuna `.db` or the miner ledger on VM101 (a sqlite open can write sidecars).
- Any in-place JSON while its writer may run (`best_model.meta.json`, `*_diagnostics.json`,
  `post_draw_diagnostics.json`, `.previous_diagnostics.json`, `next_draw_prediction.json`,
  `/tmp/cluster_progress.json`).
- GPU sensors on any rig (R14), and no import of `gpu_monitor.py`, `gpu_data_collector.py`,
  `modules/system_monitor.py`, `ProgressWriter`, or `cluster_status.py`.
- Draw values and pool contents for targets after 2026-02-26 midday: Quadrant 1 in production shows pool size,
  arm, identity and outcome state only. The 1,000-cell landscape uses synthetic fixtures only until the owner says
  otherwise.

O1 needs no change to any production file. A copy step is the only VM101-side work, and it is O2/O3 scope.

---

## 8. SER8 items not checked (all UNVERIFIED)

SER8 is not reachable from VM101 under this brief.
- OS, Python version, and whether Flask, Plotly, Optuna (for reading copied studies) are installed.
- Free disk, RAM, CPU load, and the local LLM's load (Beta §6 asks for this).
- Browser and 4K display; kiosk mode.
- Network path and bandwidth SER8 ↔ VM101; whether SER8 has ssh keys to VM101 (`cluster_status.py` uses
  `~/.ssh/config` aliases including `vm101`, `docs/drafts/ser8_mcp_cluster_status/cluster_status.py:41-56`, as of
  2026-11-19).
- Whether `~/mcp/cluster_status.py` on SER8 still matches the repo copy (sha256 `687e982e...`,
  `docs/MCP_TOOLS_REGISTER_20261119.md`).
- What archives SER8 holds (`~/Downloads/` forensic-archive convention, `docs/BACKLOG.md:443`).
- A separate, low-permission user for the observer on SER8 (Beta §12).

## Questions for the owner

1. The fleet strip cadence: confirm it reads only the existing rig recorder output and adds no GPU sensor
   reads (R13, R14). Beta's 2-5 s figure would change a recorded rule.
2. Should the console host CD-21 (`/training`) so Quadrant 2 is built once? (R3; Q7 TensorBoard is still open.)
3. N1: should applied WATCHER values be written to a durable record? Without it, "what WATCHER applied" can only
   be partly shown.
4. Production Quadrant 1: aggregate only, no pool contents — confirm.
