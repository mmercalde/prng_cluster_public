# Survey: where TFM records or checks file hashes today, and where it does not (task s44h)

Date: 2026-12-02. Team Alpha, read-only survey agent s44h. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261202-075543-s44h_hashsurvey`, HEAD `75dc413`. No code was
written or changed, and no suite was run. This report is a draft; nothing in it lands without the
owner's yes.

Governing rulings, read first, both in the main tree and read-only:
- `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt`. File hashes are policy. The
  owner accepted the wording and said: "the wording is correct BUT i dont want a complete rewrite
  of the entire code to implment it. task an agent to check".
- `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step
  2-3 faults- first."
- Also read: `logs/e2e_session/OWNER_RULING_b17_ramdisk_same_batch_20261202.txt`. B17 and the
  `/dev/shm/prng` ramdisk check are in the B16/O-6 batch and are being fixed by other agents.

Method. Three read-only agents split the code by step: Steps 0-1; Steps 2-5; Step 6, Chapter 13,
Chapter 14, selfplay, walk-forward and WATCHER. api-agent refused on budget ($4.00 available
against a $5.00 per-agent cap), so these were ordinary subscription agents. The lead spot-checked
their key claims against the code; each spot-check is cited where it is used below. A file:line in
this report was read in this session, by the lead or by one of the three agents. Anything not read
is marked UNVERIFIED.

This is a plumbing survey. It gives no verdict about TFM.

---

## Prior record

### 1. Searches run (at `75dc413`, inside this worktree)

```
P='sha256|artifact_sha256|dataset_sha256|input binding|provenance|hash chain|content hash|file hash|digest'
/bin/grep -l -i -E "$P" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* \
     docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
#  hits: catalog 1 file / 20 lines; TB_RULING_* 19/95; TB_RULING_REQUEST_* 4/31; PROPOSAL_* 11/36;
#  CHAPTER_* 25/80; *_AUDIT.md 9/23; TODO 1/8; BACKLOG 1/6; LEADS 1/10
/bin/grep -rl -i -E "$P" docs/exchange            # 163 files; grouped by X- topic (top: X-ITEM4C, X-W3-BINDING,
                                                  # X-ITEM4-STEP2, X-GRADING-LINK, X-W2-HOOK, X-OUTCOME-K125)
/bin/grep -rl -i -E "hash polic|hashes are policy|file_hash_policy|hash_policy" docs scripts *.md   # 0 files
/bin/grep -rn -i -E "sha256|hash" CLAUDE.md AGENTS.md                                               # 0 lines
/bin/grep -n -E "\bB1[67]\b|ramdisk|O-6" docs/TODO_CONSOLIDATED.md; /bin/grep -rln -E "\bB17\b" docs
/bin/grep -n "step2-config-mode|step2_apply|survivor_source" docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md
```

I read the hits in TODO, BACKLOG, LEADS and the catalog in context. For `docs/exchange` I read
only the X-W3-BINDING R2 request header (`docs/exchange/to_beta/X-W3-BINDING_R2_ALPHA_REVIEW_REQUEST_flag_model_binding.md:1-40`).
The other 162 exchange hits were not read one by one. The per-item records they belong to are
cited through the TODO rows and commits listed in section 2.

### 2. Documents found that already decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| The general rule ("file hashes are policy") | Only `OWNER_RULING_file_hash_policy_20261202.txt`. No tracked document carries it yet, and CLAUDE.md and AGENTS.md have 0 hash lines. |
| Dataset identity is fleet consistency, not a fixed `expected_sha256` | `docs/PROJECT_FILE_CATALOG.md:235` (`TEAM_ALPHA_DATASET_LIFECYCLE_FINDINGS.md`, RULED); `:942` (static `expected_sha256` superseded) |
| Immutable dataset versions `daily3-<UTC>Z-<sha256[:12]>.json` + pointer manifest | `docs/PROJECT_FILE_CATALOG.md:238` (Phase 6-P0, `131787d`) |
| Worker must reject a stripe with a missing or mismatched `dataset_sha256` | `docs/PROJECT_FILE_CATALOG.md:120-121` (`TB_BINDING_RULINGS_S172_PHASE4.md` Ruling 1) |
| Finalizer chain tip authenticated by `<generation_id>--<sidecar_sha256>` | `docs/PROJECT_FILE_CATALOG.md:375` (D3.5 REV3.1 [D1]) |
| Step 2 input check: NPZ must match the sidecar sha256 | `docs/TODO_CONSOLIDATED.md:236` (`4135951`, Step 2 repair C1) |
| Item 4b (Step 2 binding), item 4c (history binding) | commits `e29271d`, `883f39d` |
| Grading link: seal, W2, Chapter 13 grading | `docs/TODO_CONSOLIDATED.md:46` (`d1dfa3f`) |
| **Re-read gap: Step 6 re-reads the scored file and sidecar after W2** | `docs/TODO_CONSOLIDATED.md:51` (RECORDED; a precondition of counted W2 use) |
| K5 malformed-key `TypeError` on a digest-matching version | `docs/TODO_CONSOLIDATED.md:54` |
| N1 record stores path settings as hashes | `docs/TODO_CONSOLIDATED.md:59` (item 6 follow-ups) |
| Step 2/3 "on" mode not reachable through WATCHER | `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:100` (OC-2), `:643` (U-14) |
| B16, O-6, Step 6 `survivor_source` | `docs/TODO_CONSOLIDATED.md:60` |
| B17 | `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:62`, `:430` |
| `dataset_provenance/*.json` never pruned | `docs/BACKLOG.md:144` §7; `docs/TODO_CONSOLIDATED.md:258` |
| Sampler provenance guard | `docs/BACKLOG.md:179` §8.2; `docs/TODO_CONSOLIDATED.md:282` |
| W3: why-report flag names the model by checkpoint sha | `docs/exchange/to_beta/X-W3-BINDING_R2_*` (landed; owner decisions 1-4 of 2026-11-27 quoted there) |
| `agent_metadata.inputs[].hash` declared in the results schema | `schemas/results_schema_v1.json:652-673` (code, not a doc: the field is declared "optional but recommended", and no step fills it) |

### 3. Labels for the items this report raises

| Item | Label |
|---|---|
| The general policy and its wording | NEW (owner ruling 2026-12-02; landing the wording needs the owner's yes) |
| Group A rows (what exists) | ALREADY RECORDED. Each row cites its commit or TODO row; they are **status**, not findings. |
| Re-read gap (C4) | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:51`) |
| Step 2/3 binding off under WATCHER (B8) | ALREADY RECORDED (runbook OC-2, U-14). Turning it on by default: see the B8 note. |
| Ramdisk name-only check, B16, B17 | ALREADY RECORDED, being fixed by other agents. Listed only. |
| B13 (12-hex prefix by name in dataset case 2) | NEW. Must not reintroduce a static `expected_sha256` (catalog `:942`). |
| B14 (no dataset sha in the finalizer sidecar) | CHANGES A RULING: the sidecar key set is the certified D3.5 REV3 contract (`utils/run_finalizer.py:213-230`). Needs the owner and Beta. |
| B12 (outcome-known lines carry no source hash) | NEW, but it touches the Beta-reviewed K1 record (`pool_contract.py:507`, X-OUTCOME-K125) |
| All other B and C items | NEW |

### 4. Not searched

The host (VM101 live files: `models/`, `diagnostics_outputs/`, `optuna_studies/`, the live
ledgers), ser8 archives, the private repository, rigs and Proxmox hosts, and project files outside
the repository. `docs/drafts/` was searched only for the runbook and B17. The 162 unread exchange
hits are noted in item 1. Not traced in code: the telemetry writers, the `results/` sink of
`save_bidirectional_sieve_results`, and the miner staging and spool shard integrity code
(`miner/range_miner_npz_writer.py`, coordinator staging).

---

## 1. The short answer

- **Much of the policy already exists.** The places where trust matters most were built with
  hashes, item by item:
  - the dataset and its pointer;
  - the Step 1 generation chain;
  - the Step 2 input;
  - the Step 2 pin and the 4b and 4c bindings, when switched on;
  - Step 5's training-input record;
  - Step 6's W2 check and pool seal;
  - Chapter 13's sealed grading;
  - Chapter 14's W3 identity;
  - the walk-forward driver;
  - WATCHER's N1 record, loop checkpoint and K3 stage/release.

  That is Group A, **13 items**.
- **The gaps are mostly one-field additions to records that already exist.** That is Group B,
  **15 items**. The 6 on the Step 0-6 test-run path come to roughly 25-35 lines in 4 files that are
  not governed (`window_optimizer.py`, `meta_prediction_optimizer_anti_overfit.py`,
  `prediction_generator.py`, `adaptive_meta_optimizer.py`), plus one owner decision (B8).
- **One existing record can carry most input hashes at no design cost.** `agent_metadata.inputs`
  already declares a `hash` field (`schemas/results_schema_v1.json:671`). Its helper
  `create_input_entry()` computes the hash (`integration/metadata_writer.py:309-342`, using
  `compute_file_hash` at `:268`). No production code calls the helper. Step 1
  (`window_optimizer.py:1205-1210`) and Step 6 (`prediction_generator.py:1047-1052`) write this
  record today with names only. No new registry or framework is needed.
- **Group C needs a design: 8 items.** Most of them are WATCHER deciding "right file" by
  existence, size or mtime (`agents/watcher_agent.py`, a governed file). The rest are
  hash-then-re-read gaps that are already recorded. None of them blocks the test run; each needs a
  plan, not a patch.

Key to the table below: **a** = hash recorded; **b** = hash checked before use; **c** = checked by
name, existence, size or date only; **d** = nothing. "on" and "off" are the item 4b/4c switches
(`--step2-config-mode`, `--step2-apply`). Under WATCHER they are **off**: the manifests hold `null`
(`agent_manifests/full_scoring.json:128`, `agent_manifests/reinforcement.json:199`), and WATCHER
drops null values (`agents/watcher_agent.py:2633-2635`). Lead spot-check: all three lines read.

## 2. The table: step, file, read or write, state today

### Step 0 (`trse_step0.py`)

| File | R/W | State today |
|---|---|---|
| dataset (`--lottery-data`; under WATCHER the frozen path, `agents/watcher_agent.py:1062-1072`) | R `trse_step0.py:868-871` | **a**: sha256 of the same bytes goes into `context_identity.dataset.sha256` (`trse_context_io.py:97`). **b** for the skip decision: `context_matches` (`trse_context_io.py:182-195`, called at `trse_step0.py:845-846`). |
| `trse_context.json` | W `trse_context_io.py:299-306` (atomic) | **a** for the dataset inside it. **d** for the file's own hash: nothing records it. `agents/watcher_regime_step0.py:116-148` hashes it, but only tests import that module. |
| `trse_context_confirmed_windows.json` | R/W `trse_context_io.py:322`, `:508` | **d** for the file. Its entries carry sha-keyed ids (`:387-395`). |
| WATCHER Step 0 freshness | R `agents/watcher_agent.py:1115-1129` | **b**. Exception: when the path equals the frozen path, the frozen sha is used without re-hashing (`:1123-1124`), so that branch is **c** (path equality). |

### Step 1 (`window_optimizer.py` and below)

| File | R/W | State today |
|---|---|---|
| dataset via the pointer (`daily3.json` alias) | R `miner/dataset_authority.py:511-518` | **b**: size, sha256 and record count against the manifest (`:428-452`) |
| dataset as an explicit version file (the case WATCHER children hit, `:496`) | R `:533-564` | **c/b-partial**: only the first 12 hex digits are compared, against the digest in the **filename** (`:540-547`; lead spot-check). The pointer is hashed at `:550` and not consulted. |
| dataset on each node / pushed to a node | R/W `:751-760`, `:892-896` | **b** (`:816-836`, `:916`) |
| `dataset_provenance/<run>.json` | W `:1221-1226` | **a** (`:1181-1183`); nothing in production reads it back |
| residue window (miner coordinator) | R `window_optimizer_integration_final.py:296-297` | **c**: frozen sha chosen by path equality (`miner/range_miner_coordinator.py:111-113`). The miner **worker** re-hashes it: **b** (`miner/range_miner_worker.py:1013-1022`). |
| D6.2 checkpoint members | R/W `utils/checkpoint_d6_2.py:916-970`, `:1024-1047` | **a+b** |
| finalizer `current`, sidecar chain, NPZs | R/W `utils/run_finalizer.py:1121-1173`, `:1209-1256`, `:1450-1518` | **a+b** (`artifact_sha256`, `parent_*_sha256`, tip named by sidecar sha). Prior `bidirectional_survivors_all.npz`: **c** existence (`:1335-1339`). Root alias symlinks: **c** readlink text (`:1400-1418`). **The sidecar has no dataset field** (`:217-250`). |
| `prng_analysis.db` coverage rows | W `utils/seed_coverage_ledger.py:862-908` | **a** (`dataset_sha256`, `artifact_sha256`) |
| `bidirectional_survivors.json` (summary) | W `window_optimizer_integration_final.py:4075-4106` | **a** (artifact, sidecar, generation id, D6.2 digest) |
| `trse_context.json` | R `window_optimizer.py:1240-1241` | **a**: `context_dataset_sha256` recorded (`:1263`). The context **file** hash is not recorded. Not gating. |
| `train_history.json`, `holdout_history.json` | **W** `window_optimizer.py:1290-1293` (plain `open('w')`; lead spot-check) | **d**: no hash anywhere. Steps 2, 3, 4 and 5 read these files. |
| `optimal_window_config.json` | W `window_optimizer.py:1218-1219` | **d**: `agent_metadata.inputs = [{"file": lottery_file}]` with no hash (`:1207`; lead spot-check) |
| `optuna_studies/*.db` resume | R `window_optimizer_bayesian.py:726-730` | **c**: newest by mtime |
| NP2 `/tmp/partition_*` | W/R `window_optimizer_integration_final.py:3151`, `:3401` | **c** |

### Step 2 (`run_scorer_meta_optimizer.sh`)

| File | R/W | State today |
|---|---|---|
| finalizer NPZ symlink | R `utils/step2_input_check.py:62-89` (from `run_scorer_meta_optimizer.sh:80`) | **b**, always on: the symlink must resolve to the generation NPZ, and its sha must equal `artifact_sha256` (lead spot-check `:85-89`) |
| localhost ramdisk copy | R `step2_input_check.py:92-99` | **b** |
| rig ramdisk copies `/dev/shm/prng/step2/*` | R by the worker (`scorer_trial_worker.py:183-190`) | **c/d**. KNOWN (ramdisk fix in the batch). |
| `train_history.json`, `holdout_history.json` | R (existence) `run_scorer_meta_optimizer.sh:146-151` | **c**. Pin mode: **a** in pin `inputs` (`utils/step2_config.py:219-224`), never checked. |
| `optimal_window_config.json` beside the ramdisk NPZ | R `scorer_trial_worker.py:290-296` | **c** (missing ⇒ defaults) |
| `scorer_trial_results/trial_*.json` (main tree) | W/R `scorer_trial_worker.py:559-578`; `coordinator.py:2603-2614` | **c** by glob, plus a param compare (`run_scorer_meta_optimizer.sh:251-262`). KNOWN (B17). |
| `optimal_scorer_config.json` | W `run_scorer_meta_optimizer.sh:310-313` | off: **d**. pin: **a** (`config_sha256`, `utils/step2_config.py:237`). |
| `optimal_scorer_config.pin.json` | W `step2_config.py:259-262` | **a** (config, NPZ, inputs, worker, search space, digest). **Only in pin mode, which WATCHER never passes** (runbook U-14). |

### Step 3 (`run_step3_full_scoring.sh`; the generator is `generate_step3_scoring_jobs.py`, `:242`)

| File | R/W | State today |
|---|---|---|
| survivor NPZ | R `generate_step3_scoring_jobs.py:390` | off: **c**. on: **b** against the pin (`step2_config.py:349-356`). Step 3 does not run `step2_input_check`. |
| `optimal_scorer_config.json` (+ pin) | R `step2_config.py:328-339` | off: **c**. on: **b**. |
| `scoring_chunks/chunk_*.json` | W `generate_step3_scoring_jobs.py:235-236` | off: **d**. on: **a** (`chunk_sha256`, `step2_config.py:497-503`), and the worker uses only the verified bytes (**b**, `full_scoring_worker.py:646-648`, `:707-708`). KNOWN: B16 main-tree path (`run_step3_full_scoring.sh:149`). |
| train/holdout histories | R worker `full_scoring_worker.py:668-733` | off: **d**. on: **b** (item 4c; `:795-804`; aggregate `step2_config.py:825-838`). |
| result `chunk_*.json` | W `full_scoring_worker.py:826-827` | **c** (`scripts_coordinator.py:1022-1058`: exists, non-empty, JSON). on: per-row binding **a**. |
| results directory choice | `run_step3_full_scoring.sh:438` (newest by mtime) vs `:505` (last by name sort) | **c**, chosen twice, independently |
| `survivors_with_scores.json` | W `run_step3_full_scoring.sh:637-638` | off: **d**. on: **a** `aggregate_sha256`, re-checked before publish (`step2_config.py:671-675`). |
| `survivors_with_scores.step2_binding.json` | W `step2_config.py:688-695` | on: **a** |

### Step 4 (`adaptive_meta_optimizer.py`)

| File | R/W | State today |
|---|---|---|
| `optimal_window_config.json`, `train_history.json`, `adaptive_meta_optimizer_config.json`, `reinforcement_feedback.json` | R `:226-227`, `:321-322`, `:167-168`, `:482-483` | **d** / **c**. The file has no hash code at all (lead: `grep -c 'hashlib|sha256'` = 0). |
| `reinforcement_engine_config.json` (+ `.backup.*`), `meta_optimization_*.json` | W `:1052-1053`, `:1071-1079`, `:989-990` | **d**. Nothing downstream reads Step 4's output (`docs/TODO_CONSOLIDATED.md:60`). |

### Step 5 (`meta_prediction_optimizer_anti_overfit.py`)

| File | R/W | State today |
|---|---|---|
| `--survivors` (`survivors_with_scores.json`) | R `:740`, `:764` | **a** by default: `data_context.training_input.file_sha256` (`:3624-3626`; `utils/training_input.py:23-40`; lead spot-check). on: **b** against `aggregate_sha256` (`step2_config.py:876-894`), on a separate read. |
| `--lottery-data` (`train_history.json`) | R `:3585-3587` | **d**. on: **b** only through the Step 3 record (`step2_config.py:883-888`). |
| Step 3 binding record | R `step2_config.py:869-872` | **c** found by name; contents cross-checked |
| `models/feature_manifest.json` (LL-3 only) | R `models/feature_manifest.py:131` | **a** (`:285`), not checked |
| `best_model.*` checkpoint | W `:1358-1397` | **a** under W3: `step5_identity.checkpoint_sha256` (`:1434-1441`; lead spot-check). WATCHER always sets `binding_run_id` because the manifest declares the key (`agents/watcher_agent.py:2219-2224`; `reinforcement.json:197`), so under WATCHER this holds for tree models. NN: `train_single_trial.py:826-835`, `:865`, **a** under W3. Outside W3: **d** (`checkpoint_path` is a name, `:1404`). |
| `best_model.meta.json` | W `:1447-1449` | carries `training_input` (a). `fingerprint_hash` is built from the **filename**, not the content (`:582-589`; lead spot-check). |
| compare-models archive and restore | R/W `:89-93`, `:234-235`, `:347-403` | **c**: existence only; the winner is restored with no hash |

### Step 6 (`prediction_generator.py`, `pool_contract.py`)

| File | R/W | State today |
|---|---|---|
| `best_model.meta.json` sidecar | R `:1204`, `:324`, `models/model_factory.py:299` | **a** `w2_input.sidecar_sha256` (`:1241`) and `settings.sidecar_sha256` (`:1292`), each on a separate read. The loads themselves are **c**. |
| model checkpoint | R `models/model_factory.py:321-324`, `models/inference_bundle.py:104`, `:160-163` | **c**: falls back to `models_dir/<basename>` by existence. **Never hashed in Step 6.** |
| `--survivors-scored` | R `:1097` | **b** W2: sha and row count against the sidecar's `training_input` (`:1133-1147`), on a re-read (C4). Recorded as **a** (`:1149`, `:1289`). |
| `--lottery-history` | R `:1514` | **a** `dataset_sha256` in the pool record (`:1284`, `:1303`). `dataset_version_id` from the filename regex (`:1280-1283`; lead spot-check). |
| `predictions/next_draw_prediction.json`, `history/predictions_*.json` | W `:1063`, `:1068` | **d**: `agent_metadata.inputs` lists the model and a **bare** `"survivors_with_scores.json"` with no hash and not the real path (`:1047-1052`; lead spot-check) |
| sealed ledger and receipts | W `pool_contract.py:396-411` | **a** (`record_sha256`, `pool_sha256`, `line_sha256`). Only when `--seal-pool-ledger` is given. |

### Chapter 13

| File | R/W | State today |
|---|---|---|
| sealed route: pointer, ledger, receipts, producer dataset, publications | R `pool_contract.py:676-736`, `:826-846`; `miner/dataset_authority.py:437-440` | **b** throughout ("a name match alone is never trusted", `pool_contract.py:720-733`). Publication **time** comes from the filename stamp (`:819`, `:833-834`). |
| `pool_grades.jsonl` | R/W `pool_contract.py:1258-1462` | **a** (grade key includes `line_sha256`, `grading_dataset_sha256`) |
| `predictions/outcome_known.jsonl` | W `pool_contract.py:510-569`; R `:457-490` | **d**: fields are `schema, date, session, known_utc, source, run_id` (`:507`; lead spot-check) |
| legacy route: `prediction_pool.json`, `lottery_history.json`, `survivors_with_scores.json`, `best_model.meta.json`, policies, `.previous_diagnostics.json` | R `chapter_13_diagnostics.py:83-105`, `:143-155` | **c** (existence) |
| diagnostics output, cycle history, acceptance log | W `chapter_13_diagnostics.py:1109-1114`; `chapter_13_orchestrator.py:560`; `chapter_13_acceptance.py:628`, `:883` | **d** |
| once-result, audit-only request | W/R `chapter_13_triggers.py:86-113`; `chapter_13_orchestrator.py:1158-1183` | **a+b** |
| `learned_policy_candidate.json` → `learned_policy_active.json` | R `chapter_13_acceptance.py:261`; W `:848` | **d** |
| `draw_ingestion_daemon.py`: `lottery_history.json`, `new_draw.flag` | R/W `:214-228`, `:279-280` | **d**. Its `.history_fingerprint` is 8 hex of the draw **values**, for change detection only (`:77-98`). |

### Chapter 14

| File | R/W | State today |
|---|---|---|
| W3 identity (staged checkpoint and report) | W/R `training_diagnostics.py:211-283`; `training_health_check.py:1343-1428` | **a+b** |
| diagnostics reports, compare pointer, freshness | R `training_health_check.py:814-858`, `:960-1000` | **c**: by name, and mtime fallback (`:993-998`) |
| why-report runner inputs | R `scripts/diagnostics/why_report_runner.py:180-438`, `:637-664` | **a+b** (checkpoint by sha `:238-284`; walk-forward inputs `:354-438`). The sidecar is found by `isfile` (`:185`). |
| history prune | `training_diagnostics.py:1890-1910` | **c** (glob + mtime) |

### Selfplay

| File | R/W | State today |
|---|---|---|
| `survivors_input` | R `selfplay_orchestrator.py:1432`; `inner_episode_trainer.py:1548` | **c** (existence warning only, `:664`) |
| `learned_policy_candidate.json`, `policy_history/<id>.json` | W `selfplay_orchestrator.py:1653-1672` | **d**: `survivors_source` is a path string |
| `fold_data.npz`, fold `preds.npz`, `result.json` | W/R `inner_episode_trainer.py:1009`, `:1054-1064`; `selfplay_fold_worker.py:300`, `:317` | **d** for the files. Array hashes are compared in memory (`selfplay_fold_worker.py:229-231`; `inner_episode_trainer.py:865-868`, `:954-960`). |

### Walk-forward driver

| File | R/W | State today |
|---|---|---|
| dataset, vote harness, grader, config | R `scripts/diagnostics/e2e_walk_forward.py:619-625`, `:1534-1543` | **b** (on a separate open from the load, `:644`) |
| `run_record.json`, per-step DONE records, all step outputs | W/R `:325-382`, `:745-794`, `:912-1402`, `:1522` | **a+b** throughout |
| `e2e_build_run_copy.py` inputs and copies | `:253-263`, `:310-387` | **a+b**. The dataset is checked only when `--dataset-digest` is given, and it is loaded before the hash (`:260-263`). |
| `e2e_grader.py` | `:311-320`, `:1098-1156`, `:1195` | **a+b**. `pools.jsonl` is checked only when `--pools-sha256` is given. |

### WATCHER

| File | R/W | State today |
|---|---|---|
| every step's success file (all 7 manifests are `file_exists`) | R `agents/watcher_agent.py:1284-1296` → `:290-311` | **c**: exists, `isfile`, minimum size, content rules by filename (lead spot-check `:290-311`) |
| freshness, steps 1-6 | R `:971-1003`; skip `:2180-2187` | **c**: output mtime newer than every input mtime (lead spot-check `:990-1000`) |
| freshness invalidation | W `:3076-3083` | **c** (touches mtime) |
| results file | R `:2735-2760` | **c**: by name, else newest by mtime |
| frozen dataset vs Step 1 search record | `:2477-2487` | **b** |
| N1 applied record | W `agents/watcher_applied_record.py:258-335` | **a**: `{path_sha256, file_sha256}`. `file_sha256` is None above `FILE_SHA256_CAP_BYTES` or when the file is missing (`:123-135`). |
| loop checkpoint, seal readback, c13 result, watched pointer | R/W `agents/watcher_loop.py:755-790`, `:822-873`, `:943`, `:1155-1165`, `:1400-1434`, `:1628-1644` | **a+b**. The model file is the first **existing** name in `MODEL_FILES` (`:818-819`, `:861-862`). A ledger "holds records" if it is non-empty by size (`:490`). |
| K3 stage/release | R/W `scripts/stage_release.py:114-135`, `:297-458` | **a+b** (the vault source is **d**, `:235-256`) |
| `watcher_dispatch.py` selfplay request, candidate | R `:654-672`, `:215-217` | **c** (existence) |

## 3. Gaps, the smallest change for each, and the groups

"Gov." means governed. **GOV** = in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174`: the
coordinator, worker and kernel set including `miner/dataset_authority.py`) or hand-landed by the
owner (`scripts/owner_land.py:86-87`: `agents/watcher_agent.py`, `miner/`, `agent_manifests/`).
**CONTRACT** = changes a Beta-reviewed record shape. "Gates" names the suites that cover the file
(found by `ls tests`). Which gates would need a change is UNVERIFIED until a patch exists. Any
suite that pins default output identity (the LL-switch suites, "0 of 11 keys", commit `7cac105`)
must be checked when a key is added to `optimal_window_config.json` or the Step 6 output
(UNVERIFIED which ones).

### Group A: already done (13)

| # | What exists | Where |
|---|---|---|
| A1 | Dataset version, pointer, freeze, per-node verify, provenance record | `miner/dataset_authority.py:428-452`, `:594-623`, `:816-836`, `:1181-1226` |
| A2 | Finalizer generation chain (`artifact_sha256`, parent hashes, tip named by sidecar sha) | `utils/run_finalizer.py:1121-1173`, `:1209-1256`, `:1476-1518` |
| A3 | Step 0 dataset identity in `trse_context.json`; skip by `context_matches` | `trse_context_io.py:84-97`, `:182-195` |
| A4 | Step 1 D6.2 checkpoint digests; coverage ledger rows; search record compared at preflight | `utils/checkpoint_d6_2.py:916-1047`; `utils/seed_coverage_ledger.py:862-908`; `window_optimizer_integration_final.py:1710-1714` |
| A5 | Step 2 input check (NPZ = sidecar `artifact_sha256`), always on | `utils/step2_input_check.py:62-99` |
| A6 | Step 2 pin (pin mode) | `utils/step2_config.py:219-262` |
| A7 | Items 4b and 4c: chunk, history and aggregate binding (on mode) | `utils/step2_config.py:497-522`, `:583-617`, `:671-695`, `:762-838`, `:876-894` |
| A8 | Step 5 `training_input.file_sha256` (default on); W3 checkpoint sha under WATCHER | `meta_prediction_optimizer_anti_overfit.py:3624-3626`, `:1434-1441` |
| A9 | Step 6 W2 + pool seal + receipts | `prediction_generator.py:1118-1171`, `:1284-1306`; `pool_contract.py:268-299`, `:381-413` |
| A10 | Chapter 13 sealed grading by hash | `pool_contract.py:676-736`, `:826-846`, `:1258-1462` |
| A11 | Walk-forward driver, run-copy builder, grader | `scripts/diagnostics/e2e_walk_forward.py:325-382`, `:1522`; `e2e_build_run_copy.py:253-387`; `e2e_grader.py:1098-1156` |
| A12 | Chapter 14 W3 identity and why-report runner checks | `training_diagnostics.py:211-283`; `training_health_check.py:1392-1428`; `why_report_runner.py:238-438` |
| A13 | WATCHER N1 applied record, loop checkpoint, seal readback, K3 stage/release | `agents/watcher_applied_record.py:123-184`; `agents/watcher_loop.py:755-873`, `:1628-1644`; `scripts/stage_release.py:316-458` |

### Group B: one field in an existing record (15)

Rows marked ★ are on the Step 0-6 test-run path (WATCHER, binding off, `survivor_source: scored`).

| # | Gap | Smallest change (record, file, ~lines) | Gov. | Gates to keep green |
|---|---|---|---|---|
| B1 ★ | Step 1 writes `train_history.json` and `holdout_history.json` with no hash (`window_optimizer.py:1290-1293`). Steps 2-5 read them. | Write the two histories **before** the config (today the config is written first, `:1218`), and put their sha256 in `optimal_window_config.json` → `agent_metadata`, e.g. `output_hashes: {name: sha256}`. Same function, ~10 lines, `window_optimizer.py`. | no | `tests/test_step1_*`, `test_step0_trse_repair.py`, LL default-identity suites |
| B2 ★ | Step 1 `agent_metadata.inputs` names the dataset with no hash (`window_optimizer.py:1207`) | Use the existing `create_input_entry()` (`integration/metadata_writer.py:309-342`). It fills the schema's declared `hash` field (`schemas/results_schema_v1.json:671`). ~1-2 lines. Better: pass the already-computed frozen sha, which avoids a re-read. Note that `create_input_entry` stores the basename only. | no | same as B1 |
| B3 ★ | Nobody records the hash of `trse_context.json` itself (Step 0 output, Step 1 input) | One field `context_file_sha256` in the confirmed-window entry Step 1 already writes (beside `context_dataset_sha256`, `window_optimizer.py:1263`). ~2 lines. | no | `test_step0_trse_repair.py`, `test_step0_switches_item6c.py` |
| B4 ★ | Step 5 `--lottery-data` (`train_history.json`) is not hashed in default mode (`meta_prediction_optimizer_anti_overfit.py:3585`) | One field beside `training_input` in `data_context`, e.g. `lottery_data_sha256` via `utils/training_input.file_sha256`. Add it after the fingerprint, like `training_input` (`:3622-3626`), so `fingerprint_hash` is unchanged. ~3 lines. | no | `test_grading_link.py`, `test_item4c_history_binding.py`, `test_step5_old_vmap_guard.py` |
| B5 ★ | Step 6 never hashes the model checkpoint it loads (`models/model_factory.py:321-324`) | Add `checkpoint_sha256` to the W2 identity dict (`prediction_generator.py:1236-1243`, which goes into the seal record as `w2_input`, `:1309`). Compare it with the sidecar's `step5_identity.checkpoint_sha256` when that is present: ~5 more lines. **Do not put it in `settings`**: `config_id_for(settings)` (`pool_contract.py:272`) would change for every seal. | no | `test_grading_link.py`, `test_grading_code_gates.py`, `test_1b_step6_nn_refusal.py`, walk-forward selftest |
| B6 ★ | Step 6 `agent_metadata.inputs` lists a **bare** `"survivors_with_scores.json"` (not the real `--survivors-scored` path) and the sidecar, with no hash (`prediction_generator.py:1047-1052`). Without a seal ledger this is the only record of a prediction's inputs. | Real paths through `create_input_entry()`, plus the history file. ~3 lines. | no | as B5 |
| B7 | Step 4 records no hash for its inputs or outputs | Input hashes in `meta_optimization_results.json`, which it already writes (`adaptive_meta_optimizer.py:1071-1079`). ~6 lines. Low value: nothing downstream reads Step 4's output (TODO `:60`). | no | none found by name (`ls tests`) |
| B8 ★ (decision) | Under WATCHER, Steps 2-3 run with binding **off**, so `optimal_scorer_config.json`, Step 3 chunks and results, and `survivors_with_scores.json` carry no hash (A6/A7 exist but cannot be reached; runbook OC-2/U-14) | **No new code for the hashes**: pin/on are built. Reaching them needs WATCHER to pass `--step2-config-mode pin` to Step 2 and `step2_apply: on` to Steps 3 and 5 (manifest params, plus a flag path for the positional Step 2). This also turns on refusals, not only recording. Changing the shipped default-off is the **owner's decision** (4b/4c landed "default off unchanged", `e29271d`). | **GOV** (`agent_manifests/`, `agents/watcher_agent.py`) | `test_item4b_input_binding.py`, `test_item4c_history_binding.py`, `test_item4_step2_reach.py`, `test_step2_launcher_c1.py`, `test_step2_worker_c2.py` |
| B9 | Selfplay candidate records `survivors_source` as a path only | One field `survivors_sha256` in `learned_policy_candidate.json` (`selfplay_orchestrator.py` near `:1640`). ~2 lines. Chapter 13 acceptance could later compare it. | no | `test_selfplay_nn.py` |
| B10 | Chapter 13 legacy route reads six inputs on existence and records none | Input hashes into the diagnostics output it already writes (`chapter_13_diagnostics.py:1109`). ~5 lines. | no | Chapter 13 suites (UNVERIFIED names) |
| B11 | `draw_ingestion_daemon.py` writes `lottery_history.json` and `new_draw.flag` with no file hash | Full sha256 of the written history into `new_draw.flag`. ~2 lines. | no | UNVERIFIED |
| B12 | Outcome-known lines carry no hash of the source they were taken from (`pool_contract.py:507`) | One field `source_sha256` (the publication version sha, which K3 already holds, `scripts/stage_release.py:317-331`). ~4 lines. **CONTRACT** (K1, X-OUTCOME-K125). | no (CONTRACT) | `test_grading_*`, K1/K3 suites |
| B13 | Dataset case 2 trusts a 12-hex prefix taken from the **filename** (`miner/dataset_authority.py:540-547`); the pointer is hashed at `:550` and ignored | When the pointer names this version, compare the full sha with the pointer manifest. ~5 lines. Must not reintroduce a static `expected_sha256` (catalog `:942`). | **GOV** (`GOVERNED_FILES`) | `test_s172_phase6_p05_dataset_authority.py`, gate-12 parity |
| B14 | The finalizer sidecar has no dataset sha (`utils/run_finalizer.py:217-250`). A generation traces to its dataset only through `bidirectional_survivors.json` and the coverage ledger (A4). | One key `dataset_sha256` in the sidecar. **CONTRACT**: the REV3 required-key set is certified (D3.5). ~3 lines plus the contract change. | CONTRACT | `test_s172_phase5_d3_5_finalizer.py` |
| B15 | Step 5 compare-models archives and restores the winner by existence (`meta_prediction_optimizer_anti_overfit.py:89-93`, `:347-403`) | sha256 of each copied file into `compare_models_summary_<id>.json`, which it already writes (`:408-417`). ~4 lines. A check on restore would be ~4 more. | no | compare-models suites (UNVERIFIED names) |

### Group C: needs a design (8)

| # | Gap | Why it is not a one-field change | Gov. |
|---|---|---|---|
| C1 | WATCHER accepts every step's output by existence, size and filename-keyed content (`agents/watcher_agent.py:290-311`; all manifests `file_exists`) | WATCHER would need an expected hash from the producer. B1/B2/B6 put hashes into `agent_metadata`, which WATCHER could then compare. Design and governed. | **GOV** |
| C2 | WATCHER freshness by mtime, and invalidation by touching mtime (`:971-1003`, `:3076-3083`) | Same carrier as C1: store input hashes with the output and compare them instead of times | **GOV** |
| C3 | WATCHER results file by name, else newest by mtime (`:2735-2760`) | Needs a recorded result path from the step | **GOV** |
| C4 | Hash taken on one open, bytes used from another: Step 6 (`:1097` vs `:1133`), `watcher_loop.py:833` vs `:841`, `e2e_grader.py:316` vs `:320`, `e2e_walk_forward.py:619` vs `:644`, `e2e_build_run_copy.py:260-261`, `stage_release.py:297`, `chapter_13_diagnostics.py:216` | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:51`). The fix is to load from the verified bytes, which is a pattern change per call site. | mixed |
| C5 | Step 3 results directory chosen twice, by mtime (`run_step3_full_scoring.sh:438`) and by name sort (`:505`); result chunks accepted if non-empty JSON (`scripts_coordinator.py:1022-1058`) | Smallest: Phase 5 uses Phase 4's choice (~2 lines). This is the same script the B16 batch is editing, so give it to that batch. The acceptance check is coordinator code. | coordinator class |
| C6 | Optuna resume picks the newest study DB by mtime (`window_optimizer_bayesian.py:726-730`) | A live DB cannot be pinned by hash. It needs an explicit study id. | no |
| C7 | Model checkpoint path falls back to `models_dir/<basename>` by existence (`models/model_factory.py:321-324`; `models/inference_bundle.py:160-163`); the loop picks the first existing name (`agents/watcher_loop.py:861-862`) | B5 detects a wrong file. Removing the fallback changes behaviour. | no / loop |
| C8 | TRSE context accepted unchecked when no dataset is frozen in the process (`trse_context_io.py:256-258`); WATCHER Step 0 freshness trusts path equality (`agents/watcher_agent.py:1123-1124`) | Outside WATCHER only, and a path-equality shortcut. Needs a decision on what "frozen" means outside a run. | partly GOV |

**Counts: A = 13, B = 15 (6 on the test-run path, ★; of the 15, 2 governed, B8 and B13, and 2
contract, B12 and B14), C = 8.** Known and being fixed elsewhere, not counted: the ramdisk
name-only check, B16 and B17.

## 4. Places where a "right file" decision is made by name, existence, size or date

Known, being fixed by other agents (listed only):
- the ramdisk check (`ramdisk_preload.sh:63-72`, `:110`, `:132`; `run_scorer_meta_optimizer.sh:104-105`);
- B16 (`run_step3_full_scoring.sh:149`; `generate_step3_scoring_jobs.py:239-242`, `:324`);
- B17 (`scorer_trial_worker.py:559-562`; `coordinator.py:2603-2614`).

Others:

1. WATCHER output acceptance: existence, size and filename rules (`agents/watcher_agent.py:290-311`, `:163-200`). C1.
2. WATCHER freshness by mtime (`:971-1003`) and invalidation by mtime (`:3076-3083`). C2.
3. WATCHER results file: name, else newest mtime (`:2735-2760`). C3.
4. WATCHER Step 0 freshness: path equality with the frozen path (`:1123-1124`). C8.
5. Dataset case 2: 12-hex prefix from the filename (`miner/dataset_authority.py:540-547`). B13.
6. Coordinator residue and D6.2 identity: frozen sha chosen by path equality (`miner/range_miner_coordinator.py:111-113`; `miner/dataset_authority.py:668-673`; `window_optimizer_integration_final.py:939-940`).
7. Finalizer: prior `_all.npz` by existence (`utils/run_finalizer.py:1335-1339`); root aliases by readlink text (`:1400-1418`).
8. Miner-ledger evidence by existence, size and `(ino, size, mtime_ns)` (`window_optimizer_integration_final.py:1537-1611`).
9. Optuna resume by newest mtime (`window_optimizer_bayesian.py:726-730`). C6.
10. NP2 partition temp files by fixed `/tmp` name (`window_optimizer_integration_final.py:3401-3403`).
11. Step 2 histories by existence (`run_scorer_meta_optimizer.sh:146-151`); window config beside the ramdisk NPZ by existence, else defaults (`scorer_trial_worker.py:290-296`); code push with failures ignored (`run_scorer_meta_optimizer.sh:192-196`).
12. Step 3 results directory by mtime and by name sort (`run_step3_full_scoring.sh:438`, `:505`); results by glob (`:593`); off-mode chunk scp failures ignored (`:386`); Phase 6 checks keys and feature count only (`:720-731`). C5.
13. Step 5: `fingerprint_hash` from the filename (`meta_prediction_optimizer_anti_overfit.py:582-589`); compare-models restore by existence (`:89-93`, `:352`); Step 3 binding record found by name (`utils/step2_config.py:869`).
14. Step 6: `dataset_version_id` from the filename regex (`prediction_generator.py:1280-1283`); checkpoint fallback by basename (C7); retired file by existence (`:1081`).
15. Chapter 13: publication time from the filename stamp (`pool_contract.py:819`, `:833-834`); legacy inputs by existence (`chapter_13_diagnostics.py:83`, `:100`; `chapter_13_orchestrator.py:205`, `:273`, `:1021`, `:1073`; `chapter_13_triggers.py:245`; `chapter_13_acceptance.py:167`, `:676`).
16. Chapter 14: report freshness by mtime fallback (`training_health_check.py:993-998`); family reports by name template (`:831-833`); prune by glob and mtime (`training_diagnostics.py:1896-1910`); sidecar by `isfile` (`why_report_runner.py:185`).
17. Selfplay and dispatch: survivors and candidate by existence (`selfplay_orchestrator.py:664`, `:640-656`; `policy_conditioned_episode.py:152`; `agents/watcher_dispatch.py:215`, `:668`).
18. Loop: ledger "holds records" by size (`agents/watcher_loop.py:490`); model file by the first existing name (`:861-862`).

## 5. Recommended order

The first block covers the gaps on the Step 0-6 test-run path. It touches no governed file, adds
fields only and changes no decision. It can be built after the B16/O-6/B17/ramdisk batch (owner
ruling 2026-12-01: those faults first), or beside it, since it touches different files apart from
C5.

1. **B1 + B2 + B3** (`window_optimizer.py`, ~13 lines). Step 1 records the dataset sha it froze,
   the hash of the TRSE context it read, and the hashes of the two history files it wrote. This is
   the root of everything downstream: Steps 2-5 read those histories.
2. **B4** (`meta_prediction_optimizer_anti_overfit.py`, ~3 lines). Step 5 records the history it
   trained on.
3. **B5 + B6** (`prediction_generator.py`, ~8 lines). Step 6 records and checks the checkpoint
   hash, and records real input paths with hashes.
4. **B8: an owner decision, not code.** Either run the test with binding off and say so in the run
   record (the hashes of Step 2-3 outputs are then absent), or route pin/on through WATCHER first.
   The latter is governed and turns on refusals.
5. **C5 smallest part** (`run_step3_full_scoring.sh:438` vs `:505`): hand it to the B16 batch,
   which already edits that script.
6. After the test run, off the test-run path: B7, B9, B10, B11, B15 (not governed, a few lines
   each).
7. With Beta: B12 and B14 (contract changes) and B13 (governed file).
8. Design, as one plan: C1-C3. WATCHER would compare the hashes B1/B2/B6 put into
   `agent_metadata` instead of sizes and times. C4 already has a record (TODO `:51`). C6-C8 can
   wait.

Total for steps 1-3: about 25-35 lines in 3 files, plus the matching test lines. Nothing in it is a
rewrite. Each addition fills a slot that an existing record already has or nearly has.

## 6. Limits of this survey

- Agents read the code and the lead spot-checked about 15 of the claims (marked "lead
  spot-check"). The rest are the agents' reads and are cited with their file:line.
- Line counts are estimates. Which gates would need to change is UNVERIFIED until a patch exists.
- Not read: telemetry writers, the `results/` sink, miner staging and spool integrity, and live
  files on VM101.
- `utils/step1_search_ledger.open_search` has no caller outside tests (repo grep by the Step 0-1
  agent). WATCHER compares the frozen dataset with a search record (`agents/watcher_agent.py:2477-2487`).
  How that record is written was not traced (UNVERIFIED).
