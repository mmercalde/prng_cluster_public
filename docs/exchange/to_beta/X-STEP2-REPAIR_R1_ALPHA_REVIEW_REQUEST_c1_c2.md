# X-STEP2-REPAIR · R1 · REVIEW_REQUEST · Step 2 launcher input binding and collection gate (C1), worker correctness (C2), Step 2 settings wiring Stage 1 (pin, deliver, record) and Stage 2 (feature contract); bundle 2: Stage 3 (settings applied) and the Chapter 6 B3 refit switch

> **DRAFT. NOT SENT.** The lead asks the owner before it goes (lead answers 2026-11-24 10:40 Q5, and 12:15 Q4). The relay has not been run.
> - **One round:** C1, C2, Stage 1 and Stage 2 together (lead 12:15, Q4).
> - **Refreshed 2026-11-24 (second time):** every file under review is a frozen copy in `/home/michael/tfm_worktrees/step2-repair/data/step2_wiring/review_bundle_c1_c2_stage1_2/files/`, with `SHA256SUMS` (sha256 `1bed2435…41b9`) and `diff_vs_41ad509.patch` beside it. It supersedes `review_bundle_c1_c2_stage1/`, which is kept unchanged.
> - **Review the copies, not the live tree.** The live worktree continues with Stage 3 and will differ.
> - **Bundle 2, added 2026-11-24 (lead 14:25, Q4: "add Stage 3 to the same Beta draft as a second bundle"):** Stage 3 (`step2_apply_mode`) and the Chapter 6 B3 refit switch (`nn_refit_mode`), frozen in `/home/michael/tfm_worktrees/step2-repair/data/step2_wiring/review_bundle_stage3_b3/` (`SHA256SUMS` sha256 `b2e54083…ef12`). Beside `files/` it holds `diff_vs_41ad509.patch` and `diff_vs_review_bundle_c1_c2_stage1_2.patch` (2,663 lines: only what changed since bundle 1). Bundle 1 is unchanged. Bundle 2 is described in its own sections below and asked about in questions 21–26.

## Prior record

**Searches run** (worktree `/home/michael/tfm_worktrees/step2-repair` at `41ad509`, 2026-11-22; `/bin/grep -n -E -i`, then the hits read):
- **Scope:** `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.
- **Patterns:**
  - `F5\b|N1\b|UnboundLocal|sm_arr`
  - `F14|allow_fallback`
  - `F6\b|dead local|tw_size|LAMBDA_SIZE|IR_WEIGHT|F3\b`
  - `auto.?conversion|convert_survivors_to_binary|run_scorer_meta_optimizer`
  - `D3\.0-B`
  - `collect_scorer_results|F10\b`
  - `ramdisk.*(stale|existence|already loaded)|verify_ramdisk_files`
  - `scorer_trial_worker` (in `docs/exchange/`; no hit).
- Full search tables: `docs/drafts/step2_repair_v1/READY_C2.md` and `READY_C1.md`, Prior record.

**Documents that decide or record the subject:**

| Document | What it settles |
|---|---|
| `docs/CHAPTER_3_ALIGNMENT_AUDIT.md` F1 `:36-55`, F2 `:57-85`, F3 `:1047`, F5 `:134-161`, F6 `:163-189`, F10 `:257-275`, F11 `:277-296`, F14 `:329-340`; N1 `:1085-1086` | The defects repaired here |
| `docs/BACKLOG.md` §12 `:250-285` | D3.0-B OPEN (your ruling, 2026-08-02): "Do not invoke the legacy converter until D3.0-B closes" |
| `docs/PROPOSAL_NPZ_Auto_Conversion_Step2.md` | The deleted block's design; the old script's header says "Team Beta Approved: January 19, 2026" |
| `docs/CHAPTER_3_SCORER_META_OPTIMIZER.md` §17 B1, B3, §18 | The repair list |
| `docs/drafts/PLAN_STEP2_REPAIR_20261122.md` (in worktree `pwc-offset`) §1, §3 C1 and C2 | The plan these changes implement |
| Owner rulings 2026-11-22 18:22 and 18:28 (`~/distributed_prng_analysis/logs/skipsw_session/OWNER_RULING_step2_O1_20261122.txt`, `…_O2_…`) | Step 2's tuned settings are to be wired into Steps 3 and 5, and nothing is removed. The v4.3 objective stays |

**Labels:**

| Item | Label |
|---|---|
| C2: F5/N1 fix, F14, F3 docstrings | ALREADY RECORDED (audit), implemented here. The F6 locals are KEPT on the owner word 2026-11-22 (`~/distributed_prng_analysis/logs/skipsw_session/OWNER_NOTE_step2_v42_terms_20261122.txt`) |
| C1: deleting the auto-conversion block (F1, F2) | ALREADY RECORDED. It **removes a block you approved on 2026-01-19**. It does **not** close D3.0-B: the converter is unchanged |
| C1: F10 count gate, with study binding | ALREADY RECORDED (F10). The binding by trial number and params is NEW |
| C1: localhost ramdisk copy bound to `artifact_sha256` | NEW as a check. The stale-data risk is recorded (`docs/PROPOSAL_Unified_Ramdisk_Steps_3_and_5_v1_1.md:129`, `:258`) |
| A 0-row generation passes the input check and would exit 0 | NEW, measured (Q7) |
| Stage 1 (pin, deliver, record) | ALREADY RECORDED: owner O1 2026-11-22 and the four-stage plan (19:28), your X-STEP2-WIRING R1 §4; brief `~/tfm_worktrees/pwc-offset/docs/drafts/step2_wiring_v1/BRIEF_STAGE1_STAGE2.md` §1. Full prior record: `READY_STEP2_WIRING_20261124.md` |
| Stage 2 (feature contract) | ALREADY RECORDED: system map P0-A / P0-B (`TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:247-253`), OPEN in `docs/TODO_CONSOLIDATED.md:61-62`, `:160-161`; brief §2. Built here for the Step 3→5→6 path only. Full prior record: `READY_STEP2_WIRING_STAGE2_20261124.md` |
| Stage 3 (settings applied, bundle 2) | ALREADY RECORDED: owner O1 2026-11-22 "wire them", the four-stage plan (19:28), brief §4 Stage 3; lead 2026-11-24 12:15 "NEXT, Stage 3". Full prior record: `READY_STEP2_WIRING_STAGE3_20261124.md` |
| B3 refit switch (bundle 2) | ALREADY RECORDED: `docs/CHAPTER_6_AUDIT.md` B3 `:195-207`; `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:792`, `:1258`. The switch itself is NEW (lead 2026-11-24 14:25 Q1). Prior record: `READY_STEP2_B3_SWITCH_20261124.md` |
| Changes a ruling | None. The objective is unchanged, no search dimension is removed, and no survivor is filtered |

**Not searched:** the ser8 archives, the private repository, project files outside the repository, and the rig trees.

---

```
id / round      X-STEP2-REPAIR / R1
type            REVIEW_REQUEST
from / to       Team Alpha (Claude Code session, agent 3)  ->  Team Beta (Codex)
date            2026-11-22
review class    BEFORE-COMMIT: worker code (scorer_trial_worker.py, full_scoring_worker.py), the Step 2
                and Step 3 launch paths; the Step 5/6 training and inference contract (Stage 2)
base_commit     41ad5091ee182a072b6c3610fb0c05196b8e6d23  (41ad509)
plan            ~/tfm_worktrees/pwc-offset/docs/drafts/PLAN_STEP2_REPAIR_20261122.md §3 C1, C2
```

**The files under review are frozen copies** under `/home/michael/tfm_worktrees/step2-repair/data/step2_wiring/review_bundle_c1_c2_stage1_2/files/`. The worktree branch `step2-repair` sits at WIP `8b18486`, the lead's snapshot of C1 and C2; the base for comparison is `41ad509`.

| File (path inside `files/`) | Status | sha256 |
|---|---|---|
| `scorer_trial_worker.py` | modified (C2, revision 2) | `eb6148e2610a04574af0f90dff6a5fa8d03c30a566677d87f788620bc8cfbecf` |
| `run_scorer_meta_optimizer.sh` | modified (C1 revision 2 + Stage 1 producer, behind `--step2-config-mode`, default off) | `d08e74309aadd33c9fb69283c22dfaf182b3fa9b826c00290d407a2069a38bf6` |
| `utils/step2_input_check.py` | new (C1) | `05c7f121aa77d6372431bfdbbf8d464aaf0f6d46011eaae19f2a75f15f40930e` |
| `utils/step2_config.py` | new (Stage 1) | `429b72504e31117c0b3482004e6142a454576db526d34d07809957fa121a3fc9` |
| `utils/feature_contract.py` | new (Stage 2) | `23d98c6db9dc5b3d9cb3add6ee0a07f0789a7da15961f253ac0be473689d557a` |
| `generate_step3_scoring_jobs.py` | modified (Stage 1, Stage 2) | `9ab48590881a8eb9dafc6c80584d359fe29bcbcf1482bc716abf1c49e3551eb3` |
| `full_scoring_worker.py` | modified (Stage 1, Stage 2) | `01a70091d6fdaf77403666f1d6a00f5ece5dae9ad5a0dd34baf31457b75da6b5` |
| `meta_prediction_optimizer_anti_overfit.py` | modified (Stage 1, Stage 2) | `10a501ec2809df1552b276f46571e9d5c9d9486c0fc494b125d5bc1610a8d182` |
| `prediction_generator.py` | modified (Stage 2) | `6936659619bfb4571c1dddad8a4ba31d4d7fbe68092394e29e606c591d8b5698` |
| `survivor_scorer.py` | modified (Stage 2: the batch metadata list hoisted to `BATCH_METADATA_FIELDS`, same 18 names, same order) | `b1d945611373a275beb8023bb452619a0f8d835f0100033d89c76a6c5d05374d` |
| `run_step3_full_scoring.sh` | modified (Stage 1, Stage 2) | `4ae6f7c2547df3996fbfdfd4420557bc8e63a14fa7de5dba25425301dfa1c7aa` |
| `tests/test_step2_worker_c2.py` | new (C2; base = merge-base, not HEAD) | `1ed7ba67101d628ac6425fe8b69927c564bbf6f75045ab2466f85d439f53e2fa` |
| `tests/test_step2_launcher_c1.py` | new (C1; plus the Stage 1 off/pin file-list case; pins `LD_LIBRARY_PATH` in the launcher env, see Q20) | `1c91f49b612f494295414af8004d53a6086261f5c637e2d01ca18a64e8cce4f5` |
| `tests/test_step2_wiring_stage1.py` | new (Stage 1) | `367da187bba7629deab269c6544bd60e2343711f4056e2e8d67f8f1030449fbe` |
| `tests/test_step2_wiring_stage2.py` | new (Stage 2) | `670028c20bb9ab569c3f61e089df2c977debc8f9d7a42af2304dd79a146baf8c` |
| `scripts/diagnostics/step2_parity_compare.py` | new (C2 evidence tool) | `c389ad944440cbe4080f89f50ce26c086eda0d019b16b6bdf76a59163a0b6041` |
| `scripts/diagnostics/step2_diagnostic_harness_selftest.py` | changed check C, new check C2 | `0c95935e92909a2758f3c5973301da889abc3009ae727c7f193ae9f853c7d22b` |
| `registry_drafts/*` (beside `files/`) | DRAFT diffs for hand-landed files (`agents/registry/parameter_registry.py`, `agent_manifests/full_scoring.json`, `reinforcement.json`, `prediction.json`), both switches; not applied | see its `SHA256SUMS` |

- **Context, not for landing review:** `scripts/diagnostics/step2_diagnostic_harness.py` (unchanged, `ca642042…d4dc`).
- **The reports:** `docs/drafts/step2_repair_v1/READY_C2.md`, `READY_C1.md`, `READY_STEP2_WIRING_20261124.md` (Stage 1) and `READY_STEP2_WIRING_STAGE2_20261124.md` (Stage 2).
- **Evidence:** `data/step2_c2/` (parity runs, comparator logs, the C2 test log) and `data/step2_c1/` (the C1 diff and test log).

**How to check** (CPU only; no GPU, rig, network, `/dev/shm` or main-tree write). Run each from the worktree, one at a time, with `source ~/venvs/torch/bin/activate`:

```
taskset -c 6,7 nice -n 15 python3 -B -u tests/test_step2_worker_c2.py       # 10 gates, 10 mutants
taskset -c 6,7 nice -n 15 python3 -B -u tests/test_step2_launcher_c1.py     # 17 cases, 13 mutants
taskset -c 6,7 nice -n 15 python3 -B -u tests/test_step2_wiring_stage1.py   # 16 gates, 17 mutants
taskset -c 6,7 nice -n 15 python3 -B -u tests/test_step2_wiring_stage2.py   # 16 gates, 20 mutants
python3 -B -u scripts/diagnostics/step2_parity_compare.py data/step2_c2/before_seed0 data/step2_c2/after_v2_locals_kept_seed0
```

**Notes on running them:**
- The launcher test copies run H's published generation from `~/skipsw_run_thr3030`. It reads that tree and never writes it.
- The two harness runs (100 trials each, about 18 s, peak RSS 83 MB) are already recorded. Re-running them needs new `--out-dir` paths.

## What changed, in one paragraph each

**C2, `scorer_trial_worker.py`:**
- **F5/N1:** `run_trial` now assigns `sm_arr` in the not-sampled branch (`:386`). Before, every trial raised `UnboundLocalError` when rows ≤ `sample_size`.
- **F14:** `load_data` calls `load_survivors(…, allow_fallback=False)` and raises `ValueError` if the format is not `npz`, before the module cache is set (`:181-189`).
- **F6, owner word 2026-11-22:** the seven locals the v4.3 objective does not read (`bc_arr`, `ir_arr`, `fwd_arr`, `rev_arr`, `tw_size`, `LAMBDA_SIZE`, `IR_WEIGHT`) are **kept**, byte-identical to HEAD, under an owner comment line. A first revision removed them; the owner asked to keep them as the record of how the sieve match data were meant to be used.
- **F3:** the docstrings say v4.3 and state the formula as implemented. HEAD's v4.2 block is retained verbatim under a HISTORICAL v4.2 heading.
- **Parity:** on run H's NPZ (12,156 rows, `3f6a884d…82d0`), 100 seeded trials before and after are identical. 100 of 100 objectives match by `float.hex` and 100 of 100 masks match byte for byte. A doctored copy (one objective +1 ulp, one mask bit) is reported as different.

**C1, `run_scorer_meta_optimizer.sh`:**
- **Deleted:** the auto-conversion block, including the converter call, the `mv` over the alias, the NPZ `scp` to rigs, and the `-f` / `-nt` triggers.
- **Before any side effect,** `utils/step2_input_check.py` must accept the tree, or the run exits 3. It requires:
  - the alias is the finalizer's symlink;
  - the current pointer passes `run_finalizer._validate_current_pointer`;
  - the alias resolves to the generation's NPZ;
  - `sha256(NPZ) == artifact_sha256`.
- **After preload,** the localhost ramdisk copy must have the same sha256, or the run exits 3.
- **`TRIALS`** must be a positive integer, or the run exits 2. The venv activation and argument parsing moved to the top.
- **The collector:**
  - calls `collect_scorer_results(TRIALS)`;
  - requires at least `--min-collected N` accepted trials (default `TRIALS`; a value outside `[1, TRIALS]` exits 2), per the owner direction of 2026-11-22 that thresholds stay configurable;
  - accepts a result only if its `trial_id` is a trial of this study, in range, with `optuna_trial_number == trial_id` and params equal to the study trial's params;
  - exits 4, writing no `optimal_scorer_config.json`, if trials are missing, foreign or duplicated, or if none is finite;
  - otherwise writes the config atomically, with the same content as before.
- **Unchanged:** the rig code push (`scp` to three hardcoded IPs), the broken `--legacy-scoring` branch (F11), and `SAMPLE_SIZE`.
- **Known shortcuts and hard-codes are anchored `TODO(step2-e2e)` lines,** listed in `READY_C1.md` §5.2 (T1–T11).

**Stage 1, the Step 2 settings wiring (owner O1 2026-11-22, "wire them"; your X-STEP2-WIRING R1 order):**
- **One declared switch, `step2_config_mode` (`off` default | `pin`),** on the Step 2 launcher, the Step 3 launcher and job generator, and Step 5. With `off` nothing new runs or is written. That is tested byte-identical against `41ad509`: Step 3 jobs and chunks, worker output, Step 5 child argv and `data_context`. A Step 2 off run writes exactly the pin run's file list minus the pin.
- **With `pin`:**
  - Step 2 writes `optimal_scorer_config.pin.json` beside the unchanged flat config. It binds the config's bytes, the 11 values, Step 2's declared ranges (read from `define_search_space`), the study, and the survivor NPZ identity.
  - The Step 3 generator refuses a config not pinned to its `--survivors` and gives every job one JSON argument with the 7 scorer settings.
  - The worker records them on every row (`applied: false`; the scorer is still built with defaults).
  - Phase 6b checks every scored row.
  - Step 5 refuses rows from another Step 2 config before fitting and records the pin and the 4 NN settings in `data_context`, hence in every sidecar. `fingerprint_hash` is unchanged.
- **Nothing is applied yet:** that is Stage 3, after the Stage 2 contract.

**Stage 2, the feature contract (brief §2; system map P0-A items 1, 2, 4, 6 and P0-B item 2, this path only):**
- **One declared switch, `feature_contract_mode` (`off` default | `strict`),** on the Step 3 launcher, generator and worker, Step 5 and Step 6. Off is tested byte-identical against `41ad509`: worker output on the batch, fallback and no-holdout paths, generator jobs and chunks, Step 5 child argv, `data_context` and Optuna study name, and Step 6's pool on a survivor missing a feature and on a scaler of the wrong width.
- **The contract** (`utils/feature_contract.py`, `feature_contract/1`): the row feature names in order, the scorer's effective settings, and `sha256` over both. A settings change that keeps every name still changes the hash. Model inputs are derived (`sorted(names - exclude)`, Step 5's rule), never stored twice.
- **With `strict`:**
  - Step 3: every row carries `metadata.feature_settings`. A label exception fails the chunk instead of writing 0.0. No holdout writes `holdout_quality: null` with a reason. The sequential fallback merges the batch path's 18 metadata fields instead of six (F-PARITY). After aggregation, Phase 6c checks every row and writes `survivors_with_scores.contract.json`.
  - Step 5: before any fitting, rows that do not match the contract exactly, or lack a finite target, exit 1. The contract goes into `data_context` (hence the sidecar), and the Optuna study is keyed `fc<hash8>`; a guard raises if the name lacks it.
  - Step 6: a sidecar without a matching contract, a survivor missing a model feature, and an NN scaler of the wrong width are refused instead of zero-filled or skipped.
- **Not built:** the label recipe (W1, owner), Step 6 reading Step 3's scored rows (W2, owner), and P0-A items 3 and 5. Under strict, today's Step 6 integer-survivor path is refused (TODO #10).

**Bundle 2. Stage 3, the settings applied (`utils/step2_apply.py`):**
- **One declared switch, `step2_apply_mode` (`off` default | `apply`),** on the Step 3 launcher, generator and worker, and Step 5. `apply` requires `step2_config_mode pin` and `feature_contract_mode strict`; each step checks before any work. Off is tested byte-identical against `41ad509`, and pin + strict with apply off against bundle 1's copies.
- **Step 3:** the training scorer is built with the 7 Step 2 settings. The label (`holdout_quality`, `holdout_features`) is still computed by a default-settings scorer, so it is exactly today's (W1 is the owner's). Rows record `applied: true`, `label_scorer: "default"`; Phase 6b checks it.
- **Step 5, `neural_net` only:** the 4 NN settings are one declared candidate, scored by the same objective on the same folds, outside the Optuna study (never enqueued, so a resume never holds it twice). It wins only if strictly higher (`CANDIDATE_WINS_ON_TIE = False`); `epochs` and patience are the trainer's defaults (`CANDIDATE_LEAVES_TO_TRAINER`). The refit trains the winner. A WATCHER `--dropout` overrides the candidate's dropout in the trainer; it is recorded, not refused (TODO #16). Tree models are unchanged and record that.
- **Guards, every mode:** Step 5 outside strict refuses rows with `applied: true`; Step 6 for integer survivors refuses a sidecar whose contract settings differ from its own scorer's.
- **Measured effect per setting** (real scorer, CPU): `residue_mod_1/2/3` rename and recompute 3 features each; the two temporal settings move only `temporal_stability_*`; `min_confidence_threshold` moves only `confidence`; `max_offset` moves nothing; the NN settings act in Step 5 only, `batch_size` only on the mini-batch path.

**Bundle 2. The Chapter 6 B3 refit switch (`utils/nn_refit.py`):**
- **The defect** (`docs/CHAPTER_6_AUDIT.md` B3): after the study, `best_config = dict(study.best_trial.params)` holds the flat keys (`n_layers`, `layer_i`, `patience`); the trainer reads `hidden_layers` and `early_stopping_patience`, so the final NN is the default `[256, 128, 64]`.
- **One declared switch, `nn_refit_mode` (`off` default | `best_trial`),** Step 5 only, independent of the Step 2 switches. `best_trial` rebuilds the refit config through `_sample_hyperparameters(FixedTrial(best.params))`, the same function as Stage 3's native-winner refit. It acts on `neural_net` on the Optuna path only; tree models are unchanged and record that; with `apply` on, apply decides and the record says so. Children of `--compare-models` carry it.
- **Off is byte-identical to `41ad509`:** child argv, the NN and tree refit calls, `optuna_info`, `data_context`. With `best_trial`, a real CPU refit through `train_single_trial.py` saved a checkpoint whose `hidden_layers` equal the best trial's scored config and the sidecar record; with `off` the checkpoint is `[256, 128, 64]` as today.

Allowed answers per question: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`, then ` — ` and one sentence why) · `SUGGESTION` · `NEEDS EVIDENCE`. Please weigh each against how Step 2 actually runs on this system today:
- VM101 plus three rigs;
- the rigs currently booted into Proxmox, so the bare-metal addresses in `distributed_config.json` are unreachable;
- WATCHER launching the script from the tree root;
- one Step 2 run at a time.

## Questions

1. **F1 / F2.** After C1, does any path reached from `run_scorer_meta_optimizer.sh` still invoke `convert_survivors_to_binary.py`, or write, rename or `scp` anything at `bidirectional_survivors_binary.npz`? Is it right that C1 leaves D3.0-B's status unchanged (OPEN)?
   — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
2. **Input binding.** Do the five conditions in `utils/step2_input_check.py` ensure that the localhost trials of a realistic run score exactly the published generation's bytes? Is there a realistic tree, produced by the finalizer as used here, that the check wrongly **refuses**? For example, an older sidecar schema, or a tree whose `current` was published by an earlier finalizer version.
   — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
3. **Reuse of private finalizer functions.** The check imports `_validate_current_pointer`, `_read_sidecar` and `_sha256_file` from `utils/run_finalizer.py`, rather than restating them. Acceptable, or should the finalizer expose a public read-only verifier first?
   — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
4. **Ramdisk copies.** Only the localhost copy is bound. A rig's `/dev/shm/prng/step2` copy is still trusted on existence alone (`ramdisk_preload.sh:132-135`). With the rigs as they are today, is the unbound remote copy LIVE or THEORETICAL? And is it acceptable to leave it to the fleet change (plan C3)?
   — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
5. **Collection gate.** Results are bound to the study by trial number and params; foreign or duplicate results, or a shortfall, fail the run.
   - Is the `--min-collected` default (all trials) right for a realistic run?
   - Is there a legitimate run on this system that now fails? For example, a job that `scripts_coordinator.py` retried on a second node, leaving the same trial's result on two nodes.
   - Is there a broken run that still passes?
   — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
6. **WATCHER interaction.** The step now exits 2, 3 or 4 where it used to exit 0 or 1. The `b6cb789` failure authority makes a non-zero exit a step failure, even if an old `optimal_scorer_config.json` is present; K-OLD-CONFIG shows the shell leaves that file alone. Does anything in WATCHER or the manifest (`agent_manifests/scorer_meta.json`) depend on the old exit codes, the removed output lines, or the old order (venv activation after preload)?
   — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
7. **Degenerate success.** The main tree's current generation is valid and has 0 rows. After C2, every trial on it would score the reject value −1.0, which is finite, so Step 2 would exit 0 and write a config. Should Step 2 fail on `row_count == 0`, or on a study whose every trial was rejected? Neither was added, because that is the owner's decision. Your opinion is asked.
   — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
8. **C2 behaviour.**
   - Beyond the two stated changes (rows ≤ `sample_size` now scores; non-NPZ input is refused), does C2 change any value a realistic run produces?
   - Is the parity evidence enough, given that it covers only the sampling branch? The F5 branch rests on unit tests and the self-test.
   - Does refusing JSON break any caller that exists today? The shell passes the NPZ (`run_scorer_meta_optimizer.sh`), and the jobs point at `/dev/shm/prng/step2/bidirectional_survivors_binary.npz` (`generate_scorer_jobs.py:31-36`, `:126`).
   — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
9. **The tests.** Do the cases and mutants test behaviour, not assignment? Name any case or mutant that should exist and does not. Note especially that MS2 (main check skipped) was killed only by the "nothing preloaded before a refusal" assertion, because the ramdisk-copy check also refused the tampered NPZ.
   — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
10. **Scope left out.** C1 does not delete the rig code push (plan F9(a)) or fix F11, pending the lead's decision. Does leaving either in place make C1 unsafe to land on its own?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
11. **Missed records.** Is there any governing record this work missed?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`

12. **Stage 1, off = today.** Is any path reached with `step2_config_mode` off (the default) different from `41ad509` in a way the off gates miss: files written, argv, row content, sidecar?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
13. **Stage 1, the pin.** Is the pin sound as a separate file? It binds the config bytes, the values, the ranges in force when it was made, the study and the NPZ. Is judging a value by its own recorded ranges, and only reporting a changed current range, the right rule? The histories are recorded but not bound (TODO #6).
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
14. **Stage 1, delivery.** One canonical JSON argument per Step 3 job (no spaces; own `settings_digest`), carried by `scripts_coordinator.py`'s quoted heredoc and `distributed_worker.py`'s list `Popen`: read, not executed on a rig. Is that transport safe on this fleet today?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
15. **Stage 1, landing order.** Code first, then the manifest drafts: once the manifests carry `step2_config_mode: off`, WATCHER passes `--step2-config-mode off`, and Step 5's argparse rejects unknown arguments. Anything else that must be ordered?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`

16. **Stage 2, off = today.** Is any path reached with `feature_contract_mode` off different from `41ad509` in a way the off gates miss? In particular the `survivor_scorer.py` hoist and the new Step 6 instance attribute (not a `PredictionConfig` field).
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
17. **Stage 2, the contract.** Is names-in-order plus effective settings the right identity? Is deriving model inputs from the consumer's exclude list (Step 5's call site; the sidecar's `feature_schema.excluded_features`) sound, rather than storing a second list?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
18. **Stage 2, the label under strict.** A label exception now fails the chunk, and a run without holdout writes `null` with a reason, which Step 5 then refuses. The owner's lead confirmed this ("must not train on a made-up 0.0"). Does anything on this system today rely on the 0.0?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
19. **Stage 2, Step 6.** Under strict Step 6 refuses its own integer-survivor path, so a strict pool needs W2 (Step 6 reading Step 3's scored rows). Is refusing better than a strict mode that exempts that path?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`
20. **Launcher environment (fact, measured 2026-11-24).** With `LD_LIBRARY_PATH` unset, `source ~/venvs/torch/bin/activate` fails under `set -u` (`activate:70`, "unbound variable"). The Step 2 launcher runs `set -euo pipefail` then sources it; `41ad509` does the same (`:9`, `:166`), so C1 did not introduce it. A login shell sets it (`~/.bashrc:121`). The C1 suite now pins it in the launcher's env. Can WATCHER or `nohup` start the launcher without it on this system?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`

21. **Bundle 2, off = today.** Is any path reached with `step2_apply_mode` off, or `nn_refit_mode` off, different from `41ad509` (or, for pin + strict, from bundle 1) in a way the off gates miss?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`

22. **Stage 3, the label.** Under apply the training features follow the Step 2 settings and the label does not. The label recipe reads `residue_8/125/1000_*` by name, so an applied label would move (by up to 0.094 here). Is a default-settings label scorer a sound interim, pending the owner's W1?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`

23. **Stage 3, the candidate.** One candidate outside the study, scored on the same folds, strict win, trainer-default `epochs` and patience, CLI dropout recorded not refused. Is any of these unsafe for the comparison it feeds?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`

24. **Stage 3, the guards.** Step 5 refuses applied rows outside strict; Step 6 refuses a sidecar trained on other scorer settings. Both are silent on today's data. Is there a path that bypasses either?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`

25. **B3 switch.** Is `_sample_hyperparameters(FixedTrial(best.params))` the right rebuild (the audit's own suggestion), and is leaving tree models and the in-process comparison path untouched right? CatBoost's B4 is a separate defect and is not touched.
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`

26. **Bundle 2, landing order.** Code first with all defaults off, then the drafts (`registry_drafts/`, which add `step2_apply_mode` and `nn_refit_mode`), then the owner flips pin, strict, apply, and `nn_refit_mode` separately. Anything else that must be ordered?
    — `NO OBJECTION` · `OBJECTION` · `SUGGESTION` · `NEEDS EVIDENCE`

**Bundle 2 files** (paths inside `review_bundle_stage3_b3/files/`; the bundle holds every bundle-1 file, the ones not listed are byte-identical to bundle 1):

| File | Status | sha256 |
|---|---|---|
| `utils/step2_apply.py` | new (Stage 3) | `de3834cdb359b140c8d60d99c7517c57cee612e28734a8f83f2cd75254451ccf` |
| `utils/nn_refit.py` | new (B3 switch) | `7847c4333fd521424fcca45b509f01b60eb6b1e889d2a49ffa8bef96dc77ad46` |
| `meta_prediction_optimizer_anti_overfit.py` | modified (Stage 3, B3 switch) | `1388f04dfd47ee6a450a216c627a3757eea70218a07e3da22689c0936207d250` |
| `full_scoring_worker.py` | modified (Stage 3) | `b24bf0c819753e09990b5dff89279c45cd9f35a415133562c62d90c869e629c2` |
| `generate_step3_scoring_jobs.py` | modified (Stage 3) | `fe10358b42fc771c61148b8b31581a4b6ee4ce771f3f1f59f3768249cae60c06` |
| `run_step3_full_scoring.sh` | modified (Stage 3) | `17b2e421cd1e15be62c6dce7d1664cfac5cc7f7aa94e746ba2c295052a9867a1` |
| `prediction_generator.py` | modified (Stage 3 guard) | `cb01bfffb99b51dd5effb3902ffd57ff25bec80683bcb5e66b47ec64030d3276` |
| `utils/step2_config.py` | modified (`applied`, `--expect-applied`) | `280839442f0e7f71133ccca25ae506f0a98d61dd1843bccf2f1b2384ce79598d` |
| `tests/test_step2_wiring_stage3.py` | new (Stage 3) | `f7e3e76b3aac41a913a42b750ad3ba1d0aa72dd0f8695bb3f5689c2bc4351c64` |
| `tests/test_step2_b3_switch.py` | new (B3 switch) | `f50c45bf304a255d5619531e553174f89bc2532472ba8384969a90f9a13b3ac8` |
| `tests/test_step2_wiring_stage1.py` | modified (W6 re-anchored, same mutation) | `e0f5fca8381ffe8d9b03df482fb964800b67d7b27ba09c0b9ece62abcfdcb24d` |
| `data/step2_wiring/build_registry_drafts.py`, `build_review_bundle.py` | the draft and bundle builders (context) | `0fca3b2a…eaece`, `b0b3de74…e72b2` |
| `registry_drafts/*` | DRAFT diffs for hand-landed files, all four switches; not applied | `SHA256SUMS` `3c233e2f…f579` |

```
taskset -c 6,7 nice -n 15 python3 -B -u tests/test_step2_wiring_stage3.py   # 16 gates, 24 mutants (two torch CPU subprocesses)
taskset -c 6,7 nice -n 15 python3 -B -u tests/test_step2_b3_switch.py       # 6 gates, 12 mutants (torch CPU subprocesses)
```

**Yardstick:** neither change produces or claims a hit-rate result. Step 2 output is a parameter set. Only pools scored on unseen draws against `k/1000` settle value.
