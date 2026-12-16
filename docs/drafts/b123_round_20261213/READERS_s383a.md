# READERS_s383a — every reader of `optimal_window_config.json` and of the Step 1 settings file

Task s383a, read only (owner 2026-12-15 10:49). Kamrui. Tree: `b1dee15` (main, fetched) with
`~/d3_inputs/package_s382a.diff` applied (sha256 `4b4547cc…6c58`; `git apply` clean, 4 trailing-whitespace
warnings). No tracked file was changed, no pipeline step was run, no GPU was used, nothing was committed or pushed.
One local Python probe was run on CPU (section 5). Line numbers are in this tree (package applied).

## Prior record

**Searches run** (`command grep -rliE` for "read/reader/consumer … optimal_window_config", either order, 80-char gap):
`docs/PROJECT_FILE_CATALOG.md` 0 hits; `docs/TB_RULING_*` 0; `docs/PROPOSAL_*` 0; `docs/CHAPTER_*` 6;
`docs/*_AUDIT.md` 1; `docs/TODO_CONSOLIDATED.md` 1; `docs/BACKLOG.md` 0; `docs/LEADS.md` 0; `docs/exchange/` 2.
`docs/TB_RULING_REQUEST_*` is covered by the `TB_RULING_*` glob.

**Documents found that already record the subject:**
- `docs/TODO_CONSOLIDATED.md:353` row B123: the open question, "do Steps 2-6 read the window fields of
  `optimal_window_config.json`?", and "Step 6 hashes the file as `upstream_config`".
- `docs/exchange/to_beta/X-B123-SETTINGS_R1_ALPHA_REVIEW_REQUEST_step1_published_trial_settings.md:118` (Q7) cites a
  table "Readers of `optimal_window_config.json`" in `READY_s184a.md`. It says no Step 2-6 reader uses a field whose
  meaning changed, that WATCHER decides Step 1 by a file check (`agent_manifests/window_optimizer.json:300`), and
  that the Step 1 context does not change WATCHER's decision. **`READY_s184a.md` was not found** in this tree or
  anywhere under `~` (`find ~ -name READY_s184a.md`), so I could not compare against it.
- `docs/CHAPTER_13_AUDIT.md:53`: `synthetic_draw_injector.py` reads `prng_type`.
- `docs/CHAPTER_3_SCORER_META_OPTIMIZER.md:1285,1419`: the Step 2 worker reads the file beside the NPZ.
- `docs/CHAPTER_5_ML_ARCHITECTURE_OPTIMIZER_v2.md:113`: Step 4 reads it.
- The task brief's own prior record: `scorer_trial_worker.py`, `adaptive_meta_optimizer.py`,
  `chapter_13_orchestrator.py`, `agents/step_runner/metrics_extractor.py`, `watcher_agent.py`, and Step 6.

**Labels for what this report raises:**
| Item | Label |
|---|---|
| Step 2 worker reads `prng_type`, `mod` | ALREADY RECORDED (brief; Chapter 3 :1285) |
| Step 4 reads `best_result`, `all_results` | ALREADY RECORDED (brief). NEW detail: the file carries neither key (section 3, R4) |
| Chapter 13 reads `prng_type`, `seed_start` | ALREADY RECORDED (brief). NEW detail: the file never carries `seed_start` (R6) |
| Step 6 reads `prng_type`, `mod`, hashes the file | ALREADY RECORDED (B123 row); what it reads is NEW (R5) |
| WATCHER needs `window_size` and `offset` to be present | ALREADY RECORDED (brief; R1 Q7) |
| `agents/step_runner/metrics_extractor.py` reads the thresholds and has no caller | NEW (the brief named only `window_size`) |
| `agents/step_runner/manifest_loader.py` thresholds expression | NEW |
| `--config-file` route (`run_with_config`) reads `sessions` and both thresholds, refuses on null | NEW to this list (the d3 package wrote it; its tests cover it) |
| WATCHER Step 1 context and the Ch13 `full` learning loop pass `optimization_score` through, null included | NEW |
| s174 shell launchers print the thresholds | NEW |
| `synthetic_draw_injector.py` reads `prng_type` | ALREADY RECORDED (CHAPTER_13_AUDIT :53) |
| The settings file has one reader | NEW |

Nothing here changes a ruling.

**Not searched:** the host and the other machines (no ssh, as the brief requires), ser8 archives, the private
repository, project files outside the repository, git-ignored run artifacts on VM101 (real
`optimal_window_config.json` files, `logs/`), `docs/` as a source of code readers, and `backups/` (listed but not
traced). Files that are not `.py`, `.sh` or `.json` were covered by grep only.

---

## 1. Flag: readers of `sessions`, `forward_threshold`, `reverse_threshold`, `optimization_score`, `score`, `trial_number`, `study_name`, or any settings-file key

**What the file can actually hold (read from the writer).** In the final file (`window_optimizer.py:1245-1265`,
published branch), the top level carries `sessions` and `optimization_score` from `published_window_fields`
(`window_optimizer_bayesian.py:1553-1560`). It does **not** carry `forward_threshold` or `reverse_threshold`. A null
threshold makes `resolve_directional_threshold` raise (`window_optimizer_integration_final.py`,
`def resolve_directional_threshold`). Then `executed_thresholds` is left out and `agent_metadata.suggested_params`
has no threshold (`window_optimizer.py:1335-1364`). The provisional `in_progress` writes do carry top-level
`forward_threshold` and `reverse_threshold`, which can be null (`window_optimizer_bayesian.py:1573-1575`, used at
`:1609`, `:1651`, `:1699`). Every entry of `published_trials` carries all of `_B123_SETTING_KEYS` except
`execution_counts`: `trial_number`, `study_name`, `score`, `sessions`, the two thresholds, `trial_started_at` and
`settings_study_file_sha256` (`window_optimizer_bayesian.py:1533-1546`).

**Readers found, outside the Step 1 writer itself:**

| # | Reader | Keys | Live? | What a null does |
|---|---|---|---|---|
| F1 | `window_optimizer.py:1636-1694` `_b123_config_for_reuse`, called from `run_with_config` `:1826`, plus the resolver `:1893-1907` and `WindowConfig(...)` `:1911-1915` | top-level `sessions`, `forward_threshold`, `reverse_threshold`, `executed_thresholds.*`, `window_fields_describe`, `published_trials[0].settings_unavailable_reason` | **Only on the `--config-file` CLI route** (`window_optimizer.py:2781-2788`). No WATCHER or manifest caller: `command grep` for `config-file` in `agent_manifests/`, `watcher_policies.json` and `agents/watcher_agent.py` found 0 hits, and the code says so itself at `:1783`. The only scripted caller is the legacy `complete_whitepaper_workflow.py:157`. | **Refuses** with `IncompletePublishedSettingsError` before any coordinator exists. The message names the missing keys and the reason. No sieve runs. Covered by tests in `tests/test_step1_b123_published_trial_config.py` (13 hits for the refusal names). |
| F2 | `agents/contexts/window_optimizer_context.py:96` `get_raw_metrics` | `optimization_score` | Live in WATCHER only for the model-facing context, and **not used for the Step 1 decision in the main pipeline** (see R1). Reached for Step 1 by Chapter 13's `pipeline_rerun` → `dispatch_learning_loop(scope="full")` (`agents/watcher_dispatch.py:610`, `:406-414`). | `.get("optimization_score", 0)` returns **`None`, not 0**, when the key is present and null. Used nowhere in the derived metrics (`utils/metrics_extractor.py:50-86`), the heuristic decision or `get_overall_success`. The distributed config has no `optimization_score` band, so `evaluate_metric` makes no comparison (`agents/contexts/base_agent_context.py:143-151`). The null goes into the model's input as `"optimization_score": null`: `results_summary` (`base_agent_context.py` `to_context_dict`), the bundle's `inputs_summary` (`agents/contexts/bundle_factory.py:660-663`) and `build_step1_prompt` (`agents/prompts/step1_prompt.py:61`, `json.dumps`). **No crash; the heuristic still says proceed** (probe, section 5). What a model does with a null score was not traced (unverified). |
| F3 | `agents/step_runner/metrics_extractor.py:213-216` `extract_step1_metrics` | top-level `forward_threshold`, `reverse_threshold` (also `window_size`, `skip_mode`, `best_score`) | **Dead: no caller found.** `agents.step_runner` is imported by nothing outside its own package (`command grep -rn step_runner` over `.py/.sh/.json`, outside `agents/step_runner/`: 0 hits). Its only user is its own `agents/step_runner/test_step_runner.py`. | Copies the value into a metrics dict. A null stays null; the final file has no top-level thresholds, so they are `None` anyway. |
| F4 | `agents/step_runner/manifest_loader.py:174-178` `_build_default_metrics_config` (expressions `data.get('forward_threshold')` and `data.get('reverse_threshold')`, evaluated by `metrics_extractor.py:125` `safe_eval`) | same as F3 | **Dead**, same package, no caller found. | Same as F3. |
| F5 | `manual_bundle_s174_baseline.sh:74`, `launch_s174_baseline_pool8_25k.sh:282` | top-level `forward_threshold`, `reverse_threshold` (also window keys) | Hand-run s174 launch and bundle scripts. Not on a WATCHER, selfplay or Chapter 13/14 path (by grep, no caller). | Builds a label string `..._FT{..}_RT{..}`. The final file has no top-level thresholds, so the label reads `FT?_RT?` whatever d3 does. A null in a provisional file would print `None`. A label only; nothing decides on it. |

**No reader found** outside `window_optimizer*.py` and its tests for: `score`, `trial_number`, `study_name`,
`trial_started_at`, `settings_study_file_sha256`, `execution_counts`, `published_trials`, `settings_source`,
`settings_unavailable_reason` (F1 reads it only for the refusal text), or `latest_trial` (written at
`window_optimizer.py:1269`, read nowhere). Top-level `sessions` has one reader, F1.

**Plainly: no Step 2, 3, 4, 5 or 6 reader, no selfplay reader and no Chapter 14 reader reads any of the flagged
keys.** The flagged keys are read only by F1 (refuses on null), F2 (passes a null score to a model; no decision
uses it), and F3-F5 (dead or hand-run labels).

## 2. The settings file

Name, from `_b123_settings_paths` (`window_optimizer_bayesian.py:682-687`):
`<output_root>/.s172_accumulator/step1_published_trials/<generation_id>.json`, and its digest
`<output_root>/.s172_accumulator/step1_published_trials_sha256/<generation_id>.json.sha256`
(`PUBLISHED_TRIALS_DIRNAME` and `PUBLISHED_TRIALS_SHA_DIRNAME`, `:344-345`).

| Reader | Live? | What it does |
|---|---|---|
| `window_optimizer_bayesian.py:1292` `_b123_settings_from_file` (reads the file and the sha file, `:1300-1311`) | Called only by `describe_published_generation` `:1508` | Checks the sha256 and returns `_B123_SETTING_KEYS`, or a problem or refusal record |
| `describe_published_generation` `:1474` | Callers: `window_optimizer.py:1229` (final config write) and `window_optimizer_bayesian.py:1567` (`_b123_provisional_fields`, called once per study at `:1609` inside `create_incremental_save_callback`) | Builds `published_trials`. A missing or unproven file gives `settings_source="unavailable"` and null `_B123_SETTING_KEYS` (`:1530-1531`) |
| `published_window_fields` `:1553` | Callers: `window_optimizer.py:1238` and `window_optimizer_bayesian.py:1572` | Top-level `window_size`, `offset`, `skip_min`, `skip_max`, `sessions`, counts, `seed_count`, `test_both_modes`, and `optimization_score` = `newest["score"]` |

Nothing else reads these directories. `command grep` for `step1_published_trials|PUBLISHED_TRIALS_(SHA_)?DIRNAME|_b123_settings_paths|_b123_settings_from_file`
outside `docs/`, `tests/` and `logs/` found 10 hits, all in `window_optimizer_bayesian.py`. Other code that touches
`.s172_accumulator` (`agents/watcher_agent.py:1214-1222`, `utils/step2_input_check.py:60-73`,
`utils/search_horizon.py:203`, `scripts/extract_*_bundle.py`, `convert_survivors_to_binary.py`) reads `current/`
or `generations/` only. `utils/run_finalizer.py:460-470` `_remove_tree` removes only `.tmp-*` staging trees
(read from its docstring; the call sites were not traced).

## 3. Every reader of `optimal_window_config.json`

"Live" means on a path that Steps 2-6, WATCHER, selfplay or Chapter 13/14 run today, with the caller chain named.

| # | Reader | Live? Caller chain | Fields read, and what it does with each |
|---|---|---|---|
| R1 | `agents/watcher_agent.py:3162-3180` `_find_results(1)` | **Live.** `run_pipeline` → `run_step` `:2491` → `:3138` → result returned → `evaluate_results` (`:4388`) | Loads the **whole dict** as Step 1's `results`. Then: (a) `results.get("best_score", results.get("confidence", 0))` for the progress display `:4385`. Neither key is in the file, so the value is 0. (b) `evaluate_results`: the Step 1 manifest has `evaluation_type: file_exists`, with model and heuristic parsing disabled (`agent_manifests/window_optimizer.json:300-302`). So the decision is `evaluate_file_exists(optimal_window_config.json)` (`agents/watcher_agent.py:1705-1760`), which checks only that `window_size` and `offset` are present (`:274`, `:326-332`), and returns. A context is built (`build_full_context`) but not used for this decision. (c) `_try_loopback` reads only `skipped` and `unfinished_loopback`, neither in the file (`:4138-4188`). (d) The pass text does not read results for Step 1 (`_step_pass_message`, health is None). (e) `_step1_stamp_pin_provenance` adds keys and reads none. |
| R1b | `agents/watcher_agent.py:274` `FILE_VALIDATION_CONFIG.json_required_keys["optimal_window_config*.json"]` | Live, via R1(b) | Checks that `window_size` and `offset` are present (presence only; a null would pass). The d3 package never nulls these: they come from the generation (`window_optimizer_bayesian.py:1541`, `**g["window"]`). |
| R1c | `agents/watcher_dispatch.py:358`, then `:406-414` (`build_llm_context`), then `bundle_factory.py:643-663` | **Live when Chapter 13 asks for `pipeline_rerun` or scope `full`** (`watcher_dispatch.py:596-610`), or from the CLI (`agents/watcher_agent.py:5537-5540`). | Whole dict → `WindowOptimizerContext`. `get_overall_success` (the d3 version) uses the counts only; a null count escalates (`window_optimizer_context.py:137-139`). `inputs_summary` gets the key metrics present: `bidirectional_count`, `forward_count`, `reverse_count`, `optimization_score` (F2). With `use_llm` the model decides (`:413-414`); otherwise it falls back to `evaluate_results`, which is R1(b). |
| R2 | `scorer_trial_worker.py:287-304` (Step 2) | **Live.** Step 2 jobs → `scorer_trial_worker.py` (named in `generate_step3_scoring_jobs.py`, `scripts/diagnostics/e2e_step2_local.py`). Reads the file beside the survivors file. | `prng_type` (default `java_lcg`) and `mod` (default 1000). The file never writes `mod`, so it is always 1000. |
| R3 | `agent_manifests/scorer_meta.json:15` (Step 2 `inputs`), `agent_manifests/ml_meta.json:7,13` (Step 4), `agent_manifests/prediction.json:10,18` (Step 6) | Live: `required_inputs` feed `check_output_freshness` (`agents/watcher_agent.py:1376-1408`) | Path only: exists, and its mtime against the step's output. Content is not read. (Step 2's `required_inputs` does not list it; only its `inputs` does.) |
| R4 | `adaptive_meta_optimizer.py:217-300` `WindowOptimizerAnalyzer` (Step 4) | **Live.** `ml_meta.json:26` `--window-results optimal_window_config.json` → `:1175-1176` → `:622-623` | sha256 of the bytes, recorded at `:646-647`. Reads `best_result` (its `bidirectional_count`, `precision`) and `all_results` (each `bidirectional_count`), at `:259-286`. **Neither key is written into the file** (`window_optimizer.py:1245-1431`), so Step 4 always takes its defaults (`optimal` 500, speed and stability 0.5). Unchanged by d3. |
| R5 | `prediction_generator.py:241-258` `PredictionConfig.from_json` (Step 6) | **Live.** `prediction.json` → `prediction_generator.py` | Hashes it as `upstream_config` (`:252`). Reads `prng_type` and `mod`, used only when the Step 6 config's `prng` section has none (`:268-269`). `upstream_config_file` is echoed in `scripts/diagnostics/e2e_vote_harness.py:1404`. |
| R6 | `chapter_13_orchestrator.py:369-375` (S140b write-back) | **Live** on non-sealed Chapter 13 cycles (`:363-389`) | `prng_type` and `seed_start` (else `seed_range_start`, else 0) form `run_id = step1_<prng>_<seed_start>` for `write_downstream_score`. **The file writes neither `seed_start` nor `seed_range_start`** (the top-level keys at `window_optimizer.py:1245-1290` and `**_published`, `window_optimizer_bayesian.py:1548-1550`). So `run_id` is always `step1_<prng>_0`. What that does to the database match was not traced (unverified). Unchanged by d3. |
| R7 | `window_optimizer.py:1294-1314` (merge before the final write) | Live, Step 1 itself | Reads the old file's progress keys only (`status`, `completed_trials`, … `last_trial_value`). None is flagged. |
| R8 | `window_optimizer_bayesian.py:1740-1766` `finalize_incremental_output` | Live, Step 1 itself (`:2531`) | Loads the whole dict, sets `status` and `completed_at`, rewrites it. Reads no field. |
| R9 | `window_optimizer.py:1822-1915` `run_with_config` | `--config-file` only | See F1. Also `window_size`, `offset`, `skip_min`, `skip_max` (`_b123_check_window_fields` `:1535`), `test_both_modes`, `prng_type`. |
| R10 | `synthetic_draw_injector.py:84-125`, `:161-162`, `:230` | Test-mode injection. Called by `run_soak_c.sh` (`:160`, `:287`). `draw_ingestion_daemon.py` only mentions it in help text (`:511`, `:608`). | `prng_type` (required, checked against the registry). `mod_value` and `prng_params` are not in the file, so their defaults apply. |
| R11 | `watcher_agent.py` (top level, not `agents/`) `:122`, `:1317` | No caller found. An older copy of `agents/watcher_agent.py`. | Same as R1 and R1b in the old form (unverified beyond those lines). |
| R12 | `complete_whitepaper_workflow.py:157`, `complete_whitepaper_workflow_with_meta_optimizer*.py:240,354` | No caller found (legacy drivers) | Pass the path to `--config-file` and `--window-results` (R9, R4) |
| R13 | `preflight_check.py:436`, `preflight_check_v1.1.0.py:131` | Preflight (ramdisk file lists) | Path or existence only (`preflight_check.py:768-792`) |
| R14 | `launch_s174.py:1561` | Hand launcher | Copies the file into a bundle |
| R15 | `manual_bundle_s174_baseline.sh:56,74`, `launch_s174_baseline_pool8_25k.sh:282-283` | Hand-run | F5, plus a copy |
| R16 | `run_soak_c.sh:160,287,357`, `s145r1_smoke_tests.sh`, `benchmark_step1_stability*.sh`, `sweep_test.sh`, `s170_run_stability_curve.sh`, `launch_s174_gate_validation.sh`, `launch_tb_step1_ft073_repro.sh`, `gate12_launch.sh:229-231` | Hand-run | Copy, remove, rename or write. No field is read. |
| R17 | `agents/step_runner/metrics_extractor.py`, `manifest_loader.py` | Dead | F3, F4 |
| R18 | `agents/pipeline/pipeline_step_context.py:83,95`, `integration/sieve_integration.py:283`, `integration/metadata_writer.py:527`, `schemas/results_schema_v1.json`, `agents/contexts/bundle_factory.py:98`, `adaptive_meta_optimizer_config.json:4`, `prediction_generator_config.json:47`, `agents/watcher_applied_types.py:124` | — | The name appears only in lists, descriptions or a path type. Content is not read. |
| R19 | `apply_*.py`, `PATCH_*.py`, `surgical_patch_*.py`, `install_watcher_phase1_patch*.sh`, `backups/` | Patch installers and backups; not run | Not traced |

Downstream of the null thresholds: `executed_thresholds` is read only by F1 (`window_optimizer.py:1612-1694`).
`agent_metadata.suggested_params` from a step file is read by no code. Its one reader,
`integration/metadata_writer.py:477` `get_follow_up_info`, has no caller except its own docstring example at `:485`.

**Not found in any Step 3, Step 5, Chapter 14 or selfplay file:** `run_step3_full_scoring.sh`,
`generate_step3_scoring_jobs.py`, `survivor_scorer.py`, `meta_prediction_optimizer_anti_overfit.py`,
`training_health_check.py`, `scripts/diagnostics/e2e_step5_shim.py`, `selfplay_orchestrator.py`,
`selfplay_fold_worker.py`, `agents/walk_forward_gate*.py` and `scripts/diagnostics/e2e_*.py` neither name the file
nor take it as an argument (grep and AST, section 6). `selfplay_orchestrator.py`'s JSON reads are its own config,
candidate and survivor files (`:299`, `:1408`, `:1437`, `:1554`).

## 4. Tests (separate list, not traced)

`command grep -rlE "optimal_window_config|describe_published_generation|published_window_fields|step1_published_trials|PUBLISHED_TRIALS_DIRNAME"`
over `tests/`, `test_*.py` and `agents/step_runner/test_step_runner.py`: 30 files.
`tests/attack_s332a/test_s332a_attack.py`, `tests/fixtures/loop_replay/loop_harness.py`,
`tests/fixtures/run4_launch.sh` (plus three `.txt` fixtures), `tests/phase6/sampler_control_arm.py`,
`tests/test_b106_finalizer_alias_guard.py`, `test_b107_trial_end_flush.py`, `test_b39_s149_no_alias_write.py`,
`test_chapter1_p0_corrections.py`, `test_discovery_boundary.py`, `test_e2e_vote_harness.py`,
`test_gate12_cleantree_admission.py`, `test_grading_code_gates.py`, `test_grading_link.py`,
`test_hash_fields_b7_b9_b10_b11.py`, `test_hash_policy_b1_b6.py`, `test_ll_feature_settings.py`,
`test_s172_d6_2_checkpoint_reconciliation.py`, `test_step0_trse_repair.py`,
`test_step1_b123_published_trial_config.py`, `test_step1_b123_s363a_round.py`, `test_step1_b123_s370a_round.py`,
`test_step1_random_screen.py`, `test_step1_search_record_stage1.py`, `test_step2_recheck_inputs_s109f.py`,
`test_step6_open_items_h2_s5_a6.py`, `test_watcher_b109_loopback.py`, and top-level `test_subphase1.py`.
Top-level `test_watcher_agent.py`, `test_watcher_step1.py`, `test_subphase3.py` and `test_subphase4.py` use
`optimization_score` in made-up results dicts without naming the file. `test_watcher_step1.py:73` reads it.

## 5. Probe (CPU, no pipeline)

`python3` with the torch venv, in this tree: `build_full_context(step=1, results=…, manifest_path="agent_manifests/window_optimizer.json")`
with proven counts (`seed_count` 1e6, forward 120, reverse 110, bidirectional 40), `optimization_score: None` and
`sessions: None`. Output (`~/tmp_s383a/probe.txt`): `get_raw_metrics()["optimization_score"]` is `None`;
`get_unproven_counts()` is `[]`; `get_overall_success()` is `(True, 0.95)`; `get_heuristic_decision()` is
`proceed`; `to_context_dict()["results_summary"]` has `'optimization_score': None`; `build_step1_prompt(...)`
contains `"optimization_score": null`. No exception. This confirms F2: a null score reaches a model and changes no
heuristic. With a null count instead, the d3 package escalates; its own test is
`tests/test_step1_b123_published_trial_config.py:1675`.

## 6. Method: searches run

Note first: the shell's `grep` on this box is a function that runs ugrep with `--ignore-files`, so it skips files
matched by ignore rules. My first pass missed `agent_manifests/`. **Every search below was rerun with
`command grep` (GNU grep);** the counts are from the rerun.

| # | Command (scope: tree root; excluded `.git`, `docs`, `tests`, `logs` unless stated) | Hits |
|---|---|---|
| S1 | `command grep -rIn "optimal_window_config"` | 200 lines |
| S2 | `command grep -rIn -E "window[-_]results\|window_config\|upstream_config\|optimal_config\|owc_\|_owc\|optimal_window"`, minus `optimal_window_config.json` | 100 lines |
| S3 | `command grep -rIn -E "step1_published_trials\|PUBLISHED_TRIALS_(SHA_)?DIRNAME\|_b123_settings_paths\|_b123_settings_from_file"` | 10, all in `window_optimizer_bayesian.py` |
| S4 | `… -E "published_trials\|window_fields_describe\|settings_source\|settings_unavailable_reason\|this_run_contributed_survivors\|published_generation_id"`, excluding `window_optimizer*` | 0 |
| S5 | `… -E "ACCUMULATOR_DIRNAME\|s172_accumulator"`, excluding `window_optimizer_bayesian.py` (also `backups/`) | 30 lines, none under `step1_published_trials` |
| S6 | `… -E "executed_thresholds\|suggested_params"` (`.py`, `.sh`; also `backups/`) | 60 lines; file readers: only `window_optimizer.py:1612-1694` |
| S7 | `… "latest_trial"` | 6, writers only |
| S8 | `… -E "step_runner"` (`.py`, `.sh`, `.json`, outside `agents/step_runner/`) | 0 |
| S9 | `… "config-file"` in `agent_manifests/`, `watcher_policies.json`, `agents/watcher_agent.py`; `window_optimizer.py.*--config-file` everywhere | 0 in WATCHER and manifests; 4 in code (2 patch scripts, 2 usage strings) |
| S10 | `… "dispatch_learning_loop"`, `"bundle_factory\|build_step_awareness_bundle"` | callers listed in R1c |
| S11 | Liveness checks: who names `synthetic_draw_injector`, `pipeline_step_context`, `scorer_trial_worker`, `chapter_13_orchestrator`, and the top-level `watcher_agent.py` | listed in the table rows |
| S12 | Key-count survey (`.py/.sh/.json`, also `backups/`): files reading `optimization_score` 9, `forward_threshold` 63, `reverse_threshold` 62, `sessions` 74, `trial_number` 90, `study_name` 68, `score` 77 | used only to steer S13 |
| A1 | AST (`~/tmp_s383a/scripts/ast_scan.py`; 790 `.py` parsed, 4 syntax errors skipped; excluded `.git`, `docs`, `tests`, `backups`, `logs`): every string constant containing `optimal_window`, `step1_published_trials`, `window_results` or `window-results` | 101 hits in 43 files. **Every one is also in S1 or S2** (`comm -23`: empty) |
| S13 | The same AST pass: every `.get("<k>")`, `.pop("<k>")` and `x["<k>"]` read of the flagged keys plus `published_trials`, `settings_source`, `settings_unavailable_reason`, `window_fields_describe` | 85 files. Each file that does not load this config was checked for where its dict comes from. Spot reads: `database_system.py:505` (Step 1 trial params), `web_dashboard.py:1749` (Optuna `trial.params`), `utils/survivor_volume_estimator.py:150-168` (its own geometry), `utils/search_horizon.py:231-414` (search ledger), `agents/walk_forward_gate.py:878` (its config), `agents/watcher_agent.py:2954` (run params). **None reads this file.** The other 79 were not opened one by one; their dicts are not traced to this file by S1, S2 or A1, but a dict passed in from an untraced caller cannot be ruled out (unverified). |
| S14 | Prior-record doc search | section "Prior record" |

**Not searched or not traced:** files that are not `.py`, `.sh` or `.json` beyond grep; files read through a
path built at run time from parts (no constant holds the name; A1 would miss it); `backups/` and the patch
installers (R19); real config files and logs on VM101, the rigs or ser8; the private repository;
`READY_s184a.md` (not found). The call sites of `utils/run_finalizer._remove_tree` were not traced; its docstring
says `.tmp-*` only.

## 7. In plain words

Steps 2 to 6 read only `prng_type` and `mod` from the file (Steps 2 and 6). Step 6 also hashes it. Step 4 reads
two keys the file never has. Chapter 13 reads `prng_type` and a `seed_start` the file never has. WATCHER's
main-pipeline decision on Step 1 checks only that `window_size` and `offset` are present.

None of these reads `sessions`, the thresholds, `optimization_score`, or any settings-file key.

- **The one live path that does is the `--config-file` replay route** (F1). It refuses cleanly on null.
- **A null `optimization_score`** is passed, as null, to a model in WATCHER's Step 1 context. This happens on
  Chapter 13's `full` learning loop with a model on (F2). No rule or heuristic uses it.
- **The other threshold readers** are dead code or hand-run label scripts (F3-F5).
- **The settings file** is read only by `describe_published_generation` inside Step 1.
