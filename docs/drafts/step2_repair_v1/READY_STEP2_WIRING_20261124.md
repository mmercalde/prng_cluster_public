# READY: Step 2 settings wiring, Stage 1, behind a switch that defaults to today (2026-11-24)

## Plain summary

1. **Null first.** Nothing here changes what any step computes or ranks. With the switch off, which is the default everywhere, Steps 3 and 5 are byte-identical to `41ad509`:
   - **Step 3 job generator:** 3 of 3 runs give byte-identical jobs and chunk files.
   - **Step 3 worker:** byte-identical output.
   - **Step 5:** byte-identical compare-models child argv (4 of 4) and `data_context`.

   No hit-rate effect is possible from this stage, and none is claimed.
2. **What was built.** One declared setting, `step2_config_mode`, with values `off` (default) and `pin`.
   - With `pin`, Step 2 writes a pin file beside its unchanged config. The pin binds the config to the Step 2 study and to the survivor NPZ Step 2 actually read.
   - **Step 3** refuses a config that is not pinned to the NPZ it is about to score. It hands each job the seven scorer settings as one JSON argument, records them on every scored row, and checks every row after aggregation.
   - **Step 5** refuses scored rows from any other Step 2 config before fitting, and records the pin with the four NN settings in `data_context`, so it reaches every sidecar.
   - **Nothing is applied.** Every record says `applied: false`, and the scorer is still built with its defaults (mutant W11 proves the test would catch an early apply).
3. **Where the settings go today (design, §1):**
   - **Step 3 reads 2 of 11:** `prng_type` and `mod`. Both are absent from Step 2's output, so all 11 tuned values are dropped (`generate_step3_scoring_jobs.py:201-209`; `full_scoring_worker.py:344`).
   - **Step 5 reads 0 of 11:** no Step 5 file reads `optimal_scorer_config.json`.
   - **After Stage 1:** with `pin`, all 11 values are delivered and recorded (7 in Step 3, 4 in Step 5) and none is applied yet.
4. **Tests:**
   - `tests/test_step2_wiring_stage1.py`: 16 of 16 gates and 17 of 17 mutants, each killed by its credited assertion. 10.2–11.6 s wall, peak RSS 143 MB, cores 6–7, niced, one subprocess at a time.
   - **Regressions:** C1 still 15/10, C2 still 10/10, `test_prng_encoding.py` still 8/8.
5. **Registry and manifests: draft diffs only, not applied.**
   - `step2_config_mode` is added as a `ParameterSpec` CHOICE `["off","pin"]`, default `off`, for Step 3 and Step 5, plus `default_params` and `parameter_bounds` entries in `full_scoring.json` and `reinforcement.json`.
   - The patched copies validate with the repo's own Pydantic models.
   - **Landing order matters:** code first, manifests second. Once the manifest lands, WATCHER passes `--step2-config-mode off`, and Step 5's argparse rejects an unknown argument.
6. **Not run:** Steps 2, 3 and 5 on run H, any rig, the GPU, the main tree, and `tests/phase6/wall_ab_gate.py` (it needs the GPU).

## Questions (one line each)

- **Q1.** Step 2 now always writes `optimal_scorer_config.pin.json` beside the config, an additive file with the config's bytes unchanged. Keep it always on, or put it behind the switch too?
- **Q2.** The pin is a separate file rather than a `_run_context` block inside the config (the brief's S1.1), so every reader of the flat file is untouched. Accept the change?
- **Q3.** Step 3's pin check binds the survivor NPZ only. The histories are recorded but not enforced, so the thin path's shorter run-scoped holdout (map Q1) still passes. Correct?
- **Q4.** Should the Step 2 config digest enter Step 5's WATCHER `fingerprint_hash` (TODO #4)? It does not today.
- **Q5.** The C1 Beta draft is now stale for `run_scorer_meta_optimizer.sh` (a banner is added). Should the Stage 1 files go to Beta in the same round as C1 and C2?

- **Author and scope:** agent 3, Team Alpha, worktree `/home/michael/tfm_worktrees/step2-repair`, branch `step2-repair`, HEAD `8b18486` (the lead's WIP snapshot of 2026-11-23). Comparison base `41ad509` = `git merge-base HEAD main`. Uncommitted.
- **Task:** `~/distributed_prng_analysis/logs/e2e_session/TASK_STEP2_WIRING_20261124.txt` (lead, 10:12).
- **Rules followed:** CPU only, `taskset -c 6,7 nice -n 15`, at most 2 processes, no card. Rulings O1 (wire, nothing removed) and O2 (v4.3 objective stays); the owner direction of 2026-11-22 20:37–20:46; `TASK_COMMON.txt`.
- **Yardstick:** seeds are vehicles. Stage 1 produces no pool, so the only verdict that matters, pool hits against `k/1000` on unseen draws, is untouched by it.

## Prior record

**Searches run:**

| # | Search | Scope | Read |
|---|---|---|---|
| P1 | the plan, readiness note, wiring brief | `~/tfm_worktrees/pwc-offset/docs/drafts/{PLAN_STEP2_REPAIR,NOTE_STEP2_READINESS_ON_RUNH}_20261122.md`, `…/step2_wiring_v1/BRIEF_STAGE1_STAGE2.md` (read only) | in full; brief §1 Stage 1, §7 TODO table |
| P2 | `ls docs/exchange/*/X-STEP2-WIRING*` over every worktree and the main tree | `~/tfm_worktrees/*`, `~/distributed_prng_analysis` | `pwc-offset/docs/exchange/from_beta/X-STEP2-WIRING_R1_BETA_REVIEW.md` in full (opinion, not binding) |
| P3 | S108 param audit | `docs/SESSION_CHANGELOG_20260222_S108.md` | §3 `:91-120` ("NOTHING should be removed") |
| P4 | audits | `docs/CHAPTER_3_ALIGNMENT_AUDIT.md` F6 `:163-189`; `docs/CHAPTER_4_AUDIT.md` B5–B7 `:111-140` | read |
| P5 | e2e session rules and rulings | `~/distributed_prng_analysis/logs/e2e_session/{TASK_COMMON,OWNER_RULING_defaults_20261123,OWNER_DIRECTION_autonomy_switches_20261123,OWNER_DIRECTION_mask_plan_and_switches_20261123,TASK_SWITCH_REGISTER,TASK_SWITCH_REGISTER_ADDENDUM_1,OWNER_RULINGS_pending_list_20261124,OWNER_GO_commit_to_repo_20261123,NOTE_zeus_reboot_20261123}.txt` | in full |
| P6 | the thin-path map | `~/tfm_worktrees/e2e-map/docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md` summary, owner questions, `:145-170`, `:390-410` | TODO-E2E-2: Step 3 runs on the tracked config |
| P7 | `/bin/grep -rln optimal_scorer_config --include=*.py` | worktree, outside `docs/`, `backups/`, `data/`, `logs/`, `apply_*` | no Step 5 reader; Step 3 reader `generate_step3_scoring_jobs.py` |
| P8 | registry and manifest form | `agents/registry/parameter_registry.py` (ParameterSpec `:26-87`, Step 3 `:411-431`, Step 5 `:483-583`); `agents/manifest/agent_manifest.py`; `agent_manifests/{full_scoring,reinforcement}.json`; WATCHER arg builder `agents/watcher_agent.py:2354-2428` | read only |
| P9 | the switch-check draft by another agent | `~/tfm_worktrees/e2e-grader/docs/drafts/loop_v1/switch_patches_20261123/` | hunks overlap mine textually (§5) |
| P10 | job transport for the JSON argument | `scripts_coordinator.py:964-993`; `distributed_worker.py:326-372` | quoted heredoc, then a list `Popen`: the argument arrives intact [read, not executed] |

**Documents that decide or record the subject:**
- **O1, O2:** `~/distributed_prng_analysis/logs/skipsw_session/OWNER_RULING_step2_O{1,2}_20261122.txt`.
- **The owner's v4.2 note:** `…/OWNER_NOTE_step2_v42_terms_20261122.txt`.
- **The owner direction:** `…/OWNER_DIRECTION_e2e_20261122.txt`.
- **Beta R1:** order pin → safe contract → switch on → measure; one JSON argument per job.
- **The brief:** Stages 1–4, the TODO table.
- **S108 §3:** the intent; Step 3 and Step 5 as consumers.
- **Ch4 B5:** the drop at `full_scoring_worker.py:344`.
- **Ch3 F6.**
- **The lead's fact today:** run H's Step 3 used the tracked config's defaults (map `:37`, `:156`, `:399`).

**Labels:**

| Item | Label |
|---|---|
| The drop of all 11 settings before Steps 3 and 5 | **ALREADY RECORDED** (Ch4 B5; Ch3 F6; brief §1; Beta R1 §1) |
| Stage 1 design (pin, validate, deliver, record) | **ALREADY RECORDED** (brief §1, Beta R1 §1 and §4.1); built here |
| Stage 1 behind `step2_config_mode`, default `off` | **NEW** (lead's instruction today) |
| Pin as a separate file, not `_run_context` inside the config | **NEW**, deviates from brief S1.1 (Q2) |
| Ranges read from `define_search_space` by a recording trial, not a lifted table | **NEW**; brief S1.2 proposed editing `generate_scorer_jobs.py` (§2.1) |
| Under pin, the config's `prng_type`/`mod` override cannot act (an extra key is refused) | **NEW** fact; brief S1.2 kept the path fail-closed (§2.2) |
| Comparison base = merge-base, not HEAD | **NEW**; needed since the WIP snapshot (§4.3) |
| Changes a ruling | **none**. Nothing removed; v4.3 untouched; no row dropped (rows per `skip_mode` preserved, 10 + 30); no include or exclude rule |

**Not searched:** the ser8 archives, the private repository, project files outside the repository, the rig trees.

## 1. Design: which Step 2 setting reaches which code

Step 2 samples 11 settings (`generate_scorer_jobs.py:52-66`) and writes `best.params` flat to `optimal_scorer_config.json` (`run_scorer_meta_optimizer.sh`, collector).

| Setting | Meant consumer (S108 §3) | Code that would read it | Read today? | After Stage 1, mode `pin` |
|---|---|---|---|---|
| `residue_mod_1/2/3` | Step 3 residue features | `survivor_scorer.py:100-107` translates them into `residue_mods`; names are `residue_{mod}_*` (`:625-631`) | **no**: the worker builds `scorer_class(prng_type, mod)` (`full_scoring_worker.py:344`); the generator reads only `prng_type`/`mod` (`generate_step3_scoring_jobs.py:201-209`) | delivered per job, recorded per row, not applied |
| `max_offset` | Step 3 | `survivor_scorer.py:108`; but `best_offset` is constant 0 (`:373`, `:707`) | **no** (and inert even if passed; Ch4 B2) | delivered, recorded, inert (TODO #1) |
| `temporal_window_size`, `temporal_num_windows` | Step 3 temporal windows | `survivor_scorer.py:109-110`, used `:396-400`, `:670-675` | **no** | delivered, recorded, not applied |
| `min_confidence_threshold` | Step 3 confidence floor | `survivor_scorer.py:111`, used `:370`, `:704` | **no** | delivered, recorded, not applied |
| `hidden_layers`, `dropout`, `learning_rate`, `batch_size` | Step 5 NN | Step 5 samples its own (`meta_prediction_optimizer_anti_overfit.py:2471-2474`; first width capped and batch sizes disjoint from Step 2's, Beta R1 §3) | **no** (no Step 5 file reads the config, P7) | recorded in `data_context` / sidecar as `nn_settings`, not applied |
| `prng_type`, `mod` | Step 3 | `generate_step3_scoring_jobs.py:205-207` | read if present; Step 2 never writes them | mode `off`: unchanged; `pin`: a config carrying them is refused (§2.2) |

**What the later stages need (brief §2 and §4; not built):**
- Applying the residue settings renames 9 feature columns. The label `holdout_quality` reads `residue_1000/8/125_*` by name (`holdout_quality.py:101-111`). So Stage 2's feature contract and the W1 label decision come before Stage 3 switches anything on.
- The Step 5 NN tuple needs Step 5's refit fix (Ch6 B3) and a declared candidate slot (Beta R1 §3).

## 2. What was built

### 2.1 `utils/step2_config.py` (new, sha256 `a93cbc7c…3e68`)

One module; every consumer calls it, and none restates its rules.
- **`write_config_and_pin`** (producer):
  - writes the flat config exactly as before (`json.dump(best.params, indent=2)`) and `optimal_scorer_config.pin.json`;
  - both writes are atomic, and the pin is built and validated before either rename.
- **The pin holds:**
  - `schema_version` `step2_pin/1`, `config_sha256` (of the flat file's bytes), and `params`;
  - `search_space`, recorded from `generate_scorer_jobs.define_search_space` through a recording stand-in trial. The ranges are declared once, where they already live, and `generate_scorer_jobs.py` is unchanged.
  - `producer`: study, DB, best trial and value, trials, minimum, accepted, finite, `sample_size`, the worker's sha256 and the search-space source's sha256;
  - `inputs`: the NPZ identity from `utils/step2_input_check` plus both histories;
  - `digest` over all of it.
- **`load_pinned`** (consumers). It refuses:
  - a missing config or pin, or an unknown schema;
  - a digest mismatch, or config bytes not matching `config_sha256`;
  - values not equal to the pin's, keys not exactly the searched ones, or a value outside its own recorded range;
  - equal residue moduli: they would collide into one set of `residue_{mod}_*` names (`survivor_scorer.py:625-631`);
  - and, if asked, a survivor NPZ that is not the pinned one.

  A value is judged by the ranges recorded in its own pin. If today's ranges differ, that is reported (`search_space_matches_current`), not refused, so the owner or the ML can move a range without invalidating older pins.
- **Which settings belong to which consumer** is declared once (`SCORER_KEYS`; the NN keys are the rest of the search space). G-KEYS checks `SCORER_KEYS` against the `SurvivorScorer` constructor source.
- **Delivery and rows:**
  - `delivery_json` / `parse_delivery`: the one JSON argument per Step 3 job, carrying its own `settings_digest`, as Beta R1 §1 recommends instead of a worker-side file path.
  - `row_record`, `check_scored_rows`, `iter_rows` (streams with ijson).
  - CLI: `python3 -m utils.step2_config check|check-rows`.

### 2.2 Call sites (all no-ops in mode `off`)

| File | Change | Anchor |
|---|---|---|
| `run_scorer_meta_optimizer.sh` (Step 2) | the collector writes the config through `write_config_and_pin`, gets the NPZ identity and history paths as argv; exit 5 if no pin can be built; also fixed the success line, which said "All N trials collected" after an accepted shortfall | `:206-225`, `:292-317` |
| `generate_step3_scoring_jobs.py` | `--step2-config-mode {off,pin}`, default `off` (`:335-339`). `pin`: no `--config` → exit 1; `load_pinned(config, expect_npz=--survivors)` → exit 1 before any job or chunk file (`:365-382`); each job gets `--scorer-config-json` (`:263-265`) | as listed |
| (same) | under `pin` a config carrying `prng_type`/`mod` is refused as an extra key, so the override at `:205-207` acts only in mode `off`. I removed a separate mismatch check I had written: it could never run | `:375-377` comment |
| `full_scoring_worker.py` | `--scorer-config-json` (default absent); validated before any work → exit 1, no output (`:550-567`); after scoring, every row gets `metadata.step2_config` with `applied: false` (`:673-679`). The scorer construction at `:344` is unchanged | as listed |
| `run_step3_full_scoring.sh` | `--step2-config-mode`, default `off` (`:80`, `:127-130`, validated `:149-152`). `pin` always passes `--config` and the mode (`:184-186`); the only HEAD line changed is `if` → `elif` at `:187`. New Phase 6b (`:511-527`): `check-rows` under the pin guard only. The aggregation code is byte-identical | as listed |
| `meta_prediction_optimizer_anti_overfit.py` (Step 5) | `--step2-config-mode`, `--step2-config` (`:3116-3123`); under `pin`, validate the pin and every scored row before fitting or child launch → exit 1 (`:3127-3140`); threaded through the compare-models child argv (`:3163-3165`, `:238-243`); `optimizer._step2_pin` (`:3227-3228`); `_load_data` adds `data_context['step2_config']`, which every sidecar writer embeds (`:1295`, `:2905`, `:2974`), and `fingerprint_hash` is unchanged (`:1512-1518`) | as listed |

**Diff sizes against `41ad509` (added/removed):**

| File | Added / removed |
|---|---|
| `generate_step3_scoring_jobs.py` | 35/2 |
| `full_scoring_worker.py` | 23/0 |
| `meta_prediction_optimizer_anti_overfit.py` | 39/0 |
| `run_step3_full_scoring.sh` | 37/1 |
| `run_scorer_meta_optimizer.sh` | 179/171 (C1 and C2 included) |
| `utils/step2_config.py` | new |

**The JSON argument on the fleet** [read, not executed]:
- `scripts_coordinator.py` writes each job as JSON through a quoted heredoc (`:986-991`), and `distributed_worker.py` launches the worker with an argument list (`:343`, `:364-372`). No shell re-parses the argument, on localhost or on the rigs.
- The delivery JSON has no spaces (G-DELIVERY).

## 3. Registry and manifest drafts (not applied; hand-landed files)

In `docs/drafts/step2_repair_v1/step2_wiring_stage1_drafts/`, built by `data/step2_wiring/build_registry_drafts.py`, with patched copies in `data/step2_wiring/draft_build/` and a `SHA256SUMS` file:

| Draft | Change | Validated |
|---|---|---|
| `agents__registry__parameter_registry.py.patch` (32 lines) | `ParameterSpec(name="step2_config_mode", cli_flag="--step2-config-mode", param_type=CHOICE, choices=["off","pin"], default="off")` in the Step 3 (`"full_scoring.py"`) and Step 5 registries | the patched copy imports; `validate_value` accepts off and pin and rejects `on` (`data/step2_wiring/build_registry_drafts.log`) |
| `agent_manifests__full_scoring.json.patch` (30 lines) | `default_params.step2_config_mode = "off"`; `parameter_bounds.step2_config_mode` (categorical off/pin, owner-flipped) | `AgentManifest(**patched)` validates; nothing else changed |
| `agent_manifests__reinforcement.json.patch` (30 lines) | same, for Step 5 | same |

**Landing notes:**
- **Code before manifests** (summary item 5).
- **The registry's Step 3 key is the stale `"full_scoring.py"`** (`parameter_registry.py:411`). I used it as it stands.
- **e2e-grader's switch-check draft** inserts into the same Step 5 registry list. The ch14-diag and ch14-learn worktrees add arguments in the same Step 5 and worker argparse regions. These are textual conflicts, not semantic ones: whichever lands second merges.

## 4. Tests

### 4.1 `tests/test_step2_wiring_stage1.py` (new, sha256 `073c4868…780`)

**Command:** `taskset -c 6,7 nice -n 15 python3 -B -u tests/test_step2_wiring_stage1.py`. Log: `data/step2_wiring/test_stage1.log`.

**Guards:**
- `torch`, `cupy`, `cupyx` and `pycuda` are blocked, and CUDA/HIP devices are hidden.
- The Step 3 worker runs in-process with a stub `survivor_scorer` that records its constructor arguments. The real worker overwrites `CUDA_VISIBLE_DEVICES` from `--gpu-id` (`full_scoring_worker.py:97-105`), so a subprocess would have seen the card.

**Fixtures:**
- 40 rows of the run H bundle NPZ, the first 10 turned into constant-skip rows, which is **synthetic** (TODO #7).
- Random histories (60 train, 30 holdout).
- Distinctive non-default values for all 11 settings.

```
[PASS] G-PIN-ROUNDTRIP: digest a6a1bfa62117; ranges = define_search_space (11 keys)
[PASS] G-PIN-REFUSE: 10 refused: missing_config, missing_pin, pin_edited, config_edited, schema, out_of_range, equal_moduli, extra_key, npz_mismatch, tracked_2026-03-11
[PASS] G-PIN-RANGES: max_offset 18 accepted under its own recorded range [1, 20]; matches_current False
[PASS] G-KEYS: 7 scorer keys in the constructor; NN keys ['batch_size', 'dropout', 'hidden_layers', 'learning_rate']
[PASS] G-DELIVERY: round trip ok; tampered, missing key and bad schema refused
[PASS] G-ROWS: 5 good pass; refused ['foreign', 'missing', 'empty']; streamed file ok
[PASS] G-GEN-OFF: byte-identical to HEAD: gen_off_cfg 4 files; gen_off_nocfg 4 files; gen_off_explicit 4 files
[PASS] G-GEN-PIN: 3 jobs carry the delivery; chunks identical to off; rows per skip_mode {0: 10, 1: 30}
[PASS] G-GEN-PIN-REFUSE: rc 1, nothing written: ['no_config', 'tracked_march', 'other_npz']
[PASS] G-WORKER-OFF: 15 rows byte-identical to HEAD (sha 03e1dc6e086b)
[PASS] G-WORKER-PIN: 15 rows carry step2_config (applied false); otherwise equal to off; scorer built without config
[PASS] G-WORKER-REFUSE: rc 1; no output; no scorer built
[PASS] G-STEP5-OFF: 4 child argv identical; data_context identical; default off
[PASS] G-STEP5-PIN: 4 children carry the pin; data_context + step2_config only (nn [...]); foreign rows rc 1 before fitting
[PASS] G-SHELL3-OFF: only the config `if` became `elif` after a pin branch; default off; Phase 6b guarded by pin
[PASS] G-PRODUCER: pin 8d29743baabc binds artifact 3f6a884d6536; best trial 4; accepted 5
16/16 gates PASS; 17/17 mutants KILLED; GPU modules loaded: none; wall 11.6s; peak RSS self 142440 KiB
```

"HEAD" in the gate text means the base `41ad509`. In G-PRODUCER, "artifact" is run H's NPZ sha256 (`3f6a884d…`).

**Mutants W1–W17:** one source change each, each applied (source differs) and killed by its credited assertion.

| Group | Mutants |
|---|---|
| Pin checks skipped | digest (W1), config bytes (W2), NPZ (W3), ranges (W4), delivery digest (W5), rows (W6) |
| Generator | default flipped to `pin` (W7), delivers in `off` (W8), pin skips NPZ binding (W9) |
| Worker | records nothing (W10); **applies the settings, Stage 3 leaking in** (W11); skips delivery validation (W12) |
| Step 5 | child argv loses the pin (W13), records nothing (W14), skips the rows check (W15), default flipped (W16) |
| Step 3 shell | default flipped (W17) |

**Rule-8 check:** on the first run, four kills (W10, W14, W15, W17) came from a bare `KeyError`, an `AttributeError` or a message-less assert. They now land on explicit assertions (W15: "rc optimizer reached, optimizer constructed True").

**Gate limits:**
- **G-SHELL3-OFF is static:** it runs `bash -n` and a difflib comparison with the base. The Step 3 launcher was not executed, because its preload writes `/dev/shm` and its phases call the fleet.
- **G-STEP5-OFF / G-STEP5-PIN** call `_s88_run_compare_models` with `subprocess.run` intercepted, and `_load_data` on a stand-in object. No model was fitted.

### 4.2 Regressions, same cores and nice level, one at a time

| Suite | Result | Log |
|---|---|---|
| `tests/test_step2_launcher_c1.py` | 15/15 cases, 10/10 mutants (its K-GOOD fixture now also writes a valid pin) | `data/step2_wiring/regress_c1.log` |
| `tests/test_step2_worker_c2.py` | 10/10 gates, 10/10 mutants, after the base fix (§4.3) | `data/step2_wiring/regress_c2.log` |
| `tests/test_prng_encoding.py` | 8/8 gates | `data/step2_wiring/regress_prng_encoding.log` |
| `tests/phase6/wall_ab_gate.py` | **NOT RUN**: it runs the worker on a real GPU | — |

### 4.3 A drift fixed in my own test

- **What failed:** C2's G-F5-HEAD-RED failed after the lead's WIP snapshot. `git show HEAD:` now held the F5 fix, so HEAD no longer raised.
- **The fix:** both Step 2 suites now compare against `STEP2_TEST_BASE`, else `git merge-base HEAD main` (`41ad509` today), and print it. A HEAD comparison would test committed work against itself.
- **The file:** `tests/test_step2_worker_c2.py`, sha256 `1ed7ba67…53e2fa`.

**Measured run time and memory:**
- **The Stage 1 suite:** 10.2–11.6 s wall, peak RSS 143 MB (`/usr/bin/time -v`: 143,608 KB). Two cores (6, 7). It is not multi-core: the steps run one after another, by the two-process rule.

## 5. TODO register (`TODO(step2-wiring #n)` at each anchor)

| # | Shortcut / deferral | Anchor | Revisit when |
|---|---|---|---|
| 1 | `max_offset` delivered and recorded, inert in Step 3 (`best_offset` ≡ 0) | `utils/step2_config.py:50`; `survivor_scorer.py:373`, `:707` | a Step 3 alignment rule is specified (Ch4 B2) |
| 2 | Settings recorded, not applied (`applied: false`) | `full_scoring_worker.py:675`; `utils/step2_config.py:317` | Stage 3, after Stage 2's feature contract and W1 |
| 3 | Phase 6b runs after `survivors_with_scores.json` is written; a refused run leaves the file (exit 1; Step 5 in pin mode refuses the same rows) | `run_step3_full_scoring.sh:514-516` | move the check into the aggregation |
| 4 | Step 2 config digest not in Step 5's `fingerprint_hash` | `meta_prediction_optimizer_anti_overfit.py:1514-1515` | Stage 4 / Q4 |
| 5 | The thin path's in-process Step 3 harness (map H3) does not pass the mode | map TODO-E2E-2, E2E-3 | when the harness is pointed at a pinned config |
| 6 | Pin binds the NPZ only; histories recorded, not enforced | `utils/step2_config.py` `load_pinned` | Q3 |
| 7 | Constant-skip fixture rows are synthetic (no measured bundle has one) | `tests/test_step2_wiring_stage1.py` `fixture_npz` | a full search yields constant-skip survivors |
| 8 | Legacy reading of pre-pin configs: none. Under `pin` the tracked 2026-03-11 file is refused; under `off` it is used as today | `load_pinned` | owner W3 (brief) |

Two more items are open but not shortcuts of this stage:
- **Step 2 writes the pin unconditionally** (Q1).
- **The C1 Beta draft is stale for the launcher** (Q5).

## 6. What this does not prove

- **No hit rate,** no pool, no Step 6 involvement. Stage 1 cannot move a ranking.
- **Steps 2, 3 and 5 were not run on run H or any real tree, and not through WATCHER.**
  - Step 3's launcher ran only as a static check.
  - Step 5 ran its argument handling, compare-child argv and `_load_data`, with no fitting.
  - The worker ran with a stub scorer, so the real `SurvivorScorer` feature values were not exercised. They are unchanged by construction; `:344` is untouched.
- **The JSON argument's journey over SSH to a rig** was verified by reading only.
- **Observation, not caused here:** `/dev/shm/prng` is absent now (`ls` 10:4x). My tests never touch `/dev/shm`, because the preload is stubbed. The two Zeus power losses on 2026-11-23 (`NOTE_zeus_reboot_20261123.txt`) would clear that tmpfs.

## 7. Files (uncommitted, on branch `step2-repair` above WIP `8b18486`)

| File | State | sha256 |
|---|---|---|
| `utils/step2_config.py` | new | `a93cbc7c04fae3c065c463294162d51f5326c703d121611e048942dedf5b3e68` |
| `generate_step3_scoring_jobs.py` | modified | `62847f5031f3a228f4875e7946f1029f80ffc0a7550b8661743ebe6a62be2a7f` |
| `full_scoring_worker.py` | modified | `b5aacfafe87f8533b150e972ccedb8e6124805af476bc14812262fc0f5cd7b75` |
| `meta_prediction_optimizer_anti_overfit.py` | modified | `5dc36fad2928e1c4d1a46339aeeb695def539853bd45d8d81575c2b2941606e6` |
| `run_step3_full_scoring.sh` | modified | `4b12ba74e85b5857a1a7915fed5a80a06223040c0f82aa4622ae946958237ca3` |
| `run_scorer_meta_optimizer.sh` | modified again (producer) | `2970f77eecd71a6e0f34f0cdecbf0a4ea20eed61442123fa4a5a54a7e649beda` |
| `tests/test_step2_wiring_stage1.py` | new | `073c48681137a7c19bcb19b663601266da96539fba3eb58d406040b6e102f780` |
| `tests/test_step2_worker_c2.py` | modified (base ref) | `1ed7ba67101d628ac6425fe8b69927c564bbf6f75045ab2466f85d439f53e2fa` |
| `docs/drafts/step2_repair_v1/step2_wiring_stage1_drafts/*` | new, drafts | see its `SHA256SUMS` |
| `docs/exchange/to_beta/X-STEP2-REPAIR_R1_…c1_c2.md` | stale banner added | — |

- **Gate 22:** the new `utils/step2_config.py` and `tests/test_step2_wiring_stage1.py` will trip it until landed.
- **Nothing here is governed.** The hand-landed files (`agents/`, `agent_manifests/`) are touched only as drafts. The Step 3 worker, launcher and Step 5 are before-commit Beta classes (CLAUDE.md "Beta reviews").
