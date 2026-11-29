# READY · Item 4 code · Step 2 tuned scorer settings reach Step 3; Step 5 records them · 2026-11-28

Team Alpha task agent (code part). Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-165943-s12a_item4code`,
base main `fcd2aeb`. Nothing committed, pushed or launched. No GPU (`CUDA_VISIBLE_DEVICES=""`), no rig, no ssh,
no relay. Synthetic draws only. No draw values in this file.

## Prior record

### 1. Searches run

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "step2_apply\|step2-apply\|item 4\|item4\|scorer-config-json\|optimal_scorer_config.pin"` | main tree: `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` |
| S2 | `/bin/grep -n -i -E "step ?2.*(repair\|wiring\|settings)\|F1/F2\|item 4"` | `docs/TODO_CONSOLIDATED.md` |
| S3 | `/bin/grep -n "X-STEP2\|X-ITEM4"` | `docs/exchange/LEDGER.md` |
| S4 | `ls logs/e2e_session/ \| grep -i "item4\|step2"`, then read each hit | main tree |
| S5 | Read the plan `PLAN_ITEM4_STEP2_REACH_20261128.md` (its own prior record, S1–S7, is carried by reference), the scope and architecture rulings, Beta `X-LOOP-OVERVIEW_R1` Q3 | main tree, s10a worktree |
| S6 | `git show --stat 930fa8b 8b18486`, `git diff 41ad509 930fa8b -- <Step 2/3 files>`, `git diff --quiet 41ad509 HEAD -- run_scorer_meta_optimizer.sh scorer_trial_worker.py generate_scorer_jobs.py` (SAME) | this worktree |

### 2. Documents that decide or record the subject

- Owner scope, 2026-11-28 16:59: first version = Step 3 uses the seven scorer settings behind `step2_apply` (default off),
  Step 5 records them; NN settings next (`logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt:1`).
- Owner, smallest version of each link (`OWNER_RULING_architecture_reference_20261128.txt:3`).
- O1/O2 2026-11-22, defaults rule, W1 "do not touch the label", Beta X-STEP2-WIRING R1, Ch3 audit F1/F2,
  TODO row `docs/TODO_CONSOLIDATED.md:159`: all as cited in the plan §Prior record 2. Ledger row `docs/exchange/LEDGER.md:58`.
- Beta X-LOOP-OVERVIEW R1 Q3: the loop's rerun and the gate must carry one pinned context and the candidate's
  effective settings (`docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:62-64`). This build gives that
  context a name (`config_sha256`, pin `digest`); items 6 and 7 must pass it.
- S4 also hit `OWNER_RULING_item4_20261125.txt` and `TASK_ITEM4_STAGING_20261125.txt`. Read: they are the
  **2026-11-25 numbering's item 4** (doc-only landing of small branches), not this subject.
- S1 other hits (CHAPTER_4/5/7/12 docs, exchange files) match "item 4" as list numbering; none decides this wiring
  (read at the match lines only; UNVERIFIED beyond that).

### 3. Labels

| Item | Label |
|---|---|
| `step2_apply` switch in Step 3 generator/shell and Step 5, default off | ALREADY RECORDED (scope ruling :1; plan §4) |
| Pin (config sha256 + survivor NPZ sha256), refused when stale or foreign | ALREADY RECORDED (plan §4 A.1–A.2; 930fa8b Stage 1) |
| Seven scorer settings per job; worker uses them; label on default scorer | ALREADY RECORDED (plan §4 A.2–A.3; W1) |
| Step 5 refuses mixed/unstamped rows and records identity + 11 values | ALREADY RECORDED (plan §4 B) |
| C1/C2 (Step 2 launcher F1/F2/F10, worker F5/F14) | ALREADY RECORDED (audit F1/F2; TODO :159; 930fa8b) |
| Step 5 gets a second flag `--step2-config` (pin location) | NEW (interface name; see Deviations) |
| Step 5 also requires `applied: true` on each row | NEW (stricter than plan text) |
| Rigs need `utils/step2_config.py` deployed for `on` | NEW (deploy note) |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside VM 101, ser8 archives, the private repository's other branches, project files not in the
repository, the rigs. How code reaches the rigs for Step 3 was not checked (UNVERIFIED).

---

## 1. What was built

One switch, `step2_apply` `off|on`, default `off`. Off adds no argument, no file and no key anywhere.

| Piece | Where | What |
|---|---|---|
| A0 C1 | `run_scorer_meta_optimizer.sh` | Byte-identical to 930fa8b: fail-closed NPZ binding (`utils.step2_input_check`, :80, :106) instead of the converter and `mv`; collection gate; pin written only under `--step2-config-mode pin` (:318 imports `utils.step2_config`). |
| A0 C2 | `scorer_trial_worker.py` | Byte-identical to 930fa8b: F5 `sm_arr` fix, F14 NPZ-only load. |
| A0 | `utils/step2_input_check.py` | Byte-identical to 930fa8b. |
| A.1 pin | `utils/step2_config.py` (new, 437 lines; trimmed from 930fa8b) | `write_config_and_pin`: flat config unchanged; `optimal_scorer_config.pin.json` with `config_sha256`, `study_name`, `best_trial_number`, `survivors_npz_sha256`, `params` (11), `search_space`, `producer`, `inputs`, `digest`. `load_pinned` refuses: missing pin, edited pin (digest), config bytes ≠ `config_sha256`, values ≠ pin params, values out of the recorded ranges, NPZ sha256 ≠ pin. `check_scorer_settings`: all 7 present, ints, finite threshold, three distinct positive moduli. |
| A.2 shell | `run_step3_full_scoring.sh:25-31,128-131,150-155,187-192` | `--step2-apply off\|on`; bad value exit 2; `on` always passes `--config` + `--step2-apply on` so a missing config is refused, never defaulted. |
| A.2 generator | `generate_step3_scoring_jobs.py:263-266,336-339,366-383` | `--step2-apply on`: `load_pinned(config, expect_npz=survivors)` before any chunk is written; exit 1 on refusal; one argument per job `--scorer-config-json '{7 keys + config_sha256}'` (compact JSON). |
| A.3 worker | `full_scoring_worker.py:325,359-370,440,498,587-607,717-721` | `--scorer-config-json` checked before any work (`parse_delivery`: exact key set, values as above); feature scorer built with `config_dict=` the seven; a second default-settings `label_scorer` computes `holdout_features`/`holdout_quality` on both batch and fallback paths; every row (error rows too) gets `metadata.step2 = {"config_sha256": …, "applied": true}`. |
| A.4 | `utils/step2_config.py` `INACTIVE_SCORER_KEYS` | `max_offset` delivered and recorded as inactive; not fixed (O2). |
| B Step 5 | `meta_prediction_optimizer_anti_overfit.py:308-310,3280-3295,3415-3436,3482-3484,3547-3550` | `--step2-apply on` (+ `--step2-config`, default `optimal_scorer_config.json`): before compare dispatch or any fit, load the pin and require every row's `metadata.step2.config_sha256` = pin and `applied` true; exit 1 otherwise. Record (`step5_record`: `config_sha256`, `pin_digest`, study, trial, NPZ sha256, all 11 `params`, which keys were applied/inactive, `nn_keys_applied_in_step5: []`) goes into `data_context["step2"]` after the fingerprint, so `fingerprint_hash` is unchanged. Compare mode passes both flags to each child; each child re-checks. |

Not touched: Step 6, manifests, registry, `e2e_walk_forward.py`, piece C (NN settings, B3).

## 2. Deviations from the plan (and the plan names)

All plan names kept: `step2_apply`, `--step2-apply on`, `optimal_scorer_config.pin.json`, `--scorer-config-json`,
`metadata.step2.config_sha256`, `data_context`. Changes:

1. **Step 5 needs to find the pin**, which the plan does not name: added `--step2-config PATH`
   (default `optimal_scorer_config.json`; pin = `<stem>.pin.json` beside it).
2. **The worker has no `--step2-apply` flag**: the presence of `--scorer-config-json` turns it on. The generator only
   adds it under `on`, so off jobs are unchanged.
3. **Step 2's pin flag keeps C1's name** `--step2-config-mode off|pin` (plan §4 A0: "Pin writing stays behind its own
   flag as built there").
4. **Stricter than plan text:** Step 5 also refuses rows whose `metadata.step2.applied` is not `true`.
5. **No Phase 6b row check in the Step 3 shell** (930fa8b had one). Step 5 does the check; smallest version.
6. Exit codes: generator refusal 1, worker refusal 1 (JSON error line, no output file), Step 5 refusal 1 (as the
   STEP5-VMAP-GUARD; the step executor reads 2 as success per that guard's comment), Step 3 shell bad value 2.

## 3. Proof (CPU, synthetic data)

### Lead smoke `logs/item4_smoke/smoke.py` — 21/21 gates pass

Pin (moduli 7/97/997, window 60×4, threshold 0.2, max_offset 3; first 150 synthetic draws follow one survivor's
own stream so window match rates are non-zero):

- pin written, flat config is today's bytes; `config_sha256` and `survivors_npz_sha256` correct
- generator **off == HEAD** (`scoring_jobs.json` + every chunk byte-identical, `--config` given)
- generator on: every job carries exactly the 7 keys + `config_sha256`
- generator on refuses, writing no jobs or chunks, with the named reason: missing pin; config value edited;
  config re-serialised with the same values (bytes only); NPZ differs from the pin; no `--config`
- worker **off == HEAD** (rows equal, `timestamp` removed)
- worker on: `residue_7_*/97_*/997_*` present, `residue_125_*` absent; `temporal_stability_*` differ from off
- worker on: `holdout_quality`, `holdout_features`, `holdout_hits` equal to off for every row (label unchanged)
- worker on: `metadata.step2` on every row
- worker refuses (no output file): equal moduli; missing key; extra key
- transport: the coordinator's quoted heredoc job file (`scripts_coordinator.py:991-995`) round-trips the argument
- Step 5 check: record has `config_sha256`, `pin_digest`, 11 values; refuses mixed digest, absent digest, off rows

### Step 5 real CLI `logs/item4_smoke/step5_sidecar.py` — 5/5 pass

catboost, 1 trial, `--k-folds 2`, CPU, 30 synthetic scored rows: the on sidecar `data_context.step2` holds the
config identity and 11 values; the off sidecar has no `step2`; other `data_context` keys equal; `fingerprint_hash`
unchanged; `--compare-models --step2-apply on` on mixed rows exits 1 before any child, study DB or sidecar.
The C1 suite's pin (written by the real Step 2 shell under `--step2-config-mode pin`) loads with
`load_pinned(..., expect_npz=<the fixture's alias>)`: Step 2 → Step 3 handoff checked at the file level.

### Mutant table (`logs/item4_smoke/mutants.py`, smoke rerun on a weakened tree copy) — 11/11 killed

| Mutant | Killed by |
|---|---|
| M1 generator drops `--scorer-config-json` | generator-on gate (smoke crashes on the missing arg: counted killed) |
| M2 worker scorer built without `config_dict` | residue names; temporal differ |
| M3 label computed with the applied scorer | label == off |
| M4 Step 5 skips the row check | mixed, absent, off rows |
| M5 pin NPZ check skipped | NPZ differs |
| M6 pin `config_sha256` check skipped | config edited; re-serialised |
| M7 worker does not stamp `metadata.step2` | stamped on every row |
| M8 generator default flipped to on | off == HEAD |
| M9 distinct-moduli check removed | equal moduli refused |
| M10 delivery key-set check removed | extra key refused |
| M11 missing pin falls back silently | missing pin refused (reason checked) |

First mutant run killed 7/11: M5, M6, M10, M11 survived because the refusal gates checked "refused" but not why,
and two checks are backed by a second guard. Gates were sharpened (reason text, a bytes-only edit, an extra key);
the rerun killed 11/11. The official gate suite is the test agent's `tests/test_item4_step2_reach.py`.

### Existing suites that touch the changed files

| Suite | Result |
|---|---|
| `tests/test_step2_launcher_c1.py` (C1, ported) | 17/17 cases PASS; 13/13 mutants KILLED |
| `tests/test_step2_worker_c2.py` (C2, ported) | 10/10 gates PASS; 10/10 mutants KILLED |
| `tests/test_step5_old_vmap_guard.py` (pytest) | 33 passed |
| `tests/test_ll_feature_settings.py --out data/item4_ll_fs_out` (worker + Step 5) | 51/51 gates; 15/15 mutants |

`py_compile` clean on all six Python files; `bash -n` clean on both shells. The LL suite insists on `--out` under
`data/`; its output (2,913 `.py` copies) was moved to `logs/item4_smoke/ll_fs_out_moved/`, and `data/` is gone.
Not run: the other suites that grep or call `meta_prediction_optimizer_anti_overfit.py` (ch14 waves, benching,
LL-6/LL-8, why-report, selfplay NN, registry, e2e vote harness, `e2e_step3_selftest`, walk-forward selftest).
They belong in the lead's fresh-copy full run. The C1 suite reads run H's generation at `~/skipsw_run_thr3030` (read only).

## 4. For the lead and owner

- **Rig deploy:** with `on`, each rig's `full_scoring_worker.py` needs `utils/step2_config.py`. The Step 3 shell copies
  only chunks to rigs (`run_step3_full_scoring.sh:235`). How rig code is updated is UNVERIFIED. Off needs nothing new.
- **Runs with `on`** should also set Step 6 `schema_check fail` until W2 (plan §4). Step 6 is unchanged.
- **Manifests/registry** (`step2_apply` in `full_scoring.json`, `reinforcement.json`, registry) are owner hand-landed
  and not drafted here. Until then the switch is set on the CLI.
- **Before-commit review class:** the worker (`full_scoring_worker.py`) is worker code (CLAUDE.md "Beta reviews").
  An attack agent that did not write this should run before any Beta round.
- None of this is a hit-rate result. The settling measurement is walk-forward on back draws, `step2_apply off` vs `on`,
  same unseen draws and `k`, against `k/1000` (item 7 gate).

## 5. Files (sha256)

Changed (tracked):

    83dbb17d08457ad8c724fe9579ff5006c7d7ce17e301d6a919846f0450de8bba  full_scoring_worker.py
    083f106ceeb79929b3c250540a256e2b98c602a96b3357abf95738a72ecb9602  generate_step3_scoring_jobs.py
    a231f28797479936af34f5fac49f51f68260da4bdb6fba7ae41dd45da01e96b4  meta_prediction_optimizer_anti_overfit.py
    d08e74309aadd33c9fb69283c22dfaf182b3fa9b826c00290d407a2069a38bf6  run_scorer_meta_optimizer.sh   (== 930fa8b)
    8a4b2aa02e257c6bc5cdf9196f5a0b7820f97d99be419d9f54454afc20632328  run_step3_full_scoring.sh
    eb6148e2610a04574af0f90dff6a5fa8d03c30a566677d87f788620bc8cfbecf  scorer_trial_worker.py         (== 930fa8b)

New (untracked):

    b32863e067d434c8f0e439ac47f7c254b44887786338d0f1a8e20b8d3aef651a  utils/step2_config.py
    05c7f121aa77d6372431bfdbbf8d464aaf0f6d46011eaae19f2a75f15f40930e  utils/step2_input_check.py     (== 930fa8b)
    1c91f49b612f494295414af8004d53a6086261f5c637e2d01ca18a64e8cce4f5  tests/test_step2_launcher_c1.py (== 930fa8b)
    1ed7ba67101d628ac6425fe8b69927c564bbf6f75045ab2466f85d439f53e2fa  tests/test_step2_worker_c2.py   (== 930fa8b)

Evidence (in `logs/`, which git ignores; copy before cleanup if cited):

    54b50ac74e353f4a52058bca2d0d09c0ceff5a4072044f5d95f505bc2f53377e  logs/item4_smoke/smoke.py
    79ad1abfaca904377a9d9f2b572681db03ea47f823b649265ea0050b99ce4826  logs/item4_smoke/mutants.py
    8d0078a65805f1d724fff106a901db08392aebf64d379f6a1da162ad11b0b6ff  logs/item4_smoke/step5_sidecar.py
    0d4dce7b19b3216dca30014dfa18afd0eee05c8bde5f19c1f617e6f5c6b09731  logs/item4_smoke/mutants.log
    83b7fa65dee56455360a0094976c371240214f9a2e19a71292507cc40e489364  logs/item4_smoke/c1.log
    931a17cf8f817984f37ceb8311267183060bcdce4e41868656249d197a54b008  logs/item4_smoke/suite_ll_feature_settings.log
    da71858047d2b12cc01cd52d86eba5ef0d570ccf81512859cf07b2f9b15b9960  logs/item4_smoke/suite_vmap_guard.log
