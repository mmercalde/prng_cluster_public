# ATTACK: item 3, lane 1 build (selfplay trains the neural net)

Date 2026-11-27. Team Alpha attack agent. I did not write this code. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261127-205617-s3g-attack`, main `33f21ea`, with the build copied in
byte for byte. Nothing was committed, pushed or launched. No GPU, no rigs, no relay. Every python run used
`CUDA_VISIBLE_DEVICES=""` and `taskset -c 0,1,7 nice -n 10`. Scratch is under `data/attack/` and
`data/selfplay_nn_v2_tests/`.

**Null result first.** This report says nothing about hit rate. All fixtures are synthetic. Of 7 attack areas,
3 found faults in the production code (1 LIVE, 2 THEORETICAL), plus 4 THEORETICAL edge faults. The suite has 5 red
gates on this build. None of the 5 is a code fault: 4 come from the suite's own rules, and 1 from a contract
disagreement (the episode record path). 3 suite gates are too weak to catch the break they guard.

## Prior record

1. **Searches run.** None of the repo-wide searches the rule lists. I read only the lead's reading list: `CLAUDE.md`;
   the design `docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md` (main tree, grep for `episode.record`);
   Beta's `docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md`; the build report
   `.../20261127-195143-s3e-build/docs/drafts/selfplay_nn_v2/READY_BUILD_SELFPLAY_NN_20261127.md`; and the test report
   `.../20261127-195144-s3f-tests/docs/drafts/selfplay_nn_v2/READY_TESTS_SELFPLAY_NN_20261127.md`.
2. **Documents that decide this subject:** Beta R1 Q3, Q4, Q6, Q7; lead decisions D1 to D7 (build report section 1);
   the design section 6 (paths and the episode record, design lines 160 and 305-306).
3. **Labels.** Every finding below is NEW (attack results on this build). The test agent's open item (M-GUARD) is
   ALREADY RECORDED in the test report, "Open item for the build or attack agent"; this report settles it.
   Nothing here CHANGES A RULING.
4. **Not searched:** `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/LEADS.md`, `docs/TODO_CONSOLIDATED.md`,
   `docs/BACKLOG.md`, the host, ser8 archives, the private repo, project files outside the repository.

## Set-up check

sha256 of the copied files equals the build report section 5, all five:
`inner_episode_trainer.py e9fd7fd3...`, `selfplay_orchestrator.py 5e5636c6...`, `selfplay_fold_worker.py 72611320...`,
`train_single_trial.py 37cb744c...`, `utils/nn_feature_scaler.py e9d92cc3...`. Suite `tests/test_selfplay_nn.py`
sha256 `abb680e1...` (equals the test report).

## Suite result (attack 6)

Run: `CUDA_VISIBLE_DEVICES="" taskset -c 0,1,7 nice -n 10 python3 -u -B tests/test_selfplay_nn.py all --parallel 2`,
log `data/attack/suite_run1.log`, summary `data/selfplay_nn_v2_tests/run_20261127_205641/summary.json`. Exact line:

```
RESULT gates 17 passed, 5 failed, 0 skipped of 22 (skipped: none); mutants 18 killed, 7 not killed, 0 skipped of 25; wall 355s; summary /home/michael/.local/state/api-agents/worktrees/20261127-205617-s3g-attack/data/selfplay_nn_v2_tests/run_20261127_205641/summary.json
```

The 7 mutants not killed are all `NOT_CREDITABLE (clean gate not green)`. Their gates were red, so they never ran.

Why each red gate is red:

| Red gate | Cause | Fault in |
|---|---|---|
| G-NO-SIDE-WRITES NSW-OUTSIDE | The audit hook logs `os.mkdir` *attempts*. `mkdir(exist_ok=True)` on folders that already exist (`proj`, `proj/runs`, the suite's own pre-made `scratch/mpl`) counts as an outside write. `scratch/mpl` exists and is empty after the run (`gates/G-NO-SIDE-WRITES/scratch/mpl`) | suite (`tests/test_selfplay_nn.py:1127-1137`) |
| G-NN-VERIFY-NEG VNEG-INCOMPLETE | The suite passes `--episode-record record.json` and looks for it in cwd. The build puts a relative record path under the run folder (`selfplay_orchestrator.py:1430-1432`), which is what the design says (design line 160: "Record path goes under the run folder"). The run printed `📝 Episode record: .../iso/runs/<id>/record.json` | contract mismatch; the build follows the design |
| G-ISOLATION (EXCEPTION) | same record-path cause (`tests/test_selfplay_nn.py:1416,1428`) | same |
| G-SELECTABLE (EXCEPTION) | same record-path cause (`tests/test_selfplay_nn.py:1450,1453`) | same |
| G-DEVICE-NN DEVN-HELPER | The suite wants an unset mask to stay unset. The lead ruling is that unset means all cards are allowed, so a child seeing `'0'` is fine | suite rule older than the lead ruling (`tests/test_selfplay_nn.py:1685`, `:1690`) |

**Re-run with those four suite causes patched** (scratch copy `data/attack/suite_patched/tests/test_selfplay_nn_patched.py`,
diff: absolute record paths, `os.mkdir` on an existing empty folder or an ancestor of the run folder ignored,
unset to `'0'` and cpu to `''` accepted). Log `data/attack/suite_patched_run.log`:

```
RESULT gates 5 passed, 0 failed, 0 skipped of 5 (skipped: none); mutants 4 killed, 3 not killed, 0 skipped of 7; wall 116s
```

Killed now: M-PARENT-TORCH, M-RF-ALLOWED, M-NO-CLAMP-ZERO, M-MASK-OVERWRITE. Not killed: M-GUARD, M-NN-CPU-WITH-CARD,
M-DIAG-ON. Each was checked by hand (rows 6a to 6c below). In all three the fault is in the suite, not the code.

## Attack table

| # | What I tried | Result | Severity |
|---|---|---|---|
| 1a | Default drift, selfplay, Step 5, Step 6. Suite G-DEFAULT (incl. the pinned 33f21ea CLI with candidate, telemetry and policy_history on), G-TREE-IDENTITY, G-XY-DEFAULT, G-TST-DEFAULT, G-STEP6-SAME | **HELD.** All green (`suite_run1.log`). Module-level imports added: only `os, sys, shutil, subprocess` in the trainer (`inner_episode_trainer.py:49-52`); `utils.nn_feature_scaler` is imported only when a guard is requested (`train_single_trial.py:541`) or the NN is named (`inner_episode_trainer.py:251`) | n/a |
| 1b | Default drift, W3 + Chapter 14. `train_single_trial.py` CLI from 33f21ea against the build, NN, `--enable-diagnostics --diagnostics-level full`, a W3 binding request, no new flag. `data/attack/a1_w3_ch14.py`, output `a1_w3_ch14.out` | **HELD.** Exit 0 and 0; stdout key sets equal; the 5 files written are the same names (`models/...pth`, `diagnostics_outputs/{neural_net,training}_diagnostics.json`, the W3 `diagnostics_outputs/attackrun/<model>/` pair); checkpoint key sets equal; diagnostics JSON key sets equal. Values not compared (the CLI does not seed) | n/a |
| 1c | Default drift, other outputs | **UNVERIFIED, minor.** `inner_episode_trainer.py --output` JSON now holds the new `TrainerConfig` keys (`TrainerConfig.to_dict`, `inner_episode_trainer.py:222-223`). No `.py` reader found (`grep -rn inner_episode_trainer --include=*.py`), docs and shell scripts not searched | THEORETICAL |
| 2a | Mask helper, `subprocess_env_for_device`, 17 masks x `cuda:0`, `cuda:1`, `cpu`. `data/attack/a2_mask.py`, `a2_mask.out` | **HELD for the default `cuda:0`.** unset to `'0'`; `''`, `' '`, `none`, `-1`, `nodevfiles` kept exactly; `'1'` stays `'1'`; `'1,2'` to `'1'`; `GPU-abc` kept; `' 1 '` to `'1'`; `cpu` always `''` | n/a |
| 2b | Same helper, mask with an invalid entry before a valid one, `cuda:1` | **BROKEN.** Caller `'-1,0'` with `cuda:1` gives the child `'0'`. CUDA stops listing devices at the first invalid entry, so `'-1,0'` shows no card; the child is widened to card 0. Same for `'0,-1,1'` with `cuda:2` (gives `'1'`). Fault `inner_episode_trainer.py:743-747` (splits on commas and ignores the invalid-entry cut-off). Needs a non-default `--model-device neural_net=cuda:1` plus an odd mask. Fix: cut the entry list at the first entry that is not a digit or a `GPU-`/`MIG-` id, the way CUDA does, then index | THEORETICAL |
| 2c | Real spawn, fake python executable records the child's mask: unset, `''`, `'1'`, `'1,2'`, `GPU-abc`, `' '` (`a2_mask.out`) | **HELD.** Child saw `'0'`, `''`, `'1'`, `'1'`, `GPU-abc`, `' '`. `torch in parent: False`. The patched G-DEVICE-NN also passed and M-MASK-OVERWRITE was killed | n/a |
| 2d | Parent imports torch or opens CUDA | **HELD.** Patched G-ISOLATION green (no torch, no CUDA library mapped, worker pids differ), M-PARENT-TORCH killed | n/a |
| 2e | Card failure falls back quietly | **HELD for a card that is seen and then fails.** The clean build's `cardfail` fold: `RuntimeError: No CUDA GPUs are available`, NN failed (`data/selfplay_nn_v2_tests/run_20261127_210413/gates/G-DEVICE-NN/cardfail/.../result.json`). **Edge, by reading only:** when the mask names a card (`'1'`, or unset turned to `'0'`) but `torch.cuda.is_available()` is False (driver fault), the worker trains on the processor with reason `'torch.cuda.is_available() is False'` and `nn_arm` says `complete` (`selfplay_fold_worker.py:109-114`). It is recorded per fold, but nothing at episode level shows it. This matches D3 as written ("no CUDA device visible"); whether a named card that cannot open should count as a failure is a lead call. UNVERIFIED (no card allowed) | THEORETICAL |
| 2f | `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES` | **HELD by reading.** The helper never touches them (`a2_mask.out`, HIP `''` passes through), so a ROCm caller's hide stays in force | n/a |
| 3a | NN-VERIFY tampers in the child: column swap, row permutation, scaler read wrong at load, y_mean/y_std, clamp | **HELD.** Each failed closed, trees chosen (`gates/G-NN-VERIFY-NEG/gate.stdout` in both runs); M-NO-CLAMP-ZERO killed | n/a |
| 3b | **Wrong normalisation at fit time.** Mutated code roots (`TrainerConfig.code_root`), real CPU NN child, lightgbm + NN, 90 x 5 fixture. Cases: scaler fitted on train **and** validation rows; scaler mean +3 and scale x2; X normalisation silently off while the record still says `value_constant`. `data/attack/a3_verify.py`, output `a3_verify.out`, `a3_verify.json` | **BROKEN.** All three pass NN-VERIFY, `nn_arm` `complete`: `scaler_fit_on_train_plus_val` r2 0.646; `scaler_wrong_fit_time` r2 0.286; `no_x_normalisation` r2 -0.045 (baseline 0.655). Fault: `_verify_nn_fold` (`inner_episode_trainer.py:756-850`) checks that the scaler is *consistent* (same stored scaler on both sides of the hash at `:812-818`, row parity, metrics), shape, finite and clamp count (`:791-808`), but never checks the stored scaler against the training fold. Both hashes are built from the same stored scaler (`train_single_trial.py:552-556,594`, `selfplay_fold_worker.py:185-186`), so any wrong-but-finite scaler passes. The y side is checked against the training fold (`:772-786`); the X side is not. Beta Q3 asked for "a mutation of a finite, same-width scaler"; the suite's scaler tamper is load-side only. Today `fit_feature_scaler` is correct, so no current run is wrong. Fix: in the parent, refit `utils.nn_feature_scaler.fit_feature_scaler(X_train)` (the parent's own fold), have the worker report the stored mean and scale (or compare hashes), require equality, and compare the trainer's input hash with `array_sha256(transform(X_train, refit))` built in the parent | THEORETICAL |
| 3c | NaN/inf predictions, wrong row count | **HELD by reading.** Parent checks val and train shape and finiteness (`inner_episode_trainer.py:935-946`) and NN-VERIFY again (`:823-829`); metric `np.isclose` is False on NaN (`:840-843`) | n/a |
| 3d | Tiny and constant-target folds | **HELD.** G-NN-R2-EDGE green. Real CLI run with 8 rows: `NNFoldTooSmallError ... (cause fold_too_small)`, trees finish (`data/attack/a5/stdout.txt`) | n/a |
| 3e | Stale `preds.npz` / `result.json` in a reused folder | **HELD.** Pre-made folder with a stale success record and preds: the run made `_r1`, and a crashed worker gave `wrote no result`, the stale files never read (`data/attack/a4_paths.py`, `a4_paths.out`, case 4a). Folders made exclusively (`inner_episode_trainer.py:699-712`); `result.json` written by tmp + `os.replace` (`selfplay_fold_worker.py:274-276`) | n/a |
| 3f | **Does an NN failure leave a record, so an all-tree result is not taken as a full trees-plus-NN arm?** Orchestrator CLI, NN named, NN fails (fold too small), candidate emission on, no `--episode-record`. `data/attack/a5_nn_fail_record.py`, `a5_nn_fail_record.out` | **BROKEN.** Exit 0. Files written: `candidate.json`, `policy_history/...json`, `telemetry/learning_health*.json(l)`. **None** holds the failure or the `incomplete` mark (grep for `incomplete`, `fold_too_small`, `nn_arm`: no hits). Candidate: `model_type lightgbm`, `parameters {'model_type','k_folds','n_jobs'}` (`selfplay_orchestrator.py:1183-1187`). The mark lives only in `EpisodeResult.nn_arm` (`:906`, `:959`), which reaches disk only with `--episode-record` (`:1429-1443`), and in stdout. The tree is never labelled as the NN, so no NN arm is faked, but a candidate from an incomplete comparison looks the same as one from a complete comparison, against Beta Q3 ("retain the failure record"). The candidate also carries no `input_profile`, `nn_options` or run storage id, so an item-7 replay cannot tell which inputs or model list it came from (Beta Q5 asked for this on each opt-in comparison or its linked record). Fix: when `neural_net` is named (or any lane-1 option is off default), always write the episode record into the run folder, and put `nn_arm` plus `run_storage_id` (or the record path) into the candidate and the telemetry episode entry. Keep the trees-only default unchanged | LIVE (record loss in a realistic NN run; the candidate's own numbers are right) |
| 4a | Reused `--run-id` / reused storage id | **HELD.** Orchestrator id generated per instance, never from `--run-id` (`selfplay_orchestrator.py:449`); suite G-PATHS green. A reused `run_storage_id` in the Python API gives `_r1`, `_r2` (`a4_paths.out` 4b) | n/a |
| 4b | `..` in the storage id | **BROKEN, Python API only.** `TrainerConfig(run_storage_id='../../escaped')` wrote the fold folder at `data/attack/escaped/` outside `<root>` (`a4_paths.out` 4c; removed after). Fault `inner_episode_trainer.py:691-696` (no check that the id is one safe path part). The orchestrator always generates the id, so no CLI path reaches this. Fix: refuse an id with a path separator or `..` (W3 already has `w3_safe_id` in `training_diagnostics.py:167-174`) | THEORETICAL |
| 4c | `..` in `episode_tag` | **HELD.** `episode_tag='x/../../../../tagesc'` fails with `FileNotFoundError` (exclusive mkdir needs the parent) (`a4_paths.out` 4d). Orchestrator sets `e%03d` (`selfplay_orchestrator.py:878`) | n/a |
| 4d | Relative root | **HELD.** Trainer: relative root goes under code_root, not cwd (`a4_paths.out` 4e). Orchestrator: under `--project-root`, G-PATHS green | n/a |
| 4e | TMPDIR, cache | **HELD on the processor path.** Child `TMPDIR`, `XDG_CACHE_HOME`, `MPLCONFIGDIR` inside the fold folder (`inner_episode_trainer.py:885-888`); patched G-NO-SIDE-WRITES green (scratch dirs empty, code root unchanged, no diagnostics, no W3). **UNVERIFIED on the card path:** `CUDA_CACHE_PATH` (CUDA's kernel cache, default `~/.nv/ComputeCache`) is not set, so a card run may write under `$HOME` | THEORETICAL |
| 5a | `except` that hides a failure | **HELD.** Worker: every failure gives `success False`, exit 1 (`selfplay_fold_worker.py:269-277`). Parent: missing result, bad exit, or `success False` all raise (`inner_episode_trainer.py:925-935`). `train()` turns the raise into a failed `TrainingResult` with the cause (`:1271-1294`), which is the 33f21ea pattern for trees. Tree GPU fallback is opt-in and recorded (`selfplay_fold_worker.py:220-229`) | n/a |
| 5b | Leftovers | **Note.** A failed fold keeps a full copy of its fold data (`fold_data.npz`, `inner_episode_trainer.py:882`) plus logs, never cleaned (`a4_paths.out` 4f). Not reused by any run (exclusive folders), but on real survivors this grows disk with each failure. A successful run leaves an empty `<root>/<id>/folds/` (build report section 9) | THEORETICAL |
| 6a | **M-GUARD** (test agent's open item): `neural_net` put back into `FORBIDDEN_MODEL_TYPES` | **Suite fault, code HELD.** The mutant applied (`MUTANT_HIT`), but G-SELECTABLE answered `GATE_SKIP ... neural_net still forbidden` (`tests/test_selfplay_nn.py:598`), and a skip is not a kill. A correctly built mutant root (`data/attack/mut_roots/guard_nn`, log `data/attack/mut_guard_nn.log`) gives the same SKIP. The gate cannot tell "build absent" from "guard put back". The code guard is real: `inner_episode_trainer.py:1149-1153` and `:1473-1474`. Fix in the suite: when `selfplay_fold_worker.py` exists, a forbidden `neural_net` is a FAIL at SEL-RC, not a skip | suite |
| 6b | **M-NN-CPU-WITH-CARD** | **Suite fault, code HELD.** The regex hits `selfplay_fold_worker.py:161` (the after-training card check), not the processor refusal at `:101`. I disabled the real refusal (`if cuda_ok:` to `if False:` at `:101`, root `data/attack/mut_roots/cpu_refuse_off`, real copies, log `data/attack/mut_cpu_refuse_off.log`): G-DEVICE-NN still **passed**. With the refusal gone, the fake card fails later with `No CUDA GPUs are available`, and DEVN-CPU-REFUSE accepts any error matching `visible|cuda` (`tests/test_selfplay_nn.py:1724`). Clean build error is the right one: `processor requested but CUDA is visible in the child` (`run_20261127_210413/gates/G-DEVICE-NN/cpureq`). Fix: match `processor requested`, and aim the regex at `if cuda_ok:` inside the `inproc == 'cpu'` branch | suite |
| 6c | **M-DIAG-ON** | **Suite fault, gate HELD.** `ANCHOR_MISSING (regex matched 3 times)`: docstring line 18, comment line 141, call line 147. Hand mutant (`enable_diagnostics=True` at `:147`, root `data/attack/mut_roots/diag_on`, log `data/attack/mut_diag_on.log`): G-NO-SIDE-WRITES went red at NSW-NO-DIAG as it should. Fix: anchor the regex to `^\s+enable_diagnostics=False,$` | suite |
| 6d | Weakest gate not in the mutant list: NN-VERIFY against a wrong fit-time scaler | **Gap.** No suite mutant covers row 3b; it would survive every gate that exists | suite |

## BROKEN items

1. **3f, LIVE:** a named NN that fails leaves no on-disk record unless `--episode-record` is given. The candidate,
   policy_history and telemetry do not show that the trees-plus-NN comparison was incomplete
   (`selfplay_orchestrator.py:906,959,1183-1187,1429-1443`; reproducer `data/attack/a5_nn_fail_record.py`).
2. **3b, THEORETICAL:** NN-VERIFY passes a wrong-but-finite X scaler (fitted on train plus validation, shifted, or
   normalisation off). It checks consistency, not correctness against the training fold
   (`inner_episode_trainer.py:756-850`; reproducer `data/attack/a3_verify.py`).
3. **2b, THEORETICAL:** the mask helper can widen a mask that holds an invalid entry (`'-1,0'` with `cuda:1` gives `'0'`)
   (`inner_episode_trainer.py:743-747`; reproducer `data/attack/a2_mask.py`).
4. **4b, THEORETICAL:** `run_storage_id` with `..` escapes the fold root, Python API only
   (`inner_episode_trainer.py:691-696`; reproducer `data/attack/a4_paths.py`).

Suite faults the lead should send back to the test agent (no code change needed): the NSW mkdir false positive,
the relative record path, the unset-mask rule (DEVN-HELPER, DEVN-NO-OVERWRITE), M-GUARD read as a skip,
the M-NN-CPU-WITH-CARD target and loose error match, the M-DIAG-ON anchor, and no mutant for 3b.

## UNVERIFIED

- Everything on the card path: card choice, a card that fails after it is chosen, `cuda:N` inside a non-zero or UUID
  mask on real hardware, `CUDA_CACHE_PATH` writes, the opt-in GPU trees.
- Readers of the `inner_episode_trainer.py --output` JSON outside `.py` files.
- The W3 binding folder JSON contents in row 1b (only names and the two top-level diagnostics files were compared by key).
- The ll6 and Chapter 14 suites were not run here; the lead's fresh-copy proof runs the full list.

## Scratch left

`data/attack/` (reproducers, outputs, mutant roots with `.py` copies, the patched suite copy) and
`data/selfplay_nn_v2_tests/run_*` (suite runs). These include `.py` files under `data/`, which trip the Phase-4
untracked-`.py` gate. Remove `data/attack/mut_roots/`, `data/attack/a3_roots/`, `data/attack/a1/pin_root/` and
`data/attack/suite_patched/` before that gate runs.
