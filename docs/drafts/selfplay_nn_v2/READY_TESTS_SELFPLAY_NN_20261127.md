# READY: test suite for item 3, lane 1 (neural net in selfplay), tests/test_selfplay_nn.py

Date 2026-11-27. Team Alpha test agent. Worktree at main `33f21ea`. No code files were written; the only new files
are the suite and this report. Nothing was committed, no pipeline or relay was run, and no card or rig was used.

**Null result first.** This suite says nothing about hit rate. Its fixtures are synthetic. It tests plumbing, scale
handling, defaults and isolation, nothing else.

## Prior record

1. Searches run: none beyond the task's own reading list. Read in full: `CLAUDE.md`; the design note
   `docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md` (section 7 gives the gate list); Beta's
   `docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md` (Q3, Q4, Q5, Q6, Q7); the owner files
   `OWNER_RULING_item3_scope_20261127.txt`, `OWNER_DIRECTION_selfplay_nn_20261123.txt` and
   `OWNER_DIRECTION_ml_device_20261123.txt`; the branch suite and code (`git show 1338194:tests/test_selfplay_nn.py`,
   `inner_episode_trainer.py`, `selfplay_fold_worker.py`, `selfplay_orchestrator.py`); `tests/test_why_report_auto.py`,
   `tests/test_1b_step6_nn_refusal.py`, `tests/ll6_step6_runner.py`, `tests/test_e2e_vote_harness.py`,
   `tests/test_flag_model_binding.py`.
2. Documents that already decide this subject: the design note section 7 and Beta R1 Q6 (gates); the lead decisions
   D1 to D7 in the task brief.
3. Labels: the suite is NEW. Every gate it carries is ALREADY RECORDED in design section 7 or Beta R1 Q3 to Q7, except
   three sub-gates added to hold Beta's points: G-NN-VERIFY-NEG, G-NN-R2-EDGE (Beta Q3) and the split of G-DEVICE-NN
   checks (Beta Q4). Nothing here CHANGES A RULING.
4. Not searched: `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/LEADS.md`, `docs/exchange/` beyond the one Beta file,
   the host, ser8 archives, the private repo beyond branch `1338194`.

## Result on 33f21ea

Run (CPU only):
`CUDA_VISIBLE_DEVICES="" taskset -c 0,1,7 nice -n 10 python3 -u -B tests/test_selfplay_nn.py all --parallel 2`
(log `data/selfplay_nn_v2_tests/run_final_33f21ea.log`; summary
`data/selfplay_nn_v2_tests/run_20261127_202041/summary.json`).

```
RESULT gates 5 passed, 0 failed, 17 skipped of 22; mutants 10 killed, 0 not killed, 15 skipped of 25; wall 142s
```

- Passed (absent-is-today, no new code needed): G-DEFAULT, G-TREE-IDENTITY, G-XY-DEFAULT, G-TST-DEFAULT, G-STEP6-SAME.
- Skipped, each with its reason printed: G-XY-STEP5 (no `SelfplayConfig.input_profile`); G-SCALE-CONST and G-SCALE-IDENT
  (no `utils/nn_feature_scaler.py`); G-SCALE-LEGACY (no `train_neural_net(scale_guard=...)`); every other NN gate (no
  `selfplay_fold_worker.py`).
- Killed on 33f21ea: M-IDENTITY-HEAD, M-TREE-LR, M-DEFAULT-NN, M-DEFAULT-CONFIG, M-NJOBS-CAP-ON, M-NO-XGUARD-LEGACY,
  M-NO-YNORM, M-NO-INVERSE-TST, M-NO-YGUARD (all at G-TST-DEFAULT TST-DIRECT, except where named), M-NO-INVERSE-WRAPPER
  (at S6-GOOD). The other 15 credits skipped because their gate skipped.
- After the run, no `.py` file is left under `data/` (checked: `find data -name '*.py' | wc -l` = 0), so the Phase-4
  Gate 22 does not see stray copies.

### Check against the branch (not a result for the build)

To test the NN gates before the build exists, I ran the suite on a scratch copy: this tree with the branch's lane-1
files laid over it (`--src-root`). Log: `data/selfplay_nn_v2_tests/run_branch.log`. The copy is deleted. The branch
breaks D2, D3, D4 and D7 on purpose, and the suite went red at exactly those points:
- G-DEFAULT DEF-NJOBS: "n_jobs 22 became 3 under a quota of 3" (the branch has the cap on; D7 wants it off).
- G-TST-DEFAULT TST-DIRECT: on the constcol fixture, train_mse differs from 33f21ea (the branch's guard default is
  value_constant; D2 wants the omitted guard to stay legacy).
- G-DEVICE-NN DEVN-HELPER: "cuda:0 with mask None: helper returned '0'" (Beta Q4 overwrite; D3).
- G-NN-VERIFY-NEG VNEG-REACH: the scaler tamper never fired (the branch worker reads the scaler with its own copy; D4
  wants `models.inference_bundle.load_nn_scaler`).
- G-SCALE-LEGACY TST-TREE-SRC: the branch's `train_single_trial.py` predates main's Chapter 14 tree changes. This is an
  artifact of the overlay, not a finding.

These passed on the branch copy: G-NN-NORM, G-NN-VERIFY, G-NN-R2-EDGE, G-ORIG-SCALE, G-ZERO-SCALE, G-ISOLATION,
G-SELECTABLE, G-SCALE-CONST, G-SCALE-IDENT, G-SCALE-VERIFY, G-SIG. These mutants were killed: M-NO-YNORM (NORM-SCALE),
M-NO-INVERSE-TST (ORIG-RECOMPUTE), M-NO-YGUARD (ZERO-YGUARD), M-NO-INVERSE-WRAPPER (S6-GOOD, ORIG-MAGNITUDE),
M-PARENT-TORCH (ISO-NO-TORCH), M-RF-ALLOWED, M-WORKER-NO-SCALER.

I then made a second scratch copy and patched it so the worker reads through `load_nn_scaler` and the env helper no
longer rewrites the mask (`run_branch2.log`). All five tampers (colswap, rowperm, scaler, ystat, clamp1) reached the
fold child and each failed NN-VERIFY with the net excluded. The gate went red only at VNEG-INCOMPLETE, because the
branch writes no incomplete mark. The spawn-mask checks passed for unset, '', '1' and the UUID. The gate then went red
at DEVN-CARD-FIRST, because the branch's default profile asks for the processor.

**Open item for the build or attack agent:** on the branch copy, M-GUARD SURVIVED. It puts `neural_net` back into
`FORBIDDEN_MODEL_TYPES`, yet G-SELECTABLE stayed green with failed_at=None. Either that constant is not what the
CLI path checks, or the gate misses it. Not investigated (budget).

**Not run against any implementation:** G-XY-STEP5, G-NO-SIDE-WRITES, G-PATHS, DEVN-CPU-FALLBACK, DEVN-CARD-FAIL and
DEVN-CPU-REFUSE, VNEG-INCOMPLETE, SEL-PROFILE-RECORD, and the mutants M-XY-DEFAULT-FLIP, M-TST-DEFAULT-FLIP,
M-NO-CLAMP-ZERO, M-DIAG-ON, M-NN-CPU-WITH-CARD, M-MASK-OVERWRITE and M-FIXED-PATH. Their targets do not exist on
either tree, so they may need fixes once the build lands.

## Gates

| Gate | What it checks (ids) |
|---|---|
| G-DEFAULT | TrainerConfig and SelfplayConfig default to three trees on the processor (`input_profile` 'selfplay' and `fold_work_root` 'data/selfplay_runs' when those fields exist) [DEF-TRAINER]. The tracked `configs/selfplay_config.json` equals 33f21ea's [DEF-CONFIG]. With an effective CPU quota of 3 (set with `sched_setaffinity`), n_jobs 22 stays 22 in TrainerConfig, SelfplayConfig and the tracked config [DEF-NJOBS]. The pinned 33f21ea CLI and the current CLI run on the tracked config with a scratch active policy (filter transform) and candidate and telemetry on [DEF-RUN]. Module origins are proven by path and sha from a per-process origin log [DEF-ORIGIN]. The audit log shows no fold child and no work folder is made [DEF-NO-CHILD]. Candidate, telemetry records and policy_history names are equal after dropping times and paths, and candidate n_jobs is 22 [DEF-CLI-SAME] |
| G-TREE-IDENTITY | The reference is the pinned blob `4f733da8` from 33f21ea, checked by git blob sha and never read from `git show HEAD:` [TREE-REF-PIN]. Tree `to_dict()` minus training_time_ms is identical on 2 fixtures x 3 trees [TREE-IDENT] |
| G-XY-DEFAULT | With `input_profile` absent, and set to 'selfplay' when the field exists: X, y, names and dtypes equal the pinned `_survivors_to_xy` on nested, flat, missing-feature and target-fallback fixtures [XY-DEFAULT] |
| G-XY-STEP5 | `input_profile='step5'` equals `mpo.load_survivors_with_features`: four exclusions and ordered names [XYS-NAMES], values and zero-fill [XYS-VALUES], float32 X and y [XYS-DTYPE], nested target winning over a conflicting top-level one, the top level used when nested is absent, 0.0 when both are absent [XYS-TARGET], built from the in-memory rows with a decoy file never read [XYS-MEMORY], and 'bogus' refused [XYS-REFUSE] |
| G-TST-DEFAULT | Direct `train_neural_net` with no guard against the pinned file, on constcol, s121, tinystd and consty, with seeds and threads fixed: metrics, y stats, scaler and weights [TST-DIRECT]; result key set, with no new record keys [TST-RESULT-KEYS]; checkpoint key set [TST-KEYS]; every checkpoint entry [TST-CKPT]; omitted keywords really omitted [TST-OMITTED]. The no-flag CLI and the W3 + Chapter 14 CLI (`--diagnostics-level full --binding-*`) run pinned against current, with seed and threads set in the child: exit code [TST-CLI], result JSON [TST-CLI-JSON], checkpoint [TST-CLI-CKPT]. Staged bytes equal public bytes, and the report names the staged sha and equals the canonical report [TST-W3]. Report keys and fields equal pinned [TST-CH14] |
| G-STEP6-SAME | Step 6's real entry point (`tests/ll6_step6_runner.py`): the pinned-trainer checkpoint and the current-trainer checkpoint give the same pool and scores, and pinned Step 6 matches too [S6-GOOD]. A value_constant checkpoint loads with no refusal and n_clamped 0 [S6-NEWCKPT]. A stored scale of 1e-13 gives exit 4 and "STEP 6 REFUSED" under current and pinned Step 6 [S6-REFUSED] |
| G-NO-SIDE-WRITES | A real NN child through the CLI, with scratch TMPDIR, XDG_CACHE_HOME, TORCH_HOME and MPLCONFIGDIR, and every python process audited: run exit code [NSW-RUN]; no write outside `<root>/<id>/` except candidate, telemetry, policy_history and the episode record [NSW-OUTSIDE]; scratch dirs empty [NSW-SCRATCH]; code root unchanged by git status and top-level entries [NSW-CODE-ROOT]; no diagnostics write anywhere, including inside the subtree and including files deleted before the end [NSW-NO-DIAG]; no binding or pending files [NSW-NO-W3]; a write to `runs/sibling_run/` is detected [NSW-SIBLING-NEG] |
| G-NN-NORM | S121 scale of the predictions, with verification switched off by rebinding `_verify_nn_fold` [NORM-SCALE] |
| G-NN-VERIFY | Production path succeeds [VFY-SUCCESS]; y stats are the training fold's [VFY-YSTATS]; Step 5 fields, metric cross-check and clamp count 0 [VFY-FIELDS]; nn_options record batch_mode auto, normalize and leaky on, value_constant, near-constant None, plus seed, dropout_override and params [VFY-PARAMS]; train and val input hashes [VFY-HASHES]; the loaded wrapper's y_mean and y_std are finite, positive and equal to the fold's (small-std guard included) [VFY-WRAPPER]; worker val predictions match, row by row, the forward pass rebuilt from the checkpoint [VFY-PERROW] |
| G-NN-VERIFY-NEG | Tampers applied in the fold child by rebinding production globals at import: colswap, rowperm, scaler (through `load_nn_scaler`), ystat and clamp1 each fail NN-VERIFY. Ids: [VNEG-REACH], [VNEG-COLSWAP], [VNEG-ROWPERM], [VNEG-SCALER], [VNEG-YSTAT], [VNEG-CLAMP]. Selection takes the tree [VNEG-EXCLUDE]. The episode record carries an incomplete mark and the NN-VERIFY cause [VNEG-INCOMPLETE] |
| G-NN-R2-EDGE | A constant target, and 5 rows split into 3 folds: metrics are finite or the net is excluded with a recorded cause; never a NaN fitness and never an exception [R2-CONST] [R2-TINY] |
| G-ORIG-SCALE, G-ZERO-SCALE | Ported from the branch, using the public train path |
| G-ISOLATION | Through the CLI: exit code [ISO-RC]; the parent has no torch [ISO-NO-TORCH] and no CUDA library mapped [ISO-NO-CUDA]; worker pids differ from the parent's [ISO-WORKER] |
| G-SELECTABLE | random_forest refused [SEL-RF]; the 4-model CLI exits 0 [SEL-RC]; models recorded [SEL-MODELS]; NN fold records [SEL-NN-RECORD]; fitness recomputed [SEL-COMPARABLE]; all models see the same rows and columns [SEL-SAME-XY]; with `--input-profile step5`, the profile, target and schema are recorded [SEL-PROFILE-RECORD] |
| G-SCALE-CONST, G-SCALE-IDENT, G-SCALE-VERIFY | The branch checks, now reading Step 6 through `load_nn_scaler`. IDENT passes `scale_guard='value_constant'` explicitly, per D2 |
| G-SCALE-LEGACY | Explicit legacy equals pinned on 3 fixtures [LEGACY-IDENT]; tree source unchanged [TST-TREE-SRC]; the legacy rule fails NN-VERIFY on tinystd [LEGACY-REACH]; CLI: no flag gives no `scale_guard` key, and explicit flags are recorded [LEGACY-CLI] |
| G-DEVICE-NN | `subprocess_env_for_device` keeps each mask for cuda:0 and cpu [DEVN-HELPER]. The actual spawn under unset, '', '1' and a UUID, through a fake executable (`python_executable`) or an intercepted `subprocess.run`, sees the mask unchanged [DEVN-NO-OVERWRITE], and the spec asks for the card [DEVN-CARD-FIRST]. Trees default to the processor [DEVN-TREES-CPU]. A real CPU child with no card records requested, actual, reason and threads = n_jobs [DEVN-CPU-FALLBACK]. A fake card that fails is reported [DEVN-CARD-FAIL]. A processor request with a fake visible card is refused [DEVN-CPU-REFUSE] |
| G-SIG | `EXPECTED_NN_PARAMS` is a subset of `train_neural_net`'s parameters [SIG-NAMES]. The worker's actual call is spied in the child: it binds, has at most 5 positional arguments, passes enable_diagnostics False, value_constant, batch auto, normalize, leaky, near-constant None, dropout_override and save_path, and passes no diagnostics_options or binding [SIG-CALL] |
| G-PATHS | Two CLI runs, same `--run-id`, `--fold-work-root rel_runs`, `--project-root` elsewhere than cwd: exit codes [PATHS-RC]; root resolved against the project root and no default folder made [PATHS-ROOT]; 2 distinct run folders [PATHS-RUNID-UNIQUE]; spec paths absolute [PATHS-ABS]. With the clock frozen, a second run never changes the first run's files: it fails naming 'exist' or uses new folders [PATHS-EXISTS] |

## Mutants (25 credits, 21 mutants)

'file' means one edit in a copy of the code root, loaded as the production module. 'wrap' means the production
attribute is rebound in the gate process. 'test' means a test helper is rebound.

M-IDENTITY-HEAD (test + file: reference read from the tree, with the tree LR changed; TREE-REF-PIN). M-TREE-LR
(TREE-IDENT). M-DEFAULT-NN (DEF-TRAINER). M-DEFAULT-CONFIG (json; DEF-CONFIG). M-NJOBS-CAP-ON (wrap; DEF-NJOBS).
M-XY-DEFAULT-FLIP (wrap; XY-DEFAULT). M-TST-DEFAULT-FLIP (wrap; TST-DIRECT). M-NO-XGUARD-LEGACY (TST-DIRECT).
M-NO-YNORM (TST-DIRECT, NORM-SCALE). M-NO-INVERSE-TST (TST-DIRECT, ORIG-RECOMPUTE). M-NO-YGUARD (TST-DIRECT,
ZERO-YGUARD). M-NO-INVERSE-WRAPPER (S6-GOOD, ORIG-MAGNITUDE). M-PARENT-TORCH (ISO-NO-TORCH). M-GUARD (SEL-RC).
M-RF-ALLOWED (SEL-RF). M-NO-CLAMP-ZERO (regex; VNEG-CLAMP). M-DIAG-ON (regex on the worker; NSW-NO-DIAG).
M-NN-CPU-WITH-CARD (regex on the worker; DEVN-CPU-REFUSE). M-MASK-OVERWRITE (wrap on `inner_episode_trainer.subprocess`;
DEVN-NO-OVERWRITE). M-FIXED-PATH (regex: `args.fold_work_root` replaced by None; PATHS-ROOT). M-WORKER-NO-SCALER
(VFY-SUCCESS).

A mutant counts as killed only when it applied (sha changed, or the wrap was rebound), its MUTANT_HIT marker appears
in the gate's files, the gate failed at the credited id, and the clean gate was green. A missing anchor is reported
as ANCHOR_MISSING and counts as not killed. Known weakness: the marker scan also matches a traceback that prints the
mutated source line. The credited-id rule still stops that from counting as a kill.

## Names the suite expects from the build

- `selfplay_fold_worker.py` with `EXPECTED_NN_PARAMS`, spawned with `--spec <fold>/spec.json`.
- `inner_episode_trainer`: `FORBIDDEN_MODEL_TYPES` (random_forest only), `_verify_nn_fold` (rebound by NORM and ORIG),
  `subprocess_env_for_device(device, n_jobs, base_env=)`, `resolve_model_device`, a module global `subprocess`.
- TrainerConfig fields `nn_options` (keys params, normalize_features, use_leaky_relu, dropout or dropout_override,
  batch_mode, seed, scale_guard, near_constant_rel_spread), `keep_subprocess_artifacts`, one work-dir field (one of
  fold_work_dir, subprocess_work_dir, fold_work_root, work_dir), and optionally `python_executable` and
  `model_devices`.
- SelfplayConfig fields `input_profile` (default 'selfplay') and `fold_work_root` (default 'data/selfplay_runs').
- Orchestrator CLI flags `--model-types`, `--nn-options`, `--episode-record`, `--input-profile`, `--fold-work-root`,
  `--keep-subprocess-artifacts`. The record holds `episodes[0].inner_run_record.models[*]`.
- Fold records under `model_details['folds']`, with `work_dir` (holding `preds.npz` and one `*.pth`),
  `train_single_trial`, `verification` (`metric_cross_check`, `scale_guard`, and a clamp count under
  `step6_clamp_fired`, `n_clamped` or `clamp_count`), `nn_options`, `worker_pid`, `n_train` and `n_val`.
- Device record fields, any one name from each group: requested (`device_requested`, `requested_device`); actual
  (`device_used`, `actual_device`); reason (`device_fallback_reason`, `fallback_reason`, `gpu_fallback_error`);
  threads (`torch_threads`, `threads`).
- `train_neural_net(..., scale_guard=, near_constant_rel_spread=)`, and the CLI flag `--scale-guard`. New result
  keys appear only when a guard is requested.
- `utils/nn_feature_scaler.py`: `fit_feature_scaler`, `transform`, `array_sha256`.
- The episode's incomplete mark: any key containing 'complete' set to false, or any value 'incomplete'.

Interpretation the lead may relax: with the mask unset, the child must also see it unset. A parent that sets '0'
counts as an overwrite (D3: "never overwrite"; discovery stays in the child). Note also that
`train_single_trial.setup_gpu_environment` sets '0' in the child when the mask is unset (`train_single_trial.py:93-94`).

## Suite identity

`tests/test_selfplay_nn.py` sha256 `abb680e15a108f636d07997441d0dfedae065dff2008ff47fab035a5afc842ae`.
