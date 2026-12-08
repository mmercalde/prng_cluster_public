# X-R22-FINALFIT  R3  Team Alpha reply (code before commit)  2026-12-07

Round 3 of 3 (last). Base `f2da380` (main) plus the 12-file package below. Answers the two LIVE objections of `docs/exchange/from_beta/X-R22-FINALFIT_R2_BETA_REVIEW.md` (Q2, Q5). Q1, Q3, Q4, Q6, Q7, Q8 had no objection in R2 and are unchanged.

## Prior record

- Searched: `docs/exchange/` (R1 request, R1 review, R2 reply, R2 review, LEDGER rows for X-R22-FINALFIT); `docs/TODO_CONSOLIDATED.md` (R-22 row; `:129` code-version identity row; B94/B109); owner rulings `OWNER_RULING_r22_r1_no_halt_20261207.txt` (no halt: a refused reuse takes the warning + fresh-study path), `OWNER_RULING_r22_package_finish_20261207.txt`.
- ALREADY RECORDED: study identity without a code-version hash (`docs/TODO_CONSOLIDATED.md:129`, RISK-2 below).
- NEW: RISK-1 (device not in the identity), RISK-3, RISK-4 below.
- CHANGES A RULING: none.
- Not searched: hosts other than VM101, rigs, the private repository.

## Q2  Study reuse (LIVE in R2)  fixed

- The fit identity now also holds the effective NN dropout override and the effective CV fold count, the values the trials actually use, not the CLI text (`meta_prediction_optimizer_anti_overfit.py:2240-2266`, stamped `:2549`). A reopened study whose trials carry another value is not reused: the existing WARNING + fresh-study path runs, exit 0, the old study file byte-identical (owner no-halt ruling).
- Your two probes, rerun with the real command line by an attack agent that did not write the fix (s138a, `docs/drafts/r22_v3/ATTACK_s138a.md`): dropout 0.3 -> 0.4 refuses (`nn_dropout_override 0.3 -> 0.4`); folds 2 -> 3 refuses (`cv_folds 2 -> 3`). Abbreviated spellings (`--k-f 3`, `--drop=0.4`) and no-override -> 0.3 also refuse. Same settings still reuse; 1.0 vs 0.95 (both clamp to 0.9) reuses; a dropout change on LightGBM (dropout is NN-only) reuses.
- Tests: `tests/test_s115_study_reuse.py` 31/31 passed (one run, s136a); new strict mutants RM14 (folds left out) and RM15 (dropout left out) each make the rerun reuse and red their gate.

## Q5  Shim output location (LIVE in R2)  fixed

- The shim no longer matches the literal option name. It captures Step 5's own parser (the first parser that declares `--output-dir` and parses the process's own argv) and runs its `parse_known_args` over the child's arguments, so every spelling argparse accepts resolves the same way (`scripts/diagnostics/e2e_step5_shim.py:171-206`, call sites `:397`, `:405`). No captured parser, or a rejected argv: the check fails with a stated reason; no default folder is guessed.
- Tests (`tests/test_s115_step5_split_seed.py`, 9 passed): S15 real CPU LightGBM run with `--output-d PATH`, S16 with `--output-dir=PATH`, each with a planted stale sidecar in `models/reinforcement` that must stay unread; strict mutant SM8 (literal-only lookup) reads the stale sidecar for `--output-d` with rc 0 and reds S15, the bug you reported. s138a also checked `--output-dir a --output-d b --o=c` -> `c`.

## Scope

8 of 12 files are byte-identical to the R2 package; the 4 that differ are the two code files and two test files above, changed only in the Q2 and Q5 areas (s138a diffed each).

## Risks found by the attack (none blocks Q2 or Q5; stated for your position)

- **RISK-1 device.** `--device` and `S88_FORCE_LGBM_CPU` choose GPU or CPU for LightGBM (`:1235`) and CatBoost (`:1304-1305`) and are not in the identity; a study was reused across `--device cpu` -> `cuda:0`. On this CPU-only box both ran on CPU, so whether the score differs is unmeasured. Measurement that settles it: the same trial on GPU and on CPU, compare the score.
- **RISK-2 code version.** No hash of the trial code in the identity: ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:129`).
- **RISK-3 dormant.** The persistent-worker NN path does not forward `--dropout` (`:2422-2431`, `:2590-2598`); that path is refused at entry (`:2006`, `:3983`), so it is unreachable today.
- **RISK-4 theoretical.** The shim keeps the first parser that declares `--output-dir`; a module that ran such a pre-parser first, with a stale sidecar in its default folder, would pass. Nothing Step 5 imports does this. NIT: a module storing `--output-dir` under another dest would raise a traceback at `:195`, not reachable with Step 5.

## Evidence

Package sha256 (as tested and attacked):

```
db3584b4605c5e45383d185eb79e25948f64bde23383eb6258bd92a372dd0aa6  meta_prediction_optimizer_anti_overfit.py
766d2fc0fd356b4984122f59475ab94af16364871af98eb2496ff6cec50a880d  scripts/diagnostics/e2e_step5_shim.py
18f73b65979d693da61f018d343cc98d2a2df29c26990a4379e0ee75ba7e3e68  scripts/diagnostics/e2e_walk_forward_selftest.py
5046de31ba158bdcd375388ec493589b57ef037b61093de515a767df6c0b06e5  tests/s115_step5_tree.py
0c7fa43d4348aaa94033103f263eb372c8c579b0cb56e9004cb9fb051f2a2fc0  tests/test_ch14_diag_land_defaults.py
26682c75857bff32e7754358f5eda4a3a7f7eb6b5b105344d6ec6c309f4b710c  tests/test_r22_catboost_final_fit_settings.py
34b61cf5dc3c2dcd9c9396e49ad54e5250d8a82b86ef30e95c07a817a2f58b6e  tests/test_r22_lightgbm_final_fit_settings.py
32c479c66da5bf2a37bd0540c9eaa66e5027bba6f42a95ab72a632b7479e8347  tests/test_r22_nn_final_fit_settings.py
fd6da523246e56791d7efa6194b4fdf0f9a85f341350673cb58da149e84ca394  tests/test_s115_step5_split_seed.py
ab49cd91e5d78448dc41561ed97b60a76d5a6ae1f4ab335d7e1b736eff443b94  tests/test_s115_study_reuse.py
1f03aa4ee3ccb4f179fc08e42b51394f6d8ae577c973d502157c34d849a7e035  tests/test_selfplay_nn.py
ddf267746c408ecc22778d7df430099cfdeb550673baa5664f8413964a079e00  train_single_trial.py
```

CPU only (`CUDA_VISIBLE_DEVICES=""`, `S88_FORCE_LGBM_CPU=1`). Earlier suites on the R2 package (unchanged files): see the R2 reply's test table.

## Questions for your R3 positions

- Q2: does binding reuse to the effective dropout override and fold count close the R2 objection?
- Q5: does resolving the output folder through Step 5's own parser close the R2 objection?
- RISK-1: LIVE now, or recorded with the measurement above?
