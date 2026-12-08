# ATTACK s138a — R-22 R3 package (Beta R2 Q2 + Q5 fixes), one round

Target: `/home/michael/tfm_worktrees/r22r3stage` = `f2da380` + 12 files (all 12 sha256 prefixes match
`~/tfm_inbox/r22r3_package_sha.txt`). All runs were on a copy (`git clone --shared` at `f2da380` + the 12 files,
hashes re-checked), CPU only (`CUDA_VISIBLE_DEVICES=`, `S88_FORCE_LGBM_CPU=1`). Nothing in the target was changed.
Evidence: `docs/drafts/r22_v3/evidence_s138a/` (sha256 in `SHA256SUMS.txt` there).

## Prior record

Searches (from this worktree, `031e2a6`):
- `/bin/grep -rlI "R-22\|R22\|FINALFIT" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
  → hits: `docs/TODO_CONSOLIDATED.md`, `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md`, and four `docs/exchange/` files
  (E2E grader, item 7, sync sequence). The R-22 rows that were read: `docs/TODO_CONSOLIDATED.md:99-101`, `:129`.
- The Beta review in scope: `…/20261207-162925-s134a/docs/exchange/from_beta/X-R22-FINALFIT_R2_BETA_REVIEW.md`, only "## Q2" and "## Q5".

Documents that already record the subject:
- `docs/TODO_CONSOLIDATED.md:99`: R-22 is IN REVIEW, NOT LANDED.
- `docs/TODO_CONSOLIDATED.md:129`: Step 5 study identity and run history, LL-15/LL-16. The row names "which code built a
  trial's score, which config ran the run" as open.

Labels: Q2/Q5 verification = NEW (this round). RISK-2 (code version not in the identity) = ALREADY RECORDED
(`TODO_CONSOLIDATED.md:129`). RISK-1 (device) = NEW as a named item. It falls under the "which config ran the run"
part of `:129`. Nothing here CHANGES A RULING.

Not searched: the host, ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/`.

## Verdict: 0 BREAK, 3 RISK (none blocks Q2/Q5), 1 NIT. Q2 HOLDS, Q5 HOLDS, scope HOLDS, mutants HOLD.

## 1. Q2 — study reuse binds the effective folds and dropout: HOLDS

Code: `meta_prediction_optimizer_anti_overfit.py:2240-2243` (identity gains `cv_folds`, `nn_dropout_override`),
`:2245-2250` (`_s115_effective_folds` = the S124 clamp), `:2252-2266` (`_s115_effective_dropout`, NN subprocess route only,
clamped [0, 0.9] like `train_single_trial.py:610`), `:2549` (the objective's KFold now uses the same helper, so the
stamped value and the split used are the same expression). The study is opened at `:2061` after `X_train_val` (`:1806`)
and `_cli_dropout` (`:4144`) are set.

Probe (`evidence_s138a/probe_q2.py`, real CLI, 2 trials, a fresh tree per case, sha256 of the old `.db` before and after run 2):

| case | run1 → run2 | reused | reason / identity | old study bytes identical | WARNING logged |
|---|---|---|---|---|---|
| Beta probe 1 (NN) | `--dropout 0.3` → `0.4` | False | `nn_dropout_override 0.3 -> 0.4` | yes | yes |
| Beta probe 2 (LightGBM) | `--k-folds 2` → `3` | False | `cv_folds 2 -> 3` | yes | yes |
| abbreviation | `--k-folds 2` → `--k-f 3` | False | `cv_folds 2 -> 3` | yes | yes |
| = form + abbreviation | `--dropout=0.3` → `--drop=0.4` | False | `0.3 -> 0.4` | yes | yes |
| none → override | (none) → `--dropout 0.3` | False | `None -> 0.3` | yes | yes |
| same-setting control | `--dropout 0.3` twice | True | dropout 0.3, folds 2 | n/a | no |
| same-setting control | folds 2 twice | True | folds 2 | n/a | no |
| clamp-equal | `--dropout 1.0` → `0.95` (both clamp to 0.9) | True | 0.9 | n/a | no |
| tree model ignores dropout | LightGBM `--dropout 0.3` → `0.4` | True | override None | n/a | no |

Every refusal took the fresh-study path: rc 0, a second `.db` was created, the final-fit `match` was true, and the old
file's sha256 was unchanged. In the package suite subset (`S115_REUSE_ONLY`), `base_compatible`, `base_folds_change`,
`base_dropout_change`, `base_dropout_same`, RM14 and RM15 all passed (6 passed). The 7th selected test,
`RM3_compatible_not_reused`, gave a KeyError because my `-k "compatible"` filter selected a job that
`S115_REUSE_ONLY` had excluded. That is a harness artifact. The 7 repro base kinds were run separately and all passed
(`reuse_repro.log`). The suite's own CLI checks compare `trial_rows` (`tests/test_s115_study_reuse.py:451`), not file
bytes. The probe above adds the byte check.

**Other settings that change a trial's score and still reuse the study (RISK, not required to fix):**
- **RISK-1 — device.** `--device` and the `S88_FORCE_LGBM_CPU` env decide whether LightGBM trains on GPU or CPU
  (`meta_prediction_optimizer_anti_overfit.py:1235`). `--device` also decides CatBoost's task type
  (`:1304-1305`). Tree trials train in-process on these settings. Neither setting is in the identity (`:2240-2243`)
  or in the study name (`:2035`). The probe case `device_cpu_to_cuda0` reused the study (reused True). In this CPU-only
  fixture both runs actually ran on CPU, so the probe shows only the reuse. The score difference between GPU and CPU
  was not measured. Effect on hit rate: unmeasured. To settle it, run the same LightGBM or CatBoost trial params on
  GPU and on CPU and compare the CV scores.
- **RISK-2 — code version.** The identity does not bind the sha256 of the trial code (the module or
  `train_single_trial.py`). A later change to how params are used reuses trials scored by the older code. The
  search-space replay check catches only changes to param names and ranges. The `_r22` marker covers only code from
  before the package. ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:129`.
- **RISK-3 — dormant.** The persistent-worker and vmap NN routes build jobs from `config` and do not forward
  `--dropout` (`:2422-2431`, `:2590-2598`). `_s115_effective_dropout` would still report the override. Both routes are
  refused at entry (`:2006`, `:3983`), so this cannot be reached today. If either route is re-enabled, the identity
  should be revisited.
- Not a risk: `--normalize-features` and `--use-leaky-relu` are hard-coded on the trial command (`:2396-2397`).
  `--allow-inline-nn-fallback` applies only to the final fit (`:3417`). Feature, manifest and Step 2 options change
  `feature_h`/`data_h` in the study name, or the `train_val_sha256`. The target and holdout options change y, which is
  hashed (`:2235`).

## 2. Q5 — the shim resolves --output-dir with the module's own parser: HOLDS

Code: `scripts/diagnostics/e2e_step5_shim.py:171-182` (hook `parse_known_args`; capture the first parser that declares
`--output-dir` and parses the process argv), `:184-195` (re-parse with `parse_known_args`; on a capture failure or
SystemExit it returns an error and never guesses a default), `:204-206`, `:397` (compare child: `argv[2:]` follows the
script, matching the child command built at MPO `:283-285`), `:405` (hook installed after the shim's own parse).

- Real CLI (package suite `tests/test_s115_step5_split_seed.py`, **9 passed**): S15 `--output-d PATH` and S16
  `--output-dir=PATH`. Both come after a literal `--output-dir`, so both also test "repeated, last wins". Each test
  plants a seed-valid stale sidecar in `models/reinforcement`. Both checks read the custom folder.
- Fake module C: `--output-dir a --output-d b --o=c` → the shim read `c/best_model.meta.json` (rc 0).
- Parser not captured (fake A: `parse_args(sys.argv[1:])`) → rc 1, with the error "the module's argument parser was not
  captured; output folder unknown". No default folder was read.
- Compare children get no `--output-dir` (MPO `:283-296`), so the parser default (`models/reinforcement`) is the folder
  the child wrote.
- **RISK-4 (theoretical, not the real Step 5).** Capture picks the *first* parser that declares `--output-dir` and
  parses argv=None. If the module ran a pre-parser first, the shim would resolve the folder with that pre-parser.
  Fake B: the shim reads `decoy_dir/` and fails, which is safe. Fake B2: a seed-valid stale sidecar was planted in
  `decoy_dir/`. The shim then **read the stale file and reported ok, rc 0**, while the module wrote
  `models/reinforcement/`. No module imported by Step 5 does this. Its imports were checked against every repo `.py`
  that both declares `--output-dir` and calls `parse_args()`/`parse_known_args()`: none overlap. The real-CLI S15/S16
  confirm that the right parser was captured.
- NIT: a captured parser whose `--output-dir` has a different `dest` makes `ns.output_dir` raise AttributeError
  (`:195`). The shim then crashes with a traceback instead of failing with a reason. This is not reachable with Step 5
  (dest `output_dir`, MPO `:3860`).

## 3. Scope: HOLDS

The s134a package still matches its own sha list. Diffing the 12 files against s134a: 8 are byte-identical, and 4
differ. The 4 are exactly the allowed files, and each changes only in the Q2/Q5 areas:
- the module: identity docstring and fields, two helpers, and the KFold line at `:2549` (34 changed lines);
- the shim: the parser capture, `_sidecar_split_check`'s argument, the compare call, and the hook install (43);
- `test_s115_study_reuse.py`: three kinds, RM14 and RM15, the study glob, and the checks (60);
- `test_s115_step5_split_seed.py`: S15, S16 and SM8 (63).

Diffs: `evidence_s138a/*.diff`.

## 4. Mutants: HOLD (each reds for its stated reason)

- RM14 (cv_folds dropped): run 2 reused the study (`reused True`, identity `cv_folds None`), so R15 reds. Mark hit 2×.
- RM15 (dropout dropped): run 2 reused the study (`reused True`, `nn_dropout_override None`), so R16 reds. Mark hit 2×.
- SM8 (literal-only lookup): in the `--output-d` run the shim read the **stale planted sidecar** in
  `models/reinforcement`, which passed the seed check, so the shim reported ok with rc 0. S15 reds on the sidecar path.
  S16 still passes because the literal lookup handles `=` (`evidence_s138a/SM8_od_abbrev_shim_summary.json`). This is
  exactly the bug Beta described.

No commits, no pushes, no pipeline, no GPU, no rigs.
