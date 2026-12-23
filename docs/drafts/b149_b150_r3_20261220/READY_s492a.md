# READY s492a — B149 + B150, round 3 (owner amendments, 2026-12-20)

Items B149 and B150, one package. Team Alpha build of the owner's ruled amendments (3:48 PM block, item 2; owner yes
3:41 PM). Next: a Claude attack, then Beta. Nothing here measures hit rate.

Base: 9b735e28323423e3f2fdfb70f989cf35dbb253f2 (worktree HEAD checked equal before any work; main at launch: same)
Proof and scratch: `~/s492a_scratch/` (details under "Proof and scratch locations").

## Prior record

### Searches run (worktree at BASE plus package_s481a.diff)

```
S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* \
   docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"
/bin/grep -rln "B150" $S
/bin/grep -rln "B149" $S
/bin/grep -rln "test_j6\|j6_selfplay" $S
/bin/grep -rln "land_defaults" $S
/bin/grep -rln "nn_nan_fill\|nn-nan-fill" $S
/bin/grep -rln "median fill\|median-fill\|train-fold median" $S
/bin/grep -rln "fstat\|S_ISREG" $S
```

### Documents that already decide, schedule or record the subject

- `docs/TODO_CONSOLIDATED.md:399` row B149, `:400` row B150, `:386` row B136 (j6's item), `:397` row B147
  (land_defaults `--part compare`, FIFO hang), `:586` (the s354a note that opened B149/B150).
- `land_defaults` hits in `docs/exchange/from_beta/` (X-CH14-DIAG R1/R3, X-SELFPLAY-NN R2/R3, X-B94-COMPARE R2,
  X-STEP5-VMAP-GUARD R1/R2, X-R22-FINALFIT R2/R3, X-LL7-LL8 R1) and `docs/exchange/to_gemini/X-B123-D3_R1...`: earlier
  rounds of the gate itself. None decides a B150 allowance.
- `fstat`/`S_ISREG`: `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md`,
  `docs/exchange/from_beta/X-F2-POINTER-READ_R1_BETA_REVIEW.md` (the fd pattern; Q3 below), and
  `docs/TODO_CONSOLIDATED.md:177` (hash open item S5, FIFO; landed `f2da380`).
- No hit for `test_j6`, `nn_nan_fill`, or median fill in the searched scope.
- The owner ruling of 3:48 PM is quoted in this run's brief only. It is not in any tracked file; `logs/` not read.
- Round input: `READY_s481a.md` (read in full): "For the owner" 2-7, Limits L2, L3, L5, Question for Beta.

### Labels

| Item | Label |
|---|---|
| j6 amended: byte freeze allows exactly the B150 fallback lines; behaviour half unchanged | ALREADY RECORDED (owner 3:48 PM item 2, j6 (a); READY_s481a For the owner 2) |
| New test: selfplay output unchanged for a NaN-token input, BASE against the package | ALREADY RECORDED (same ruling: "A test must show...") |
| land_defaults amended (the two B150 additions allowed) and its non-vacuity gate fixed | ALREADY RECORDED (same ruling; READY_s481a For the owner 3, lines 356-365) |
| `--nn-nan-fill-warn-fraction` default 0.5 | ALREADY RECORDED (same ruling: "accept as the registered default"); no change |
| F4 its own row | ALREADY RECORDED (same ruling; owner 1:05 PM); not touched in code |
| Two NN paths with no scaler, a limit | ALREADY RECORDED (same ruling; READY_s481a L3) |
| F3 by path, not fd: to Beta as Q3; median fill to Beta beside train-mean | ALREADY RECORDED (same ruling) |
| The amended j6 now also requires the B150 lines (red on a loader without them) | NEW (a consequence of "exactly"; see Limits A2) |
| Four new land_defaults mutants (B1-B4) and one meta-gate (N1) | NEW (tests only) |

No item CHANGES A RULING.

### Not searched

The Zeus and rig hosts, ser8 archives, the private repository, project files not in the repository, git-ignored
`logs/e2e_session/OWNER_RULING_*`, other worktrees.

## Inputs and apply

- `~/b150_amend_inputs/SHA256SUMS_lead`: `sha256sum -c` all 5 OK.
- `git apply --check` then `git apply` of `package_s481a.diff` on BASE: **applied clean**. Three trailing-whitespace
  warnings come from the diff's own `+` lines (the same three s481a saw). No rejects.

## What was built (this round only; line numbers on NEW)

Only test files change. No code file changes in this round.

1. **j6 amended** — `tests/test_b136_step5_all_families_failed.py`
   - `:813-876` new: `_J6_B150_READ_LOOP` (the 18 lines of the ijson read loop at c832b4f) and
     `J6_B150_FALLBACK_EDITS`, three (old lines, new lines) pairs. Together they are exactly the B150 (ii) fallback:
     the ijson import moved ahead (`data = None`, `except ImportError: ijson = None`, `if ijson is not None:`); the
     read loop wrapped in `try:` (one more indent level, no other change) with its `except (ValueError,
     ijson.JSONError):` block; the arrays built only when ijson read the whole file; `json.load` moved to
     `_b150_json_rows`.
   - `:878-885` new: `_j6_apply_b150_edits` applies the pairs to the c832b4f body. Each old block must occur exactly
     once.
   - `:888-916` `test_j6_selfplay_and_the_loader_keep_their_zero_fill`: `survivors_to_xy_step5` is still frozen byte for
     byte. `load_survivors_with_features` must equal the c832b4f body with exactly those edits applied, byte for byte.
     The behavioural half (`:909-916`: absent target 0.0, X and y equal to selfplay's `survivors_to_xy_step5`, B136
     refuses the same file) is unchanged.
2. **New test** — `tests/test_b150_selfplay_nan_token_s492a.py` (new file, 128 lines),
   `test_selfplay_output_unchanged_for_a_nan_token_input` (`:111`). One synthetic file with `NaN`, `Infinity` and
   `-Infinity` tokens, an absent feature and an absent target. The same probe runs on the BASE_SHA tree (`git archive`)
   and on this checkout, each in its own process, and the two output files must be equal byte for byte. The probe
   records, for input_profile `selfplay` and `step5`: the raw read (`_load_survivors_raw`, row count and the sha256
   record), X, y and names (`_survivors_to_xy`, sha256 of the bytes), and `InnerEpisodeTrainer.train` for lightgbm,
   xgboost, catboost and neural_net on CPU. Left out: training times, process ids, peak RSS, and the two paths
   (`VOLATILE`, `:46`). The probe runs in its scratch folder, and the test asserts it wrote nothing into either
   code root. Non-vacuity asserts: the tokens reach selfplay's X as NaN/Infinity with no fill under
   `selfplay`; under `step5` the tokens sit in the excluded `score` column, X is finite, and the NN trains through
   the changed `train_neural_net`; under `selfplay` the NN arm refuses ("Non-finite values"), as at BASE.
3. **land_defaults amended** — `tests/test_ch14_diag_land_defaults.py` (`--part single`)
   - `:880-886` `B150_NN_ARGV_PAIR = ["--nan-fill", "train_mean"]`, `B150_SIDECAR_KEY = "nn_nan_fill"`.
   - `:889-905` `b150_strip`: on the NN, every NEW child call must hold the pair exactly once (adjacent, and no other
     `--nan-fill`); it is removed. On a tree family, no call may hold it.
   - `:908-913` `child_argv_match_b150`: the old `child_argv_match` on the calls with the pair removed.
   - `:916-947` `_top_keys`, `b150_additions`: over every JSON file both runs wrote, the NEW top-level keys (after the
     same set-aside `structure()` applies: `_drop_training_input`, `scrub`) differ from BASE_REV's by exactly
     `{nn_nan_fill}` on the NN and by nothing on the trees; nothing removed; and `b150_strip` holds.
   - `:716-738` `structure(run, rels, b150=False)`: with `b150=True` (NEW runs only) the top-level key `nn_nan_fill` and
     its subtree are left out of the key-path set, and nothing else.
   - `:1585`, `:1594-1595` main loop: `*_structure_equals_base` uses `b150=True` on the NEW run;
     `*_child_argv_equals_base` uses `child_argv_match_b150`; new gate `LAND.<fam>.<n>_b150_additions_exactly` for
     new_default and new_legacy.
   - `:1596-1614` **non-vacuity fix**: `nonvacuity_full_changes_child_argv` removes the B150 pair from the full run's
     calls first (and requires it there), so the gate again shows what `--diagnostics-level full` itself adds. New
     meta-gate `MUTANT N1_full_adds_only_the_b150_pair`: NEW calls that add only the pair pass the s481a form and fail
     the amended one.
   - `:1222`, `:1239-1240` S05 and S06 meta-checks ("missed by the R1 gate") use the amended R1 gates.
   - `:1667-1684` four new mutants (NN): B1 a third NN argv item next to the pair; B2 the pair gone; B3 a third sidecar
     key `nn_nan_fill_extra`; B4 the `nn_nan_fill` key gone. `:1734-1747` the mutant loop: the argv target uses the
     amended match; new target `b150_additions` (structure with the allowance, plus `b150_additions`).
   - `--part compare` is not changed and not run (row B147).
4. **`--nn-nan-fill-warn-fraction` default 0.5**: no change. Checked: registry
   `agents/registry/parameter_registry.py:458-466` (FLOAT, 0.0-1.0, default 0.5); argparse
   `meta_prediction_optimizer_anti_overfit.py:4804` (default `B150_FILL_WARN_FRACTION_DEFAULT`, `:350` = 0.5);
   `agents/watcher_applied_types.py` `_f(0.0, 1.0)`. They agree (printed by import, 16:45). Gated by
   `tests/test_b150_r2c_s481a.py::test_b3_b4_registered_equal_to_argparse` (passes on NEW).
5. **READY**: Limits and For Beta below.
6. **F4**: not touched. It is its own row (owner 1:05 PM and 3:48 PM). The row is the lead's to write.

Not edited: `docs/TODO_CONSOLIDATED.md`, `CLAUDE.md`, any code file.

## Tests and results

Lane clones under `~/s492a_scratch/proof/` (`git clone --shared` of the worktree, detached at BASE; NEW = BASE +
package_s481a + this round, copied in). Each suite in its own process and `--basetemp`, `CUDA_VISIBLE_DEVICES=''`,
`~/venvs/torch`. Load average 36-45 (another proof ran on the host). Logs: `~/s492a_scratch/proof/logs/`, copied to
`proof_logs/` in this folder. The clones got the tracked and untracked package files, not the git-ignored `.json`/`.log`
result files of the drafts folders (no suite reads them).

| Suite | BASE | NEW |
|---|---|---|
| `tests/test_b136_step5_all_families_failed.py` | 210 passed (306 s) | **210 passed** (306 s). s481a's NEW-only red (j6) is gone |
| `tests/test_b150_selfplay_nan_token_s492a.py` (new; builds BASE itself) | — | 1 passed (23 s; final file, run in the worktree with `--basetemp ~/s492a_scratch/bt/sp4`; the lane run of the earlier form also passed, 28 s) |
| `tests/test_ch14_diag_land_defaults.py --part single` (builds BASE itself) | — | **117/117 gates, 18/18 mutants** (983 s). s481a: 98/104, 11/13 |
| `tests/test_b150_nn_nan_fill.py` (package, unchanged) | — | 24 passed (279 s) |
| `tests/test_b150_r2c_s481a.py` (package, unchanged) | — | 13 passed (83 s) |
| `tests/test_b149_attack_s472a.py` (package, unchanged) | — | 20 passed, 2 xfailed (f1, f4: L1, L2) |
| `tests/test_b149_long_int_guard.py` (package, unchanged) | — | 35 passed (1060 s under load) |
| `scripts/todo_landing_check.py` (NEW only, as the rule says) | C2 line 436 red | C1 red (code changed, no row change: the lead's at landing) and C2 line 436 red, the same as BASE |

Which suites: the three test files this round changes or adds, and from s481a's table the four package test files.
No code file changed this round, so no other suite imports a changed path. `test_selfplay_nn.py` was not re-run: no
selfplay file changed (s481a: equal both sides).

## Mutants

All logs under `~/s492a_scratch/mut/` and copied to this folder (`mutants_s492a_result.log`).

**j6** (`j6_mutants_s492a.py`; one text change each; MPO mutants through the test's own `B136_MPO` hook, selfplay
mutants in a farm with real copies): 8 of 8 KILLED, control J0 passes.

| Mutant | Change | Killed by |
|---|---|---|
| J0 | control, unchanged copy | passes |
| J1 | one other body line: `exclude_features` loses `'confidence'` | j6 byte check (loader) |
| J2 | a comment line outside the B150 lines | j6 byte check (loader) |
| J3 | a line inside the re-indented ijson loop (`0.0` to `0`) | j6 byte check (loader) |
| J4 | a line inside the allowed B150 lines (`except ValueError:`) | j6 byte check (loader) |
| J5 | the json-path zero-fill of an absent target to 1.0 | j6 byte check (loader) |
| J6 | one line added to the body | j6 byte check (loader) |
| J7 | `survivors_to_xy_step5`, one line (a trailing comment) | j6 byte check (selfplay) |
| J8 | `survivors_to_xy_step5` zero-fill to 1.0 | j6 byte check (selfplay) |

Also: the amended j6 against BASE's loader (no B150 lines) is red. The edits are required, not only allowed (Limits A2).

**Selfplay NaN-token test** (`sp_mutants_s492a.py`; farm with real copies of `selfplay_orchestrator.py`,
`train_single_trial.py`, `selfplay_fold_worker.py`, `inner_episode_trainer.py`): 4 of 4 KILLED, control P0 passes,
one equivalent mutant survives.

| Mutant | Change | Result |
|---|---|---|
| P0 | control | passes |
| P1 | `train_neural_net` default `nan_fill='train_mean'` (package code) | KILLED (selfplay's step5 NN arm now fails: "nan_fill needs the legacy_zero_std scale guard") |
| P2 | the NN result always carries `nan_fill` (package code) | KILLED by the byte comparison (the fold record carries the result keys) |
| P3 | selfplay reads NaN/Infinity tokens as 0.0 | KILLED (non-vacuity assert) |
| P4 | selfplay step5 profile: absent feature 1.0 | KILLED by the byte comparison |
| P1a | omitted `nan_fill` read as `train_mean` after the check | SURVIVES: equivalent on selfplay's path. Selfplay passes `scale_guard='value_constant'`, whose branch comes first and is unchanged, so the output is the same |

The table is the run on the final test file (`mut/sp/result.log`). Two earlier runs, on the form before the
catboost_info fix below, gave the same verdicts (`mut/sp_run1/`, `mut/sp_run2_p1/`).

**A defect I found and fixed in my own test:** its first form ran the probe with the code root as working
directory, so CatBoost wrote `catboost_info/` into the worktree root (16:37; the mutant farms symlinked it, so it was
written again at 16:46). The probe now runs in its scratch folder, the test asserts the code root is unchanged, and
the stray folder was removed. The land_defaults run is not affected (it has its own root gate, which passed).

**land_defaults** (`--part single`, its own MUTANT gates; log `proof_logs/ld_single_new3.log`): **18 of 18 killed**,
117/117 gates.

- The six s481a reds now pass: `neural_net.new_default/new_legacy_child_argv_equals_base` (the pair removed, then
  equal), `neural_net.new_default/new_legacy_structure_equals_base` (5 files, `nn_nan_fill` set aside), S05 and S06
  ("R1 child-argv gate PASS (missed)", "R1 structure gate PASS (missed)" again, so the meta-checks show their point).
- New gates pass: `LAND.<fam>.new_default/new_legacy_b150_additions_exactly` (NN: added
  `{best_model.meta.json: [nn_nan_fill]}`, removed nothing, "B150 pair in each of 5 NN call(s)"; trees: nothing added,
  "no B150 flag").
- Non-vacuity: `neural_net.nonvacuity_full_changes_child_argv` passes on what full itself adds (`--dead-unit-definition`,
  `--diagnostics-level`, `--diagnostics-run-id`, `--diagnostics-run-started-at`, ...), the pair removed first.

| Mutant | Gate that kills it |
|---|---|
| N1 NEW calls add only the B150 pair (full adds nothing) | amended `nonvacuity_full_changes_child_argv` (the s481a form passes it: "missed") |
| B1 a third NN argv item next to the pair (`--normalize-features`) | `neural_net.child_argv_equals_base` ("trial call 0 differs") |
| B2 the pair gone | `neural_net.child_argv_equals_base` ("pair found 0 time(s)") |
| B3 a third sidecar key `nn_nan_fill_extra` | `b150_additions` target (structure differs; added `[nn_nan_fill, nn_nan_fill_extra]`) |
| B4 the `nn_nan_fill` key gone | `b150_additions` target (added `{}`, the NN needs `{nn_nan_fill}`) |
| S04 an extra NN child flag at legacy | `neural_net.child_argv_equals_base` ("final call differs outside --params: ['--diagnostics-level', 'legacy']"); under s481a's form this gate was already red from the pair on every NEW NN run (READY_s481a :358-360), so that kill did not isolate the flag |
| S01, S02, S03, S05, S06, V2, V3, V4, four `r22_marker_mapping_removed` | unchanged gates, all killed |

A first run of this round (`proof_logs/ld_single_new2.log`, 109/117, 18/18) had `_top_keys` read raw keys: it counted
the four keys later landings added and that this script sets aside (`final_fit_settings`, `optuna_study_reuse`,
`step5_split`, `step5_study_marker`), so the 8 new `b150_additions_exactly` gates were red on every family, and B3/B4
were killed for that reason. Fixed (`_top_keys` uses the same set-aside); the second run is the result above.

## Limits

- A1 (owner 3:48 PM: "The two NN paths with no scaler: a limit"). Two NN paths have no input scaler and no B150 fill.
  A NaN there stays NaN, as at BASE. Both are off the default path. Line numbers on NEW:
  - the inline fallback `MultiModelTrainer._train_neural_net`,
    `meta_prediction_optimizer_anti_overfit.py:1773` (class `:1721`). Reached only through `self.trainer.train_model`
    at `:4235`, when the NN subprocess failed and `--allow-inline-nn-fallback` (`:4780`) is set.
  - the in-process `_run_model_comparison`, `meta_prediction_optimizer_anti_overfit.py:2588`, called at `:2584` when
    `self.compare_models` is set. A real compare run goes through `_s88_run_compare_models` instead (`main`, `:4883`,
    when `S88_COMPARE_MODELS_CHILD` is not set).
  (READY_s481a gave `:1724` for the first; the def is at `:1773` on NEW.)
- A2: the amended j6 requires the B150 lines: the c832b4f body alone is red too. A later change that removes the
  fallback, or any other change to the loader body, must amend J6_B150_FALLBACK_EDITS. The failure message then says
  "changed since c832b4f beyond the allowed B150 lines".
- A3: the selfplay test covers selfplay's read, X/y (both profiles) and `InnerEpisodeTrainer.train` for the four
  families on CPU. It does not run the orchestrator CLI end to end (episodes, policy candidates, telemetry); those
  read the same X/y and training results. Under the `selfplay` profile a NaN/Infinity never reaches
  `train_neural_net`: the NN arm refuses non-finite X first, at BASE and on NEW. XGBoost refuses Infinity under that
  profile, at BASE and on NEW (recorded and compared, not asserted).
- A4: land_defaults `--part compare` was not changed and not run (row B147). Its CMP gates still compare child argv
  with the old `child_argv_match`. The compare children are Step 5 processes, not NN trial workers; whether the B150
  default changes their argv was not measured here.
- A5: `b150_additions` reads top-level keys of every JSON file both runs wrote. A deeper new key in a file other than
  the sidecar is caught by the existing byte or structure gates, not by this one.
- A6: L1 (B149 F1), L2 (B149 F4), L4-L9 of READY_s481a stand unchanged.
- A7: Gate 22 is expected red on the new untracked `.py` files (the new test, the two mutant drivers in this folder);
  its allowlist was not touched. `todo_landing_check` C1 is the lead's at landing.
- A8: CPU only. Nothing here measures hit rate.

## For Beta

- **Q1. Is train-fold mean the right default for the NN fill?** (owner: "Median fill goes to Beta next to the direct
  question on train-mean.") Built: NaN-safe mean and std on the finite train-fold cells; each NaN/Infinity cell
  becomes the train mean (0 after scaling) in train, validation and predict; a column with no finite train cell is 0
  everywhere. The alternative the owner names: **train-fold median fill**. It is robust to outliers in a column. The
  fill value is no longer 0 after scaling, so the checkpoint and Step 6 would carry one more saved vector. Not built.
  The other alternatives (zero before scaling, missing-indicator columns, refuse, drop rows, off) are in
  READY_s481a "Question for Beta" 1 (b)-(f).
- **Q3. F3 is checked by path, not on the opened file descriptor** (READY_s481a L5). `_b149_long_int_fault` calls
  `os.stat` on the path and refuses a path that exists and is not a regular file, before any open. The file is then
  opened by path. A file swapped for a FIFO between the stat and the open is not caught. The F2-pointer pattern
  (one non-blocking open, `fstat` on that fd, refuse a non-regular file; `docs/exchange/to_beta/X-F2-POINTER-READ_R1_
  ALPHA_REVIEW_REQUEST_pointer_read_once.md:65,82`) would catch it. B136's check and the loaders also open by path
  after it. Does the by-path check meet the 1:05 PM ruling? The fd form is not built.
- **Limit stated for Beta:** the two NN paths with no scaler (Limits A1). A NaN there is NaN, as at BASE.
- **F4** (B149, a long exponent `1e<30 digits>` makes ijson raise `decimal.InvalidOperation`, uncaught; READY_s481a
  L2): its own row by owner ruling. Not part of this package. Gate `test_f4` stays strict xfail.

## Stopped on

Nothing stopped. Every item of the brief was built and tested. The open points are Beta's (Q1, Q3) and the lead's
(F4 row, B150/B149 row updates, `todo_landing_check` C1 at landing).

## Package files

- `package_s492a.diff`: cumulative against BASE_SHA (rounds 0-3; code, tests, drafts r0-r3 including the git-ignored
  result files). Checked: in a fresh clone at BASE it applies clean (`git apply --check`, then `git apply`; the same
  three trailing-whitespace warnings), and all 59 package files are byte-equal to this worktree.
- `r3_only_s492a.diff`: this round only, against BASE + `package_s481a.diff` (git trees built from temporary index
  files). It holds the three test files and this folder; no code file. It reverse-applies clean on the package tree.
- Neither diff contains itself or `SHA256SUMS`.

## Proof and scratch locations

All under `~/s492a_scratch/` (outside the worktree). Remove at landing: byte-check, `chmod -R u+w` on the exact path,
then `rm -rf`.
- `proof/` — `run_lane.sh`, `new_files.txt`, `logs/` (one log per suite, `_summary.txt`). Every lane clone was
  removed after its run: `new_b136`, `base_b136`, `new_misc`, `new_ld` (stopped by me before the N1 meta-gate),
  `new_ld2` (the 109/117 run), `new_ld3` (the final land_defaults run), and `verify` (the package check below).
- `mut/` — `j6_mutants.py`, `sp_mutants.py`, `j6/` (final run), `j6_run1/` (before a message-only edit), `sp/` (final),
  `sp_run1/`, `sp_run2_p1/`, `sp_final.out`,
  `j6_basempo/` (farms and logs).
- `idx/` (temporary git index files `new`, `old`, `files.txt`, and the two diffs as built; `git write-tree` put
  loose objects in the shared object store, no ref), `snap481/`, `pkg481_files.txt` (the s481a package applied, the reference for `r3_only_s492a.diff`), `bt/` (my first
  runs of the new test), `logs/`, `fdiff.py`, `patch_ld.py`, `mpo_c832.py`.
- In the worktree: the package files and this folder only.
