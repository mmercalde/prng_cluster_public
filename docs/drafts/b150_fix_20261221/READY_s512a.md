# READY s512a — B150 fix round (rows B149 and B150), the last round

Team Alpha build (Claude). It answers Team Beta's three LIVE objections and two suggestions of X-B150-NN-NAN-FILL R1,
as the owner ruled at 2:50 PM on 2026-12-21: fix Q9, Q4, Q3 and Q7 here; Q2 is its own row and is NOT built here; Q5
stays deferred. Next: a Claude attack, then Beta R2 on `fix_only_s512a.diff`, then the landing proof.
Nothing here measures hit rate.

Base: 34caccf5f44b980b4e59a5b2e695005a85db8f00 (worktree HEAD checked equal before any work; main at launch: same)
Proof and scratch: `~/s512a_scratch/` (details under "Scratch location"). No proof folder inside the worktree.

## Prior record

### Searches run (worktree at BASE plus package_s499a.diff)

```
S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* \
   docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"
/bin/grep -rl -- "<pattern>" $S      # /bin/grep: the shell grep skips git-ignored files
```

| Pattern | Files | Reading |
|---|---|---|
| `B150` | 5 | TODO row `:400`; `DEFERRED.md:59` (Q5); `LEDGER.md:166`; the R1 request and review |
| `B149` | 3 | TODO row `:399`; the R1 request and review |
| `nn_nan_fill\|nn-nan-fill` | 2 | the R1 request and review only |
| `fit_identity\|fit identity` | 6 | TODO; X-R22-FINALFIT R2/R3 Alpha replies and R3 review; X-CONSOLE-O2-TRUST R2 (another subject) |
| `_r22\|R-22` | 15 | TODO `:163` (R-22, landed `d6b2e54`), `:168` (RISK-1 backend row), `:194` (Step 5 study identity row); X-R22-FINALFIT R1-R3; X-PROOF-ROUTINE; sync note |
| `study reuse\|reuse identity\|reused=True\|study_identity` | 17 | X-R22-FINALFIT R1-R3 (the governing design); Step 1 search-record proposals (Step 1, another subject); other threads by keyword only |
| `non-finite location\|every non-finite\|location of every` | 3 | X-B94-COMPARE R1/R2 (B94, another subject); the R1 request |
| `warnings_bound\|warning bound\|B150_NN_FILL_ABOVE_FRACTION` | 2 | the R1 request and review only |
| `as_written` | 7 | X-1B-STEP6-NN R1 (request, review), X-LL6-BUNDLE R1, X-LL7-LL8 R1 (request, review), the B150 review |
| `land_defaults` | 42 | TODO rows (B147 and others); CH14-DIAG, SELFPLAY-NN, VMAP-GUARD, B94, R22, LL7-LL8 reviews |

Also read: `docs/TFM_SESSION_HANDOFF_20261207_ADDENDUM_19.md:1-20`; `docs/CHAPTER_6_AUDIT.md:179-189`; TODO rows
`:369` (B119) and `:371` (B121). Owner rulings: only `~/b150_fix_inputs/RULINGS_b150_fix.txt` (checked by
`SHA256SUMS_lead`).

### Documents that decide or record the subject

- **R-22 study reuse, the design followed for Q9.** `X-R22-FINALFIT_R2_BETA_REVIEW.md:62-66` (Q2 LIVE: bind reuse to
  the effective fold count and dropout override; keep the warning and fresh-study path) and
  `X-R22-FINALFIT_R3_BETA_REVIEW.md:56-60` (closed: the identity mirrors what reaches the trial; "Tree models record
  no NN override"); owner `OWNER_RULING_r22_r1_no_halt_20261207` as listed in `ADDENDUM_19.md:8` ("refuse study reuse
  with a message, no halt, old study untouched"); TODO `:163`, `:194`. Code: `_s115_fit_identity`,
  `_s115_identity_problems`, `_s115_open_study`.
- **Owner ruling behind Q4** (2026-12-20, quoted in the rulings file): "Record the location of every non-finite cell
  and refuse only when one is in the effective target."
- **as_written.** `X-1B-STEP6-NN_R1_BETA_REVIEW.md:55-59` (Q2: read the scaler from the resolved checkpoint);
  `X-LL7-LL8_R1_BETA_REVIEW.md:52-60` (Q3: keep `as_written` as a historical replay only where saved provenance shows
  Step 6 scored without the scaler). This round keeps that capability for every model whose sidecar has no
  `nn_nan_fill` block (all models made before B150).
- **Compare forwarding (Q2's mechanism).** `docs/CHAPTER_6_AUDIT.md:179-189`; TODO `:369` (B119). Not touched.
- **Backend in the study identity.** TODO `:168` (R-22 RISK-1). Not touched.
- **Q5.** `docs/exchange/DEFERRED.md:59`. Not touched.

### Labels

| Item | Label |
|---|---|
| Q9: NN fit identity carries the effective fill policy and its version; absent = legacy = no fill | ALREADY RECORDED (Beta R1 Q9; owner 2:50 PM item 1). Built in the R-22 design, no new mechanism |
| `STEP5_STUDY_MARKER` stays `_r22` (the identity key carries the version) | NEW, a design statement; Beta R1 Q9: "A marker bump alone cannot distinguish two current settings." |
| Q4: complete location record (row ranges) beside the 20-cell display | ALREADY RECORDED (owner ruling 2026-12-20; Beta R1 Q4) |
| Q4: B136's refusal names every non-finite target row | ALREADY RECORDED (same) |
| Q4: every warning named, the final fit's included; zeroed cells counted; missing record recorded | ALREADY RECORDED (Beta R1 Q4; owner 2:50 PM) |
| Q3: refuse a fill-on model whose scaler read lacks the policy or zero list | ALREADY RECORDED (Beta R1 Q3 SUGGESTION; owner 2:50 PM) |
| Q7: land_defaults full-mode control tightened | ALREADY RECORDED (Beta R1 Q7 SUGGESTION; owner 2:50 PM) |
| Q2 (compare drops `--test-holdout`) | ALREADY RECORDED as its own row (owner 2:50 PM). Not built |
| Q5 (schema selection) | ALREADY RECORDED, deferred (`DEFERRED.md:59`). Not built |
| Non-finite cells outside the selected matrix (excluded `score`, a shadowed top-level target) | ALREADY RECORDED as Beta R1 Q4 point 1. Not recorded by this round: a limit, for the owner |

No item CHANGES A RULING.

### Not searched

The Zeus and rig hosts, ser8 archives, the private repository, project files outside the repository, the git-ignored
`logs/e2e_session/OWNER_RULING_*` files (only the rulings file in the inputs was read), other worktrees.

## Inputs and apply

- `sha256sum -c SHA256SUMS_lead`: 5 of 5 OK.
- `git apply --check` then `git apply` of `package_s499a.diff` on BASE: **applied clean**. Warnings only: 17 lines
  with trailing whitespace, from the diff's own `+` lines (drafts logs). No rejects.

## What changed, item by item (line numbers on NEW)

### Item 1 — Q9, study reuse binds the fill policy

- `meta_prediction_optimizer_anti_overfit.py:352-356`: `B150_NN_FILL_POLICY = "train_mean"`,
  `B150_NN_FILL_POLICY_VERSION = 1`.
- `:3021-3030` `_s115_fit_identity`: the identity dict is built as before; for `model_type == "neural_net"` only, it
  gains `nn_nan_fill_policy`. The dropout line keeps its exact text (test_s115's mutant RM15 matches it).
- `:3032-3040` new `_b150_effective_fill_policy`: `"train_mean@v1"` when the NN trial workers get `--nan-fill`
  (the subprocess route under `--nn-nan-fill on`; it reads `_b150_nan_fill_argv`, the same source as the child
  command), else `None`. The warn fraction is not read.
- How it binds: `_s115_identity_problems` already compares `stored.get(k) != identity.get(k)` over both key sets. A
  study made before B150 has no key, which reads as `None`, the same as `off`. So: on vs off, off vs on and legacy vs
  on differ and go down the existing warning and fresh-study path (`_s115_open_study`, old study untouched, no
  halt); off vs legacy and on vs on are reused as now. Tree identities are byte-for-byte as before (no key).
- Why not the marker: the R-22 design binds each setting that changes a trial's score into the identity (folds,
  dropout); the marker separates code generations, and cannot tell two current settings apart (Beta R1 Q9).
- Tests (`tests/test_b150_fix_s512a.py`), real `_s115_open_study` and `_optuna_objective` on an in-memory Optuna
  storage; the fold dispatch is replaced by the real CPU trainer `train_single_trial.train_neural_net` with the
  `--nan-fill` the optimizer would pass (Beta's probe: 120x6, every fifth row NaN in column 4, 3 folds, 1 trial
  per opening):
  - `test_q9_identity_carries_the_policy_and_its_version_nn_only` (`:140`)
  - `test_q9_on_then_off_never_selects_the_on_trial` (`:151`): the off trial fails (NaN fit); the returned study has
    no COMPLETE trial and `best_trial` raises. **Red before: "off run would select the on trial (0.0944...)"**, the
    symptom Beta measured.
  - `test_q9_off_then_on_goes_to_a_fresh_study` (`:168`)
  - `test_q9_legacy_then_on_goes_to_a_fresh_study_and_legacy_then_off_is_reused` (`:176`); reason names
    `nn_nan_fill_policy None -> 'train_mean@v1'`
  - `test_q9_same_policy_is_reused` (`:190`)
  - `test_q9_warn_fraction_changed_alone_is_reused` (`:200`)
  - In each, `best_trial` comes only from trials stamped with the current policy.
  - BASE+s499a: 6 of 6 red. NEW: 6 of 6 green.

### Item 2 — Q4, every non-finite location

- `meta_prediction_optimizer_anti_overfit.py:384-399` `_b150_nonfinite_record`: adds `locations`,
  `locations_form`, `locations_sha256`. `first_cells` (20) stays as the short display.
- `:403-432` new `B150_LOCATIONS_FORM`, `_b150_row_ranges`, `_b150_ranges_text`, `_b150_row_ranges_from_rows`.
- **Form chosen: per-column, per-kind inclusive row ranges, inline in the sidecar** (`step5_nonfinite_features`):
  `{column: {nan|posinf|neginf: [[first_row, last_row], ...]}}`, plus its sha256 (compact JSON, keys sorted). Why:
  the record stays in the file the run already hashes and the model folder already carries; no new output file,
  so no new hash entry, no new file for land_defaults, the moved-folder logic or the as_written reader; the known
  producer (Step 3, one window) writes whole NaN columns, which are one range each.
- **Size, 66,577 x 91 with five columns NaN in every row:** `locations` 192 bytes; the whole
  `step5_nonfinite_features` record 2,009 bytes (`test_q4_size_...`, measured). Worst case: see Limits.
- B136's refusal (non-finite effective target; no sidecar is written): `_see` (`:535-540`) now keeps every row with
  its kind (`_b150_target_kind`, `:474`), not the first 20. `main` (`:4969-4976`) keeps the 20-row display
  (now "first 20 of N shown") and adds one line: `ERROR: [B150] every non-finite effective target row (N), by place
  and kind: features.holdout_quality NaN: rows 3-8, 13; holdout_quality Infinity: rows ...` (`_b150_target_record`,
  `:490`). It goes to stderr, which the run's log keeps.
- Tests: `test_q4_two_matrices_with_201_nans_give_different_records` (`:209`, Beta's case: same display, different
  `locations` and sha256); `test_q4_locations_recover_every_cell_and_kind` (`:234`, 300x7 random NaN/+Inf/-Inf:
  the cell set recovered from `locations` equals the true set); `test_q4_size_...` (`:254`);
  `test_q4_b136_refusal_keeps_every_target_row_recoverable` (`:339`, real Step 5 CLI, 35 targets, 3 kinds, 2 places:
  every row parsed back from the log line; no sidecar). BASE+s499a: 4 of 4 red. NEW: green.
- Amended package test: `tests/test_b150_nn_nan_fill.py:370-371` (`test_r3`): `where` entries now carry the kind.

### Item 3 — Q4, every warning

- `_b150_fill_warnings` (`:447-463`): no bound; returns every entry and the total.
- `_b150_note_fill` (`:4183-4204`): an accepted worker result without `nan_fill_record` is recorded in
  `missing` (fit, trial), never skipped; folds past `B150_FILL_MAX_FOLDS` are kept aside (`cv_over`) for their
  warnings (the sidecar's `cv_folds` display stays bounded).
- `_b150_fill_sidecar` (`:4224-4258`): warnings read every fold (the over-bound ones included) and the final fit; each
  warning and each missing record is logged; new keys `cells_filled_nonfinite`, `cells_finite_zeroed`,
  `fill_records_missing`, `warnings_complete: true`; `cells_filled_listed` now counts the finite validation cells
  zeroed by an all-missing column; `warnings_bound` is gone (there is no cut).
- Tests: `test_q4_beta_case_200_rows_two_all_nan_columns_10_folds` (`:422`, real Step 5 CLI, `--trials 2
  --k-folds 10`): 22 warnings, 22 named in the sidecar, the same 22 (column, fold) pairs in the log, 2 for the final
  fit; and `locations` for the two columns. **Red before: `assert (22 == 20)`**, Beta's measurement.
  `test_q4_equality_boundary_and_the_final_fit_after_many_warnings` (`:387`: 30 CV warnings then the final fit; a
  fraction equal to the threshold is not named, one above is); `test_q4_folds_past_the_sidecar_bound_are_still_named`
  (`:405`); `test_q4_zeroed_finite_cells_are_counted_and_a_missing_record_is_recorded` (`:413`). BASE+s499a: 4 of 4
  red. NEW: green.
- Amended package test: `tests/test_b150_r2c_s481a.py:205` (`test_b3_warning_rule_unit`): 30 warnings now give 30
  entries (it pinned the cut at 20).

### Item 4 — Q3, refuse a lost fill policy

- `models/inference_bundle.py:151-153` `load_nn_scaler`: `nan_fill_zero_columns` is `None` (not `[]`) when the
  checkpoint has a policy but no list.
- `:157-178` new `nan_fill_problem(meta, sc)`: when the sidecar's `nn_nan_fill.setting` is `"on"`, refuse when the
  scaler read has no input scaler, no policy, another policy, or no zero-column list. No block (off, or older):
  `None`, never refused.
- `:320-322` `load_inference_bundle`: called after the scaler read and before the bundle exists, for both
  `scaler_source` values; raises `BundleError` with a plain message.
- `prediction_generator.py:688` `_load_nn_scaler` keeps what it read; `:723-728` `_require_nn_normalisation` makes
  the same check right after the "scaler not loaded" check, before any forward pass (`NNNormalisationError`).
- Tests: `test_q3_intact_model_scores_a_nan_row_both_sources` (`:475`, control: `resolved` and `as_written` both
  score a NaN row finite); `test_q3_moved_folder_as_written_is_refused_resolved_still_scores` (`:483`, Beta's case);
  `test_q3_checkpoint_without_policy_or_zero_list_is_refused_bundle_and_step6[policy|zero_columns|both]` (`:502`);
  `test_q3_old_or_off_model_behaves_as_before` (`:526`, control: no block and no keys: loads, NaN row scores NaN, as
  before). The model is one real Step 5 NN fit (CPU, synthetic rows). BASE+s499a: 4 of 4 refusal tests red ("DID NOT
  RAISE"), both controls green. NEW: 6 of 6 green.

### Item 5 — Q7, land_defaults full-mode control

- `tests/test_ch14_diag_land_defaults.py:1604-1607`: the non-vacuity gate now also needs `len(cf) == len(cb)` and
  the adjacent `["--diagnostics-level", "full"]` in the final call (`cf[-1]`). The old subset rule for the other
  calls stays. The block keeps its first and last lines, so s496a's `test_c7` still cuts it out unchanged.
- Tests: `test_q7_full_mode_control_needs_equal_counts_and_full_on_the_final_fit` (`:588`), the real gate lines
  executed, six cases: control (pass); Beta's two (final winner's parameters changed with no diagnostic flag; final
  call removed); final call without full; full not adjacent; an extra call. Each case also evaluates the s499a
  expression, which passed all six. Old gate: 5 of 5 red. New: green.
- The real run: `LAND.neural_net.nonvacuity_full_changes_child_argv` PASS on NEW (117/117 gates).

### Item 6 — nothing else

- `--test-holdout` is not forwarded in compare mode (Q2 untouched). Schema selection untouched (Q5). Default stays
  `on`. No selfplay file changed; `tests/test_b150_selfplay_nan_token_s492a.py` 1 passed on both sides; j6 (in
  `tests/test_b136_step5_all_families_failed.py`) 210 passed on both sides, **no amendment needed** (this round
  touches none of j6's frozen functions).

## Every changed hunk of this round, with its function (line numbers on NEW; for the refits with B119 and B121)

Against BASE + package_s499a (difflib + ast, `~/s512a_scratch/hunks.py`):

```
meta_prediction_optimizer_anti_overfit.py:352-356  (insert, +5)  module level: B150_NN_FILL_POLICY(_VERSION)
meta_prediction_optimizer_anti_overfit.py:384-396  (insert, +13) _b150_nonfinite_record
meta_prediction_optimizer_anti_overfit.py:399      (insert, +1)  _b150_nonfinite_record
meta_prediction_optimizer_anti_overfit.py:401-432  (insert, +32) module level: B150_LOCATIONS_FORM, _b150_row_ranges,
                                                                 _b150_ranges_text, _b150_row_ranges_from_rows
meta_prediction_optimizer_anti_overfit.py:447,450-451,463 (replace) _b150_fill_warnings
meta_prediction_optimizer_anti_overfit.py:472-496  (insert, +25) module level: _b150_target_kind, _b150_target_record
meta_prediction_optimizer_anti_overfit.py:535-540  (replace, -4 +5) _b136_input_fault._see
meta_prediction_optimizer_anti_overfit.py:3021     (replace, -1 +1) _s115_fit_identity (return -> ident =)
meta_prediction_optimizer_anti_overfit.py:3025-3040 (insert, +16) _s115_fit_identity tail; new method
                                                                 _b150_effective_fill_policy
meta_prediction_optimizer_anti_overfit.py:4183-4204 (-2 +9 in 4 hunks) _b150_note_fill
meta_prediction_optimizer_anti_overfit.py:4224-4258 (-3 +12 in 6 hunks) _b150_fill_sidecar
meta_prediction_optimizer_anti_overfit.py:4969-4976 (-2 +6 in 3 hunks) main (B136 refusal print)
models/inference_bundle.py:151-153 (replace, -1 +3) load_nn_scaler
models/inference_bundle.py:155-178 (insert, +24) module level: nan_fill_problem
models/inference_bundle.py:320-322 (insert, +3) load_inference_bundle
prediction_generator.py:688 (insert, +1) _load_nn_scaler
prediction_generator.py:723-728 (insert, +6) _require_nn_normalisation
tests/test_ch14_diag_land_defaults.py:1604-1607 (replace, -1 +4) main (non-vacuity gate)
tests/test_b150_r2c_s481a.py:205 (replace) test_b3_warning_rule_unit
tests/test_b150_nn_nan_fill.py:370-371 (replace, -1 +2) test_r3_target_rows_named_on_both_paths_message_unchanged
tests/test_b150_fix_s512a.py (new, 591 lines)
docs/drafts/b150_fix_20261221/ (new: this READY, mutants_s512a.py, the diffs, SHA256SUMS)
```

Refit notes. **B119** (compare forwards `--k-folds`, `_s88_run_compare_models`): this round touches no line of that
function; B119 will change `cv_folds` in a compare child's identity, which already works through the same identity.
**B121** (XGBoost `final_fit_settings`): no overlap; this round touches the fit identity, the fill record and the B136
print, not the final-fit settings record. The cumulative package's earlier hunks are listed in READY_s481a "What
changed" (round 2) and READY_s499a (round 3b, tests only).

## Suites, BASE and NEW per file

BASE = BASE_SHA + package_s499a (the tree Beta reviewed); NEW = BASE + package_s512a. Each suite in its own process,
4 at a time, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, `~/venvs/torch`; each side ran its own test
files. Lane clones `~/s512a_scratch/{pkg,new,pkg_ld,new_ld}` (`git clone --shared`, detached at BASE, files from
the package/NEW trees); basetemps under `~/s512a_scratch/bt/`. Logs `~/s512a_scratch/logs/<side>__<suite>.log`.
Load average 40-58 while land_defaults' tree families ran, hence the long times.

| Suite | BASE (+s499a) | NEW |
|---|---|---|
| `tests/test_b150_nn_nan_fill.py` | 24 passed | 24 passed |
| `tests/test_b150_r2c_s481a.py` | 13 passed | 13 passed |
| `tests/test_b150_r3_attack_s496a.py` (holds `test_c7`, the real gate block) | 36 passed | 36 passed |
| `tests/test_b150_r3b_s499a.py` | 9 passed | 9 passed |
| `tests/test_b150_selfplay_nan_token_s492a.py` | 1 passed | 1 passed |
| `tests/test_b149_long_int_guard.py` | 35 passed (2,045 s) | 35 passed (2,049 s) |
| `tests/test_b149_attack_s472a.py` | 20 passed, 2 xfailed (F1, F4) | 20 passed, 2 xfailed |
| `tests/test_b136_step5_all_families_failed.py` (j6) | 210 passed | 210 passed |
| `tests/test_ch14_diag_land_defaults.py --part single` | 117/117 gates, 18/18 mutants (3,470 s) | 117/117 gates, 18/18 mutants (3,458 s) |
| `tests/test_b150_fix_s512a.py` (new) | run with `B150_ROOT` = BASE tree: **23 failed, 3 passed** (the passes are the three controls: Q3 intact, Q3 old/off, Q7 control) | **26 passed** (final file, 106 s) |

## Mutants

Driver: `mutants_s512a.py` (this folder). One exact text edit each, must hit once, in a hard-linked farm of NEW (the
mutated file is unlinked first); the killing selection runs with `B150_ROOT=<farm>`. KILLED only on a real test
failure (pytest rc 1 with FAILED tests and no setup error). Output: `~/s512a_scratch/mut/run3.out`; logs
`~/s512a_scratch/mut/logs/`. **18 of 18 KILLED.**

| Id | Item | Change | Killed by |
|---|---|---|---|
| M1a | 1 | policy left out of the identity | all six `test_q9_*` |
| M1b | 1 | no version in the policy value | all six `test_q9_*` |
| M1c | 1 | warn fraction joins the identity | all six `test_q9_*` (identity, warn_fraction among them) |
| M1d | 1 | tree identities get the key | `test_q9_identity_carries_..._nn_only` |
| M2a | 2 | range end off by one | `test_q4_two_matrices_...`, `_recover_every_cell_...`, `_size_...` |
| M2b | 2 | `locations` left empty | the same three |
| M2c | 2 | target rows bounded at 20 again | `test_q4_b136_refusal_keeps_every_target_row_recoverable` |
| M2d | 2 | target kind always "NaN" | the same |
| M3a | 3 | warnings cut at 20 again | `test_q4_equality_boundary_...`, `test_q4_folds_past_the_sidecar_bound_...` |
| M3b | 3 | `>=` instead of `>` | `test_q4_equality_boundary_...` |
| M3c | 3 | zeroed cells not counted | `test_q4_zeroed_finite_cells_...` |
| M3d | 3 | missing record skipped | `test_q4_zeroed_finite_cells_..._missing_record_...` |
| M3e | 3 | folds past the bound not warned | `test_q4_folds_past_the_sidecar_bound_are_still_named` |
| M4a | 4 | bundle check removed | `test_q3_moved_folder_...`, `test_q3_checkpoint_without_...[policy, zero_columns, both]` |
| M4b | 4 | Step 6 check removed | `test_q3_checkpoint_without_...[policy, zero_columns, both]` |
| M4c | 4 | absent zero list read as `[]` | `test_q3_checkpoint_without_...[zero_columns]` |
| M5a | 5 | call count not checked | `test_q7_...[final_call_removed, extra_call]` |
| M5b | 5 | final-fit full pair not checked | `test_q7_...[final_params_changed, final_lacks_full, not_adjacent]` |

Record of a driver fault, fixed: the first run reported 17/18, and 5 of its "kills" were setup errors (the
`--basetemp` parent folder did not exist), and M3e's `-k` selection matched no test. The driver now creates the
folder, counts a kill only on failed tests, and M3e's selection names its test. Run 3 above is the clean run.

## Limits

- **L1 Worst-case size of `locations`.** One range per run of consecutive non-finite rows. A column that alternates
  finite and non-finite row by row gives one range per cell: about 14 bytes each, so a 66,577 x 91 matrix in that
  pattern would put about 42 MB into the sidecar. The measured producer (whole NaN columns) gives 192 bytes. If the
  owner wants a cap, the alternative is a companion file named in the sidecar with its sha256.
- **L2 Outside the selected matrix.** A NaN in an excluded column (`score`) or a shadowed top-level target with a
  finite nested target is not in the trained matrix and gets no location record (Beta R1 Q4 point 1). The brief
  scoped item 2 to the selected matrix. The owner's "every non-finite cell" may mean more: for the owner.
- **L3 The B136 complete record is one stderr line,** not a file. It is recoverable from the run's log only.
- **L4 Q9 tests replace the fold dispatch** with the real CPU trainer in-process, as Beta's probe did; the real
  child process and final publication are not run in those tests.
- **L5 An off model or a pre-B150 model with a damaged checkpoint** is not checked by item 4 (nothing declares a
  policy to miss); it behaves as before.
- **L6 Two fills recorded under one `cells_filled_listed`.** The total now counts both kinds; the two parts are in
  `cells_filled_nonfinite` and `cells_finite_zeroed`.
- **L7 `cv_folds_omitted`** now counts distinct fold indexes past the bound (it counted fits before). Its folds'
  warnings are named.
- Standing limits from READY_s481a and READY_s499a are unchanged (two NN paths with no scaler; F1; F4 = B190;
  land_defaults sets the `nn_nan_fill` subtree aside).

## For the owner

1. **Q9 binding choice.** The policy goes into the fit identity, NN only, with `off` equal to legacy. An old NN study
   (made before B150) is not reused by a default (fill on) run: it gets the warning and a fresh study, by design.
2. **L1 and L2** above: is the inline range form acceptable at its worst case, and does "every non-finite cell"
   include cells outside the trained matrix?
3. **Landing proof scope.** This round changes `models/inference_bundle.py`, `prediction_generator.py` and the
   Step 5 fit identity. Under the targeted proof rule, the landing proof needs every file that imports or names
   them, including `tests/test_s115_study_reuse.py`, the `test_r22_*` files and the LL-6/LL-7/LL-8 and Step 6 suites.
   I did not run those (outside this brief's list). `test_s115_study_reuse.py`'s RM15 mutant matches the dropout line
   of `_s115_fit_identity`; that line's text is unchanged.
4. j6's byte freeze did not need to change.
5. Q2 is not built here, per the 2:50 PM ruling.

## For Beta (by question number)

- **Q9 (LIVE).** Bound as you asked, in the R-22 design: `nn_nan_fill_policy` (`"train_mean@v1"` or `None`) joins
  the NN fit identity; absent reads as `None` = legacy = no fill; a mismatch takes the existing warning and
  fresh-study path; the warn fraction is not in it; trees unchanged. Your four cases plus same-policy and
  warn-fraction controls, with the real opener and objective, `test_q9_*`. Your on->off symptom reproduces on the
  R1 tree and is gone. Please check: is `None` for `off` the right identity, given that off reuses a legacy study?
- **Q4 (LIVE).** Locations: `locations` (per column, per kind, row ranges) and `locations_sha256` beside the
  20-cell display; your 201-NaN pair now differs. B136's refusal prints every row with place and kind. Warnings: no
  cut, every fold (past the display bound too) and the final fit, in the sidecar and the log; your exact case
  (22/22, 2 final) and the equality boundary are tests. `cells_filled_listed` counts the zeroed validation cells;
  a missing child record is recorded. Not covered: cells outside the selected matrix (L2).
- **Q3 (SUGGESTION).** Built: a sidecar declaring fill on, with a scaler read that lacks the policy or the zero list
  (or any scaler), is refused in `load_inference_bundle` (both sources) and in Step 6, before any forward. Your
  moved-folder `as_written` case is a test. Intact on, and off/old models, behave as before.
- **Q7 (SUGGESTION).** Built: equal call counts and the adjacent `--diagnostics-level full` on the final call; your
  two cases (final params changed, final call removed) now fail the gate; the real land_defaults run passes it.
- **Q2, Q5.** Not in this round (owner 2:50 PM). Q1, Q6, Q8: no change.

## Stopped on

Nothing. Every item of the brief was built and tested.

## Scratch location

All under `~/s512a_scratch/` (outside the worktree; 1.1 GB at delivery, most of it the land_defaults outputs). Remove at landing: byte-check, then
`chmod -R u+w ~/s512a_scratch && rm -rf ~/s512a_scratch`.
- `pkg/`, `new/`, `pkg_ld/`, `new_ld/` — lane clones (`git clone --shared`); `*_ld/data/ld_*` land_defaults outputs.
- `logs/` (suite logs, `lanes_summary.txt`), `bt/` (basetemps), `mut/` (mutant runs, `run1.out` the faulty first run,
  `run2.out`, `run3.out` the clean run; farms removed after each mutant), `lane.sh`, `jobs.txt`, `hunks.py`,
  `hunks.txt`, `edit_items23.py`, `edit_sidecar.py` (the edit scripts), `idx_*` (temporary git index files),
  `pkg_tree.txt`, `new_tree.txt`, `pkg_files.txt`.
- `git write-tree` put loose objects in the shared object store; no ref, no commit.
- In the worktree: the package files and this folder.

## Package files

- `package_s512a.diff`: cumulative against BASE_SHA: package_s499a's 89 files (git-ignored drafts files forced in, as
  that package shipped them) plus this round.
- `fix_only_s512a.diff`: this round only, against BASE + package_s499a.
- `mutants_s512a.py`, this READY, `SHA256SUMS` (paths relative to this folder; it does not list itself).
- Checked, each in its own fresh clone at BASE: `package_s512a.diff` applies clean (17 whitespace warnings, all from
  package_s499a's drafts logs); `package_s499a.diff` then `fix_only_s512a.diff` apply clean (no warnings). In both,
  all 92 package files are byte-equal to this worktree. The temporary tree for BASE + package_s499a reproduces
  `package_s499a.diff` exactly (index lines aside).
