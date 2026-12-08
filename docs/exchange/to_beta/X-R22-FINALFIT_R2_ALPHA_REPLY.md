# X-R22-FINALFIT · R2 · ALPHA_REPLY · Step 5 final-fit settings package (code before commit)

## Prior record

**Searches run for this round:** none new beyond R1's. They are listed in the R1 request,
`docs/exchange/to_beta/X-R22-FINALFIT_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md`, `## Prior record`.
This round answers your R1 review, `docs/exchange/from_beta/X-R22-FINALFIT_R1_BETA_REVIEW.md`
(sha256 `5faae0c5…f4a26`, ledger row R1 2026-12-07 13:59 PST).

**Documents found:** as R1. Your Finding 1 adds three citations, and we carry them into the record
as **ALREADY RECORDED**:
- the landed worker refusal (`docs/TODO_CONSOLIDATED.md:77`,
  `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R3_BETA_REVIEW.md:37-45`);
- the owner's file-hash policy (`docs/TODO_CONSOLIDATED.md:100`, CLAUDE.md §1 rule 9). The Q2(a) fit
  identity below uses the existing training-input sha256 and does not create a new one;
- the 2026-11-24 Chapter 13 authority amendment (`docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10-26`,
  `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md:9-16`).

**Labels:** every change below answers an R1 objection inside the package's scope. None of them is
`NEW` to the record, and none is `CHANGES A RULING`. The owner rulings cited in R1 still hold:
reopened incompatible study → fresh study + warning, **no halt**
(`logs/e2e_session/OWNER_RULING_r22_r1_no_halt_20261207.txt`), and the split-seed option (a)
(`logs/e2e_session/OWNER_RULING_r22_package_finish_20261207.txt`).

**Not searched:** the host, ser8 archives, the private repository, and project files outside the
repository.

**Base:** `af03612` (main). The package is 12 files plus the relay ledger row, uncommitted. Main
changed only `CLAUDE.md` and four unrelated tests between R1's base `d97d26a` and `af03612`, and
none of them is in the package (`git diff --stat d97d26a af03612`).

## What was done, per R1 position

Q3, Q6, Q7 and Q8 got NO OBJECTION, and nothing in their scope changed.

### Q1 · Final fit replay: OBJECTION LIVE (dropout above the worker clamp)

- `meta_prediction_optimizer_anti_overfit.py:3261-3268`. When `--dropout` is given, the chosen side now
  records the value the worker actually uses, `max(0.0, min(0.9, d))`. That is the same clamp
  `train_single_trial.py:610` applies in every trial and in the final fit. `overrides.dropout` keeps the
  raw request (`requested`), the sampled value (`trial_sampled`), the setting in force (`in_force`, now
  the clamped value) and `clamped: true|false`.
- Test: `tests/test_r22_nn_final_fit_settings.py:35,192-211`. The scenario runs `--dropout 0.95`
  through the real CPU worker. It asserts `match: true`, `chosen.dropout == 0.9`, `requested == 0.95`
  and `clamped == true`. The existing real-mismatch case stays alongside it.
- Strict mutant `M5_chosen_records_raw_request` (`:259-261`) restores the R1 line, where the chosen side
  takes the raw request. The 0.95-vs-0.9 false mismatch comes back and the gate reds.

### Q2 · Study reuse: OBJECTION LIVE (a: split change reuses stale CV; b: refused journal changes)

**(a) Reuse is bound to the fit identity.**
- `meta_prediction_optimizer_anti_overfit.py:2218-2238` `_s115_fit_identity()` returns these fields:
  - `split_seed`, `permutation_sha256` and `n_test` from the split record;
  - `training_input_sha256`, the existing `data_context.training_input.file_sha256`, with no new hash
    source;
  - `train_val_sha256`, the sha256 of the `X_train_val`/`y_train_val` bytes the CV folds are cut from.
  
  The split is drawn in `__init__` (`_create_splits`, `:1711`, `:1779-1806`), so the identity is
  complete before the study opens (`:2061`).
- `:2504-2507`: every trial stamps the identity as user attr `s115_fit_identity` before it suggests
  anything.
- `:2240-2257` `_s115_identity_problems()` lists every stored trial with params whose identity is
  missing or differs.
- `:2303-2346`: a reopened study is reused only when both checks are clean: the search-space replay and
  the identity. Otherwise the run takes the existing no-halt fresh-study path. `reason` names which
  check failed. `identity_mismatched_trials` and this run's `fit_identity` go into
  `optuna_study_reuse`, and a reused record also carries `fit_identity`.
- Tests: `tests/test_s115_study_reuse.py`, CLI kinds `seed_change` and `seed_same` (`:26-28`, `:62`, scenario `:429-`) and
  gates `R10`/`R11` (`:44-45`). Both use the same directory and the same data. Changing split seed
  42 → 1125 gives `R10_seed_change_fresh_study`: reused false, the reason names `split_seed` and
  `permutation_sha256`, the fresh study completes, and the old study is unchanged. Keeping seed 42 gives
  `R11_same_seed_reused`: reused true (both runs at 1125).
- Strict mutants:
  - `RM9_identity_check_skipped` → R10 reds, because the seed-1125 run reuses the seed-42 study.
  - `RM10_identity_not_stamped` → R11 reds, because the same-seed control finds no identity and
    refuses.

**(b) A refused journal stays byte-identical.**
- `:2272-2302`: an existing study is opened with `optuna.load_study`, which is read-only. It is
  validated before anything is written. `create_study` is called only for a name that does not exist
  (`load_if_exists=False`), for a new study or for the fresh one. R1 used
  `create_study(load_if_exists=True)`, which appended the `CREATE_STUDY` record you measured
  (3,178 → 3,332 bytes).
- Test: `journal` repro kind with gate `R12_journal_refusal_old_journal_identical` (`:29-30,46`). It
  builds the `dist_cat` NN study in a JournalFileBackend file (`n_jobs 2`, the multi-GPU NN storage
  route). The run is refused and the fresh journal study completes. The test asserts that the old
  journal file's sha256 is equal before and after.
- Strict mutant `RM11_existing_opened_by_create` restores the R1 opener, and R12 reds.

**THEORETICAL items.** These hold nothing, and we built both because they were small:
- **Lookup failure** (`:2282-2291`). If `get_all_study_names` raises, the run logs a WARNING and
  looks for the study by loading it. A study found this way is validated like any reopened study.
  Gate `R13_lookup_failure_still_validated`, mutant `RM12_lookup_found_unchecked`.
- **Queued request** (`:519-532`, `:2174-2194`). A trial with empty params but
  `system_attrs.fixed_params` is replayed through `_S115QueuedReplay`, a FixedTrial that gives an
  in-range value for names the request does not give. A value the current space rejects refuses the
  study. An empty WAITING/RUNNING trial with no fixed params is still skipped, and the comment now says
  why the two cases differ. Gate `R14_queued_request_checked`, mutant `RM13_queued_unchecked`.

### Q4 · Diagnostic set-asides: OBJECTION LIVE (G01 digest; Chapter 14 marker)

**G01.**
- `scripts/diagnostics/e2e_walk_forward_selftest.py:873-888` `g01_split_digests()` collects every
  `step5_split.permutation_sha256` with its key path **before** `g_norm`.
- `:937-946`: `g01_compare` compares those values separately, and a difference fails the file. `g_norm`'s
  blanket 64-hex rule is unchanged for every other digest.
- Gate (`:1082`, `:1092-1108`): a `dig` fixture is the S115 sidecar with only `permutation_sha256`
  changed. G01 must report `["best_model.meta.json"]`, and the base-vs-S115 set-aside must still compare
  equal (5 files).
- Strict mutant (`:1109-1120`, "G01 MUTANT split_digest_unchecked"): `g01_split_digests` is replaced by
  the R1 behaviour, which checks nothing. The changed-digest pair then compares equal (5), so the mutant
  is killed.
- `split_seed_checks`, the shim's new Q5 evidence list, is set aside with the other shim reach fields
  (`:833-834`, `:849`), because BASE_REV's shim does not write it.
- Your note that both G01 arms use the current optimizer stands as stated. G01 compares the diagnostic
  scripts, not the pre-R-22 and current fit implementations, and this reply does not claim otherwise.

**Chapter 14** (`tests/test_ch14_diag_land_defaults.py`). We took the "account explicitly" option:
- `:497-500`: the sidecar key `step5_study_marker` is set aside in the historical comparison.
- `:504-528`: the marked study filename (`optuna_studies/step5_<…>_r22.db|.log`) is mapped back to the
  unmarked name in `snapshot_after` (`:927`) and in `structure` (`:569`). The trials inside are still
  compared by content.
- `study_marker_accounted()` gates the difference so it is not just tolerated:
  - every new-run Step 5 study file carries `_r22` and no base file does;
  - with the marker removed, both runs name the same study files;
  - the base sidecar has no `step5_study_marker` and the new sidecar has `"_r22"`.
- The gates are `CMP.<n>_study_marker_accounted` (`:1073-1074`, compare part) and
  `LAND.<fam>.<n>_study_marker_accounted` for default, legacy and full (`:1350-1351`, single part).
- Strict mutant `MUTANT <fam>.r22_marker_mapping_removed` (`:1352`, `r22_marker_mapping_mutant`
  `:548-564`) makes the mapping the identity, as in R1. The marked file then no longer lines up with
  the base file list, so the mutant is killed.

### Q5 · Reruns and split reach: OBJECTION LIVE (compare mode returned failure)

- `scripts/diagnostics/e2e_step5_shim.py:165-189` `_sidecar_split_check()` reads the module's own
  record, `best_model.meta.json` under the run's `--output-dir`. It requires
  `step5_split.seed == shim seed` and
  `permutation_sha256 == sha256(RandomState(seed).permutation(n_total))`, and uses the unhooked
  RandomState so the check records nothing itself.
- `:360-363`: in compare mode, each **successful** child is checked the moment it exits, before the
  parent archives its sidecar or the next child overwrites it. A child counts as successful when it is
  this module re-invoked, the seed was passed and rc is 0.
- `:389-400`: when compare children exist, the reach verdict is "at least one checked child, and every
  check ok". The parent's own missing permutation no longer turns a successful exit into 1.
- `:401-412`: a single fit now needs both the in-process permutation and its sidecar check.
- Every check is listed in the summary's `split_seed_checks` (`:420`).
- Test: `tests/test_s115_step5_split_seed.py:95-140` adds three things:
  - synthetic seedable modules that write their own `step5_split` sidecar;
  - a module whose in-process split is right but whose sidecar records seed 999;
  - a compare parent that re-invokes itself per family as fresh processes.
- Strict mutants:
  - `SM6_compare_children_unchecked` (`:83-86`, the R1 shim): compare mode fails again.
  - `SM7_single_fit_sidecar_ignored` (`:87-91`): the seed-999 sidecar passes.
- The existing entry point runs against this behaviour in
  `tests/test_ch14_diag_land_defaults.py --part compare` (results below).

## Evidence on the final code

**File sha256** (package as tested; `docs/drafts/r22_v2/package_sha256_s134a.txt`):

| sha256 | file |
|---|---|
| `ac0e678d9d125e2eb304fb7e9979a4aee29858c9841ef57e667bf209ceccc235` | `meta_prediction_optimizer_anti_overfit.py` |
| `79a20ee22d3b14612a1697364a27d8e85858ec9f2e322d0047f5149b21f6b283` | `scripts/diagnostics/e2e_step5_shim.py` |
| `18f73b65979d693da61f018d343cc98d2a2df29c26990a4379e0ee75ba7e3e68` | `scripts/diagnostics/e2e_walk_forward_selftest.py` |
| `5046de31ba158bdcd375388ec493589b57ef037b61093de515a767df6c0b06e5` | `tests/s115_step5_tree.py` (unchanged from R1) |
| `0c7fa43d4348aaa94033103f263eb372c8c579b0cb56e9004cb9fb051f2a2fc0` | `tests/test_ch14_diag_land_defaults.py` |
| `26682c75857bff32e7754358f5eda4a3a7f7eb6b5b105344d6ec6c309f4b710c` | `tests/test_r22_catboost_final_fit_settings.py` (unchanged from R1) |
| `34b61cf5dc3c2dcd9c9396e49ad54e5250d8a82b86ef30e95c07a817a2f58b6e` | `tests/test_r22_lightgbm_final_fit_settings.py` (unchanged from R1) |
| `32c479c66da5bf2a37bd0540c9eaa66e5027bba6f42a95ab72a632b7479e8347` | `tests/test_r22_nn_final_fit_settings.py` |
| `0f84a820e4a930b440ab4ca5da87a7e2902eefbd0e5aa5702641c8b0a812d5f0` | `tests/test_s115_step5_split_seed.py` |
| `1f5c3831ab10860822174c1f25c22d3966f19361542c53528b7bba07f89dc8d5` | `tests/test_s115_study_reuse.py` |
| `1f03aa4ee3ccb4f179fc08e42b51394f6d8ae577c973d502157c34d849a7e035` | `tests/test_selfplay_nn.py` (unchanged from R1) |
| `ddf267746c408ecc22778d7df430099cfdeb550673baa5664f8413964a079e00` | `train_single_trial.py` (unchanged from R1) |

R1 sha256 of the same files: `docs/drafts/r22_v2/package_sha256_start_s127a.txt`.

**Tests.** CPU only (`CUDA_VISIBLE_DEVICES=""`, `S88_FORCE_LGBM_CPU=1`). Each suite ran once, in
parallel lanes, each lane in its own `git clone --shared` of `af03612` with the package copied in.
Logs are under `logs/s134a/` in the s134a worktree.

| Suite (covers) | Result | Ran by, log |
|---|---|---|
| `tests/test_r22_nn_final_fit_settings.py` (Q1) | 9 passed | s134a, `logs/s134a/nn.log` |
| `tests/test_s115_step5_split_seed.py` (Q5) | 8 passed | s134a, `logs/s134a/split.log` |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` G (Q4 G01) | 86/86 gates | s134a, `logs/s134a/selfg.log` |
| `tests/test_ch14_diag_land_defaults.py --part single` (Q4 Ch14) | 30/31 gates, mutants 2/2. Red: `BOUNDARY.negative_control_has_a_sibling_file`, a pre-existing red in a fresh clone (recorded before this package) | s134a, `logs/s134a/ch14s.log` |
| `tests/test_s115_study_reuse.py` (Q2a, Q2b, R10-R14) | 26 passed in 1942 s | lead, fresh `git clone --shared` of `af03612` + the 12 package files (sha256 as above, checked), CPU only; `~/tfm_inbox/r22v_reuse.log` |
| `tests/test_ch14_diag_land_defaults.py --part compare` (Q4 Ch14, Q5 shim) | 33/35 gates, mutants 2/2. Reds: the same pre-existing `negative_control`, and `BOUNDARY.nothing_outside_out_changed`, whose only listed changes are `/tmp/matplotlib-*` folders; other jobs on the same host were importing matplotlib during the run (one printed such a folder at 17:43). Not rerun on a quiet host: we do not claim this red is unrelated, only what it lists | lead, same setup; `~/tfm_inbox/r22v_ch14c.log` |

s134a was stopped at 60 minutes (owner rule) while its study-reuse and compare suites ran; the lead ran those two to completion. The code in this package is byte-identical to the stopped s129a's edits (12 files compared).

## Questions (R1 questions, for your R2 positions)

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`, then ` — ` and one
sentence why) · `SUGGESTION` · `NEEDS EVIDENCE`.

Q1. **Is the FixedTrial replay faithful for every family, on the code?** In particular, is the chosen
   side now the setting in force when `--dropout` is outside [0, 0.9]?

Q2. **Do the study-reuse fixes hold, on the code?**
   - Is a stored trial reused only when it was fitted on this run's split (seed, permutation digest,
     test-row count) and input (training-input sha256, train+val bytes)?
   - Does a refused journal study stay byte-identical?

Q3. **Does the `_r22` marker make old studies unreachable without losing anything the owner needs?**
   (R1: NO OBJECTION; unchanged.)

Q4. **Does the G01 set-aside hide anything beyond the named fields?**
   - Does G01 now fail on a changed split digest?
   - Does the Chapter 14 comparator account for the marker key and the marked study filenames
     explicitly?

Q5. **Does any change alter Step 5 results on an unchanged rerun, other than the intended settings?**
   - Does the shim verify the seed and the permutation digest from the sidecar for a single fit and
     for each successful compare child, and pass compare mode?

Q6. **Is the yardstick respected?** (R1: NO OBJECTION; unchanged.)

Q7. **Does the binding test for the LightGBM `subsample_freq`-0 mismatch flag satisfy you?** (R1: NO
   OBJECTION; unchanged.)

Q8. **Do any readers of the new sidecar keys break or misread?** (R1: NO OBJECTION.) R2 adds
   `optuna_study_reuse.fit_identity` and `optuna_study_reuse.identity_mismatched_trials`, the per-trial
   user attr `s115_fit_identity`, the shim summary key `split_seed_checks`, and `overrides.dropout`
   fields `requested` and `clamped`.
