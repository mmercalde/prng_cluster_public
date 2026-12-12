# s181a: fixes for A1 and A2 of the B94 attack, 2026-12-10

Worktree `/home/michael/.local/state/api-agents/worktrees/20261210-073119-s181a`, main `dcbd478` + the s166b build + the s180a r19 test change + the two fixes below.
Nothing was committed, pushed or launched; no GPU, no rig. Every child and worker in the tests is a stub, so no real Step 5 fit was run.

## Prior record

**Searches run**
- `grep -n 'B94' docs/TODO_CONSOLIDATED.md`: row B94 is :288, related B109 :303 and B80 :274.
- `/bin/grep -nE "restored_baseline|refusal path|best_model\.pth"` over `docs/PROJECT_FILE_CATALOG.md`, `BACKLOG.md`, `LEADS.md`, `TODO_CONSOLIDATED.md`, `TB_RULING*` (includes the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`. Output cut at 30 lines; the hits seen outside the to-do list only name the file `best_model.pth`.
- `/bin/grep -rlE "B94|neural_net_trial-1|best_model\.pth" docs/exchange`: one file, `to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md` (not opened).
- Read: `ATTACK_s180a.md` sections 1 to 4; `OWNER_RULING_open_questions_20261209.txt:12-14`.

**Documents that decide the subject**
- Row B94: Q2, Q3, Q5, U1.
- `OWNER_RULING_open_questions_20261209.txt:12-14`: "clear" as s161b built it; each sidecar's sha256; the refusal path restores the baseline sidecar.
- CLAUDE.md section 1 rule 9 (sha256 of files written).

| Item | Label |
|---|---|
| A1 sidecar and model file not a pair after a refusal | ALREADY RECORDED (`ATTACK_s180a.md` A1); fixed here |
| A2 refused fit deletes the previous model | ALREADY RECORDED (`ATTACK_s180a.md` A2); fixed here |
| A2 also happens on the two older refusals (missing Category B keys, missing `scaler_shape`) | NEW; same cause, same fix |
| The other items, A3 to A10 | ALREADY RECORDED; not worked on (see "Side effects" for A8) |

Nothing here CHANGES A RULING. The baseline sidecar is still restored on refusal; the model files now go with it.

**Not searched:** the hosts, ser8 archives, the private repository, project files outside the repository.

## 1. Base

The build applied cleanly (`git apply --3way`) and its test file was copied. Then the r19 change was applied with `patch`. Before any fix: B94 suite **26/26**, r19 suite **17/17** (`logs/b94_before.log`, `logs/r19_before.log`).

## 2. What reproduced

Tests were written first: `tests/test_b94_pair_restore.py`, 18 cases. On the unfixed build **16 failed, 2 passed** (`logs/pair_red_before_fix.log`). The 2 that passed are the controls: an rc 1 worker, and an accepted fit.

- **A1 reproduced.** With a baseline of each of the four families and one successful child, the sidecar's recorded `checkpoint_sha256` differed from the sha256 of the model file it names. This happened in 6 of 8 cases. In the other two the failed child was of the baseline's own family (neural_net, catboost): the pair matched, but other families' new model files were left beside it.
- **A2 reproduced.** It was driven through `_run_single_model` (compare mode off). After an r2 refusal `best_model.pth` was gone and the old sidecar remained. After a Category B or `scaler_shape` refusal `best_model.pth` held the refused fit's bytes beside the old sidecar.

## 3. The fixes (`fix_s181a.diff`, against the build; all in `meta_prediction_optimizer_anti_overfit.py`)

**A1, lines 460-473 (compare refusal path).**
- Every canonical model file goes back to its `baseline_backup` copy. A file that was not there before the run is removed; successful children's files stay in their family archive folders.
- The canonical sidecar is taken out first and put back last. If the restore stops half way, no sidecar is left, rather than one naming another fit's file.
- The summary gains `restored_baseline_sha256`: file name to sha256 of the file after it was put back, or null when there was none before the run.

**A2, lines 3221-3229, 3277, 3282, 3288, 3295-3298 (`_run_nn_via_subprocess`).**
- The worker's file stays at `neural_net_trial-1.pth` until the fit has passed every refusal. Only then does `os.replace` move it over `best_model.pth`.
- A refusal deletes only the refused fit's own file. The previous model and sidecar are never touched.

## 4. Results after the fixes

| Suite | Result | Log (`logs/`) |
|---|---|---|
| `tests/test_b94_compare_failure_paths.py` | 26 passed | `b94_compare_failure_paths.after.log` |
| `tests/test_r19_score_carryover.py` | 17 passed | `r19_score_carryover.after.log` |
| `tests/test_b94_pair_restore.py` (new) | 18 passed | `b94_pair_restore.after.log` |
| The attack's own reproducers (extra; copy run from a scratch folder) | 21 passed, 7 failed; was 17 / 11 | `attack_suite_on_fix.log` |

The 7 reproducers still failing belong to A3, A4, A5, A6, A7, A9 and A10, left alone as instructed.

**Mutants** (`mutate_s181a.py`, `logs/mutants_s181a.log`): **10 of 10 killed** by the new suite.

| Mutant | Failed cases |
|---|---|
| A1 whole fix reverted (sidecar only) | 10 |
| A1 another family's file not removed | 9 |
| A1 sidecar not taken out first | 1 |
| A1 sidecar put back first | 1 |
| A1 sha256 not recorded | 9 |
| A2 whole fix reverted | 6 |
| A2 refused file left: r2 / Category B / scaler | 3 / 2 / 1 |
| A2 accepted fit not promoted | 1 |

## 5. For the lead

- **Side effect on A8 (one of the minor items).** An unparseable metrics line now leaves no checkpoint of the refused fit, because it is refused by the Category B check that A2 covers. Both A8 reproducers pass. It could not be kept out: that refusal also destroyed the previous model.
- **A1 can now stop with an error where the build carried on.** If the canonical sidecar no longer matches its archived copy at the refusal, the existing `_r19_clear_canonical_sidecar` check raises and no summary is written. That needs an outside writer. The same check already runs before each child.
- **Not covered:** an accepted fit that fails after line 3297 but before its sidecar is written leaves the new model beside the old sidecar. That window is older than this build; read from the code, not run (UNVERIFIED).
- **Not run:** `tests/test_flag_model_binding.py` (:1028 stubs the same worker file and includes a rejected fit). It was not on the list for this job. Run it in the full proof.
- Logs are git-ignored (`.gitignore:92`); they exist only in this worktree.

## 6. sha256

| File | sha256 |
|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | `1bd400ce0f04e4488c5c3d4eadca0d438b7341cf5c368c4014e769c6e644e7b7` |
| `tests/test_b94_compare_failure_paths.py` (unchanged from the build) | `eb279bee4988fae450c71cf40bf9392f9e32a530a412516b0042b8dde035b7f6` |
| `tests/test_b94_pair_restore.py` | `051d9b4e28b1c18d582a5ee1c5a9a51f37afe72e4b2d3566070244c5f2186fc6` |
| `tests/test_r19_score_carryover.py` | `ffcd82e668e4e54cf125bbb951c9841c5e8883962230742e6a4f48c7d271bfe7` |
| `fix_s181a.diff` | `e227fc6f79d0ebaedf42e53d0d4633656e98020b0870a1e57a996c1a43056664` |
| `mutate_s181a.py` | `682d7c6f24fa78b157f96efcf33d3b3cabdf4addcb6f283382350c53211699d6` |
| `logs/pair_red_before_fix.log` | `5464b6246929b257cdfca8c382762404b32f54318eed8e9c04bbbaba2e9adac2` |
| `logs/b94_pair_restore.after.log` | `89055449b9ee2b96c05f831148a1434e0df7a75ce824209be4a62847d5dfe5c7` |
| `logs/mutants_s181a.log` | `7f845d64a3a5f4d4e1ca699d9a6113d574753b0d65cb082839a9e2e3ceac94c2` |
