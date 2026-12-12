# s183a: second attack on the B94 package (s166b build + r19 test change + s181a fixes A1 and A2), 2026-12-10

Worktree `/home/michael/.local/state/api-agents/worktrees/20261210-074534-s183a`, main `dcbd478` + the package diff.
The attacker wrote none of it and did not change it. Nothing was committed, pushed or launched; no GPU, no rig.

**Result.** Both fixes do what they claim on every realistic path tried. One problem must be settled before landing: the package turns **two more existing suites red** (R1 below), because of the ruled `sidecar_sha256` field, not because of the fixes. The other breaks are older than the package, or need a fault or a writer that I know of nowhere in the code.

## Prior record

**Searches run**
- `grep -n B94 docs/TODO_CONSOLIDATED.md` (:288; also :303 B109, :274 B80, :98 item 4c).
- `/bin/grep -nE "B94|step 5|Step 5"` on the main checkout's `logs/e2e_session/OWNER_RULING_open_questions_20261209.txt` and `OWNER_RULING_lead_recommends_20261207.txt`.
- `/bin/grep -rlE "B94|compare_models_summary_S88|sidecar_sha256"` over `docs/exchange`, `PROJECT_FILE_CATALOG.md`, `BACKLOG.md`, `LEADS.md`, `TB_RULING*` (includes the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`. 7 files hit, names only; not opened.
- `/bin/grep -nE "default_vs_base|absent_step5"` in the to-do list, backlog, leads and catalog: no hit. `/bin/grep -rlE` of the same over `docs/**/*.md`: 6 files, the records of those two suites (not opened).
- Read: `READY_s181a.md` and `ATTACK_s180a.md` (whole).

**Documents that decide the subject**
- Row B94 (Q2, Q3, Q5) with `OWNER_RULING_lead_recommends_20261207.txt:4`.
- `OWNER_RULING_open_questions_20261209.txt:13-15`: "clear" as s161b built it; U1 each sidecar's sha256; the refusal path restores the baseline sidecar.
- `docs/TODO_CONSOLIDATED.md:98`: any failed child fails Step 5 under `--step2-apply on`.

| Item | Label |
|---|---|
| R1 two more suites red because of `sidecar_sha256` | NEW (only the r19 suite was recorded) |
| N1 a failed restore loses the summary | NEW; s181a section 5 records only the sidecar-check case |
| N2 a restored model file is not compared with its backup | NEW |
| N3 the restore writes through a symlink | NEW |
| P1 failure after the fit is accepted leaves new model + old sidecar | ALREADY RECORDED (`READY_s181a.md` section 5, as UNVERIFIED); now run |
| P2 rc 0 with no new file is accepted; a dead worker's file can be promoted | NEW; same on main. The leftover file itself is A5, ALREADY RECORDED |
| A3 to A7, A9, A10 | ALREADY RECORDED (`ATTACK_s180a.md`) |

Nothing here CHANGES A RULING.

**Not searched:** the hosts, ser8 archives, the private repository, project files outside the repository other than those named.

## 1. Apply and suites

`git apply --3way`: clean, no conflict. The code file and the three test files are byte-identical to the package (`cmp`).

Selection: `grep -lE meta_prediction_optimizer_anti_overfit tests/test_*step5* tests/test_*item4c*` gives exactly three files. All three were run, none skipped. `test_flag_model_binding.py` was added because s181a had left it unrun. CPU only, each long suite in its own clone.

| Suite | Result | Log (`logs/`) |
|---|---|---|
| `test_b94_compare_failure_paths.py` | 26 passed | `b94_failure_paths.log` |
| `test_b94_pair_restore.py` | 18 passed | `b94_pair_restore.log` |
| `test_r19_score_carryover.py` | 17 passed | `r19.log` |
| `test_s115_step5_split_seed.py` | 9 passed (needs `PYTHONPATH=tests`) | `s115_split_seed.log` |
| `test_step5_old_vmap_guard.py` | **32 passed, 1 failed** (R1) | `old_vmap_guard.log` |
| `test_flag_model_binding.py` (extra) | **59 passed, 1 failed** (R1) | `flag_binding.log` |
| `test_item4c_history_binding.py` | gates 67/68, red-on-base 41/41, mutants 61/61 | `item4c_history.log` |

The one item 4c failure is `G0.step5_off_identical`. It **fails the same way on unmodified main** (gates only, 61/62, `main_item4c_only_gates.log`), so the package did not cause it. A first item 4c run as a mapped root user was stopped and discarded: two permission-type gates failed there and passed in the proper run (`item4c_history.fakeroot.log`).

### R1 BREAK (test suites; settle before landing)

| Gate | Package | Main | Package without the one field |
|---|---|---|---|
| `test_step5_old_vmap_guard.py` `G.default_vs_base` | red | green (`main_old_vmap_default_vs_base.log`) | green (`nofield_old_vmap.log`) |
| `test_flag_model_binding.py` `W3.absent_step5` | red | green (`main_flag_absent_step5.log`) | green (`nofield_flag_absent.log`) |

- Both compare the compare-mode summary with an old base revision and allow no new key (`test_step5_old_vmap_guard.py:994-999`; `test_flag_model_binding.py:969-974`).
- The "without" column removes only the line `"sidecar_sha256": _b94_sc_sha` from the package. So the field the owner ruled (U1) is the whole cause; the behaviour is right and the tests are out of date.
- What they need is what the r19 suite got: check the field against the archived sidecar, then remove it before comparing. Not done here.
- `test_ch14_diag_land_defaults.py` also compares runs with a base, but its digest keeps only `returncode` and the archived names (`:845-857`), so this field should not touch it. By reading; not run.

## 2. Attack on the fixes

Reproducers: `test_s183a_attack2.py`, 42 cases; each asserts the wanted behaviour. Package: **35 passed, 7 failed** (`attack2.log`). Main: 5 passed, 37 failed (`attack2_on_main.log`); some of those fail only because main lacks the new fields.

**Stubs or real.** Children and workers are stubs with two exceptions. `test_real_fit_accept_then_refuse` runs the real `train_single_trial.py` on the CPU (60 rows, 3 features, 2 epochs) twice; the second, real fit is refused because the test strips `r2` from its output. The SIGKILL cases really kill the parent process. No real compare-mode refusal with four real fits was run here; the item 4c suite's `G2.compare_refused_child_fails_parent` uses one real child and passes.

### A1, the restore (`:460-478`)

| Attack | Verdict | Test |
|---|---|---|
| SIGKILL before the first file, between two model files, before the sidecar | HOLDS: no canonical sidecar; baseline copies intact. Step 6 stops on a missing sidecar (`prediction_generator.py:465-467`, by reading) | `test_a1_sigkill_…[0,1,2]` |
| SIGKILL in the middle of writing the sidecar | HOLDS: the half file is not valid JSON, so it vouches for nothing. A later compare run would take it as its baseline | `…[mid_sidecar]` |
| Several model files per family; a new second file (`.pt` beside `.pth`) | HOLDS | `test_a1_several_…`, `test_a1_new_second_…` |
| Baseline without a model file; without a sidecar | HOLDS: exactly as found, null recorded | `test_a1_sidecar_without_…`, `test_a1_model_without_…` |
| Baseline sidecar whose hash does not match its model | HOLDS: both come back unchanged and the recorded sha256 is the file's own. No warning is printed | `test_a1_mismatched_…` |
| Destination is a symlink (model: child writes through, or replaces it; sidecar) | HOLDS: bytes right in the file and in the link target. A replaced link comes back as a regular file | `test_a1_model_symlink`, `test_a1_sidecar_symlink` |
| `restored_baseline_sha256` from the disk bytes after the restore? | HOLDS: yes (`:468`) | `test_a1_hash_is_of_disk_bytes` |
| Two refusals in a row | HOLDS | `test_a1_two_refusals_in_a_row` |
| **N1** A model file cannot be put back (PermissionError injected) | BREAK, minor: the exception leaves before the summary write at `:476`, so no summary and no `failure_cause` (Q5) is written. New with the A1 fix: the build without it writes the summary. Python still ends with an error | `test_a1_failed_restore_…[copy_fails]` |
| **N2** The copy puts back wrong bytes without an error (injected) | BREAK, minor, contrived: the true hash is recorded, but nothing compares it with the backup, and the baseline sidecar is put beside it | `test_a1_bad_restore_…` |
| **N3** A successful child leaves `best_model.pth` as a symlink to a file of its own | BREAK, minor, contrived: the restore writes the baseline bytes into that file. I know of no family that does this | `test_a1_child_leaves_model_symlink_…` |

### A2, the refused NN fit (`:3221-3229`, `:3277-3298`)

| Attack | Verdict | Test |
|---|---|---|
| Two different refusals in a row, then an accepted fit | HOLDS | `test_a2_two_refusals_then_accept` |
| First-ever fit refused (6 kinds), accepted, or without a checkpoint | HOLDS: no file left; the new model promoted; "Expected checkpoint not found" | `test_a2_first_ever_*` |
| Worker writes its temp file and is killed, or times out | HOLDS: previous pair untouched. The temp file stays (A5) | `test_a2_worker_dies_after_temp_file` |
| Error between the last refusal and the replace (`scaler_shape` is a number) | HOLDS: previous pair untouched | `test_a2_malformed_scaler_shape` |
| Previous `best_model.pth` is a symlink | HOLDS: kept on refusal; replaced, not written through, on accept | `test_a2_previous_is_symlink` |
| Refused, then `--allow-inline-nn-fallback` | HOLDS | `test_a2_inline_fallback_after_refusal` |
| Real tiny CPU fit accepted, then a real fit refused | HOLDS: previous pair byte-identical | `test_real_fit_accept_then_refuse` |
| **P1** Failure after the replace, before the sidecar is written | BREAK, also on main: new model beside the old sidecar. This is the one path left where the file is already replaced. No refusal was found there by reading: the R-22 settings record only logs a mismatch (`:3366-3369`) | `test_a2_failure_after_accept_…` |
| **P2** Worker exits 0 with good metrics but wrote no new file | BREAK, also on main: the previous model is accepted as the new fit (`:3224`). If a dead worker left a partial `neural_net_trial-1.pth`, that file is promoted. I found no real path: the worker exits 1 when its save raises (`train_single_trial.py:1184-1220`) | `test_a2_accepted_without_new_file_…`, `test_a2_dead_workers_…` |

The seventh failing case, `…failure_causes[directory_left]`, is A10 again.

## 3. Regression against the rulings and item 4c

| Decision | Verdict | Evidence |
|---|---|---|
| Q2 a failed family's model files are cleared, not archived | HOLDS | `test_4c_any_failed_child_fails_step5` (each family), B94 suite |
| Q3 a line without a usable `r2` is refused | HOLDS | refusal tests above; first attack's `test_q3_refused`, 8 of 8 |
| Q5 each failure cause recorded, also on refusal | HOLDS, except when the restore itself fails (N1) | same |
| U1 each sidecar's sha256; refusal restores the baseline sidecar | HOLDS | same |
| Item 4c: any failed child fails Step 5 when on | HOLDS: rc 1 for each of the four families, no winner | same; `G2.compare_refused_child_fails_parent` |
| On, all children succeed | HOLDS: rc 0, a winner, no restore | `test_4c_all_ok_on_picks_winner` |
| Off, one child fails | HOLDS: rc 0, a winner, no restore | `test_off_failed_child_does_not_refuse`, `G0.compare_off_child_fail_rc_unchanged` |

## 4. The first attack's minor items

Its own suite, run on this package: 21 passed, 7 failed (`first_attack_suite.log`). The first report lists eight items, A3 to A10; A8 is the one that is gone.

| Item | Still present? |
|---|---|
| A3 NaN family "cannot win" but wins | yes |
| A4 rc-0 winner without a sidecar leaves another family's canonical | yes |
| A5 `neural_net_trial-1.pth` left by a failed child | yes when the worker dies; no longer after a refusal |
| A6 `failure_cause` only restates the return code | yes |
| A7 latest pointer stale on refusal (level full) | yes |
| A8 unparseable metrics line leaves its checkpoint | **no**, fixed by A2 |
| A9 score and hash from two reads | yes |
| A10 a directory at a model path stops the compare | yes; `:471` (`os.remove` in the A1 restore) has the same weakness, by reading |

## 5. Mutation check

Package's script `mutate_s181a.py`, rerun: **10 of 10 killed** (`mutants_pair_suite.log`).

| Fix reverted | Package's pair suite | This attack's suite (7 red on the package) |
|---|---|---|
| A1 whole | 10 failed | 23 failed (`attack2_on_mutant_0.log`) |
| A2 whole | 6 failed | 12 failed, with the real fit among them (`attack2_on_mutant_5.log`) |

## 6. For the lead

1. **Before landing:** update `G.default_vs_base` and `W3.absent_step5` as the r19 suite was updated (R1).
2. **Optional, small:** write the summary before the restore, or in a `finally` (N1). N2 and N3 would both go with a copy to a temp file, a hash check, then `os.replace`.
3. **Separate row if wanted:** P1 and P2 are main's behaviour, not this package's.
4. `G0.step5_off_identical` is red on main today; I found no cause and did not look further.

Scratch clones and test folders were removed. Logs are git-ignored and exist only in this worktree; some quote paths in the removed clones. The three dataset files copied in for the tests were removed too.

## 7. sha256

| File | sha256 |
|---|---|
| `meta_prediction_optimizer_anti_overfit.py` (as attacked) | `1bd400ce0f04e4488c5c3d4eadca0d438b7341cf5c368c4014e769c6e644e7b7` |
| `test_s183a_attack2.py` | `7368bfaa662b46b34403f8f70d9d6791bc2af69a13beab32e2e7877491c294de` |
| `logs/attack2.log` | `084b04f713460f0c239bb118ebf5d2660854f2e2a81f70444695f56bd6af200b` |
| `logs/attack2_on_main.log` | `ac1103519dd90173404277b8f5ec1bee46a687e0a1a332d965b058d3f296f78c` |
| `logs/first_attack_suite.log` | `688fa0fb2ca73a17f697d412efc5111fc1bd31c46a07908913c33fae8bf0086c` |
| `logs/mutants_pair_suite.log` | `8a06a6e198731dedc654dbd411c4120de673c2145a2ff80ee744a1e8dbf1bdf0` |
| `logs/old_vmap_guard.log` | `f3b656f650e19b1a57c5ed53f29462d688afda258660ce0975cca15cf47dfcc8` |
| `logs/flag_binding.log` | `48afa40edfee3783175cf81f4112411dab9dd388e6d6847fc6e7b92cfc281d3e` |
