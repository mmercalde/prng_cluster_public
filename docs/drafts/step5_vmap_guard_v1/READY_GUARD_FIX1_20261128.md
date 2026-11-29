# READY: Step 5 old vmap path guard, fix pass 1 after Beta R3 (2026-11-28)

Team Alpha task agent. Worktree `20261128-130547-s7a_guardfix`, main `5c0e8d2` plus the landing set
`/home/michael/tfm_worktrees/_land_step5guard_v1` (copied byte for byte; the sha256 prefixes matched: `nn_gpu_worker.py`
`f7a729fa32c3`, `tests/test_step5_old_vmap_guard.py` `812361552f47`, optimizer `61c20da718f8`).
Nothing was committed or pushed. The pipeline, WATCHER and the relays were not run. No GPU was used
(`CUDA_VISIBLE_DEVICES=""` on every python command), and no rigs or ssh. The main tree was only read.
No hit rate is measured or claimed here.

## Prior record

1. **Searches run.** This pass inherits the R3 request's prior record
   (`docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R3_ALPHA_REVIEW_REQUEST_code_before_commit.md`, main tree, "Prior record") and
   Beta R3's prior record (`docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R3_BETA_REVIEW.md`, main tree). Both cover the catalog,
   TB rulings and requests, proposals, chapters, audits, the to-do, backlog, leads and `docs/exchange/`. New searches for this pass:
   - `git grep -n "REGISTRY_REPAIR_OPTION_CLASSES"` (whole tree): only docs read the JSON
     (`docs/drafts/e2e_v1/READY_GRADER_LANDING_20261124.md:89`, `docs/drafts/loop_v1/READY_REGISTRY_REPAIR_LAND_20261125.md:327`,
     `docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md:200`). No code reads it.
   - The JSON's keys (python `json.load`): top level `categories` and `rows`. The row keys are `basis, category, file, flag,
     in_yesterdays_174, line, step, tree`. **There is no notes field.**
   - `grep -n "vmap|STEP5" docs/exchange/DEFERRED.md` in the main tree: `:26` (R2 Q2) and `:27` (R3 Q2, the stale caller-supplied
     handle). The main tree's `DEFERRED.md` is uncommitted (`git status` shows ` M`). This worktree's copy at `5c0e8d2` has no line for it.
   - `git grep -n "enable_vmap"` (py): the only effect is the batch-path test at `meta_prediction_optimizer_anti_overfit.py:2175-2181`,
     which also needs live workers.
   - The owner_land hand-landed set: `scripts/owner_land.py:86-87` plus `GOVERNED_FILES` in `scripts/gate12_parity_gate.py`.
     No file in this landing is on it.
2. **Documents that decide or record the subject.** The owner direction is
   `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` (main tree, git-ignored, `.gitignore:85`). Then: design REV2
   (`docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md`); Beta R1, R2 and R3; the READY_GUARD_CODE and
   READY_GUARD_TESTS reports; the attack report
   (`/home/michael/tfm_worktrees/sub/20261128-113915-s5b_guardattack/docs/drafts/step5_vmap_guard_v1/ATTACK_STEP5_GUARD_20261128.md`);
   R-21 (`docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:171-173`); and the registry draft (`docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md:185-200`).
3. **Labels.** Items 1-8 below are fixes asked for by Beta R3 or the attack: **ALREADY RECORDED** there (cited per item). The
   test code that closes them is NEW. Beta Q2 (stale handle), A2 and B1 are **ALREADY RECORDED** and recorded only. Nothing here
   **CHANGES A RULING**.
4. **Not searched:** the host, ser8 archives, the private repository, project files outside the repository.

## Items

### 1. True-flag private Optuna is a gate; its removal mutant reaches the study/device boundary (Beta R3 Q3, attack T1)

- Change: `I.private_optuna` (INFO) is replaced by the gate `G.private_optuna`, `tests/test_step5_old_vmap_guard.py:833-838`. It
  requires all of these: `RuntimeError` with the reason, zero sentinel hits, no write during the call, no new or changed path, and
  no `optuna_studies/`. The guard is now a required site (`MPO_GUARDS`, `:83-84`; `OPTIONAL` is empty, `:87`). Its removal mutant
  is in `MUTANTS` (`:877-878`), and `MUST_REACH` (`:881`, checked at `:950-952`) requires that mutant to hit both `device_probe`
  and `study_create`.
- Evidence (`data/step5_guard_fix1/suite_full.log`):
  - Gate on the code: `{"exc": "RuntimeError", "reason": true, "sentinels": [], "writes_during_call": [], "files_written": [], "optuna_studies_dir_made": false}`.
  - Mutant (guard lines 1847-1848 removed): `"sentinels": ["device_probe", "study_create"], "writes_during_call": ["pathlib.mkdir:optuna_studies"], "files_written": ["optuna_studies"]`, killed.

### 2. A tree family runs with the NN in the run() matrix (Beta R3 Q3, attack T2)

- Change: `RUN_FAMILIES = ("neural_net", "xgboost")` (`:575`). `G.run_entry` (`:578-588`) runs 2 families × degenerate/trainable ×
  compare on/off, 8 cases. The driver takes `model_type` from the case. `G.default_controls` runs the flags-off `run()` for both
  families too (`:663-667`).
- Evidence: all 8 cases refused with no sentinel and no write (`suite_full.log`). The attack's m2 mutant (the `run()` guard narrowed
  to `... and self.model_type == 'neural_net'`, built in scratch) is now **killed**: `G.run_entry` FAILED, with
  `"xgboost,trainable=True,compare=False": {"exc": "STOP:training", ... "sentinels": ["training"]}`
  (`data/step5_guard_fix1/mutant_m2_run_nn_only.log`). On the landed tests the attack logged it as passing.

### 3. Flags-off private Optuna reaches the study sentinel; the unconditional mutation fails it (Beta R3 Q3, additional gap)

- Change: new gate `G.private_optuna_off` (`:841-847`). With the attribute off it must reach exactly
  `["device_probe", "study_create"]` and stop at `STOP:study_create`. New test `test_unconditional_mutant` (`:955-973`, list
  `UNCONDITIONAL` `:884-885`, helper `make_unconditional` `:912-923`) replaces each conditional guard's test with `True` and requires
  the matching default gates to go red with the refusal seen. Coverage: main → `G.default_controls` and `G.default_vs_base`;
  run → `G.default_controls`; `_run_optuna_optimization` → `G.private_optuna_off`. `G.default_vs_base` now also reports
  `reason_on_stderr_new` and requires it to be false (`:727`, `:729`).
- Evidence on the code: `{"exc": "STOP:study_create", "reason": false, "sentinels": ["device_probe", "study_create"], "optuna_studies_dir_made": true}`.
  All 3 unconditional mutants are killed (`suite_full.log`).
- **Whole suite against the unconditional private-Optuna mutant** (`if True:` at `:1847`, scratch copy;
  `data/step5_guard_fix1/mutant_uncond_optuna_full.log`): **2 failed, 30 passed**. The 2 failures:
  - `G.private_optuna_off`: refused with the reason, no study reached. This is the intended kill.
  - `test_unconditional_mutant[..._run_optuna_optimization]`: `assert msrc != src`. That guard is already `if True:`, so there is
    nothing left to mutate. This is the expected failure for that test.

  Nothing else failed, including `G.default_controls`, `G.default_vs_base` and every refusal gate.

### 4. Refusal gates spy on write and directory calls during the call (Beta R3 Q3)

- Change: a shared spy `SPY` (`:122-186`) goes into both drivers. It is on only around the call under test. It records:
  - `builtins.open`, `io.open` and `os.open` in a write mode or with write flags;
  - `os.mkdir/makedirs/replace/rename/renames/remove/unlink/rmdir/symlink/link`;
  - `shutil.rmtree/move/copy/copy2/copyfile/copytree`;
  - `np.save/savez/savez_compressed/savetxt`;
  - on Python ≤3.10, pathlib's `_NormalAccessor` methods (`:155-165`). pathlib binds `io.open` and `os.mkdir` when it is
    imported, so a spy on `os`/`io` alone **misses `Path.mkdir` and `Path.write_text`**. I checked this with
    `inspect.getsource(pathlib.Path.mkdir)`. The real `Path("optuna_studies").mkdir` in item 3 is caught only through this.

  The post-call inventory now hashes every file, so an overwrite of an existing file shows too (`_inventory`/`_changed`, `:459-467`;
  used in `run_mpo` and `run_wrk`, `:470-498`). Every refusal gate requires `writes == []` and no changed path:
  - `cli_refused` (`:526-531`);
  - `_clean_refusal` (`:565-567`), used by run_entry, spawn, private_optuna and all worker gates;
  - `g_worker_main_spy` (`:618-623`).

  New gate `G.write_spy_live` (`:850-860`) proves the spy works in both drivers. 15 operations each add at least one record, and a
  read adds none.
- Evidence: `G.write_spy_live` reports `READ: 0` and every other op at 1 or more, in both drivers. Every refusal gate on the code
  shows `"writes_during_call": []` (`suite_full.log`).
- Limit: a write through a file handle opened before the spy was turned on is not seen by the spy. The sha256 inventory covers
  that case only for files under the case's working directory.

### 5. Both refusal messages cite a tracked doc (attack N1, Beta R3 Q4)

- Change: the reason now cites `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md` in place of the
  git-ignored log. Locations: `meta_prediction_optimizer_anti_overfit.py:441-445` (cite at `:443`) and `nn_gpu_worker.py:111-115`
  (cite at `:113`). The test's `REASON_KEY` (`:68`) still matches.
- Evidence: `git check-ignore -v` on the REV2 path gives rc 1 (not ignored). On the old log path it gives
  `.gitignore:85:logs/`, rc 0. REV2 is in this landing set (list below).

### 6. Help text for --persistent-workers and --enable-vmap (Beta R3 Finding 2)

- Change: help strings only, `meta_prediction_optimizer_anti_overfit.py:3365-3377`. `--persistent-workers`: "DISABLED ... makes
  the run refuse to start (exit 1). Default off". `--enable-vmap`: "DISABLED with the old persistent-worker path: accepted, but it
  has no effect with workers off, and with --persistent-workers the run refuses (exit 1)". `--no-persistent-workers`: "Keep the
  disabled persistent-worker path off (the default)". "No effect with workers off" holds by `:2175-2181`. Actions, `dest` and
  defaults are unchanged.
- Evidence: the parse probe (`data/step5_guard_fix1/parse_probe.py.txt`) stops right after `parse_args`. Its `vars(args)` output
  is **identical** for 10 argv sets, comparing `5c0e8d2` (`parse_base_5c0e8d2.txt`) with this tree (`parse_fix1.txt`):

  | argv (after `--survivors s.json --lottery-data t.json`) | persistent_workers | enable_vmap |
  |---|---|---|
  | none | false | false |
  | `--persistent-workers` | true | false |
  | `--persistent-workers --no-persistent-workers` | false | false |
  | `--no-persistent-workers --persistent-workers` | true | false |
  | `--no-persistent-workers` | false | false |
  | `--enable-vmap` | false | true |
  | `--enable-vmap --no-persistent-workers` | false | true |
  | `--persistent` (abbrev.) | true | false |
  | `--enable-v` (abbrev.) | false | true |
  | `--persistent-workers true` | exit 2, `unrecognized arguments: true` (B1, both trees) | |

  The new `--help` lines are at the end of `parse_fix1.txt`. The old ones are in `parse_base_5c0e8d2.txt`.
- **Not edited:** `agent_manifests/reinforcement.json` (hand-landed). Later doc item: its descriptions are stale.
  - `:106-110`: `persistent_workers` "[S96B] Persistent GPU workers for NN trials (5-10x speedup)".
  - `:111-115`: `enable_vmap` "Enable vmap batched NN fold training (Phase 3A). False=serial S96B path."

  Both describe a path that now refuses. Its defaults (`:181` `persistent_workers: false`, `:182` `enable_vmap: true`) are unchanged
  and do not reach the old path.

### 7. Dated note in the registry draft (attack N2, Beta R3 Q4)

- Change: a dated note in `docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md:202-210`, right after the F-class paragraph (`:200`).
  It keeps the 2026-11-24 class F rows as history (`REGISTRY_REPAIR_OPTION_CLASSES_20261124.json:1542-1571`, flags at
  `:1547,1557,1567`). It says the positive switch now refuses (exit 1) and must not be offered as an option. It says
  `--no-persistent-workers` and `--enable-vmap` alone are still accepted with workers off.
- JSON left unchanged: it has no notes field (prior record, search 2), and its sha256 is cited at `:200`.

### 8. R-21 carries the owner's refusal (Beta R3 Finding 1)

- Change: one line under R-21, `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:174`. Any future compare forwarding must keep the
  owner's refusal. `--persistent-workers` is refused in the parent before any child starts, and must not be forwarded so that a
  child trains on that path. The line cites `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` and REV2. R-21
  stays **OPEN**.

## Recorded only, no code

- **Beta R3 Q2 (THEORETICAL), stale caller-supplied handle.** A direct private objective call with a stale handle that the caller
  supplies can write temporary fold NPZs before the restart refusal. The guarded tree cannot produce that handle. This is
  ALREADY RECORDED in the main tree's uncommitted `docs/exchange/DEFERRED.md:27` (sha256 `c6f82e5c7b0f…`). **The lead must land
  the main tree's DEFERRED.md**: this worktree's `5c0e8d2` copy does not have the line, and the relay owns that file.
- **A2.** Unused vmap helpers stay callable by import: `_functional_adam_step`, `_init_cuda` (`nn_gpu_worker.py:196`), the Adam
  self-test, `SurvivorQualityNet` (`:139`) and others (`:387-645`). The four training entries refuse (`:234,662,930,957`).
  This is within design point 4.
- **B1.** `--persistent-workers true` is an argparse error with exit 2. This is base behaviour and is reproduced in the table
  above. WATCHER marks any nonzero exit as failed (`agents/watcher_agent.py:2495-2501`).

## Default path unchanged (as the attack did it)

`data/step5_guard_fix1/ast_proof.py.txt` → `ast_default_path_proof.txt`. Both files were parsed at `5c0e8d2` and in this tree.
The script dropped every statement (not functions or classes, which it recursed into) that names
`S96B_OLD_PATH_DISABLED_REASON`, plus the `sys.exit` that follows it, then compared `ast.dump`:

- `nn_gpu_worker.py`: dropped `111, 234, 662, 930, 957, 1087, 1088` → **equal** to `5c0e8d2`.
- `meta_prediction_optimizer_anti_overfit.py`: dropped `441, 1673, 1847, 2273, 3398` → **not equal** with the guard statements
  alone. The only other change is item 6. With the `help=` value of the three switches also masked (3 in each tree) → **equal**.

The parse results above show those help changes do not change parsing. `G.default_vs_base` also passed: exit 0, the same 4 child
argvs and the same output files as the base. Limit: it uses a child stub. The real `train_single_trial.py` was not run, and this
diff does not touch it.

## Suites (each once, one after the other)

| Suite | Result | Log (sha256) |
|---|---|---|
| `tests/test_step5_old_vmap_guard.py` | **32 passed in 113.32s**: 20 gates, 9 removal mutants killed, 3 unconditional mutants killed | `data/step5_guard_fix1/suite_full.log` (`aec5397c5ffe0dcb508d19faf6d935e1056fa4de7a542501d2ebcaab5fd916a0`) |
| `tests/test_flag_model_binding.py` | **60 passed in 61.75s** | `data/step5_guard_fix1/flag_model_binding.log` (`c1d15cf20bdaded516f6704fa8fccac23ef10440d722078d84f43aa580f61959`) |
| `tests/test_ch14_diag_land_defaults.py --out data/ch14_land/guardfix1_20261128_131828` | **87/87 gates pass; mutants killed 9/9** | `data/step5_guard_fix1/ch14_land_guardfix1.log` (`1bceb2c5e82f568ac944e681d236ee1daec388d05f89db499fe2a11d41d9cb5a`) |

Unlike the code agent's 82/87, the Chapter 14 run had no BOUNDARY or LightGBM failures. This time its log was written outside
`data/` during the run and copied in afterwards. I did not look into why the three LightGBM child-call gates also passed this time.
The `--out` tree (185 MB, 23001 .py copies) was deleted after the log was copied.

Command form: `source ~/venvs/torch/bin/activate; CUDA_VISIBLE_DEVICES="" python -B -m pytest -p no:cacheprovider -q -rA <file>`
(the Chapter 14 suite runs as a script).

Other evidence: `mutant_uncond_optuna_full.log` (`880f511533d1232ee0272be84c0903431d6c04c97e7a1e2ddf535d9ef9590491`),
`mutant_m2_run_nn_only.log` (`aebdcdb71c05f3293fc0ae226bb87d867f36f09f9aee47c5c00df5f36e4cbfa7`), `parse_base_5c0e8d2.txt`
(`52c639807b119ab2df8f7edb83ee6240b2896a8e788b1edc1d0f26f12b04b4f5`), `parse_fix1.txt`
(`f56328e89d6aa65d7d6a72fdf451c9935710dd66cb94f67b6eeed2aee181ec29`), `parse_probe.py.txt`
(`19bce8cb70eb48d6bfc87adf6b925a2f6ea65ad41ac8f41cb67e1515c4740e68`), `ast_proof.py.txt`
(`058ae2bbbe87a86c90528d3cf406bbdde7b509453ce8e7476b27148b22fdf9ad`), `ast_default_path_proof.txt`
(`b7fd28e91f8207f0ba293ed4a29d02e08520f5050fee18ed75e9af02ef9626e7`). All are under `data/step5_guard_fix1/`.

Housekeeping:
- `find data -name "*.py"` is empty.
- The guard suite removed its own scratch (`data/step5_vmap_guard_tests/` is gone).
- `data/w3_runner_test/` (ignored, no .py) was left at 13:17 by `test_flag_model_binding.py`, not by this pass.
- The live `optuna_studies/` is unchanged (newest file 2026-11-19).
- The mutant copies and probe scripts are in `/mnt/scratch/tfm_worktrees/sub/s7a_scratch/`, outside the repo.

## Landing file list

All go through owner_land. None is hand-landed (prior record, search 4).

| File | State | sha256 |
|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | changed this pass (items 5, 6) | `e454e11ea786af8f3c962d6dcc40f73ff43e39389928c218957f8324aafd9459` |
| `nn_gpu_worker.py` | changed this pass (item 5) | `2736f7c65f92f93c3392261846a954bf8d49e4ef6721447df920c300907c2903` |
| `tests/test_step5_old_vmap_guard.py` | changed this pass (items 1-4) | `002bc2d72d2ab1b92bb818837f7778183ed6cd3e31608bff237e415cc4948aa9` |
| `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md` | changed this pass (item 8) | `8aafd9a65e207cc7aae957a08870ed4a676f31624c293f47d7ea4c5508530d45` |
| `docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md` | changed this pass (item 7) | `49f761dcecc2b1e60b2dee427a8f6ab8acd192a110551bc419000b004b832fe9` |
| `docs/drafts/step5_vmap_guard_v1/READY_GUARD_FIX1_20261128.md` | new, this report | (its own hash cannot be in it; take it at landing) |
| `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127.md` | from landing set, unchanged | `766652dadd3f175ead77ddf7f8333960ea39a5e471a1d99d5dd775570e873f90` |
| `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md` | from landing set, unchanged; cited by the reason text | `10da7e89b1395b7f40f8ddc51de2ac0e7575a674bc5bcad733ddc9f6f69d5c2b` |
| `docs/drafts/step5_vmap_guard_v1/READY_GUARD_CODE_20261128.md` | from landing set, unchanged | `e0fa1e3c0403cfb5731dfbf247bee347911ceddb6ab38c350d2363fdf1848547` |
| `docs/drafts/step5_vmap_guard_v1/READY_GUARD_TESTS_20261128.md` | from landing set, unchanged | `2499ff0f4c0946a988a52b34550ddd22b73117872985cfafbdb91cc12b02bd50` |
| `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md` | from landing set, unchanged | `ddfc9475e383a90c24e6855c6c45632c2643225e1acab500df5c1ef31cad197e` |
| `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md` | from landing set, unchanged | `0644a5d89c2d752cfb263002a9c506199e11c8b87dac6e563cc9edb3d5340d5a` |
| `docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md` | from landing set, unchanged | `372c6e50806d8dadb2ea2889a4a7e38c35f3627d6e76e888f3b8cc3f5bb3fba4` |
| `docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R2_ALPHA_REVIEW_REQUEST_design_rev2.md` | from landing set, unchanged | `9f6d2d898dda09e74ef4734ac4e37e9edd85ccc0aa41113d0ac4a70785e6147e` |
| `docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R3_ALPHA_REVIEW_REQUEST_code_before_commit.md` | **main tree only, not copied here** | `d84434d787f63c22145310229ff40ca410af6885e843b4fb47bc30cf9443bf47` |
| `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R3_BETA_REVIEW.md` | **main tree only, not copied here** | `9df670c3ef7cf791dc82cd9f58600d35a5be32eff0135d2d342532aa3475cd7d` |
| `docs/exchange/DEFERRED.md` | **main tree only (uncommitted, relay-owned), not copied here**; carries R3 Q2 at `:27` | `c6f82e5c7b0fc73eeb59c29cb5420b700d68e4bbca9c320292e4ecbbeb26a3cc` |

`data/step5_guard_fix1/` is git-ignored evidence and does not land.

## For the lead

- Next per the R3 request plan: one more fresh-copy proof, then the owner lands. No Beta R4 is planned unless Beta raises a LIVE objection.
- `MANIFEST`/`FILES.txt` in `_land_step5guard_v1` were not updated by this pass. The three changed code/test files and the two
  changed docs above replace or join that set.
