# READY: suite fix pass, item 3 lane 1 (selfplay trains the neural net)

Date 2026-11-27. Team Alpha suite-fix agent. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261127-213447-s3i-fixsuite` (main `33f21ea` plus the build, copied
byte for byte). I changed only `tests/test_selfplay_nn.py`. Nothing was committed, pushed or launched. No GPU, no rigs,
no relay. Every python run used `CUDA_VISIBLE_DEVICES=""` and `taskset -c 0,1,7 nice -n 10`.

**Null result first.** This report says nothing about hit rate. All fixtures are synthetic. On the build without
F1-F7: 22 of 29 gates pass, 2 fail (G-MASK-PARSE and G-SAFE-ID, as expected without F3 and F4), and 5 skip (their F
names are absent). 26 of 36 mutants are killed, 2 are not creditable (their gates are red), and 8 skip. **There was no
official run on the fix code.** `READY_FIX_CODE_SELFPLAY_NN_20261127.md` did not exist when I finished. The trial runs
on its unfinished files (section 4) are not evidence about the final fix code.

## Prior record

1. **Searches run.** None of the repo-wide searches the rule lists. I read only the lead's list: `CLAUDE.md`, the
   design, Beta's R1 review, the build report, the test report and the attack report
   (`.../20261127-205617-s3g-attack/docs/drafts/selfplay_nn_v2/ATTACK_SELFPLAY_NN_20261127.md`). I also grepped for
   readers of `learned_policy_candidate` (`grep -rn learned_policy_candidate --include=*.py`).
2. **Documents that decide this:** the lead's rulings F1-F7 in this task's brief; attack report rows 2b, 2e, 3b, 3f,
   4b, 4e, 5b and 6a-6d; design line 160 (a relative record path goes under the run folder).
3. **Labels.** Suite faults (a)-(g): ALREADY RECORDED (attack report, "Suite faults the lead should send back").
   The F gates: NEW tests of rulings that are already recorded. Nothing here CHANGES A RULING.
4. **Not searched:** `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/LEADS.md`, `docs/TODO_CONSOLIDATED.md`,
   `docs/BACKLOG.md`, the host, ser8 archives, the private repo, project files outside the repository.

## 1. Set-up check

sha256 after copying (first 8 hex): `inner_episode_trainer.py e9fd7fd3`, `selfplay_orchestrator.py 5e5636c6`,
`selfplay_fold_worker.py 72611320`, `train_single_trial.py 37cb744c`, `utils/nn_feature_scaler.py e9d92cc3`, suite
`abb680e1`. All six match the brief.

## 2. Suite faults (a)-(g), fixed

Line numbers are in the final suite (sha256 below).

| | Fault | Fix |
|---|---|---|
| (a) | NSW counted `mkdir(exist_ok=True)` on existing folders as writes | The audit hook runs before the call. When the folder already exists, it logs `os.mkdir_exists`, which is not a write kind (`tests/test_selfplay_nn.py:263-270`). CPython audits `os.mkdir` with `dir_fd=-1`, not None (checked live), so the test is `a[2] in (None, -1)` (`:269`). `audit_violations` also accepts creation of exact fold-root folders between the project folder and the run folder (`:1214-1229`, set at `:1280`). The sibling-run negative control is kept and now checks both the file write and the folder creation (`:1293-1300`) |
| (b) | relative `--episode-record` read from cwd | NSW keeps the relative path and requires it under the run folder (design line 160) (`:1272-1274`). VNEG-INCOMPLETE, G-ISOLATION and G-SELECTABLE pass absolute paths (`:1439`, `:1518`, `:1552`) |
| (c) | mask rule older than the lead ruling | One F3 parser, `cuda_allowed` (`:1781-1793`), and one verdict, `mask_verdict` (`:1796-1827`). An unset mask means all cards are allowed, so the child may stay unset or see `'N'`. `''` stays `''`. A set mask reaches the child unchanged or narrowed, with entry N first and every entry inside the allowed set. `cpu` must give a mask that allows no card. Used by DEVN-HELPER and DEVN-NO-OVERWRITE (`:1836-1857`) |
| (d) | M-GUARD read as a skip | `need_nn(root, gid)`: when `selfplay_fold_worker.py` exists, `neural_net` in `FORBIDDEN_MODEL_TYPES` is a FAIL (`:637-645`). G-SELECTABLE fails at `SEL-RC` (`:1537`) |
| (e) | M-NN-CPU-WITH-CARD hit the wrong `if`, and the error match was loose | The regex now hits the `if cuda_ok` right inside `if inproc == 'cpu':` (`:2515-2517`). DEVN-CPU-REFUSE matches `processor requested` (`:1889`) |
| (f) | M-DIAG-ON anchor matched 3 times | Anchored as `^(?P<i>\s+)enable_diagnostics=False,$` (the ruling's anchor plus a group that keeps the indent) (`:2512-2513`) |
| (g) | no mutant for a wrong fit-time X scaler | New gate G-NN-VERIFY-SCALER (`:2039-2062`). Three mutants in `train_single_trial.py`: M-SCALER-TRAINVAL (scaler fitted on train plus val), M-SCALER-SHIFT (mean +3, scale x2), M-SCALER-OFF (identity scaler stored, so X normalisation is off while the record says `value_constant`) (`:2526-2531`, texts `:2459-2465`). Credited to `VSC-CATCH`, which is red only when the cause is `scaler_mismatch` or `input_hash_mismatch` |

## 3. New gates and mutants

Each gate skips with a clear reason while its new name is absent. G-MASK-PARSE and G-SAFE-ID test new behaviour of
names that already exist, so they FAIL on the build.

| Gate (ruling) | Assertions | Skips while absent | Mutant (kind), credited id |
|---|---|---|---|
| G-NN-VERIFY-SCALER (F2) `:2039` | VSC-SUCCESS; VSC-CATCH; VSC-REPORTED (the worker's reported `scaler_mean`/`scaler_scale`, from result.json or a side npz, equal `fit_feature_scaler(training fold)` exactly after a float32 cast) | `'scaler_mismatch'` in inner_episode_trainer.py | M-SCALER-TRAINVAL, -SHIFT, -OFF (file), VSC-CATCH |
| G-NN-ARM-RECORD (F1) `:2065` | ARM-RC; ARM-RECORD (`<run>/episode_record.json` with no `--episode-record`, nn_arm `incomplete`); ARM-CAND (candidate nn_arm status `incomplete`, a cause, `device_fallback` bool; `run_storage_id` = run folder name; `episode_record_path` absolute and equal to the record); ARM-TELEMETRY (a telemetry entry carries all three); ARM-READER (`chapter_13_acceptance.SelfplayCandidate.from_file` loads it) | `'episode_record_path'` in selfplay_orchestrator.py | M-ARM-COMPLETE (file, `else 'incomplete'` turned into `'complete'`), ARM-RECORD |
| G-DEFAULT, new ids (F1 trees-only) `:851-861` | DEF-NO-RECORD (no episode record); DEF-KEYS (raw key paths of the candidate, every telemetry file and policy_history equal to the pinned 33f21ea CLI, before `stable()` drops path-like keys) | none (runs now) | M-DEFAULT-EXTRA-KEY (file, adds `episode_record_path` to the candidate parameters, a key `stable()` hides), DEF-KEYS |
| G-MASK-PARSE (F3) `:2127` | MASK-PARSE over 13 cases (`:2122-2124`): `'-1,0'` cuda:1 and `'0,-1,1'` cuda:2 must give ValueError or a mask that allows no card; normal masks as before | none | M-MASK-NAIVE (wrap: the build's comma split), MASK-PARSE |
| G-SAFE-ID (F4) `:2143` | SAFE-ID: `'../x'`, `'a/b'`, `'..'`, `''`, `'.'`, `'x/../y'` raise ValueError for both `run_storage_id` and `episode_tag`; a generated id and `'A-z_0.9'` are accepted | none | M-SAFE-ID-OFF (wrap: `__post_init__` bypassed for the two fields), SAFE-ID |
| G-NAMED-CARD (F5) `:2163` | NAMED-REACH; NAMED-FAIL (mask `'1'` + no CUDA in the child gives `named_card_unavailable`); FALLBACK-FOLD and FALLBACK-EPISODE (mask unset through the CLI: processor per fold, caller mask recorded as unset, nn_arm `complete` with `device_fallback` True) | `'named_card_unavailable'` in trainer or worker | M-NAMED-CARD-OFF (file, the `if` whose body raises `named_card_unavailable` is never taken), NAMED-FAIL |
| G-CUDA-CACHE (F6) `:2217` | CACHE-SPAWN; CACHE-IN-FOLD (the child's `CUDA_CACHE_PATH`, `TMPDIR`, `XDG_CACHE_HOME`, `MPLCONFIGDIR` inside its fold folder; fake python `FAKE_PY` at `:1704` records the env) | `'CUDA_CACHE_PATH'` in inner_episode_trainer.py | M-CUDA-CACHE-OFF (file, the quoted name renamed), CACHE-IN-FOLD |
| G-FOLD-CLEANUP (F7) `:2233` | F7-FAILED-KEEP (result.json and logs kept); F7-FAILED-CLEAN (default False; no fold_data.npz); F7-KEEP-FLAG; F7-NO-EMPTY-FOLDS (CLI success run, no `<run>/folds/`) | `TrainerConfig.keep_failed_fold_data` | M-KEEP-FAILED-ON (wrap), F7-FAILED-CLEAN; M-FOLDS-LEFT (file, `.rmdir()` turned into `.exists()`), F7-NO-EMPTY-FOLDS |

**No card is opened.** F5 runs with masks that name a card (`'1'`) or with the mask unset. The new hook tamper `nocuda`
(`:338-349`) makes the child's `torch.cuda.is_available()` False and `device_count()` 0, and makes `_lazy_init` and
`init` raise, so any CUDA start-up fails. NAMED-REACH checks that the tamper fired in the child. The top-level command
still ran with `CUDA_VISIBLE_DEVICES=""`.

**Wrap mutants.** Three of the 12 new mutants are wraps, not text edits: M-MASK-NAIVE, M-SAFE-ID-OFF and
M-KEEP-FAILED-ON. They rebind the production function in the gate process, the suite's existing `wrap` kind. I used
wraps because the fixed code did not exist when I wrote them. The other 9 new mutants are text edits, and their anchors
were checked against the fix agent's unfinished files (section 4).

## 4. Result lines

Official run of the final suite on this worktree (build without F1-F7), log `data/fixsuite/suite_build_final.log`:

```
RESULT gates 22 passed, 2 failed, 5 skipped of 29 (skipped: G-NN-VERIFY-SCALER, G-NN-ARM-RECORD, G-NAMED-CARD, G-CUDA-CACHE, G-FOLD-CLEANUP); mutants 26 killed, 2 not killed, 8 skipped of 36; wall 425s; summary /home/michael/.local/state/api-agents/worktrees/20261127-213447-s3i-fixsuite/data/selfplay_nn_v2_tests/run_20261127_220308/summary.json
```

- Failed, as expected: `G-MASK-PARSE MASK-PARSE caller '-1,0' cuda:1: caller allows no card, child got '0'` and
  `G-SAFE-ID SAFE-ID TrainerConfig(run_storage_id='../x') accepted`.
- Not killed: M-MASK-NAIVE and M-SAFE-ID-OFF, both `NOT_CREDITABLE (clean gate not green)`.
- Killed: all 25 earlier mutants, including M-GUARD at SEL-RC, M-NN-CPU-WITH-CARD at DEVN-CPU-REFUSE and M-DIAG-ON at
  NSW-NO-DIAG (none of these three was killed in the attack run), plus M-DEFAULT-EXTRA-KEY at DEF-KEYS.
- Peak child RSS 678592 kB; summary `head` 33f21ea0.

**Trial runs on the fix agent's UNFINISHED files** (copied at sha `df01c84b` trainer, `b5ec5531` orchestrator,
`773cd2e8` worker, `37cb744c` tst, `e9d92cc3` scaler, and in the second trial also `72c04a90`
`modules/learning_telemetry.py`). These are not the official scratch run.
- Trial 1 (`data/fixsuite/suite_trial_fixcode.log`): every orchestrator CLI run exited 1 with `TypeError:
  LearningTelemetry.record_inner_episode() got an unexpected keyword argument 'nn_arm'`, because the fix agent also
  edits `modules/learning_telemetry.py`, a sixth file. Even so, G-NN-VERIFY-SCALER, G-MASK-PARSE, G-SAFE-ID and
  G-CUDA-CACHE passed, and M-SCALER-TRAINVAL, M-SCALER-SHIFT, M-SCALER-OFF, M-DEFAULT-EXTRA-KEY, M-MASK-NAIVE,
  M-SAFE-ID-OFF and M-CUDA-CACHE-OFF were killed at their credited ids.
- Trial 2, the 8 gates that were red, with the sixth file (`suite_trial2_fixcode.log`): `RESULT gates 7 passed, 1
  failed ... mutants 8 killed, 2 not killed`. The one failure was a suite bug: the F7-NO-EMPTY-FOLDS message listed
  a folder that was correctly gone. I fixed it (`:2269-2270`).
- Trial 3, G-FOLD-CLEANUP only (`suite_trial3_fixcode.log`): `RESULT gates 1 passed, 0 failed ...; mutants 2
  killed, 0 not killed`.
- Across the trials, all 12 new mutants were killed at their credited ids. Trials 2 and 3 used an earlier suite text
  than the final one. The changes after them were the F7 message fix and none other.

## 5. Names the suite expects (from the lead's rulings)

- Candidate and telemetry entry: `nn_arm` (dict: `status` in {`complete`, `incomplete`, `not_requested`}, `cause` str
  or None, `device_fallback` bool), `run_storage_id`, `episode_record_path` (absolute). The run-folder record is
  `<root>/<run_storage_id>/episode_record.json`.
- Cause names: `scaler_mismatch`, `input_hash_mismatch`, `named_card_unavailable`, found in `r.error` or
  `model_details`.
- The worker reports `scaler_mean` and `scaler_scale` as lists in result.json, or in a side npz in the fold folder
  (not `fold_data.npz`).
- `TrainerConfig.keep_failed_fold_data` (default False). `TrainerConfig.run_storage_id` and `episode_tag` raise
  ValueError at construction.
- The parent sets the child's `CUDA_CACHE_PATH` (as for TMPDIR, which the fake python sees). The fold record keeps
  `caller_cuda_visible_devices` (None when unset).

## 6. For the lead

1. **Sixth file.** The fix agent edits `modules/learning_telemetry.py`; the brief says "five production files". The
   official scratch run on the fix code must copy all six. With only five, every CLI gate fails with the TypeError
   above.
2. **Candidate readers.** Both tolerate extra keys, by reading: `chapter_13_acceptance.py:240-255` (`from_dict` takes
   each field with `data.get`) and `agents/watcher_dispatch.py:215-217` (only `json.load`). ARM-READER exercises the
   first.
3. **Out-of-range masks.** In those cases G-MASK-PARSE accepts either a ValueError or a mask that allows no card
   (the lead's "no card / ValueError"). It never accepts a different card.
4. **Scratch left:** `data/fixsuite/` (logs only; the trial code copy was removed) and
   `data/selfplay_nn_v2_tests/run_*`. The suite removed its own code copies. `find data -name '*.py'` finds nothing.

## 7. Suite sha256

`tests/test_selfplay_nn.py` `a63cedf0e10d308dc25fa4f798b028fb7dda3db637d968cba3a27e5ed12328af` (equals `suite_sha256`
in the official summary).
