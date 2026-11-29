# READY: Step 5 old vmap path guard, code (2026-11-28)

Team Alpha code agent. Base `33f21ea`. Governing design:
`docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md` (main tree).
Nothing committed, pushed or launched. No GPU (`CUDA_VISIBLE_DEVICES=""` on every run). No tests/ written
(the test agent does that). Owner-landed files are unchanged: `git status --porcelain` shows only the two files
below and `data/`.

## Prior record

This is a build report against a design that already carries the prior record (REV2 "Added prior record";
Beta R2 "Prior record"). No new search was run for this report. Every item is **ALREADY RECORDED** in REV2
points 1 to 5, except one extra guard, labelled below, that comes from Beta R2 Q2/Q3. Not searched: the host,
ser8 archives, the private repo, project files outside the repo.

## Files and hashes

| File | sha256 |
|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | `61c20da718f87fb992efa712f4f445f572041588ead6fa2ddca11850c470deda` |
| `nn_gpu_worker.py` | `f7a729fa32c306b8eca46d9ab06401a5bbfe648435631465e49c1ec026c273a6` |

Diff: +22 lines in the optimizer, +18 in the worker. Only additions; nothing removed.

## Points built

Both files have one copy of the same reason text, `S96B_OLD_PATH_DISABLED_REASON`:
`meta_prediction_optimizer_anti_overfit.py:440-445`, `nn_gpu_worker.py:110-115`.

1. **CLI refusal, exit 1.** `meta_prediction_optimizer_anti_overfit.py:3393-3397`, right after
   `args = parser.parse_args()` (`:3391`). If `args.persistent_workers` is set, it prints `ERROR: <reason>` to
   stderr and calls `sys.exit(1)`. This happens before the W3 and diagnostics setup, compare dispatch, CUDA init and input
   read. Single-family and compare argv both go through it.
2. **Spawn boundary.** `meta_prediction_optimizer_anti_overfit.py:2272-2273`: the first statement of
   `_spawn_persistent_workers` (`:2263`, after the docstring) is `raise RuntimeError(reason)`. This covers the first
   launch, both restart sites and a direct call.
3. **`run()` entry.** `meta_prediction_optimizer_anti_overfit.py:1672-1674`: if `_s96b_use_persistent_workers`
   is set, it raises `RuntimeError(reason)` before `n_trials_total` and before the degenerate and train branches.
4. **Standalone worker.** `nn_gpu_worker.py:1086-1089`: `__main__` prints `ERROR: <reason>` to stderr and
   exits 1 before `_run_worker()`. First-statement `raise RuntimeError(reason)` in `_train_fold` (`:233-234`),
   `_train_batch` (`:661-662`), `_serial_fallback` (`:929-930`) and `_run_worker` (`:956-957`, so it comes before
   `_init_cuda`). The module still imports torch at the top (`nn_gpu_worker.py:94`), as before. Importing torch
   is not a CUDA call (see the hand check).
5. **Kept.** The code, both flags, `--no-persistent-workers`, `--enable-vmap` alone, last-flag-wins parsing and
   the manifest keys are unchanged. The code after the spawn raise and in the worker bodies stays in place,
   unreachable.

**Extra (Beta R2 Q2, which Q3 refers to; not in REV2's list):** `meta_prediction_optimizer_anti_overfit.py:1845-1848`.
The first statement of `_run_optuna_optimization` raises `RuntimeError(reason)` when `_s96b_use_persistent_workers`
is set. It comes before the Optuna import, the study storage, the GPU detection (`nvidia-smi -L`) and
`optuna.create_study`. This closes the direct private-call route Beta R2 Q2 found. It is the same style of guard
as point 3 and does not change the default path. **It goes beyond REV2's list; the lead can drop these four lines
if the design should stay as written.** For the test agent, Q3's suggestions are tests: a sentinel per mutant
before the next guard; the `_init_cuda` spy; non-empty `_serial_fallback` jobs with fold and cleanup spies; an
NPZ-read spy; degenerate and trainable `run()`; a device-init sentinel; and both orders of the worker switches.

## Hand checks (once each)

Scratch cwd under `data/guard_hand_20261128/`, using the torch venv and `CUDA_VISIBLE_DEVICES=""`.

- `--survivors nope.json --lottery-data nope2.json --model-type neural_net --persistent-workers`: **exit 1**. Stderr
  has the one line `ERROR: Step 5's old persistent-worker/vmap path is disabled ...`; stdout is 0 bytes. The
  cwd holds only the redirect files (`find . -type f` showed `err.txt err2.txt out.txt out2.txt`).
- The same with `--compare-models --persistent-workers`: **exit 1**, same reason, nothing written.
- `--no-persistent-workers --persistent-workers` (last flag wins, so True): **exit 1**.
- `nn_gpu_worker.py` run as `__main__` with `torch.cuda._lazy_init` wrapped by a counter: **exit 1**, the reason on
  stderr, stdout 0 bytes, `LAZY_INIT_CALLS=0 is_initialized=False`. A plain `python3 nn_gpu_worker.py` also gives exit 1
  and the reason.
- Default CLI parses as before. The full `vars(args)` JSON from guarded vs `33f21ea` parsers, stopped right
  after `parse_args`, is **identical** for 4 argv: none (`persistent_workers` false, `enable_vmap` false);
  `--enable-vmap --no-persistent-workers` (false/true); `--persistent-workers --no-persistent-workers` (false/false);
  `--enable-vmap` (false/true). The probe and the baseline copy were removed after the run.

## Suites (run once each)

- `pytest tests/test_flag_model_binding.py`: **60 passed in 54.69s**
  (`data/guard_runs_20261128/flag_model_binding.log`; sha256 in the table below).
- `tests/test_ch14_diag_land_defaults.py --out data/ch14_land/guard_20261128_053724` on the guarded tree:
  **82/87 gates pass; mutants killed 9/9**. The 5 FAILs:
  - `LAND.lightgbm.base_child_call_count`, `new_default_child_call_count`, `new_legacy_child_call_count`:
    "1 child call(s), expected 0".
  - `LAND.lightgbm.nonvacuity_full_changes_child_argv`: "full adds []".
  - `BOUNDARY.nothing_outside_out_changed`: the only change is my own run log
    `data/guard_runs_20261128/ch14_land_20261128_053724.log`. It sits under data/ outside --out, and the
    suite watches that area, so the log itself set the gate off.
- **The same test on unchanged `33f21ea`** (the two files checked out from `33f21ea` in this worktree, then
  restored; the restored hashes match those above): **82/87, mutants 9/9, the same 5 FAILs by name.** The
  BOUNDARY change there was again only its own log.
- Every LightGBM child call in both runs (base, new_default, new_legacy, new_full) is one
  `["lscpu", "--parse=core"]` call, LightGBM's core probe, with all cores allowed (no taskset, as instructed). Evidence:
  `data/guard_runs_20261128/lightgbm_child_calls.txt`. The `nonvacuity_full` FAIL is the same probe: full and base
  both have just that one call, so full adds nothing. This is the known artefact of main's copy of this test,
  not a change from the guard.
- Both `--out` trees (369 MB, holding .py copies) were deleted after the evidence was taken. `find data -name '*.py'`
  returns 0.

| Artifact | sha256 |
|---|---|
| `data/guard_runs_20261128/flag_model_binding.log` | `de91501b8405eb5bd1a274fe8cc80ecdc60ad7c757efe05bf4ac1b5278478b07` |
| `data/guard_runs_20261128/ch14_land_20261128_053724.log` | `7ad61f577822627d54989b51a88a10fcd0f0b02bb89e3ea196a1478655775404` |
| `data/guard_runs_20261128/ch14_land_BASE_20261128_055657.log` | `1028a45ab9f40bcdb842a67c71d3d441661b1c6414c8d43e86e382c03218a453` |
| `data/guard_runs_20261128/lightgbm_child_calls.txt` | `be720f26c73a0560fca59abf6274534ea63731a6622e9ae3cbf455e82c22b176` |

## Limits

- No new guard test exists yet (`tests/test_step5_old_vmap_guard.py` belongs to the test agent). No mutants
  were run against these guards here.
- The CLI hand check used missing input paths. The refusal comes before any read, so the inputs' content
  never matters. A default run that actually completes through the guarded tree is covered only by the ch14
  suite's new_default family runs (rc 0 in its log), not by a separate hand run.
- An import still writes bytecode caches next to the sources, as Beta R2 noted. "No Step 5 artifacts" is the
  claim, not "no files at all".
