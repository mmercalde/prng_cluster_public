# ATTACK 2: Step 5 old persistent-worker/vmap guard, after the Beta R3 fix pass (2026-11-28)

Team Alpha attack agent. I wrote none of this code. Worktree `20261128-134934-s7b_guardattack2`, main `5c0e8d2`, plus every
changed or new file from `20261128-130547-s7a_guardfix` except `data/`, copied byte for byte. Nothing committed or pushed.
No pipeline, WATCHER or relay. No GPU (`CUDA_VISIBLE_DEVICES=""` on every python command), no rigs, no ssh. The main tree was
only read. No tracked file was edited after setup. No hit rate is measured or claimed here.

## Prior record

1. **Searches run.** This attack inherits the prior records of the R3 request
   (`docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R3_ALPHA_REVIEW_REQUEST_code_before_commit.md`, main tree), Beta R3
   (`docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R3_BETA_REVIEW.md`, main tree), attack 1
   (`/home/michael/tfm_worktrees/sub/20261128-113915-s5b_guardattack/docs/drafts/step5_vmap_guard_v1/ATTACK_STEP5_GUARD_20261128.md`)
   and `READY_GUARD_FIX1_20261128.md`. Those cover the catalog, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`,
   `docs/CHAPTER_*`, `docs/*_AUDIT.md`, the to-do, backlog, leads and `docs/exchange/`. New searches for this pass:
   - `git grep -n "_s96b_use_persistent_workers\|_s96b_workers\s*=\|_s96b_enable_vmap\|enable_vmap\b" -- '*.py'` (whole tree): setters
     only at `meta_prediction_optimizer_anti_overfit.py:1915,1927,1934,3516,3519` and in `apply_s96b_patch.py` (patch text).
   - `git grep -ln "nn_gpu_worker\|_train_batch\|_functional_adam_step\|_spawn_persistent_workers\|S96B" -- ':!docs'`: only
     `agent_manifests/reinforcement.json`, `apply_s96b_patch.py`, the optimizer, the worker, and a comment in
     `persistent/pwc_worker_service.py:168` (Step 1 PWC). No backup copy under `backups/` carries the old path.
   - `git ls-files | grep -i "meta_prediction\|nn_gpu_worker\|s96b"`: four `backups/` optimizer copies, none with S96B code (search above).
   - Main tree `docs/exchange/DEFERRED.md:26-27` (R2 Q2, R3 Q2), sha256 `c6f82e5c…26a3cc`, still ` M` uncommitted.
2. **Documents that decide or record the subject.** Owner direction
   `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` (main tree, read: "refuse to start (kept, not removed)");
   design REV2; Beta R1, R2, R3; READY_GUARD_CODE, READY_GUARD_TESTS, READY_GUARD_FIX1; attack 1; R-21
   (`docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:171-174`); registry draft note (`docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md:202-210`).
3. **Labels.** B1, A1 (stale handle, Beta R3 Q2), A2: **ALREADY RECORDED** (READY_GUARD_FIX1 "Recorded only"; attack 1). The spy
   limit "a handle opened before the spy" is ALREADY RECORDED (READY_GUARD_FIX1 item 4 "Limit"). Findings T3-T6 and N3 below are
   **NEW**. Nothing here **CHANGES A RULING**.
4. **Not searched:** the host, ser8 archives, the private repository, project files outside the repository, live state.

## Setup check

`git rev-parse --short HEAD` = `5c0e8d2`. The 14 files from `git -C $S status --porcelain` (minus `data/`) were copied with
`cp -p` and `cmp`-checked. All 13 hashed entries in READY_GUARD_FIX1's landing list match exactly (e.g. optimizer `e454e11e…9459`,
worker `2736f7c6…2903`, test `002bc2d7…48aa9`, R-21 doc `8aafd9a6…0d45`, registry draft `49f761dc…32fe9`). The READY file itself is
`91524922…a6814` (it carries no hash of itself). The R3 request and Beta R3 in the main tree match the list (`d84434d7…`, `9df670c3…`).

## Breaks

**No route to the old trainer. No change in parsing. No wrong exit code from the guard.** The breaks are all in the **test
binding** (target d): five guard mutants and one spy mutant pass every gate. None of them reopens the old path in the tree as it
is. Each shows a gate that would not catch a weaker guard or a write.

**T3 (NEW, nit). The CLI gates never try an abbreviation, so a guard that matches the literal flag string passes.**
Mutant mC: `meta_prediction_optimizer_anti_overfit.py:3398` changed to
`if getattr(args, 'persistent_workers', False) and any(a.split('=')[0] == '--persistent-workers' for a in sys.argv):`.
Result: `-k test_gate` → **20 passed** (`data/step5_guard_attack2/mut_mC_cli_fullname_only.log`). On a real run of that mutant,
`--persistent` gets past the CLI guard and **opens `s.json`** (strace `openat` count 1, `strace_mC--persistent.txt`); it then
dies on the empty fixture with `ValueError("No valid survivor with features found")`, rc 1 (`mC--persistent.err`). On the real
code `--persistent` and `--pers` give rc 1, reason on stderr, `s.json` never opened (checked by strace, this pass). Fix: add one
abbreviation argv (`--persistent`) to `CLI_GATES` (`tests/test_step5_old_vmap_guard.py:557` area, next to `g_cli_order`).

**T4 (NEW, nit). `G.run_entry` and `G.private_optuna` never set `_enable_vmap`, so a guard narrowed to the vmap case passes.**
Mutant mD: both guards (`:1673`, `:1847`) given `and getattr(self, '_enable_vmap', True)`. The drivers build the object with
`object.__new__` and set only `model_type` and `_s96b_use_persistent_workers` (`tests/test_step5_old_vmap_guard.py:245-246`), so
the default `True` applies and the gates stay green: **20 passed** (`mut_mD_vmap_only.log`). With that mutant, the old serial S96B
case (workers on, vmap off) would get past both guards and stop only at the unconditional spawn guard (`:2273`), after the
degenerate sidecar or the study and device probe. Fix: run `G.run_entry` and `G.private_optuna` with `_enable_vmap` both
False and True.

**T5 (NEW, nit). `G.private_optuna` tries only `model_type = neural_net`** (the T2 gap, for the private Optuna guard).
Mutant mE: `:1847` given `and self.model_type == 'neural_net'` → **20 passed** (`mut_mE_optuna_nn_only.log`). No route: the spawn
branch needs NN (`:1916`). Fix: loop `RUN_FAMILIES` (`:575`) in `g_private_optuna` as `g_run_entry` does.

**T6 (NEW, nit). The write spy and the inventory miss writes made outside the case cwd through C code or a child process,
and nothing checks that the spy is on during the call.**
- Spy probe (`data/step5_guard_attack2/spy_probe.txt`, script `spy_probe.py.txt`), the test's own `SPY` text, each op run with the
  spy on: **0 records** for `torch.save(path)`, `io.FileIO(..., "w")`, `sqlite3.connect`, `xgboost save_model`, `os.system("touch")`,
  `subprocess.run(["touch"])`, `os.truncate`, `os.mkfifo`, each of which made or changed a file. Records were seen for
  `logging.FileHandler`, `ndarray.tofile`, tempfile, shutil, pathlib, gzip. The test comment says "torch.save through open"
  (`tests/test_step5_old_vmap_guard.py:125`). That is false on torch 2.5.1 with a string path (0 records, file made).
- The sha256 inventory covers only `<case>/cwd` (`run_mpo` `:470-484`, `run_wrk` `:486-498`). So a write in the parent dir through
  one of these channels is seen by nothing. Three mutants show it, each passing every gate:
  - **mA**: CLI guard writes `torch.save({}, '../LEAK_mA.pth')`, then refuses → **20 passed**; the file was left in all 5 CLI
    gate dirs (`mut_mA_cli_blind_outside.log`, `mut_mA_cli_blind_outside_leaks.txt`). Control **mB** (same write into cwd) is
    killed by `files_written` in all 5 CLI gates (`mut_mB_cli_blind_inside.log`), so the inventory itself works.
  - **mG**: `run()` guard runs `os.system('touch ../LEAK_mG')`, then refuses → **20 passed**, file left in all 8 `run_entry` cases.
    The mpo driver stubs only `subprocess.run/Popen/call` (`:211`), so a shell started by `os.system` is not a `process_spawn`.
  - **mF**: `_train_fold` runs `subprocess.run(['touch', '../LEAK_mF'])`, then refuses → **20 passed**. The worker driver has no
    process sentinel at all.
- Spy mutant **mH** (test copy in a symlink tree; diff `mH_test_diff.txt`): the three `_SPY["on"] = True` lines around the call
  (`:230`, `:247`, `:318`) set to False. `-k "test_gate or test_mutant"` → **29 passed** (`mut_mH_spy_off_test.log`).
  `G.write_spy_live` (`:850-860`) still passes, because `spy_selftest` turns the spy on by itself (`:179`). The private-Optuna
  removal mutant is still killed, but only by sentinels and the inventory: it shows `"writes_during_call": []` where the real
  suite shows `["pathlib.mkdir:optuna_studies"]` (`suite_baseline.log`). So no gate binds the claim "the spy sees no write
  **during the call**".
- The real guarded code makes **no** write anywhere: strace over the whole process, CLI single NN and compare refusals and the
  worker script (`strace_cli_nn.txt`, `strace_cli_cmp.txt`, `strace_wrk.txt`) shows no `O_WRONLY/O_RDWR/O_CREAT`, `mkdir`,
  `rename` or `unlink` except joblib's import-time semaphore probe in `/dev/shm` (create, link, unlink; module load, the same in
  base), one `execve` (the python itself) and no `/dev/nvidia*` open. So T6 is a gap in proof, not a write.
- Fixes (all test-only): inventory the case dir's parent (or the whole scratch run dir) too; stub `os.system`, `os.posix_spawn`,
  `os.fork*` and `subprocess` in the worker driver; add `torch.save`, `io.FileIO`, `sqlite3.connect` to the spy and to
  `spy_selftest`; have one live gate require a non-empty `writes` on the private-Optuna removal mutant (it is non-empty today).
  Or reword the claim. Strace is the stronger proof, if the lead wants one.

**N3 (NEW, nit, doc).** The new R-21 line (`docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:174`) cites
`logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` without saying it is untracked (`.gitignore:85`), the N1 issue
again. The registry note says "main tree, not tracked" (`REGISTRY_REPAIR_20261124.md:208-209`); the R-21 line also cites REV2, which
lands. Add "(main tree, not tracked)".

**E1 (observation, exit code, Python's not the guard's).** If stderr is a closed pipe, the refusal exits **120**, not 1
(`2>&1 >/dev/null | true` and a closed `os.pipe()` both gave 120). A plain `python -c "print(..., file=sys.stderr, flush=True);
sys.exit(1)"` gives 120 too, so this is Python's exit-flush rule. It is never 0 or 2, and WATCHER reads stderr through a live pipe.
Stderr closed (`2>&-`): rc 1.

## What held, with what I ran

**(a) Routes.** All refuse; none trains.

| Route | Result | Evidence |
|---|---|---|
| CLI `--persistent-workers`, `--persistent`, `--pers` (single NN) | rc 1, reason on stderr, inputs never opened, no write syscall | strace, this pass; `cli_nn.err` |
| CLI `--compare-models ... --persistent-workers` | rc 1, one `execve` only (no child), no write syscall | `strace_cli_cmp.txt` |
| `S88_COMPARE_MODELS_CHILD=1` + flag | rc 1 | guard `:3398` before compare branch `:3418` |
| `python nn_gpu_worker.py`, `-m nn_gpu_worker`, `runpy.run_module(..., "__main__")` | rc 1 each; no stdout, no write, no GPU device open | `strace_wrk.txt`, `wrk.out` empty |
| `run()`, `_run_optuna_optimization`, `_spawn_persistent_workers`, 4 worker entries | RuntimeError(reason) | suite below |
| Only setters of `_s96b_use_persistent_workers`/`_s96b_workers` | `:3516` (after the CLI guard, so always False), `:1927/1934` (spawn result or `{}`) | git grep above |
| Other copies of the old code | none in `backups/`; `apply_s96b_patch.py` aborts on markers (`:512-514`); with `--target` it can patch some other file, not this tree | read |

A1 (a stale handle a caller supplies) stays as recorded in `DEFERRED.md:27`.

**(b) Help text.** Parser actions (option strings, dest, default, nargs, const, type, choices, required, action class, metavar) are
**byte-equal** between `5c0e8d2` and this tree (`actions_base.txt` = `actions_new.txt`, `79c1389f…05605`); `allow_abbrev=True`,
no `fromfile_prefix_chars`. 18 argv sets (incl. `--pers`, `--no-pers`, the ambiguous `--p`, `--no`, `--e`, `--enable`, `=1`
forms, `true`) give byte-equal `vars(args)` and error output in both trees (`parse_base.txt` = `parse_new.txt`, `8ee345aa…`). `--help`
is rc 0 in both; the diff is only the three help strings (`help_base.txt`, `help_new.txt`). `--persistent-workers --help` is rc 0
(argparse, help only). The help claims hold: workers default off; `--enable-vmap` has no other reader than `:2174` (batch path,
needs live workers `:2176-2181`) and `:3519`.

**(c) Order and exit codes.** CLI refusal is rc 1 before any input open or write (strace). Worker script rc 1. Exit 2 only from
argparse (B1, recorded). Exit 0 only for `--help`. 120 only with a broken stderr pipe (E1).

**(d) Gates that hold.** Full suite on this tree, once: **32 passed in 117.69s** (`suite_baseline.log`, `018b2445…`). The 9 removal
mutants and 3 unconditional mutants in the suite are killed. My control mB is killed by 5 CLI gates. The private Optuna gate
(flag on: refused, no sentinel, no `optuna_studies/`) and the flag-off gate (reaches `device_probe`, `study_create`) passed.
The tree-family matrix ran 8 cases. Gaps: T3-T6.

**(e) Default path unchanged.** My own AST check (`ast_eq.py.txt`, `ast_default_path.txt`): drop each statement that names
`S96B_OLD_PATH_DISABLED_REASON` (an `if` only when its body is refusal only) plus the `sys.exit` after it. Worker: **equal** to
`5c0e8d2`. Optimizer: equal once the `help=` values are masked, not equal without (the help edits are the only other change).
Self-check base vs base: equal. Negative control (`default=50` → `51` on `--trials`): **not equal**, so the check sees a real change.
With parsing byte-equal (b), the default path is unchanged. Limit: no real `train_single_trial.py` run (as before).

**(f) Doc edits.** Registry note: the JSON rows are at `REGISTRY_REPAIR_OPTION_CLASSES_20261124.json:1542-1571`, flags at
`:1547,1557,1567`, category F, sha256 `ac628851…a7d7`; all match. "Positive switch refuses (exit 1)" and "`--enable-vmap` alone
accepted, no effect with workers off" hold by (b) and (c). R-21 line: "refused in the parent before any child starts" holds
(one `execve`, `strace_cli_cmp.txt`); R-21 is still **OPEN**. The owner direction text matches both citations. Only gap: N3.

## Housekeeping

- Evidence: `data/step5_guard_attack2/` (git-ignored), hashes in `data/step5_guard_attack2_SHA256.txt`. Scripts are kept there as
  `.txt` (`mk_mutants.py.txt` `e08b4fdf…`, `spy_probe.py.txt` `9485b4c5…`, `parse_dump.py.txt` `ffaafd06…`, `run_all.sh.txt`
  `1a8e1a4a…`). `find data -name "*.py"` is empty.
- Mutant copies, the symlink tree for mH and the probes are in `/mnt/scratch/tfm_worktrees/sub/s7b_scratch/`, outside the repo.
- The suite's `data/step5_vmap_guard_tests/` was removed after each run (the LEAK files lived there).
- `git status`: only the copied landing files; no tracked file edited by me.
- The live `optuna_studies/` dir mtime is 2026-11-28 12:50, before this session started (13:49). Not from this pass.

## For the lead

- T3-T6 are test-only fixes and do not change the guard. T3 and T4 are cheap (one argv; one more attribute in two drivers).
- T6: decide between widening the spy and inventory, or narrowing the claim to "no write in the case cwd and no Python-level write call".
- N3: one phrase in R-21.
