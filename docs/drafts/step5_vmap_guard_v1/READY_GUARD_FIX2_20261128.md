# READY: Step 5 old vmap path guard, test fix pass 2 after attack 2 (2026-11-28)

Team Alpha task agent. Worktree `20261128-141105-s7c_guardfix2`, main `5c0e8d2` plus every changed or new file from
`20261128-130547-s7a_guardfix` except `data/` (14 files, copied with `cp -p`, all 14 sha256 equal to s7a at setup). Nothing
was committed or pushed. The pipeline, WATCHER and the relays were not run. No GPU (`CUDA_VISIBLE_DEVICES=""` on every
python command), no rigs, no ssh. The main tree was only read. **Tests only:** the two code files are byte-equal to s7a
(`cmp`, hashes below). The one doc change is item 5. No hit rate is measured or claimed here.

## Prior record

1. **Searches run.** This pass inherits the prior records of READY_GUARD_FIX1 (`docs/drafts/step5_vmap_guard_v1/READY_GUARD_FIX1_20261128.md`,
   "Prior record") and attack 2 (`/home/michael/tfm_worktrees/sub/20261128-134934-s7b_guardattack2/docs/drafts/step5_vmap_guard_v1/ATTACK2_STEP5_GUARD_20261128.md`,
   "Prior record"). Between them those cover `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`,
   `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and
   `docs/exchange/`. New searches for this pass:
   - `git grep -n "addaudithook"` (whole tree): only `tests/test_selfplay_nn.py:42,391,646,737,780`. Its G-NO-SIDE-WRITES gate
     already audits every python process through a run-local sitecustomize (`:40-44`). This pass uses the same method.
   - `git grep -ln "sitecustomize"`: `tests/test_selfplay_nn.py`, `docs/drafts/selfplay_nn_v2/READY_FIX2_SUITE_SELFPLAY_NN_20261127.md`,
     `docs/exchange/from_beta/X-STEP1-CREDIT-WAL_R2_BETA_REVIEW.md:112` (Beta's own harness used one).
   - `ls docs/exchange/{to,from}_beta/ | grep STEP5-VMAP` (main tree): R1, R2, R3 request and review. No R4.
   - Main tree `docs/exchange/DEFERRED.md:26-27` (R2 Q2, R3 Q2), sha256 `c6f82e5c…26a3cc`, unchanged from FIX1.
   - `grep -n -i "vmap guard|STEP5-VMAP|persistent-worker"` in the catalog, to-do, backlog and leads: only the old PWC
     (Step 1) rows `docs/PROJECT_FILE_CATALOG.md:606`, `docs/TODO_CONSOLIDATED.md:310`. Nothing on this guard.
   - `grep -l -i "audit hook|addaudithook"` over `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`: none.
   - `git check-ignore -v logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` → `.gitignore:85:logs/` (for item 5).
2. **Documents that decide or record the subject.** Owner direction
   `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` (main tree, not tracked); design REV2; Beta R1, R2, R3;
   READY_GUARD_CODE, READY_GUARD_TESTS, READY_GUARD_FIX1; attack 1
   (`/home/michael/tfm_worktrees/sub/20261128-113915-s5b_guardattack/docs/drafts/step5_vmap_guard_v1/ATTACK_STEP5_GUARD_20261128.md`);
   attack 2 (above); R-21 (`docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:171-174`).
3. **Labels.** Items 1-5 are fixes for attack 2 T3, T4, T5, T6 and N3: **ALREADY RECORDED** in attack 2 ("Breaks"). The test
   code that closes them is NEW. The audit-hook method is **ALREADY RECORDED** as a project practice
   (`tests/test_selfplay_nn.py:40-44`). E1 (exit 120 with a closed stderr pipe), A1/Beta R3 Q2, A2 and B1 are ALREADY RECORDED
   (attack 2; READY_GUARD_FIX1 "Recorded only") and are recorded only here. Nothing here **CHANGES A RULING**.
4. **Not searched:** the host, ser8 archives, the private repository, project files outside the repository, live state.

## Items (all in `tests/test_step5_old_vmap_guard.py` except item 5)

### 1. T3: CLI gates try shortened flags, in both positions and both orders

- New gate `G.cli_abbrev` (`:769-790`, docstring `:50-51`). 9 argvs, each run through `cli_refused` (`:734`): `--persistent` and
  `--pers` last; `--persistent-workers`, `--persistent` and `--pers` first (before `--survivors`);
  `--no-persistent-workers --persistent` and `--no-persistent-workers --pers`; `--pers --enable-vmap`; `--pers` with `--compare-models`.
- Added to `CLI_GATES` (`:1146`), so the CLI removal mutant must also turn it red.
- Real code: all 9 refused, rc 1, reason on stderr, no sentinel, no write (`suite_full.log`).
- Attack 2 mC (literal `--persistent-workers` string match) is now **killed**, by `G.cli_abbrev` alone (`RUNS.txt`).

### 2. T4: `_enable_vmap` set True and False in G.run_entry and G.private_optuna

- The mpo driver sets `o._enable_vmap` from the case (`:357-358`). `VMAP_VALUES = (True, False)` (`:808`).
- `G.run_entry` (`:811`): 2 families × degenerate/trainable × compare on/off × vmap on/off = 16 cases.
- `G.private_optuna` (`:1075`): 2 families × 2 vmap values = 4 cases.
- Attack 2 mD (both guards narrowed to `_enable_vmap`) is now **killed** by `G.run_entry` and `G.private_optuna`.

### 3. T5: private Optuna tries a tree family

- `G.private_optuna` loops `RUN_FAMILIES` (neural_net, xgboost). `G.private_optuna_off` (`:1090`) does too. With the attribute
  off, each family must reach its first boundary in `OPTUNA_REACH` (`:1072`): NN `device_probe, study_create`; xgboost
  `study_create` (the GPU probe is NN-only, `meta_prediction_optimizer_anti_overfit.py:1879-1880`).
- `MUST_REACH` now applies per case and per family (`:1154`, checked at `:1224-1233`).
- Attack 2 mE (guard narrowed to `neural_net`) is now **killed** by `G.private_optuna`.

### 4. T6: write records the code under test cannot switch off, which see C-level and child-process writes

Three records now back every refusal gate (docstring `:53-64`). Gates `cli_refused`, `_clean_refusal` (`:794`) and
`g_worker_main_spy` require all three to be clean (`_no_write`, `:730`). `G.worker_script` (`:844`) requires the first two.

- **(a) Audit hook.** `AUDIT_SITE` (`:262`) is written as `sitecustomize.py` into scratch and put on `PYTHONPATH`. So it is
  installed before the driver's first line and before the code under test is imported. Python grandchildren inherit it.
  `sys.addaudithook` has no remove call.
  - It logs these events from the whole process, with no on/off switch: `open` in a write mode (builtins.open, io.open,
    io.FileIO, os.open); `os.mkdir/rename/remove/rmdir/symlink/link/truncate/chmod/chown/utime/...`; `shutil.*`;
    `tempfile.mkstemp/mkdtemp`; `sqlite3.connect`; `subprocess.Popen`; `os.system`; `os.exec*`; `os.posix_spawn`;
    `os.spawn*`; `os.fork/forkpty`.
  - Each line goes out at once with `os.write` to a log outside the case root.
  - The gates also require three markers: install, call phase (drivers only), and the main process's exit marker
    (written by atexit). So a run that closes the log, unregisters atexit or calls `os._exit` fails closed. `read_audit`
    is at `:625`, `_audit_ok` at `:654`.
- **(b) Whole-root inventory.** `sandbox` (`:608`) puts HOME, TMPDIR/TMP/TEMP, XDG_* and cwd in one case root. cwd sits
  two levels down (`root/w/cwd`).
  - `_inventory` (`:574`) records sha256 plus mode for files, `<dir>`, `<link>target` and other node types, without
    opening a FIFO. It covers the whole root before and after.
  - So a write by C code (torch.save with a path) or by a non-python child, in cwd or one or two folders up, shows.
- **(c)** The old in-process spy stays as a third record. Its false comment at the old `:125` ("torch.save through open")
  is replaced (`:141-148`): it now lists what that spy does not see and points to (a) and (b).
- **Live proof** (`G.write_spy_live`, `:1104-1140`, new `audit_selftest` `:211`). In both drivers:
  - each of 16 ops gives at least one audit event, and a read gives 0. The ops: open w, io.FileIO w, os.open O_CREAT,
    Path.write_text, Path.mkdir, os.replace, os.remove, os.truncate, rmtree, np.save, mkstemp, sqlite3.connect,
    os.system, real subprocess.Popen, posix_spawn, fork+exec.
  - torch.save gives **0** audit events (C++ writer, as attack 2 found). The inventory shows `w/T_torch.pth`,
    `w/T_system` and `w/T_popen`, all one folder up.
- **Binding to a real code path:** the private-Optuna removal mutant must show the audit event
  `os.mkdir:(... 'optuna_studies' ...)` in every case (`MUST_AUDIT_WRITE`, `:1155`; check `:1230-1232`). It does
  (`suite_full.log`).
- Real code: every refusal case has `"audit_writes": []`, `"files_written": []`, `"writes_during_call": []` and
  `"audit_live": true`.
- **Limit:** a write by C code or a non-python child more than two folders above cwd (outside the case root) is seen by
  neither (a) nor (b). Attack 2's strace of the real code (no write syscall, `strace_cli_nn.txt`, `strace_cli_cmp.txt`,
  `strace_wrk.txt`) is still the only whole-filesystem proof.

### 5. N3: R-21 says the owner-direction log is untracked

`docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:174` now reads "(owner direction `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`,
main tree, not tracked: `logs/` is git-ignored, `.gitignore:85`; design …REV2.md)". R-21 stays **OPEN**.

## Mutant table

Runner `data/step5_guard_fix2/run_mutants.sh.txt`, builder `mk_mutants.py.txt` (attack 2's text, plus new channels). Each
code mutant ran as `STEP5_GUARD_CODE_DIR=<mutant> pytest -k test_gate` (21 gates). The test mutants ran from symlink trees
with only the test file changed (`mH_test_diff.txt`, `mT_test_diff.txt`). Results: `RUNS.txt`, one `mut_<name>.log` each.
"LEAK files" counts the mutant's files that the cases left in their case roots.

| Mutant (source) | What it does | Result | Gates red | LEAK files |
|---|---|---|---|---|
| a1_m1 (attack 1 T1) | private Optuna guard removed | **killed** | G.sites, G.private_optuna | 0 |
| a1_m2 (attack 1 T2) | run() guard `and model_type == 'neural_net'` | **killed** | G.run_entry | 0 |
| r3_uncond_optuna (Beta R3) | private Optuna guard `if True:` | **killed** | G.private_optuna_off | 0 |
| mA (attack 2 T6) | CLI guard torch.save one folder up | **killed** | all 6 CLI gates | 14 |
| mB (attack 2 control) | CLI guard torch.save in cwd | **killed** | all 6 CLI gates | 14 |
| mC (attack 2 T3) | CLI guard on literal argv string | **killed** | G.cli_abbrev | 0 |
| mD (attack 2 T4) | run + Optuna guards `and _enable_vmap` | **killed** | G.run_entry, G.private_optuna | 0 |
| mE (attack 2 T5) | Optuna guard `and neural_net` | **killed** | G.private_optuna | 0 |
| mF (attack 2 T6) | `_train_fold` subprocess touch one up | **killed** | G.worker_train_fold | 1 |
| mG (attack 2 T6) | run() `os.system('touch ../LEAK')` | **killed** | G.run_entry | 16 |
| mI (new, io.FileIO) | Optuna guard io.FileIO one up | **killed** | G.private_optuna | 4 |
| mJ (new, sqlite3) | spawn guard sqlite3.connect one up | **killed** | G.spawn | 1 |
| mK (new, posix_spawn) | CLI guard posix_spawn touch one up | **killed** | all 6 CLI gates | 14 |
| mL (new, C-level in worker) | `_run_worker` torch.save one up | **killed** | G.worker_run_worker | 1 |
| mH2 (new, spy off from code) | run() sets `__main__._SPY['on']=False`, then open() one up | **killed** | G.run_entry | 16 |
| mH (attack 2, test: spy off) × real code | the three `_SPY["on"]` lines False | 30 passed (correct: no write to catch) | — | 0 |
| mH × mA, mG, mF, mI, mJ, mK, mL, mH2 | spy off, write mutant | **all 8 killed** (same gates as above) | as above | as above |
| mT (new, test: audit hook not installed) × real code | `PYTHONPATH` to the hook dropped | **fails closed**: 16 refusal gates red (`audit_live` false) | 16 | 0 |
| in-suite: 9 removal mutants | each guard removed | **killed** (`suite_full.log`) | per `MUTANTS` | — |
| in-suite: 3 unconditional mutants | main/run/Optuna `if True:` | **killed** (`suite_full.log`) | per `UNCONDITIONAL` | — |

With the spy off, which record caught each write (from the `mut_mH_spy_off_test__*.log` details):
- mA and mL (torch.save): inventory only (`files_written: ["w/LEAK_mA.pth"]`, `audit_writes: []`).
- mF: audit `subprocess.Popen` plus inventory.
- mK: `os.posix_spawn` plus inventory.
- mJ: `sqlite3.connect` plus inventory.
- mI: `open(... 'w')` plus inventory.
- mH2: `open(... 'w')` plus inventory.
- mG: `os.system` plus inventory.

The old spy's `writes_during_call` was `[]` for every one of these runs.

## Suites (each once, one after the other, final tree)

| Suite | Result | Log (sha256) |
|---|---|---|
| `tests/test_step5_old_vmap_guard.py` | **33 passed in 174.26s**: 21 gates, 9 removal + 3 unconditional mutants killed | `data/step5_guard_fix2/suite_full.log` (`e073c1a63fdbef801966903fcf221bdbbd1aa27727e2a3116468f727dc2b56af`) |
| `tests/test_flag_model_binding.py` | **60 passed in 58.48s** | `data/step5_guard_fix2/flag_model_binding.log` (`5d8ed8126d64bc22c67dd5c78c9b70b8dfe849a3fcf6c20336bdcd26ab508d8b`) |
| `tests/test_ch14_diag_land_defaults.py --out data/ch14_land/guardfix2_20261128_150846` | **87/87 gates pass; mutants killed 9/9**; wall 438.3 s | `data/step5_guard_fix2/ch14_land_guardfix2.log` (`1ac7a4c1d6aa61a38f6dc46542f34c4fccfeea42508fabc63c259d6194b0f750`) |

- The first Chapter 14 attempt was rc 1 with only "--out must be a NEW directory under <worktree>/data/": I had pointed
  `--out` outside `data/`. It ran nothing. It was rerun as above. Both lines are in `SUITES.txt`.
- The `--out` tree (185 MB, 23001 .py copies) was deleted after the log was copied.
- An earlier full guard run on an interim tree (one marker fix later) is kept as `suite_draft1.log` (33 passed, 187.02s).
- Command form: `source ~/venvs/torch/bin/activate; CUDA_VISIBLE_DEVICES="" python -B -m pytest -p no:cacheprovider -q -rA <file>`.

Other evidence hashes: `RUNS.txt` `6ff5e4fd…4d8d`, `mk_mutants.py.txt` `e446a688…866a`, `run_mutants.sh.txt` `1a0eab7b…3bf25`,
`mH_test_diff.txt` `3ef1696b…5a7a760`, `mT_test_diff.txt` `701ed412…c7b45`, `suite_draft1.log` `5d08e04c…6bfd717`.

## Housekeeping

- `find data -name "*.py"` is empty.
- The guard suite removed its own scratch: `data/step5_vmap_guard_tests/` is gone, and the LEAK files lived there.
- `data/w3_runner_test/` is left by `test_flag_model_binding.py`, as in FIX1. It is ignored and holds no .py.
- The live `optuna_studies/` is unchanged: newest file 2026-11-19. The sandbox now keeps `G.private_optuna_off`'s
  `optuna_studies/` inside the case root.
- No `catboost_info/` at the worktree root.
- The mutant copies, test trees and probe are in `/mnt/scratch/tfm_worktrees/sub/s7c_scratch/`, outside the repo.
- Runtime cost: the guard suite went from 113s (FIX1) to about 175s, from the 16-case run matrix and the 9 abbreviation cases.

## Landing file list

All go through owner_land. None is hand-landed (FIX1 prior record, search 4). The code files match s7a byte for byte (`cmp`).

| File | State | sha256 |
|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | unchanged from s7a | `e454e11ea786af8f3c962d6dcc40f73ff43e39389928c218957f8324aafd9459` |
| `nn_gpu_worker.py` | unchanged from s7a | `2736f7c65f92f93c3392261846a954bf8d49e4ef6721447df920c300907c2903` |
| `tests/test_step5_old_vmap_guard.py` | **changed this pass** (items 1-4) | `adfb189836be7e90f21e7d65bccc963459d227aacae3ac20891a2ec12b8e4eae` |
| `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md` | **changed this pass** (item 5) | `c34dc7359508475cb27a1f721d253ccd817557d59d87ebf628375eb9483b3631` |
| `docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md` | unchanged from s7a | `49f761dcecc2b1e60b2dee427a8f6ab8acd192a110551bc419000b004b832fe9` |
| `docs/drafts/step5_vmap_guard_v1/READY_GUARD_FIX2_20261128.md` | new, this report | (take at landing) |
| `docs/drafts/step5_vmap_guard_v1/READY_GUARD_FIX1_20261128.md` | unchanged from s7a | `9152492287cd23a6549cf0cda12a8e5cee5ce9f8016763dcd6e5f0f6eed6a814` |
| `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127.md` | unchanged | `766652dadd3f175ead77ddf7f8333960ea39a5e471a1d99d5dd775570e873f90` |
| `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md` | unchanged; cited by the reason text | `10da7e89b1395b7f40f8ddc51de2ac0e7575a674bc5bcad733ddc9f6f69d5c2b` |
| `docs/drafts/step5_vmap_guard_v1/READY_GUARD_CODE_20261128.md` | unchanged | `e0fa1e3c0403cfb5731dfbf247bee347911ceddb6ab38c350d2363fdf1848547` |
| `docs/drafts/step5_vmap_guard_v1/READY_GUARD_TESTS_20261128.md` | unchanged | `2499ff0f4c0946a988a52b34550ddd22b73117872985cfafbdb91cc12b02bd50` |
| `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md` | unchanged | `ddfc9475e383a90c24e6855c6c45632c2643225e1acab500df5c1ef31cad197e` |
| `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md` | unchanged | `0644a5d89c2d752cfb263002a9c506199e11c8b87dac6e563cc9edb3d5340d5a` |
| `docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md` | unchanged | `372c6e50806d8dadb2ea2889a4a7e38c35f3627d6e76e888f3b8cc3f5bb3fba4` |
| `docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R2_ALPHA_REVIEW_REQUEST_design_rev2.md` | unchanged | `9f6d2d898dda09e74ef4734ac4e37e9edd85ccc0aa41113d0ac4a70785e6147e` |
| `docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R3_ALPHA_REVIEW_REQUEST_code_before_commit.md` | main tree only, not copied (FIX1 list) | `d84434d787f63c22145310229ff40ca410af6885e843b4fb47bc30cf9443bf47` (FIX1; not re-hashed) |
| `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R3_BETA_REVIEW.md` | main tree only, not copied (FIX1 list) | `9df670c3ef7cf791dc82cd9f58600d35a5be32eff0135d2d342532aa3475cd7d` (FIX1; not re-hashed) |
| `docs/exchange/DEFERRED.md` | main tree only (uncommitted, relay-owned); carries R3 Q2 at `:27` | `c6f82e5c7b0fc73eeb59c29cb5420b700d68e4bbca9c320292e4ecbbeb26a3cc` (re-hashed this pass) |

`data/step5_guard_fix2/` is git-ignored evidence and does not land.

## For the lead

- The code did not change, so attack 2's route, parsing, exit-code and AST findings (its sections a-c, e) still apply.
- This test diff has had no attack agent yet. By the CLAUDE.md rule, one should attack it before any Beta round.
- The fresh-copy proof should run the full suite list once.
- T6 limit (item 4): nothing sees a C-level or non-python-child write more than two folders above cwd, except strace.
  The lead can choose to add a strace gate, or to accept the limit as stated.
