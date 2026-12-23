# READY s499a — B149 + B150, round 3b (test-only; owner 2026-12-20 6:48 PM block, item 2)

Team Alpha build. It fixes what the owner ruled from attack s496a, on top of round 3 (s492a). Only test files change.
Next: Beta, with F3 and median fill. Nothing here measures hit rate.

Base: 590a7cb6a73610d19606d907b051caacc911f8b6 (worktree HEAD checked equal before any work; main at launch: same)
Proof and scratch: `~/s499a_scratch/` (details under "Proof and scratch locations").

## Prior record

### Searches run (worktree at BASE plus package_s492a.diff plus package_s496a_tests.diff)

```
S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* \
   docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"
grep -rln -- "B150" $S;  grep -rln -- "B149" $S;  grep -rln -- "_b150_json_rows" $S
grep -rln -- "J6_B150\|_j6_freeze" $S;  grep -rln -- "B150_SIDECAR_REL\|b150_additions" $S
grep -rln -- "nn_nan_fill" $S;  grep -rln -- "s496a\|s499a\|round 3b\|r3b" $S
grep -rln -- "median fill\|median-fill" $S
```

### What was found

- `docs/TODO_CONSOLIDATED.md:399` row B149 and `:400` row B150 (open). The round 0-3 work and this round are not in
  them yet; that is the lead's at landing.
- No hit for `_b150_json_rows`, the j6 names, `B150_SIDECAR_REL`/`b150_additions`, `nn_nan_fill`, the run ids, or
  median fill.
- Owner rulings read from `~/b150_r3b_inputs/RULINGS_b150_r3b.txt` only (6:48 PM block item 2; 3:48 PM block item 2).
  `sha256sum -c SHA256SUMS_lead`: 5 of 5 OK. READY_s492a read in full; ATTACK_s496a Findings and "For the owner" read
  in full.

### Labels

| Item | Label |
|---|---|
| G1: j6 freezes `_b150_json_rows` and gains a json-path behavioural case | ALREADY RECORDED (owner 6:48 PM item 2; ATTACK_s496a G1, For the owner 1) |
| G2: land_defaults allows `nn_nan_fill` in the sidecar file only | ALREADY RECORDED (owner 6:48 PM item 2; ATTACK_s496a G2, For the owner 2) |
| N1: land s496a's `test_c7` | ALREADY RECORDED (owner 6:48 PM item 2; ATTACK_s496a N1) |
| N2-N5 limits | ALREADY RECORDED (same) |
| F3 and median fill to Beta | ALREADY RECORDED (owner 3:48 PM item 2; 6:48 PM item 2) |
| s496a's `_j6_freeze_passes` helper now calls j6's own freeze (needed for `test_a3` to flip) | NEW (test-only, see item 1) |
| New file `tests/test_b150_r3b_s499a.py` (pins this round's changes for the mutants) | NEW (test-only) |

No item CHANGES A RULING.

### Not searched

The Zeus and rig hosts, ser8 archives, the private repository, project files not in the repository, git-ignored
`logs/e2e_session/OWNER_RULING_*`, other worktrees.

## Inputs and apply

- `git apply --check` then `git apply` of `package_s492a.diff` on BASE: **applied clean**. Warnings only: 7 lines with
  trailing whitespace (the diff's own `+` lines in drafts logs; N3). No rejects.
- Then `package_s496a_tests.diff`: **applied clean**, no warnings.

## What changed (line numbers on NEW)

Only test files. No non-test file changes.

1. **G1, j6** — `tests/test_b136_step5_all_families_failed.py`
   - `:892-899` new `J6_B150_JSON_ROWS_SRC`: the exact source of `_b150_json_rows` as B150 wrote it (docstring, the
     same `open` and `json.load` as c832b4f's inline read, nothing else).
   - `:902-924` new `_j6_freeze_problems(selfplay_text, mpo_text)`: the byte freeze as one function. It checks
     `survivors_to_xy_step5` (equal to c832b4f), `load_survivors_with_features` (c832b4f plus exactly the B150 edits),
     and now `_b150_json_rows` (equal to `J6_B150_JSON_ROWS_SRC`; a missing function is named "(missing)"). The two old
     checks are unchanged; they moved into the function.
   - `:927-968` `test_j6_...`: calls the function (`:940`). The old behavioural half is unchanged. New behavioural case
     (`:950-970`): the same 20 rows (absent target at rows 3 and 7) with one NaN token in feature `f1`. Read three ways:
     ijson with the token (ijson stops, the B150 fallback reads through `_b150_json_rows`), ijson blocked with the
     token, ijson blocked without it. Each X and y must equal selfplay's `survivors_to_xy_step5` on the same rows,
     NaN-equal. ijson is blocked with `mock.patch.dict(sys.modules, {"ijson": None})`, so j6 keeps its one argument
     (`test_a4` calls it with `tmp_path` only).
2. **G1, s496a's test** — `tests/test_b150_r3_attack_s496a.py`
   - `:53-56` `_j6_freeze_passes` now calls j6's `_j6_freeze_problems`. Its docstring said "exactly as j6 computes
     it"; at round 3 it copied only the loader check, so `test_a3` could not flip without this.
   - `:146` `test_a3`: xfail removed; docstring updated (`:149-150`). Module docstring note (`:11`).
3. **G2, land_defaults** — `tests/test_ch14_diag_land_defaults.py`
   - `:888-890` new `B150_SIDECAR_REL = "models/reinforcement/best_model.meta.json"`.
   - `:732` `structure(..., b150=True)` sets the key aside only when `rel == B150_SIDECAR_REL`. In any other file it
     counts, as any key does. Docstring `:718-720`.
   - `:942-950` `b150_additions`: on the NN, `added` must equal `{B150_SIDECAR_REL: ["nn_nan_fill"]}` exactly; on a
     tree, `{}`. Paths are `as_posix()`. Docstring `:931-934`.
   - `tests/test_b150_r3_attack_s496a.py:281` `test_c5`: xfail removed.
4. **N1** — `test_c7` (`tests/test_b150_r3_attack_s496a.py:341`) lands with s496a's file. No change to it.
5. **New file** — `tests/test_b150_r3b_s499a.py` (120 lines). Each test pins one change of this round, so each
   mutant below has a killer:
   - `test_s1` (`:54`) `structure(b150=True)`: key in the sidecar set aside; in another file, or in both, it counts.
   - `test_s2` (`:68`) the freeze names `_b150_json_rows` on a comment line, a changed return, and a removed function.
   - `test_s3` (`:84`) the new behavioural case alone (files on disk unchanged, `_b150_json_rows` swapped in memory to
     fill an absent target with 1.0): j6 fails "differ from selfplay". Control passes.
   - `test_s4` (`:105`) `b150_additions` alone: the key moved to, or also written to, another NN JSON is refused.
   Why this file: `test_c5` is a conjunction (`b150_additions` and `structure`). With one of the two fixed, reverting
   the other leaves `test_c5` green (mutants K5, K6 below). So each half needs its own test.

Not edited: any code file, `docs/TODO_CONSOLIDATED.md`, `CLAUDE.md`, Gate 22's allowlist.

## Limits (N2-N5, owner: limits, no change)

- **N2** The `nn_nan_fill` subtree is not compared in land_defaults; `structure` sets the whole subtree aside (now in
  the sidecar only). Its content is gated in `tests/test_b150_nn_nan_fill.py`, not here.
- **N3** The cumulative diff gives 7 trailing-whitespace warnings, not "the same three" READY_s492a states. The extra
  ones are in round 3's drafts log files. Harmless.
- **N4** The selfplay NaN-token test puts every NaN/Infinity in the excluded `score` column under `step5`. s496a's
  `test_b1` covers kept columns (equal to BASE byte for byte; NN refuses "Non-finite" under both profiles).
- **N5** land_defaults mutant B1 adds `--normalize-features`, which the base call already holds, so its detail line
  shows "extra args []". The kill is real; the message is thin.
- Standing from READY_s492a: A1 (two NN paths with no scaler), A2-A8; READY_s481a L1, L2, L4-L9.
- New, this round: the j6 behavioural case puts the NaN token in a feature, never in the target (a NaN target is B136's
  refusal, tested in j7). `J6_B150_JSON_ROWS_SRC` pins the docstring too: a docstring edit to `_b150_json_rows` turns
  j6 red and must amend the constant.

## Found, not fixed

- `tests/test_b150_r3_attack_s496a.py:281-287` `test_c5` stays a conjunction: it is red only while both halves are
  wrong. It now passes; on its own it would not catch a revert of only one half. `test_s1`/`test_s4` cover that.
- `tests/test_b150_selfplay_nan_token_s492a.py:27` pins `BASE_SHA = 9b735e2` (the base of round 3) for its `git
  archive`. Main is now 590a7cb. It still passes (selfplay files are equal on both), but the lead may want it to name
  the landing base at landing.
- First launches of my proof lanes failed twice before logging (my lane script: `set -u` broke `venv/bin/activate`;
  then `--out` must sit under the lane's `data/`). No test effect; noted for the record. Logs of the `--out` try are in
  `~/s499a_scratch/proof/logs/*try2.log`.

## Tests, red/green

Lane clones under `~/s499a_scratch/proof/` (`git clone --shared` of the worktree, detached at BASE, files checked out
from a git tree object: round 3 = BASE + package_s492a + package_s496a_tests, tree `7be9d6a9`; round 3b = that plus
this round, tree `335a2ae3`). One process and one basetemp per suite, all side by side, `CUDA_VISIBLE_DEVICES=''`,
`~/venvs/torch`. Logs: `proof_logs/` in this folder.

| Suite | Round 3 | Round 3b |
|---|---|---|
| `tests/test_b150_r3_attack_s496a.py` (as each round ships it) | 33 passed, 3 xfailed (a3, c5 x2) | **36 passed**, no xfail |
| same file of round 3 with `--runxfail` | **3 failed** (a3, c5[moved_to_diag], c5[also_in_diag]), 33 passed | — |
| `tests/test_b150_r3b_s499a.py` (new; copied into the round-3 lane) | 9 failed (names not there: `_j6_freeze_problems`, `B150_SIDECAR_REL`) | **9 passed** |
| `tests/test_b136_step5_all_families_failed.py` (j6) | 210 passed | **210 passed** |
| `tests/test_ch14_diag_land_defaults.py --part single` | 117/117 gates, 18/18 mutants (780 s) | **117/117 gates, 18/18 mutants** (780 s). NN `b150_additions_exactly`: added `{models/reinforcement/best_model.meta.json: [nn_nan_fill]}`, the only file allowed now; N1 meta-gate and B1-B4 killed |
| `tests/test_b150_selfplay_nan_token_s492a.py` | 1 passed | 1 passed |
| `tests/test_b150_nn_nan_fill.py` | 24 passed | 24 passed |
| `tests/test_b150_r2c_s481a.py` | 13 passed | 13 passed |
| `tests/test_b149_attack_s472a.py` | 20 passed, 2 xfailed (f1, f4) | 20 passed, 2 xfailed |
| `tests/test_b149_long_int_guard.py` | 35 passed | 35 passed |

Non-vacuity on 3b:
- j6 still fails when its target is removed: the c832b4f loader without the B150 lines is refused (`test_a0`, passes
  on 3b); `_b150_json_rows` removed or changed is refused (`test_s2[removed|comment|fill]`); the json-path cases
  catch a filling read (`test_s3`).
- land_defaults: its N1 meta-gate (in the `--part single` run above) and s496a's `test_c7` (4 cases, the real gate
  lines; fails when full adds only the pair, when the pair is missing, on `--nan-fill median`) pass on 3b.
- `todo_landing_check` not run (the lead's at landing; no row changes here).

## Mutants (one per change of this round)

Logs: `mutant_logs/`. Driver: `mutate_s499a.py` (one exact text edit, must hit once). K1/K2 run j6 through its
`B136_MPO` hook on a mutated copy of MPO; K3-K6 run in a lane clone of round 3b with the test file mutated.

| Id | Change it reverts or breaks | Result, killed by |
|---|---|---|
| K1 | MPO `_b150_json_rows`: one comment line added | KILLED by j6 ("_b150_json_rows ... changed") |
| K2 | MPO `_b150_json_rows`: absent target filled with 1.0 (s496a's M2, on disk) | KILLED by j6 (byte freeze); in memory, with the freeze bypassed, by `test_s3` (behavioural case) |
| K3 | j6 freeze no longer checks `_b150_json_rows` | KILLED by `test_a3` (s496a) and `test_s2` x3 |
| K4 | j6's new json-path cases removed | KILLED by `test_s3` |
| K5 | land_defaults `structure` sets the key aside in every file (round-3 form) | KILLED by `test_s1[other_file]`, `[both]`. `test_c5` does not kill it alone |
| K6 | land_defaults `b150_additions` back to the union of keys (round-3 form) | KILLED by `test_s4` x2. `test_c5` does not kill it alone |
| K5+K6 | both (the round-3 land_defaults) | KILLED by `test_c5` x2, `test_s1` x2, `test_s4` x2 |

## For Beta (what the request should ask)

- **Q1 train-mean, with median fill beside it** (owner 3:48 PM). Is train-fold mean fill (0 after scaling; a column
  with no finite train cell is 0 everywhere) the right NN default? Next to it, train-fold median fill: robust to
  outliers; the fill is no longer 0 after scaling, so the checkpoint and Step 6 carry one more saved vector. Not
  built. Ask which, and what hit-rate measurement would settle it.
- **Q3 F3** (READY_s481a L5). `_b149_long_int_fault` refuses a non-regular file by `os.stat` on the path, then opens
  by path. A swap to a FIFO between the two is not caught. The F2-pointer pattern (non-blocking open, `fstat` on the
  fd) would be. Does the by-path check meet the 1:05 PM ruling? The fd form is not built.
- **j6 as amended, with G1 fixed.** Does the freeze allow exactly the B150 lines and nothing else, now that it also
  covers `_b150_json_rows`? Is the json-path case (NaN token in a feature; ijson and ijson blocked) enough?
- **land_defaults as amended, with G2 fixed.** The key is allowed in `best_model.meta.json` only. Is setting the whole
  `nn_nan_fill` subtree aside acceptable (N2)?
- **Selfplay unchanged.** Is the probe's scope (READY_s492a A3; N4) enough for "selfplay output unchanged for an input
  with a NaN token"?
- **Limit stated:** the two NN paths with no scaler (`MultiModelTrainer._train_neural_net`, `_run_model_comparison`;
  READY_s492a A1). A NaN there stays NaN, as at BASE.
- F4 is its own row, not in this package; `test_f4` stays strict xfail.

## Proof and scratch locations

All under `~/s499a_scratch/` (outside the worktree). Remove at landing: byte-check, `chmod -R u+w ~/s499a_scratch`,
then `rm -rf ~/s499a_scratch`.
- `proof/` — `lane.sh`, `launch.sh`, `pids.txt`, `launch.out`, `logs/` (one log per suite and mutant lane), `bt/`
  (basetemps). Every lane clone removes itself after its run.
- `mut/` — `mutate.py`, `runmut.sh`, `runmut.out`, `mpo_K1_*.py`, `mpo_K2_*.py`, K1/K2 logs and basetemps.
- `idx/` — temporary git index files and tree ids (`r3_tree.txt`, `r3b_tree.txt`, file lists). `git write-tree` put
  loose objects in the shared object store, no ref.
- `r3snap/` — round-3 copies of the three test files this round edits. `bt/`, `logs/` — my first quick runs.
  `patch_j6.py`, `patch_att.py` — the edit scripts.
- In the worktree: the package files, my new test file, and this folder.

## Stopped on

Nothing stopped. Every item of the brief was built and tested. Open points are Beta's (Q1, Q3) and the lead's (B149 and
B150 row updates, the F4 row, `todo_landing_check` C1 at landing).

## Package files

- `package_s499a.diff`: cumulative against BASE_SHA: B149 + B150 rounds 0-3, s496a's tests, and this round (code,
  tests, drafts folders, including the git-ignored result files the earlier rounds shipped).
- `r3b_only_s499a.diff`: this round only, against BASE + package_s492a.diff + package_s496a_tests.diff.
- Neither diff holds itself or `SHA256SUMS`. `SHA256SUMS` paths are relative to this folder.
- Checked, each in its own fresh clone at BASE: `package_s499a.diff` applies clean; `package_s492a.diff`, then
  `package_s496a_tests.diff`, then `r3b_only_s499a.diff` apply clean. In both, all 89 package files are byte-equal to
  this worktree. Whitespace warnings come only from `+` lines of drafts log files (test output), none from code or
  test files.
