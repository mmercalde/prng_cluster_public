# READY: item 3 lane 1, second fix pass, suite agent (G1 to G4 gates)

Team Alpha suite agent, 2026-11-27/28. Worktree `20261127-235224-s3k-fix2suite`, main `33f21ea`. No commit, no push, no
pipeline, no WATCHER, no relay run, no GPU (`CUDA_VISIBLE_DEVICES=""` on every command), no taskset. I edited only
`tests/test_selfplay_nn.py` and `tests/test_ch14_diag_land_defaults.py`.

## Prior record

- Searches: none beyond the brief. This is a suite report for a lead-ruled pass. The sources are the brief's files:
  Beta `docs/exchange/from_beta/X-SELFPLAY-NN_R2_BETA_REVIEW.md` Q1 and Q4 (main tree, read only), the design
  `_land_item3/docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md:300-308`, and the earlier fix reports
  READY_FIX_CODE / READY_FIX_SUITE.
- Items: G1 to G4 are `ALREADY RECORDED` as the lead's rulings for this pass (brief) and as Beta R2 Q1 and Q4.
  Nothing here `CHANGES A RULING`.
- Not searched: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/LEADS.md` and the rest of the standard list,
  the host, ser8, the private repo.

## Null results first

- **Own worktree (first fix-pass code, landing set): the 5 new gates FAIL, as expected.** Each fails at the defect
  Beta reported. Result line:
  `RESULT gates 29 passed, 5 failed, 0 skipped of 34 (skipped: none); mutants 36 killed, 6 not killed, 0 skipped of 42; wall 456s`
  (log `data/selfplay_suite_own.log`, summary `data/selfplay_nn_v2_tests/run_20261128_002126/summary.json`). The
  6 "not killed" are the new mutants, marked `NOT_CREDITABLE (clean gate not green)`. The 29 old gates all pass, and
  all 36 old mutants are killed. That run used an earlier version of the suite file: only M-ERROR-EMITS has changed
  since, and M-NO-WINNER-EMITS was added. Both would be NOT_CREDITABLE on this code anyway.
- **First ch14 run is void because of me.** `BOUNDARY.nothing_outside_out_changed` FAILED: my own default-path probe
  wrote `data/g2_default_probe/cur/*` while the run was going. The gate caught a real write outside `--out`, and that
  write was mine. I reran it with nothing else running. The first console is kept as
  `data/ch14_run1_console_boundary_selfinflicted.log` (86/87, mutants 9/9).
- **M-ERROR-EMITS was re-aimed twice** after its first anchor missed on the code agent's build (details in the mutant table).

## Fact for G2: the default path at 33f21ea (the lead asked)

On the trees-only default, **33f21ea writes a candidate from an `error` result** when the tracked threshold is used.
Input: `configs/selfplay_config.json` as tracked (`min_fitness_threshold -1.0`, read live) with `max_episodes 1`, and
`survivors.json` = `[]`. The CLI is the `selfplay_orchestrator.py` from `git archive 33f21ea` (blob `d7da601b`
verified). It exits 0 and writes `learned_policy_candidate.json` with
`{'model_type': 'error', 'fitness': 0.0, 'val_r2': 0.0, 'policy_id': 'policy_p_ep001'}`. Where this comes from:
`git show 33f21ea:selfplay_orchestrator.py` line 891 (`Empty survivors file`), lines 707/711 (the `model_type="error"`
result, fitness 0.0) and line 533 (`fitness >= min_fitness_threshold` emits). Probe outputs:
`data/g2_default_probe/{pin,cur}/`. The landing set (`cur`) behaves the same way. The gate re-proves this on every run
at `[INFAIL-PIN-EMITS]`.

## New gates (`tests/test_selfplay_nn.py`)

Helpers are at `:2321-2405` (`_g_run`, `_run_dirs`, `_tele_entries`, `_record_in_run`, `_episode_arm`, `_tele_linked`,
`_no_candidate`, `NOWIN_CFG`). Two new tamper modes in the run-local sitecustomize (`HOOKS_SRC`):
`'treefail'` makes every `lightgbm.LGBMRegressor.fit` raise (`:437-444`), and `'notrainer'` makes
`import inner_episode_trainer` raise ImportError (`:445-453`). Each gate checks that its tamper fired
(`TAMPER_HIT`). The docstring lists the gates at `:96-118`. They are registered in `GATES` at `:2538-2539`.

| Gate (file:line) | Credited assertions, in order | What it runs |
|---|---|---|
| G-NO-WINNER `:2423` (body `_gate_no_winner :2407`) | NOWIN-RECORD, NOWIN-EPISODE, NOWIN-TELEMETRY, NOWIN-NO-CAND | G1: `--model-types neural_net`, 4 survivors, k_folds 3, policy conditioning off, `--fold-work-root runs`. Wants one run folder with `episode_record.json`, whose `episodes` holds exactly one entry with `status == 'no_winner'` and an `nn_arm` with status `incomplete`, cause_code `fold_too_small`, a non-empty cause and a bool device_fallback. A telemetry entry must carry that nn_arm, `run_storage_id ==` the run folder name, and an `episode_record_path` that resolves to the record. No telemetry entry may say `not_requested`. No `learned_policy_candidate.json`. The exit code is not asserted. |
| G-NO-WINNER-ALL `:2428` | NOWALL-RECORD (includes TAMPER_HIT treefail), NOWALL-EPISODE, NOWALL-TELEMETRY, NOWALL-NO-CAND | G1, every named family failing: `lightgbm,neural_net` with tamper `treefail`. The NN fold is too small, so cause_code is still `fold_too_small`. |
| G-INPUT-FAIL `:2440` | INFAIL-RECORD, INFAIL-EPISODE, INFAIL-TELEMETRY, INFAIL-NO-CAND, INFAIL-PIN-EMITS, INFAIL-DEFAULT-NO-CAND | G2: `survivors.json` = `[]`, `lightgbm,neural_net`, tracked config with conditioning off. Wants nn_arm `incomplete`/`input_failure` (never `not_requested`), with a cause holding the load message ('mpty' or 'survivors'). Wants the record and the linked telemetry, and no candidate. Then the trees-only default: tracked config as committed, no work-root flag, no `--n-jobs`. The pinned 33f21ea must emit (a recorded fact) and the code under test must not. |
| G-TRAINER-UNAVAIL `:2472` | TRUN-RECORD (includes TAMPER_HIT notrainer), TRUN-EPISODE, TRUN-CAND | G2: tamper `notrainer`. neural_net is named in the config file, because `--model-types` calls `parse_model_types`, which comes from the trainer. Wants a record in the run folder and one episode with nn_arm `incomplete`/`trainer_unavailable`. A candidate is allowed (the ruling covers `error` results, and this fallback gives `mock`), but if one is written its nn_arm must be `incomplete`/`trainer_unavailable`. |
| G-RECORD-PATH `:2500` | RECPATH-ESCAPE, RECPATH-NO-WRITE, RECPATH-NESTED, RECPATH-ABS | G3: `--episode-record '../episode_record.json'` and `'sub/../../x.json'` must each exit non-zero with `ValueError` in stderr, and a ValueError line must name the path. No `episode_record.json` or `x.json` may exist anywhere in the project (in or out of a run folder), and no candidate. Then `'sub/rec.json'` must give exit 0, the file at `<run>/sub/rec.json`, and the record must name that path. An absolute path outside the run folder must give exit 0 with the file written. |

## New and changed mutants (`MUTANTS`, `tests/test_selfplay_nn.py:2827-2853`)

Each is a source edit in a copy of the code root, with a `MUTANT_HIT` marker in the edited code.

| Mutant (line) | Edit in `selfplay_orchestrator.py` | Credited |
|---|---|---|
| M-NO-WINNER-STATUS `:2829` | every `'no_winner'` literal becomes `'winner_dropped'` (regex_all) | G-NO-WINNER NOWIN-EPISODE; G-NO-WINNER-ALL NOWALL-EPISODE |
| M-INPUT-FAIL-CODE `:2833` | every `'input_failure'` literal becomes `'not_requested'` | G-INPUT-FAIL INFAIL-EPISODE |
| M-TRAINER-UNAVAIL-CODE `:2836` | every `'trainer_unavailable'` literal becomes `'not_requested'` | G-TRAINER-UNAVAIL TRUN-EPISODE |
| M-ERROR-EMITS `:2842` | the guard `if <..>model_type == 'error'<..>:` becomes `if <hit> and False:`, which restores the 33f21ea emit-anything rule | G-INPUT-FAIL **INFAIL-DEFAULT-NO-CAND** |
| M-NO-WINNER-EMITS `:2847` | the guard `if <..>status == <..>NO_WINNER<..>:` in run() becomes `if <hit> and False:`, so the no-winner skip is never taken | G-NO-WINNER NOWIN-NO-CAND |
| M-RECPATH-OPEN `:2851` (`RECPATH_FN_RX :2731`) | the whole `set_episode_record_path` body is replaced by the first fix-pass body (relative path joined to the run folder, no bound) | G-RECORD-PATH RECPATH-ESCAPE |

How M-ERROR-EMITS got to its final form:
1. Its first anchor was the emit-condition line. It found no match (`ANCHOR_MISSING`) on the code agent's build, which
   puts the error guard on its own line (`selfplay_orchestrator.py:735` there).
2. I re-aimed it at that guard. It then applied and ran, but failed at INFAIL-DEFAULT-NO-CAND, not at its credited
   INFAIL-NO-CAND. The reason: with the NN named, the build returns a `no_winner` result (`:926-931` there), and run()
   skips that result before the guard (`:708-712`). So the guard decides only the trees-only default.
3. I moved the credit to INFAIL-DEFAULT-NO-CAND, which is the one default-behaviour change of G2.
4. I added M-NO-WINNER-EMITS so that the NN-named no-candidate path has a kill of its own (credited at NOWIN-NO-CAND).

INFAIL-NO-CAND itself has no mutant of its own (UNVERIFIED that it would catch a regression in that exact path). In
the build, its path is the same no-winner skip that M-NO-WINNER-EMITS covers.

## G4 (`tests/test_ch14_diag_land_defaults.py`)

- `LOKY_PROBE_ARGV = ["lscpu", "--parse=core"]` at `:448`. `is_loky_probe(argv)` at `:451` returns true only when the
  argv has length 2 and, with argv[0] reduced to its basename, equals `LOKY_PROBE_ARGV` exactly. `child_calls()` uses
  it at `:481`, replacing the basename-only filter.
- Check `LAND.child_calls_probe_filter_exact` (`probe_filter_selfcheck`, `:456`), called at `:1102` before any Step 5
  run. It feeds 7 argvs. Two are dropped: `/usr/bin/lscpu --parse=core` and `lscpu --parse=core`. Five must be kept:
  `lscpu -e`, `/usr/bin/lscpu`, `lscpu --parse=core -a`, `lscpu --parse=cpu`, and a python call.
- Red check: with the first fix-pass filter put back in by hand (scratch run under `data/g4_selfcheck/`), the check
  prints `[FAIL] ... kept 1/7 (want 5)`. With the new filter it prints `[PASS] ... kept 5/7`.
- The docstring's taskset launcher example was already removed in the landing set (owner correction). The suite
  docstring's run line had `taskset -c 0,1,7 nice -n 10`. I removed it (`tests/test_selfplay_nn.py` "Run" section).

ch14 result (clean rerun, `--out data/ch14_land/defaults_20261128_001500`):
`[PASS] LAND.child_calls_probe_filter_exact kept 5/7 (want 5): ...` and
`87/87 gates pass; mutants killed 9/9; wall 373.5 s; child peak RSS 624.6 MB`.

## Suite on the code agent's build (scratch copy)

`READY_FIX2_CODE_SELFPLAY_NN_20261127.md` existed in `20261127-235224-s3k-fix2code`. Scratch tree
`data/scratch_fix2code/`: this worktree's top-level `*.py` and the suite's COPY_DIRS, with the code agent's two changed
files on top: `selfplay_orchestrator.py` sha256 `ab2d8a51212ab362655c17914c3298553f43b500a1622417468458730935d8eb` and
`modules/learning_telemetry.py` sha256 `430dd19cdb3e0c823f84f10b8750756caa2ca437d60f6d1873d6fcc9753cb61f`. These
match its report §3. Its other four production files are `cmp`-equal to mine. Run with `--src-root data/scratch_fix2code`.

- First full run (before the M-ERROR-EMITS re-aim):
  `RESULT gates 34 passed, 0 failed, 0 skipped of 34 (skipped: none); mutants 41 killed, 1 not killed, 0 skipped of 42; wall 452s`.
  The one not killed: `ANCHOR_MISSING (regex matched 0 times ...) M-ERROR-EMITS`.
- Targeted reruns after the re-aim (`--only`):
  - G-INPUT-FAIL: `mutants 2 killed, 0 not killed` (M-INPUT-FAIL-CODE at INFAIL-EPISODE, M-ERROR-EMITS at
    INFAIL-DEFAULT-NO-CAND).
  - G-NO-WINNER: M-NO-WINNER-STATUS at NOWIN-EPISODE and M-NO-WINNER-EMITS at NOWIN-NO-CAND both KILLED
    (`applied=True ran=True origin=True`).
- Final full run with the final suite file: `RESULT gates 34 passed, 0 failed, 0 skipped of 34 (skipped: none); mutants 43 killed, 0 not killed, 0 skipped of 43; wall 457s` (log `data/selfplay_suite_fix2code_final.log`, summary `data/selfplay_nn_v2_tests/run_20261128_003906/summary.json`, suite sha256 `0396378382e5...`, rc 0; the scratch tree was deleted afterwards)

## Names the suite expects (for the code agent and the lead)

- Run JSON = `<run folder>/episode_record.json` (or the `--episode-record` target). It has key `episodes` (list),
  `run_finished`, and the episode-entry keys `status` (`'no_winner'`) and `nn_arm` with `status`, `cause_code`, `cause`
  and `device_fallback`.
- cause_code values: `'fold_too_small'`, `'input_failure'`, `'trainer_unavailable'`.
- Telemetry entry keys: `nn_arm`, `run_storage_id`, `episode_record_path`.
- Candidate: `learned_policy_candidate.json` in the cwd (not written for no_winner or error).
- G3: `ValueError` naming the path. The flag is `--episode-record`.
- The mutants also expect the literals `'no_winner'`, `'input_failure'` and `'trainer_unavailable'` in
  `selfplay_orchestrator.py`, a one-line `if ... model_type == 'error' ...:` guard, a one-line
  `if ... status == ...NO_WINNER...:` skip in run(), and `def set_episode_record_path(self...` at 4-space indent.

## For the lead

- Trees-only default with the trainer import failing: the `mock` result (fitness 0.5) still writes a candidate. This
  is 33f21ea behaviour. The code agent reports it and left it alone (`READY_FIX2_CODE...md:79-82`). G-TRAINER-UNAVAIL
  tests only the NN-named case, and it allows a candidate as long as its nn_arm says `trainer_unavailable`. If the lead
  wants no candidate from `mock` either, TRUN-CAND needs tightening.
- On the code agent's build, `main()` exits 1 when every episode is a no-winner (its report). The G1 gates do not
  assert the exit code.

## sha256

- `tests/test_selfplay_nn.py` `0396378382e5f038acc88327cfb0ddc6d685e2c1ba0c6cecfd1768a119d88e9a`
- `tests/test_ch14_diag_land_defaults.py` `69caf4ad5d465b0b981260b48de914c904408b18f1fe9fb736b7388a3447ddea`

The production files in this worktree are the landing set, unchanged (sha256 matched MANIFEST.txt at setup). No `.py`
files are left under `data/` (`find data -name '*.py' | wc -l` gives 0).
