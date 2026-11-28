# READY: mock-result gate in the selfplay NN suite (2026-11-28, item 3 lane 1)

Team Alpha suite agent. Edited `tests/test_selfplay_nn.py` only. No commit, no push, no pipeline, no relay, no GPU.

## Prior record

- Searches: read `docs/drafts/selfplay_nn_v2/READY_FIX2_SUITE_SELFPLAY_NN_20261127.md` (suite result line, 29 gates / 36 mutants)
  and `grep -n "TRAINER-UNAVAIL|TRUN-|INFAIL-PIN-EMITS|M-ERROR-EMITS" tests/test_selfplay_nn.py` (landing set v2). The wider
  searches CLAUDE.md asks for (catalog, TB rulings, proposals, LEADS, exchange) were NOT run by this agent; the scope was set by
  the lead brief.
- Found: G-TRAINER-UNAVAIL (TRUN-RECORD, TRUN-EPISODE, TRUN-CAND) and the M-ERROR-EMITS / INFAIL-PIN-EMITS pattern already in the suite.
- Items: TRUN-DEFAULT-NO-CAND `NEW`; TRUN-PIN-EMITS-MOCK `NEW` (recorded fact); M-MOCK-EMITS `NEW`; TRUN-CAND tightened
  (`CHANGES` the old "a candidate, if written, is not 'not_requested'" check; lead instruction 2026-11-28).
- Not searched: the host, ser8 archives, the private repository, project files outside the repository.

## Setup

Worktree at main `33f21ea`, landing set v2 copied byte for byte from `/home/michael/tfm_worktrees/_land_item3_v2`. All eleven
`.py` sha256 prefixes matched the lead's list (inner_episode_trainer df01c84b, modules/learning_telemetry 430dd19c,
selfplay_fold_worker 773cd2e8, selfplay_orchestrator 92e0067f, tests/ch14_wave2_mutants 087cf3c1,
tests/test_ch14_diag_land_defaults 69caf4ad, tests/test_ll8_attribution_cycle 79b7d07b, tests/test_registry_ll_register
732089ab, tests/test_selfplay_nn 03963783, train_single_trial 37cb744c, utils/nn_feature_scaler e9d92cc3).
Code under test unchanged: `selfplay_orchestrator.py` sha256 `92e0067f59d85906657b02e21e761156262ecbae891a6a9244994685b92f837e`.

## What changed (tests/test_selfplay_nn.py)

1. **TRUN-CAND tightened** (`tests/test_selfplay_nn.py:2484`): with neural_net named and the trainer blocked, no candidate file
   may be written at all (`_no_candidate`).
2. **Trees-only default check** (`tests/test_selfplay_nn.py:2485-2511`), tamper `notrainer`, tracked
   `configs/selfplay_config.json` read live (one episode), no `--model-types`, no fold work root (so no lane-1 option):
   - pinned 33f21ea run: tamper fired, candidate written, `model_type == 'mock'`. Recorded as a fact under
     **TRUN-PIN-EMITS-MOCK** (`:2496`), like INFAIL-PIN-EMITS.
   - code-under-test run: tamper fired, `using mock` in stdout (mock path taken, `selfplay_orchestrator.py:913-922`), and
     **no candidate** (`_no_candidate`, credited **TRUN-DEFAULT-NO-CAND**, `:2504-2508`).
3. **Mutant M-MOCK-EMITS** (`tests/test_selfplay_nn.py:2869-2874`): regex
   `^(?P<i>[ \t]*)elif [^\n]*\bmodel_type == (['"])mock\2[^\n]*:[ \t]*$` (matches exactly once, at
   `selfplay_orchestrator.py:737`) becomes `elif <hit> and False:`; credited (G-TRAINER-UNAVAIL, TRUN-DEFAULT-NO-CAND).
4. Docstring gate list updated (`tests/test_selfplay_nn.py:113-118`).

## Evidence (one run, no repeat)

Command: `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all` (log `data/mockgate_logs/suite_run1.log`).

Exact result line:

`RESULT gates 34 passed, 0 failed, 0 skipped of 34 (skipped: none); mutants 44 killed, 0 not killed, 0 skipped of 44; wall 506s; summary /home/michael/.local/state/api-agents/worktrees/20261128-004944-s3n-mockgate/data/selfplay_nn_v2_tests/run_20261128_005045/summary.json`

Gate G-TRAINER-UNAVAIL (`.../gates/G-TRAINER-UNAVAIL/gate.stdout`):
- `TRUN pinned 33f21ea trees-only default, trainer blocked -> candidate model_type='mock' fitness=0.5 under min_fitness_threshold=-1.0`
- `TRUN ok: nn_arm incomplete/trainer_unavailable ('inner_episode_trainer could not be imported'), record in ..., no candidate with the NN named; trees-only default: mock result, no candidate (pinned wrote a 'mock' one); exits 1/0/0`

Mutant row:
`KILLED M-MOCK-EMITS G-TRAINER-UNAVAIL credited TRUN-DEFAULT-NO-CAND failed_at=TRUN-DEFAULT-NO-CAND applied=True ran=True origin=True 2.7s`
(applied = file sha changed; ran = MUTANT_HIT marker seen; failed at the credited id: `GATE_FAIL G-TRAINER-UNAVAIL TRUN-DEFAULT-NO-CAND ... a candidate was written ...`).
M-ERROR-EMITS still KILLED at INFAIL-DEFAULT-NO-CAND in the same run.

Notes: the NN-named run exits 1 (the first of `exits 1/0/0`); this is the existing no-winner exit and is unchanged by this pass
[UNVERIFIED that it equals the pre-edit exit; the old gate did not check it]. No `.py` left under `data/` (`find data -name '*.py'` = 0).

## Suite hash

`tests/test_selfplay_nn.py` sha256 `ec406f6aadd7a90909f89724e97c1e8c00850278f99328d3d7e7157fd9f55059`
