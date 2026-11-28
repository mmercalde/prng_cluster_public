# ATTACK 2: landing set v2, item 3 lane 1 (selfplay trains the neural net)

Date 2026-11-28. Team Alpha attack agent. I did not write this code. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261128-004943-s3m-attack2`, base main `33f21ea`. Landing set v2 was
copied in byte for byte from `/home/michael/tfm_worktrees/_land_item3_v2`. All 11 .py sha256 prefixes matched the
lead's list (inner_episode_trainer df01c84b, modules/learning_telemetry 430dd19c, selfplay_fold_worker 773cd2e8,
selfplay_orchestrator 92e0067f, tests/ch14_wave2_mutants 087cf3c1, tests/test_ch14_diag_land_defaults 69caf4ad,
tests/test_ll8_attribution_cycle 79b7d07b, tests/test_registry_ll_register 732089ab, tests/test_selfplay_nn 03963783,
train_single_trial 37cb744c, utils/nn_feature_scaler e9d92cc3). Nothing was committed, pushed or launched. No WATCHER,
no relay, no GPU (`CUDA_VISIBLE_DEVICES=""` on every python command), no rigs, no ssh. No tracked file was edited. At
the end, the sha256 of the four main files was the same as at setup.

**Null result first.** This says nothing about hit rate. All inputs are synthetic and every run was on the CPU.
I made 30 attempts: **3 BROKEN, 27 HOLDS**. None of the 3 breaks is in the default path. None writes outside the run
folder. None emits a candidate from `no_winner`, `error` or `mock`.
- **B-1 (G1/G2 gap, real):** a config-file value that fails in `TrainerConfig` or `InnerEpisodeTrainer` drops the
  episode of a run that names the NN. The record then says `run_finished: true` with `episodes: []`, and the NN status
  is lost. This is the same shape Beta R2 F1 reported. The fix2 code report listed it as UNVERIFIED. It can be reached
  by an ordinary config mistake.
- **B-2 (test gap):** no gate covers the lead's mock guard. With the guard removed, a mock candidate is written and the
  suite would stay green.
- **B-3 (test gap, low impact):** the LL-8 gate allows the why-report runner by its path, not by how it uses LL-8. An
  in-process `import attribution_cycle` put into that runner leaves the gate green.

## Prior record

1. **Searches run.** No new repository search. This is an attack report on a lead-ruled pass, and its sources are
   the ones the brief names. I read `CLAUDE.md`, `docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md` and
   `X-SELFPLAY-NN_R2_BETA_REVIEW.md` (Q1, Q4 and Q5), `docs/drafts/selfplay_nn_v2/READY_FIX2_CODE_SELFPLAY_NN_20261127.md`,
   `READY_FIX2_SUITE_SELFPLAY_NN_20261127.md` and `docs/drafts/stale_tests_v1/READY_STALE_TESTS_20261127.md`. I also ran
   `git grep -n why_report_runner -- '*.py'` to judge B-3's impact.
2. **Documents that decide this subject.** Beta R2 Q1 (F1 no-winner, input failure, path boundary) and Q4/Q5 (G4, the
   three stale tests). The lead rulings G1 to G4 and the lead's mock edit (brief). Fix2 code report section 1, the
   "Behaviour choices" paragraph ("Exceptions raised inside `train_best()` itself, and the `TrainerConfig`
   construction, still drop the episode ... UNVERIFIED whether any ordinary input reaches them").
3. **Labels.** B-1 is **ALREADY RECORDED** as an UNVERIFIED residual (fix2 code report section 1). What is NEW is the
   proof that ordinary config input reaches it. B-2 is NEW. The fix2 suite report says TRUN-CAND allows a mock candidate
   (its "For the lead" section), but it predates the lead's mock edit. B-3 is NEW. CHANGES A RULING: none.
4. **Not searched.** The host, ser8 archives, the private repository, project files outside the repository, and other
   worktrees except the landing set copy.

## Suite line (one run, as copied)

`CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all --parallel 2` (log `data/attack2/suite_all.log`):

`RESULT gates 34 passed, 0 failed, 0 skipped of 34 (skipped: none); mutants 43 killed, 0 not killed, 0 skipped of 43; wall 494s; summary /home/michael/.local/state/api-agents/worktrees/20261128-004943-s3m-attack2/data/selfplay_nn_v2_tests/run_20261128_004956/summary.json`

My reproducers ran at the same time as this suite. They wrote only under `data/attack2/`. The suite's git-status gate
skips `data/` (`tests/test_selfplay_nn.py:1279`), and the suite was green.

## Reproducers

All are in `data/attack2/`. Each ran as `.py` and was then renamed to `.py.txt`. Outputs are in the `.out` files, and
each case has its own folder with a `console.log`.
- `repro_g1g3.py.txt`: CLI cases A1 to A4, B1 to B5, C1 to C3 and D1 to D4. Output: `repro_g1g3.out`,
  `repro_g1g3_D.out`. Case folders: `cases/<case>/`.
- `repro_defaults.py.txt`: true trees-only default, 33f21ea against v2, 5 cases. Output: `repro_defaults.out`.
  Folders: `defaults/{base33,new}/<case>/`. The `git show 33f21ea` copies were deleted after use.
- `repro_recpath_inproc.py.txt`: in-process G3 probes P1 to P7. Output: `repro_recpath_inproc.out`, folders
  `inproc/`.
- `repro_registry_drift.py.txt`: A-LL-ARGV drift probes. Output: `repro_registry_drift.out`.
- LL-8 clone runs: `ll8_control.log` and `ll8_runner_inproc.log`. The clone was deleted afterwards.
- Mock-guard mutant: `mut_mock/case/console.log`. The mutated .py copy was deleted.

Note on the C cases: the C cases in `repro_g1g3` pass `--fold-work-root runs`. That puts the run off the trees-only
default (`LANE1_CONFIG_FIELDS`, `selfplay_orchestrator.py:344-347`), so they test the opted-in path. The D cases and
`repro_defaults` leave it out, and they are the true default.

## (1) G1 to G3: NN-opted-in failures and the record path

| # | Attempt | Result | Evidence |
|---|---|---|---|
| A1 | Config file names `neural_net`, `top_features_n: 0` | **BROKEN** (B-1) | `cases/A1_nn_top_features_0/`: `Episode 1 failed: top_features_n must be >= 1, got 0`. Record `run_finished true`, `episodes: []`. No nn_arm in the record or telemetry. Exit 1. The raise is `TrainerConfig` at `selfplay_orchestrator.py:1009`, which has no wrapper. `run()` catches it at `:745`, and the result is never appended. `main()` checks only device fields and `nn_options` (`:1633`) and does not pass `top_features_n` or `catboost_gpu_ram_part`. `SelfplayConfig.from_file` (`:278`) does no checks |
| A2 | Same, with `catboost_gpu_ram_part: 1.0` | **BROKEN** (B-1) | `cases/A2_nn_catboost_ram_1/`: same shape, `catboost_gpu_ram_part must be in (0, 0.95]` |
| A3 | Config file `model_types: [random_forest, neural_net]` | **BROKEN** (B-1) | `cases/A3_nn_random_forest/`: `InnerEpisodeTrainer` (`:1029`) raises `Forbidden model types`. Same shape. The CLI `--model-types` path rejects names through `parse_model_types`. The config file does not |
| A4 | Config file `model_types: [lightgbm, "neural_net "]` (trailing space) | HOLDS, with a note | `cases/A4_nn_typo_in_file/`: `"neural_net "` fails per model (`Unknown model type`). nn_arm is `not_requested`, and a lightgbm candidate is written. Strictly, `neural_net` was not named, so `not_requested` is correct. Config-file model names are not checked, though, so a misspelt NN is reported as not requested (`inner_episode_trainer.py:1175`) |
| C1 | Trainer import blocked, opted in by `--fold-work-root` only, NN not named | HOLDS | `no_winner`, nn_arm `not_requested` (correct: NN not named), no candidate, exit 1 |
| C2 | Trainer import blocked, with `--episode-record rec.json` | HOLDS | Record at `runs/<id>/rec.json`, no candidate, exit 1 |
| C3 | Empty survivors, opted in, NN not named | HOLDS | `no_winner`, no candidate |
| suite | NN-only fold too small; every family failing; input failure with NN named; trainer unavailable with NN named | HOLDS | Gates G-NO-WINNER, G-NO-WINNER-ALL, G-INPUT-FAIL, G-TRAINER-UNAVAIL green in the suite line above |
| B1 | `--episode-record ''` (opted in) | HOLDS, with a nit | `''` is falsy at `selfplay_orchestrator.py:550`, so it is ignored without a word. The default record path is used, inside the run folder |
| D3 | `--episode-record ''` on the true default | HOLDS, with a nit | No record is written, exit 0, and no warning that the empty value was dropped |
| B2 | `'ü/../../x.json'` | HOLDS | ValueError naming the path. No file written (`cases/B2_rec_unicode_dotdot/` holds only the inputs and console) |
| B3 | `'.'` (the run folder itself) | HOLDS | ValueError (`:387`). Nothing written |
| B5 | `'../../escape.json'` | HOLDS | ValueError. Nothing written |
| B4 | Absolute path outside the run folder | HOLDS (by design) | Written as given (`cases/B4_rec_abs_outside/outside.json`). The design allows an absolute destination (`:376-381`) |
| P1 | NUL byte, in-process | HOLDS | `ValueError: embedded null byte`. argv cannot carry a NUL anyway |
| P2 | `''` passed straight to `resolve_episode_record_path` | HOLDS | ValueError (resolves to the run folder itself) |
| P3 | Symlink inside the run folder, planted before the check | HOLDS | `resolve()` follows it, so it is refused as outside |
| P4 | Symlink `sub -> outside`, planted after the `__init__` check and before the first write | **HOLDS, theoretical residual** | `inproc/P4`: the file lands outside (`file_outside_written: True`). The check runs once in `__init__` (`:550`). The write (`:1310`, `:1321`) does not re-check. Planting the link needs write access inside a freshly generated, unpredictable run folder during the run. Anyone with that access can write outside anyway. Not a practical break |
| P5 | Record path is an existing directory in the run folder (`folds`) | HOLDS (boundary); robustness nit | `IsADirectoryError` at `os.replace`. In `run()`, the per-episode write raising is reported as `Episode N failed`, and the final write at `:750` is not caught. Inside the run folder only |
| P6 | Fold root `runs` is a symlink | HOLDS | Record resolves inside the real run folder |
| P7 | `../<run_id>/rec.json` (leaves and comes back) | HOLDS | Accepted, inside the run folder |
| — | Candidate from `no_winner` (any path) | HOLDS | The `no_winner` skip at `:708-713` comes before both the best-fitness update and emission. The suite kills M-NO-WINNER-EMITS |

## (2) The mock guard (`selfplay_orchestrator.py:737-740`)

| # | Attempt | Result | Evidence |
|---|---|---|---|
| D1 | True default, trainer import blocked | HOLDS | `cases/D1_mock_true_default/console.log`: `No candidate: episode 1 is a mock result (trainer unavailable)`, `Candidates emitted: 0`, exit 0 |
| — | Other writers of a candidate | HOLDS | `_emit_candidate` has one caller (`:742`). No end-of-run emit of `best_episode` (`grep best_episode`: `:564`, `:730`, `:1477-1490`, print only) |
| M | Guard turned off in a scratch copy (`elif ... == "mock" and False`), D1 rerun | **BROKEN as a test gap** (B-2) | `mut_mock/case/console.log`: `Candidate written to: learned_policy_candidate.json`, `Candidates emitted: 1`. `grep -n mock tests/test_selfplay_nn.py` finds nothing. G-TRAINER-UNAVAIL names the NN, so it takes the opted-in `no_winner` branch (`:905-911`) and never reaches the guard. TRUN-CAND (`tests/test_selfplay_nn.py:2485`) even allows a candidate. No gate and no mutant cover the trees-only default with the trainer missing |
| note | Mock result on the default path | as at 33f21ea | The mock still counts in `episodes_completed` (`:713`), sets `best_fitness` 0.5 and `best_episode` (`:728-730`), and is logged as an `inner_episode` telemetry entry with fitness 0.5. The summary prints `Best model: mock`. This matches 33f21ea except for the missing emission (see (3)) |

## (3) Defaults: only the two recorded changes

`repro_defaults.out` compares the true trees-only default, 33f21ea's orchestrator, trainer and telemetry (`git show`
copies) against v2. It compares exit code, the files written, the candidate's keys, model and fitness, the console
lines (ids, pids and times normalised) and the telemetry jsonl (volatile keys removed).

| Case | Result |
|---|---|
| winner, lightgbm | HOLDS: no difference apart from the PID line |
| winner, 3 trees | HOLDS: same |
| winner, policy conditioning on | HOLDS: same |
| error (empty survivors) | Recorded change only: 33f21ea writes a candidate `model_type error`, fitness 0.0, plus `policy_history`. v2 prints `No candidate ... (error result)`. Exit 0 on both. Telemetry differs only by the missing `policy_emission` event |
| mock (trainer import blocked) | Recorded change only: 33f21ea writes a candidate `model_type mock`, fitness 0.5. v2 does not. Exit 0 on both. Telemetry differs only by the missing `policy_emission` event |

HOLDS. I found no third default change.

## (4) The three stale-test edits and G4

| # | Attempt | Result | Evidence |
|---|---|---|---|
| L1 | LL-8 control, clone of 33f21ea with the fixed test | gate PASS | `ll8_control.log`: `[PASS] LL8.nothing_imports_attribution_cycle tracked .py naming it: []`, 3/3 |
| L2 | Clone: `import attribution_cycle as _ac_inproc` added to `scripts/diagnostics/why_report_runner.py` (an in-process import in the path-allowed file) | **BROKEN** (B-3) | `ll8_runner_inproc.log`: `[PASS] ... tracked .py naming it: []`, `3/3 gates -> PASS`. The allowance at `tests/test_ll8_attribution_cycle.py:951-952` is by path. The comment above it says the runner runs LL-8 "as a CHILD process", but the gate does not check that. Impact is low today: the runner is itself started as a child (`why_report_auto.py:19,52`), and the Step 6 import probe still runs. A tighter rule would keep the runner on the `attribution_cycle\.py` path hit and fail it on an `(import\|from)\s+.*attribution_cycle` hit |
| L3 | A second, new tracked caller | HOLDS (already proven) | Stale-tests report, negative check: `scripts/neg_extra_caller.py` fails the gate. Not re-run |
| R0 | A-LL-ARGV control (in-process, `show()` wrapped) | PASS | `repro_registry_drift.out` |
| R1 | `binding_run_id` non-null in HEAD's reinforcement.json | HOLDS | FAILED (caught) |
| R2 | The two W3 keys swapped | HOLDS | FAILED (caught) |
| R3 | `prediction.json` gains `binding_run_id` | HOLDS | FAILED (caught): `prediction.json ... differs from the owner command's output`. My first try's text anchor did not exist in that file. I fixed it and reran, and the line above is from the rerun |
| R4 | Whitespace-only change next to a W3 key | HOLDS | FAILED (caught) |
| W03 | Re-anchored wave-2 mutant | HOLDS (by reading, plus the stale-tests run) | The new anchor (`tests/ch14_wave2_mutants.py:37-43`) covers `training_health_check.py:1013-1015`, and its `return None` is the same break as before. Stale-tests report: `KILLED W03_cd07_stale_counts_toward_skip rc=1 hits=1 tag=True`. Not re-run |
| G4a | `is_loky_probe` on 8 argv variants (code pulled out with `ast`, not imported) | HOLDS | Counted: `--parse=CORE`, `--parse core`, `-p=core`, `python3 --parse=core`, a string argv, `lscpu\`. Dropped: `lscpu --parse=core` and `/opt/other/lscpu --parse=core` |
| G4b | A non-loky caller issuing the exact `lscpu --parse=core` | HOLDS, residual by design | It would be dropped. Any binary named `lscpu` in any directory is also dropped (G4a). The filter cannot tell who issued the call (`tests/test_ch14_diag_land_defaults.py:451-453`). That follows the G4 ruling ("exact argv"). Not re-run as a full ch14 suite |

## Tests that would miss a found break

- **B-1:** no gate puts a bad config-file value into a run that names the NN. G-NO-WINNER and G-INPUT-FAIL both fail
  after `TrainerConfig` is built, or before the trainer is reached. A gate for this would use `top_features_n: 0` with
  `model_types [lightgbm, neural_net]`, and require an `episodes` entry with nn_arm `incomplete` and no candidate.
  Another fix would be checking every TrainerConfig field in `main()`, so the run fails before any episode.
- **B-2:** no gate or mutant covers `selfplay_orchestrator.py:737-740`. A gate would run the trees-only default with
  the `notrainer` tamper and require no `learned_policy_candidate.json`. A mutant would be the `and False` edit used
  here.
- **B-3:** `LL8.nothing_imports_attribution_cycle` would miss an in-process import in either path-allowed file.

## Limits and UNVERIFIED

- All runs were CPU only. Card behaviour is UNVERIFIED.
- I did not re-run the full ch14 land-defaults, LL-8, wave-2 or registry suites. That is the lead's fresh-copy proof.
  L1, L2 and R0 to R4 ran only the named gate or function.
- P4 is a race I set up in-process. I did not try a real concurrent attacker.
- Hit rate is not touched or measured.

## Cleanup

`find data -name '*.py' | wc -l` gives 0. The LL-8 clone, the 33f21ea copies and the mutant copy are deleted. The
reproducers are `.py.txt`. Scratch is in `data/attack2/` and `data/selfplay_nn_v2_tests/run_20261128_004956/`.
