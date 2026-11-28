# ATTACK3: selfplay trains the NN, H4 fault class (2026-11-28, item 3 lane 1)

Attack agent, Team Alpha. I did not write this code and changed no tracked file. Target: one kind of fault. When the
NN is opted in, can an episode be lost, can its NN status be missing or wrong, can a candidate come from a failed,
error, mock or no_winner episode, or can a file be written outside the run folder?

Tree: main `33f21ea` plus landing set v3 (`/home/michael/tfm_worktrees/_land_item3_v3`), copied byte for byte. Hashes
checked: `selfplay_orchestrator.py` b0dc67a9..., `tests/test_selfplay_nn.py` 1e07c6b2...,
`tests/test_ll8_attribution_cycle.py` a0fd3853..., `train_single_trial.py` 37cb744c....

## Prior record

1. **Searches run.**
   `/bin/grep -rl -i -E "episode_exception|_record_raised_episode|KeyboardInterrupt.*selfplay|selfplay.*telemetry.*fail"`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
   docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/selfplay_nn_v2/`.
   Also `grep -n -i "H4|raise|exception"` over the fix3 code report and ATTACK2, and
   `grep -n "episode_exception|KeyboardInterrupt|SystemExit|_update_snapshot|record_inner_episode|H4|_record_raised"`
   over `tests/test_selfplay_nn.py`. I read Beta R1 and R2 (`docs/exchange/from_beta/X-SELFPLAY-NN_R{1,2}_BETA_REVIEW.md`).
2. **Documents that decide or record this subject.**
   - ATTACK2 B-1 (`docs/drafts/selfplay_nn_v2/ATTACK2_SELFPLAY_NN_20261128.md:73-75`). A config failure dropped the
     opted-in episode (`episodes: []`). Fix3 H1 closed that path.
   - Fix2 code report, "Behaviour choices". Exceptions inside `train_best()` and inside the `TrainerConfig` build still
     drop the episode, marked UNVERIFIED there (quoted in ATTACK2 `:34`). H4 is the lead's answer to that.
   - Beta R2 F1 (`X-SELFPLAY-NN_R2_BETA_REVIEW.md:42-43`). Keep the evidence of a failed episode, and never emit a
     no-winner episode as a candidate.
   - Mock gate (`READY_MOCKGATE_SELFPLAY_NN_20261128.md:13,27-34`). No mock candidate on any path.
   - The `docs/CHAPTER_14_AUDIT.md` hits are keyword noise (the word selfplay, rows 19 and 8.x). They do not touch this
     subject.
3. **Labels.**
   - H4 catching `Exception` in an opted-in episode: ALREADY RECORDED (lead instruction H4; fix2 residual).
   - B3-1 (telemetry failure skips the record write): NEW.
   - B3-2 (telemetry holds two entries for one episode that disagree): NEW.
   - B3-3 (`KeyboardInterrupt` or `SystemExit` loses the episode in flight): NEW against H4's words "ANY exception".
     Whether H4 should catch these is the lead's call.
   - B3-4 (candidate on disk but `is_candidate` false): NEW. It is outside the fault class, because the episode is a
     winner.
   - N-1 (no gate in the suite tests H4): NEW.
   - CHANGES A RULING: none.
4. **Not searched.** The host, ser8 archives, the private repository, project files outside the repository, and other
   worktrees except the landing set.

## Summary (null results first)

- **Holds, out of 31 reproducer cases (27 harness, 4 CLI): 24.** The other 7 show a break: B3-1 in 2 cases, B3-2 in
  1, B3-3 in 2, B3-4 in 1, and R-1 in 1, by tamper. The full list is below. No candidate was written from an error, mock,
  no_winner or `episode_exception` episode in any case. No file was written in the worktree outside the case folders.
  Two checks found nothing: the harness check (`OUTSIDE_WRITES: []`, `data/attack3/harness_run1.log`) and the CLI
  check (`OUTSIDE_WRITES: []`, `data/attack3/cli_run1.log`). The trees-only default was unchanged apart from the two
  recorded changes and H2, and H2 refused all 6 bad names.
- **Broken in the fault class: 3** (B3-1, B3-2, B3-3). **Outside the fault class: 1** (B3-4). **Unguarded but reached
  only by tampering: 1** (R-1).
- **Suite:** see the last section. **No suite gate exercises H4** (N-1), so none of these breaks, and no removal of
  H4, would turn the suite red.

## Method

- `data/attack3/attack3_harness.py.txt` (sha256 `d12cbf95ec7480d218be68510afc1b8fbd0e66f42307dfe34e3556ab47045d85`)
  runs the real `SelfplayOrchestrator.run()`, `_run_episode`, `_run_inner_episode`, `_record_raised_episode`,
  `_write_episode_record`, `_emit_candidate` and `LearningTelemetry`. Only `InnerEpisodeTrainer` is replaced by a fake
  that returns real `TrainingResult` and `ProxyMetrics` objects or raises. Faults are injected at single methods. Each
  case runs in its own folder `data/attack3/cases/<name>/`, with that folder as the cwd and every path pointing inside
  it. Output: `data/attack3/harness_run1.log` (sha256 `c00073c0...`).
- `data/attack3/attack3_cli.py.txt` (sha256 `00a65e6b...`) runs the real `main()` as a subprocess with the real trainer
  on CPU. Output: `data/attack3/cli_run1.log` (sha256 `24bcd7e7...`).
- To run either one: rename it to `.py`, then
  `CUDA_VISIBLE_DEVICES="" python3 -u -B data/attack3/<file>.py`. Both ran once, and their output was steady.
- Record tuples in the evidence below read
  `(episode, model_type, status, cause_code, nn_arm.status[, nn cause_code], is_candidate)`.

## Breaks

**B3-1 · BROKEN. A telemetry failure in `_record_raised_episode` skips that episode's record write.**
- **Where.** `selfplay_orchestrator.py:1179-1197`. The telemetry call (`:1181`) and `_write_episode_record` (`:1195`)
  sit in the same `try`. When telemetry raises, the record write never runs, and the `except` at `:1196` only prints.
- **Evidence.** Case `telemetry_always_raises` (2 episodes). The only record write made was the final one,
  `record_writes=[(2, True)]`. No write after an episode happened.
- **Effect.** Case `telemetry_always_raises_then_interrupt`: telemetry is down, episode 1 is caught by H4, then
  Ctrl-C in episode 2. Result: `record_finished=None record_eps=None`. **No episode record exists on disk.** Episode 1
  is lost, and so is its incomplete NN status.
- **Reachability.** Real: `telemetry_dir` unwritable, or the disk full. The design's "an incomplete NN arm always
  leaves a record on disk" (`:1383-1384`) fails here.
- **Fix to consider (lead's call).** Write the record first, or give telemetry and the record each their own `try`.

**B3-2 · BROKEN. Telemetry can hold a winner entry and an `episode_exception` entry for the same episode.**
- **Where.** `modules/learning_telemetry.py:389-392` appends the log line, then calls `_update_snapshot()`. If the
  snapshot raises, `_run_episode` (`:825`) has already logged the success entry (`nn_arm complete`, fitness 0.65).
  H4 then logs a second, `no_winner`, entry (`:1181`).
- **Evidence.** Case `telemetry_raises_after_log`. Telemetry `[{neural_net, status None, fitness 0.65, nn complete},
  {error, no_winner, nn incomplete}]`. Record: one episode, `no_winner/episode_exception/incomplete`.
- **Effect.**
  - Telemetry claims a completed NN with fitness 0.65 for an episode that the record and the result list call failed.
  - That fitness is also in the health buffers (`:374-386`) before the snapshot raised.
  - No candidate was written, so the candidate rule holds.
- **Reachability.** Real: the snapshot file write fails. This is narrower than B3-1.

**B3-3 · BROKEN against H4's wording ("ANY exception"). `KeyboardInterrupt` and `SystemExit` leave the episode in
flight unrecorded.**
- **Where.** `selfplay_orchestrator.py:773` catches `Exception` only. `BaseException` subclasses go out of `run()`, so
  neither `_record_raised_episode` nor the final write at `:781` runs. On the NN fold path,
  `inner_episode_trainer.py:995-1003` re-raises `BaseException` after deleting the fold data, and `train()` catches
  `Exception` only (`:1443`). A Ctrl-C during an NN fold therefore reaches `run()` and goes out of it.
- **Evidence.**
  - Case `keyboard_interrupt_ep2`: episode 1 is in the record (`run_finished False`). Episode 2 is in neither the
    record nor telemetry. The candidate from episode 1 stays (correct).
  - Case `system_exit_ep1`: no record file at all, no telemetry, so the run left nothing to read.
- **What holds.** No in-process `sys.exit` exists on the episode path. `grep sys.exit` finds only `main()`
  (`:1685,1746,1747`), so the SystemExit case needs a tamper. Ctrl-C is real.
- **Lead's call.** Catching Ctrl-C may be unwanted. A middle course: on `BaseException`, record the episode as
  `episode_exception`, write the record with `run_finished False`, then re-raise.

**B3-4 · Outside the fault class (the episode is a winner). The candidate file exists, but the record says
`is_candidate: false`.**
- **Where.** `_emit_candidate` replaces the candidate file (`:1515`), and may write `policy_history` (`:1522`). Then
  `record_policy_emission` (`:1530`) raises before `result.is_candidate = True` (`:1539`). H4 does not record the
  episode twice, because `appended` is true.
- **Evidence.** Case `emit_raises_after_replace`. `candidate=('ep001','neural_net','complete')`, but the record shows
  `is_candidate False`.
- **Effect.** The candidate on disk and the record disagree. Chapter 13 reads the file.

## Full list of raise, swallow and return points (NN opted in unless noted)

| # | Point | file:line | Kind | Verdict | Evidence |
|---|---|---|---|---|---|
| 1 | `dry_run` returns before any episode | `selfplay_orchestrator.py:715-717` | return | HOLDS | no writes, no record (by design, `:1385`) |
| 2 | `_load_active_policy` before the loop, outside every `try` | `:720-721`, `:674-700` | raise goes out of run() | HOLDS (pre-existing) | no episode has started; nothing to lose. Not reproduced |
| 3 | `_run_episode` raises before append | `:733-734` to `:773-778` | H4 catch | HOLDS | `first_raises_only`, `two_eps_second_raises`, `three_eps_middle_raises`: each raised episode is `error/no_winner/episode_exception/incomplete`, once, in the record and telemetry, never a candidate; the next episodes run |
| 4 | Lane-1 option off default, NN not named, raises | `:777`, `_no_winner_result` `:1209-1211` | H4 | HOLDS | `lane1_opt_no_nn_raises`: `nn_arm not_requested`, `episode_exception` (right: no NN was asked for) |
| 5 | `_write_episode_record` after append raises | `:736` | caught `:773`, `appended` blocks a second entry | HOLDS | `record_write_raises_once`: episode 1 once in the final record; no candidate from it (the emit is skipped, a safe failure); episode 2 emitted |
| 6 | Final `_write_episode_record` raises | `:781` | goes out of run() | HOLDS for candidates; record is lost (no disk) | `record_write_always_raises`: OSError goes out of run(); no candidate from either episode; telemetry has both |
| 7 | `no_winner` result | `:737-741` | continue | HOLDS | `nn_only_fails`, CLI `nn_only_fold_too_small`: `no_winner/fold_too_small/incomplete`, no candidate, exit 1 |
| 8 | `_check_episode_training_trend` raises | `:754` | caught `:773` | HOLDS | `trend_check_raises`: recorded once, candidate skipped |
| 9 | `model_type` error / mock guard | `:762-768` | no emit | HOLDS | `trees_default_error_result`, `trees_default_mock`, CLI `nn_named_missing_survivors` |
| 10 | `_emit_candidate` raises after the file is replaced | `:1515` to `:1530` | caught `:773` | B3-4 | `emit_raises_after_replace` |
| 11 | `BaseException` (KeyboardInterrupt, SystemExit) | `:773` (Exception only) | goes out of run() | **BROKEN B3-3** | `keyboard_interrupt_ep2`, `system_exit_ep1` |
| 12 | `_record_raised_episode`: `_no_winner_result` outside its `try` | `:1173-1178` | goes out of run() | HOLDS by reach (R-1) | `record_raised_itself_raises` (tamper): TypeError goes out, no record. It only builds objects; no ordinary input found that makes it raise |
| 13 | `_record_raised_episode`: telemetry and record in one `try` | `:1179-1197` | swallowed | **BROKEN B3-1** | `telemetry_always_raises`, `..._then_interrupt` |
| 14 | `_run_outer_episode` called | `:807-809` | raise goes to H4 | HOLDS | `outer_episode_raises`: `episode_exception` |
| 15 | `_run_outer_episode` swallows timeout and errors, returns the default survivors path | `:906-911`, fallback `:904` | swallow and return | HOLDS (pre-existing) | `outer_episode_bad_path` (real subprocess, bad SURVIVORS_PATH): `input_failure/incomplete`, no candidate |
| 16 | Telemetry in `_run_episode` raises before logging | `:825` | goes to H4 | HOLDS (note N-2) | `telemetry_raises_once_before_log`, `nn_status_complete_after_raise` |
| 17 | Telemetry in `_run_episode` raises after logging | `:825`, `learning_telemetry.py:389-392` | goes to H4 | **BROKEN B3-2** | `telemetry_raises_after_log` |
| 18 | Trainer unavailable, opted in | `:936-943` | return no_winner | HOLDS (suite TRUN gates, `READY_MOCKGATE:27-34`) | not re-run here |
| 19 | Trainer unavailable, default | `:944-954` | return mock | HOLDS | `trees_default_mock`: no candidate |
| 20 | `_load_survivors_raw` raises | `:957-975` | swallow, return | HOLDS | CLI `nn_named_missing_survivors`: `input_failure` x2, exit 1 |
| 21 | `condition_episode` raises | `:1008-1015` | swallowed, training continues unconditioned | HOLDS (pre-existing, logged in `conditioning_log`) | read only |
| 22 | `_survivors_to_xy` raises, opted in | `:1021-1033` | return no_winner | HOLDS (suite G-INPUT-FAIL) | read only |
| 23 | `TrainerConfig` / `InnerEpisodeTrainer` raises | `:1062-1074` | return no_winner, default re-raises `:1064` | HOLDS (suite G-CONFIG-FAIL) | read only |
| 24 | `train_best` raises | `:1081` | goes to H4 | HOLDS | `two_eps_second_raises` (fake raises inside `train_best`) |
| 25 | Log loop formats metrics | `:1085-1090` | goes to H4 | HOLDS | `raise_after_inner_in_print_loop` (val_r2 None): `episode_exception` |
| 26 | `nn_arm_status`, `inner_run_record`, `_xy_record` | `:1094`, `:1106-1118` | goes to H4 | HOLDS by the same path as #25 | read only |
| 27 | No winner, default re-raises; opted in returns no_winner | `:1100-1102`, `:1121-1135` | raise / return | HOLDS | `nn_only_fails` |
| 28 | NN failed, tree wins | `:1095-1097`, `:1141` | candidate with `nn_arm incomplete` | HOLDS (by design, Beta R2 F1 `:42`) | `nn_fails_tree_wins`: candidate lightgbm, nn incomplete |
| 29 | Trainer `train()` catches `Exception` per model; NN failure kept | `inner_episode_trainer.py:1443-1467` | swallow into failed result | HOLDS | `nn_only_fails`, CLI fold_too_small |
| 30 | Fold subprocess: `BaseException` re-raised after deleting fold data; timeout becomes RuntimeError | `inner_episode_trainer.py:995-1003`, `:1049-1051`, `:1055-1063` | raise | HOLDS for Exception (becomes an NN failure); BaseException goes on to B3-3 | read only |
| 31 | Diagnostics aggregation swallowed | `inner_episode_trainer.py:1422-1423`, `:641-642` | swallow | HOLDS (observe-only) | read only |
| 32 | `main()`: bad config name, exit 1 before any write | `selfplay_orchestrator.py:1680-1685` | sys.exit | HOLDS | CLI `bad_config_name`: exit 1, `new_files=[]` |
| 33 | `main()`: `TrainerConfig` check of the device flags | `:1715-1717` | raise before the orchestrator | HOLDS (pre-existing) | read only |
| 34 | `main()` exit code | `:1745-1747` | exit 1 when every episode is no_winner | HOLDS | CLI: 1, 1, 1, 0 |
| 35 | `resolve_episode_record_path` refuses `..` | `:400-414` | raise before any write | HOLDS | `episode_record_outside`: `../x.json` refused, `a/../../x.json` refused, `sub/ok.json` accepted |
| 36 | H2 `check_config_model_types` | `:366-381`, `:265-267`, `:617` | raise | HOLDS | `h2_config_names`: 6 of 6 bad names refused |

**Files outside the run folder.** These paths are set by config and lie outside the run folder by design: the
candidate, `policy_history/`, telemetry, and an absolute `--episode-record` (design `:308`, `resolve_episode_record_path`
docstring). None of them was written from a failed episode in any case. The CLI `new_files` lists show the opted-in run
writes only `data/selfplay_runs/<id>/episode_record.json` and telemetry. The default run writes the candidate,
`policy_history` and telemetry, and no run folder (`trees_default_ok`: `run_dir_exists=False`).

## Trees-only default

- **Raise.** `trees_default_raises`: the episode is dropped from results, no record, the next episode emits. Same as
  33f21ea: in the pinned `run()` (`git show 33f21ea:selfplay_orchestrator.py`, lines 532-536) the catch only prints and
  continues.
- **Error and mock results.** No candidate. These are the two recorded changes (`:762-768`; mock gate report).
- **Normal episode.** A candidate is written, no record, no run folder. The telemetry entry keys are unchanged:
  `InnerEpisodeRecord.to_dict` drops None (`modules/learning_telemetry.py:162-163`). The log line in
  `cases/trees_default_ok/telem/learning_health.jsonl` carries no `nn_arm`, `status`, `run_storage_id` or
  `episode_record_path`.
- **H2.** Tracked `configs/selfplay_config.json` (`["lightgbm","xgboost","catboost"]`) passes. The suite's G-H2 gate
  also checks every tracked config [per the docstring at `tests/test_selfplay_nn.py:134`; not run separately here].

## Notes

- **N-1 · Suite gap.** No gate in `tests/test_selfplay_nn.py` names `episode_exception`, `_record_raised_episode`,
  `KeyboardInterrupt`, `SystemExit` or a telemetry failure (grep, no hits). H4 itself is not tested. Deleting the H4
  lines (`:731`, `:735`, `:776-777`) would very likely leave the suite green [UNVERIFIED: no mutant run]. Every break
  above (B3-1, B3-2, B3-3, B3-4) would also be missed.
  - Gates worth adding: one H4 gate (episode 2 of 2 raises, NN named; check the record, telemetry, `nn_arm` and
    candidate), one telemetry-down gate (checks the record exists after each episode), and one Ctrl-C gate (once the
    lead rules on B3-3).
- **N-2 · H4 throws away a completed NN's evidence.** When an episode raises after the trainer returned (cases #16 and
  #25), the record says `nn_arm incomplete / episode_exception`. That matches the H4 spec. But the per-model results,
  `inner_run_record` and `xy_record` of a NN that did finish are lost, because `_record_raised_episode` builds a bare
  result (`:1173-1177`). The status is not wrong, since the episode did fail. The evidence is gone.
- **R-1.** `_no_winner_result` inside `_record_raised_episode` (`:1173`) is outside the inner `try`, so a raise there
  goes out of `run()`. Only a tamper reached it.
- **Leftover .py files.** The `.py` files under `data/selfplay_nn_v2_tests/run_*/pinned_root/` are the suite's own
  pinned 33f21ea copy, not mine. My reproducers are `.py.txt`.

## Suite

`CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all --parallel 2`, run once. Log:
`data/attack3/suite_run1.log`.

`RESULT gates 36 passed, 0 failed, 0 skipped of 36 (skipped: none); mutants 48 killed, 0 not killed, 0 skipped of 48; wall 518s`

- Log sha256: `cfca2c61162adecbaa849d8deaec41f23a2e55d8e5b17871ed3d1874bbd8748a`.
- Summary: `data/selfplay_nn_v2_tests/run_20261128_061356/summary.json`.
- The run overlapped my harness for its first minutes. The harness writes only under `data/attack3/` and fakes the
  trainer, so it took no fold or suite paths.
- No gate or mutant in the log names H4 or `episode_exception` (`grep -c` gives 0). This backs N-1: the suite passes,
  but it does not cover H4.
