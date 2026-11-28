# READY: H4 gate G-EPISODE-RAISE (selfplay NN, item 3 lane 1) - 2026-11-28

Suite agent, Team Alpha. Base: main 33f21ea plus landing set v3 (`/home/michael/tfm_worktrees/_land_item3_v3`),
copied byte for byte. Checked shas: selfplay_orchestrator.py b0dc67a9, tests/test_selfplay_nn.py 1e07c6b2 (before
this edit), tests/test_ll8_attribution_cycle.py a0fd3853, train_single_trial.py 37cb744c.
Only `tests/test_selfplay_nn.py` was edited. No production code changed (selfplay_orchestrator.py is still
`b0dc67a9468eb170d4a641ed195585524ea3618c72f394c5eb865ea2916f476c` after the runs). No commit, no push, no pipeline,
no relay, no GPU (CUDA_VISIBLE_DEVICES="" on every command).

## Prior record

1. Searches run (worktree, main 33f21ea plus landing set v3):
   `/bin/grep -rlE "episode_exception|G-EPISODE-RAISE|M-H4-|_record_raised_episode"` over
   `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
   docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/selfplay_nn_v2/`: no hits.
   `/bin/grep -n "H4" docs/exchange/from_beta/X-SELFPLAY-NN_R2_BETA_REVIEW.md`: no hits.
2. Documents found that decide the subject: none in the repository. H4 is the lead's edit on top of fix3, recorded
   in the code (`selfplay_orchestrator.py:363`, `:731-778`, `:1168-1199`) and in this task's brief.
3. Items: G-EPISODE-RAISE gate, tampers `episoderaise` and `emitraise`, mutants M-H4-OFF and M-H4-DOUBLE: all `NEW`.
4. Not searched: the host, ser8 archives, the private repository, project files outside the repository. The
   Beta reviews R1/R2 and the earlier READY/ATTACK reports in this folder were not read in full (budget); the
   search above found no H4 text in them.

## What H4 does (read from live code)

- `selfplay_orchestrator.py:731` `appended = False`; `:735` set True after `results.append(result)`.
- `selfplay_orchestrator.py:777-778`: in run()'s `except Exception`, `if self._lane1_details_wanted() and not
  appended: self._record_raised_episode(results, episode_num, e)`.
- `selfplay_orchestrator.py:1168-1199` `_record_raised_episode`: builds a `_no_winner_result` with
  `cause_code=CAUSE_EPISODE_EXCEPTION` (`:363`, `'episode_exception'`), cause `episode raised: <Type>: <msg>`,
  appends it, records telemetry with `_lane1_link`, writes the episode record.

## Tampers added (child-process hook, tests/test_selfplay_nn.py)

- `episoderaise` (`tests/test_selfplay_nn.py:489-496`): `inner_episode_trainer.InnerEpisodeTrainer.train_best`
  raises `RuntimeError('train_best blocked by the test (tamper episoderaise)')`. The call at
  `selfplay_orchestrator.py:1081` is not wrapped, so the exception escapes `_run_episode` to run().
- `emitraise` (`tests/test_selfplay_nn.py:497-504`): `modules.learning_telemetry.LearningTelemetry.record_policy_emission`
  raises `RuntimeError`. It is called at the end of `_emit_candidate` (`selfplay_orchestrator.py:1439` onward), after
  the episode was appended at `:734-735`.

## Gate G-EPISODE-RAISE (`tests/test_selfplay_nn.py:2561`, registered `:2748`, documented `:136`)

Part 1, `--model-types lightgbm,neural_net`, 60 survivors, one episode, tamper `episoderaise`:
- EPRAISE-RECORD: tamper fired; one run folder with `episode_record.json` (`_record_in_run`).
- EPRAISE-EPISODE (`:2574-2576`): `episodes` holds exactly one entry, status `no_winner`, nn_arm `incomplete`,
  cause_code `episode_exception`, cause contains `RuntimeError` and `episoderaise`.
- EPRAISE-TELEMETRY (`:2577`): a telemetry entry with nn_arm incomplete/episode_exception, `run_storage_id` equal to
  the run folder name, `episode_record_path` resolving to the record; none labelled `not_requested`.
- EPRAISE-NO-CAND (`:2578`): no `learned_policy_candidate.json`.

Part 2, trees-only default (tracked `configs/selfplay_config.json`, max_episodes 1, no lane-1 option, no fold work
root), same tamper, EPRAISE-DEFAULT-SAME (`:2582-2589`): tamper fired; stdout has `Episode 1 failed`; no
`episode_record*.json` anywhere in the project folder; no candidate. Same as landing set v2. The pinned 33f21ea
tree was NOT run for this part [UNVERIFIED against 33f21ea itself; the claim rests on the unchanged `except` branch
for the default, `selfplay_orchestrator.py:773-779`].

Part 3, NN named, tamper `emitraise`, EPRAISE-ONCE (`:2591-2602`): tamper fired (so the episode reached
`_emit_candidate` after the append); the record holds exactly one episode, its status is not `no_winner` and its
nn_arm cause_code is not `episode_exception`. The candidate file is written before the raising telemetry call
(existing behaviour, not asserted here).

Clean output (gate stdout): `EPRAISE ok: train_best raised -> one episode no_winner, nn_arm
incomplete/episode_exception ('episode raised: RuntimeError: train_best blocked by the test (tamper e'), record in
20261128T141433Z_733814_d063dd, telemetry linked, no candidate; trees-only default: 'Episode 1 failed', no record,
no candidate; raise after append: one episode (None); exits 1/1/0`. Note: the NN-named run in part 1 exits 1 (no
episode completed); the part 3 successful episode carries no `status` key (None).

## Mutants (`tests/test_selfplay_nn.py:3086-3092`)

| Mutant | Edit (exact anchor, once) | Credited | Result |
|---|---|---|---|
| M-H4-OFF | `self._record_raised_episode(results, episode_num, e)  # H4` replaced by the hit marker | EPRAISE-EPISODE | KILLED, applied=True ran=True origin=True. Fail text: `record 'episodes' should hold one entry for the episode, got 0 (run_finished=True)` |
| M-H4-DOUBLE | `if self._lane1_details_wanted() and not appended:` replaced by `if (<hit> and False) or self._lane1_details_wanted():` | EPRAISE-ONCE | KILLED, applied=True ran=True origin=True. Fail text: `record holds [('epraise_late_ep001', None), ('epraise_late_ep001', 'no_winner')]` |

Applied = mutated file sha differs; ran = `MUTANT_HIT <name>` seen in the gate output; killed = failed exactly at
the credited id (`run_mutant`, `tests/test_selfplay_nn.py`).

## Runs

- Targeted: `python3 -u -B tests/test_selfplay_nn.py all --only G-EPISODE-RAISE`, log `data/h4gate_only.log`:
  `RESULT gates 1 passed, 0 failed, 0 skipped of 1 (skipped: none); mutants 2 killed, 0 not killed, 0 skipped of 2; wall 43s`
- Full selfplay suite, once: `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all`, log
  `data/h4gate_full.log`, summary `data/selfplay_nn_v2_tests/run_20261128_061519/summary.json`, exit 0:
  `RESULT gates 37 passed, 0 failed, 0 skipped of 37 (skipped: none); mutants 50 killed, 0 not killed, 0 skipped of 50; wall 560s`

No `.py` files left under `data/` (`find data -name '*.py'`: empty).

## Suite sha256

`tests/test_selfplay_nn.py` `181420cf5ba1200744e0c962ed82b484815fa333ade1e67ca03cf4f5abd00ff2`
