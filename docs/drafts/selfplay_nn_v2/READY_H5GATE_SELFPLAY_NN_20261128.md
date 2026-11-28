# READY: H5 gates G-TELEMETRY-DOWN, G-INTERRUPT, G-EMIT-FLAG (selfplay NN, item 3 lane 1) - 2026-11-28

Suite agent, Team Alpha. Base: main 33f21ea plus landing set v4 (`/home/michael/tfm_worktrees/_land_item3_v4`), copied
byte for byte. Checked shas before any edit: selfplay_orchestrator.py 40f18dd5, modules/learning_telemetry.py a147cc9b,
tests/test_selfplay_nn.py 181420cf, tests/test_ll8_attribution_cycle.py a0fd3853, train_single_trial.py 37cb744c.
Only `tests/test_selfplay_nn.py` was edited. It also carries one anchor fix to the existing mutant M-H4-DOUBLE (see Runs). No production code changed. No commit, no push, no pipeline, no WATCHER,
no relay, no GPU (CUDA_VISIBLE_DEVICES="" on every python command).

## Prior record

1. Searches run (worktree, main 33f21ea plus landing set v4):
   `/bin/grep -rlE "G-TELEMETRY-DOWN|G-INTERRUPT|G-EMIT-FLAG|M-H5-"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
   docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/
   docs/drafts/selfplay_nn_v2/`: no hits.
   `grep -n "B3-1|B3-3|B3-4" docs/drafts/selfplay_nn_v2/ATTACK3_SELFPLAY_NN_20261128.md`: the findings these gates cover.
2. Documents that record the subject: `docs/drafts/selfplay_nn_v2/ATTACK3_SELFPLAY_NN_20261128.md:32-36` (B3-1, B3-3,
   B3-4 labelled NEW), `:73` (B3-1 text). The H5 edit is in the code: `selfplay_orchestrator.py:780-785` (BaseException
   clause), `:1174-1211` (`_record_raised_episode`, record first then telemetry, each in its own try), `:1531-1532`
   (early `is_candidate`), `modules/learning_telemetry.py:393-397` (B3-2 snapshot).
3. Items: gates G-TELEMETRY-DOWN, G-INTERRUPT, G-EMIT-FLAG; tampers `teledown`, `interrupt2`; mutants
   M-H5-RECORD-AFTER-TELE, M-H5-NO-BASEEXC, M-H5-NO-EARLY-FLAG: all `NEW`. Tamper `emitraise` is `ALREADY RECORDED`
   (`READY_H4GATE_SELFPLAY_NN_20261128.md`, reused here).
4. Not searched: the host, ser8 archives, the private repository, project files outside the repository. The Beta
   reviews R1/R2 and the READY_FIX*/READY_MOCKGATE reports were not read in full (budget); the attack3 harness and its
   v4 rerun log were not opened. B3-2 and R-1 have no gate from this task (not asked).

## Tampers added (child-process hook, `tests/test_selfplay_nn.py`)

- `teledown` (`:519-545`): `LearningTelemetry.record_inner_episode` and `record_policy_emission` raise `OSError`
  (`TAMPER_HIT teledown-tele`); `InnerEpisodeTrainer.train_best` raises `RuntimeError` on call 1
  (`teledown-train`); on call 2 (episode 2) it runs the atexit hooks (origin log) and ends the process with
  `os._exit(3)` (`teledown-exit`, `:542`). So run()'s end-of-run record write never runs, and the record on disk is the
  one left after episode 1.
- `interrupt2` (`:546-560`): `train_best` call 1 runs the real method (`interrupt2-pass`); call 2 raises
  `KeyboardInterrupt` (`interrupt2-raise`).
- `emitraise` (`:511-518`, from H4): `record_policy_emission` raises after the candidate file is written
  (`selfplay_orchestrator.py:1529-1532` writes the file and sets the flag; the call is at `:1546`).

## Gates (documented `tests/test_selfplay_nn.py:143-157`, registered `:2903-2904`)

All three run `--model-types lightgbm,neural_net`, 60 survivors, NOWIN_CFG (min_fitness_threshold -1).

G-TELEMETRY-DOWN (`:2664`), max_episodes 2, tamper `teledown`:
- TELEDOWN-TAMPER (`:2675-2678`): all three tamper points fired; exit 3.
- TELEDOWN-RECORD (`:2679`): one run folder holding `episode_record.json`.
- TELEDOWN-EPISODE (`:2680-2686`): one episode, `_ep001`, status no_winner, nn_arm incomplete/episode_exception,
  cause names RuntimeError and teledown; run_finished false.
- TELEDOWN-NO-CAND (`:2687-2688`): episode not is_candidate; no candidate file.

G-INTERRUPT (`:2694`), max_episodes 2, tamper `interrupt2`:
- INTERRUPT-EXIT (`:2704-2707`): both tamper points fired; exit non-zero; `KeyboardInterrupt` in stderr.
- INTERRUPT-EPISODES (`:2708-2720`): the record holds two episodes, `_ep001` and `_ep002`; episode 2 is no_winner,
  nn_arm incomplete/episode_exception, cause names KeyboardInterrupt.
- INTERRUPT-UNFINISHED (`:2721`): run_finished false.
- INTERRUPT-CAND (`:2723-2729`): episode 2 not is_candidate; if episode 1 is_candidate, the candidate file exists and
  names `_ep001`, not `_ep002`; otherwise no candidate file.

G-EMIT-FLAG (`:2738`), max_episodes 1, tamper `emitraise`:
- EMITFLAG-FIRED (`:2746-2749`): tamper fired; candidate file on disk.
- EMITFLAG-RECORD (`:2750-2754`): one run folder with the record; one episode; it carries an `is_candidate` key.
- EMITFLAG-FLAG (`:2755`): `is_candidate` is True.

Clean output lines (targeted run `data/selfplay_nn_v2_tests/run_20261128_070216`):
- `TELEDOWN ok: telemetry down, train_best raised -> record after episode 1 in 20261128T150038Z_..: one episode
  no_winner, nn_arm incomplete/episode_exception ('episode raised: RuntimeError: train_best blocked by the test (tamper
  t'), run_finished False; no candidate; exit 3`
- `INTERRUPT ok: KeyboardInterrupt in episode 2 -> exit -2; record in ... holds [('interrupt_nn_ep001', None),
  ('interrupt_nn_ep002', 'no_winner')], episode 2 nn_arm incomplete/episode_exception, run_finished False; episode 1
  is_candidate True, candidate file present`
- `EMITFLAG ok: emission telemetry raised after the candidate file -> record in ... marks emitflag_nn_ep001
  is_candidate True; exit 0`

(The lines quoted are from the first targeted run `run_20261128_070033`; the second targeted run passed the same
gates.) Episode 1 won in G-INTERRUPT, so the candidate branch that ran is "file present, names ep001". The "no
candidate" branch did not run.

## Mutants (`tests/test_selfplay_nn.py:3254-3275`, inside MUTANTS)

| Mutant | Edit | Credited | Result |
|---|---|---|---|
| M-H5-RECORD-AFTER-TELE | one regex edit in `_record_raised_episode`: the record try block replaced by the hit marker, and `self._write_episode_record(results, complete=False)` placed inside the telemetry try after `record_inner_episode` (the pre-H5 order: a telemetry failure skips the record) | G-TELEMETRY-DOWN / TELEDOWN-RECORD | KILLED, applied=True ran=True origin=True. Fail text: `expected one run folder under .../teledown_nn/runs: []; exit 3` (no record, so no run folder) |
| M-H5-NO-BASEEXC | the BaseException clause body `if ... not appended: self._record_raised_episode(...)` replaced by the hit marker; `raise` kept | G-INTERRUPT / INTERRUPT-EPISODES | KILLED, applied=True ran=True origin=False. Fail text: `record should hold episodes 1 and 2, holds [('interrupt_nn_ep001', None)] (run_finished=False)` |
| M-H5-NO-EARLY-FLAG | `# H5 (B3-4) ...` comment and `result.is_candidate = True` (`selfplay_orchestrator.py:1531-1532`) replaced by the hit marker | G-EMIT-FLAG / EMITFLAG-FLAG | KILLED, applied=True ran=True origin=True. Fail text: `candidate file on disk but the record marks is_candidate False (run_finished=True)` |

Applied = mutated file sha differs; ran = `MUTANT_HIT <name>` seen in the gate output; killed = failed exactly at the
credited id (`run_mutant`). origin is not part of the kill test.

origin=False on M-H5-NO-BASEEXC: the origin log of the orchestrator process carries its argv (the mutant root path)
but no sha line for the orchestrator module. The clean G-INTERRUPT run shows the same gap, so it comes from the
KeyboardInterrupt exit, not from the mutant. Cause [UNVERIFIED]: CPython removes `__main__.__file__` after the script
ends, before the atexit dump. The mutated path still ran: `MUTANT_HIT M-H5-NO-BASEEXC` was seen. A first version of
M-H5-RECORD-AFTER-TELE used two exact edits and showed origin=False because the first edit's sha is a midway state
that never exists on disk. It was replaced by the one regex edit above.

## Runs

- Targeted: `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all --only
  G-TELEMETRY-DOWN,G-INTERRUPT,G-EMIT-FLAG`, log `data/h5gate_only.log`:
  `RESULT gates 3 passed, 0 failed, 0 skipped of 3 (skipped: none); mutants 3 killed, 0 not killed, 0 skipped of 3; wall 47s`
- Full selfplay suite, once (before the M-H4-DOUBLE anchor fix, suite sha `b186cf09...`):
  `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all`, log `data/h5gate_full.log`, summary
  `data/selfplay_nn_v2_tests/run_20261128_070308/summary.json`, exit 1:
  `RESULT gates 40 passed, 0 failed, 0 skipped of 40 (skipped: none); mutants 52 killed, 1 not killed, 0 skipped of 53; wall 544s`
  The new gates and mutants were green there (M-H5-RECORD-AFTER-TELE, M-H5-NO-EARLY-FLAG killed with origin=True,
  M-H5-NO-BASEEXC killed with origin=False). **The one not killed: M-H4-DOUBLE, `ANCHOR_MISSING (anchor occurs 2 times
  in selfplay_orchestrator.py)`** (`data/h5gate_full.log:91`). This was already broken before this task: H5 added a second
  `if self._lane1_details_wanted() and not appended:` line (the BaseException clause, `selfplay_orchestrator.py:783`),
  so the suite as shipped (181420cf) cannot apply this mutant to v4 either. [UNVERIFIED by a run of 181420cf. The claim
  rests on the anchor count, which is 2 in `selfplay_orchestrator.py` 40f18dd5.]
- Anchor fix (`tests/test_selfplay_nn.py:3246-3251`): the M-H4-DOUBLE anchor now includes the next line
  `self._record_raised_episode(results, episode_num, e)  # H4`, which occurs once. The mutant itself is the same.
  Targeted rerun: `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all --only G-EPISODE-RAISE`, log
  `data/h5gate_h4double.log`:
  `RESULT gates 1 passed, 0 failed, 0 skipped of 1 (skipped: none); mutants 2 killed, 0 not killed, 0 skipped of 2; wall 42s`
  (M-H4-DOUBLE KILLED at EPRAISE-ONCE, applied=True ran=True origin=True).
- **The full suite was not rerun after the anchor fix** (one-run rule). The lead's fresh-copy proof should run it.
  Expected result is 40/40 gates and 53/53 mutants. That rests on the two runs above and is [UNVERIFIED] as one run.

No `.py` files left under `data/` (`find data -name '*.py' | wc -l`: 0).

## Suite sha256

`tests/test_selfplay_nn.py` `62e35561c3fddbd75bd88fd34967cdfb1734cd5db826764c919fafb30cc1d2e8` (final, after the anchor fix).
Production files unchanged: selfplay_orchestrator.py `40f18dd57d098c21d1716e8605aa2eb558d8e21c91b47c66517a353175b910a4`, modules/learning_telemetry.py `a147cc9b3427afd0386c6851bf9ca076bdc2eeca4457383b9d913758946cb19f`.
