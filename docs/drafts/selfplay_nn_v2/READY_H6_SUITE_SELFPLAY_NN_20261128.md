# READY: H6 suite gates G-SIGINT-RECORD, G-SIGINT-SNAPSHOT, G-SIGINT-EMIT (selfplay NN, item 3 lane 1) - 2026-11-28

Suite agent, Team Alpha. Worktree `/home/michael/tfm_worktrees/sub/20261128-083046-s3w_h6suite`, main 33f21ea plus
landing set v5 (`/home/michael/tfm_worktrees/_land_item3_v5`), copied byte for byte. Shas checked before any edit, all
matched: selfplay_orchestrator.py 40f18dd57d09, modules/learning_telemetry.py a147cc9b3427, tests/test_selfplay_nn.py
62e35561c3fd, tests/test_ll8_attribution_cycle.py a0fd3853bf57, tests/test_registry_ll_register.py 732089abd6aa,
train_single_trial.py 37cb744c7a03. Only `tests/test_selfplay_nn.py` was edited. No production code changed. No commit,
no push, no pipeline, no WATCHER, no relay, no GPU (CUDA_VISIBLE_DEVICES="" on every python command). No mutants added
(per task: the lead adds one per gate after the code fix lands). The full suite was not run.

## Prior record

1. Searches run:
   `/bin/grep -rlE "G-SIGINT|sigrecord|sigsnap|sigemit|SIGREC-|SIGSNAP-|SIGEMIT-"` over `docs/PROJECT_FILE_CATALOG.md
   docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md
   docs/LEADS.md docs/exchange/ docs/drafts/selfplay_nn_v2/` and the R3 review: no hits.
   `/bin/grep -n "SIGINT|Ctrl-C|interrupt" docs/drafts/selfplay_nn_v2/ATTACK3_SELFPLAY_NN_20261128.md`.
2. Documents that record the subject:
   - Beta R3 Q2 findings 1-3 (the three faults these gates cover):
     `/home/michael/distributed_prng_analysis/docs/exchange/from_beta/X-SELFPLAY-NN_R3_BETA_REVIEW.md`, section "Q2".
     The file is in the main tree, not in landing set v5.
   - Owner ruling, fix all R3 findings in one pass, no Beta R4:
     `/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_item3_no_beta_r4_20261128.txt:1-3`.
   - Earlier Ctrl-C work: attack 3 B3-3 (`docs/drafts/selfplay_nn_v2/ATTACK3_SELFPLAY_NN_20261128.md:102-109,135`), H5
     gate G-INTERRUPT (`docs/drafts/selfplay_nn_v2/READY_H5GATE_SELFPLAY_NN_20261128.md`, tamper `interrupt2`, which
     raises KeyboardInterrupt from `train_best`, not a real signal at a publication boundary).
3. Items: gates G-SIGINT-RECORD, G-SIGINT-SNAPSHOT, G-SIGINT-EMIT and tampers `sigrecord`, `sigsnap`, `sigemit`: `NEW`
   (they gate Beta R3 Q2.1-Q2.3, which R3 labels NEW). The faults themselves: `ALREADY RECORDED` (R3 Q2).
4. Not searched: the host, ser8 archives, the private repository, project files outside the repository.

## Tampers (child-process hook `HOOKS_SRC`, `tests/test_selfplay_nn.py`)

All three use `_sigint(m)` (`:577-584`): print `TAMPER_HIT <m>`, then `os.kill(os.getpid(), signal.SIGINT)`, then
`time.sleep(5)`. The sleep is cut short by the signal and the Python SIGINT handler raises KeyboardInterrupt at that
call site, in the main thread. If the sleep ever returns, `TAMPER_HIT <m>-not-interrupted` is printed and the gate
fails at its FIRED id. Each tamper fires once.

- `sigrecord` (`:585-610`): an audit hook. On the first rename/replace event whose destination basename is
  `episode_record.json` and whose source (the tmp file) holds exactly two episodes, it sends SIGINT. That is the
  publish of the episode-2 record. Being an audit hook, it does not depend on which function or call path publishes
  the record. Note: CPython 3.10.12 audits `os.replace` under the event name `os.rename` (probed in this session:
  `os.replace` raised only `['os.rename']`). The first run of this gate missed for that reason (see Runs); the hook
  now matches both names.
- `sigsnap` (`:611-630`): wraps `LearningTelemetry._append_to_log` and `LearningTelemetry._update_snapshot`. SIGINT is
  sent in the first `_update_snapshot` call after an `inner_episode` log entry was appended. On v5 that is the
  snapshot inside `record_inner_episode` (`modules/learning_telemetry.py:393-399`, the call at `:396`).
- `sigemit` (`:631-644`): wraps `LearningTelemetry.record_policy_emission`; SIGINT on entry to the first call. On v5 the
  candidate file is written before it (`selfplay_orchestrator.py:1529` publishes the file, `:1532` sets the flag; the
  call is at `:1546`).

Robustness note for the lead: `sigsnap` and `sigemit` bind to the method names `_append_to_log`, `_update_snapshot`,
`record_policy_emission`. If the code fix renames them, the tamper does not fire and the gate fails at SIGSNAP-FIRED
or SIGEMIT-FIRED with "tamper ... never fired" (it cannot pass silently). `sigrecord` binds only to the record file
name `episode_record.json` and the tmp file being readable JSON.

## Gates (documented `tests/test_selfplay_nn.py:157-172`, registered `:3098`)

All three: `--model-types lightgbm,neural_net --n-jobs 2` plus `nn_cli_args(epochs=5)` (`_sig_models`, `:2846-2847`),
60 survivors (`survivor_rows('s121', n=60)`), NOWIN_CFG (min_fitness_threshold -1, emit_candidates true).
Shared FIRED check `_sig_fired` (`:2850-2858`): `TAMPER_HIT <tamper>` seen, `<tamper>-not-interrupted` not seen,
exit non-zero.

G-SIGINT-RECORD (`gate_sigint_record`, `:2875-2892`), max_episodes 2, tamper `sigrecord`:
- SIGREC-FIRED (`:2882`): tamper fired, the signal interrupted, exit non-zero.
- SIGREC-EPISODES (`:2883-2889`): one run folder with `episode_record.json`; the published record holds two episodes,
  `_ep001` then `_ep002`.
- SIGREC-UNFINISHED (`:2890`): run_finished false.

G-SIGINT-SNAPSHOT (`gate_sigint_snapshot`, `:2895-2927`), max_episodes 1, tamper `sigsnap`:
- SIGSNAP-FIRED (`:2903`).
- SIGSNAP-ONE-EVENT (`:2904-2912`): the telemetry JSONL logs (`_inner_events`, `:2864-2872`) hold at least one
  `inner_episode` event, and exactly one per policy id.
- SIGSNAP-STATUS (`:2913-2924`): for each policy id, the record holds exactly one entry with that policy id, and its
  (status, nn_arm status, nn_arm cause_code) equals the event's.
- SIGSNAP-UNFINISHED (`:2925`): run_finished false.

G-SIGINT-EMIT (`gate_sigint_emit`, `:2930-2952`), max_episodes 1, tamper `sigemit`:
- SIGEMIT-FIRED (`:2937`).
- SIGEMIT-CAND (`:2939`): `learned_policy_candidate.json` on disk.
- SIGEMIT-FLAG (`:2940-2948`): one run folder with the record; one episode; the candidate's `episode_id` is that
  episode's; the record marks it `is_candidate` true.
- SIGEMIT-UNFINISHED (`:2949`): run_finished false.

## Runs (on landing set v5, gates alone)

Command: `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all --only
G-SIGINT-RECORD,G-SIGINT-SNAPSHOT,G-SIGINT-EMIT`.

Run 1 (`data/h6suite_only_v5.log`, `data/selfplay_nn_v2_tests/run_20261128_083335`): a suite fault, not a variation.
G-SIGINT-RECORD failed at SIGREC-FIRED, `tamper sigrecord never fired (exit 0)`: the audit hook listened for
`os.replace`, which CPython does not emit (above). The record of that run held 2 episodes with run_finished true. The
other two gates failed as in run 2. Hook fixed, run once more.

Run 2, the result of record (`data/h6suite_only_v5_run2.log`, `data/selfplay_nn_v2_tests/run_20261128_083444`,
suite sha `437555d7...` in its `summary.json`):
`RESULT gates 0 passed, 3 failed, 0 skipped of 3 (skipped: none); mutants 0 killed, 0 not killed, 0 skipped of 0; wall 38s`
Each tamper fired once (`TAMPER_HIT sigrecord`, `sigsnap`, `sigemit`, one each) and each stderr carries
KeyboardInterrupt (3 of 3). FIRED passed in all three; each gate failed at the fault Beta reported:

- G-SIGINT-RECORD:
  `GATE_FAIL G-SIGINT-RECORD SIGREC-EPISODES [SIGREC-EPISODES] published record should hold episodes 1 and 2, holds [('sigrec_nn_ep001', None, False)] (run_finished=False; unpublished tmp present: True)`
  Matches R3 Q2.1: episode 2 was appended (`appended=True`), the replace was interrupted, the recovery writer was
  skipped, the new bytes stayed in `episode_record.json.tmp`.
- G-SIGINT-SNAPSHOT:
  `GATE_FAIL G-SIGINT-SNAPSHOT SIGSNAP-ONE-EVENT [SIGSNAP-ONE-EVENT] want exactly one inner_episode event per policy id; got {'policy_sigsnap_nn_ep001': [('complete', None, None), ('incomplete', 'episode_exception', 'no_winner')]}`
  Matches R3 Q2.2: the first event (complete) was logged, SIGINT in the snapshot escaped its `except Exception`
  (`modules/learning_telemetry.py:397`), and `_record_raised_episode` logged a second, contradicting event.
- G-SIGINT-EMIT:
  `GATE_FAIL G-SIGINT-EMIT SIGEMIT-FLAG [SIGEMIT-FLAG] candidate file on disk but the published record marks is_candidate False (run_finished=False)`
  Matches R3 Q2.3: SIGEMIT-CAND passed (file on disk), the record on disk is the one written before emission.

Side observation in run 2: in G-SIGINT-RECORD the published record marks `sigrec_nn_ep001` is_candidate False while
episode 1 emitted (a candidate file exists in `sigrec_nn/`), since v5 writes no record after emission until the end
of run(). This is the Q2.3 class seen on a later episode. No gate asserts it here; the lead may want SIGREC to assert
it once the fix lands [not asserted; read from the run-2 failure text].

## Not done / limits

- Gates not run on fixed code (none exists in this worktree). Expected to pass on the H6 code fix; [UNVERIFIED].
- No mutants (per task). Full suite not run (per task).
- The existing audit logger lists `os.replace` in its events (`tests/test_selfplay_nn.py` HOOKS_SRC, audit `hook`) and
  `WRITE_KINDS`; that name never fires on 3.10.12, but `os.rename` is logged for the same call, so the side-write gate
  still sees replaces. Not changed (outside this task) [reading, not a run].
- `find data -name '*.py' | wc -l`: 0.

## Hashes

- `tests/test_selfplay_nn.py` (final): `437555d731c523cd18ebec33c293c2655c968db3c0fe7d66bb2c8bcafecf072d`
- unchanged: `selfplay_orchestrator.py` `40f18dd57d098c21d1716e8605aa2eb558d8e21c91b47c66517a353175b910a4`,
  `modules/learning_telemetry.py` `a147cc9b3427afd0386c6851bf9ca076bdc2eeca4457383b9d913758946cb19f`
