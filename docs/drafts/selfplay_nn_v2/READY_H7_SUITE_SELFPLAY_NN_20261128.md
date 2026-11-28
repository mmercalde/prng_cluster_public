# READY H7 SUITE: selfplay NN, gates for attack 4 B1 to B3 (item 3 lane 1) - 2026-11-28

Suite agent, Team Alpha. Worktree `/home/michael/tfm_worktrees/sub/20261128-092815-s4c_h7suite`: main 33f21ea plus
landing set v6 (`/home/michael/tfm_worktrees/_land_item3_v6`), copied byte for byte. The sha256 prefixes matched
before any edit: selfplay_orchestrator.py f167bb4b80ce, modules/learning_telemetry.py e869f8592219,
tests/test_selfplay_nn.py 8e9cd7508e29. I edited only `tests/test_selfplay_nn.py`. The production files still
carry their v6 prefixes (f167bb4b80ce, e869f8592219). No commit, no push, no pipeline, no WATCHER, no relay. No GPU
(CUDA_VISIBLE_DEVICES="" on every python command). No rigs, no ssh. I ran only the three new gates, once. I ran no
mutants and not the full suite. No .py file is left under `data/` (`find data -name '*.py'` finds 0). Every run used
the suite's fixture survivors, so nothing here is evidence about hit rate.

## Prior record

1. Searches run: none beyond the brief's reading list. The task names its sources: CLAUDE.md,
   `docs/drafts/selfplay_nn_v2/ATTACK4_SELFPLAY_NN_20261128.md` (and its harness `ATTACK4_HARNESS_harness4.py.txt`),
   `READY_H6_CODE_SELFPLAY_NN_20261128.md`, and `READY_H6_GATES_SELFPLAY_NN_20261128.md`. I did not run the catalog,
   TB_RULING, PROPOSAL, CHAPTER, AUDIT, TODO, BACKLOG, LEADS or exchange searches for this suite pass. Attack 4's own
   Prior record (its section 1) covers that ground for the same subject.
2. Documents that record the subject: attack 4, B1 to B3 (`ATTACK4_SELFPLAY_NN_20261128.md`, "Breaks"). The H6
   SIGINT gates this pass copies (`tests/test_selfplay_nn.py`, gate_sigint_record, gate_sigint_snapshot,
   gate_sigint_emit).
3. Items: the three gates are `NEW`. The faults they test are `ALREADY RECORDED` (attack 4, B1, B2, B3). Nothing
   changes a ruling.
4. Not searched: the host, ser8 archives, the private repository, and project files that are not in the
   repository. [UNVERIFIED] I did not read READY_H6_CODE or READY_H6_GATES in full. I worked from attack 4, its
   harness and the live code.

## Gates added (tests/test_selfplay_nn.py)

All three gates name the NN (lightgbm,neural_net via `_sig_models`), use 60 survivors and NOWIN_CFG, and run the
real orchestrator CLI in a child process. They are registered at `tests/test_selfplay_nn.py:3456-3457` and
documented in the module docstring at `:181-205`.

| Gate | Assertion ids | Code |
|---|---|---|
| G-SIGINT-LOGWRITE (B1) | SIGLOG-FIRED, SIGLOG-ONE-EVENT, SIGLOG-AGREE, SIGLOG-EMIT, SIGLOG-UNFINISHED | `:3206-3254` |
| G-SIGINT-STALE (B2) | STALE-FIRED, STALE-ONCE, STALE-UNFINISHED | `:3257-3278` |
| G-SIGINT-COUNTERS (B3) | CNT-FIRED, CNT-TRAINED, CNT-EMITTED | `:3281-3309` |

**G-SIGINT-LOGWRITE.** It does two runs, each with one episode.
- Run 1, tamper `sigloginner`. It checks that every log line parses, so no event is torn (`:3190`). It checks that
  there is exactly one inner_episode event for each policy id in the record, the interrupted one included
  (SIGLOG-ONE-EVENT, `:3197`). The record entry must match that event's (status, nn_arm status, cause_code)
  (SIGLOG-AGREE, `:3201`). run_finished must be false (`:3224`).
- Run 2, tamper `siglogemit`. The candidate file must be the interrupted policy's. The record must mark that episode
  is_candidate true, and exactly one policy_emission event must exist for it (SIGLOG-EMIT, `:3246`). The same
  one-event and agree checks run, and run_finished must be false (`:3249`).

**G-SIGINT-STALE.** It does one run with two episodes, tamper `sigstale`. The record must hold `_ep001` and `_ep002`,
and no episode id may appear more than once (STALE-ONCE, `:3273`). run_finished must be false (`:3276`).

**G-SIGINT-COUNTERS.** It does two runs, each with one episode, with tampers `sigcntinner` and `sigcntemit`. In
`telemetry/learning_health_latest.json`, models_trained_total must equal the number of inner_episode events in the
log whose status is not no_winner (CNT-TRAINED, `:3299`). policies_emitted_total must equal the number of
policy_emission events (CNT-EMITTED, `:3302`).

**Gates with two runs** (LOGWRITE and COUNTERS) use `_both` (`:3173`). Both runs always execute. Each failing run
prints a `GATE_PART_FAIL` line, and the gate fails at the first failure. This keeps the text of each failure on
record.

## Tampers (HOOKS_SRC, tests/test_selfplay_nn.py:689-772)

Every tamper sends a real SIGINT through the existing `_sigint` (`os.kill(os.getpid(), SIGINT)`, then a sleep that
the signal cuts short).

- **`sigloginner` / `siglogemit`** (`:689-731`). `p_lw` wraps `LearningTelemetry._append_to_log`. It records the
  event type, the health log path and the policy id currently being written. An audit hook on `open` (`lw_hook`,
  `:719`) sends the SIGINT when the health log path is opened during the named event type. The hook covers
  builtins.open and os.open. The signal therefore lands after any mark the method makes before its write, and before
  the line is written. The tamper prints `H7_POLICY_ID <id>`.
- **`sigcntinner` / `sigcntemit`** (same block). The same wrapper sends the SIGINT on entry to `_append_to_log` for
  the named type, before the real method runs.
- **`sigstale`** (`:732-772`). A wrapper on `_append_to_log` raises an ordinary OSError, once, on the first
  inner_episode write whose policy id ends `_ep002`. That is episode 2's trained event, and episode 2 is the last
  episode, because the gate uses max_episodes 2 (`:3263`). An audit hook (`stale_hook`, `:753`) then sends the
  SIGINT immediately before the os.replace onto episode_record.json whose tmp holds run_finished true. That replace
  is the end-of-run write.

**How a tamper proves it fired** (`_sig_fired_h7`, `:3130`):
- Each tamper prints a `<tamper>-bound` marker when its wrapper is installed (`:701`, `:741`). It prints its fire
  marker when it sends the signal. sigstale also prints `sigstale-oserror`.
- The check requires every marker, a non-zero exit, and `KeyboardInterrupt` in stderr.
- Suppose `_append_to_log` were renamed or removed. The patch would raise AttributeError, which is caught and
  printed as `TAMPER_ERROR` (`:801`). No marker would appear, and the gate would fail at *-FIRED. It cannot pass
  silently. The same holds if the health log were no longer opened (LOGWRITE), or if the end-of-run record were no
  longer published by os.replace (STALE).
- `_h7_policy_id` (`:3143`) also requires exactly one `H7_POLICY_ID` line.

**One difference from `_sig_fired`.** The H6 helper fails when the signal does not interrupt the call site, which it
detects from the `-not-interrupted` marker. `_sig_fired_h7` accepts a signal that is delivered later, as long as the
run still ends in KeyboardInterrupt. The reason: a fix may block SIGINT across the write (attack 4 B4 mentions
`signal.pthread_sigmask`), and that is a valid fix. The gate prints `at the call site` or `deferred`. On v6, no
`-not-interrupted` marker appeared, so every signal landed at the call site.

## v6 run (once, no mutants)

Command:
`CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all --parallel 3 --only
G-SIGINT-LOGWRITE,G-SIGINT-STALE,G-SIGINT-COUNTERS --no-mutants`. Log: `data/h7suite/v6_run1.log`. Run folder:
`data/selfplay_nn_v2_tests/run_20261128_093202/`. Wall time was 32 s.

**Result: 0 of 3 passed, 3 failed, as expected.** Each gate fails at the fault attack 4 reports. Every marker fired
exactly once (15 TAMPER_HIT lines and 4 H7_POLICY_ID lines across the run folders). Every exit was -2.

**G-SIGINT-LOGWRITE: FAIL at SIGLOG-ONE-EVENT (B1).**
```
GATE_PART_FAIL inner SIGLOG-ONE-EVENT [SIGLOG-ONE-EVENT] inner write: want exactly one inner_episode event for 'policy_siglog_inner_nn_ep001', got 0 []; record [('siglog_inner_nn_ep001', None, False)] (exit -2)
GATE_PART_FAIL emit SIGLOG-EMIT [SIGLOG-EMIT] emission write: the candidate file is 'policy_siglog_emit_nn_ep001'; the record marks is_candidate True with 0 policy_emission event(s) for it (want True and 1)
GATE_FAIL G-SIGINT-LOGWRITE SIGLOG-ONE-EVENT ...
```
This matches attack 4 B1, `open_inner` and `open_emit`: the event is marked, then lost, and the recovery skips it.

**G-SIGINT-STALE: FAIL at STALE-ONCE (B2).**
```
GATE_FAIL G-SIGINT-STALE STALE-ONCE [STALE-ONCE] episode id(s) ['sigstale_nn_ep002'] appear more than once in the record: [('sigstale_nn_ep001', None, True), ('sigstale_nn_ep002', 'no_winner', False), ('sigstale_nn_ep002', None, False)] [(id, status, nn_arm status, cause_code)] [('sigstale_nn_ep001', None, 'complete', None), ('sigstale_nn_ep002', 'no_winner', 'incomplete', 'episode_exception'), ('sigstale_nn_ep002', None, 'complete', None)]
```
This matches attack 4 B2: ep002 appears twice, once as no_winner/incomplete/episode_exception and once as the stale
trained result.

**G-SIGINT-COUNTERS: FAIL at CNT-TRAINED (B3), and the emit run fails at CNT-EMITTED.**
```
GATE_PART_FAIL inner CNT-TRAINED [CNT-TRAINED] sigcntinner: snapshot {'models_trained_total': 2, 'policies_emitted_total': 0} vs log trained inner_episode events 1, policy_emission events 0 (0 unparsed lines)
GATE_PART_FAIL emit CNT-EMITTED [CNT-EMITTED] sigcntemit: snapshot {'models_trained_total': 1, 'policies_emitted_total': 2} vs log trained inner_episode events 1, policy_emission events 1 (0 unparsed lines)
GATE_FAIL G-SIGINT-COUNTERS CNT-TRAINED ...
```
This matches attack 4 B3, `inner_event` and `emit_append`: the counters are doubled by the second call to the
recorder.

## Notes for the code agent and the fresh-copy proof

- **CNT-TRAINED and CNT-EMITTED read the snapshot file on disk.** A fix that stops the double count must also leave
  that file up to date at the end of the recovery. Attack 4 P1, a stale snapshot, would also fail these assertions.
  At the `sigcnt*` points the recovery is the only code that can log the event. If it logs the event through a path
  that skips `_update_snapshot`, the snapshot will lag the log by one.
- **SIGLOG-AGREE does not require one particular record status.** A fix may keep the trained result, or record
  episode_exception as v5 did. Either passes, provided there is exactly one event and it agrees with the record.
- **Mutants: none yet, as the brief says.** None of the three gates has a credited mutant in MUTANTS.

## sha256

```
87bf4934c582eac844b3e1138e8095c2fa38dbeec85d676dd338288f1eb65d0f  tests/test_selfplay_nn.py
dbd360406865f0042995e4f03603a863e2f58083855654420e01a53820431f39  data/h7suite/v6_run1.log
f167bb4b80ce...  selfplay_orchestrator.py (v6, unchanged)
e869f8592219...  modules/learning_telemetry.py (v6, unchanged)
```
