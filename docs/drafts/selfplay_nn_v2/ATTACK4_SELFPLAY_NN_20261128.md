# ATTACK 4: H6 interruption fix, selfplay NN (item 3 lane 1) - 2026-11-28

Attack agent, Team Alpha. I wrote none of the H6 code. Worktree
`/home/michael/tfm_worktrees/sub/20261128-085854-s4a_attack4`: main 33f21ea plus landing set v6
(`/home/michael/tfm_worktrees/_land_item3_v6`), copied byte for byte. I checked the sha256 prefixes before doing
anything else, and all matched: selfplay_orchestrator.py f167bb4b80ce, modules/learning_telemetry.py e869f8592219,
tests/test_selfplay_nn.py 437555d731c5. No tracked file was edited. No commit, no push, no pipeline, no WATCHER, no
relay. No GPU (CUDA_VISIBLE_DEVICES="" on every python command). No rigs, no ssh. No full suite run. Scratch is under
`data/attack4/`, and no .py file is left under `data/`. Every run used synthetic training results (fitness 0.9, or
0.05 where stated), so nothing here is evidence about hit rate.

## Prior record

1. Searches run: `/bin/grep -rlE "_publish_on_interrupt|has_logged|_episode_in_flight|mark-before-write|mark before
   the write"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/`.
   The only hit was `docs/drafts/selfplay_nn_v2/READY_H6_CODE_SELFPLAY_NN_20261128.md`.
2. Documents that record the subject: Beta R3 Q2 (`docs/exchange/from_beta/X-SELFPLAY-NN_R3_BETA_REVIEW.md:54-62`),
   the H6 code report (above; its Limits section, `:139-155`), the H6 suite report
   (`READY_H6_SUITE_SELFPLAY_NN_20261128.md`), and the code agent's harness (`H6_HARNESS_harness.py.txt`). The owner
   ruling of no Beta R4 is cited by the code report. I did not read it myself; it is in the main tree.
3. Items:
   - B1, the lost event: `ALREADY RECORDED` as a limit by reading (H6 code report, Limits, first bullet, "not
     reproduced"). The reproduction here is `NEW`.
   - B2 (stale in-flight result), B3 (doubled snapshot counters) and B4 (a second signal in the last print): `NEW`.
   - P1 to P3: `NEW` in detail. They exist on v5 too.
   - P4: `ALREADY RECORDED` (H6 code report, Limits, fourth bullet).
   - Nothing changes a ruling.
4. Not searched: the host, ser8 archives, the private repository, and project files that are not in the repository.

## Harness

`data/attack4/harness4.py.txt` (sha256 b9c88a6a9e56, final version) is built on the code agent's harness. It keeps
the same fake trainer and hooks. Each point runs in its own child process, with 2 opted-in episodes (lightgbm and
neural_net), writable storage, and the real run loop, record writer, telemetry and candidate code. It sends one real
`os.kill(getpid(), SIGINT)` at the named point. `H6_RAISE=SystemExit` raises SystemExit(7) at that point instead,
and `H6_RAISE=RuntimeError` raises an ordinary exception there.

New points:
- `open_inner` and `open_emit`: SIGINT inside `open()` of the health log, after H6 marked the event.
- `emit_append`: SIGINT on entry to `_append_to_log('policy_emission')`.
- `double_print` and `double_guard`: a second SIGINT during the last print of `_publish_on_interrupt`, or at the
  except-clause guard.
- `h4_end`: an ordinary OSError on episode 2's trained-event write, then SIGINT at the end-of-run write.
- `summary`: SIGINT during the summary print.
- `archive`: SIGINT in the middle of writing the policy_history copy.

Scenario prefixes: `reuse_` (a first full run with the same `--run-id` leaves its candidate file on disk), `notel_`
(telemetry absent), `ep1low_` (episode 1 does not emit), `ep1raise_` (episode 1 raises an ordinary Exception), `dry_`.

The checker requires all of these:
- Exit is the original signal (-2, or 7 for SystemExit).
- The record exists, with run_finished false.
- Every episode appears exactly once.
- Each episode has exactly 1 inner_episode event from this process, and it agrees with the record.
- ep2 is_candidate is true exactly when the candidate file is ep2's from this run.
- Every is_candidate true has exactly 1 emission event.
- The snapshot counters match the log.
- No policy_history file is corrupt.

The v5 comparison loads `_land_item3_v5` ahead of this tree. Logs: `data/attack4/h6.log`, `v5.log`,
`h6_sysexit.log`, `ea_h6.log`, `ea_v5.log`, `exc_*.jsonl`, `def_*.jsonl`. h6.log and h6_sysexit.log came from the
harness before two additive edits (the RuntimeError switch and the `emit_append` point). Those edits do not touch the
paths those runs used.

## Breaks

### B1. A signal inside the log write loses the event for good, and the publish step says it was published (H6 adds this)

- Reproduce:
  `CUDA_VISIBLE_DEVICES="" python3 -B data/attack4/harness4.py.txt $PWD data/attack4/h6 open_inner open_emit`
- `open_inner`, H6, exit -2:
  - The record holds ep2 complete. The telemetry log holds **0** inner_episode events for ep2.
  - stdout prints `published ['candidate flag', 'record', 'telemetry']` (`data/attack4/h6/open_inner/child_stdout.log`).
  - The SystemExit variant gives the same result, with exit 7 (`h6_sysexit.log`).
- `open_emit`, H6: the candidate file is ep2's and the record says is_candidate true. There are **0** emission events.
- Cause: `_append_to_log` marks `(type, policy_id)` at `modules/learning_telemetry.py:626-628`, then opens and writes
  at `:630-631`. A KeyboardInterrupt or SystemExit in between is not an `Exception`, so the mark stays.
  `_publish_missing_events` then skips the event (`selfplay_orchestrator.py:1281`, `:1298`).
- v5 at the same point:
  - `open_inner` is CONSISTENT. The record has episode_exception, and it agrees with its 1 event (`v5.log`).
  - `open_emit` has a different inconsistency: the record flag is false.
- H6 swaps one inconsistency for another. The record now says candidate or complete, and telemetry has no event.
- The window is the `open()` syscall plus `json.dumps` and `write`. A real Ctrl-C can land there, and when it does,
  the stdout claim is false.

### B2. A stale `_episode_in_flight` duplicates an episode in the record (H6 adds this)

- Reproduce: `... harness4.py.txt $PWD data/attack4/h6 h4_end`. Control: `h4_end_ctl`.
- Sequence: ep2 trains, then its trained-event write raises an ordinary OSError (telemetry down). The H4 path records
  ep2 as `no_winner/episode_exception`, and the loop ends. A SIGINT then lands at the end-of-run record replace.
- H6 result: the record holds **ep002 twice**: `no_winner/incomplete/episode_exception` and the trained `complete`
  result, with is_candidate false. Exit -2. The SystemExit variant gives the same, with exit 7.
- v5 at the same point holds ep002 once, and the result is CONSISTENT (`v5.log`). The control with no signal holds
  ep002 once on both.
- Cause:
  - `_episode_in_flight` is set when training returns (`selfplay_orchestrator.py:837`) and cleared only at the top of
    the next episode (`:734`). The `except Exception` clause (`:776-782`) does not clear it.
  - The end-of-run handler (`:792-795`) calls `_publish_on_interrupt(results, None, e)`. That reads the stale result
    (`:1237`) and appends it, because the identity check `any(r is result ...)` (`:1246`) does not see the
    replacement entry.
- It needs an ordinary failure after training in the last episode, followed by Ctrl-C at the end-of-run write.
- Possible fixes, not applied: clear the in-flight result in the `except Exception` clause, or match on episode_id.

### B3. The recovery calls the telemetry recorders a second time and doubles the snapshot counters (H6 adds this)

- Reproduce: `... harness4.py.txt $PWD data/attack4/h6 inner_event` and `... data/attack4/ea_h6 emit_append`.
- `inner_event`, H6:
  - The log has 2 trained inner events. The snapshot says `models_trained_total: 3` (`data/attack4/h6/inner_event/telemetry/learning_health_latest.json`).
  - `policy_entropy` 0.9183 is the entropy of [ep1, ep2, ep2], and the fitness buffer holds ep2 twice.
- `emit_append`, H6: the log has 2 emission events, and the snapshot says `policies_emitted_total: 3`.
- v5 at both points: the counters match the log (`v5.log`, `ea_v5.log`). v5 has other inconsistencies there, which
  H6 fixes.
- Cause:
  - `record_inner_episode` updates the buffers and counters (`modules/learning_telemetry.py:378-385`) before
    `_append_to_log` (`:393`). `record_policy_emission` does the same (`:442` before `:444`).
  - A signal between the two leaves nothing marked. `_publish_missing_events` (`selfplay_orchestrator.py:1281-1306`)
    then calls the whole recorder again.
- The counters carry into later runs through `_load_state` (`modules/learning_telemetry.py:875-876`). The reuse runs
  below show this carry-over (for example, 4 trained after 2 runs).
- Severity: the snapshot only. The record, the events and the candidate are consistent at these points.

### B4. A second signal during the last line of `_publish_on_interrupt` replaces the original (H6 adds this line, low)

- Reproduce: `H6_RAISE=SystemExit ... harness4.py.txt $PWD data/attack4/h6_sysexit double_print`.
- Sequence: SystemExit(7) at flag_set, then a SIGINT during the final print. The final print sits outside the method's
  `try` (`selfplay_orchestrator.py:1260`).
- Exit is **-2, not 7**. The original signal is lost. Everything had already been published, and the on-disk state is
  consistent.
- The same loss happens with a second signal at the except-clause guard (`:786`, point `double_guard`). There the
  publication is also skipped, and the record says ep2 is_candidate false while the candidate file is ep2's.
- v5 has the same exposure at its guard. The print line is new in H6.
- This is the double Ctrl-C class. Making it robust would mean blocking SIGINT across the clause (for example,
  `signal.pthread_sigmask`), which is a design choice.

## Gaps that v5 also has (not regressions)

- **P1.** The recovery does not refresh a stale snapshot. At `inner_snapshot` the snapshot says 1 trained against 2
  events. At `emit_snapshot` it says 1 emitted against 2. v5 shows the same lag (`v5.log`).
- **P2.** A SIGINT in the middle of the policy_history write (`selfplay_orchestrator.py`, `_emit_candidate`, the
  archive `json.dump`) leaves `policy_history/policy_h6harness_ep002.json` **corrupt (20 bytes)** on both v5 and H6.
  H6 does fix the record flag at that point (v5 leaves it false). The code report notes that the archive is not
  remade. It does not note that the file is left truncated.
- **P3.** A SIGINT during `_print_summary` leaves run_finished **true** on v5 and H6 alike, and exit is -2. At that
  point all episodes are done, and `main()` publishes nothing after `run()` (`selfplay_orchestrator.py:1848-1858`), so
  true is arguably right. That is the owner's call.
- **P4.** A second SIGINT inside the publish attempt ends it, and the record stays as it was. The code report already
  records this, and I confirmed it: `data/attack4/pub2`, flag_set and inner_snapshot, exit 7. At inner_snapshot the
  record also still shows ep1 is_candidate false, because it is the ep1 record written before ep1 emitted.

## What held (with what I ran)

### (a) Interruption

Harness runs on H6 (`h6.log`, `h6_sysexit.log`):
- **The 10 points in the code agent's table**: all 10 consistent on the record, events, candidate, flag, exit and
  run_finished. The only flags are B3 at inner_event and P1 at inner_snapshot and emit_snapshot.
- SystemExit at flag_set: consistent, exit 7.
- **Reused `--run-id`** with the old candidate on disk (`reuse_cand_write`, `reuse_flag_set`, `reuse_emit_event`):
  consistent. The old run's ep2 candidate is not counted (run_storage_id guard, `selfplay_orchestrator.py:1263-1275`).
  The only flag is the counter carry-over described under B3, which is how `_load_state` is designed.
- **Telemetry absent** (`notel_flag_set`, `notel_rec_replace`): consistent. `notel_inner_snapshot` cannot fire
  because there is no telemetry.
- **Episode 1 does not emit, episode 2 does** (`ep1low_flag_set`, `ep1low_emit_event`, `ep1low_cand_write`):
  consistent.
- **Episode 1 raises an ordinary Exception** (`ep1raise_flag_set`, `ep1raise_inner_snapshot`): consistent.
- **dry_run**: `run()` returns before the loop (`selfplay_orchestrator.py:716-718`). Nothing is written and nothing
  is published, the same as v5.

### (b) Mark before write, ordinary paths

- `has_logged` is called only at `selfplay_orchestrator.py:1281` and `:1298` (grep over all non-test .py files).
  So on any ordinary path the mark cannot drop an event.
- Events without a policy_id are not marked (`modules/learning_telemetry.py:626`).
- An ordinary exception in the write unmarks the event (`:632-635`). Exception paths are byte-equal to v5 (see (d)).
- `_record_raised_episode` logs a second event for the same policy id on purpose. It does not consult `has_logged`,
  so this v5 behaviour is unchanged.
- `promotion` (`:467`) is marked but never consulted.
- A second `LearningTelemetry` object (`chapter_13_acceptance.py:897`) has its own set, and the orchestrator does not
  consult it.
- The one wrong `has_logged` result is B1.

### (c) Trees-only default

- The production diff from v5 to v6 is exactly the diff in the H6 code report. Only `selfplay_orchestrator.py` and
  `modules/learning_telemetry.py` changed among production files. I checked every v5 file with `cmp`; the other
  differences are tests and docs.
- I ran the code agent's harness at 10 default points (none, rec_write, inner_event, inner_snapshot, cand_write,
  flag_set, emit_event, emit_snapshot, end_write, train) on both v5 and H6. The outputs (exit, events, candidate,
  files, normalized stdout) are **identical after the folder name is replaced** (`def_v5.jsonl` vs `def_h6.jsonl`).
- The telemetry snapshots are equal at all 10 points (timestamp dropped).

### (d) Ordinary Exception (H4/H5)

- `H6_RAISE=RuntimeError` at 15 points: the code agent's 10, plus open_inner, open_emit, archive, h4_end_ctl and
  ep1raise_flag_set.
- The check JSON is **byte-identical** between v5 and H6 (`exc_v5.jsonl` and `exc_h6.jsonl` share sha256
  4a7d8b96ad0d). Normalized stdout is equal at all 15 points.

## sha256

```
b9c88a6a9e56c6c02381be43f018e0985afaeb469cf14bb98a52fcdd59837fab  data/attack4/harness4.py.txt
e11fb27f1365502ea087c23791d02b7afccf7ad89837319b73725c3854ea1a22  data/attack4/h6.log
08efa65eb09aefa46e8f9891f7dbc4c6761b55188092508cc1789b901d89c5be  data/attack4/v5.log
dfd5a69bf72a6ceb2248d3d13029212a9e7f11fdd71d86abe163013d93357f48  data/attack4/h6_sysexit.log
4a7d8b96ad0d73d45cb8b2d994471be0798ac639b2d546c69f86b1c31e363a71  data/attack4/exc_v5.jsonl
4a7d8b96ad0d73d45cb8b2d994471be0798ac639b2d546c69f86b1c31e363a71  data/attack4/exc_h6.jsonl
feb951b4ceaae540c9f78fad28548f80c1f9f268fca82cc5970286f70a3a1366  data/attack4/def_v5.jsonl
10941ccd539b49e80d1a24ec8822c52646fbb1343daef5c200964f58d4cb3844  data/attack4/def_h6.jsonl
91391e9e6b6db903528ce3009ef02a55666e37e55f2c9d302e80525778ddb028  data/attack4/ea_h6.log
6f9513a3cdcd16e693b5b29ea9fc7df6b25043343d554c870c7660e537b0c760  data/attack4/ea_v5.log
```
