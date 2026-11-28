# READY: H7 code, attack 4 breaks B1 to B4 and P2 (selfplay NN, item 3 lane 1) - 2026-11-28

Code agent, Team Alpha. Worktree `/home/michael/tfm_worktrees/sub/20261128-092813-s4b_h7code`: main 33f21ea plus
landing set v6 (`/home/michael/tfm_worktrees/_land_item3_v6`), copied byte for byte. I checked the sha256 prefixes
before any edit, and all matched: selfplay_orchestrator.py f167bb4b80ce, modules/learning_telemetry.py e869f8592219,
tests/test_selfplay_nn.py 8e9cd7508e29.

Edited: `selfplay_orchestrator.py` and `modules/learning_telemetry.py` only. No commit, no push, no pipeline, no
WATCHER, no relay, no GPU (CUDA_VISIBLE_DEVICES="" on every python command), no rigs, no ssh. Owner-landed files
were not touched. Scratch is under `data/h7/`, and no .py file is left under `data/`. Every run used synthetic
training results, so nothing here is evidence about hit rate.

## Prior record

1. Searches: none of my own beyond the inputs the lead named. I read `CLAUDE.md`,
   `docs/drafts/selfplay_nn_v2/ATTACK4_SELFPLAY_NN_20261128.md` (its harness is
   `ATTACK4_HARNESS_harness4.py.txt`) and `READY_H6_CODE_SELFPLAY_NN_20261128.md`. I opened
   `READY_H6_GATES_SELFPLAY_NN_20261128.md` but did not rely on it.
2. Records found: attack 4 records B1 to B4 and P1 to P4. The H6 code report records the B1 window as a limit "by
   reading" (Limits, first bullet) and P4 (Limits, fourth bullet). The owner rule in the task brief decides this pass:
   fix the whole class, no further Beta round, and the fresh-copy proof follows.
3. Items:
   - B1 to B4 and P2: `ALREADY RECORDED` (attack 4). This report adds the fixes.
   - P1, P3, P4: `ALREADY RECORDED` (attack 4). No change; they are restated as limits.
   - Two things in this report are `NEW`: the pending-count design for repeated policy ids (B3, below), and the
     changed on-disk result at the ordinary-Exception `archive` point (P2, below).
   - Nothing changes a ruling.
4. Not searched: the host, ser8 archives, the private repository, and project files that are not in the repository.

## Harness and runs

- **Attack 4 harness.** `data/h7/harness4.py.txt`, sha256 b9c88a6a9e56, a byte copy of
  `ATTACK4_HARNESS_harness4.py.txt`. Driver `data/h7/run_all.sh`. I ran it on v6 (before the edit) and on H7 with the
  same point lists:
  - SIGINT at 31 points: every base point and every scenario prefix (reuse_, notel_, ep1low_, ep1raise_, dry_).
  - `H6_RAISE=SystemExit` at the same 31 points.
  - `H6_RAISE=RuntimeError` at attack 4's 15 points.
  - `default_` (trees-only) at 10 points.
- **Outputs.** `data/h7/v6/{sig,sysexit,exc,def}.jsonl` and `data/h7/h7/{sig,sysexit,exc,def}.jsonl`.
- **Baseline check.** My v6 `exc.jsonl` has sha256 4a7d8b96ad0d. That is the same hash as attack 4's `exc_v5.jsonl`
  and `exc_h6.jsonl`, so my baseline reproduces theirs.

## Per break: cause, change, harness before and after

### B1. A signal inside the log write left the event marked but not written

- **Cause.** On v6, `_append_to_log` added `(type, policy_id)` to a set before `open()`/`write()`, and `has_logged`
  read only that set. A KeyboardInterrupt or SystemExit between the mark and the write left the mark in place. The
  recovery then skipped the event, and `_publish_on_interrupt` printed `'telemetry'` regardless.
- **Change: two-state mark.**
  - `modules/learning_telemetry.py:293-296`: the mark is now `key -> [state, offset]`.
  - `:645-669` `_append_to_log`: the mark is `'started'` with the log size before the write, and `'finished'` after
    it. An ordinary Exception unmarks it, as on v6.
  - A rewrite of an event that was left `'started'` keeps the earlier offset. If the log does not end with a newline,
    it writes one first (`:653-657`), so a partial line from the cut write cannot merge with the new line.
- **Change: the log decides.**
  - `:671-686` `has_logged`: `'finished'` returns True. `'started'` is decided from the file by `_line_in_log`
    (`:707-728`): a newline-ended, valid JSON line of this type and policy id, with this process's `pid` and
    `run_id`, at or after the recorded offset. A partial line does not count.
  - Helpers: `_log_size` `:688-693` and `_log_ends_with_newline` `:695-705`.
- **Change: the printed list.**
  - `selfplay_orchestrator.py:1304-1336` `_publish_missing_events` now returns the event types that are in the log
    after it runs, found there or written by it. It returns an empty list when there is no telemetry.
  - `_publish_on_interrupt` (`:1263-1277`) lists `telemetry (<types>)` only from that return.
  - It lists `candidate flag` only together with a successful record write, because the flag reaches disk only
    through the record.
- **Harness before (v6):**
  - `open_inner`: `INCONSISTENT ['ep002: 0 inner_episode events (want 1)']`, and the child printed `published
    ['candidate flag', 'record', 'telemetry']`.
  - `open_emit`: `INCONSISTENT ['ep002: is_candidate True with 0 emission events']`.
  - SystemExit gives the same, with exit 7.
- **Harness after (H7):**
  - `open_inner`: `-2 CONSISTENT []`. Printed: `published ['candidate flag', 'record', 'telemetry (inner_episode)']`.
  - `open_emit`: `-2 CONSISTENT []`. Printed: `published ['candidate flag', 'record', 'telemetry (inner_episode,
    policy_emission)']`.
  - SystemExit: exit 7, CONSISTENT at both points.
  - `bad_log_lines` is 0 at every point on v6 and H7.
- **Direct checks** (`data/h7/unit/unit.log`), covering what the harness cannot place:
  1. The line is written but the mark is still `'started'`: `has_logged True`, the state is promoted to finished,
     and there is no rewrite.
  2. A partial line in the log: `has_logged False`. The rewrite gives 3 lines that parse `[True, False, True]`. The
     partial fragment stays as one bad line, and the new line stands alone.
  3. The same policy id from another pid only: `has_logged False`.

### B2. A stale `_episode_in_flight` added an episode a second time

- **Cause.** `_episode_in_flight` was cleared only at the top of the next episode. After an ordinary Exception in
  the last episode (H4 path), a signal at the end-of-run write made `_publish_on_interrupt` append the stale trained
  result. The identity check `r is result` does not see the H4 replacement entry.
- **Change: clear it wherever the episode is settled.**
  - `selfplay_orchestrator.py:782`: in the `except Exception` clause.
  - `:744`: before the no-winner `continue`.
  - `:776`: at the end of the try body, after emission.
- **Change: no second entry for an episode_id.**
  - `:1260`: a result is never added when its episode_id is already in the list (`r is result or r.episode_id ==
    result.episode_id`).
  - `:1249-1254`: with no result in flight, an episode_id already in the list gets a record write, not a second
    `episode_exception` entry.
  - The guard is not inside `_record_raised_episode` itself. Mutant M-H4-DOUBLE (`tests/test_selfplay_nn.py:3504-3508`)
    depends on that method adding twice when the `not appended` guard is removed.
- **Harness before (v6):** `h4_end`: `INCONSISTENT ['ep002 appears 2 times in the record']`. SystemExit gives the
  same, with exit 7.
- **Harness after (H7):** `h4_end`: `-2 CONSISTENT []`, and SystemExit gives `7 CONSISTENT []`. Printed: `End of
  run: interrupted (KeyboardInterrupt); published ['record']`.
- **`end_write`:** still CONSISTENT. It now goes through the no-result branch, because episode 2 was settled, and
  prints `published ['record']`.

### B3. The recovery called the whole recorder again and doubled the counters

- **Cause.** `record_inner_episode` and `record_policy_emission` update the counters and buffers before
  `_append_to_log`. A signal between the two left nothing marked, and the recovery's second call counted again.
- **Why not a permanent per-key set.** The telemetry API allows a policy id to repeat: the module's CLI simulator
  draws from 5 ids (`modules/learning_telemetry.py:936-955`), and policy entropy counts repeats. A permanent set
  would undercount ordinary repeated calls.
- **Change: a pending mark.**
  - `_count_once` (`:730-742`) marks `(type, policy_id)` as pending and says whether to count. It returns False when
    the key is already pending, that is, when an earlier call counted and was interrupted before it ended.
  - `_count_done` (`:744-748`) clears the mark when a call ends normally or by an ordinary Exception.
  - `record_inner_episode` `:382-415` and `record_policy_emission` `:456-466` wrap their counter block, log write
    and snapshot in this.
  - Only an interrupted call leaves the key pending. So the counters and buffers are updated at most once per
    (type, policy id), whichever path writes the line.
- **Harness before (v6):**
  - `inner_event`: `INCONSISTENT ["snapshot counters {'models_trained_total': 3, ...} vs log trained=2 emitted=1"]`.
  - `emit_append`: `INCONSISTENT ["... 'policies_emitted_total': 3} vs log trained=2 emitted=2"]`.
  - SystemExit gives the same.
- **Harness after (H7):** `inner_event` and `emit_append` are `CONSISTENT []` under both SIGINT and SystemExit.
- **Whole-log counts.** I compared the snapshot with the whole log (all pids). They match at `inner_event`,
  `emit_append`, `open_inner`, `open_emit` and the 3 reuse points, on H7 under both SIGINT and SystemExit. On v6,
  `inner_event` is (3,1) against (2,1), and `emit_append` is (2,3) against (2,2).
- **Direct checks** (`data/h7/unit/unit.log`):
  4. 3 ordinary calls with one repeated policy id count 3 trained and 3 emitted, with nothing left pending.
  5. An ordinary failure in the log write keeps the counter, as on v6 (trained 1), and clears the pending mark.
  6. Interrupted after counting, then recovered: trained 1, fitness buffer `[0.5]`, 1 log line.

### B4. The last print of `_publish_on_interrupt` sat outside its try

- **Cause.** On v6 the final `print` came after the try block (H6 `:1260`). A second signal there replaced the
  original exception.
- **Change.** `selfplay_orchestrator.py:1243-1289`. The whole method body is inside an outer `try ... except
  BaseException: return`. Label, steps, both messages and the final `print(msg)` (`:1284`) are all inside it. The
  inner guard sets the message and does not print it. Nothing in the method can replace the original signal; the
  caller's bare `raise` re-raises it.
- **Harness before (v6, SystemExit first):** `double_print`: `-2 INCONSISTENT ['exit -2, original signal wants 7
  (original lost)']`.
- **Harness after (H7):** `double_print`: `7 CONSISTENT []` (fired2 true). Under SIGINT it is `-2 CONSISTENT []`
  on both v6 and H7.
- **Design limit, not changed.** A second signal at the except-clause guard in `run()`
  (`self._lane1_details_wanted()`, `selfplay_orchestrator.py:789`, harness point `double_guard`) lands before
  `_publish_on_interrupt` is entered.
  - Publication is skipped. The record says ep2 `is_candidate` false while the candidate file is ep2's.
  - Under SystemExit the exit is -2, not 7.
  - H7 gives the same as v6. Closing this needs signal blocking, which the brief rules out.

### P2. The policy_history copy could be left truncated

- **Change.** `selfplay_orchestrator.py:1666-1678`. The copy is written to `<name>.json.tmp` and moved into place
  with `os.replace`. On any BaseException the temp file is removed and the exception re-raised. The final file
  content is the same `json.dump(..., indent=2)`.
- **Harness before (v6):** `archive`: `INCONSISTENT ['archive ep002.json CORRUPT (20 bytes)']` (SIGINT and
  SystemExit).
- **Harness after (H7):** `archive`: `-2 CONSISTENT []` and `7 CONSISTENT []`. ep002 has no archive file and no
  temp file.
- **Ordinary Exception at `archive`.** This is the one place where the ordinary-Exception behaviour differs from v6,
  and the difference is P2 itself:
  - v6 leaves `ep002.json CORRUPT (20 bytes)`. H7 leaves no ep002 file.
  - Stdout, events, snapshot, candidate and record are equal.
  - The copy is still not remade, as on v6.

## Ordinary Exception paths and the trees-only default (attack 4 sections c and d)

`data/h7/cmp_v6_h7.txt` compares, point by point, v6 against H7. It compares normalized stdout (folder, pid,
storage id and times replaced), telemetry events (pid, run_id and times dropped), the snapshot (times dropped), the
candidate, the episode record and the file list.

- **RuntimeError, 15 points:** 14 EQUAL. The 15th is `archive`, which differs in `files` only (P2, above). The only
  line that differs in `exc.jsonl` is that point's `archive` field.
- **Default, 10 points:** 10 EQUAL. `def.jsonl` is byte-identical between v6 and H7 (sha256 1f714d305ca6).

## Remaining harness flags on H7 (10 of 31 per mode, the same 10 under SIGINT and SystemExit)

| Point | Why it is flagged | Status |
|---|---|---|
| `inner_snapshot`, `emit_snapshot` | the snapshot lags the log by one | P1, limit, no change (v6 the same) |
| `double_guard` | second signal at the run() guard | design limit (B4 above) |
| `summary` | run_finished true | P3, limit, no change; owner's call |
| `reuse_cand_write`, `reuse_flag_set`, `reuse_emit_event` | the harness compares carried-over counters with this process's events only | not a defect: the counters carry over through `_load_state` by design. They match the whole log (4,3), (4,4), (4,4) |
| `h4_end_ctl`, `notel_inner_snapshot`, `dry_flag_set` | no signal fires (control, no telemetry, dry run) | by construction, the same on v6 |

- SIGINT: v6 15 of 31 CONSISTENT, H7 21 of 31.
- SystemExit: v6 14 of 31, H7 21 of 31.
- Every flag that B1 to B4 or P2 caused is gone.

## Code agent's H6 harness

`data/h7/h6harness.py.txt` (byte copy of `H6_HARNESS_harness.py.txt`, sha256 8077d47d51dd), default 10 points on
H7. All 10 are `-2 CONSISTENT []` (`data/h7/h6harness_h7.log`): rec_write, rec_replace, inner_event,
inner_snapshot, cand_write, flag_set, emit_event, emit_snapshot, end_write, train.

## Suite (one run)

`CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all`, log `data/h7/suite_full.log:101`:

`RESULT gates 43 passed, 0 failed, 0 skipped of 43 (skipped: none); mutants 56 killed, 0 not killed, 0 skipped of 56; wall 717s`

Summary: `data/selfplay_nn_v2_tests/run_20261128_094309/summary.json`. No mutant anchor moved: the anchors on
`self._publish_on_interrupt(results, episode_num, e)`, the `('record', lambda: ...)` step line, the
`has_logged('inner_episode', ...)` line, the `_sync_candidate_flag` docstring line and the H4 lines are all kept
verbatim.

## Limits (by reading unless stated; none closes anything)

- **Interruption inside a recorder's counter block.** `_count_once` marks the key before the counters are updated, so
  a signal inside the counter block, after the mark, leaves the event undercounted rather than counted twice. The
  window is a few bytecodes with no I/O. The brief asks for "at most once"; without blocking signals, one side of
  this window always exists. Not reproduced.
- **Interruption in the snapshot after the line is written (P1 window).** The key stays pending in the process. The
  process is ending, because the signal is re-raised, so no later call is affected.
- **A failed log read.** If `_line_in_log` cannot read the log (an OSError other than a missing file), the telemetry
  step fails. The failure is printed and the step is not listed as published. The recovery's own snapshot write
  failing on the emission path is treated the same way. Not reproduced.
- **Partial lines.** A partial line left by a cut write stays in the log as one unparseable line, and the rewritten
  line follows on its own line. Python finishes a single `write` syscall before it runs a signal handler (PEP 475),
  so a partial line needs a record larger than the write buffer. It was not seen in any harness run
  (`bad_log_lines` 0).
- **A signal inside the `except Exception` clause of `run()`.** One that lands, for example, during the traceback
  print is not caught by the sibling `except BaseException` handler. It leaves with no publication attempt. This is
  pre-existing (v5 and v6), Python semantics, and not in the harness.
- **P1** (stale snapshot), **P3** (run_finished true at the summary print) and **P4** (a second signal inside the
  publish attempt ends it) are unchanged.
- **The policy_history copy.** It is still not remade by the recovery, as on v6.

## sha256

```
73288a798ee38462b1b2de1cb8e4194a7cbd1b8761af5ca95126f0cfd12dc5c9  selfplay_orchestrator.py
8500baf95a8f8ec8fadfce9515e451dbe10ec47f4eda735c0da1e603e5d06d0e  modules/learning_telemetry.py
8f902dd57eea5876e9dc9b5c888307a7731e2448cdd543f8058564981ad58922  data/h7/h7.diff
b9c88a6a9e56c6c02381be43f018e0985afaeb469cf14bb98a52fcdd59837fab  data/h7/harness4.py.txt
8077d47d51dd171cb4d437cb1d4804843227aa20d6a9c03c520e5a6aaf169a70  data/h7/h6harness.py.txt
3cc1aa1b774d73549694b963c529b013ea37cc57b16fde7e75869ca80b75ca33  data/h7/v6/sig.jsonl
946b62d250c736563da334dbbe1dce0f3e92f22dadc7f4876dd7e832e2f0d86a  data/h7/v6/sysexit.jsonl
4a7d8b96ad0d73d45cb8b2d994471be0798ac639b2d546c69f86b1c31e363a71  data/h7/v6/exc.jsonl
1f714d305ca6f8ac856de4e75c0e85e25871208675d67702c8b38aab58f310e5  data/h7/v6/def.jsonl
083a33932e42bf41c00cef5bcd7b816fc5929d1f4cd2626823f842468d09ad5f  data/h7/h7/sig.jsonl
7349e3ccb33ae17ea11e6ecc58919de6b69f5667e6ec80869dc4a20d7824ffc2  data/h7/h7/sysexit.jsonl
d511bf7d6f1f4c2c360bd62b93bd5c14dc7d18b43bafcda0692f43d021488896  data/h7/h7/exc.jsonl
1f714d305ca6f8ac856de4e75c0e85e25871208675d67702c8b38aab58f310e5  data/h7/h7/def.jsonl
7cc5ed5182bb0cf940f47e044de5576c23a3f01a068cbf766c7ab96e9ea4897f  data/h7/h6harness_h7.log
4efb1f3845b5b5b107df16b07d37c88281b2986c4044f8433287d5f4bfca5d9b  data/h7/suite_full.log
f6f2a3b4562556fb93137040d49bce0e16a2a266b11d347f15974cb88470c2c2  data/h7/unit/unit.log
847cd8cb2178167054b690435fb8175882467e289b79622ab1657eea4507855b  data/h7/cmp_v6_h7.txt
```

## Diff (unified, against `_land_item3_v6`; full copy `data/h7/h7.diff`)

```diff
--- a/selfplay_orchestrator.py
+++ b/selfplay_orchestrator.py
@@ -741,6 +741,7 @@
                     # G1/G2: recorded above with its NN evidence; no best, no candidate.
                     print(f"   ⛔ Episode {episode_num}: no winner "
                           f"({(result.episode_failure or {}).get('cause_code')}); recorded, not emitted")
+                    self._episode_in_flight = None  # H7: settled (recorded, no candidate)
                     continue
                 self.episodes_completed += 1
                 
@@ -772,11 +773,13 @@
                     print(f"   No candidate: episode {episode_num} is a mock result (trainer unavailable)")
                 elif result.fitness >= self.config.min_fitness_threshold and self.config.emit_candidates:
                     self._emit_candidate(result)
-                
+                self._episode_in_flight = None  # H7: settled (recorded, and emitted if it qualified)
+
             except Exception as e:
                 print(f"   ❌ Episode {episode_num} failed: {e}")
                 import traceback
                 traceback.print_exc()
+                self._episode_in_flight = None  # H7 (attack 4 B2): this clause settles the episode
                 if self._lane1_details_wanted() and not appended:
                     self._record_raised_episode(results, episode_num, e)  # H4
                 continue
@@ -1229,36 +1232,60 @@
           - no result yet (training did not return): the H5 episode_exception record.
           - a result exists: it is kept (added to the list if not there yet), never replaced.
             Its is_candidate follows the candidate file on disk; the episode record is written;
-            the episode event and the emission event are logged only if this process has not
-            started logging them (telemetry.has_logged), so no event is logged twice."""
-        label = f"Episode {episode_num}" if episode_num is not None else "End of run"
-        steps_done: List[str] = []
+            the episode event and the emission event are logged only if they are not in the log
+            already (telemetry.has_logged reads the log when a write was cut short), so no event
+            is logged twice and none is lost.
+        H7: the printed list names only what is really on disk now; a result whose episode_id is
+        already in the list is never added; and no print or step here can replace the original
+        signal (every line, the last print included, is inside a BaseException guard)."""
         try:
-            result = self._episode_in_flight
-            if result is None:
-                if episode_num is not None:
-                    self._record_raised_episode(results, episode_num, exc)
-                    steps_done.append('episode_exception record')
+            label = f"Episode {episode_num}" if episode_num is not None else "End of run"
+            steps_done: List[str] = []
+            msg = None
+            try:
+                result = self._episode_in_flight
+                if result is None:
+                    if episode_num is not None:
+                        ep_id = f"{self.run_id}_ep{episode_num:03d}"
+                        if not any(r.episode_id == ep_id for r in results):
+                            self._record_raised_episode(results, episode_num, exc)
+                            steps_done.append('episode_exception record')
+                        else:
+                            self._write_episode_record(results, complete=False)
+                            steps_done.append('record')
+                    else:
+                        self._write_episode_record(results, complete=False)
+                        steps_done.append('record')
                 else:
-                    self._write_episode_record(results, complete=False)
-                    steps_done.append('record')
-                return
-            if not any(r is result for r in results):
-                results.append(result)
-            for name, step in (('candidate flag', lambda: self._sync_candidate_flag(result)),
-                               ('record', lambda: self._write_episode_record(results, complete=False)),
-                               ('telemetry', lambda: self._publish_missing_events(result))):
-                try:
-                    step()
-                    steps_done.append(name)
-                except Exception as step_exc:
-                    print(f"   {label}: interrupted; could not publish the {name}: {step_exc}")
-        except BaseException as again:
-            print(f"   {label}: publication on interruption stopped "
-                  f"({type(again).__name__}: {again}); done: {steps_done}")
+                    if not any(r is result or r.episode_id == result.episode_id for r in results):
+                        results.append(result)
+                    flag_synced = False
+                    for name, step in (('candidate flag', lambda: self._sync_candidate_flag(result)),
+                                       ('record', lambda: self._write_episode_record(results, complete=False)),
+                                       ('telemetry', lambda: self._publish_missing_events(result))):
+                        try:
+                            done = step()
+                            # H7: the flag reaches disk only through the record write, and the
+                            # telemetry entry names the events that are in the log now.
+                            if name == 'candidate flag':
+                                flag_synced = True
+                            elif name == 'record':
+                                steps_done.extend(['candidate flag', 'record'] if flag_synced
+                                                  else ['record'])
+                            elif done:
+                                steps_done.append(f"telemetry ({', '.join(done)})")
+                        except Exception as step_exc:
+                            print(f"   {label}: interrupted; could not publish the {name}: {step_exc}")
+                msg = (f"   {label}: interrupted ({type(exc).__name__}); published {steps_done}, "
+                       f"run_finished false")
+            except BaseException as again:
+                msg = (f"   {label}: publication on interruption stopped "
+                       f"({type(again).__name__}: {again}); done: {steps_done}")
+            print(msg)
+        except BaseException:
+            # H7 (attack 4 B4): a second interruption in a print ends the attempt quietly; the
+            # caller re-raises the original signal.
             return
-        print(f"   {label}: interrupted ({type(exc).__name__}); published {steps_done}, "
-              f"run_finished false")
 
     def _sync_candidate_flag(self, result: 'EpisodeResult') -> None:
         """H6: is_candidate is true exactly when the candidate file on disk is this result's
@@ -1274,10 +1301,13 @@
                 and cand.get('run_storage_id') == self.run_storage_id):
             result.is_candidate = True
 
-    def _publish_missing_events(self, result: 'EpisodeResult') -> None:
-        """H6: the episode event, and for a candidate the emission event, each at most once."""
+    def _publish_missing_events(self, result: 'EpisodeResult') -> List[str]:
+        """H6: the episode event, and for a candidate the emission event, each at most once.
+        H7: returns the event types that are in the log now (found there or written here);
+        an empty list when there is no telemetry."""
+        in_log: List[str] = []
         if not self.telemetry:
-            return
+            return in_log
         if not self.telemetry.has_logged('inner_episode', result.policy_id):
             self.telemetry.record_inner_episode(
                 model_type=result.model_type,
@@ -1292,6 +1322,7 @@
                 policy_id=result.policy_id,
                 **self._lane1_link(result),
                 **({'status': result.status} if result.status else {}))
+        in_log.append('inner_episode')
         if result.is_candidate:
             with open(self.config.candidate_output) as f:
                 cand = json.load(f)
@@ -1302,6 +1333,8 @@
                     model_type=cand.get('model_type'),
                     parameters=cand.get('parameters'),
                     source="selfplay")
+            in_log.append('policy_emission')
+        return in_log
 
     def _no_winner_result(self, episode_id: str, timestamp: str, policy_id: str, model_type: str,
                           cause: str, cause_code: str, nn_arm: Optional[Dict[str, Any]] = None,
@@ -1630,8 +1663,19 @@
             history_dir = Path(self.config.project_root) / "policy_history"
             history_dir.mkdir(exist_ok=True)
             archive_path = history_dir / f"{candidate.policy_id}.json"
-            with open(archive_path, 'w') as f:
-                json.dump(candidate_dict, f, indent=2)
+            # H7 (attack 4 P2): temp file and replace, so an interruption or a failed write never
+            # leaves a truncated copy; the temp file is removed on any failure.
+            archive_tmp = archive_path.with_name(archive_path.name + '.tmp')
+            try:
+                with open(archive_tmp, 'w') as f:
+                    json.dump(candidate_dict, f, indent=2)
+                os.replace(archive_tmp, archive_path)
+            except BaseException:
+                try:
+                    os.unlink(archive_tmp)
+                except OSError:
+                    pass
+                raise
             print(f"   📁 Archived to: {archive_path}")
         
         # Record policy emission in telemetry
--- a/modules/learning_telemetry.py
+++ b/modules/learning_telemetry.py
@@ -290,8 +290,13 @@
         # Policy tracking for entropy calculation
         self._policy_selections: deque = deque(maxlen=rolling_window)
 
-        # H6: events this process has logged, by (type, policy_id) (see _append_to_log)
-        self._logged_events: set = set()
+        # H6/H7: log events of this process by (type, policy_id) (see _append_to_log):
+        # key -> [state, offset]; state 'started' (the write began) or 'finished' (the line is
+        # written); offset = log size when the write began.
+        self._logged_events: Dict[Tuple[str, str], List[Any]] = {}
+        # H7: (type, policy_id) whose counters and buffers were updated, so they are updated at
+        # most once, whichever path (first call or the interruption recovery) writes the line.
+        self._counted_events: set = set()
         
         # Load existing state if available
         self._load_state()
@@ -374,32 +379,41 @@
                 # fitness and time stay out of the health buffers and the snapshot metrics.
                 self._append_to_log("inner_episode", record.to_dict())
                 return record
-            # Update buffers
-            self._episode_buffer.append(record)
-            self._fitness_buffer.append(fitness)
-            self._timing_buffer.append(training_time_ms)
-            self._episode_timestamps.append(now)
-            self._models_trained_total += 1
-            
-            if policy_id:
-                self._policy_selections.append(policy_id)
-            
-            # Track best
-            if fitness > self._current_best_fitness:
-                self._current_best_fitness = fitness
-                self._current_best_policy = policy_id
-            
-            # Append to log (append-only!)
-            self._append_to_log("inner_episode", record.to_dict())
-            
-            # Update latest snapshot
-            # H5 (B3-2): the entry is already logged, so a failed snapshot write must not fail
-            # the episode (that would log it a second time).
+            # H7 (attack 4 B3): the counters and buffers are updated at most once for an event,
+            # whichever call writes its line (see _count_once).
+            do_count = self._count_once("inner_episode", policy_id)
             try:
-                self._update_snapshot()
-            except Exception as snap_exc:
-                print(f"   telemetry: snapshot update failed ({snap_exc}); log entry kept")
-        
+                if do_count:
+                    # Update buffers
+                    self._episode_buffer.append(record)
+                    self._fitness_buffer.append(fitness)
+                    self._timing_buffer.append(training_time_ms)
+                    self._episode_timestamps.append(now)
+                    self._models_trained_total += 1
+
+                    if policy_id:
+                        self._policy_selections.append(policy_id)
+
+                    # Track best
+                    if fitness > self._current_best_fitness:
+                        self._current_best_fitness = fitness
+                        self._current_best_policy = policy_id
+
+                # Append to log (append-only!)
+                self._append_to_log("inner_episode", record.to_dict())
+
+                # Update latest snapshot
+                # H5 (B3-2): the entry is already logged, so a failed snapshot write must not fail
+                # the episode (that would log it a second time).
+                try:
+                    self._update_snapshot()
+                except Exception as snap_exc:
+                    print(f"   telemetry: snapshot update failed ({snap_exc}); log entry kept")
+            except Exception:
+                self._count_done("inner_episode", policy_id)
+                raise
+            self._count_done("inner_episode", policy_id)
+
         return record
     
     def record_policy_emission(
@@ -439,11 +453,19 @@
         )
         
         with self._lock:
-            self._policies_emitted_total += 1
-            
-            self._append_to_log("policy_emission", record.to_dict())
-            self._update_snapshot()
-        
+            # H7 (attack 4 B3): the counter at most once for this event (see _count_once).
+            do_count = self._count_once("policy_emission", policy_id)
+            try:
+                if do_count:
+                    self._policies_emitted_total += 1
+
+                self._append_to_log("policy_emission", record.to_dict())
+                self._update_snapshot()
+            except Exception:
+                self._count_done("policy_emission", policy_id)
+                raise
+            self._count_done("policy_emission", policy_id)
+
         return record
     
     def record_promotion(self, policy_id: str, fitness: Optional[float] = None) -> None:
@@ -620,23 +642,110 @@
             "pid": self.pid,
             "data": data
         }
-        # H6: (type, policy_id) is marked before the write, so an interruption (any BaseException)
-        # can never lead this process to log the same event a second time; an ordinary failure
-        # unmarks it, because then nothing was written.
+        # H6/H7: (type, policy_id) is marked 'started' (with the log size) before the write and
+        # 'finished' after it. An interruption in between leaves 'started'; has_logged then reads
+        # the log itself. An ordinary failure unmarks it, because then nothing was written.
         key = (record_type, data.get('policy_id')) if data.get('policy_id') else None
+        lead = ''
         if key is not None:
-            self._logged_events.add(key)
+            prior = self._logged_events.get(key)
+            if prior is not None and prior[0] == 'started':
+                # H7: a rewrite after an interrupted write: start from the earlier offset, and
+                # close a partial line that write may have left, so this line stands alone.
+                offset = prior[1]
+                if not self._log_ends_with_newline():
+                    lead = '\n'
+            else:
+                offset = self._log_size()
+            self._logged_events[key] = ['started', offset]
         try:
             with open(self.health_log_path, 'a') as f:
-                f.write(json.dumps(record) + '\n')
+                f.write(lead + json.dumps(record) + '\n')
         except Exception:
             if key is not None:
-                self._logged_events.discard(key)
+                self._logged_events.pop(key, None)
             raise
+        if key is not None:
+            self._logged_events[key] = ['finished', offset]
 
     def has_logged(self, record_type: str, policy_id: Optional[str]) -> bool:
-        """H6: True once this process started writing a (record_type, policy_id) log event."""
-        return bool(policy_id) and (record_type, policy_id) in self._logged_events
+        """H6/H7: True when the (record_type, policy_id) log event of this process is really in
+        the log. A write that finished is True; a write that started but did not finish (an
+        interruption) is decided from the log file: a complete line of this type and policy id,
+        from this process (pid and run_id), at or after the offset where that write began."""
+        if not policy_id:
+            return False
+        state = self._logged_events.get((record_type, policy_id))
+        if state is None:
+            return False
+        if state[0] == 'finished':
+            return True
+        if self._line_in_log(record_type, policy_id, state[1]):
+            state[0] = 'finished'
+            return True
+        return False
+
+    def _log_size(self) -> int:
+        """H7: the health log size now (0 when it does not exist or cannot be read)."""
+        try:
+            return os.path.getsize(self.health_log_path)
+        except OSError:
+            return 0
+
+    def _log_ends_with_newline(self) -> bool:
+        """H7: True when the health log is absent, empty or ends with a complete line."""
+        try:
+            with open(self.health_log_path, 'rb') as f:
+                f.seek(0, os.SEEK_END)
+                if f.tell() == 0:
+                    return True
+                f.seek(-1, os.SEEK_END)
+                return f.read(1) == b'\n'
+        except FileNotFoundError:
+            return True
+
+    def _line_in_log(self, record_type: str, policy_id: str, offset: int) -> bool:
+        """H7: a complete line (newline-ended, valid JSON) of this type and policy id from this
+        process at or after offset. A partial line does not count."""
+        try:
+            f = open(self.health_log_path, 'rb')
+        except FileNotFoundError:
+            return False
+        with f:
+            f.seek(offset)
+            for raw in f:
+                if not raw.endswith(b'\n'):
+                    continue
+                try:
+                    rec = json.loads(raw)
+                except ValueError:
+                    continue
+                if (isinstance(rec, dict) and rec.get('type') == record_type
+                        and rec.get('pid') == self.pid and rec.get('run_id') == self.run_id
+                        and isinstance(rec.get('data'), dict)
+                        and rec['data'].get('policy_id') == policy_id):
+                    return True
+        return False
+
+    def _count_once(self, record_type: str, policy_id: Optional[str]) -> bool:
+        """H7 (attack 4 B3): True when the caller should update the counters for this event now.
+        False when an earlier call for the same (type, policy_id) already updated them and was
+        interrupted before it ended (the key is still pending); the recovery then writes the log
+        line only. The key is pending from here until _count_done; a call that ends normally or
+        by an ordinary Exception clears it, so a policy id that repeats is counted each time."""
+        if not policy_id:
+            return True
+        key = (record_type, policy_id)
+        if key in self._counted_events:
+            return False
+        self._counted_events.add(key)
+        return True
+
+    def _count_done(self, record_type: str, policy_id: Optional[str]) -> None:
+        """H7: the recorder call for (type, policy_id) ended (normally or by an ordinary
+        Exception); its counters can no longer be applied twice by a recovery."""
+        if policy_id:
+            self._counted_events.discard((record_type, policy_id))
     
     def _update_snapshot(self) -> None:
         """
```
