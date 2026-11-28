# READY: H6 code, Beta R3 Q2 interruption class (selfplay NN, item 3 lane 1) - 2026-11-28

Code agent, Team Alpha. Base: main 33f21ea plus landing set v5 (`/home/michael/tfm_worktrees/_land_item3_v5`), copied
byte for byte. sha256 prefixes checked before any edit, all matched: selfplay_orchestrator.py 40f18dd57d09,
modules/learning_telemetry.py a147cc9b3427, tests/test_selfplay_nn.py 62e35561c3fd, tests/test_ll8_attribution_cycle.py
a0fd3853bf57, tests/test_registry_ll_register.py 732089abd6aa, train_single_trial.py 37cb744c7a03.
Edited: `selfplay_orchestrator.py` and `modules/learning_telemetry.py` only. No commit, no push, no pipeline, no WATCHER,
no relay, no GPU (CUDA_VISIBLE_DEVICES="" on every python command). No .py file under `data/`.

## Prior record

- Searches: none of my own beyond reading the inputs the lead named. Read `CLAUDE.md`;
  `/home/michael/distributed_prng_analysis/docs/exchange/from_beta/X-SELFPLAY-NN_R3_BETA_REVIEW.md` (Q2, items 1 to 3);
  `/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_item3_no_beta_r4_20261128.txt`;
  `docs/drafts/selfplay_nn_v2/ATTACK3_SELFPLAY_NN_20261128.md` (raise-point table, `:120-136`);
  `docs/drafts/selfplay_nn_v2/READY_H5GATE_SELFPLAY_NN_20261128.md`. (The R3 review and the ruling live in the main
  tree, not in this worktree.)
- Found: the owner ruling decides this pass (fix all R3 findings in one pass, fresh-copy proof, no Beta R4). R3 Q2
  records the three reproductions. Attack 3 records the permanent record-write failure case (`:126-136`).
- Items: the Q2 interruption fix is `ALREADY RECORDED` (R3 Q2, ruled by the owner). Two more points of the same class
  found by the harness (SIGINT at the end-of-run write, SIGINT between the candidate replace and the flag) are `NEW`
  in detail but inside the Q2 class. The M-H5-NO-BASEEXC anchor consequence (below) is `NEW`. Nothing changes a ruling.
- Not searched: the host, ser8 archives, the private repository, project files outside the repository. The other R3
  items (Q4 LL-8 keyword import, Q4 registry W3 keys, Finding 1 attribution) are other lanes of H6, not this task.

## What was wrong (one class)

On v5, publication of an opted-in episode had three writers: the per-episode record write, the episode telemetry
event inside `_run_episode`, and the candidate file plus its emission event. Each recovery decision in `run()` keyed
off one local flag (`appended`). A KeyboardInterrupt or SystemExit raised between writers left them out of step:

1. the record was not rewritten once `appended` was set, so an episode already in memory and in telemetry was missing
   from the JSON (R3 item 1);
2. a result that existed but was not yet appended was replaced by an `episode_exception` record, and its telemetry
   event was written a second time with the opposite status (R3 item 2);
3. `is_candidate` reaches disk only at the next record write, so any interruption after the candidate file left the
   record saying false (R3 item 3; also the end-of-run write).

## The fix (one publication rule)

- `selfplay_orchestrator.py:837`: `_run_episode` marks the result in flight (`self._episode_in_flight`) as soon as
  training returns; `run()` clears it at the top of each episode (`:734`).
- `selfplay_orchestrator.py:784-788`: the BaseException clause calls `_publish_on_interrupt` whether or not the
  episode was appended, then re-raises (bare `raise`, the original object). `:790-796`: the end-of-run write gets the
  same treatment for a non-Exception; an ordinary Exception there propagates as on v5.
- `selfplay_orchestrator.py:1223-1261` `_publish_on_interrupt`: one attempt, never raises.
  No result yet: the H5 `episode_exception` path, unchanged. A result exists: it is kept (appended if absent) and never
  replaced; then three steps, each in its own `except Exception` (printed, next step runs): candidate flag, record
  write (run_finished false), telemetry. A second interruption during the attempt is caught as BaseException, printed,
  ends the attempt; the caller then re-raises the ORIGINAL signal.
- `selfplay_orchestrator.py:1263-1275` `_sync_candidate_flag`: `is_candidate` follows the candidate file on disk (same
  policy id AND same run_storage_id, so a file left by an earlier invocation with a reused `--run-id` never counts).
- `selfplay_orchestrator.py:1277-1304` `_publish_missing_events`: logs the episode event and, for a candidate, the
  emission event (arguments read back from the candidate file on disk) only if `telemetry.has_logged` is false.
- `modules/learning_telemetry.py:620-639`: `_append_to_log` marks `(type, policy_id)` BEFORE the write and unmarks it
  only on an ordinary Exception; `has_logged()` reads the mark. So within one process an event is written at most once:
  a later failure or recovery cannot add a second, contradicting event for the same policy id. `:292-294` the set.
- Ordinary Exceptions: unchanged. The `except Exception` clause (`:777-783`) still calls `_record_raised_episode` only
  when not appended (H4), the snapshot Exception catch (H5, `learning_telemetry.py:396-401`) is untouched, and
  `_publish_on_interrupt` runs only for non-Exception BaseException.
- Trees-only default: every new call sits behind `_lane1_details_wanted()`. On the default path the only new
  statements are the in-flight attribute assignments and the telemetry mark set; neither changes output (control
  below: byte-equal on disk to v5 at every point).

## Publication points (NN opted in; one SIGINT in episode 2 of 2, both episodes emit; harness `data/h6/harness.py.txt`)

"Consistent" = record holds ep1 and ep2 (ep2 as its trained result), run_finished false; ep2 has exactly one
inner_episode event and it agrees with the record; is_candidate is true exactly when the candidate file is ep2's;
an ep2 candidate has exactly one emission event; KeyboardInterrupt re-raised (exit -2).

| # | Point (signal delivered at) | file:line (H6) | v5 leaves on disk | H6 leaves on disk |
|---|---|---|---|---|
| 1 | record write: entry of `_write_episode_record` after append | `selfplay_orchestrator.py:739`, `:1488` | record = ep1 only (and ep1 is_candidate false although the file is ep1's); telemetry has ep2 complete. INCONSISTENT | record ep1 (is_candidate true) + ep2 complete; 1 event. CONSISTENT |
| 2 | record replace: before `os.replace` of episode_record.json (R3 item 1) | `:1505` | record = ep1 only; new bytes left in `episode_record.json.tmp`; telemetry ep2 complete. INCONSISTENT | record ep1 + ep2; .tmp replaced by the recovery write. CONSISTENT |
| 3 | inner_episode event: entry of `_append_to_log('inner_episode')` | `learning_telemetry.py:393`, `:620` | ep2 replaced by no_winner/episode_exception although training finished; 1 event, incomplete. INCONSISTENT with the trained result | ep2 kept as trained (complete); its 1 event logged by the recovery. CONSISTENT |
| 4 | snapshot after the inner_episode event (R3 item 2) | `learning_telemetry.py:399` | 2 events for ep2: complete, then incomplete; record says episode_exception. INCONSISTENT | 1 event (complete), record complete. CONSISTENT |
| 5 | candidate write: before `os.replace` of the candidate | `selfplay_orchestrator.py:1622` | candidate file still ep1's, record ep2 is_candidate false; `learned_policy_candidate.tmp` left. CONSISTENT | same, plus ep1's flag; `learned_policy_candidate.tmp` still left (see Limits). CONSISTENT |
| 6 | flag set: after the candidate `os.replace`, before `is_candidate = True` | `:1622-1625` | candidate = ep2, record is_candidate false, 0 emission events. INCONSISTENT | record is_candidate true (from disk); 1 emission event logged by the recovery. CONSISTENT |
| 7 | emission event: entry of `record_policy_emission` (R3 item 3) | `:1639` | candidate = ep2, record false, 0 emission events. INCONSISTENT | is_candidate true; 1 emission event. CONSISTENT |
| 8 | emission snapshot: `_update_snapshot` after the emission event | `learning_telemetry.py:445` | candidate = ep2, 1 emission event, record false. INCONSISTENT | is_candidate true, 1 emission event (no second). CONSISTENT |
| 9 | end-of-run write: before `os.replace` with complete=True | `selfplay_orchestrator.py:791`, `:1505` | last per-episode record (ep2 is_candidate false, written before the emission); .tmp left. INCONSISTENT | record rewritten with run_finished false and ep2 true; no .tmp. CONSISTENT |
| 10 | control: in training (`_run_inner_episode`), before a result exists (H5 path) | `:831-836` | ep2 no_winner/episode_exception, 1 incomplete event. CONSISTENT | unchanged. CONSISTENT |

Not a separate point: the policy_history archive write (`:1633-1634`) sits between 6 and 7; a signal there behaves as 6
for the record, candidate and events (the archive copy itself is not re-made; see Limits).

## Harness results

`data/h6/harness.py.txt` (kept as .txt). Each point in its own child process; real `os.kill(os.getpid(), SIGINT)`,
one signal, writable storage, real run loop, record writer, telemetry and candidate code; synthetic training results
(fitness 0.9; the trainer is replaced, nothing here is evidence about hit rate).

- Before (v5 code, this worktree before the edit), `data/h6/before.log`: **2 of 10 CONSISTENT** (points 5 and 10);
  8 INCONSISTENT (points 1, 2, 3, 4, 6, 7, 8, 9). R3 items 1, 2, 3 reproduced exactly as Beta reported (points 2, 4, 7).
- After (H6), `data/h6/after.log`: **10 of 10 CONSISTENT**, KeyboardInterrupt re-raised in all 10 (exit -2), each
  child printed `Episode 2: interrupted (KeyboardInterrupt); published ['candidate flag', 'record', 'telemetry'],
  run_finished false` (point 9: `End of run: ...`).
- Trees-only default control (`model_types` lightgbm, xgboost, catboost, no lane-1 option), v5 vs H6, points none,
  inner_event, inner_snapshot, flag_set, emit_event, emit_snapshot, end_write plus the NN no-signal run:
  `data/h6/ctl_compare.log`. **8 of 8 equal** in exit code, telemetry events (timestamps dropped), episode record
  (absent on the default, as on v5), file list. Candidate and stdout differ only in the scratch folder name
  (`ctl_v5` vs `ctl_h6`), checked by diff. The default still leaves v5's partial states at these points, by design
  (the task: do not change the default path). end_write does not fire on the default (no record is written there).
- Variants: `data/h6/variants.log`, points inner_snapshot and flag_set each.
  - SystemExit(7) raised in place, no publish failure: both CONSISTENT on disk (the harness flags only "no
    KeyboardInterrupt", as expected); exit 7, so the original SystemExit is what leaves.
  - Record write in the publish attempt blocked (OSError), SIGINT and SystemExit: printed `Episode 2: interrupted;
    could not publish the record: ...`; the telemetry step still ran (flag_set: 1 emission event); the record stays as
    it was before the signal (ep2 absent at inner_snapshot, is_candidate false at flag_set), as expected for a
    failed write; original re-raised (exit -2 / 7).
  - Second SIGINT during the publish attempt: printed `publication on interruption stopped (KeyboardInterrupt: );
    done: ['candidate flag']`; the attempt ends; with SystemExit(7) as the first, exit is 7, so the ORIGINAL is
    re-raised, not the second signal.

## Suite

One run, `CUDA_VISIBLE_DEVICES="" python3 -u -B tests/test_selfplay_nn.py all`, log `data/h6/suite_full.log:95`,
summary `data/selfplay_nn_v2_tests/run_20261128_083828/summary.json`:

`RESULT gates 40 passed, 0 failed, 0 skipped of 40 (skipped: none); mutants 52 killed, 1 not killed, 0 skipped of 53; wall 561s`

The one not killed is M-H5-NO-BASEEXC, `ANCHOR_MISSING (anchor occurs 0 times in selfplay_orchestrator.py)`
(`data/h6/suite_full.log:93`), applied=False. It is the expected consequence of this fix (see Limits): the mutant's
anchor is the v5 clause text that H6 replaces. All 40 gates, including G-INTERRUPT, G-EMIT-FLAG, G-TELEMETRY-DOWN,
G-EPISODE-RAISE and G-DEFAULT, pass on the H6 code. The suite's exit status is 1 while that mutant stays unmatched
(`tests/test_selfplay_nn.py:3479`); the tee'd shell exit 0 is tee's. **The suite owner needs to point the M-H5-NO-BASEEXC
anchor at `self._publish_on_interrupt(results, episode_num, e)` (`selfplay_orchestrator.py:787`) before the fresh-copy
proof**, or the proof will show 52/53. Not done here: the test file is outside this task's edit scope.

## Limits (measured or by reading; none closes anything)

- A signal inside `open()`/`write()` of a log event: the event is already marked, so it is never written twice; the
  line may be absent or partial. By reading `learning_telemetry.py:626-635`; not reproduced (window is inside one
  write call). Chosen over the reverse order because a duplicate is the contradiction R3 asked to remove.
- `learned_policy_candidate.tmp` is left at point 5, as on v5 (the record and the candidate agree). Not removed by the
  recovery: deleting files during Ctrl-C was not asked for.
- The policy_history archive (`selfplay_orchestrator.py:1629-1635`) is not re-made by the recovery; a signal before it
  leaves the candidate and record consistent but no archive copy. Not reproduced.
- A second interruption during the publish attempt ends the attempt (what was not yet written stays as it was) and
  the original signal is re-raised; a persistent record-write failure is printed and the telemetry step still runs
  (Attack 3 `:126-136` already records the permanent-failure case).
- SystemExit has no signal; the variant raises it in place at the same points.
- Mutant M-H5-NO-BASEEXC (`tests/test_selfplay_nn.py:3264-3269`) quotes the v5 BaseException clause text
  (`if self._lane1_details_wanted() and not appended:` / `_record_raised_episode(...)` / `raise`), which H6 replaces
  with `self._publish_on_interrupt(results, episode_num, e)` (`selfplay_orchestrator.py:786-787`). The test file is
  outside this task's edit scope; it needs an anchor update by the suite owner. The mutant's intent (the clause no
  longer records) maps onto that one call line.

## Diff (unified, against `_land_item3_v5`; full copy `data/h6/h6.diff`)

```diff
--- a/selfplay_orchestrator.py
+++ b/selfplay_orchestrator.py
@@ -586,6 +586,8 @@
         self.episodes_completed = 0
         self.best_fitness = -float('inf')
         self.best_episode: Optional[EpisodeResult] = None
+        # H6: the result of the episode now being published (set once training returned)
+        self._episode_in_flight: Optional[EpisodeResult] = None
         
         # Phase 9B.2: Policy tracking
         self.active_policy: Optional[Dict] = None
@@ -729,6 +731,7 @@
             print(f"{'─'*50}")
             
             appended = False  # H4
+            self._episode_in_flight = None  # H6
             try:
                 result = self._run_episode(episode_num)
                 results.append(result)
@@ -779,12 +782,18 @@
                 continue
             except BaseException as e:
                 # H5 (B3-3): Ctrl-C or SystemExit in an opted-in episode is recorded
-                # (run_finished false), then the run stops as asked.
-                if self._lane1_details_wanted() and not appended:
-                    self._record_raised_episode(results, episode_num, e)
+                # (run_finished false), then the run stops as asked. H6: at any point.
+                if self._lane1_details_wanted():
+                    self._publish_on_interrupt(results, episode_num, e)
                 raise
         
-        self._write_episode_record(results, complete=True)   # F1
+        try:
+            self._write_episode_record(results, complete=True)   # F1
+        except BaseException as e:
+            # H6: an interrupted end-of-run write; ordinary exceptions propagate as before.
+            if not isinstance(e, Exception) and self._lane1_details_wanted():
+                self._publish_on_interrupt(results, None, e)
+            raise
         if self._lane1_details_wanted() and self.episode_record_path and not self.dry_run:
             print(f"📝 Episode record: {self.episode_record_path}")
 
@@ -825,6 +834,7 @@
             survivors_path=survivors_path,
             episode_num=episode_num
         )
+        self._episode_in_flight = result  # H6: a result exists from here on
         
         # Step 3: Record telemetry (single writer model)
         if self.telemetry:
@@ -1210,6 +1220,89 @@
         except Exception as tel_exc:
             print(f"   Episode {episode_num}: could not write telemetry: {tel_exc}")
 
+    def _publish_on_interrupt(self, results: List['EpisodeResult'], episode_num: Optional[int],
+                              exc: BaseException) -> None:
+        """H6 (Beta R3 Q2): a KeyboardInterrupt or SystemExit while an opted-in episode is run or
+        published. One attempt to publish what is in memory, with run_finished false; the caller
+        re-raises the original signal. Never raises: an ordinary failure of one step is printed and
+        the next step still runs; a second interruption is printed and ends the attempt.
+          - no result yet (training did not return): the H5 episode_exception record.
+          - a result exists: it is kept (added to the list if not there yet), never replaced.
+            Its is_candidate follows the candidate file on disk; the episode record is written;
+            the episode event and the emission event are logged only if this process has not
+            started logging them (telemetry.has_logged), so no event is logged twice."""
+        label = f"Episode {episode_num}" if episode_num is not None else "End of run"
+        steps_done: List[str] = []
+        try:
+            result = self._episode_in_flight
+            if result is None:
+                if episode_num is not None:
+                    self._record_raised_episode(results, episode_num, exc)
+                    steps_done.append('episode_exception record')
+                else:
+                    self._write_episode_record(results, complete=False)
+                    steps_done.append('record')
+                return
+            if not any(r is result for r in results):
+                results.append(result)
+            for name, step in (('candidate flag', lambda: self._sync_candidate_flag(result)),
+                               ('record', lambda: self._write_episode_record(results, complete=False)),
+                               ('telemetry', lambda: self._publish_missing_events(result))):
+                try:
+                    step()
+                    steps_done.append(name)
+                except Exception as step_exc:
+                    print(f"   {label}: interrupted; could not publish the {name}: {step_exc}")
+        except BaseException as again:
+            print(f"   {label}: publication on interruption stopped "
+                  f"({type(again).__name__}: {again}); done: {steps_done}")
+            return
+        print(f"   {label}: interrupted ({type(exc).__name__}); published {steps_done}, "
+              f"run_finished false")
+
+    def _sync_candidate_flag(self, result: 'EpisodeResult') -> None:
+        """H6: is_candidate is true exactly when the candidate file on disk is this result's
+        (same policy id and run storage id), whatever step the interruption hit."""
+        if result.is_candidate:
+            return
+        path = Path(self.config.candidate_output)
+        if not path.is_file():
+            return
+        with open(path) as f:
+            cand = json.load(f)
+        if (cand.get('policy_id') == (result.policy_id or f"policy_{result.episode_id}")
+                and cand.get('run_storage_id') == self.run_storage_id):
+            result.is_candidate = True
+
+    def _publish_missing_events(self, result: 'EpisodeResult') -> None:
+        """H6: the episode event, and for a candidate the emission event, each at most once."""
+        if not self.telemetry:
+            return
+        if not self.telemetry.has_logged('inner_episode', result.policy_id):
+            self.telemetry.record_inner_episode(
+                model_type=result.model_type,
+                training_time_ms=result.training_time_ms,
+                fitness=result.fitness,
+                val_r2=result.val_r2,
+                val_mae=result.val_mae,
+                fold_std=result.fold_std,
+                train_val_gap=result.train_val_gap,
+                survivor_count=result.survivor_count,
+                feature_count=result.feature_count,
+                policy_id=result.policy_id,
+                **self._lane1_link(result),
+                **({'status': result.status} if result.status else {}))
+        if result.is_candidate:
+            with open(self.config.candidate_output) as f:
+                cand = json.load(f)
+            if not self.telemetry.has_logged('policy_emission', cand.get('policy_id')):
+                self.telemetry.record_policy_emission(
+                    policy_id=cand.get('policy_id'),
+                    fitness=cand.get('fitness'),
+                    model_type=cand.get('model_type'),
+                    parameters=cand.get('parameters'),
+                    source="selfplay")
+
     def _no_winner_result(self, episode_id: str, timestamp: str, policy_id: str, model_type: str,
                           cause: str, cause_code: str, nn_arm: Optional[Dict[str, Any]] = None,
                           training_time_ms: float = 0.0, survivor_count: int = 0,
--- a/modules/learning_telemetry.py
+++ b/modules/learning_telemetry.py
@@ -289,6 +289,9 @@
         
         # Policy tracking for entropy calculation
         self._policy_selections: deque = deque(maxlen=rolling_window)
+
+        # H6: events this process has logged, by (type, policy_id) (see _append_to_log)
+        self._logged_events: set = set()
         
         # Load existing state if available
         self._load_state()
@@ -617,8 +620,23 @@
             "pid": self.pid,
             "data": data
         }
-        with open(self.health_log_path, 'a') as f:
-            f.write(json.dumps(record) + '\n')
+        # H6: (type, policy_id) is marked before the write, so an interruption (any BaseException)
+        # can never lead this process to log the same event a second time; an ordinary failure
+        # unmarks it, because then nothing was written.
+        key = (record_type, data.get('policy_id')) if data.get('policy_id') else None
+        if key is not None:
+            self._logged_events.add(key)
+        try:
+            with open(self.health_log_path, 'a') as f:
+                f.write(json.dumps(record) + '\n')
+        except Exception:
+            if key is not None:
+                self._logged_events.discard(key)
+            raise
+
+    def has_logged(self, record_type: str, policy_id: Optional[str]) -> bool:
+        """H6: True once this process started writing a (record_type, policy_id) log event."""
+        return bool(policy_id) and (record_type, policy_id) in self._logged_events
     
     def _update_snapshot(self) -> None:
         """
```

## sha256

```
f167bb4b80ce35dfe72b82711ba03e84a6b747d279daf6e70d48b305d7ddca13  selfplay_orchestrator.py
e869f8592219de0c1f811f04292d1ca5643a6a576ac48d16fdf15a8b21835bde  modules/learning_telemetry.py
8077d47d51dd171cb4d437cb1d4804843227aa20d6a9c03c520e5a6aaf169a70  data/h6/harness.py.txt
```
