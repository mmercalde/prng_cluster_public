BREAK: 1 (low likelihood in real use). WEAK: 3. NOTE: 3.

# ATTACK s90bx-attack on s90b-cd17-trend (CD-17 trend record), 2026-12-04

Attack agent, Team Alpha. I did not write the build. Build copied from
`/home/michael/.local/state/api-agents/worktrees/20261203-211756-s90b-cd17-trend` (base `f66b534`) with
`git diff HEAD | git apply` plus `tests/test_selfplay_trend_record.py` (cmp identical). Report under
attack: `READY_S90B_CD17_TREND_20261204.md`. Brief: `/home/michael/tfm_worktrees/_briefs/s90b.txt`.
Nothing committed, pushed or launched. No GPU, rig or draw history.

## Findings

| # | Class | Where | One line | Likelihood in real use |
|---|---|---|---|---|
| 1 | BREAK | `modules/learning_telemetry.py:525-526` (via `_append_to_log` `:693-694`) | A trend write cut short mid-line leaves a fragment; the next record (e.g. `inner_episode`) is glued to it and becomes unparseable, while `has_logged` still says True and the diagnostic says "NOT written" | Low: needs disk-full or a size limit mid-write, then space coming back |
| 2 | WEAK | `selfplay_orchestrator.py:1422`; `tests/test_selfplay_trend_record.py:260-304` | Mutant MX1 (call site catches `OSError` only) passes all 4 gates; no gate covers a non-OSError failure (TypeError from a non-JSON value, AttributeError) | Medium for a future regression; low for the current code |
| 3 | WEAK | `selfplay_orchestrator.py:1774`; test `:301-303` | Mutant MX5 (summary printed only when count > 1) passes all 4 gates; the summary is checked only at count 2, so a run with exactly one failed write can hide it | Medium for a regression |
| 4 | WEAK | test `:241`, `:322-378` | Mutant MX2 (an extra stderr line on every good write) passes all 4 gates; T04 compares stdout but not stderr against base, so the "default path unchanged" proof does not cover stderr | Low |
| 5 | NOTE | `modules/learning_telemetry.py:525` | Mutant MX3 (the `with self._lock` dropped) passes all gates; no concurrency gate. Single writer by design, so low value | Low |
| 6 | NOTE | `selfplay_orchestrator.py:587-591`, `:1408-1429` | There is no option. Telemetry is on whenever not dry-run, so on main's default path the health log gains one line per DEGRADING result. The brief's "option absent or off -> exactly as before" cannot hold literally; the report discloses it (open point 1, Beta Q4) | Certain whenever DEGRADING fires with telemetry on; intended |
| 7 | NOTE | `modules/learning_telemetry.py:498-500`; `selfplay_orchestrator.py:1418-1419`, `:1774-1775` | Beyond the literal brief: reserved-type guard, `recent_episodes` and `run_storage_id` in details, the summary count line. All disclosed as NEW inside CD-17 scope; none changes a decision | n/a |

## Claims re-checked (all reproduced)

- New suite: gates 4/4 PASS, mutants 14/14 KILLED (run side by side here; both forms of T03 ran, not root).
- `tests/test_hash_fields_b7_b9_b10_b11.py`: 7/7 gates, 41/41 mutants. `logs/s90bx_hash.log`
  sha256 `fc9762a51f533fe665a8dbbac06a8dbf3008fa2f6f089596d5efd5e420cb5234`.
- `tests/test_selfplay_nn.py all --parallel 12`, launched with SIGINT reset to default: 46/46 gates,
  59/59 mutants in one pass (the build needed two runs because of the `&` SIGINT trap).
  `logs/s90bx_selfplay_nn.log` sha256 `1423f338caf2fc48ca7ba4c90751b04e9298a202dc68f8fbee5820fea01319bf`.
- Every file:line in the report's "What changed" matches the code.
- `record_event` data has no top-level `policy_id` (`:521-524`), so `_append_to_log` key is None and
  `_logged_events` is untouched: true. `_lock` is a plain `threading.Lock` (`:267`) and `_append_to_log`
  does not take it: no deadlock.
- `best_round_ratio` is cast with `float()` (`inner_episode_trainer.py:1405`), so the details are JSON-safe
  on the real path; `episode` is set at `selfplay_orchestrator.py:762`, so `recent_episodes` is real data.
- Readers in the repo: `_load_state` reads only the snapshot (`modules/learning_telemetry.py:1007-1011`),
  `chapter_13_diagnostics.py:61` reads the snapshot. No repo reader of the JSONL breaks on a new type.

## Details

### 1. BREAK: a partial trend write corrupts the next record

`record_event` writes through `_append_to_log`, which opens the log in append mode and writes
`lead + json.dumps(record) + '\n'` (`modules/learning_telemetry.py:693-694`). A `lead` newline is added only
for a keyed record whose earlier write was marked `started` (`:683-687`). If the trend write is cut short
after some bytes reach the file, the fragment has no newline, and the next record of any type is appended to
the same line. On base `f66b534` this path wrote nothing (AttributeError before any write), so the build adds
a new way to lose a later record. The mechanism itself is old: any partial write in `_append_to_log` does it.

Reproduce (file-size limit = bytes so far + 40, SIGXFSZ ignored):

```
python3 -B docs/drafts/item6_v1/attack_s90bx/partial_write_probe.py
record_event raised: OSError [Errno 27] File too large
bytes added by the failed write: 40
parseable policy_ids: ['p0'] unparseable lines: 1
has_logged(inner_episode,p1) in this process: True
fresh reader _line_in_log(p1, 0): False
```

So: the call-site line would read "trend record NOT written" though 40 bytes were written; the `p1`
inner_episode record that follows is lost from the log; `has_logged` says True in-process, while a reader of
the file (the H7 rule, `_line_in_log`) finds nothing. Effect on hit rate: none directly (observe-only
telemetry), but the health log is the record Chapter 13 and WATCHER forensics read, and an episode record
goes missing without any line saying so. Fix in one line: on a failed write, end the log with a newline
before the next append (the `_log_ends_with_newline` check already exists) for every record, not only keyed
ones; or write one `os.write` of the whole line.

### 2. WEAK: no gate for a non-OSError failure

Mutant MX1 replaces `except Exception as e:` with `except OSError as e:` at `selfplay_orchestrator.py:1422`.
Result: T01-T04 all PASS. Every failure form in T03 is an OSError (directory, read-only file). A TypeError
(a value json cannot encode) or AttributeError (a telemetry object without the method, the pre-CD-17 state)
would then escape `_check_episode_training_trend` into the episode loop (`selfplay_orchestrator.py:745-769`).
The brief says a failed write is never silent and the run carries on; this is not gated. Fix: add a T03 form
with a non-encodable detail value or a telemetry stub lacking `record_event`.

### 3. WEAK: summary count checked only at 2

Mutant MX5: `if getattr(self, 'trend_record_failures', 0):` -> `... > 1:` at `selfplay_orchestrator.py:1774`.
All 4 gates PASS. T03 checks the summary at count 0 and at count 2 only (`tests/test_selfplay_trend_record.py:266`, `:301-303`). Fix:
check the summary after the first failure too.

### 4. WEAK: default-path proof ignores stderr

Mutant MX2 adds `print('      [DIAG] trend record written', file=sys.stderr)` after a good write. All 4 gates
PASS. T02 only checks that "ERROR" is absent from stderr (`:241`); T04's probe keeps stdout and drops stderr
(`:330`, `_err` discarded). The report's "all stdout identical" is true, but stderr on the good path is ungated. Fix:
compare stderr base vs build in T04 on a writable log.

### 5. NOTE: lock not gated

Mutant MX3 (`with self._lock:` -> `if True:` at `modules/learning_telemetry.py:525`) passes all gates. The
orchestrator is the single writer, so this matters only if `record_event` is later called from a thread.

### 6. NOTE: there is no off switch

`self.telemetry` is built whenever telemetry imports and the run is not dry-run
(`selfplay_orchestrator.py:587-591`). With the build, every DEGRADING result on such a run adds one
`training_quality_degrading` line, and a failed write adds one stderr line and a summary line. Dry-run and
no-telemetry runs are byte-identical to base (the block is under `if self.telemetry:`). This is the requested
behaviour and is disclosed (report open point 1; Beta R2 Q4). Whether it must sit behind a default-off
setting is the owner's call.

### 7. NOTE: additions beyond the literal brief

Reserved-type guard (`modules/learning_telemetry.py:498-500`, `:517-520`), `recent_episodes` and
`run_storage_id` in details (`selfplay_orchestrator.py:1418-1419`), and the summary line (`:1774-1775`).
None changes a selfplay decision; T04 shows all five trend results and stdout equal to base. The report
labels these NEW. No other file changed (`git diff --stat`: 2 files, 49+/4-).

## Attack artifacts (this worktree, uncommitted)

- `docs/drafts/item6_v1/attack_s90bx/mut_copy.py`: copy of the build's test with MX1-MX5 added
  (run: `PYTHONPATH=$W TR_CODE_ROOT=$W TR_MUTANT=MXn python3 -B docs/drafts/item6_v1/attack_s90bx/mut_copy.py`).
- `docs/drafts/item6_v1/attack_s90bx/MX1.out` .. `MX5.out`: per-gate results. MX1, MX2, MX3, MX5: 4 passed,
  0 failed (survived). MX4 (line written twice): T01, T02, T04 FAIL (killed).
- `docs/drafts/item6_v1/attack_s90bx/partial_write_probe.py`: finding 1 reproduction.
- `logs/s90bx_hash.log`, `logs/s90bx_selfplay_nn.log` (git-ignored; sha256 above).
