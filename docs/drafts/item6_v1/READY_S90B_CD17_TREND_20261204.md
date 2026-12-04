# READY: CD-17 selfplay trend record, observe-only, with a write-failure diagnostic (s90b-cd17-trend)

Team Alpha build agent, 2026-12-04 (worktree base `f66b534`). Nothing committed, pushed or launched.
No GPU, no rig, no real draw history: CPU fixtures and synthetic diagnostics only.

## Prior record

Searches run (scope: this worktree at `f66b534`, plus `origin/selfplay-nn`):

- `git grep -n "record_event\|_check_episode_training_trend\|training_quality_degrading" -- '*.py'`
- `git log --oneline -S record_event --all`
- `grep -n "CD-17" docs/TODO_CONSOLIDATED.md`
- `grep -n "^## " docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md`, then section 12 read
- `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md` section "Q4 - Landing the branch work" read
- `git show 1338194 --stat`; `git diff 41ad5091 1338194 -- modules/learning_telemetry.py selfplay_orchestrator.py`
  (41ad5091 = merge base of HEAD and 1338194)
- `git grep -ln "learning_telemetry\|selfplay_orchestrator" -- tests/` (suites that touch the two files)

Found:

| Record | What it says | Label |
|---|---|---|
| `selfplay_orchestrator.py:1407-1416` at `f66b534` | calls `self.telemetry.record_event(...)`; bare `except Exception: pass` | ALREADY RECORDED (task fact; TODO row CD-17) |
| `apply_s83_phase8a_diagnostics.py:774-802`, commit `87c5bf1` (S83 Phase 8A) | origin of the trend check and of the call to the missing method | ALREADY RECORDED |
| `docs/TODO_CONSOLIDATED.md:87` row CD-17 | OPEN; "rebuild the writer on main with an explicit write-failure diagnostic, observe-only (after-commit review); it lands with lane 3" | ALREADY RECORDED; this build answers it |
| `docs/TODO_CONSOLIDATED.md:63` item 6 row | lane 3 (LL-12, LL-13, LL-14, CD-17) branch-built, unlanded | ALREADY RECORDED |
| `RECONCILIATION_SELFPLAY_20261203.md` section 12, Q4 table | trend record: "Rebuild on main with an explicit write-failure diagnostic, observe-only"; review class after commit | ALREADY RECORDED; followed |
| Beta R2 Q4 (`X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:52`) | "The branch writer has no switch and main already attempts the write when telemetry is present, so a direct port changes the log in that case. Keep it observe-only and attach play/origin identity where available." | ALREADY RECORDED; see open point 1 |
| `1338194:modules/learning_telemetry.py:447-462`, `1338194:selfplay_orchestrator.py:1067-1080` | branch writer and branch diagnostic (stderr, not counted) | ALREADY RECORDED; rebuilt, not cherry-picked |

Every item this build raises: the method, the diagnostic and the counter are ALREADY RECORDED as owed
(CD-17). The reserved-type guard, the episode and run_storage_id fields in the record, and the summary
count line are NEW detail inside that recorded scope. Nothing CHANGES A RULING.

Not searched: the host, ser8 archives, the private repository, project files outside the repository,
`logs/e2e_session/` owner-ruling files (git-ignored, not present in this worktree).

## What changed

`modules/learning_telemetry.py` (class `LearningTelemetry`, the class behind `self.telemetry`,
`selfplay_orchestrator.py:589-592`):

- `:498-500` `RESERVED_RECORD_TYPES = ("inner_episode", "policy_emission", "promotion")`.
- `:502-527` new `record_event(event_type, details=None)`. Refuses an empty, non-string or reserved type
  (ValueError). Writes one JSONL line through the existing `_append_to_log` (`:662`ff), so the envelope
  and file are unchanged: `schema_version, type, run_id, host, pid, data`, file `learning_health.jsonl`.
  `data = {timestamp, details}`. No top-level `policy_id`, so the H6/H7 bookkeeping
  (`_logged_events`, `has_logged`) is never touched. No counter, buffer or snapshot update. A write
  error is not caught here; it propagates to the caller. Existing methods are unchanged.

`selfplay_orchestrator.py`:

- `:598-599` `self.trend_record_failures = 0` in `__init__`.
- `:1408-1429` call site in `_check_episode_training_trend`: the bare `except Exception: pass` is
  replaced. On any `Exception` the counter goes up by one and one stderr line is printed:
  `[DIAG] ERROR: trend record NOT written to <health_log_path>: <ErrorType>: <message> (trend write failures this run: N)`.
  The method still returns `'DEGRADING'`; nothing is raised. Details gain `recent_episodes` and
  `run_storage_id` (Beta Q4 "attach play/origin identity where available"; `run_id` is already in the
  envelope).
- `:1774-1775` `_print_summary` prints `Trend records NOT written (CD-17): N` only when N > 0.

No other selfplay decision reads the new line or the counter (observe-only). The STABLE,
WARNING_OVERFIT, CRITICAL_OVERFIT and None returns are untouched code.

`tests/test_selfplay_trend_record.py` (new, gate-and-mutant style of `tests/test_registry_diaglevel.py`;
sources executed in memory, mutants never written to disk).

## Tests

New suite, `CUDA_VISIBLE_DEVICES= python3 -B tests/test_selfplay_trend_record.py` then `--mutants`:

- **Gates 4/4 PASS** (T01 record_event unit; T02 call site writes; T03 write failure; T04 default
  unchanged vs pristine base). Wall about 7 s.
- **Mutants 14/14 KILLED** (MT01 method absent, MT02 silent except/pass restored, MT03 not counted,
  MT04 file not named, MT05 snapshot rewritten, MT06 reserved types accepted, MT07 failure changes the
  result, MT08 failure escapes, MT09 writer swallows its error, MT10 episode identity dropped, MT11
  counter moved, MT12 non-degrading result changed, MT13 summary count dropped, MT14 details dropped).
  Two mutants (MT04, MT13) first came back SURVIVED / FAILED OTHERWISE; the gate check and the mutant
  text were tightened and both are now KILLED.

Write failure (T03) is tested two ways: a directory in place of `learning_health.jsonl`
(IsADirectoryError) and a read-only `learning_health.jsonl` (PermissionError; skipped only as root).
Each: return `'DEGRADING'`, stdout identical to a writable run, exactly one stderr line naming the file
and the error, count 1 then 2, summary shows 2.

Existing suites that touch the two files, run side by side on separate cores:

- `tests/test_hash_fields_b7_b9_b10_b11.py --out data/cd17_hash_out`: **7/7 gates PASS, 41/41 mutants
  KILLED** (log `logs/cd17_hash.log`, sha256 `624b44a9...b2271744`).
- `tests/test_selfplay_nn.py all --parallel 12`: 40/46 gates, 53/59 mutants. The 6 red gates are the
  G-SIGINT gates, red because the run was launched with `&`, which sets SIGINT to ignored (known; the
  failure text is "the SIGINT ... did not interrupt the call site" / "exited 0 after a SIGINT"). Re-run
  of those 6 with SIGINT reset to default: **6/6 gates PASS, 6/6 mutants KILLED**
  (`logs/cd17_selfplay_nn_sigint.log`, sha256 `23f65c93...3a69919`; first run
  `logs/cd17_selfplay_nn.log`, sha256 `9a727bcd...dda737b5`). Combined: **46/46 gates, 59/59 mutants.**

Logs are in the worktree's git-ignored `logs/`; the suite output folders under `data/` were removed
after the runs so no untracked files remain.

## Default path unchanged (proof)

There is no new option: the task and Beta Q4 ask for the writer itself, and main already attempts the
write whenever telemetry is on (Beta Q4). Gate T04 runs one fixed probe twice in separate processes:
once with `selfplay_orchestrator.py` and `modules/learning_telemetry.py` taken from `git show f66b534:`
(pristine base, override `TR_BASE_REF`), once with the working tree. The probe builds a real
`SelfplayOrchestrator` with telemetry on, runs the trend check on short, stable, warning, critical
and degrading histories, then `record_inner_episode`, `record_policy_emission`, `record_promotion`.
Result: all 5 return values and all stdout identical; the base log's 3 lines equal the new log's lines
minus exactly one `training_quality_degrading` line; the snapshot identical (time fields dropped on
both sides). The only difference from the base is the event line the base meant to write and lost.
MT12 shows T04 catches a changed trend result.

## Open points

1. Beta Q4 notes a direct port "changes the log" when telemetry is on. This build adds no switch: the
   only change in the log is the new event line, which is the requested record. If the owner wants it
   behind a default-off setting, that is a small follow-up. Owner's call.
2. The diagnostic goes to stderr (as on the branch). Whether WATCHER or Chapter 13 should read the
   failure count is not decided; nothing reads it now.
3. No reader of `training_quality_degrading` lines exists (observe-only by design). Readers of the
   health log that assume only the three existing types were not searched for outside this repo
   (UNVERIFIED); in the repo, `_load_state` reads the snapshot only (`modules/learning_telemetry.py`
   `_load_state`) and `chapter_13_diagnostics.py:61` reads the snapshot file.
4. Review class: after commit, as telemetry (Beta Q4). No Beta relay was run by this agent.
5. Not in this build: the proposer (LL-14), the hit validator (LL-12), lineage (LL-13).

## Landing file list

```
$ git status --short
 M modules/learning_telemetry.py
 M selfplay_orchestrator.py
?? docs/drafts/item6_v1/READY_S90B_CD17_TREND_20261204.md
?? tests/test_selfplay_trend_record.py

$ git diff --stat
 modules/learning_telemetry.py | 33 ++++++++++++++++++++++++++++++++-
 selfplay_orchestrator.py      | 20 +++++++++++++++++---
 2 files changed, 49 insertions(+), 4 deletions(-)
```

Files to land: `modules/learning_telemetry.py`, `selfplay_orchestrator.py`,
`tests/test_selfplay_trend_record.py`, `docs/drafts/item6_v1/READY_S90B_CD17_TREND_20261204.md`.
None is in the owner-by-hand set. After landing, `docs/TODO_CONSOLIDATED.md:87` (row CD-17) can move
from OPEN to LANDED with the commit id; that edit is not made here.

## Fix pass 1 (task s90bf-fix, 2026-12-04, from attack s90bx)

Attack report: `/home/michael/.local/state/api-agents/worktrees/20261203-215034-s90bx-attack/docs/drafts/item6_v1/ATTACK_s90bx-attack_20261204.md`.
Fixed: #1 (BREAK), #2, #3, #4 (WEAK). Not fixed by instruction: #5, #6, #7 (open points below).
Nothing committed, pushed or launched. No GPU, rig, relay or draw history.

### Per finding

1. **BREAK, a write cut short glued the next record onto the fragment.**
   Change: `modules/learning_telemetry.py:689-698`. `_append_to_log` now checks every append, keyed
   or not: if the log does not end in a newline it writes `'\n'` first. The fragment stays one bad
   line that readers skip, and the next record parses. Before, only a keyed rewrite after an H7
   `started` mark did this. That special case is folded into the general check (comment
   `:683-684`). A log that cannot be read at the check is left to the `open()` below to report. The
   check comes after the H7 `started` mark. The first final run put it before the mark, and
   `tests/test_selfplay_nn.py` mutant M-H7-STARTED-TRUSTED then SURVIVED (`ran=False`): the
   G-SIGINT-LOGWRITE audit hook fires on the first health-log `open()` "after any mark the method
   makes", and the new read-open came before the mark (`logs/s90bf_selfplay_nn.run1.log`, sha256
   `aed15fd6...55723a2`). With the check moved after the mark, that mutant is KILLED.
   Diagnostic: `selfplay_orchestrator.py:1425-1426` now reads "trend record write failed, record
   missing or partly written, in <file>: <error>". The summary at `:1776` reads "Trend record writes
   failed (CD-17): N".
   Gate: new **T05** (`tests/test_selfplay_trend_record.py:435`), in three parts.
   (a) Healthy log: the base `f66b534` `_append_to_log` and the new one, called on the same object
   with the same five records (keyed and unkeyed), write **identical bytes**. This holds for an
   absent log and for a log that already ends in a complete line.
   (b) A fragment with no newline, then `record_inner_episode` and `record_event`: the fragment is
   exactly one bad line (`:472`), both records parse, and a fresh file reader (`_line_in_log`)
   finds p1.
   (c) A real cut-short write: `RLIMIT_FSIZE` set to the current size plus 40 and SIGXFSZ ignored,
   both restored in `finally`. `record_event` raises OSError after 40 bytes reach the file. The next
   inner_episode parses, and `has_logged` agrees with a file reader (`:505`).
   T05 fails on the pre-fix build: run against the attack worktree's copy with `TR_CODE_ROOT`, it
   gives "FAIL T05 fragment not kept as exactly one bad line", showing the glued line.
   Mutants: MT18 (old behaviour, no new line before an unkeyed or fresh write) KILLED; MT19 (new
   line always, so healthy bytes change) KILLED.
2. **WEAK, no gate for a failure that is not an OSError.** The code already caught `Exception`
   (`selfplay_orchestrator.py:1422`). Gate added to T03 (`tests/test_selfplay_trend_record.py:286`),
   with two new forms:
   - "no record_event": a telemetry object without the method gives AttributeError, the pre-CD-17
     state. The stub keeps `get_health_summary`, so the summary path still runs (`:308`).
   - "non-JSON detail": an episode value that json cannot encode gives TypeError (`:77`).
   Each form returns DEGRADING, raises nothing, gives one stderr line naming the file and the error
   type (`:327`), and counts 1 then 2. A later check on a writable log then writes normally, with no
   error line and the count unchanged (the run carries on). Attack mutant MX1 is MT15 (`except OSError`),
   KILLED.
3. **WEAK, summary checked only at count 2.** T03 now checks the summary after each failure, at
   count 1 and at count 2 (`:331`), for all four forms. Attack mutant MX5 is MT16 (`> 1`), KILLED.
4. **WEAK, default-path proof ignored stderr.** The T04 probe now records stderr for each of the
   five trend histories (`:373`) and compares it with base `f66b534` along with the result and
   stdout (`:408`). Attack mutant MX2 is MT17 (an extra stderr line on a good write), KILLED.

### Final counts (one run each, four suites side by side, `xargs -P 4` so SIGINT stays default)

- `tests/test_selfplay_trend_record.py`: **gates 5/5 PASS** (T01-T05), **mutants 19/19 KILLED**
  (MT01-MT14 as before, MT15-MT19 new). Logs: `logs/s90bf_trend_gates.log` sha256
  `e0fb73ff0d837b6d6ed11232edb0914316073acd0c2daa328668ae5776b5f9bb`; `logs/s90bf_trend_mutants.log`
  sha256 `3839f4d949096d1d748f800b326ead204771d624b2a1511e6b859f16deedc7bc`.
- `tests/test_hash_fields_b7_b9_b10_b11.py`: **7/7 gates PASS, 41/41 mutants KILLED**
  (`logs/s90bf_hash.log` sha256 `0e2866c9569e737531629cc4e6cda02f6130258a0d743197eef2aab550921aeb`).
- `tests/test_selfplay_nn.py all --parallel 8`: **46/46 gates PASS, 59/59 mutants KILLED**
  (`logs/s90bf_selfplay_nn.log` sha256 `40b865b2a73fc3cf9dbccea503a7016ae430f4b1f4facff67efa17c31e6730b5`).
- Run count: the suites ran twice. The first run (logs `*.run1.log`) had a T03 crash in my own test
  stub, which lacked `get_health_summary`, and the M-H7-STARTED-TRUSTED survivor described under #1.
  Both were fixed, and the four suites ran once more. The counts above are from that second run.
  Suite output folders under `data/` were removed afterwards.

### Not fixed (by instruction), open points

- **#5 NOTE, lock not gated** (`modules/learning_telemetry.py:525`, the `with self._lock` in
  `record_event`). The orchestrator is the only writer. A concurrency gate is worth adding only if
  `record_event` is ever called from a thread.
- **#6 NOTE, no off switch.** With telemetry on, every DEGRADING result adds one line to the health
  log. A default-off setting is the owner's call (see Open point 1 above, Beta R2 Q4).
- **#7 NOTE, additions beyond the literal brief:** the reserved-type guard, `recent_episodes` and
  `run_storage_id`, and the summary line. Each is disclosed above as NEW within CD-17 scope. None
  changes a decision.
- New in this pass: fix #1 changes `_append_to_log` for **every** record type, not only the trend
  record. On a healthy log the bytes are identical to base (T05a). On a log that ends in a fragment
  (from any earlier cut-short write, of any type), the next record now starts a new line where
  before it was glued on. Each append also does one extra small read (seek to the end, read one
  byte).

### Landing file list (updated)

```
$ git status --short
 M modules/learning_telemetry.py
 M selfplay_orchestrator.py
?? docs/drafts/item6_v1/READY_S90B_CD17_TREND_20261204.md
?? tests/test_selfplay_trend_record.py

$ git diff --stat
 modules/learning_telemetry.py | 50 +++++++++++++++++++++++++++++++++++++------
 selfplay_orchestrator.py      | 21 +++++++++++++++---
 2 files changed, 62 insertions(+), 9 deletions(-)
```

Files to land are unchanged: `modules/learning_telemetry.py`, `selfplay_orchestrator.py`,
`tests/test_selfplay_trend_record.py` (581 lines),
`docs/drafts/item6_v1/READY_S90B_CD17_TREND_20261204.md`. None is in the owner-by-hand set.
