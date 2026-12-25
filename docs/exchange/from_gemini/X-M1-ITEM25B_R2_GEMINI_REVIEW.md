# X-M1-ITEM25B · R2 · GEMINI REVIEW

Filed by `scripts/gemini_relay.py` from Gemini's answer, unedited below the line. Not binding; holds nothing (owner ruling, 2026-11-26).

- Reviewer: Gemini `gemini-4-hydrogen-xhigh`, Antigravity CLI, mode `plan`, read-only on a copy
- Date: 2026-12-24 16:01 PST
- Request: `docs/exchange/to_gemini/X-M1-ITEM25B_R2_ALPHA_REVIEW_REQUEST_person_answers.md` (sha256 `4f9eb67fcc5a3ffc974a24b20a635ccfdb287bc1f8f5c37704130fba163fb2fa`)
- Copy reviewed: working tree at HEAD `f6f5ec32b38e78d76aea1ea6ba46aae39496a81b` with 13 uncommitted or untracked entries, 4968 files; left out: `docs/exchange/from_beta/`, `docs/exchange/from_gemini/`, `docs/exchange/LEDGER.md`, `docs/exchange/DEFERRED.md`, `docs/exchange/GEMINI_LEDGER.md`
- Owner approval (from the request): Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- Run: conversation `efc884a5-bf32-4bc6-9520-fe364162eb9e`, 593 s, tokens 577025, commands run 17, denied actions 0
- Copy changed during the run: no

---

## 1. Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | OBJECTION | THEORETICAL — WATCHER can still start a retrain after a person's answer via a newer grade timestamp on a drawless answer, a stream change, or a `LEGACY_PENDING` authority gap, all of which require `trigger_approver.retrain` at `watcher` and item 26 rather than the shipped `person` setting. |
| Q2 | OBJECTION | THEORETICAL — Item 26's written hand-over carries no grade or ingestion timestamp (causing any drawless answer to refuse every later draw), normal dataset regrades and rebuilds advance `graded_at_utc`, and `LEGACY_PENDING` runs `_person_prevention` with an empty grade dict, though none acts under shipped `person`. |
| Q3 | OBJECTION | THEORETICAL — A damaged `pending_approval.json` slot holds the start but emits zero owner notices and logs an error on every scan, which only acts once `trigger_approver.retrain` is set to `watcher`. |
| Q4 | SUGGESTION | — |
| Q5 | SUGGESTION | — |
| Q6 | OBJECTION | THEORETICAL — The submitted approver implements the three checks (`answer_draw is None`, slot read before archive, and failing on damaged archive files), so the test gaps for `k08`, `m12`, and `m13` only fail to catch future regressions under `watcher`. |

## 2. Reasoning

No tests or programs were run in this session; all conclusions below come from reading the source files and `docs/drafts/item25b_gemini_r2_20261224/delta_since_r1.diff` (with `docs/drafts/item25b_gemini_r2_20261224/package_lm25.diff` for context).

### Q1

Under the shipped setting `watcher_policies.json:201-203` (`"trigger_approver": {"retrain": "person"}`), WATCHER starts no retrain (`agents/watcher_dispatch.py:495-502`, `agents/watcher_trigger_approval.py:891-893,913`). Under `watcher`, `_person_prevention` (`agents/watcher_trigger_approval.py:205-243`) checks `retrain_history.json` (`:210-214`), `pending_approval.json` (`:217-220`), and `watcher_requests/archive/pending_approval_*.json` (`:222-234`, matching `agents/watcher_agent.py:5182-5215` UTC naive timestamps via `_answer_time(..., archive=True)` at `agents/watcher_trigger_approval.py:157-160`). It runs at `_decide` (`:679-686`), before `"intent"` (`:749-756`), after `"intent"` (`:779-785`), and in `ApprovalStepHook.intent` before the first child (`:650-654`, `:800-802`). WATCHER can still start that draw's retrain on these paths:

1. **Drawless answer defeated when `when < graded_at` (recorded as `l109a` BREAK 1, expanded here):**
   - *What goes wrong:* When `watcher_store_holds_request()` (`chapter_13_triggers.py:90-100`) is `False` (store absent or holds no active request/approval) or `chapter_13_orchestrator.py:600-605` runs unsealed, the person's answer has no `draw` (absent or `null` via `chapter_13_triggers.py:575-579,699-702,922-925`). `_matching_answer` drops that answer whenever `graded_at is not None and when < graded_at` (`agents/watcher_trigger_approval.py:200`). In addition to a rebuilt grade file or clock rollback (`docs/drafts/item25b_gemini_r2_20261224/ATTACK_l109a.md:45`), `grade_key` (`pool_contract.py:1570-1577`) includes `grading_dataset_sha256`, so regrading the same draw under a newer dataset version writes a fresh `graded_at_utc` (`pool_contract.py:2015-2026`) and fires `counted_due_new = True` (`chapter_13_diagnostics.py:296-306,412`), causing `when < graded_at`. Rejection of an unsealed/legacy trigger before first sealed grading of that draw has the same effect.
   - *Concrete input:* Under `person` with no active WATCHER store, reject `2030-01-01:midday` (`timestamp = 2030-01-01T12:00:00+00:00`, no `draw`), then grade/regrade `2030-01-01:midday` under a new `grading_dataset_sha256` at `2030-01-01T13:00:00Z` and switch to `watcher`.
   - *Confidence:* High.
   - *Smallest fix (in words):* Bind the draw on `pending_approval.json` and `retrain_history.json` whenever sealed grading data is present regardless of WATCHER store state, and do not discard a drawless rejection based solely on a later `graded_at_utc` on the same draw without preserving earliest draw/grade identity across dataset versions.
2. **Same draw under a changed `stream_id` (recorded as `l109a` GAP 4):**
   - *What goes wrong:* `person_draw` (`agents/watcher_trigger_approval.py:111-115`) couples `draw_id` to `stream_id` (`digest([normpath(dataset_pointer), normpath(sealed_ledger), primary_arm])` at `:72-74`). `_matching_answer` returns `None` when `answer_draw != draw` (`:188`), ignoring a rejection of that `draw_id` if the arm or either path changed.
   - *Concrete input:* Reject `2030-01-01:midday` with `stream_id` from `primary_arm="a"`, then switch `primary_arm="b"` and issue a WATCHER request for `2030-01-01:midday`.
   - *Confidence:* High.
   - *Smallest fix (in words):* Match person answers by `draw_id` alone (or match `draw_id` when the stream changed while preserving `stream_id` as secondary context).
3. **`LEGACY_PENDING` evaluated with `grade = {}` (new defect — see Q2 & Q4):**
   - *What goes wrong:* `_reason` (`agents/watcher_trigger_approval.py:608`) returns `"LEGACY_PENDING"` before checking `snapshot is None` (`:618`) or `MISMATCH_*` (`:623-624`), so `_decide` (`:676-686`) can call `_person_prevention` with `grade = {}` (`graded_at = None`), letting an old drawless answer falsely refuse a newer draw. Conversely, inside `_launch`'s `prevention()` (`:732-746`), `_legacy_pending` is not re-checked, leaving a window if `pending_approval.json` is written after `_reason` and `watcher_agent.py --approve` runs `run_pipeline` (`agents/watcher_agent.py:5636-5673` leaves `status == "pending"` until `_archive_pending_approval` at `:5207-5209`).
   - *Concrete input:* Under `watcher`, a kept approval for `2030-01-05:midday` while `pending_approval.json` is `"pending"` and `snapshot` is `None` (or at `2030-01-06:midday`), with a 2029 drawless rejection in `retrain_history.json`.
   - *Confidence:* High.
   - *Smallest fix (in words):* In `_decide`, evaluate `_person_prevention` on `LEGACY_PENDING` only when `snapshot` is available and matches `binding` (after checking `snapshot` and `MISMATCH_*`), and check `_legacy_pending` inside `_launch`'s `prevention()`.
4. **Already-recorded limits:**
   - Plain `python3` without `pydantic` crashes once `watcher_trigger_approvals/` exists (`chapter_13_triggers.py:98,308,576,692,1164` imports `agents/__init__.py:34`) before recording any answer (`l101a` GAP 2).
   - `retrain_history.json` truncates to `[-100:]` (`chapter_13_triggers.py:931`), evicting an old rejection after 100 later answers once `pending_approval.json` is reused (`l101a` GAP 6).
   - Post-first-look/Step-5/Step-6 windows: `ApprovalStepHook.intent` sets `self.first = False` (`agents/watcher_trigger_approval.py:650-654`), so an answer arriving after Step 3's pre-`Popen` read (`agents/watcher_agent.py:3808,3822`) does not stop Step 3, 5, or 6 (`l101a` section 2; `l109a` section 3). Also `chapter_13_triggers.py --execute` leaves no answer (`l101a` GAP 5), a long-lived manager overwrites history on non-`learning_loop` triggers (`chapter_13_triggers.py:922-927`, `l101a` NIT 2), and overwriting `pending_approval.json` between WATCHER's history read and slot read misses an unrecorded slot answer (`agents/watcher_trigger_approval.py:210-220`, `l101a` NIT 1).
   - Note on the advisor's five-point pre-switch-on list (`docs/exchange/to_gemini/X-M1-ITEM25B_R2_ALPHA_REVIEW_REQUEST_person_answers.md:156-160`): Points (2)–(5) (BREAK 1, GAP 2, GAP 4, and `k08`/`m12`/`m13`) cannot be closed in `agents/watcher_retrain_grade.py` alone; item 26's build brief must authorize edits to `agents/watcher_trigger_approval.py` and `tests/test_watcher_trigger_approval.py`.

### Q2

A drawless answer (`answer_draw is None` at `agents/watcher_trigger_approval.py:200`) is compared against `graded_at = _grading_time(grade)` (`:164-170`):
- `_grading_time` tries `"graded_at_utc"` then `"ingested_at"` using `_answer_time(..., archive=False)` (`:150-161`), requiring a timezone-aware ISO-8601 string (`"Z"` or offset). If neither field is present and valid, `_grading_time` returns `None`.
- The answer's timestamp `when` comes from `rejected_at` or `approved_at` (`slot=True`) or `timestamp` (`slot=False`), parsed by `_answer_time(..., archive=archive)` (`:196-198`), where `archive=True` attaches UTC to naive timestamps written by `agents/watcher_agent.py:5194`.
- `grade` is constructed in `_decide` (`agents/watcher_trigger_approval.py:676-678`) as `dict(snapshot["grades"][-1], **snapshot["current"])` only when `snapshot is not None` and `person_draw(binding) == person_draw(snapshot["current"])`, then passed to `_person_prevention` at `:680` and to `_launch(..., grade)` at `:692,726`, and checked at `:744` (`prevention()`). `read_authority` (`:88-96`) returns `None` today because `agents.watcher_retrain_grade` does not exist.

Two defects plus one new check-order defect affect this measurement:

1. **Item 26 hand-over supplies no timestamp (recorded as `l109a` GAP 1):**
   - *What goes wrong:* `docs/drafts/item25_gemini_r1_20261224/READY_lg25.md:34-44` ("Item 26 handoff") lists only the 7 `EVIDENCE` and 5 `REFERENCES` fields and omits `graded_at_utc` and `ingested_at`. `_grading_time(grade)` returns `None`, so `:200` is never true and any single drawless answer refuses every later draw forever (`PERSON_REJECTED_DRAW` / `PERSON_RETRAIN_APPROVED`).
   - *Concrete input:* An item 26 provider matching `READY_lg25.md` (`current` and `grades` lacking `graded_at_utc` and `ingested_at`) plus one 2029 drawless rejection in `retrain_history.json` and a new 2030 draw request.
   - *Confidence:* High.
   - *Smallest fix (in words):* Add `graded_at_utc` (and fallback `ingested_at`) to item 26's contract and require a usable timestamp in `_verified_snapshot` (or distinguish missing grade time from a matched answer).
2. **Grade time can move later than a drawless answer (recorded as `l109a` BREAK 1, plus new dataset-version regrade cause):**
   - *What goes wrong:* Beyond a lost/rebuilt `pool_grades.jsonl` or clock rollback (`docs/drafts/item25b_gemini_r2_20261224/ATTACK_l109a.md:45`), `grade_key` (`pool_contract.py:1570-1577`) includes `grading_dataset_sha256`, so regrading the same draw under a new dataset version stamps a newer `graded_at_utc` (`pool_contract.py:2015-2026`) and fires `counted_due_new = True` (`chapter_13_diagnostics.py:296-306,412`), making `when < graded_at` at `agents/watcher_trigger_approval.py:200`. Conversely, `when >= graded_at` causes false refusals on another draw graded in the same run, a future-dated answer, or a long `watcher_agent.py --approve` whose `approved_at` (`agents/watcher_agent.py:5194`) is recorded at pipeline end (`l109a` GAP 3).
   - *Concrete input:* Regrade an already-rejected draw under a new `grading_dataset_sha256` after a drawless rejection, or run `watcher_agent.py --approve` across a newly graded draw.
   - *Confidence:* High.
   - *Smallest fix (in words):* Record draw identity on person requests whenever sealed data exists, record `--approve` start time at invocation, and close BREAK 1 in `agents/watcher_trigger_approval.py` before switching to `watcher`.
3. **`LEGACY_PENDING` reaches `_person_prevention` with `grade = {}` (new defect):**
   - *What goes wrong:* Because `_reason` returns `"LEGACY_PENDING"` (`agents/watcher_trigger_approval.py:608`) before checking `snapshot is None` (`:618`) or `MISMATCH_*` (`:623-624`), `_decide` (`:676-686`) runs `_person_prevention` with `grade = {}` (`graded_at = None`), letting any historical drawless answer permanently refuse a waiting request or close a kept approval.
   - *Concrete input:* Keep an approval for `2030-01-05:midday` (`graded_at_utc` in 2030), place a `"pending"` request in `pending_approval.json` and a 2029 drawless rejection in `retrain_history.json`, and run `process()` while `read_authority` returns `None`.
   - *Confidence:* High.
   - *Smallest fix (in words):* Do not enter `_person_prevention` for `LEGACY_PENDING` when `grade` is empty (`snapshot is None` or mismatched); defer on `AUTHORITY_UNAVAILABLE` or close on `MISMATCH_*` first. (This belongs as a sixth pre-switch-on item on row B225 alongside `l109a` GAP 3's `--approve` start-time issue and `l101a` GAP 2.)

### Q3

- **Damaged answer** (`retrain_history.json`, readable `pending_approval.json` with non-pending status, or `watcher_requests/archive/pending_approval_*.json`): `_person_prevention` (`agents/watcher_trigger_approval.py:205-243`) catches `(OSError, ValueError, TypeError, RecursionError)` at `:235`, calls `_notice_person_unavailable(state, path)` (`:401-408`), and returns `PERSON_UNAVAILABLE`. The start **is held in every case**: at `_decide` (`:682-685`, returning `RETRY_DEFERRED`), before intent (`:748-754`, returning `RETRY_DEFERRED`), after intent (`:779-781`, calling `defer()` to roll back `launch` and `approved_at_draw`), and before the first child (`:651,798-799`, calling `defer()`). `notice_once` (`:393-398`) deduplicates on `code`, `path`, `version` (`[st_ino, st_mtime_ns, st_ctime_ns, st_size]` at `:403-404`), and `action`, so **the person is told once** per unchanged file (except recorded `l109a` NIT 1: if another valid answer rewrites `retrain_history.json` atomically while an old damaged line stays, `version` changes and emits a new notice).
- **Damaged slot** (`pending_approval.json` cut JSON, empty, wrong JSON type, deep JSON, unreadable, directory, symlink, or FIFO): `_legacy_pending` (`agents/watcher_trigger_approval.py:103-108`), invoked at `process` (`:927`) and `_reason` (`:608`), calls `_person_record` (`:140-147`). Because `_person_record` only catches `FileNotFoundError`, any `S_ISREG` failure, `OSError`, or `read_object` `ValueError` (including `RecursionError` converted at `:45-46`) propagates uncaught to the outer catch in `process` (`:948-949`), logging `"Trigger approval store or evidence unavailable: %s"` and returning `"APPROVAL_UNAVAILABLE"` (or `0` on scan). The start **is held in every case** (even a FIFO does not hang because `:142` checks `S_ISREG` before reading), **but the person is NOT told once**: zero owner notices are written to `state["notices"]`, and the error log repeats on every scan (recorded as `l109a` GAP 2).
  - *Concrete input:* Under `watcher`, write `"{"` (or `mkdir`) at `pending_approval.json` and call `process()`.
  - *Confidence:* High.
  - *Smallest fix (in words):* Handle `_person_record` failures on `pending_approval.json` in `process`/`_reason` using `_notice_person_unavailable` and `RETRY_DEFERRED` (with `len(state["notices"]) != count` publish) rather than letting `_legacy_pending` escape to the outer catch.

### Q4

On a retry of a kept approval (`launch.outcome == "approved"`, `resume = True` at `agents/watcher_trigger_approval.py:668`), the request passes every check that the first try had to pass:
- `process` (`:887-949`): acquires the claim even when the policy no longer selects `watcher` (`:891` via `has_kept` at `:878-884`, `agents/watcher_dispatch.py:495-498`), reads and digests the policy (`:896-900`), closes any kept row whose `policy_sha256` changed via `_close_kept(..., "POLICY_CHANGED")` (`:904-910`), runs `_reconcile` (`:917`, closing previous-boot kept rows as `INTERRUPTED_BEFORE_HANDOFF` at `:542-548` while keeping current-boot rows), runs `_verified_snapshot` and `_track` (`:918-923`), and unions kept `request_path`s into `paths` (`:930-931`).
- `_process_request` (`:817-867`): matches `kept` (`:818-827`) and closes it on file edit (`REQUEST_CHANGED`, `:834-835`), deletion (`REQUEST_MISSING`, `:840-842`), or non-object/bad JSON/non-regular file (`REQUEST_INVALID`, `:848-850`), while deferring on transient `OSError` (`REQUEST_UNAVAILABLE`, `:845-847`).
- `_decide` (`:664-692`): invokes `_reason` with `{k: row for k, row in decisions.items() if k != key}` (`:674`), checking every request/receipt/boot/synthetic/evaluation/legacy-pending/halt/busy/blocker/cap/snapshot/evidence/streak/dedup/cooldown condition (`:569-637`) without flagging the kept row against itself, then checks `_person_prevention` (`:679-686`), and re-enters `_launch` (`:692`) with full `prevention()` checks.

Differences between first try and retry (all intentional except item 3):
1. `LEGACY_PENDING` and `LAUNCH_UNRESOLVED` (`:688`) return `RETRY_DEFERRED` on retry instead of permanently refusing (`:694,717` on first try), and `RETRYABLE` waits preserve `launch.outcome == "approved"` without adding notices (`:688-689`).
2. `POLICY_CHANGED` on a kept row (`_close_kept`, `:413-415`) charges `approved_at_draw = len(limits["draws"])`, tested at `tests/test_watcher_trigger_approval.py:1656-1686`.
3. As noted in Q2, because `_reason` checks `_legacy_pending` (`:608`) before `AUTHORITY_UNAVAILABLE` (`:618`) and `MISMATCH_*` (`:623-624`), a retry encountering `LEGACY_PENDING` while `snapshot` is `None` or mismatched checks `_person_prevention` with `grade = {}` instead of deferring or closing with `MISMATCH_*`. Also, `tests/test_watcher_trigger_approval.py:1689-1739` tests 9 terminal revalidation cases on retry (`newer`, `cap`, `request-missing`, `request-changed`, `receipt-missing`, `receipt-changed`, `receipt-invalid`, `cooldown`, `duplicate`) and `:1742-1770` tests 4 temporary wait cases (`halt`, `busy`, `receipt-io`, `policy-io`), leaving `LAUNCH_UNRESOLVED` / `CHILD_RUNNING` blocker deferral on retry untested.

### Q5

Beyond the 10 named missing-state cases (`READY_lm25.md` point 5; `ATTACK_l109a.md` section 7) and the 6 queue/dry-run/policy-resolution differences from R1 (`ATTACK_l109a.md` section 7 & 9), the copy differs from main under `person` (`watcher_policies.json:201-203`) in the following ways:

1. **`agents/watcher_dispatch.py:495-498` unconditionally imports `agents.watcher_trigger_approval` under `person`:**
   - *What goes wrong:* On main, `_trigger_approval` returned before importing `agents.watcher_trigger_approval` when `select_trigger_approver(...) != "watcher"`. Now `from agents import watcher_trigger_approval as approval` and `approval.has_kept(Path.cwd())` (`agents/watcher_trigger_approval.py:878-884`) execute on every `_scan_watcher_requests` and `learning_loop`/`pipeline_rerun` queue file under `person`, loading `watcher_trigger_approval`, `watcher_loop`, and `pool_contract`. If a kept approval (`launch.outcome == "approved"`) sits in `watcher_trigger_approvals/state.json` under `person`, `has_kept` returns `True` and `approval.process` acquires `claim.lock`, reads `watcher_policies.json`, and closes the kept approval as `"POLICY_CHANGED"` (`:904-913`, charging `approved_at_draw`) — or if `watcher_policies.json` is unreadable/missing, acquires `claim.lock` and returns `off` (`:896-900`).
   - *Concrete input:* With `watcher_policies.json` at `person`, place a kept `launch.outcome == "approved"` row in `watcher_trigger_approvals/state.json` and call `_scan_watcher_requests`.
   - *Confidence:* High.
   - *Smallest fix (in words):* In `_trigger_approval`, avoid importing `agents.watcher_trigger_approval` when `(Path.cwd() / "watcher_trigger_approvals" / "state.json")` does not exist, and document kept-approval closure under `person`.
2. **Any store state holding a request/approval/error (not only the 10 missing-state cases) changes Chapter 13 `person` files and imports:**
   - *What goes wrong:* Whenever `watcher_trigger_approvals/` holds any `requests/*.json`, a `pending`/`approved`/`intent`/`attention` row, a non-regular `state.json`, or an unreadable/non-existent `lstat()` error (`agents/watcher_trigger_approval.py:118-138`, `chapter_13_triggers.py:90-100`), Chapter 13 under `person` adds `"draw"` (`{stream_id, draw_id}` or `null`), writes `pending_approval.json` and `retrain_history.json` atomically via `agents.watcher_loop.write_bytes_atomic` (`chapter_13_triggers.py:307-310,691-695`), reloads `retrain_history.json` before append (`:926-927`), and in `chapter_13_triggers.py:1139-1168` (`--evaluate --request-approval`) sets `manager.trigger_approval_context` without deleting it afterwards (unlike `chapter_13_orchestrator.py:617-618`). Also, as recorded in `l101a` GAP 2, merely having an empty `watcher_trigger_approvals/` directory (or `claim.lock` only) makes `watcher_store_holds_request()` import `agents.watcher_trigger_approval` (`chapter_13_triggers.py:98` -> `agents/__init__.py:34` -> `pydantic`), crashing plain `python3 chapter_13_triggers.py --approve`/`--reject`/`--request-approval` without `pydantic`.
   - *Concrete input:* Under `person`, leave a `pending` row in `watcher_trigger_approvals/state.json` (or an empty `watcher_trigger_approvals/` directory with plain `python3`) and run `chapter_13_triggers.py --reject` or `chapter_13_orchestrator.py --once --pool-source sealed`.
   - *Confidence:* High.
   - *Smallest fix (in words):* Have `watcher_store_holds_request` check store state without importing `agents/__init__.py` (or isolate `holds_request_or_approval`/`write_bytes_atomic` from `pydantic`), delete `trigger_approval_context` in a `finally` block in `chapter_13_triggers.py:main`, and document store-holding differences alongside the 10 cases.
3. **`_record_trigger` drops `"draw"` if the WATCHER store hold clears before `--approve`/`--reject` (new defect):**
   - *What goes wrong:* `request_approval` writes `request["draw"]` when `watcher_store_holds_request()` is `True` (`chapter_13_triggers.py:575-579`), while `_record_trigger` (`:922-928`) sets `store_holds = ... and watcher_store_holds_request()`, sets `durable = "draw" in request or store_holds`, and gates `row["draw"] = request.get("draw")` on `if store_holds:` instead of `if durable:`. If the WATCHER store hold clears between `request_approval` and `--approve`/`--reject`, `retrain_history.json` drops `"draw"`.
   - *Concrete input:* Write `pending_approval.json` with `"draw": {"stream_id": "primary", "draw_id": "2030-01-01:midday"}` while `watcher_trigger_approvals/` holds a pending row, remove/close the WATCHER row, and call `manager.reject_request()`.
   - *Confidence:* High.
   - *Smallest fix (in words):* Gate `row["draw"] = request.get("draw")` at `chapter_13_triggers.py:924` on `if durable:` instead of `if store_holds:`.

### Q6

No — the tests in `tests/test_watcher_trigger_approval.py` do **not** hold `k08` on the new comparison, `m12`, or `m13` (confirming `docs/drafts/item25b_gemini_r2_20261224/ATTACK_l109a.md` section 11):

1. **`k08` on the new comparison (`agents/watcher_trigger_approval.py:200`):**
   - *What goes wrong:* Removing `answer_draw is None and` at `:200` (`if graded_at is not None and when < graded_at: return None`) ignores an exact-draw rejection whenever `when < graded_at`. Every exact-draw test with a non-None `graded_at` in `tests/test_watcher_trigger_approval.py` uses `when >= graded_at` — specifically `test_person_answer_uses_grade_time_and_recovers[exact-older]` (`:2456,2494-2501`) sets `graded_at_utc = "2000-01-01T00:00:00Z"` and `timestamp = "2010-01-01T00:00:00+00:00"`, while `test_cli_archive_prevents_repeat` (`:2378`) and `test_legacy_pending_during_switch_and_busy_retry` (`:605`) use `graded_at_utc = "2000-..."` against current `utcnow()`.
   - *Concrete input:* Remove `answer_draw is None and` at `agents/watcher_trigger_approval.py:200`; all 232 tests in `tests/test_watcher_trigger_approval.py` still pass by inspection.
   - *Confidence:* High.
   - *Smallest fix (in words):* Add a case (or change `exact-older`) with matching `"draw"`, `graded_at_utc = "2020-01-01T00:00:00Z"`, and `timestamp = "2010-01-01T00:00:00+00:00"`, asserting WATCHER still refuses with `PERSON_REJECTED_DRAW`.
2. **`m12` — archive read before slot (`agents/watcher_trigger_approval.py:217-234`):**
   - *What goes wrong:* If `_person_prevention` iterates `watcher_requests/archive` before reading `pending_approval.json`, a `watcher_agent.py --approve` finishing (`agents/watcher_agent.py:5207-5209`) between the archive scan and the slot read leaves both reads empty and allows a second retrain. No test simulates archiving between those two reads (`test_person_rejection_durable_during_final_look` at `:2342-2372` writes to `pending_approval.json` during the `retrain_history.json` read without archiving, and `test_cli_archive_prevents_repeat` at `:2375-2433` completes `--approve` before `rig.scan()`).
   - *Concrete input:* Swap `:222-234` ahead of `:217-220` in `agents/watcher_trigger_approval.py`; all 232 tests still pass by inspection.
   - *Confidence:* High.
   - *Smallest fix (in words):* Add a hook test around `Path.iterdir` (or `_person_record` on `pending_approval.json`) that runs `_archive_pending_approval` during `_person_prevention` and asserts `PERSON_RETRAIN_APPROVED`.
3. **`m13` — damaged archive file skipped (`agents/watcher_trigger_approval.py:229-238`):**
   - *What goes wrong:* Wrapping `_person_record(path)` / `_matching_answer(...)` inside the archive loop in `try/except: continue` silently skips a truncated or corrupt `watcher_requests/archive/pending_approval_*.json` and lets WATCHER start a retrain. All damaged-answer tests (`test_person_draw_history_matching` at `:2015-2023`, `test_person_unreadable_at_child_retries` at `:2319-2339`, and `test_person_answer_uses_grade_time_and_recovers` `[cut]`/`[naive]` at `:2510-2519`) damage `retrain_history.json` only, never `watcher_requests/archive/pending_approval_*.json`.
   - *Concrete input:* Catch `(OSError, ValueError, TypeError, RecursionError)` with `continue` inside the archive loop (`agents/watcher_trigger_approval.py:231-234`); all 232 tests still pass by inspection.
   - *Confidence:* High.
   - *Smallest fix (in words):* Add damaged/naive-time `watcher_requests/archive/pending_approval_x.json` cases (and damaged non-pending `pending_approval.json`) asserting `PERSON_ANSWER_UNAVAILABLE`, zero calls, and single owner notice.

## 3. Non-vacuity

Scope of the work under review: `docs/drafts/item25b_gemini_r2_20261224/delta_since_r1.diff` (123 newly added/expanded test cases bringing `tests/test_watcher_trigger_approval.py` from 109 to 232 cases, plus 8 modified existing tests and the new runtime gates/comparisons). Test counts are verified by reading `tests/test_watcher_trigger_approval.py`; no test was executed in this session.

### Tests modified or added since R1 (`tests/test_watcher_trigger_approval.py`)

| Lines | Test | Compares | Items |
|---|---|---|---|
| `:249-275` | `test_stop_after_approval` | Deferral on halt after approval (`outcome == "approved"`, `streak == 0`, `approved_at_draw is None`, `rig.calls == []`), then unlink recovery (`scan == 1`, `["steps_3_5_6"]`) | 2 |
| `:318-357` | `test_interrupted_launch_reconciliation` | Same-boot `"approval"` retries to `"COMPLETED"` (`["steps_3_5_6"]`), vs `"intent"`/`"live"`/`"ended"` returning `"ALREADY_DECIDED"` (`"attention"`/`"intent"`/`"interrupted"`) and subsequent blocker reasons | 4 |
| `:515-602` | `test_real_dispatch_step_order_and_child_journal` | Real `run_step`/`_run_step_streaming` over `[None, "popen", "first-policy", "later-policy"]`: `scanned`, `attempted` argv, `launch` outcome/reason, `limits`, `notices`, journal event rows (`intent`, `started`, `ended`, `launch_failed`), `argv` digests, `rc == 0`, retry `scan` | 4 |
| `:605-624` | `test_legacy_pending_during_switch_and_busy_retry` | `LEGACY_PENDING` -> `approve_request()` -> `RUN_BUSY` -> `not rig.calls` and `"PERSON_RETRAIN_APPROVED"` with `graded_at_utc="2000-..."` | 1 |
| `:925-949` | `test_dispatch_stop_has_durable_reason` | `"start"` defers (`outcome == "approved"`, `approved_at_draw is None`) vs `"between"` (`reason == "HALTED_BETWEEN_STEPS"`) | 2 |
| `:1033-1064` | `test_unreadable_bound_file_does_not_block_later_request` | Added `read_hits == [bad.resolve()]` for `"unreadable"`, ensuring `PermissionError` actually ran before `"ELIGIBLE"` | 4 |
| `:1214-1234` | `test_orchestrator_uses_configured_policy_after_chdir` | Added `not hasattr(manager, "trigger_approval_context")` inside `request_approval`, closing R1's O5 assertion gap | 1 |
| `:1264-1294` | `test_dispatch_handoff_rereads_program_policy` | Added `launch.outcome == "prevented"`, `notices == ["POLICY_CHANGED"]`, `approved_at_draw == 1`, `streak == 0` for `switch_after_intent` | 2 |
| `:1296-1374` | `test_policy_unavailable_at_handoff_retries` | 10 policy damage forms at handoff: 2 scans returning `0`, unchanged decision/request/limits, 1 `POLICY_UNAVAILABLE` notice + log, then scan `1` completing | 10 |
| `:1377-1408` | `test_deep_policy_digest_unavailable_at_handoff` | `RecursionError` in `digest(policy)` at handoff returns `"POLICY_UNAVAILABLE"`, keeps `approved_at_draw is None`, recovers to `"COMPLETED"` | 1 |
| `:1411-1474` | `test_policy_unavailable_restart_after_store_write` | `SIGKILL` after 5 store write phases (`initial`, `marker`, `tracked`, `approved`, `notice`): exit `-SIGKILL`, `0` on retry under unavailability, notice count (`boundary != "notice"`), recovery to `completed` | 5 |
| `:1491-1499` | `test_orchestrator_omitted_policy_wiring` | Omitted policy path resolves to program sibling across `orchestrator`, `acceptance`, `manager` | 3 |
| `:1502-1505` | `test_manager_omitted_policy_uses_program` | `Chapter13TriggerManager()` omitted policy resolves to program sibling | 1 |
| `:1508-1519` | `test_chapter_cli_omitted_policy` | CLI `--reject` without `--policies` on `chapter_13_triggers` and `chapter_13_orchestrator` writes `"rejected"` | 2 |
| `:1522-1534` | `test_manual_commands_reread_configured_policy` | Explicit `policies_path` (`person`) beats foreign `cwd` (`watcher`) for `approve` and `reject` | 2 |
| `:1537-1551` | `test_outer_recursion_error_releases_claim` | `RecursionError` in `_verified_snapshot` returns `"APPROVAL_UNAVAILABLE"`, logs message, releases claim for `"COMPLETED"` | 1 |
| `:1554-1577` | `test_policy_unavailable_after_intent_restores_previous_cooldown` | Policy removal after `"intent"` returns `"POLICY_UNAVAILABLE"`, restores `approved_at_draw == 1` and `"approved"` launch, recovers to `approved_at_draw == 4` | 1 |
| `:1580-1604` | `test_policy_restored_on_very_next_scan` | Truncated policy yields scan `0` / `"approved"`, immediate restore yields scan `1` / `"completed"` with same `approval_id` | 1 |
| `:1607-1630` | `test_handoff_restart_after_launch_write` | `SIGKILL` after `"intent"` vs `"completed"` save: `rig.process == "ALREADY_DECIDED"`, outcome `"attention"` vs `"completed"`, `approved_at_draw == 1` | 2 |
| `:1656-1686` | `test_retry_readable_policy_change_closes_approval` | 6 policy changes (`person`, `unknown`, `empty`, `limits`, `test`, `watcher`): 40 scans `== 0`, `"POLICY_CHANGED"`, `approved_at_draw == 1`, single notice/log | 6 |
| `:1689-1739` | `test_retry_terminal_revalidation_closes_approval` | 9 terminal retry conditions (`newer`, `cap`, `request-missing`, `request-changed`, `receipt-missing`, `receipt-changed`, `receipt-invalid`, `cooldown`, `duplicate`): `outcome == "prevented"`, exact `reason`, notices, `approved_at_draw`, scan `0` | 9 |
| `:1742-1770` | `test_retry_temporary_checks_wait_before_handoff` | 4 temporary checks (`halt`, `busy`, `receipt-io`, `policy-io`): asserts `_launch` not called while active, then scan `1` completes | 4 |
| `:1773-1838` | `test_retry_end_row_and_notice_survive_restart` | `SIGKILL` (`before`, `after`) and `three-watchers` concurrency across `policy`/`request` closures: child exits, notice uniqueness, 40 scans `== 0` | 6 |
| `:1841-1861` | `test_retry_policy_unavailable_notice_is_per_request` | 2 requests each receive their own `POLICY_UNAVAILABLE` notice keyed by `approval_id` | 1 |
| `:1864-1885` | `test_retry_deferral_stops_scan_before_second_request` | `POLICY_UNAVAILABLE` on `first` breaks scan loop so `second` creates no decision (`len(records()) == 1`) | 1 |
| `:1888-1896` | `test_retry_approved_row_from_earlier_boot_is_reconciled` | Kept row from different `boot_id` closes as `INTERRUPTED_BEFORE_HANDOFF` | 1 |
| `:1899-1929` | `test_retry_handoff_first_read_can_close_without_intent` | Policy edit seen on first handoff read closes as `"REFUSED"` (`POLICY_CHANGED`) with `writes == ["prevented"]` (no intent saved) | 1 |
| `:1945-1970` | `test_same_draw_person_answer` | `kept`/`waiting` x `reject`/`approve` across changed `cycle_id`/`grade_id`: 40 scans, 1 notice, `draw` in slot and history | 4 |
| `:1973-1992` | `test_person_draw_field_store_boundary` | `absent`, `claim-only`, `unreadable`, `request` store states: presence of `"draw"` and `root.exists()` | 4 |
| `:1995-2032` | `test_person_draw_history_matching` | 9 history variants (`old`, `other-stream`, `other-session`, `current`, `other-action`, `other-steps`, `bad-json`, `bad-shape`, `rejected-after-approved`): calls/refusals, `PERSON_ANSWER_UNAVAILABLE` single notice and recovery | 9 |
| `:2035-2082` | `test_person_rejection_at_start_boundary` | Rejection at `after-intent`, `first-child`, `after-first-look`: `dispatch_entered`, `launched`, `PERSON_REJECTED_DRAW`, `approved_at_draw is None` | 3 |
| `:2085-2135` | `test_person_rejection_two_process_orders` | Pipe-synchronized 2-process fork (`person` first vs `watcher` first): exits `[0, 0]`, 40 scans `== 0`, `starts.exists()`, notice count | 2 |
| `:2138-2196` | `test_person_answer_survives_durable_cut` | `SIGKILL` `before`/`after` 6 atomic write phases (`request`, `rejected`, `approved`, `completed`, `history`, `closed`): 40 scans `== 0`, `prevented`, 1 notice | 12 |
| `:2199-2229` | `test_person_rejection_three_watchers_restart` | 3 concurrent WATCHER processes after rejection: exits `[0, 0, 0]`, 40 scans `== 0`, `not starts.exists()`, `PERSON_REJECTED_DRAW`, 1 notice | 1 |
| `:2232-2285` | `test_never_watcher_person_files_match_item25` | Fixed-clock byte-for-byte comparison of `pending_approval.json`, `retrain_history.json`, `get_status()`, and no store dir for `approve`/`reject` | 2 |
| `:2288-2303` | `test_person_draw_when_only_a_watcher_row_remains` | After unlinking request file, remaining `pending`/`approved` row still makes `holds_request_or_approval` True and binds `draw` | 2 |
| `:2306-2316` | `test_person_orchestrator_propagates_sealed_draw_existing_store` | Orchestrator in `person` with active store writes sealed `stream_id` and `draw_id` into `pending_approval.json` | 1 |
| `:2319-2339` | `test_person_unreadable_at_child_retries` | Corrupt `retrain_history.json` at first child rolls back `intent` and `approved_at_draw`, recovers to `scan == 1` | 1 |
| `:2342-2372` | `test_person_rejection_durable_during_final_look` | Rejection reaching `pending_approval.json` after `retrain_history.json` read blocks first child (`PERSON_REJECTED_DRAW`) | 1 |
| `:2375-2433` | `test_cli_archive_prevents_repeat` | `kept` (2) x `(switch_before, bound, success)` (4): `watcher_agent.py --approve` writes `completed_by_cli`/`failed_by_cli`, unlinks slot, prevents WATCHER repeat (`PERSON_RETRAIN_APPROVED`) | 8 |
| `:2436-2529` | `test_person_answer_uses_grade_time_and_recovers` | 12 cases (`first-switch`, `real-cycle`, `null-then-newer`, `ingested`, `next-draw`, `hundred`, `exact-older`, `different-cycle`, `cut`, `naive`, `other-draw`, `other-action`): drawless vs timestamp comparisons, cycle dedup, damaged history notice/recovery | 12 |

### Runtime checks and comparisons added or changed in `delta_since_r1.diff`

| Location | Check | Compares | Items |
|---|---|---|---|
| `agents/watcher_dispatch.py:495-498` | `_trigger_approval` gate | `select_trigger_approver(...) != "watcher"` and `not approval.has_kept(Path.cwd())` | 1 string + 1 kept-row check |
| `agents/watcher_dispatch.py:712-713` | `_scan_watcher_requests` counter | `status not in (...)` | 6 excluded statuses |
| `agents/watcher_trigger_approval.py:103-108` | `_legacy_pending` | Regular file check + `status` in 4 strings + `is_retrain` | 4 statuses + 1 action |
| `agents/watcher_trigger_approval.py:111-115` | `person_draw` | `isinstance(dict)` + non-empty `str` for `("stream_id", "draw_id")` | 2 string keys |
| `agents/watcher_trigger_approval.py:118-138` | `holds_request_or_approval` | `*.json` in `requests/`, non-regular `state.json`, decision `outcome == "pending"` or `launch.outcome` in 3 states | 4 outcomes + 2 file checks |
| `agents/watcher_trigger_approval.py:140-147,150-161,164-170` | `_person_record`, `_answer_time`, `_grading_time` | `S_ISREG`, `read_object`, ISO string + tzinfo (`archive` allows naive UTC), 2 grade time fields | 2 time fields + 2 format checks |
| `agents/watcher_trigger_approval.py:173-202` | `_matching_answer` | Type, `action`, `steps`, 4 skipped statuses, `draw` equality, 4 valid archive vs 4 history statuses, timestamp vs `graded_at` when `answer_draw is None` | 8 status sets + draw + time |
| `agents/watcher_trigger_approval.py:205-243` | `_person_prevention` | History list, live slot, `pending_approval_*.json` archives; exception -> `PERSON_UNAVAILABLE`; `max(matches)` | 3 answer sources |
| `agents/watcher_trigger_approval.py:393-398,401-408,411-419` | `notice_once`, `_notice_person_unavailable`, `_close_kept` | Deduplicates by `code` + all `fields` (incl. `version` `[ino, mtime_ns, ctime_ns, size]`); `POLICY_CHANGED` charges `approved_at_draw` | 1 notice match + 1 reason branch |
| `agents/watcher_trigger_approval.py:542-543,608,629-632,650-654` | `_reconcile`, `_reason`, `ApprovalStepHook.intent` | Boot match on `"approved"`, `APPROVAL_REQUEST_FILE`, `stream_id` + (`cycle_id` or `draw_id`), `check_person=self.first` | 4 gate checks |
| `agents/watcher_trigger_approval.py:668-692,732-811` | `_decide`, `_launch` | `resume` check, `decisions` excluding `key`, `grade` match on `person_draw`, `temporary` (4) / `POLICY_UNAVAILABLE` / `PERSON_REFUSALS` (2) / `POLICY_CHANGED` rollbacks | 4 deferral reasons + 3 terminal closures |
| `agents/watcher_trigger_approval.py:817-850,878-949` | `_process_request`, `has_kept`, `process` | `kept` sha/missing/invalid checks, `policy_sha != row["policy_sha256"]`, `requests/*.json \| kept` union, `processed` & `break` exclusions | 3 request states + 4 exclusion/break statuses |
| `chapter_13_orchestrator.py:600-605` | `bind_draw` | `watcher_retrain` or (`actionable` and `learning_loop` and `_sealed_cycle` and `watcher_store_holds_request()`) | 4 conditions |
| `chapter_13_triggers.py:90-100,301-313,575-580,690-702,922-932,1139-1168` | Store probe, atomic writes, `draw` binding, CLI diagnostics | `lstat` vs `holds_request_or_approval`, `durable` branch, `"draw" in request`, `action_required == "learning_loop"`, `store_holds` vs `durable`, `args.request_approval` | 6 gates/branches |

**Vacuity and coverage gaps found:**
- No assertion in `tests/test_watcher_trigger_approval.py` unconditionally evaluates to true for every input. However, four checks fail to constrain the specific defect they relate to or leave changed lines untested:
  1. `test_person_answer_uses_grade_time_and_recovers[exact-older]` (`tests/test_watcher_trigger_approval.py:2456,2494-2501`) sets `timestamp` (`2010`) *after* `graded_at_utc` (`2000`), so it never exercises `answer_draw is None` at `agents/watcher_trigger_approval.py:200` and does not catch planted fault `k08`.
  2. `test_cli_archive_prevents_repeat` (`:2375-2433`) and `test_person_rejection_durable_during_final_look` (`:2342-2372`) never race `watcher_agent.py --approve` between the archive read and the slot read (`:217-234`), leaving planted fault `m12` uncaught; and no test corrupts a file in `watcher_requests/archive/` (`:229-238`), leaving `m13` uncaught.
  3. `test_person_answer_uses_grade_time_and_recovers[ingested]` (`:2478-2481`) uses a 2026 answer against `ingested_at="2000"`, which passes even if `ingested_at` fallback at `agents/watcher_trigger_approval.py:164-170` is removed (`graded_at=None` gives the same result).
  4. `chapter_13_triggers.py:1139-1141,1163-1168` (the `--evaluate --request-approval` CLI path capturing `diagnostics` and setting `person_evidence`) has no test in `tests/test_watcher_trigger_approval.py`.

## 4. Findings

*(Known, recorded items from `docs/exchange/to_gemini/X-M1-ITEM25B_R2_ALPHA_REVIEW_REQUEST_person_answers.md`, `docs/drafts/item25b_gemini_r2_20261224/READY_lm25.md`, `docs/drafts/item25b_gemini_r2_20261224/ATTACK_l101a.md`, and `docs/drafts/item25b_gemini_r2_20261224/ATTACK_l109a.md` — including `l109a` BREAK 1, GAP 1–5, NIT 1–2, and `l101a` GAP 2–6, NIT 1–3 — are treated as status, not new findings.)*

1. **Prior record missed governing documents (`docs/exchange/to_gemini/X-M1-ITEM25B_R2_ALPHA_REVIEW_REQUEST_person_answers.md:19-28`)**
   - *What goes wrong:* The request's "Documents that decide or record the subject" table omits `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:51,64,122` (the companion half of the governing Four-Track v1.4a strategy explicitly designated in `AGENTS.md:83` and `CLAUDE.md:97`, which assigns `25/26 as ruled` and `Necessity before development`; `CLAUDE.md:97-130` was also omitted where only rule 3 and rule 9 were listed), `docs/WATCHER_POLICIES_REFERENCE.md:116-174` (the tracked policy reference for `trigger_approver.retrain` and B129 switch-on requirements), `docs/CHAPTER_13_AUDIT.md:80-84,124-135` (matched by S1 yet omitted; records B2, B5 on `watcher_agent=None`, and B7 on `watcher_agent.py --approve` history/cooldown gaps), and `docs/drafts/m1_item25_landing_set_s757a/READY_i25_land.md` (part a's landing record cited by row B225). (Also `docs/TODO_CONSOLIDATED.md` lines reported by S4 as `:442, :456, :457, :536, :539` sit at `:444, :458, :459, :538, :541` on this base, with B143/B144 omitted from the table.)
   - *Triggering input:* Comparing `docs/exchange/to_gemini/X-M1-ITEM25B_R2_ALPHA_REVIEW_REQUEST_person_answers.md:19-28` against `AGENTS.md:57-67,83`, `CLAUDE.md:97-130`, and the listed repository documents.
   - *Confidence:* High.
   - *Smallest fix (in words):* Add those governing documents to the "Documents that decide or record the subject" table in the request.

2. **`_reason` checks `_legacy_pending` before authority and mismatch, causing `_decide` to run `_person_prevention` with `grade = {}` (`agents/watcher_trigger_approval.py:608,618-624,676-686,690-691,717`)**
   - *What goes wrong:* `_reason` returns `"LEGACY_PENDING"` (`:608`) before checking `snapshot is None` (`:618`) or `MISMATCH_*` (`:623-624`). In `_decide` (`:676-678`), `grade` is `{}` whenever `snapshot is None` or `person_draw(binding) != person_draw(snapshot["current"])`, yet `:679-686` still runs `_person_prevention(root, binding, grade, ...)` for `"LEGACY_PENDING"`. With `graded_at = None`, any old drawless answer in `retrain_history.json` or `watcher_requests/archive/` matches (`:200`) and permanently closes a kept approval (`:690-691`) or refuses a waiting request (`:701,717`) as `PERSON_REJECTED_DRAW` or `PERSON_RETRAIN_APPROVED`.
   - *Triggering input:* Under `watcher`, a kept approval for `2030-01-05:midday` (`graded_at_utc` in 2030), an old 2029 drawless rejection in `retrain_history.json`, a `"pending"` `pending_approval.json`, and `read_authority` returning `None` (or `snapshot["current"]` at `2030-01-06:midday`).
   - *Confidence:* High.
   - *Smallest fix (in words):* In `_decide`, evaluate `_person_prevention` on `LEGACY_PENDING` only when `snapshot` is non-None and matches `binding` (after `AUTHORITY_UNAVAILABLE` and `MISMATCH_*` checks), and add this to row B225's pre-switch-on list.

3. **Normal regrades under a new `grading_dataset_sha256` also advance `graded_at_utc` past a drawless answer (`pool_contract.py:1570-1577,2015-2026`; `chapter_13_diagnostics.py:296-306,412`; `agents/watcher_trigger_approval.py:164-170,200`)**
   - *What goes wrong:* Contrary to `docs/drafts/item25b_gemini_r2_20261224/ATTACK_l109a.md:45`, `grade_key` (`pool_contract.py:1570-1577`) includes `grading_dataset_sha256`. Grading the same draw again under a new dataset version produces `prev is None` (`pool_contract.py:2016`), writes a fresh `graded_at_utc` (`:2025`), and sets `counted_due_new = True` (`chapter_13_diagnostics.py:296-306,412`), expanding `l109a` BREAK 1 (`when < graded_at` at `agents/watcher_trigger_approval.py:200`) to routine dataset-version regrades (and meaning `agents/watcher_retrain_grade.py` alone cannot close BREAK 1 without changes in `agents/watcher_trigger_approval.py` or Chapter 13 draw binding).
   - *Triggering input:* Reject `2030-01-01:midday` without `draw`, then run sealed grading for `2030-01-01:midday` under an updated `grading_dataset_sha256` and switch to `watcher`.
   - *Confidence:* High.
   - *Smallest fix (in words):* Close BREAK 1 in `agents/watcher_trigger_approval.py` and bind draws whenever sealed grading exists; include `agents/watcher_trigger_approval.py` and `tests/test_watcher_trigger_approval.py` explicitly in item 26's authorization brief.

4. **`_record_trigger` drops `request["draw"]` when the WATCHER store hold clears before `--approve` or `--reject` (`chapter_13_triggers.py:575-579,922-928`)**
   - *What goes wrong:* `request_approval` writes `request["draw"]` when `watcher_store_holds_request()` is `True` (`:575-579`), while `_record_trigger` computes `store_holds = request.get("action_required") == "learning_loop" and watcher_store_holds_request()` and `durable = "draw" in request or store_holds`, then gates `row["draw"] = request.get("draw")` on `if store_holds:` (`:924`) rather than `if durable:`. If the WATCHER store hold clears before the person answers, `retrain_history.json` loses the `"draw"` field that `pending_approval.json` held.
   - *Triggering input:* Write `pending_approval.json` with `"draw": {"stream_id": "primary", "draw_id": "2030-01-01:midday"}` while `watcher_trigger_approvals/` holds a pending row, close/remove the WATCHER row, and run `manager.reject_request()`.
   - *Confidence:* High.
   - *Smallest fix (in words):* Change `if store_holds:` at `chapter_13_triggers.py:924` to `if durable:` so `"draw" in request` always carries `request.get("draw")` into `retrain_history.json`.

5. **Under `person`, `_trigger_approval` unconditionally imports `agents.watcher_trigger_approval`, and store-holding states add unrecorded `person`-mode differences (`agents/watcher_dispatch.py:495-498`; `agents/watcher_trigger_approval.py:118-138,878-884,904-913`; `chapter_13_triggers.py:90-100,575-580,690-702,922-932,1139-1168`; `chapter_13_orchestrator.py:600-618`)**
   - *What goes wrong:* `agents/watcher_dispatch.py:495-498` imports `agents.watcher_trigger_approval` and calls `has_kept` before checking `person`, loading `watcher_trigger_approval`/`watcher_loop`/`pool_contract` on every scan under `person` and acquiring `claim.lock` to close any kept approval (`POLICY_CHANGED`). Furthermore, any store state where `holds_request_or_approval` returns `True` (not just the 10 named missing-state cases) adds `"draw"`, uses atomic writes, reloads history in Chapter 13 under `person`, and `chapter_13_triggers.py:1164-1168` leaves `manager.trigger_approval_context` attached after `request_approval`.
   - *Triggering input:* Call `dispatch._scan_watcher_requests` under `person` with a kept approval in `state.json`, or run Chapter 13 under `person` while `watcher_trigger_approvals/` holds a `pending` row.
   - *Confidence:* High.
   - *Smallest fix (in words):* Guard the `agents.watcher_trigger_approval` import in `_trigger_approval` behind existence of `watcher_trigger_approvals/state.json` (or a stdlib probe), delete `trigger_approval_context` in a `finally` block in `chapter_13_triggers.py:main`, and document the active-store `person`-mode differences.

6. **`_launch`'s `prevention()` omits `_legacy_pending`, and `chapter_13_triggers.py --request-approval` draw binding is untested (`agents/watcher_trigger_approval.py:732-746`; `chapter_13_triggers.py:1139-1141,1163-1168`)**
   - *What goes wrong:* Once `_decide` enters `_launch`, `prevention()` checks policy digest, `halted`, `busy`, and `_person_prevention` (which skips `status == "pending"` at `:184`) without re-checking `_legacy_pending`; and the CLI `main()` path in `chapter_13_triggers.py:1139-1141,1163-1168` has zero tests in `tests/test_watcher_trigger_approval.py`.
   - *Triggering input:* Create a `"pending"` `pending_approval.json` after `_reason` passed `:608` while `_launch` runs `run_step`, or run `chapter_13_triggers.py --evaluate --request-approval` with `sealed_grading` and an active WATCHER store.
   - *Confidence:* High.
   - *Smallest fix (in words):* Add `_legacy_pending` to `_launch`'s `prevention()` under `RETRY_DEFERRED`, and add a CLI `--request-approval` test covering `chapter_13_triggers.py:1139-1168`.

## 5. Not handled

- **Test and program execution:** Did not run `pytest`, `python3`, `git`, or any pipeline or probe scripts, per the hard rule forbidding executing tests or programs; all counts and code paths were verified by reading.
- **Part a and R1 baseline:** Did not re-review item 25 part a (`169096a`) or part b hunks unchanged since R1 (`docs/exchange/to_gemini/X-M1-ITEM25B_R2_ALPHA_REVIEW_REQUEST_person_answers.md:190-195`).
- **Out-of-scope components and unincluded artifacts:** Did not read `agents/watcher_agent.py` outside `run_step`, `_run_step_streaming`, `_poll_pending_approval`, `_archive_pending_approval`, and `--approve`; did not read `tests/test_watcher_safety_repairs.py` or `tests/test_watcher_followup_repairs.py`; did not examine items 26 (absent on this tree), 41, 43, or 59, external scratch logs (`lm25-evidence`), attack probes, `logs/`, `docs/exchange/from_beta/`, or sieve/pipeline/hit-rate code.
