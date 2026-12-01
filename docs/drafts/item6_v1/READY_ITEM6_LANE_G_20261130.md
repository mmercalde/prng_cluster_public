# READY · Item 6 lane G · Chapter 13 audit-only requests and machine-readable result · 2026-11-30

Team Alpha build agent s23g. Worktree `/mnt/scratch/tfm_worktrees/sub/20261130-150450-s23g_item6G` = main `2eb65de`
(K1+K2+K5 landed). **Nothing committed, pushed or launched.** No WATCHER, relay, GPU, rig, ssh or network. Every python
command ran with `CUDA_VISIBLE_DEVICES=""`. Synthetic draws only (seeded rng); no draw value read or printed. Outputs under
`/home/michael/agent_lanes_20261130/s23g_item6G/out/` (no `.py` there). Line numbers are this worktree unless they say
`2eb65de`.

## Prior record

**1. Searches run** (`/bin/grep -rlniE`, scope: `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`):
`audit_only|audit-only`; `approval-requests|approval_requests`; `result-json|result_json|machine-readable result`;
`pending_approval`. Read in full: plan v4 §3.2-§3.7, §4, §5, §6, §8; Beta X-ITEM6-PLAN R3 (and R1, R2 by reference in v4);
the four owner rulings named in the brief (main tree `logs/e2e_session/`, read only).

**2. Documents that already decide or record the subject**
- Plan v4 §3.5 (the two flags, audit-only at creation), §4 row "`--approval-requests`", §5 row c13o/c13t, §8 lane G
  (`docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:348-382, 634, 649, 783`).
- Beta R3 Q2 (result with the selected grade; genesis selects `ERROR_MISSING`), Q3 (event watch, `--no-llm`, `escalated`
  unit case, fixture sole authority) (`docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md`, §Q2, §Q3).
- Owner: Q12 = yes, no manual approval (`OWNER_RULING_no_manual_approval_20261130.txt`); build after R3 with the four LIVE
  points as gates (`OWNER_RULING_item6_build_after_r3_20261130.txt`).
- S179 §2.1: the audit-only gate sits inside the request function; audit_only = "create no pending request,
  approval_requested = false" (`docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:79-101`).
- S2 BOOTSTRAP: KPI triggers audit-only until calibrated (`docs/CHAPTER_13_AUDIT.md:188-192`).
- General P2 fix (daemon and non-loop callers): `docs/TODO_CONSOLIDATED.md:45` (RECORDED, not placed).

**3. Labels**
| Item | Label |
|---|---|
| `--approval-requests actionable\|audit_only`, `--audit-request-path` | ALREADY RECORDED (plan v4 §3.5, §4; owner Q12) |
| Result output dedicated to the invocation, bound to cycle and dataset | ALREADY RECORDED as a requirement (R3 Q2); the interface (`--result-json`, `--loop-cycle-id`, `read_once_result`) is NEW |
| `approval_request_record_only` field in the cycle result (audit_only only) | NEW (follows S179 §2.1 "approval_requested = false") |
| Daemon / non-loop audit-only (general P2) | ALREADY RECORDED, not done here (`TODO_CONSOLIDATED.md:45`) |
| CHANGES A RULING | none |

**4. Not searched:** the host beyond this worktree and the read-only rulings, ser8 archives, the private repository, project
files not in the repository, the other lanes' worktrees.

## 1. What was built

### `chapter_13_triggers.py`
- `APPROVAL_REQUEST_MODES`, `AUDIT_ONLY_STATUS`, `AUDIT_ONLY_SCHEMA` (`:66-68`).
- `check_audit_request_path(path)` (`:71`): absolute; file name not `pending_approval.json`; not a directory.
- `write_json_once(path, obj)` (`:86`): temp file (`O_EXCL`) in the same dir, fsync, **hard link** to the final name (fails
  if it exists, never overwrites), temp removed, dir fsync. Returns sha256 of the bytes.
- `Chapter13TriggerManager.__init__` keywords `approval_requests="actionable"`, `audit_request_path=None`,
  `audit_context=None` (`:211-224`); bad settings raise `ValueError`.
- `request_approval` (`:501`): under `audit_only` returns `_write_audit_only_request()` **before** the request dict is built;
  `pending_approval.json` is never opened. Default path unchanged, plus `self.last_request` (`:519`, no output change).
- `_write_audit_only_request` (`:524-549`): record `{schema, request_id, created_at, status: "audit_only", record_only: true,
  record_only_reason, evaluation, diagnostics_file, action_requested, steps_requested, audit_context, pid}`. The steps sit
  under `steps_requested`, not the readers' `steps_to_run`. No console approval banner (it would say "To APPROVE").

### `chapter_13_orchestrator.py`
- Constructor keywords `approval_requests`, `audit_request_path`, `loop_cycle_id` (`:141-143`); passed to the trigger
  manager **only when not default** (`:173-184`), so the default call is the same call as `2eb65de` (GA2 b).
- `run_cycle` keeps this cycle's `sealed_grading` in `self._last_sealed_grading` (`:334`, `:342`; reset each cycle).
- Under audit_only, a written request adds `result["approval_request_record_only"]` = `{mode, path, sha256, request_id,
  status, approval_requested: false}` (`:539-544`). The `outcome` string is unchanged (`pending_approval` / `escalated`), as
  plan §3.5 expects.
- `ONCE_RESULT_SCHEMA`, `build_once_result`, `read_once_result`, `write_once_result` (`:1114-1192`).
- CLI (`:1269-1316`): `--approval-requests`, `--audit-request-path`, `--result-json`, `--loop-cycle-id`, all checked before
  any work (`parser.error`, exit 2). The result is written right after `run_cycle()` returns (`:1385-1387`).

Diff: 2 files, +272 / −8 (`git diff --stat`). `chapter_13_diagnostics.py` not touched (not needed).

## 2. Interface for lane A (exact)

**Command** (the loop's grade call; K2 flags as landed in `2eb65de`):
```
python3 chapter_13_orchestrator.py --once --no-llm --pool-source sealed
    --dataset-pointer <snapshot_pointer> --sealed-arm <primary_arm>
    --sealed-ledger <abs> --pool-grades <abs> --outcome-known-log <abs>
    --approval-requests audit_only --audit-request-path <abs loop_runs/<id>/c13_request_audit_only.json>
    --result-json <abs loop_runs/<id>/c13_result.json> --loop-cycle-id <cycle_id>
```
**Refused at the command line (exit 2, nothing written, rule on stderr):** audit_only without a path; relative path; path
named `pending_approval.json`; audit path exists; audit path without audit_only; audit_only or `--result-json` without
`--once`; relative `--result-json`; `--result-json` exists; result and audit the same file; `--loop-cycle-id` with neither.
**Consequence for restarts:** both paths must be new per Chapter 13 attempt. A re-run of the grade in the same cycle
(plan §3.7d row 2) must use fresh names (e.g. `c13_result.a2.json`) or the call exits 2.

**Exit codes:** 0 after `run_cycle` (also when outcome is `error`, as today); 2 settings refused; 99 an exception outside
`run_cycle` (e.g. the result write failed). No result file = the loop treats it as missing.

**Result file** (`--result-json`), JSON object, `sort_keys`, written once:
```
schema            "tfm.c13.once_result.v1"
loop_cycle_id     --loop-cycle-id as given (null if not given)
c13_cycle_id      Chapter 13's own cycle id
outcome, error    run_cycle()'s
invocation        {pid, started_utc, argv, cwd}
inputs            {pool_source, dataset_pointer, sealed_arm, sealed_ledger, pool_grades, outcome_known_log,
                   use_llm, approval_requests, audit_request_path}
sealed            diagnostics' sealed_grading block verbatim (chapter_13_diagnostics.py:275-302), incl.
                  due_grade {state, reason, arm_id, record_sha256, ledger_line, k_distinct, baseline_p,
                  membership_hit, frozen_check, newly_written}, due_target, counted_due, counted_due_new,
                  grading_version_id, grading_dataset_sha256, primary_arm, ...; null when diagnostics failed
grading_identity  {dataset_pointer, grading_version_id, grading_dataset_sha256, due_target, primary_arm,
                   primary_arm_source, sealed_ledger, pool_grades, outcome_known_log} or null
approval_request  null, or {mode, path, sha256 (audit_only), request_id, status} of the request this process wrote
result            run_cycle()'s dict
payload_sha256    sha256 of json.dumps(all other keys, sort_keys=True, separators=(",",":"))
```
**Reader:** `chapter_13_orchestrator.read_once_result(path, *, loop_cycle_id=None)` returns the dict or raises `ValueError`
naming the fault (unreadable, empty, malformed, not an object, other schema, `payload_sha256` mismatch, other cycle id).
The loop's §3.3 checks then read `sealed.due_grade` and `grading_identity`. Genesis (R3 Q2): `due_grade.state =
"ERROR_MISSING"`, `arm_id` = primary arm, `ledger_line` null, `counted_due` false, with the full identity (GA8).

**Audit record** (`--audit-request-path`): see §1; `status: "audit_only"`; `audit_context.loop_cycle_id`.
Allowed-outcome check for the loop (plan §3.5): `outcome in {pending_approval, escalated}` and `approval_request.mode ==
"audit_only"` and its `sha256` = sha256 of the audit file and no `pending_approval.json` in the workspace.

## 3. Gates (`tests/test_c13_audit_result_g.py`, 10 gates, 17 mutants)

Run: `G_BASE_ROOT=<tree of 2eb65de> python3 -u tests/test_c13_audit_result_g.py [--only GA5] [--mutants]`.
Red-on-old: same with `G_CODE_ROOT=<tree of 2eb65de>`. Tree used: `git archive 2eb65de` into
`/home/michael/agent_lanes_20261130/s23g_item6G/base_2eb65de`. Mutants are applied in memory, in the gate's process and
in each Chapter 13 child (the file's `--launch` mode); KILLED = credited gate fails on its own tag and the text was found.

| Gate | What it shows | New | Old `2eb65de` | Mutants killed |
|---|---|---|---|---|
| GA1 CLI rules | `--help` lists 4 flags; 11 misuse legs exit 2 with the rule named, cwd tree unchanged | PASS | FAIL (no flag) | MG13 |
| GA2 default parity | (a) `request_approval` frozen clock: `pending_approval.json` bytes + stdout = base; (b) default CLI builds the trigger manager with the base arguments; (c) real child, 3 legs (`--once --json` sealed firing, `--once` sealed firing, `--status --json`): same rc, file set, every file and stdout equal under the time-stamp rule | PASS | PASS (parity gate; red-proven by its mutants, plan §6) | MG14, MG15 |
| GA3 audit-only unit | real `request_approval`: record at path, `audit_only`, no `steps_to_run`, cycle id kept, no pending file, `check_approval()` None, second write refused and first unchanged, 5 bad settings raise | PASS | FAIL (INTERFACE) | MG02, MG03, MG16 |
| GA4 every request route | ESCALATE → `escalated`; ACCEPT+watcher route, ACCEPT v1 route, no proposal → `pending_approval`; each writes the audit record, never `pending_approval.json`; outcome = actionable's (control legs write pending) | PASS | FAIL (INTERFACE) | MG01 |
| GA5 real child, event watch | inotify on the whole cwd tree set up **before** `Popen`, read until exit and drained; overflow = fail. Audit child: no event names `pending_approval.json`, no JSON file says `pending`, record `audit_only`, result `approval_request` sha = file, cycle result `approval_requested: false`. **Control**: default child creates `pending_approval.json` and the watch sees it (3 events) | PASS | FAIL (flags refused) | MG04, MG17 |
| GA6 kill after audit write | SIGKILL at the first event for the audit record (or `pending_approval.json`); rc −9; no pending event, no pending file; record whole; Chapter 13 `--approve` from that cwd exits 1 "No pending approval request"; `check_approval()` None | PASS | FAIL (kill point never reached) | MG05 (v3's write-then-move) |
| GA7 result, success path | real child, counted grade: `read_once_result` OK; cycle id; `due_grade` GRADED_HIT, arm, record sha, ledger line = the grade line written, `newly_written`; identity = v2 version id + sha, due target, arm, 3 paths; no draw-carrying key | PASS | FAIL (flag refused) | MG06, MG07 |
| GA8 result, genesis | empty ledger, declared arm: `no_counted_grade`, `ERROR_MISSING`, `ledger_line` null, `counted_due` false, full identity | PASS | FAIL | MG08 |
| GA9 result, error + malformed | error cycle (pointer missing) still writes `outcome: error` + text, rc 0; an existing `--result-json` → exit 2 before grading (no grade file, no diagnostics); reader refuses missing, empty, truncated, flipped byte, trailing bytes, other schema, non-object, other cycle | PASS | FAIL | MG09, MG10 |
| GA10 write-once durability | fsync file → link → fsync dir, in that order; existing path → `FileExistsError`, unchanged; failed link leaves no final and no temp | PASS | FAIL (MISSING) | MG11, MG12 |

Totals: **10/10 pass** (`out/final_new.log`); **9/10 red on old** (`out/final_old.log`; GA2 is the parity gate);
**17/17 mutants killed** (`out/final_mut.log`).

Fact kept by GA7 (no gate condition): stdout under `--json` is **not** one JSON document; progress lines are printed before
it. That is why the result goes to its own file.

## 4. Default byte-identity proof

- GA2 (a): with a frozen clock, `pending_approval.json` written by the new `request_approval` is byte-identical to base
  (sha256 `2fe09c28…b0fd`), and the console output is identical.
- GA2 (b): the default CLI constructs `Chapter13TriggerManager(watcher_agent=None, policies_path=…)`, the same call as base.
- GA2 (c): real child, base vs new, identical fresh fixtures, three legs. Equal rc, file set, stdout and every file after
  one stated rule: ISO time stamps, `YYYYMMDD_HHMMSS` stamps (also in file names) and `duration_seconds` / `Duration: Ns`
  replaced. `PYTHONHASHSEED=0` for both: `--status` prints a set (`frozen_parameters`) whose order follows hash
  randomisation in **both** trees (seen as a diff between two runs; not caused by this change).
- Neighbour suites on the final code: `tests/test_grading_link.py` **62/62 pass**; `tests/test_outcome_known_k125.py`
  **11/11 pass**; its four Chapter 13 mutants MK08-MK11 still found and **4/4 killed** (my edits did not move their text).
- Limit: daemon mode (`--daemon`) not run; its code path calls `run_cycle` with the default settings, which GA2 covers.
  UNVERIFIED by a daemon run.

## 5. R3 LIVE points this lane owns

- **R3 Q3 (Chapter 13 side), closed by GA3-GA6.** Audit-only at creation inside `request_approval` (S179 §2.1 placement).
  Creation watched with inotify from before the child starts to its exit or kill (GA5, GA6), with a control that shows the
  watch sees the event it guards against. `--no-llm` real path (GA5-GA7), `escalated` unit case (GA4). The fixture as the
  sole authority for `--approve-loop` is lane A/D's; this lane gives it what it needs: no Chapter 13 output is named
  `pending_approval.json`, has status `pending`, or carries `steps_to_run`.
  The cwd fallback (if Q12 were no) is not built; Q12 is yes.
- **R3 Q2 (Chapter 13 side), closed by GA7-GA9.** `--result-json` is dedicated to the invocation (must not exist, written
  once by link), bound to `--loop-cycle-id` and to the pinned dataset (`grading_identity`), carries the selected sealed due
  grade, framed apart from stdout, with a checked reader. Genesis yields `ERROR_MISSING` with identity, so lane A can admit
  the exact expected absence. L35's loop-side checks (malformed, unknown outcome) are lane A's; GA9 shows the reader refuses
  malformed files.
- R3 Q1 (journal the Chapter 13 child) and Q4 (zero-node manifest) are not this lane's. Help for Q1: the result and the
  audit record carry the child's `pid`.

## 6. Open items

1. **Outcome string.** Under audit_only the outcome still reads `pending_approval` (plan §3.5 keeps it). The cycle result
   and `chapter13_cycle_history.jsonl` line carry `approval_request_record_only.approval_requested: false`; a reader that
   looks only at `outcome` would misread it. Owner/Beta may want a distinct outcome string later; not changed here.
2. **Fresh paths per attempt.** Both `--audit-request-path` and `--result-json` must not exist. Lane A must name them per
   Chapter 13 attempt (§2).
3. **Leftover temp.** A kill between link and temp removal leaves `.c13_request_audit_only.json.<pid>.tmp` (status
   `audit_only`, not a reader's name). A stale temp with the same pid makes the write fail (outcome `error`). Not gated.
4. **General P2** (daemon, non-loop callers, `chapter_13_triggers.py --request-approval` CLI) unchanged: still actionable
   (`TODO_CONSOLIDATED.md:45`).
5. WATCHER's own readers (`agents/watcher_agent.py:3807-3813`, `:4326-4328`) were **not run** (a mutant could hand them an
   actionable file). Covered by reading: both act only on `status == "pending"` at `pending_approval.json`; GA5/GA6 show
   neither the name nor the status is ever produced.
6. Attack agent, lead fresh-copy proof and Beta pre-commit review not done (not this agent's step).

## 7. Landing file list

| File | sha256 | Base `2eb65de` sha256 |
|---|---|---|
| `chapter_13_orchestrator.py` | `aaa85cb5872062797d300184b01bb2c8c249366ff9cdadeed7116a30ccdc1044` | `f67bb074e46d3b8a741d402aa962300bebaf09a34dc625e132c30d1af33387f5` |
| `chapter_13_triggers.py` | `d51880be3e6b443bedba7e388a9afe75e4df451ac87985e213dd7f19d82f7fc1` | `28448342906d48b440b4dbc6b287273906c981d086dc87e13791f1c2dd15a2d4` |
| `tests/test_c13_audit_result_g.py` (new) | `013d01a2ede187fde65df7c4bd40354671a7c586f5fd9fa5974744160e6d0215` | — |
| `docs/drafts/item6_v1/READY_ITEM6_LANE_G_20261130.md` (this report) | not self-hashed | — |

**Yardstick.** Nothing here measures hit rate. TFM's pool hit rate against `k/1000` on draws the sieve never saw:
**UNAVAILABLE** from this lane. These flags let the loop grade and seal every cycle without an actionable request; item 7's
walk-forward on back draws measures hit rate.
