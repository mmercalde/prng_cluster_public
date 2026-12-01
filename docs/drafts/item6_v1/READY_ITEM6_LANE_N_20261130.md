# READY · Item 6 lane N · WATCHER-applied-values record (N1) · 2026-11-30

Team Alpha build agent s23n. Worktree `/mnt/scratch/tfm_worktrees/sub/20261130-150453-s23n_item6N` = main `2eb65de`.
Nothing committed, pushed or launched. No GPU, rig, ssh, relay or WATCHER run on the main tree. No draw value read
or printed; every test value is synthetic. Line numbers are this worktree unless they name another tree.

**Yardstick.** N1 measures nothing about hit rate. It records what WATCHER changed and when, so the Console,
Chapter 14 and Beta can see it. TFM's hit rate against `k/1000` on unseen draws: **UNAVAILABLE** here. Nothing in
TFM reads N1 to decide (no reader exists in code; `grep -rn watcher_applied` hits only the four lane files).

## Prior record

**1. Searches run** (worktree, `/bin/grep -rniE`, so `.json` is not skipped):
- `'watcher.applied|applied.record|applied_params|applied-values|applied values'` over `docs/PROJECT_FILE_CATALOG.md`,
  `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
  `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/`.
- `'within_policy_bounds'` over `docs/` (`*.md`).
- `'provenance.*sentinel|LLM_DIAG.*TypeError'` over `docs/LEADS.md`, `docs/BACKLOG.md`.
- Read: plan v4 §3.10, §4-§6.2, §8, §10; Beta X-ITEM6-PLAN R1 Q7/Q8, R2 Q5, R3 (all); X-OUTCOME-K125 R1 Finding 2;
  owner rulings (main tree, read only) `OWNER_RULING_watcher_applied_record_20261130.txt`,
  `OWNER_RULING_no_manual_approval_20261130.txt`, `OWNER_RULING_item6_build_after_r3_20261130.txt`,
  `OWNER_RULING_item6_questions_20261130.txt`; CLAUDE.md "The learning loop".

**2. Documents that decide or record the subject**
- Owner ruling N1: `logs/e2e_session/OWNER_RULING_watcher_applied_record_20261130.txt:1-3` (record, fields, write
  point, default off, never a draw value, ~6-7 MB/yr, tracked TODO line at next landing).
- `docs/TODO_CONSOLIDATED.md:52` (item 6 row: "N1 WATCHER-applied record inside").
- Plan v4 §3.10 (`docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:534-599`), §6.2 gates N01-N13 (`:737-753`), §8 lane N (`:784`).
- Beta R1 Q7/Q8 (`docs/exchange/from_beta/X-ITEM6-PLAN_R1_BETA_REVIEW.md:84-94`), R2 Q5 (`..._R2_...:67-71`),
  R3 Q5 (`..._R3_...:77-79`); K125 R1 Finding 2 (`X-OUTCOME-K125_R1_BETA_REVIEW.md:77-79`).
- Owner, no manual approval: item 7 safeguard (c) names the N1 record as the "every applied change recorded" source
  (`OWNER_RULING_no_manual_approval_20261130.txt:4`).
- Not the same thing: "LL-3 applied record" (`docs/exchange/from_beta/X-LL-SWITCHES_R1_BETA_REVIEW.md:42`,
  `docs/drafts/loop_v1/READY_LAND_LL_SWITCHES_20261125.md:627`) is a Step 5 record, not N1.

**3. Labels**

| Item | Label |
|---|---|
| N1 record, switch default off, fields, write point, never a draw value | ALREADY RECORDED (ruling `:1`; plan §3.10) |
| Typed allowlist, provenance rule, ids, missing-only retry, bounded lock, reportable dir fsync | ALREADY RECORDED (plan §3.10; Beta R1-R3) |
| R3 Q5 tightenings (same integer from two sources; provenance per field; sync before refs on resubmission) | ALREADY RECORDED (R3 Q5; build instruction) — closed below |
| Write point: launch_id made per run_step dispatch, not inside `_run_step_streaming` | NEW (small deviation, reason in §What was built) |
| Rows built just before the S6 check, not after it | NEW (small deviation; S6 changes no argv) |
| `test_why_report_flags.py::test_argv_builders_unchanged` needs an N1 exception to stay green | NEW (patch drafted, not applied) |
| A non-number LLM proposal makes `_is_within_policy_bounds` raise and abandons every proposal of that retry | NEW, pre-existing WATCHER behaviour, synthetic stub only; real schema `llm_proposal_schema.py:86` types `proposed_value: float` so it is UNVERIFIED that it can happen live |
| CHANGES A RULING | None |

**4. Not searched:** the host beyond this worktree and the read-only owner rulings; ser8 archives; the private
repository; project files not in the repository; other lanes' worktrees (A, B, D, G).

## What was built

**`agents/watcher_applied_types.py`** (new, 146 lines). Typed allowlist, keyed by (step, key):
`REGISTRY` `:79-138`, `spec_for` `:141`. Types int, float, bool, enum, pattern (WATCHER-made ids only), sha256_id,
draw_date, draw_session, path, opaque (key shown, value never). Bounds are declared here and cover every committed
manifest default (gate below). Lane E keys typed where the plan names a type (`target_date`, `target_session`,
`seal_pool_ledger`, `step2_config`, …); `seal_k`, `survivor_source`, `schema_check` are opaque.

**`agents/watcher_applied_record.py`** (new, 801 lines).
- Redaction: `typed_value` `:137`, `value_permitted` (provenance rule) `:188`, applied in `_serialise` `:707` / `_field` `:761`.
- Durable writer `append_batch` `:258`: bounded non-blocking flock `_acquire` `:216`; closes an open tail;
  reads ids (`_scan` `:236`); writes only missing rows in one write; **always** fsyncs file `_fsync_file` `:199`
  and directory `_fsync_dir` `:203` (raises, unlike `pool_contract._fsync_dir`), also when nothing was missing;
  returns `(record_id, offset)` for every row while the lock is held. Reader `read_records` `:354` skips and counts
  an open tail and closed torn rows.
- Ids: `record_id_for` `:380` = sha256(run_id, cycle_id, step, attempt, launch_id, offer_id or key hash,
  disposition); `batch_id_for` `:384`. Fixed when the batch is serialised; failed batches stay queued with the
  same rows and ids and are resubmitted first on the next write (`_write` `:773`).
- `AppliedRecorder` `:410`: point R `begin_retry` `:443`, `offer_health` `:451`, `offer_llm` `:465`, `llm_done`
  `:488`; dispatch wrapper `dispatch` `:498`; point A `build_rows` `:526` / `_resolve` `:540`; launch hooks
  `arm_launch` `:627`, `launched` `:633`, `launch_failed` `:656`; blocked steps `_finish_unlaunched` `:669`;
  loop hooks for lane A `set_cycle` `:433`, `set_param_sources` `:436`, `refs_for_cycle` `:439`.
  Every hook catches its own errors; a failure only sets `applied_record_error` on the run_step result
  (`dispatch`) with a fixed code from `ERROR_CODES`, run_id, cycle_id, step, attempt, and logs ERROR (`_fail` `:790`).

**`agents/watcher_agent.py`** (+26 lines, 0 removed; every added line carries `[N1`):

| Hook | Lines | What |
|---|---|---|
| run_step entry | `:2071-2073` | if `_n1_record` is set, run_step runs inside `dispatch` (one launch_id, attempt count, finish) |
| point A | `:2633-2634` | `build_rows` after the argv is built, before the S6 check |
| `_build_retry_params` | `:2858-2860`, `:2881-2882`, `:2975-2976`, `:3013-3014` | point R: health offers, LLM offers before the proposal loop, loop finished |
| `_run_step_streaming` | `:3099-3101`, `:3112-3113` | `arm_launch` before Popen (Popen untouched), `launched(pid)` after |
| argparse | `:4132-4134` | `--applied-record off\|on` (default off), `--applied-record-dir` (default `logs/watcher_applied`, already git-ignored, `.gitignore:92`), `--applied-record-lock-timeout-s` (default 5.0) |
| main | `:4179-4182` | builds the recorder only when `on`; logs dir, timeout, run_id |

Deviations from plan §3.10, with reason:
- **launch_id per dispatch** (`dispatch` `:498`), not inside `_run_step_streaming`: run_step launches at most one
  child, and a blocked attempt needs an id too. `child_pid` and `applied` say whether a child started.
- **Popen failure** is detected by `arm_launch` without `launched` (the wrapper writes `launch_failed`), so the
  Popen call itself is not wrapped or re-indented.
- **Point A before S6**: S6 reads argv and changes nothing; building before it lets the S6 refusal write full rows
  `blocked:step1_search_id_not_routed` with no `argv_sha256` (owner Q7).
- **Rows for undeclared keys** come only from retry offers; a caller key undeclared by this step (it belongs to
  another step of a pipeline run) gets no row, so a full pipeline run does not log every key six times.

**Rules the code applies** (plan §3.10, Beta R2 Q5): `applied: true` only for `in_argv` and `suppressed_flag`
after a successful Popen; `filtered:*`, `validated_not_applied`, `bounds`, `superseded`, `unresolved` stay false.
`old_value` = previous effective value of the key for this step in this run and cycle (attempt N-1's), manifest
default at attempt 0. A change back to default and a suppressed `true` default each get a row. If WATCHER's LLM
loop is abandoned, LLM offers that did not reach argv resolve `unresolved`, not `superseded` (`_resolve`).

## Gates (13) · red on old (13/13) · mutants (17/17)

Run: `pytest tests/test_watcher_applied_record.py` → **44 passed in 305 s** (13 gates + 13 red-on-old + 17 mutants
+ 1 registry check). Raw result list: `docs/drafts/item6_v1/lane_N/n1_full_run_20261130.txt`. Each WATCHER gate
runs real `WatcherAgent.run_step` and real `_run_step_streaming` (real Popen of a stub child in a temp dir, CPU);
execution set, preflight, freshness and P0.5 are stubbed.

"Red on old" = `test_red_on_old`: the WATCHER gates run against `git show 2eb65de:agents/watcher_agent.py` with the
new recorder attached (old WATCHER never calls it → no rows → red); N01 is red because old `main()` refuses
`--applied-record on`; N05 and N12 are pure writer gates, red because the module does not exist at `2eb65de`.

| Gate | Passes when | Red on 2eb65de | Mutant killed |
|---|---|---|---|
| N01 off byte-identical | absent/off: results, argv, every file of the run dir equal to 2eb65de; no record, no `.lock`, module not imported; `main()` builds the recorder only with `on` (dir, timeout as given) | yes (`on` refused) | `off_builds_writer` |
| N02 non-default rows | Step 5: operator (trials, k_folds), loop_context (model_type), watcher_internal (W3 ids): 5 rows, `applied`, value/old_value/manifest_default/source/argv_sha256/child_pid right; default keys no row | yes | `row_per_default_key` |
| N03 dropped offers | undeclared LLM key → `validated_not_applied`, out-of-bounds LLM → `bounds`, empty → `filtered:empty`, internal-only → `filtered:internal_only`: applied false with the child's pid set; argv without them; `enable_vmap=False` → `suppressed_flag`, applied true | yes | `launch_marks_all_applied` |
| N04 sentinels | see R3 Q5 below | yes | `allowlist_off`, `old_value_unchecked`, `no_provenance_rule` |
| N05 byte cut + sync | cut at every byte (0…len) of a 3-row append, resubmit same rows: every row once, a ref for every row, identical refs for complete rows, torn counted; failed file / dir sync after a full write → resubmission syncs both before refs; a second failed sync returns no refs | yes (no module) | `retry_writes_whole_batch`, `no_sync_when_nothing_missing` |
| N06 retry old_value | attempt 1: model_type xgboost (health rule) old lightgbm; k_folds back to default 20, old 7; suppressed flag row | yes | `old_value_is_manifest_default` |
| N07 failures harmless | held lock, write, fsync, dir fsync, unwritable dir: argv and result equal to the record-off run; `applied_record_error` with fixed code, run_id, step, attempt; no exception text | yes | `dir_fsync_swallowed`, `exception_propagates` |
| N08 cycle link (unit) | rows carry `cycle_id`; `refs_for_cycle` = the cycle's record ids | yes | `cycle_id_null` |
| N09 one row per offer | health offer that reaches argv → one row, `offer_id` kept | yes | `both_points_write` |
| N10 launch failure | Popen raises: rows `launch_failed`, applied false, no pid; step fails as before | yes | `rows_written_before_popen` |
| N11 blocked step | real Step 1 path to S6 (search lookup stubbed, manifest routes the id under another flag): rows `blocked:step1_search_id_not_routed`, no argv_sha256, 7 pin rows sourced `step1_pin`, operator row; HARD preflight on Step 5 writes the pending retry offer `blocked:preflight_hard_failure` | yes | `blocked_writes_nothing` |
| N12 concurrency, torn | two processes × 40 batches: 300 rows once each, no torn; real SIGKILL inside tail closure, resubmit: torn row skipped and counted, refs for complete rows identical | yes (no module) | `reader_takes_torn_rows` |
| N13 write retry vs launch | (a) dir sync fails after a full write → resubmitted on next write, no duplicate, refs equal the first offsets; (b) same values, new dispatch → new launch_id and rows; (c) Popen raises then relaunch → both sets, distinct ids | yes | `new_launch_reuses_ids` |

Plus `test_registry_covers_manifest_defaults`: every `default_params` key of all 7 committed manifests is
allowlisted for its step and its default passes its type (opaque keys excepted).

Mutant not planted, and why: plan N13 "`launch_id` omitted from `record_id`". `attempt` is also in the id and
grows on every dispatch, so dropping `launch_id` alone changes no id in any WATCHER path. The planted
`new_launch_reuses_ids` (frozen launch id and attempt) is the reachable form.

## Default byte-identity proof

1. Diff shape: `git diff -U0 agents/watcher_agent.py` = 26 added lines, 0 removed; all 26 contain `[N1`. Every
   added branch is `if _n1 is not None` / `if args.applied_record == "on"`; `_n1` is `getattr(self,
   '_n1_record', None)`, an attribute only `main()` sets with `on`.
2. N01 runs the same Step 6 dispatch and Step 5 retry dispatch (health + LLM offers) through 2eb65de's WATCHER and
   the new one with the record off: results, argv and the sha256 of every file in the run dir are equal (W3 run ids
   and ISO times masked, they differ per run on both); no record dir, no `.lock`, `agents.watcher_applied_record`
   not in `sys.modules`. `main()` with the flag absent and with `off` builds no recorder and imports nothing.
3. Only visible change with the default: `--help` lists three new flags.
4. Limit: N01 does not drive `run_pipeline`/`execute_decision`, so `watcher_decisions.jsonl` is not compared
   directly; nothing N1 adds runs there when off (point 1).

## R3 points I own

The four R3 LIVE points (Q1 grader restart, Q2 grade payload/genesis, Q3 cwd fallback, Q4 resolver targets) are
loop lanes A, B, D, G. Lane N owns R3 Q5 (a suggestion, made required by the build instruction):

- **Same in-range integer from two sources (N04).** LLM proposes `n_estimators=1733` (policy-valid, in the
  registry's int bounds, not declared by Step 5 → `validated_not_applied`): written `value: null`,
  `redactions.value: unapplied_llm_value`. The operator independently sets `trials=1733`: written `1733`, applied.
  The gate checks every row whose non-generated fields contain `1733` is an operator `trials` row. Killed:
  `no_provenance_rule`.
- **Provenance required per field** (`value_permitted` `:188`, `_serialise` `:707`):
  - `value`: source must be a setting source (`operator`, `loop_context`, `step1_pin`, `watcher_internal`,
    `health_retry_rule`, `manifest_default`), or `llm_proposal` **and** applied. Origin `unknown`, or an LLM value
    that did not reach argv (outcome-derived), → `null`, whatever its type.
  - `old_value`: the source of the previous effective value must pass the same rule (it was effective, so an
    applied LLM value passes); at attempt 0 it is the manifest. Unknown origin → `null`; offers recorded for a
    step blocked before point A → `null` with `not_resolved`.
  - `manifest_default`: provenance is the manifest WATCHER loaded (a committed setting); then type and bounds.
    By design an in-range typed manifest value is visible; N04 puts non-typed and out-of-bounds sentinels there.
  - Then every written value must pass its type and bounds; paths only as `{path_sha256, file_sha256}`.
- **Resubmission after a failed sync (N05, N13a).** `append_batch` fsyncs file and directory on every call,
  including one that finds every id present, and raises on either failure (no swallow). N05 shows: after an
  injected EIO at file fsync, then at dir fsync, all 3 rows readable, the resubmission writes 0 rows, calls both
  syncs, returns refs equal to the original offsets; a resubmission whose sync fails again returns no refs. Killed:
  `no_sync_when_nothing_missing`, `dir_fsync_swallowed`.

## Other suites run (only those touching `wa`)

Run in a fresh local clone of this worktree with the lane files (`/home/michael/agent_lanes_20261130/s23n_item6N/clone_wrf`), 2 lanes:
- `test_why_report_flags.py` **with the drafted patch** 32 passed; **without it** 1 failed
  (`test_argv_builders_unchanged`, the W2 tripwire counts every added `wa` line). Patch:
  `docs/drafts/item6_v1/lane_N/why_report_flags_N1_exception.patch` — drops lines carrying `[N1`; any unmarked
  edit still reds. **Not applied** (outside my file list); the sync agent needs a like exception for lanes A, B.
- `test_watcher_llm_integration.py` 13 passed; `test_flag_model_binding.py` 60 passed;
  `test_watcher_safety_repairs.py` PASS; `test_watcher_followup_repairs.py` PASS; `test_why_report_auto.py`
  23/23 gates, 21/21 mutants.
- `test_step1_search_record_stage1.py` FAIL 35/39 and `test_s172_run4_routing_patch.py` 21/22 (9 FAIL lines):
  **the same failures on a clean clone of 2eb65de** (gate-by-gate diff empty except set print order). Cause in
  the log: a plain clone has no `daily3_current.json` pointer (`PointerResolutionError`). Measured in a clone only;
  the main-tree result is for the lead's proof.
- `test_step0_trse_repair.py` PASS (rerun, 379 s). Its first run failed only `HYGIENE repo and main tree
  unchanged` (`new: ['!! data/']`), because I had made `data/` in that clone for the `why_report_auto` output
  while it ran; with `data/` present at its start the rerun passed every gate.
- Not run: grading suites (grading not touched); `test_s172_phase4_coordinator.py` gate 22 will red on the three
  new untracked `.py` in any uncommitted copy (known, its allow-list); in a committed tree it is not affected.

## Size per year

Measured row size ~800 bytes (N04 file: 17 515 bytes / 22 rows). Estimate (UNVERIFIED counts): `[6]` every cycle,
2 draws a day → 730 cycles × ~8 rows (P0.5 dataset path, loop-context keys) ≈ 4.7 MB; plus approved retrains
(item 7) ~50 × ~20 rows ≈ 0.8 MB → **~5-6 MB a year**, in line with the lead's 6-7 MB. Cost of the full id read
under the lock at that size: an 8-row append into a 7.4 MB file took 0.077 s, a full read 0.053 s (one run, VM101,
synthetic rows). Per-year split not built (an id check across the year boundary would need both files).

## Open items

1. Lane A: pass `_loop=_loop` through the `dispatch` call (`:2073`) once run_step gets the keyword; call
   `set_cycle(cycle_id)` per cycle and `set_param_sources({...: "loop_context"})`; copy `refs_for_cycle()` and any
   `applied_record_error` to `cycle.json` (full N08 is lane A/D's).
2. Lane E keys `seal_k`, `survivor_source`, `step3_binding`: types are opaque/path guesses until lane E fixes them.
3. `test_why_report_flags.py` exception (patch above) for the sync agent.
4. `docs/TODO_CONSOLIDATED.md` tracked line for the N1 ruling at landing (ruling `:3`); not edited here.
5. Failed batches are kept in memory until a write succeeds; a permanently broken dir keeps them for the process's
   life (bounded by dispatches). Lost on process exit (each loss was already reported as `applied_record_error`).
6. Pre-existing (NEW, not fixed): a non-number LLM proposal makes `_is_within_policy_bounds` raise
   (`watcher_agent.py:2842-2845` compares with `<`) and the whole proposal loop is abandoned; seen with a stub that
   bypasses `llm_proposal_schema.py:86` (`proposed_value: float`). Whether the live path can deliver such a value:
   UNVERIFIED. N1 records those offers `unresolved` if they did not reach argv.
7. An operator can pass any number as a setting; it is visible by design (setting provenance). N1 cannot tell an
   operator setting that equals a draw from any other setting; it never takes values from outcome sources.

## Landing file list

| File | sha256 |
|---|---|
| `agents/watcher_agent.py` (modified; owner hand-lands, `scripts/owner_land.py` set) | `1fb4ed713f440f337d4f5a1fe0002c57e8e2ab485826d93901123b3002dde8cb` (base `2eb65de`: `5319a6bd…c49c`) |
| `agents/watcher_applied_record.py` (new) | `6770509451bda412222fb63568d9aa1d3eeadcc9b945d0d0c92d6b22ee9b9cbf` |
| `agents/watcher_applied_types.py` (new) | `d8b82dd703b1232d51533e54d644118a6199d4e25047a3fe84ea2f30f4a5c091` |
| `tests/test_watcher_applied_record.py` (new) | `381b64d09bf08db7ffb3ef75c95080afd03c23ffb3db8bf633a707e27795a2eb` |

Drafts, not landing: `docs/drafts/item6_v1/lane_N/why_report_flags_N1_exception.patch`
(`336c0eba1e679118476ef3d14f57ff2b3e5e78d46a18ed9bfcc84d2045e04c2d`), `docs/drafts/item6_v1/lane_N/n1_full_run_20261130.txt`.
