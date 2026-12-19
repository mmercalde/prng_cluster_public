# READY s398a: U-34 option (b), fix round 1 of 2 after attack s385a (CPU only)

Owner 2026-12-16 10:01: "U-34: the attack result is s385a (12-15): X1 and X4 breaks, and READY_s356a was missing from its inputs. The next
U-34 step is the fix round." Tree: `c55b5bd` + `package_s365a.diff` + this round. Not rebased; nothing committed, pushed or launched. No GPU.

## Prior record

**Searches run** (worktree at `c55b5bd` + s365a package, 2026-12-16):
```
grep -n "B37\b\|B148\b" docs/TODO_CONSOLIDATED.md
grep -rln "s385a\|s398a" docs/ --include=*.md
ls docs/exchange/ ; grep -rln "X-U34B-DESIGN" docs/exchange
grep -n "U-34\|U34" docs/LEADS.md docs/BACKLOG.md
ls docs/TB_RULING_* docs/PROPOSAL_* | grep -i "u34\|alloc"
grep -rln "DECLARED_CHANGED" --include=*.py .
```
**Found:** row B37 (`docs/TODO_CONSOLIDATED.md:264`, U-34 OPEN, option (b) chosen; owner 2026-12-11 "Persistent workers: yes to all four");
row B148 (`:5`, recovery from study-ending causes); X-U34B-DESIGN R1-R3 (`docs/exchange/to_beta/X-U34B-DESIGN_R{1,2,3}_*`,
`from_beta/X-U34B-DESIGN_R2_BETA_REVIEW.md`); the inputs `ATTACK_s385a.md`, `READY_s365a.md`, `READY_s356a.md`, `package_s365a.diff`,
`test_attack_s385a.py` (sha256 checked against the brief, all equal). No TB ruling or proposal file names U-34 allocation. LEADS/BACKLOG: no hit.
**Labels:** X1-X5 are ALREADY RECORDED as findings in `ATTACK_s385a.md` §3; their fixes are NEW. The "Left" check (§3) is NEW.
No item CHANGES A RULING: both owner-kept fixes (persistent workers; per-run CuPy cache reset with recompile-per-trial) stay.
**Not searched:** the host, ser8 archives, the private repository, project files outside the repository.

## 1. Fixes (file:line on this tree; tests; reverts)

| Fix | Change | Test(s) | Revert rc without / with |
|---|---|---|---|
| **X1** BREAK (G1) | Gate keeps the latest frame stamp **per connection** (`_ConnBoundary.last_frame_mono`, `miner/allocation.py:1796-1801`; `note_frame` `:1985`). `note_drain_pass(drain_stop, per_conn_max)` `:1994` expires an awaiting window only on its own connection's later frame, an `empty` drain, or the deferred-pass rule; a bare number names no connection and is ignored. Coordinator collects `_pass_max_arr` as a dict keyed by `rawsock` (`miner/range_miner_coordinator.py:10037`, `:10080-10082`, `:10249`). | attack `test_x1_…` ; control `test_x1b_…` stays green; `test_s398a_x1_note_frame_keeps_latest_per_connection` | 1 / 0 |
| **X4** BREAK | Worker: the fallible step (`_kernel_action_prepare`, makedirs, `miner/range_miner_worker.py:3101`) runs first in `_apply_boundary` (`:3138`), before the budget reset or any state change; the commit part stays in `_kernel_action_run` at its old place. Failure raises `KernelActionFailed(OSError)` (`:1775`), caught by name in `_dispatch`, never as transport loss. New stop cause `kernel_action_failed` (`:1772`). On `trial_boundary` (`:3214`): ack with outcome `kernel_action_failed`, then stop. On `trial_complete` (`:3195`): nothing applied, budget untouched, session ends as accepted, so the next `trial_boundary` retries once and, if it fails, stops with the cause in its ack (a stop at `trial_complete` would reach no record: the coordinator reads nothing more on that session). Gate reason names it (`ACK_OUTCOME_KERNEL_ACTION_FAILED` `miner/allocation.py:76`, `_check_ack` `:1975`). | attack `test_x4_…`; `test_s398a_x4_failed_kernel_action_named_stop_end_to_end` (real socket: ack outcome, stop cause, 0 reconnects, no TRANSPORT_LOSS, kernel table not cleared); `test_s398a_x4_gate_names_kernel_action_failed` | X4a order 1/0; X4b named stop 1/0; X4c gate reason 1/0 |
| **X2** GAP | Gate counts distinct workers: `qualified_workers()` `:2039`, `confirmed_workers()` `:2044`; `decide` uses them (`:2100` and the cutoff test); reason now says "qualified worker(s)". | attack `test_x2_…`; `test_s398a_x2_distinct_workers_proceed_and_reason` | 1 / 0 |
| **X3** GAP (G4) | A close report not yet known late lands first **presumed late** (`written_after_deadline` with `state: landing_unconfirmed`, its deadline, no completion time, `:323-328`); after read-back `_settle_close_report` (`:371`) rewrites it `landed_by_deadline` {deadline, completion} or full `written_after_deadline` {deadline, completion}. The s352a G4 pre-rename check is kept byte-identical (`:331-341`). Reaper passes its deadline (`:1635`). | attack `test_x3_…`; `test_g4_…` unchanged green; `test_s398a_x3_on_time_close_report_carries_deadline_and_completion` | 1 / 0 |
| **X5** GAP (G6) | `AllocationReaders` (`miner/allocation.py:152`): `staging(run_ids)` reads held reservations from `alloc.ledger_db_path`, split into this allocation's runs and others; `census()` re-observes kept reader threads. Step 1 builds one and passes both (`window_optimizer_integration_final.py:1359-1368`). | attack `test_x5_…`; `test_s398a_x5_allocation_readers` | 1 / 0 |

**One existing test changed:** `tests/test_u34b_allocation.py:103` `test_g1_ack_deferral_bounded`. Its arm 1 asserted the X1 behaviour itself
(c0's frames expiring c1 by 190.5 s). It now passes c0's stamps keyed by connection and bounds c1's expiry by the pass rule
(deadline + (N+1) × 0.25 s). New arm 1b: c1's own later frame expires it on that pass. Arm 2 is unchanged except the dict form.

Revert script: `EVIDENCE_s398a_revert_each.py.txt` (7 items, exact-text, one at a time; `PYTHONDONTWRITEBYTECODE=1`, because a same-size
swap restored inside one mtime second reused the mutated `.pyc` in the first run). Summary: `EVIDENCE_s398a_revert_summary_s398a.json.txt`, 7/7 1/0.

## 2. Acceptance runs (CPU, `CUDA_VISIBLE_DEVICES=""`, this box)

| Run | Before (s365a tree) | After (this tree) |
|---|---|---|
| `tests/attack_s385a` | 5 failed, 1 passed | **6 passed** |
| `tests/test_u34b_allocation.py` | 32 passed | **37 passed** (32 + 5 new) |
| `tests/test_u34b_step1.py` | 29 passed | **29 passed** |
| `tests/test_u34b_worker.py` | 13 passed | **14 passed** (13 + 1 new) |
| s365a lead-lane reverts (`EVIDENCE_s365a_revert_each.py.txt`) | 36/36 (READY_s365a) | **36/36 1/0**: 34 in a plain copy; the 2 `STEP1_*` items need `git show c55b5bd:…` and were rerun in a git clone (`…_s365a_lead.json.txt`, `…_s365a_lead_gitclone_2items.json.txt`) |
| s365a worker-lane reverts | 16/16 | **16/16 1/0** (`…_s365a_worker.json.txt`) |
| s356a twelve reverts | 12/12 | **12/12 1/0** (`…_s356a_twelve.json.txt`) |

**SR-1.** The one coordinator definition this round changes is `RangeMinerCoordinator.serve_trial` (AST digest compared with s365a's tree).
It is already in both exact sets it belongs to, so neither set changes; each gets a provenance line naming s398a:
`tests/test_s172_r1_drain_remedy.py:2158` and `tests/test_s172_mp1_drain_attribution.py:1426`. Anchors not moved, comparisons not relaxed.
Script-form runs:

| Suite (script form) | Before | After |
|---|---|---|
| `test_s172_r1_drain_remedy.py` | 44/44 | **44/44** |
| `test_s172_mp1_drain_attribution.py` | 38/38 | **38/38** |
| `test_s172_phase4_coordinator.py` (gate 22 file list) | 63/63 | **63/63** |
| `test_s172_admission_stall.py` (11 gates) | 10 PASS, 1 FAIL (G-SCOPE) | **10 PASS, 1 FAIL (G-SCOPE), same message** |

`test_s172_admission_stall`: the full script hit my 1800 s `timeout` wrapper in both trees after G-CF-25, so G-RUN4 was run alone in
both (`python tests/test_s172_admission_stall.py G-RUN4`): PASS before (759 s) and after (755 s); the sentinel reads FAIL whenever a gate is
selected (`:574`). Its mutants were run in neither tree. G-SCOPE is red **before and after with the same message** ("added `_allocation_reserve_after_commit`,
`validate_skip_delivery`"): its exact sets are pinned to `7b9184a` and do not contain `serve_trial`, so this round adds nothing to it.
It is the suite READY_s365a `:391-393` lists as owed; not changed here.

**Not run here:** recompile-per-trial. It needs a GPU; this round does not claim it. Whether a new `CUPY_CACHE_DIR` set after `cupy` is
imported forces a cold compile stays owed (READY_s365a `:74`). The full two-tree proof is the lead's.

## 3. READY_s356a "Left" (`:39-47`) against READY_s365a §1

Built by s365a: the whole worker list; `begin_trial`/`record_ingest`; the Step 1 switch; the sweep, addendum and slot disposition (A12);
the `n_parallel` refusal and `OPEN_FAILED: no staging_dir`. Open and named by s365a: A13/A18/A19 through the entry point, A6-TC3 (d), A17 arm 2,
the rig starter. **On s356a's list and named by neither build as done or open:**
- **A15 and A22 "through the Step 1 entry point".** s365a tests them only at function level (`test_a15_record_ingest_ok_read_from_checkpoint_state`,
  `test_step1_a22_causes_kept_apart_at_ingress`); its owed line (`READY_s365a:455`) names A13/A18/A19 only.
- **A22's failure arms** (s356a table `:200`, "the failure arms are owed"): no s365a row says they were built beyond the ingress classification.

## 4. Open (not this round)

- Pass-count deferral (`expiry_max_deferred_passes`, `miner/allocation.py:94`): counted in passes, not time; goes with the owner's M7 numbers (ATTACK_s385a §3 X1, "Related GAP").
- N3 substance: `last_stop_cause` never set on any route; `exit_code` usually NOT RECORDED at drop (ATTACK_s385a §2 N3). The new worker cause `kernel_action_failed` reaches the gate's record through the ack, not through `last_stop_cause`.
- X6: next-`open()` sweep cost grows with every past record (ATTACK_s385a §3 X6).
- Notes: N1 (one boundary frame can go out after CLOSING), N3 (log hashing on the serve thread, up to 1.0 s per drop), N4 (`admission_bound_s()` reported, not enforced) (ATTACK_s385a §2).
- Everything READY_s365a lists as still open (§1) or as an owner question (§7), unchanged.
- New, from this round, for the attack agent and the owner: (1) a kernel-action failure at `trial_complete` is retried once at the next `trial_boundary` rather than stopped at once (§1 X4); (2) X2 counts distinct workers, but an accepted connection that drops is still counted as confirmed while the worker has no other connection (not in s385a's trigger; not changed); (3) X3 writes every close report twice; a stall in the second rename leaves the file reading presumed-late (safe direction); if the reaper returns UNAVAILABLE in the instant after the writer has confirmed an on-time landing, the file reads `landed_by_deadline` while memory says UNAVAILABLE.

## 5. Package

`package_s398a.diff` (cumulative against `c55b5bd`, `git add -N` for new files, then `git diff c55b5bd`), this file, `EVIDENCE_s398a_*`,
`SHA256SUMS_s398a`. Logs: `/tmp/s398a/` (not in the package).
