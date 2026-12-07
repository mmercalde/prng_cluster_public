# READY · Item 7 Lane 1 brought onto current main (port) · 2026-12-04 (task s97a-item7-port)

Team Alpha build agent. Folder `/home/michael/tfm_worktrees/s97a` (= `/mnt/scratch/tfm_worktrees/s97a`), a clone of
main at `56c5ee7`. Nothing was committed, pushed, relayed to Beta or Gemini, or launched. No GPU was used: every test
process ran with `CUDA_VISIBLE_DEVICES=` (and the HIP/ROCR equivalents) empty. No draw value was printed or logged.

## Prior record

**1. Searches run** (from the folder root, on `56c5ee7`; pattern
`walk_forward_gate|gate_reservation|ITEM7|ITEM_7|item 7 Lane 1|Lane 1, gate|LANE1|lane1`, `grep -rlE`):

| Scope | Hits |
|---|---|
| `docs/PROJECT_FILE_CATALOG.md` | 0 |
| `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*` | 0 |
| `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md` | 0 |
| `docs/TODO_CONSOLIDATED.md` | 1 file (rows below) |
| `docs/BACKLOG.md`, `docs/LEADS.md` | 0 |
| `docs/exchange/` | 10 files: `LEDGER.md:104-105` (X-ITEM7-PLAN R1, R2), X-ITEM7-PLAN R1/R2 requests and reviews, X-DISCOVERY-BOUNDARY R1/R3 reviews, X-SELFPLAY-DESIGN R1/R2 reviews |

A second search, `grep -nE 'walk_forward_gate|ITEM7|item 7|Item 7|gate v1'` in `docs/TODO_CONSOLIDATED.md`, gave
rows `:9`, `:19`, `:43`, `:49`, `:75`, `:100`, `:104`, `:116`, `:117`, `:153`, `:194`, `:341`. The hits were read.

**2. Documents that decide, authorise, schedule or record the subject**

- `docs/TODO_CONSOLIDATED.md:75`: item 7 row. Its 2026-12-04 note says Lane 1 is BUILT, UNLANDED.
- `docs/TODO_CONSOLIDATED.md:116`: section 0b row A1. It lists the files and sha256 prefixes; "Next: merge onto current
  main, settle U2's departures from the brief, gates, attack, Beta, owner yes".
- `docs/TODO_CONSOLIDATED.md:49`: build order agreed 2026-12-04; item 7 is place (4).
- `docs/TODO_CONSOLIDATED.md:100`: discovery boundary DECIDED 2026-12-04. Discovery reads `[0, 4402)` only. It is
  enforced for the cheap screen on main (`56c5ee7`) by a prefix file of 4402 rows. It cites item 7's slices A and B.
- `docs/drafts/item6_v1/AUDIT_UNLANDED_WORKTREES_20261204.md:89`: row W1, the same file list.
- `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md` §B.2b (`:186-196`): the reservation is read by default, with no off
  switch, and a dataset mismatch is a refusal. §B.2c (`:198-213`) covers the horizon.
- `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` (sha256 3897b100). §1 item 3 (`:73`): "U1's name governs
  and U4 adds the alias". §2.1 (`:97-147`), §2.3 (`:170-180`), §2.4 (`:216-237`), §3.6 (`:296-302`).
- `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:44`: "Reuse the item 7 reservation contract" for
  discovery reads.
- Owner go for the build: `OWNER_GO_lane1_after_reboot_20261201.txt` (cited by row A1; `logs/` is not in this clone).

**3. Labels for the items this report raises**

| Item | Label |
|---|---|
| The file list, sha256 prefixes and six source folders | ALREADY RECORDED (row A1, `:116`; audit W1, `:89`) |
| Files row A1 does not name (§1 below) | NEW |
| Three-way merges of 5 files onto `56c5ee7` (§2) | NEW (row A1 says the merge is next) |
| U2's departures D1-D11 | ALREADY RECORDED (`READY_ITEM7_U2_20261201.md:3-19`). Verified here with file:line (§5) |
| U4 D1 (foreign datasets) and D2 (selfplay generation unknown) | ALREADY RECORDED (`READY_ITEM7_U4_20261201.md:162-163`). Measured again on main here (§4) |
| The reservation refuses main's discovery prefix file (row 100) | NEW. This is an interaction between two owner decisions: plan v3 §B.2b and row 100. Settling it may **CHANGE A RULING** (plan v3 §B.2b "Dataset mismatch is a refusal"), so it needs the owner |
| The U1 driver needs `check_reservation`/`search_input_horizon` from `agents/walk_forward_gate.py`, and U2 has neither | NEW as a measured fact. The brief already assigns the fix (`:73`: "U4 adds the alias") |
| STOP-clear spelling between U3 and U2 (`CLEAR` vs `clear`) | NEW. U2 recorded it as an unverified reconcile point (`READY_ITEM7_U2_20261201.md:126`) |
| `--calibrate` default block lengths hardcoded in the CLI | NEW |
| Test fix 1 (`test_gate_reservation.py` split extraction) | NEW |

**4. What was not searched:** the host, ser8 archives, the private repository, project files that are not in the
repository, and `logs/` (git-ignored, absent from this clone, so the owner-ruling `.txt` files were not read). The
main tree `/home/michael/distributed_prng_analysis` was only read: `daily3.json` (dates and sessions of rows 4402, 9427,
9428 and 14452, plus its sha256) and `git status`.

---

## 1. Inventory of the six source folders (step 1)

`git status --porcelain --untracked-files=all` and `git diff --stat 75dc413` in each folder. All six HEADs are `75dc413`.

**Every sha256 prefix that row A1 names matches** (21 of 21): brief 3897b100; U1 eca28835, ac0a6f33; U2 3188a7b6,
f755084f, 71ad3061, 2d281aa3; U3 418e9ae4, bf14ca21, 7a134870, 468ab04b, e5bf59bc; U4 cea77dc8, 734973f6, 0be33344;
T 17b0fa9d. The brief is byte-identical in the five folders that hold a copy (s37a, U2, U3, U4, T).

**No two folders changed the same code file.** The only path in more than one folder is the brief, and its copies are
identical. Nothing was stopped on this rule.

**Files row A1 does not name** (NEW; listed in full):

| Folder | Path | sha256 | Status |
|---|---|---|---|
| s37b (U1) | `scripts/diagnostics/e2e_step3_harness.py` | d887457d | modified, +173/-? (part of the 1825+/61- U1 diff) |
| s37b (U1) | `scripts/diagnostics/e2e_step5_shim.py` | 78a96a51 | modified, +55 |
| s37b (U1) | `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` | 43c0ae6e | new |
| s37b (U1) | `data/e2e_wf_selftest_*` (17,232 paths from 5 selftest runs) | n/a | new, run output. **Not ported** |
| U2 | `.gitignore` | 97ae076b | modified, +5 (U2 D4; brief §3.6) |
| U2 | `tests/test_walk_forward_gate_core.py`, `tests/test_walk_forward_gate_stats.py` | 48b47eec, 139725bf | new |
| U2 | `tests/fixtures/wf_gate/u2/**` (9 files) | see §7 | new |
| U2 | `data/wf_gate_u2_logs/**` (6 files: cal_config.json 07f35514, calibration_default.err a92ddec1, core_tests.txt 3d37f6ff, final/list.txt 9c02c723, final/mutants.time 93548890, stats_tests.txt d1684ace) | — | new, evidence. **Not ported** (U2 READY `:145`: "not for commit") |
| U3 | `tests/test_walk_forward_gate_apply.py`, `tests/test_walk_forward_gate_loop_hook.py`, `tests/fixtures/wf_gate/u3/u3_doubles.py` | 3ce68971, 844e6535, cd6b073d | new |
| U4 | `scripts/diagnostics/e2e_build_run_copy.py` | ee9db7db | modified, +26 (the Step 3 label-block check) |
| U4 | `scripts/diagnostics/e2e_step2_local.py` | 79f74d83 | new |
| U4 | `selfplay_orchestrator.py` | cf0c5048 | modified, +67 |
| U4 | `utils/step1_screen.py` | 2f7caeb4 | modified, +33/-1 |
| U4 | `window_optimizer.py` | c2bf42f4 | modified, +7 |
| U4 | `tests/test_gate_reservation.py`, `tests/test_search_horizon.py`, `tests/test_step2_provenance.py`, `tests/fixtures/wf_gate/u4/u4_fixtures.py` | 62aed06e, 23911f57, 9666d33b, 3c4d605d | new |
| T | `docs/drafts/item7_v1/t_blind_evidence/**` (17 files) and `tests/fixtures/wf_gate/blind/**` (6 files) | see §7 | new |

Row A1 says "and fixtures" and "READY_ITEM7_U1..U4 and T" without file names. Those files are listed in §7.

## 2. What was brought in, and the merges (step 2)

`git log 75dc413..56c5ee7` has 23 commits, and `75dc413` is an ancestor of main. For each changed path I checked whether
main had changed it since `75dc413`:

- **65 files copied unchanged.** Each is either new, or main has not touched it since `75dc413`
  (`e2e_step3_harness.py`, `e2e_step5_shim.py`, `e2e_walk_forward.py`, `e2e_walk_forward_selftest.py`,
  `watcher_loop.py`, `watcher_applied_record.py`, `e2e_build_run_copy.py`: 0 commits each). The sha256 after the copy
  equals the source for all 65 (§7).
- **5 files three-way merged** (`git merge-file`, main as ours, `75dc413` as base, the lane as theirs):

| Path | main commits since 75dc413 | Result |
|---|---|---|
| `agents/watcher_agent.py` (U3) | 1 (`71fc169` WATCHER V2 hand-down) | clean, no conflict. **Owner-by-hand file: the owner lands it by hand.** The patch against main is `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch` (sha256 5af1a40a) |
| `selfplay_orchestrator.py` (U4) | 2 (`406c889`, `aa29a31`) | clean, no conflict |
| `.gitignore` (U2) | 1 (`56c5ee7` discovery boundary) | conflict at the end of the file (both appended). Resolved by keeping both blocks |
| `utils/step1_screen.py` (U4) | 1 (`56c5ee7`, attack s95x B1: one read of the dataset) | 1 conflict, resolved by hand |
| `window_optimizer.py` (U4) | 3 (`aa29a31` hash policy, `07e018b`, `56c5ee7`) | 1 conflict, resolved by hand |

**Hunk by hunk** (main → port):

*`agents/watcher_agent.py`* (owner-by-hand), one hunk at `:3166-3173`. The lane's change applies verbatim to main's
`_run_step_streaming`: `_n1.arm_launch(step)` is wrapped in `try`/`except Exception`. On an exception it calls
`_lh.launch_failed(...)` and `_lh.refuse(...)` when a loop context `_lh` exists (`:3161-3162`, main code), then
re-raises. With no loop context (`_lh is None`) it only re-raises, which is main's behaviour today.

*`.gitignore`*: main's last block, `!configs/discovery_boundary.json` (`:185-187`), is kept. U2's four lines follow it:
a comment, `gate_state/`, `data/wf_gate/`, `!configs/walk_forward_gate.json`. U2 marks this file owner-by-hand
(`READY_ITEM7_U2_20261201.md:145`).

*`utils/step1_screen.py`*, four hunks:
1. `:183-185` adds the dataclass field `reservation_binding` (lane, verbatim).
2. `:270-272` adds `_reservation_check_block(self.dataset_path, s0, s1)` at the end of `check_block` (lane, verbatim).
3. `:437-458` adds the helpers `_reservation_bind` and `_reservation_check_block` (lane, verbatim).
4. `:474` is **the resolved conflict.** Main replaced the second `open(dataset_path)` with one read, hashed and parsed
   (`raw`). The lane had put `binding = _reservation_bind(dataset_path)` before its own second read. The port keeps
   main's one-read parse and places the binding call just before it. Note: `check_dataset` (U4) reads the file again
   to bind it, so with the reservation the screen reads the dataset twice. Main's s95x B1 fix wanted one read for the
   hash and the parse; that still holds, and the binding read is a separate check. Whether the extra read matters to
   s95x B1's intent is UNVERIFIED.
5. `:514-515`: `reservation_binding=binding` is passed to `ScreenPlan` (lane, verbatim).

*`window_optimizer.py`*, one hunk. Main (`aa29a31`) moved the train/holdout split from the end of
`run_bayesian_optimization` to before the config write, and parses the bytes read before dispatch. The lane's
copy of the old split block is dropped. Its seven lines (comment plus `_gr_check_range(...)`) go in after main's
`split_point = ...` at `:1310`, before `train_data` and before any history file is written (`:1311-1317`). The second
split in `run_with_config` (`:1744` area) is unguarded, as in the lane (U4 O1).

*`selfplay_orchestrator.py`*: five lane hunks, applied without change. They are the config fields
`survivors_generation_dir`, `survivors_dataset`, `horizon_source`; the `_check_survivors_reservation` call and
method; the `check_sieve_params` call in `_run_outer_episode`; and the CLI flags and overrides.

## 3. Reports, brief and fixtures (step 3)

All seven reports are at their own paths, unchanged: `BUILD_BRIEF_ITEM7_LANE1_20261201.md` (3897b100),
`READY_ITEM7_U1_DRIVER_20261201.md` (9d30e158), `READY_ITEM7_U2_20261201.md` (20887e21), `READY_ITEM7_U3_20261201.md`
(aca8199e), `READY_ITEM7_U4_20261201.md` (199ceb83), `READY_ITEM7_T_20261201.md` (7cb0a3a1). So are
`t_blind_evidence/**` and every fixture under `tests/fixtures/wf_gate/{u1,u2,u3,u4,blind}/`.

## 4. Tests (step 4)

**Method.** Every suite that names a touched module was run twice, each copy built from `56c5ee7`: once on main
unchanged (**base**) and once with the port's 71 files laid over it (**port**). 82 suites ran on port and 74 on base;
the 8 new suites do not exist on base. There were 7 lanes per side, each its own clone under the ignored `.proof/`
folder, plus separate clones for the U1 driver selftest. The run was CPU-only. Load reached about 120 on 22 cores, so
timing-sensitive gates may be affected. Not run: `tests/test_gate12_gpu_gate.py` (GPU) and
`tests/test_watcher_llm_integration.py` (needs an LLM service; UNVERIFIED whether it touches anything here).

A **variant** was also run, **portD1**: the port plus the setting U4 recommends in its D1, in the proof copy's
`configs/walk_forward_gate.json` only. The setting is `reservation_foreign_dataset: admit_disjoint_dates`, with
`dates` on A `[2007-06-13, 2014-04-29]` and B `[2014-04-30, 2021-03-16]`. Those dates were checked against main's
`daily3.json` (sha256 513648160d… = the reservation's sha; rows 4402, 9427, 9428, 14452). **The port's committed
config is unchanged** (§6, open point P-A).

### 4.1 The lane's own suites

| Suite | port (committed config) | Notes |
|---|---|---|
| U1 selftest, W section | **refused at W1**, rc 1, 3 s | `e2e_build_run_copy.py` refused the synthetic fixture with `DATASET_MISMATCH`, and the W section stops at the first failure |
| U1 selftest, W section, **portD1** | **108/108** (5,054 s) | base (main's selftest, no G section): 108/108 (5,079 s) |
| U1 selftest, G section | 24/27 | fails: (a) "gate module absent", stale (below); (b) G01 control and (c) R0 two-arm run, both `DATASET_MISMATCH` on the synthetic fixture |
| U1 selftest, G section, **portD1** | **80/82** (2,555 s) | fails: (a) as above; (d) W7 "main tree git status unchanged" (below) |
| `test_walk_forward_gate_core.py` (U2) | 22/24 | real U3 I/O module (not U2's double). See F3 and F4 in §4.3 |
| `test_walk_forward_gate_stats.py` (U2) | 9/9 | |
| `test_walk_forward_gate_apply.py` (U3) | 72 passed, 1 skipped | |
| `test_walk_forward_gate_loop_hook.py` (U3) | 16/16 | |
| `test_gate_reservation.py` (U4) | 16/17 | `test_g11_step1_split` fails. **With fix 1: 17/17** (§4.4) |
| `test_search_horizon.py` (U4) | 11/11 | |
| `test_step2_provenance.py` (U4) | 13/13 | |
| `test_walk_forward_gate_blind.py` (T) | **92/212** (120 failed) | written from the brief alone. Causes in §4.3 |

### 4.2 Existing suites of the touched files

**61 suites give the same result on base and port.** 37 pass on both; 24 fail on both with the same exit code:
`test_ch14_diag_land_defaults`, `test_c13_audit_result_g`, `test_hash_fields_b7_b9_b10_b11`,
`test_loop_entry_replay`, `test_registry_ll_register`, `test_s172_phase5_d6_production_adapter`,
`test_s172_d6_2_checkpoint_reconciliation`, `test_seed_domain_cursor_amendment`, `test_step1_search_record_stage1`,
`test_why_report_runner`, `test_loop_wiring`, `test_s172_phase5_d3_5_finalizer`, `test_ll6_inference_bundle`,
`test_s172_run4_routing_patch`, `test_s172_window_anchor_brief_i`, `test_s172_phase5_d6_threshold_path`,
`test_s172_miner_seed_start`, `test_step1_random_screen`, `test_pwc_backup_stage3`, `test_s172_admission_binding`,
`test_s172_phase5_d1_engine`, `test_s172_phase6_p05_dataset_authority`, `test_s172_threshold_propagation`,
`test_why_report_auto`. They already fail on main in a fresh clone. Their cause was not investigated (UNVERIFIED;
U4 measured the same for three of them, "fresh clone lacks untracked main-tree files", `READY_ITEM7_U4:140`).

**10 existing suites change from pass to fail with the port:**

| Suite | base | port | Cause (from the logs) |
|---|---|---|---|
| `tests/test_step1_screen.py` | 16 PASS | 7 PASS / 9 FAIL | `DATASET_MISMATCH` ×27: the synthetic fixture is not the reserved dataset (U4 D1) |
| `tests/test_discovery_boundary.py` | 28 PASS | 7 PASS / 21 FAIL | `DATASET_MISMATCH` ×85: same cause, through `build_screen_plan` (F1) |
| `tests/test_chapter1_p0_corrections.py` | 12/12 | 10/12 | `DATASET_MISMATCH` (200-record fixture) |
| `tests/test_hash_policy_b1_b6.py` | 12 passed | 8 passed / 4 failed | `DATASET_MISMATCH` in the Step 1 child |
| `tests/test_step0_trse_repair.py` | 44/44 | 40/44 | `DATASET_MISMATCH` |
| `scripts/diagnostics/e2e_step3_selftest.py` | 18/18 | B1 fails (`DATASET_MISMATCH`, 420 synthetic rows), then the chain fails and crashes on the missing copy | U4 measured this (`READY_ITEM7_U4:139`) |
| `tests/test_selfplay_nn.py all` | 46/46 gates, 59/59 mutants | 21/46 gates, 22/59 mutants | `HORIZON_UNKNOWN` ×237 in the per-gate logs: the fixtures' survivors files have no generation folder (U4 D2, "the largest behaviour change in U4") |
| `tests/test_why_report_flags.py` | 32 passed | 31 passed / 1 failed | `test_argv_builders_unchanged` lists every line added to `watcher_agent.py` and admits only registered patches (`:610-640`). U3's seven lines are not registered (16 found, 9 expected). Fix: register U3's lines, as each earlier watcher patch did. Not done here; it is a separate change, and it touches a test of an owner-by-hand file |
| `tests/test_gate12_cleantree_admission.py` | 31/31 | 30/31 | `W-NO-WEAKENING` compares the working `.gitignore` with HEAD's (`:938-960`). Any uncommitted `.gitignore` edit fails it. None of its residue patterns was added. Expected green once `.gitignore` is committed (UNVERIFIED: not committed here) |
| `tests/test_s172_phase4_coordinator.py` | 63/63 | 62/63 | gate 22 reads `git status --porcelain` and admits only an allowlist of changed `.py` files (`:1626-1629`, `:2417`). Any uncommitted `.py` file fails it. Expected green once committed (UNVERIFIED) |

**portD1 re-run of the six `DATASET_MISMATCH` suites:** see §4.5.

### 4.3 Findings from the tests (measured facts; none fixed here)

- **F1 · The reservation refuses main's discovery prefix (NEW).** On main, a screen run may only read the
  4402-row prefix file (row 100; `configs/discovery_boundary.json`). U4's binding admits the reserved dataset by sha,
  or a copy or append whose first 18,068 (date, session) keys hash to the reserved map
  (`utils/gate_reservation.py:232-246`). A shorter prefix fails both, so under the committed default
  (`reservation_foreign_dataset` unset = `refuse`) it is refused with `DATASET_MISMATCH` in `build_screen_plan`
  (`utils/step1_screen.py:474`). That is every screen run main admits. Shown by code read. The real prefix file was
  not built here, since building it would write real draws into a file, so the end-to-end refusal on the real prefix
  is UNVERIFIED. `test_discovery_boundary` going from 28/28 to 7/28 on synthetic data is consistent with it. Under
  `admit_disjoint_dates` the prefix (2000-01-01 to 2007-06-12) is admitted as `foreign_disjoint_dates` with
  `offset_valid: false` (`:248-262`), and its blocks are then **not** range-checked (`check_range`, `:339-340`).
  The discovery boundary still bounds them. As a prediction about hit rate: either setting leaves slice A unseen by
  the screen. The difference is only whether the screen can run at all.
- **F2 · Gate → driver hook missing (NEW as measured).** The U1 driver refuses every two-arm run unless
  `agents/walk_forward_gate.py` provides callable `check_reservation` and `search_input_horizon`
  (`scripts/diagnostics/e2e_walk_forward.py:905-947`). U2's module has neither (G-section refusal text in
  `.proof/res/selftest_portD1_G.log`). The driver's G tests pass through a stub (`E2E_WF_GATE_HOOKS`,
  `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt`). So with the real modules, every gate try's wf child would
  refuse. The brief assigns the fix (`BUILD_BRIEF…:73`: "U1's name governs and U4 adds the alias"); it was not done.
  The G check "gate module absent (this tree has no agents/walk_forward_gate.py)" (`e2e_walk_forward_selftest.py:1004`)
  is stale on any tree where U2's file exists.
- **F3 · STOP clear spelling (NEW).** U3's `clear_stop` writes `"event": "CLEAR"`
  (`agents/walk_forward_gate_io.py:669`). U2's `_stop_intervals` looks for `"clear"` or `cleared_utc`
  (`agents/walk_forward_gate.py:1146`). After the first STOP is cleared, U2 sees the stop as never ended, and every
  later Chapter 13 request is classed `STOPPED` (`test_G35_intake_classification`: `STOPPED` where
  `FOREIGN_WORKSPACE` was expected). It fails closed, but intake stays dead after any clear. U3 has its own epoch
  reader (`walk_forward_gate_io.py:679`) that U2 does not use. U2 listed this as reconcile point 2.
- **F4 · Lock re-entry code.** U3 raises `LOCK_REENTRY` when the same process takes `instance_lock` twice. U2's
  `test_serve_holds_instance_lock_and_reconciles` expects `LOCK_BUSY`. This is a test-versus-interface difference;
  which code governs is a merge call.
- **F5 · Blind suite (T), 120 failures, by cause** (counts of `E` lines, `.proof/res/port__test_walk_forward_gate_blind.log`):
  - 53 call `check_range` with no dataset. The brief makes `dataset_path` optional (`BUILD_BRIEF…:174`); U4 refuses
    "no dataset named" (`gate_reservation.py:345-348`). This is a U4 departure, deliberate fail-closed, not in U4's list.
  - 26 hit `JOURNAL_FIELD_RESERVED: schema`. The brief puts `schema` among a journal record's common fields
    (`:138`) and says `journal_append` adds `seq`, `time_utc`, `prev_sha` (`:129`). U3's `journal_append` refuses a
    caller-supplied `schema`. This is a U3 departure.
  - 22 hit `CONFIG_UNKNOWN_KEY ['grader_command', 'wf_command']`. Those keys are T's own; the brief has neither. U2
    uses `wf{}` and `grader{}` (D10). A T assumption.
  - 4 hit `BAD_CHALLENGER: unknown challenger key(s) ['kind','reason','settings']`. The brief gives no challenger
    shape; U2 uses `{case, slice, changes}` (D11). A T assumption.
  - Others, each one or two: `RESERVATION_INVALID` (T fixtures with slices past `record_count`); `entitlement_due`
    and the rollback/checkpoint attribute shapes (U3 interfaces); `PRE_INTAKE` and the requests-mirror timing (U2);
    `test_io_state_root_refused[<main tree>/gate_state]`. That last one is environmental: the proof copies are
    separate clones, not git worktrees of the main tree, so `main_tree_of` (`walk_forward_gate_io.py:202-213`) finds
    the clone itself. On a worktree of main it is expected to pass (UNVERIFIED).
  - A per-test sort into "code departs from the brief" and "T assumed beyond the brief" was not done for every one
    of the 120 (UNVERIFIED beyond the groups above).
- **F6 · W7 in the G section (portD1).** "main tree git status unchanged" failed. The main tree's
  `docs/exchange/LEDGER.md` was modified at 17:51:11 during the run (`stat`), by another session; this task wrote
  nothing there. The W runs, which spanned the same minute, passed their W7. So the cause is UNVERIFIED.

### 4.4 Fix 1 (a separate, listed change; NOT applied to the port)

`tests/test_gate_reservation.py::test_g11_step1_split` lifts the split code out of `run_bayesian_optimization` by its
shape at `75dc413` (a `with open(lottery_file)` statement, `:258-261`). Main's `aa29a31` replaced that statement, so
`max()` of an empty list raises. The draft fix picks the block from `if _lottery_raw is None:` to the `for` loop that
writes the history files, and prepends `_lottery_raw = None`. The gate and its mutant are unchanged. Patch:
`.proof/fix1/FIX1_test_gate_reservation.patch` (sha256 e40d1f8b), copied beside this report as
`docs/drafts/item7_v1/port_s97a/FIX1_test_gate_reservation.patch`. **Measured in a proof copy: 17/17.**

### 4.5 portD1 re-run of the six `DATASET_MISMATCH` suites

Run in separate proof copies with the variant config. The port's files are unchanged.

| Suite | base | port | portD1 |
|---|---|---|---|
| `tests/test_step1_screen.py` | 16/16 | 7/16 | **16/16** |
| `tests/test_chapter1_p0_corrections.py` | 12/12 | 10/12 | **12/12** |
| `tests/test_hash_policy_b1_b6.py` | 12 passed | 8 passed / 4 failed | **12 passed** |
| `tests/test_step0_trse_repair.py` | 44/44 | 40/44 | **44/44** |
| `scripts/diagnostics/e2e_step3_selftest.py` | 18/18 | B1 fails, chain crashes | **18/18** |
| `tests/test_discovery_boundary.py` | 28/28 | 7/28 | **18/28** |

`test_discovery_boundary` under portD1 has two causes:
- Nine gates (G-INSIDE, G-EDGE, G-SELEND, G-WINDOW, G-WS-MAX, G-SESSIONS, G-ANCHOR-MIN, G-PREFIX, G-NO-ENV) feed
  synthetic 6000-row histories whose dates run into slice A's span ("record 5440 has a date inside slice A's span").
  Even `admit_disjoint_dates` refuses those before the discovery boundary is reached.
- G-NONSCREEN fails because `window_optimizer.py differs from 549b73a outside the s95f screen-guarded blocks`: that
  gate pins the file's text, and U4's split check (`:1311-1317`) is outside those blocks. It needs registering, like
  `test_why_report_flags`.

So the setting alone does not make main's discovery-boundary suite green. Its fixtures, or the reservation's
treatment of them, need a decision (P-A, P-B). `test_selfplay_nn` was not re-run: its failures are
`HORIZON_UNKNOWN` (U4 D2), which this setting does not touch.

## 5. U2's departures from the brief (step 5; not settled here)

Each was checked in the ported files. "Brief" cites `BUILD_BRIEF_ITEM7_LANE1_20261201.md`; "code" cites
`agents/walk_forward_gate.py` unless named.

| # | Brief says | Code does | Recommendation |
|---|---|---|---|
| D1 | Grader output in `tries/<s>/<i>/grade/<arm>/origin_<j>/`, with `grader.log` in the same folder (`:252`) | Output goes to `…/origin_<j>/out/`; the log and the inputs sit one level up (`:761-765`) | Accept and amend the brief. It is forced: the grader refuses an existing out-dir (`scripts/diagnostics/e2e_grader.py:1029`, U2's citation; UNVERIFIED here) |
| D2 | `TRY_ENDED.verdict` is `PASS\|FAIL\|INSUFFICIENT\|ERROR`, with a separate `published` field `PASS\|CONTINUE` (`:143`) | Under `continue_only`, `verdict` itself is written as `PASS` or `CONTINUE` (`:971-972`), and `published` too (`:973`). The four-valued verdict is only in the sealed `gate_result.json`. Exit 3 only under `full` (`scripts/walk_forward_gate.py:125-126`) | Owner's call with the release rule (P1). The brief already had a separate `published` field for the visible value, so U2's change to `verdict` is not needed for secrecy if the journal is itself sealed. Recommend: keep the brief's shape if the journal is sealed between tries, else keep U2's |
| D3 | No calibration path in `GatePaths` (`:104-118`) | `<state_root>/calibration/<geometry_sha256>.json` (`:888-889`); CLI `--calibrate` (`scripts/walk_forward_gate.py:102-113`) | Accept; add it to the brief's §2.5 table |
| D4 | `.gitignore`: two lines (`:300`) | Three lines plus a comment, adding `!configs/walk_forward_gate.json` (merged `.gitignore`) | Accept. `*.json` is ignored at `.gitignore:41` (U2's measurement), so the reservation file would otherwise be untracked |
| D5 | wf flag names: U1 defines (§2.2) | `--arms-file`, `--gate-declaration`, `result_file` are config values (`configs/walk_forward_gate.json` `wf{}`); the arms-file body is `tfm.gate.arms_file.v1` (`:953-962`) | Accept. Check that the body matches what U1's driver reads (G-section preflight passed with U1's own arms files; the gate-written body was not fed to the real driver: UNVERIFIED) |
| D6 | `REQUEST_SEEN.class` from a fixed enum (`:145`) | Uncounted cycles are classed `REPLAY` (`:1212-1213`); extra fields `kind`, `path`, `created_at` | Accept `REPLAY`'s reuse but record it in the brief; the extra fields are additive |
| D7 | `ENTITLEMENT` fields (`:147`) | `trigger_policy` = `entitlement_due_rule`; under `continue_only` any case-R non-PASS sets `state: off` (`:1299-1307`) | Owner's call with P1. Under `continue_only` it is a needed consequence |
| D8 | `test_supermartingale` as a `pass_test` (`:315-316`) | Replaces the paired leg only; the chance leg stays exact binomial (`agents/walk_forward_gate_stats.py:1-26`, `decide` `:125-170`) | Accept, citing plan v3 Q1.D; record in the brief |
| D9 | Six public functions (§2.4, `:216-221`) | Nine more public functions; `serve(..., max_cycles=None)` | Accept; the six frozen signatures are unchanged |
| D10 | Config keys (§4) | More keys (`:161-172`): `incumbent_defaults`, `block_signflip_max_blocks`, `calibration_seed`, `calibration_real_arm_pools`, `intake_counted_labels`, `consumer{}`, `inspected_seed`, `wf{}`, `grader{}`, `lock_timeout_s`, `forbidden_child_tokens` | Accept (no hardcoding, CLAUDE.md rule 4). Note: `intake_counted_labels: []` means no cycle counts until Lane 3 |
| D11 | No challenger shape | `tfm.gate.challenger.v1 {case, slice, changes}` (`:425-478`) | Accept; put the shape in the brief so T and later lanes can write to it (F5: T guessed another shape) |

**Departures not in U2's list (NEW):**

| # | Where | Brief / rule | Code | Recommendation |
|---|---|---|---|---|
| D12 | `scripts/walk_forward_gate.py:103-104` | CLAUDE.md §1 rule 4 (no hardcoding); D10's own "every value the code reads is config" | `--calibrate` with no `--blocks` uses `[628]*6 + [629]*2` (sum 5,026 = slice A's length) | Derive the default from the active slice and a config block count, or make `--blocks` required |
| D13 | `agents/walk_forward_gate.py` (absent functions) | Brief `:73`: U1's names govern, U4 adds the alias | `check_reservation`, `search_input_horizon` absent (F2) | Add the two functions as thin aliases over `utils.gate_reservation.check_range` and `utils.search_horizon.horizon_exclusive`, matching U1's signatures (`READY_ITEM7_U1_DRIVER:171-174`) |
| D14 | `agents/walk_forward_gate.py:1146` | Brief `:257` gives only the stop set-line fields | Reads `event == "clear"`; U3 writes `"CLEAR"` (F3) | Use U3's epoch reader (`walk_forward_gate_io.py:679`) so there is one reader |

Departures by other units, found in passing (for the merge list, not judged here): U4's `check_range` requires a
dataset (F5); U3's `journal_append` reserves `schema` (F5); the brief's `watcher_agent --loop-gate-settings`
(`:301`) is built in `agents/watcher_loop.py:2152` (an argument group added to WATCHER's parser), not in
`watcher_agent.py`.

## 6. Code defaults stay off (step 6)

Nothing in the gate applies a change unless a switch is set:

- **apply** is `"off"` in the committed config (`configs/walk_forward_gate.json:6`), and that is also the code default
  (`agents/walk_forward_gate_apply.py:81`). `apply_pass` refuses `APPLY_OFF` before writing anything
  (`walk_forward_gate_apply.py:600-601`), and so does `retrain_intent` (`:882-883`). Applying also needs the loop's N1
  record (`:602-603`, `:884-885`).
- **Promotion** also needs a passing calibration record (`promotion_requires_calibration: true`); with the defaults it
  does not pass, so no promotion is possible (`READY_ITEM7_U2:112`).
- **Chapter 13 requests** are `"off"` (config `:46`). Intake stays in `SETUP`, not `LIVE_INTAKE`
  (`walk_forward_gate.py:1315`).
- **fleet_route** admits only `"off"` (`walk_forward_gate.py:183`). Case G is refused (`:497`). Child argv with
  `--run-pipeline`, `watcher_agent.py`, `ssh`, `scp` or `launch_fleet_manual.sh` is refused (`:638-648`; config
  `forbidden_child_tokens`).
- **A try cannot run as committed:** `wf.base_args` is empty, so it refuses `WF_ARGS_INCOMPLETE`; `consumer` is
  unset (config `description`, `READY_ITEM7_U2:142`). There is also F2.
- **The loop hook** is off unless `--loop-gate-settings` is given (`agents/watcher_loop.py:2152`, default `None`;
  `:1156`; `:1932`). Without it there is no gate import and no context key.
- **`watcher_agent.py`** behaves as today when there is no loop context (§2).
- The gate service runs only when someone starts `scripts/walk_forward_gate.py --serve` (plan Q11: the owner starts
  it once).

**The one part that is on by default, by design: the slice reservation (U4).** Plan v3 §B.2b
(`PLAN_ITEM7_v3_20261201.md:191-196`): read by default, "No off switch", "Dataset mismatch is a refusal". It applies
nothing. It refuses, and it changes the behaviour of these existing default paths:

- the Step 1 split (`window_optimizer.py:1311-1317`);
- the cheap screen (`utils/step1_screen.py:272`, `:474`);
- the Step 3 builder (`scripts/diagnostics/e2e_build_run_copy.py`);
- selfplay survivors and outer episodes (`selfplay_orchestrator.py`, the `_check_survivors_reservation` and
  `check_sieve_params` calls).

Measured consequences are in §4.2 and F1. The reservation reads `configs/walk_forward_gate.json`; if that file is
missing, every one of these paths refuses `RESERVATION_MISSING` (`utils/gate_reservation.py:155-171`).

**Open points for the owner (not settled here):**

- **P-A:** foreign datasets, `refuse` vs `admit_disjoint_dates` with dates on A and B. This is U4 D1. F1 makes it
  urgent: under `refuse`, main's discovery-prefix screen cannot run.
- **P-B:** a prefix-aware binding. It would admit a shorter file whose keys are the first n reserved keys, with
  offsets valid, so the discovery prefix keeps its positions and is range-checked. That needs the reserved key list
  (dates and sessions only) or the reserved file at check time; today only the hash of the full map is stored. It may
  change plan v3 §B.2b.
- **P-C:** selfplay inputs with no generation (U4 D2).

## 7. File list for a landing, with sha256 before and after

"Source" is the lane file. "Port" is the file in this folder. "Main" is `56c5ee7` ("-" = new path).

| Path | From | 75dc413 | Main 56c5ee7 | Source | Port | |
|---|---|---|---|---|---|---|
| `agents/walk_forward_gate_apply.py` | s38_U3 | - | - | 418e9ae4 | 418e9ae4 | copied |
| `agents/walk_forward_gate_io.py` | s38_U3 | - | - | bf14ca21 | bf14ca21 | copied |
| `agents/walk_forward_gate.py` | s38_U2 | - | - | 3188a7b6 | 3188a7b6 | copied |
| `agents/walk_forward_gate_stats.py` | s38_U2 | - | - | f755084f | f755084f | copied |
| `agents/watcher_agent.py` | s38_U3 | ad0dda0d | 3f988a1e | e5bf59bc | 53afd367 | **merged** |
| `agents/watcher_applied_record.py` | s38_U3 | 67705094 | 67705094 | 468ab04b | 468ab04b | copied |
| `agents/watcher_loop.py` | s38_U3 | 8276dc67 | 8276dc67 | 7a134870 | 7a134870 | copied |
| `configs/walk_forward_gate.json` | s38_U2 | - | - | 2d281aa3 | 2d281aa3 | copied |
| `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` | s37a_lane1brief | - | - | 3897b100 | 3897b100 | copied |
| `docs/drafts/item7_v1/READY_ITEM7_T_20261201.md` | s38_T | - | - | 7cb0a3a1 | 7cb0a3a1 | copied |
| `docs/drafts/item7_v1/READY_ITEM7_U1_DRIVER_20261201.md` | s37b_lane1driver | - | - | 9d30e158 | 9d30e158 | copied |
| `docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md` | s38_U2 | - | - | 20887e21 | 20887e21 | copied |
| `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md` | s38_U3 | - | - | aca8199e | aca8199e | copied |
| `docs/drafts/item7_v1/READY_ITEM7_U4_20261201.md` | s38_U4 | - | - | 199ceb83 | 199ceb83 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane1.txt` | s38_T | - | - | 75a4affe | 75a4affe | copied |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane2.txt` | s38_T | - | - | 4009a4b5 | 4009a4b5 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane3.txt` | s38_T | - | - | 5feb87bc | 5feb87bc | copied |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane4.txt` | s38_T | - | - | 068fbeaa | 068fbeaa | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_after_accepted.txt` | s38_T | - | - | 61d972fc | 61d972fc | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_closed.txt` | s38_T | - | - | 213d9f4a | 213d9f4a | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_no_rehash.txt` | s38_T | - | - | 00e79654 | 00e79654 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_overwrite.txt` | s38_T | - | - | c3f32876 | c3f32876 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_chain_check.txt` | s38_T | - | - | 2bddff84 | 2bddff84 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_root_check.txt` | s38_T | - | - | ff4713d1 | ff4713d1 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_pretty_json.txt` | s38_T | - | - | f0c81ac9 | f0c81ac9 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_stop_takes_journal_lock.txt` | s38_T | - | - | 5b4c9c92 | 5b4c9c92 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_NONE.txt` | s38_T | - | - | 65f18dc0 | 65f18dc0 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_active_unchecked.txt` | s38_T | - | - | 3335cd19 | 3335cd19 | copied |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_closed_interval.txt` | s38_T | - | - | 97e2b8bb | 97e2b8bb | copied |
| `docs/drafts/item7_v1/t_blind_evidence/SHA256SUMS_prefix.txt` | s38_T | - | - | cbcd07af | cbcd07af | copied |
| `.gitignore` | s38_U2 | 113b4445 | ecb98f2d | 97ae076b | d8b54118 | **merged** |
| `scripts/diagnostics/e2e_build_run_copy.py` | s38_U4 | bd4d1ae8 | bd4d1ae8 | ee9db7db | ee9db7db | copied |
| `scripts/diagnostics/e2e_step2_local.py` | s38_U4 | - | - | 79f74d83 | 79f74d83 | copied |
| `scripts/diagnostics/e2e_step3_harness.py` | s37b_lane1driver | abae66ac | abae66ac | d887457d | d887457d | copied |
| `scripts/diagnostics/e2e_step5_shim.py` | s37b_lane1driver | 302dcec9 | 302dcec9 | 78a96a51 | 78a96a51 | copied |
| `scripts/diagnostics/e2e_walk_forward.py` | s37b_lane1driver | 3640f845 | 3640f845 | eca28835 | eca28835 | copied |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | s37b_lane1driver | c10d971d | c10d971d | ac0a6f33 | ac0a6f33 | copied |
| `scripts/walk_forward_gate.py` | s38_U2 | - | - | 71ad3061 | 71ad3061 | copied |
| `selfplay_orchestrator.py` | s38_U4 | 73288a79 | cdccbb75 | cf0c5048 | ee0d8662 | **merged** |
| `tests/fixtures/wf_gate/blind/fake_grader.py` | s38_T | - | - | 09c06a66 | 09c06a66 | copied |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | s38_T | - | - | 6cfa4f42 | 6cfa4f42 | copied |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py` | s38_T | - | - | 0dc31c1f | 0dc31c1f | copied |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_reservation.py` | s38_T | - | - | 15de498b | 15de498b | copied |
| `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py` | s38_T | - | - | b12659b1 | b12659b1 | copied |
| `tests/fixtures/wf_gate/blind/wfgb_common.py` | s38_T | - | - | eb24cf12 | eb24cf12 | copied |
| `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` | s37b_lane1driver | - | - | 43c0ae6e | 43c0ae6e | copied |
| `tests/fixtures/wf_gate/u2/cli_with_doubles.py` | s38_U2 | - | - | 1fbd82a3 | 1fbd82a3 | copied |
| `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py` | s38_U2 | - | - | 2230b584 | 2230b584 | copied |
| `tests/fixtures/wf_gate/u2/doubles/search_horizon.py` | s38_U2 | - | - | 36310a2e | 36310a2e | copied |
| `tests/fixtures/wf_gate/u2/doubles/step2_provenance.py` | s38_U2 | - | - | 58c247ca | 58c247ca | copied |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py` | s38_U2 | - | - | 149e5e38 | 149e5e38 | copied |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py` | s38_U2 | - | - | 2cc2427b | 2cc2427b | copied |
| `tests/fixtures/wf_gate/u2/fake_wf.py` | s38_U2 | - | - | 0927b9d0 | 0927b9d0 | copied |
| `tests/fixtures/wf_gate/u2/harness.py` | s38_U2 | - | - | 0c98ed69 | 0c98ed69 | copied |
| `tests/fixtures/wf_gate/u2/run_mutants.py` | s38_U2 | - | - | 05424cd2 | 05424cd2 | copied |
| `tests/fixtures/wf_gate/u3/u3_doubles.py` | s38_U3 | - | - | cd6b073d | cd6b073d | copied |
| `tests/fixtures/wf_gate/u4/u4_fixtures.py` | s38_U4 | - | - | 3c4d605d | 3c4d605d | copied |
| `tests/test_gate_reservation.py` | s38_U4 | - | - | 62aed06e | 62aed06e | copied |
| `tests/test_search_horizon.py` | s38_U4 | - | - | 23911f57 | 23911f57 | copied |
| `tests/test_step2_provenance.py` | s38_U4 | - | - | 9666d33b | 9666d33b | copied |
| `tests/test_walk_forward_gate_apply.py` | s38_U3 | - | - | 3ce68971 | 3ce68971 | copied |
| `tests/test_walk_forward_gate_blind.py` | s38_T | - | - | 17b0fa9d | 17b0fa9d | copied |
| `tests/test_walk_forward_gate_core.py` | s38_U2 | - | - | 48b47eec | 48b47eec | copied |
| `tests/test_walk_forward_gate_loop_hook.py` | s38_U3 | - | - | 844e6535 | 844e6535 | copied |
| `tests/test_walk_forward_gate_stats.py` | s38_U2 | - | - | 139725bf | 139725bf | copied |
| `utils/gate_reservation.py` | s38_U4 | - | - | cea77dc8 | cea77dc8 | copied |
| `utils/search_horizon.py` | s38_U4 | - | - | 734973f6 | 734973f6 | copied |
| `utils/step1_screen.py` | s38_U4 | 9586f7ce | a7e32312 | 2f7caeb4 | 9116a1ed | **merged** |
| `utils/step2_provenance.py` | s38_U4 | - | - | 0be33344 | 0be33344 | copied |
| `window_optimizer.py` | s38_U4 | 4566f866 | 218c3a40 | c2bf42f4 | 4ccf6358 | **merged** |

**Not for landing:** `data/wf_gate_u2_logs/**` (6 files, evidence) and `data/e2e_wf_selftest_*` (U1 run output). Also
not for landing: `.proof/` (this task's proof copies and logs, excluded through `.git/info/exclude`).

**Owner-by-hand in this list:** `agents/watcher_agent.py` (patch at
`docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch`) and `.gitignore` (U2 marks it owner-by-hand).

**New files of this task:** this report; `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch`;
`docs/drafts/item7_v1/port_s97a/FIX1_test_gate_reservation.patch`;
`docs/drafts/item7_v1/port_s97a/TODO_PATCH_A1_ITEM7_20261204.patch` (the drafted to-do edits; the to-do list itself
was not edited).

## 8. UNVERIFIED

- The landing state: green after commit for `test_gate12_cleantree_admission` W-NO-WEAKENING and
  `test_s172_phase4_coordinator` gate 22 (nothing was committed).
- F1 end to end on the real 4402-row prefix (shown by code read and synthetic suites only).
- The gate's real `--test` path end to end (F2; empty `wf.base_args`; no consumer). No real gate try ran.
- Whether the arms-file body the gate writes is accepted by U1's real driver (D5).
- The 24 suites that fail on base: their causes.
- `e2e_grader.py:1029` (U2's citation for D1) was not re-read.
- F5: the full per-test sort of the blind failures.
- F6: the cause of the G-section W7 failure.
- Under a load of about 120 on 22 cores, timing-sensitive gates may differ from a quiet box. No failure above was
  attributed to timing, but that was not ruled out per gate.
- Writes outside this folder made by test suites: main's own suites write under `/tmp` (for example
  `/tmp/ch1_p0_fixture_*`, `/tmp/step0_trse_repair_*`); the blind suite uses `~/.cache/tfm_wf_gate_blind`, which is
  now an empty folder (mtime 17:58). Neither was deleted, under the task's rule. Nothing was written to the main tree;
  checked: no `gate_state/`, and `git status` shows only the `LEDGER.md` edit from another session.

No result here judges the gate by recovering a seed. The gate's yardstick is pool hits against k/1000 on draws the
sieve never saw, and nothing in this port has measured that yet. No gate try ran.
