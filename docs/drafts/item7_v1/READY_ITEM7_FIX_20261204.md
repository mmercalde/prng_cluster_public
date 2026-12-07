# READY: item 7 Lane 1, integration and fix pass (s99f3, 2026-12-04/05)

Team Alpha. Folder `/home/michael/tfm_worktrees/s99f` (= `/mnt/scratch/tfm_worktrees/s99f`), clone of main `5fe26c7`.
The work tree for landing is this folder itself: its uncommitted changes against `5fe26c7` equal those of the proof tree
`.proof/fixed/` (every file checked by sha256), and every change is uncommitted. Nothing was committed or pushed. No GPU, no LLM and no pipeline were used, and no
relay was run. Nothing was written inside `/home/michael/distributed_prng_analysis`. No real draw value was
printed or written.

## Prior record

**Searches run** (scope `/mnt/scratch/tfm_worktrees/s99f` at `5fe26c7`):
- `grep -rliE "walk.forward gate|walk_forward_gate"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`,
  `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`,
  `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.
- The same file set with the patterns `item 7|item7|Item 7`, `release rule|verdict_release|continue_only` and
  `state_root`.
- `grep -nE 'item 7|Item 7|item7' docs/TODO_CONSOLIDATED.md`.
- `ls docs/exchange/to_beta | grep -i item7`.

**Documents found that decide, schedule or record the subject:**
- `docs/TODO_CONSOLIDATED.md:76`, the item 7 row. Lane 1 is BUILT, UNLANDED. It records "NOT RULED: … the
  release rule (what is visible between tries)", and the owner's 2026-12-01 18:30 words: "these are all adjustable
  parameters- remember we should get the code funtioning THEN find out what is broken".
- `docs/exchange/to_beta/X-ITEM7-PLAN_R1_…`, `…R2_…` and `docs/exchange/from_beta/X-ITEM7-PLAN_R2_BETA_REVIEW.md`:
  the plan rounds.
- Section 0b of `docs/TODO_CONSOLIDATED.md`, rows A1 and A2: the unlanded worktrees for item 7.
- Build and audit documents outside main, read for this task:
  - s97a port report `READY_ITEM7_PORT_20261204.md` (sha256 bceed88e7f7b321e…), sections 2 and 4 to 7;
  - s97x attack report `ATTACK_ITEM7_LANE1_20261204.md` (sha256 4b605af000f2f9d8…), sections 1 and 2;
  - the brief `BUILD_BRIEF_ITEM7_LANE1_20261201.md` (sha256 3897b100…) and `PLAN_ITEM7_v3_20261201.md`.

**Labels:**
- Every port finding (F1-F6, D1-D14) and every attack finding is ALREADY RECORDED, in s97a §4.3/§5 and s97x §1.
  This document reports their repair; it does not re-raise them.
- NEW items found in this pass:
  - N-1: ROLLBACK lines lacked `rolls_back` (brief :155).
  - N-2: U3 read config key `incumbent_settings`, while the config names `incumbent_defaults`.
  - N-3: U2 read active.json without U3's check, the P-3b case on U2's side.
  - N-4: the alias `search_input_horizon` skipped the R-9 agreement check.
  - N-5: the run-copy builder read the default gate config even inside a gate try.
  - N-6: committed `wf.base_args` was empty, so every real try refused GEOMETRY_REFUSED.
  - N-7: the U1/U2 arms-file and ARMS_RESULT shapes did not meet (GATE lane report).
  - N-8: G18, where no INSUFFICIENT path was left.
- CHANGES A RULING: none.
  - The release rule (D2/D7) is implemented as the brief's shape by default. U2's shape is a config value. The
    question stays with the owner.
  - The committed geometry (`--block-length 600`) is the plan's stated default (PLAN_ITEM7_v3 :126), not a new rule.

**Not searched:** the host outside this box's folders, ser8 archives, the private repository, and project files
outside the repository.

## 0. Summary

- The gate now works end to end on the merged tree with the real modules. The path is: gate, then the wf child
  (real hooks, reservation, horizon, Steps 3/5 and the vote on CPU), then one counted grader call per arm and
  origin, then aggregate, then the verdict.
- `tests/test_walk_forward_gate_e2e.py::test_real_gate_try_end_to_end` passes. The verdict it produces is on
  synthetic data and says nothing about TFM.
- Every HIGH and MEDIUM attack finding is repaired, and so is every LOW one except P-9. P-9 is ALREADY RECORDED
  (U3 D5), its fix runs well over 20 lines, and it is kept as a strict xfail.
- Every ported s97x attack test fails on the unfixed port and passes now (section 4).
- Suites, fixed tree against base `5fe26c7`, are in section 5. Every suite that was green on base is green on the
  fixed tree, with three exceptions:
  - two "working tree equals HEAD" checks, which are ALREADY RECORDED by s97a §4 and go green once the files are
    committed;
  - one concurrency artifact, which was rerun alone (section 5).
- Owner-by-hand file: `agents/watcher_agent.py`, the port's 7-line merge, unchanged by this pass. Nothing in
  `agent_manifests/` changed. Owner questions are in section 8.

## 1. Resume: what was reused, and how it was checked

The earlier agent s99f2 ran five lanes and was stopped at 21:55. They were in `.proof/lanes/{apply,gate,res,driver,blind}`.
- **The port on the main folder.** All 70 paths of s97a §7 were checked by sha256 against s97a's Port column, in the
  main folder, in `.proof/port_snapshot` and in s97a: 70/70 equal. The code paths do not differ between `56c5ee7`
  and `5fe26c7`: `git diff --stat 56c5ee7 5fe26c7` over agents, utils, scripts, configs and tests is empty.
- **APPLY, GATE and BLIND had finished.** Their final reports, recovered from the transcripts, are in
  `.proof/s99f3/report_*.md`.
  - I diffed each lane against `port_snapshot`. The lanes' file sets do not overlap; the one shared file, the
    config, was merged key by key with no conflict.
  - I merged the lanes into `.proof/integ`, then ran the whole gate suite list on the merged tree in parallel. Green:
    - apply 72p/1s, loop_hook 17, stats 9, core (doubles) 28/28;
    - attack_apply 40p/1xfail, attack_bar 12, attack_stats 58, attack_failopen 10, attack_res 23, attack_leak 11;
    - gate_reservation 22, search_horizon 11, step2_provenance 13.
  - Red: core with real units (17 failed), blind (30 failed). Those were settled in round 2, below.
  - That run is the check that the finished lanes' work is sound together. I reused it as it was.
- **RES and DRIVER had been cut off.** I resumed them on copies of the merged tree as lanes RES-2 and DRIVER-2, plus
  a BLIND-2 lane for the blind suite on the merged code and the U3 follow-ups. The three ran side by side, in the
  foreground. Their reports are in section 3. Each lane re-checked its predecessor's edits against the findings and
  kept or repaired them. The previous RES agent's interrupted TRSE run and the previous DRIVER agent's W, G and e2e
  runs were rerun.
- **The lead's own changes after round 2** (section 3.4) were made in `.proof/fixed`. Each has a test that fails on
  the tree without the change and passes with it.

## 2. Port integration items (s97a §4.3, §4.4, §5)

| ID | What changed (file:line in `.proof/fixed`) | Test, before → after |
|---|---|---|
| F1 | Code fix, not the portD1 setting alone, because only the code fix keeps the discovery boundary exact. A strict prefix is admitted only if its full n-row key map is verified: `utils/gate_reservation.py:341` `_prefix_binding`, with config `reservation.verified_prefixes` `{of_dataset_sha256, key_maps{"4402": …}}` (`:185` `_norm_prefix_maps`, bound to the reserved dataset's sha). Offsets stay valid, so every block is still range-checked. Under portD1 alone they were `offset_valid: false` and not range-checked. `admit_disjoint_dates` is committed for synthetic or foreign data; the code default is to refuse. | test_step1_screen 16/16, test_chapter1_p0_corrections 12/12, test_discovery_boundary 28/28 and the other F1-affected suites are back to base (section 5). attack L-8: FAIL → PASS |
| F2 / D13 | `agents/walk_forward_gate.py:855` `check_reservation`, `:878` `search_input_horizon`: thin aliases with U1 READY §C signatures. The gate try reaches its own wf child only through `WF_GATE_HOOK_CONTEXT`. | selftest G with real hooks 83/83 (section 5). attack R-6: FAIL → PASS |
| F3 / D14 | U2's `_stop_intervals` (`agents/walk_forward_gate.py:1687`) uses U3's `io.stop_intervals` (`agents/walk_forward_gate_io.py:814`). There is now one reader. | attack F-1: FAIL → PASS. Unfixed `test_G35_intake_classification` FAIL → PASS |
| F4 | U3's `LOCK_REENTRY` governs. U2's `test_serve_holds_instance_lock_and_reconciles` now expects it. | unfixed FAIL → PASS |
| F5 | Every one of the 120 blind failures is settled as a code bug or a test assumption. The tables are in the BLIND and BLIND-2 reports (`.proof/s99f3/report_agent-a093….md`; section 3.3). Code bugs fixed: journal `schema` (io `:564`), `check_range` with no dataset (`gate_reservation.py:553`, `:590` `reserved_geometry_only`), D-RELEASE, ROLLBACK `rolls_back` (N-1), G18 (N-8). Test assumptions corrected with the brief as authority. | blind: 92/212 on the port → **215/215** on the fixed tree |
| F6 | W7 gates the main tree's `git status --ignored`, minus lines under `docs/`, where other sessions edit. Every write target of the run is still gated by (size, mtime_ns). It is never weakened to always pass. | selftest W: W7 PASS |
| D12 | `scripts/walk_forward_gate.py:106` `_calibration_blocks`: with no `--blocks`, the geometry is the one a try on the active slice declares, from `wf.base_args`; otherwise it refuses. The literal `[628]*6+[629]*2` is gone (`grep -n '628\|629'` finds nothing in either file). | core suite 28/28 |
| Fix 1 (§4.4) | `tests/test_gate_reservation.py` carries FIX1 (`patch -R --dry-run` detects it applied). | test_g11_step1_split FAIL → PASS. gate_reservation 23/23 |
| D1, D3-D6, D8-D11 | Accepted by amending the brief text in a new file, `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md` (A1-A11). The original brief is unchanged. | — |
| D2, D7 | The brief's shape is the default: `journal_verdict_shape: "brief"` (`agents/walk_forward_gate.py:184-215`, `:1467-1471`). U2's shape is the config value `"continue_only_masked"`. Amendments A12, A13. Owner question 2. | `test_G19c_b_status_identical_for_every_non_pass[brief]` and `[continue_only_masked]` PASS |

## 3. What each lane did

### 3.1 APPLY (U3) and GATE (U2): finished in s99f2

Their full reports are in `.proof/s99f3/report_agent-a0e13fb33b428cf14.jsonl.md` and `.proof/s99f3/report_gate.md`.
Attack results are in section 4.

### 3.2 RES-2 (U4)

- Integration fault: the committed prefix entry broke every fixture that binds a smaller synthetic dataset, so the
  core suite with real units had 17 failures. RES-2 decided the code was at fault: the prefix map did not name its
  dataset. The key is now `verified_prefixes.of_dataset_sha256`. Entries made for another dataset apply to nothing
  and admit nothing. A malformed value is RESERVATION_INVALID. Result: core with real units 11/28 → 28/28, and no
  fixture change was needed.
- The reservation reads gate state only through `io.gate_paths_if_set` (`utils/gate_reservation.py:491`). None
  refuses GATE_TRY_UNVERIFIED.
- `step3_label_block` stays in `gate_try_purposes`. Brief §3.4 lists the Step 3 label block as an entry point, and
  every try's per-origin label block lies in A. `test_g11_step3_label_block` asserts it. Owner question 11.

### 3.3 BLIND-2 (blind suite on merged code; U3 follow-ups)

- Blind: 30 failed → 1 failed in the lane (G18, which needed a code fix in GATE's file; done in section 3.4) → 215/215 on the fixed tree.
  - 20 GEOMETRY_REFUSED: (b), test assumption. The fixtures now declare a geometry.
  - 5 RESERVATION_INVALID: (b). The test helper overwrote any key containing "map".
  - 3 ACTIVE_UNBOUND: (b). The tests wrote active.json by hand; by brief :248 and :151 it is U3-only, behind the
    commit line.
  - 2 G24: (a), code bug, fixed (N-1).
- N-1: `agents/walk_forward_gate_apply.py:1131` `_rbf`. Every line of a rollback chain now carries `rolls_back`.
- N-2: genesis reads `incumbent_defaults` (`:136` `incumbent_genesis`). The old key is refused.
- New owner CLI commands: `scripts/walk_forward_gate.py:63-64` `--restore-active --reason` and
  `--cancel-intent <id> --reason`. They refuse STATE_ROOT_UNSET like every writer.
- Weak tests strengthened: G21c, Q6, G25 and Q6c now reach the check each one names.
- Tests in `tests/test_walk_forward_gate_apply.py`, unfixed → fixed: `test_s99f3_g24_every_rollback_line_names_rolls_back`,
  `…g24c…`, `…genesis_incumbent_is_config_incumbent_defaults`, `…cli_restore_active` and `…cli_cancel_intent` each
  go FAIL → PASS.

### 3.4 DRIVER-2 (U1 and the U1/U2 interface)

- **L-3:** `scripts/diagnostics/e2e_walk_forward.py:1105` `check_frame_reservation` runs for every run, plan-only
  included.
- **L-4:** `:1967`. Inside a try, holdout ends at the span end.
- **R-6:** `:1141` `check_hook_gate_try`. The hook's `gate_try` must equal the `--gate-declaration`'s.
- **N-7, interface:**
  - `gate_step2_blobs` (`:1007`) accepts the gate's `{config_sha256, pin_sha256}`.
  - `pools_arm_id` (`agents/walk_forward_gate.py:1042`) fixed the grader's rc 2.
  - `_wf_argv` (`:915`) pins span, primary_k, distinct-k rule `exact` (PLAN_ITEM7_v3 :275) and `--block-cut date`
    after base_args.
- **N-6:** `configs/walk_forward_gate.json:78` `"base_args": ["--block-length", "600"]`. Source: PLAN_ITEM7_v3 :126.
  Computed from the real dataset's date and session keys only, A gives 8 blocks, [628, 628, 630, 628, 628, 628,
  628, 628].
- **Changed in substance:** `tests/test_walk_forward_gate_core.py:75-80` asserted `base_args == []`. It now asserts
  exactly the geometry, and still asserts that no dataset is named (fail closed).

### 3.5 Lead's own changes after the lanes (in `.proof/fixed`)

| ID | Change | Test (fails on the merged tree without it, passes with it) |
|---|---|---|
| N-8 (G18) | `agents/walk_forward_gate.py`, in `run_try`'s aggregate step (`grep -n 's99f3 G18'`): the declared-geometry check applies to PASS and FAIL only. An INSUFFICIENT releases nothing. | blind `test_G18_n_min_insufficient` FAIL → PASS |
| N-4 (R-9 on the alias) | `search_input_horizon` calls `hz.require_agreement(h)` (`grep -n 's99f3 R-9'`). The U2 test double gains the same function (`tests/fixtures/wf_gate/u2/doubles/search_horizon.py`). | `tests/test_walk_forward_gate_s99f3.py::test_alias_refuses_a_disagreeing_cross_check` FAIL → PASS (control passes both) |
| N-3 (P-3b, U2 side) | `incumbent_settings` (`agents/walk_forward_gate.py:475`) reads active.json only through `io.read_active`. Unbound, mismatched or missing refuses INCUMBENT_UNREADABLE before a try is spent. | `test_hand_written_active_json_is_not_declared_as_incumbent` FAIL → PASS (control passes both) |
| N-5 | `scripts/diagnostics/e2e_build_run_copy.py`: new `--gate-config`, used for every reservation read. `scripts/diagnostics/e2e_walk_forward.py` passes the config path its hook checked under (`grep -n 's99f3'`). | `test_builder_reads_reservation_of_gate_config` FAIL → PASS |
| Config text | The `description` string no longer says "wf.base_args empty". | — |

## 4. Attack findings (s97x §1): every ID

"U → F" = the ported attack test on the unfixed port (a copy of `port_snapshot` plus the test files), then on the
fixed code. These are per-lane runs: APPLY, GATE and RES-2 reports. All six ported files pass on the fixed tree
(section 5).

| ID | Sev | Repair (file:line) | U → F |
|---|---|---|---|
| B-1a, B-1b | HIGH | `agents/walk_forward_gate.py:1020` `_check_arm_step2`, `:1056` `validate_arms_result`: role and Step 2 come from the gate's own arms file. A mismatch is ARMS_MISMATCH, which ends the try ERROR. | FAIL → PASS (CONTROL_B1 passes both) |
| R-1 / L-1 | HIGH | `utils/gate_reservation.py:471` `_verify_gate_try`: needs TRY_DECLARED in the verified journal with the declaration sha, and no TRY_ENDED after it. | R1, L1: FAIL → PASS |
| R-2 | HIGH | `check_range` (`:553`): purpose must be in `reservation.gate_try_purposes`, and the range must lie inside the declared span. | R2 ×5: FAIL → PASS |
| R-3 | HIGH | as R-1 (an ended try admits nothing) | FAIL → PASS |
| R-4 | HIGH | `agents/walk_forward_gate_io.py:243` `gate_paths`: null or relative state_root refuses STATE_ROOT_UNSET (`:128`). Readers use `gate_paths_if_set` (`:281`). | R4: FAIL → PASS. APPLY s99f R4 tests FAIL → PASS |
| R-7 / F-6 | HIGH | `child_env` (`agents/walk_forward_gate.py:979`) strips `child_env_strip_prefixes`; `_selftest_markers` (`:994`) refuses mutant or stub results. | R7a/b, F6a/b: FAIL → PASS |
| L-3 | HIGH | §3.4 | FAIL → PASS |
| L-6 | HIGH | `utils/search_horizon.py:282` `_study_selection_end` | FAIL → PASS |
| P-1 | HIGH | `agents/walk_forward_gate_apply.py:971` (dequeue), `:1103`/`:1109` (claim: apply, N1), `:1291` (commit) | P1 plus 2 new: FAIL → PASS |
| P-3b | HIGH | `agents/walk_forward_gate_io.py:864` `read_active` bound to the last commit line; apply `:281` `read_active_checked`; owner `restore_active` `:310`. U2 side: N-3. | FAIL → PASS |
| P-4 | HIGH | `agents/walk_forward_gate_apply.py:203` `decisions` | FAIL → PASS |
| P-2 | HIGH | apply `:1008` `_entitlement_calibration` in `retrain_intent` `:1034`; gate `after_try` `:1835` checks calibration for case R | P2, P2b: FAIL → PASS |
| F-5 | HIGH | `utils/gate_reservation.py:109` `iso_date` (strict) | FAIL → PASS |
| B-2a, B-2b/c | MED | `_slice_view` `:391`, `_check_slice_open` `:502`: keyed by span; budget fixed at the first TRY_DECLARED; BUDGET_CHANGED, SLICE_RENAMED, SPAN_CHANGED | FAIL → PASS |
| R-9 / F-3 | MED | `utils/search_horizon.py:452` `require_agreement`, called in `check_against_slice` `:468`, selfplay `:930` and the alias (N-4) | R9: FAIL → PASS |
| R-8 | MED | `utils/gate_reservation.py:297` `configured_horizon_source`; selfplay `:925` HORIZON_SOURCE_MISMATCH | FAIL → PASS |
| R-10 | MED | `utils/search_horizon.py:160-172` PARENT_CHAIN_BROKEN on ambiguous generation_id | FAIL → PASS |
| F-4 | MED | `aggregate` `agents/walk_forward_gate.py:1201` checks every target was graded | F4a/b: FAIL → PASS |
| L-7 | MED | `:722` 0700, and children run under umask 077 (`:969`) | FAIL → PASS |
| L-4 | MED | §3.4 | FAIL → PASS |
| L-2 | MED | `scripts/diagnostics/e2e_build_run_copy.py:324` onward: rows of A and B are withheld and listed in run_record.json | FAIL → PASS |
| P-3a | MED | as P-3b (ACTIVE_MISSING) | FAIL → PASS |
| P-5 | MED | `rollback` `agents/walk_forward_gate_apply.py:1450`: only ROLLBACK_COMMITTED counts | FAIL → PASS |
| P-6 | MED | `cancel_intent` `:1069`; rollback cancels a queued INTENT; CLI `--cancel-intent` | FAIL → PASS |
| P-7 | MED | the hook sets `uncounted`; `agents/watcher_loop.py:1216`, `:1870-1873` STOPPED `gate_generation_readback_failed` | FAIL → PASS |
| F-1 | MED | D-STOP (F3) | FAIL → PASS |
| ST-1 | MED | `agents/walk_forward_gate_stats.py:156` `chance_leg_size`; `decide` `:194`: the chance leg is the sign flip AND the exact binomial, so its size is ≤ node alpha. The ported test was changed in substance: its sign-flip-only size claim is kept as a measurement, and the test now asserts size ≤ alpha against an independent reference. | FAIL → PASS |
| B-3 | LOW | `reconcile_open_tries` `:1624` keeps the PASS evidence | FAIL → PASS |
| ST-2 | LOW | `planned_geometry` `:749`, `_refuse_impossible_pass` `:801`: NO_POSSIBLE_PASS before any line | FAIL → PASS |
| F-7 | LOW | `_governing_run` `:1331`, `run_calibration` `:1347`, `calibration_for` `:1395`: write-once records plus a runs ledger | FAIL → PASS |
| F-2 | LOW | io `:703` `_orphan_stop`, `:664` `_dangling_sets`, `:734` `write_stop` (history line first) | F2 tests: FAIL → PASS |
| P-8 | LOW | `scripts/walk_forward_gate.py` `_stop_without_config` | FAIL → PASS |
| P-10 | LOW | `apply_pass` `agents/walk_forward_gate_apply.py:745` PASS_STALE `slice_exposure_read` | FAIL → PASS |
| R-5 | LOW | as R-4 (one resolver) | R5a/b/c: FAIL → PASS |
| R-6 | LOW | §2 F2 and §3.4; `wf_arms` in PURPOSES (`utils/gate_reservation.py:43`) | R6, R6b: FAIL → PASS |
| L-5 | LOW | the loader refuses a non-date `--block-cut`; `_wf_argv` pins `date`; planned_geometry refuses a slice edge that splits a date | FAIL → PASS |
| L-8 | LOW | F1 | FAIL → PASS |
| P-9 | LOW | **Not fixed, listed.** ALREADY RECORDED (U3 D5). Restoring identical pointer bytes is a behaviour change well over 20 lines. Kept as `xfail(strict)`. Owner question 10. | XFAIL both |

Totals on the unfixed port: attack_apply, the s97x ids, mostly FAIL; bar + stats + failopen 63 passed / 17 failed;
res + leak 8 passed / 26 failed. On the fixed tree every file passes, except P-9's strict xfail (section 5).

## 5. Suites: base `5fe26c7` against the fixed tree

How the runs were made:
- Each lane was a separate copy of the tree. Fixed: 22 lanes side by side (`.proof/s99f3/proof/run_lane.sh`), then
  10 rerun lanes after the lead's last changes (`run_lane3.sh`, results in `res3/`).
- Base: s99f's 19:32 run of the same commit `5fe26c7` (`.proof/final/res/`), reused, plus new base lanes for the
  four suites that run lacked.
- Every suite that names a touched module was run: 95 in all, including core in both modes and selftest W and G.
- "rc" is the process exit code.
- Base suites that are red on both sides are red for causes on this box that the port does not touch. For example,
  `test_s172_miner_seed_start` fails "no pointer manifest at …/daily3_current.json" on both sides.

| Suite | Base rc | Base result (`5fe26c7`) | Fixed rc | Fixed result | Fixed run |
|---|---|---|---|---|---|
| e2e_step3_selftest | 0 | 18/18 gates passed; total 102.9s; dir <dir> | 0 | 18/18 gates passed; total 325.3s; dir <dir> | final tree (rerun) |
| e2e_walk_forward_selftest__G | n/a | main has no G section (`--sections` absent; base run with default args = W: 108 PASS, 0 FAIL, rc 0) | 0 | 83 of 83 gates pass; 1478.1 s; <dir> | final tree (rerun) |
| e2e_walk_forward_selftest__W | 0 | default args (W only on main): 108 PASS, 0 FAIL | 0 | 108 PASS, 0 FAIL (W section) | final tree (rerun) |
| test_1b_step6_nn_refusal | 0 | COMPLETION SENTINEL: PASS (8/8 gates, 9/9 mutants killed) | 0 | COMPLETION SENTINEL: PASS (8/8 gates, 9/9 mutants killed) | first pass |
| test_c13_audit_result_g | 1 | 1 failed, 9 passed, 9 warnings in 27.14s | 1 | 1 failed, 9 passed, 9 warnings in 39.34s | first pass |
| test_c13_lineage_ll13 | 0 | 5 passed in 51.92s | 0 | 5 passed in 177.16s (0:02:57) | first pass |
| test_ch14_diag_land_defaults | 2 | test_ch14_diag_land_defaults.py: error: the following arguments are required: --out | 2 | test_ch14_diag_land_defaults.py: error: the following arguments are required: --out | first pass |
| test_chapter1_p0_corrections | 0 | SENTINEL : PASS | 0 | SENTINEL : PASS | first pass |
| test_discovery_boundary | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | final tree (rerun) |
| test_extract_pwc_bundle | 0 | RESULT: PASS | 0 | RESULT: PASS | first pass |
| test_flag_model_binding | 0 | 60 passed in 131.22s (0:02:11) | 0 | 60 passed in 452.09s (0:07:32) | first pass |
| test_gate12_cleantree_admission | 0 | 31/31 checks green | 1 | 30/31 checks green | first pass |
| test_gate12_gpu_gate | 0 | 9/9 checks green | 0 | 9/9 checks green | first pass |
| test_gate_prod_shape_scoping | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_gate_reservation | new | file absent on main | 0 | 23 passed, 4 warnings in 13.16s | final tree (rerun) |
| test_grading_link | 0 | 62 passed, 62 warnings in 1150.62s (0:19:10) | 0 | 62 passed, 62 warnings in 1811.94s (0:30:11) | first pass |
| test_hash_fields_b7_b9_b10_b11 | 2 | test_hash_fields_b7_b9_b10_b11.py: error: the following arguments are required: --out | 2 | test_hash_fields_b7_b9_b10_b11.py: error: the following arguments are required: --out | first pass |
| test_hash_policy_b1_b6 | 0 | 12 passed, 12 warnings in 368.07s (0:06:08) | 0 | 12 passed, 12 warnings in 1514.20s (0:25:14) | first pass |
| test_item4c_history_binding | 0 | SUMMARY gates 68/68 red-on-base 41/41 mutants 61/61 in 2181 s | 0 | SUMMARY gates 68/68 red-on-base 41/41 mutants 61/61 in 1783 s | final tree, rerun alone |
| test_ll6_inference_bundle | 2 | test_ll6_inference_bundle.py: error: the following arguments are required: --out | 2 | test_ll6_inference_bundle.py: error: the following arguments are required: --out | final tree (rerun) |
| test_loop_entry_replay | 1 | 12 failed in 4.10s | 1 | 12 failed in 9.55s | first pass |
| test_loop_wiring | 1 | 5 failed, 5 passed, 5 warnings in 22.72s | 1 | 5 failed, 5 passed, 5 warnings in 202.55s (0:03:22) | first pass |
| test_miner_skip_switch | 0 | RESULT: PASS | 0 | RESULT: PASS | first pass |
| test_owner_land | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_pwc_backup_stage2 | 0 | RESULT: PASS | 0 | RESULT: PASS | first pass |
| test_pwc_backup_stage3 | 1 | RESULT: FAIL | 1 | RESULT: FAIL | first pass |
| test_pwc_backup_step1 | 0 | RESULT: PASS — 2 HELD, not run: ['G-S3-WORKER', 'M-S3b worker falls back to 192.168.3.127'] | 0 | RESULT: PASS — 2 HELD, not run: ['G-S3-WORKER', 'M-S3b worker falls back to 192.168.3.127'] | first pass |
| test_pwc_stage1 | 0 | RESULT: PASS | 0 | RESULT: PASS | first pass |
| test_pwc_stage3_r1_fixes | 0 | RESULT: PASS | 0 | RESULT: PASS | first pass |
| test_registry_diaglevel | 0 | 3 passed, 0 failed | 0 | 3 passed, 0 failed | first pass |
| test_registry_ll_register | 1 | 1 failed, 8 passed, 4 warnings in 3.01s | 1 | 1 failed, 8 passed, 4 warnings in 10.88s | first pass |
| test_registry_repair | 0 | 5 passed in 1.33s | 0 | 5 passed in 5.14s | first pass |
| test_s172_admission_binding | 1 | RESULT: FAIL | 1 | RESULT: FAIL | first pass |
| test_s172_d6_1_flush_durability | 0 | All D6.1 gate checks green (ported to the D6.2 payload) — the checkpoint writes, | 0 | All D6.1 gate checks green (ported to the D6.2 payload) — the checkpoint writes, | first pass |
| test_s172_d6_2_checkpoint_reconciliation | 1 | RESULT: INCOMPLETE | 1 | RESULT: INCOMPLETE | first pass |
| test_s172_d6_liveness_gate | 0 | COMPLETION SENTINEL: PASS — D6-I2 liveness gate battery is green | 0 | COMPLETION SENTINEL: PASS — D6-I2 liveness gate battery is green | first pass |
| test_s172_miner_seed_start | 1 | COMPLETION SENTINEL: FAIL | 1 | COMPLETION SENTINEL: FAIL | first pass |
| test_s172_phase1_scaffolding | 0 | 6/6 gates green | 0 | 6/6 gates green | first pass |
| test_s172_phase4_coordinator | 0 | All checks green — S172 Phase 4 coordinator (incl. the real serve_trial path) is contract-validated  | 1 | 62/63 checks green (36 brief + gate 37 + 38-47 C2 + 48-54 C3 + 49/55-58 C4 + 59-61 C5 + gate 41 upda | first pass |
| test_s172_phase5_d1_engine | 1 | 18/18 gates green | 1 | 62/63 checks green (36 brief + gate 37 + 38-47 C2 + 48-54 C3 + 49/55-58 C4 + 59-61 C5 + gate 41 upda | first pass |
| test_s172_phase5_d3_0_encoding_contract | 0 | All D3.0 gate checks green — the standalone NPZ writer is on the canonical encoding and the empty ca | 0 | All D3.0 gate checks green — the standalone NPZ writer is on the canonical encoding and the empty ca | first pass |
| test_s172_phase5_d3_25_candidate_ingress | 0 | All D3.25 gate checks green — PWC/ZMQ emit the four-map v2 contract and the adapter builds canonical | 0 | All D3.25 gate checks green — PWC/ZMQ emit the four-map v2 contract and the adapter builds canonical | first pass |
| test_s172_phase5_d3_5_finalizer | 1 | AssertionError: F31: a `return results` precedes canonical finalization | 1 | AssertionError: F31: a `return results` precedes canonical finalization | first pass |
| test_s172_phase5_d3_columnizer | 0 | All D3 gate checks green — the shared 24 -> 22 columnizer is order-preserving, fail-closed and parit | 0 | All D3 gate checks green — the shared 24 -> 22 columnizer is order-preserving, fail-closed and parit | first pass |
| test_s172_phase5_d6_production_adapter | 1 | File "<dir> line 727, in g_testresult | 1 | File "<dir> line 727, in g_testresult | first pass |
| test_s172_phase5_d6_threshold_path | 1 | 1/17 D6 threshold-path checks green (0 mutants killed) | 1 | 1/17 D6 threshold-path checks green (0 mutants killed) | first pass |
| test_s172_phase6_p05_dataset_authority | 1 | RESULT: FAIL | 1 | RESULT: FAIL | first pass |
| test_s172_process_sharded_import_gate | 0 | All import-gate checks green — a fresh interpreter that imports the real Step-1 module surface holds | 0 | All import-gate checks green — a fresh interpreter that imports the real Step-1 module surface holds | first pass |
| test_s172_resolved_execution_set | 0 | RESULT: PASS | 0 | RESULT: PASS | first pass |
| test_s172_run4_routing_patch | 1 | [PASS      ] G-PROVENANCE  — log + structured result: step1_pin_source/step1_pin_argv present pinned | 1 | [PASS      ] G-PROVENANCE  — log + structured result: step1_pin_source/step1_pin_argv present pinned | first pass |
| test_s172_small_repairs_part3 | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_s172_staging_backpressure | 0 | COMPLETION SENTINEL: PASS — S172 staging back-pressure CPU gates green | 0 | COMPLETION SENTINEL: PASS — S172 staging back-pressure CPU gates green | first pass |
| test_s172_staging_partb | 0 | COMPLETION SENTINEL: PASS — S172 Staging Part B CPU gates green | 0 | COMPLETION SENTINEL: PASS — S172 Staging Part B CPU gates green | first pass |
| test_s172_threshold_propagation | 1 | COMPLETION SENTINEL: FAIL | 1 | COMPLETION SENTINEL: FAIL | first pass |
| test_s172_window_anchor_brief_i | 1 | COMPLETION SENTINEL: FAIL | 1 | COMPLETION SENTINEL: FAIL | first pass |
| test_search_horizon | new | file absent on main | 0 | 11 passed in 3.13s | final tree (rerun) |
| test_seed_domain_cursor_amendment | 1 | COMPLETION SENTINEL: FAIL — seed-domain cursor amendment red | 1 | COMPLETION SENTINEL: FAIL — seed-domain cursor amendment red | first pass |
| test_selfplay_nn | 0 | RESULT gates 46 passed, 0 failed, 0 skipped of 46 (skipped: none); mutants 59 killed, 0 not killed,  | 0 | RESULT gates 46 passed, 0 failed, 0 skipped of 46 (skipped: none); mutants 59 killed, 0 not killed,  | first pass |
| test_selfplay_trend_record | 0 | 5 passed, 0 failed | 0 | 5 passed, 0 failed | first pass |
| test_stage4_miner_launch | 0 | RESULT: PASS | 0 | RESULT: PASS | first pass |
| test_step0_switches_item6c | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_step0_trse_repair | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_step1_bayes_storage_path | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_step1_credit_wal | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_step1_random_screen | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_step1_screen | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_step1_search_record_stage1 | 1 | COMPLETION SENTINEL: FAIL | 1 | COMPLETION SENTINEL: FAIL | first pass |
| test_step23_auto_proof | 0 | 21 passed in 8.78s | 0 | 21 passed in 58.06s | first pass |
| test_step23_runtree_endpoints_build | 0 | 73 passed, 4 warnings in 12.64s | 0 | 73 passed, 4 warnings in 41.18s | first pass |
| test_step2_provenance | new | file absent on main | 0 | 13 passed in 188.00s (0:03:08) | first pass |
| test_step5_old_vmap_guard | 0 | 33 passed in 207.77s (0:03:27) | 0 | 33 passed in 987.90s (0:16:27) | first pass |
| test_switch_check | 0 | 15 passed in 3.66s | 0 | 15 passed in 5.00s | first pass |
| test_walk_forward_gate_apply | new | file absent on main | 0 | 77 passed, 1 skipped, 4 warnings in 144.20s (0:02:24) | final tree (rerun) |
| test_walk_forward_gate_attack_apply | new | file absent on main | 0 | 40 passed, 1 xfailed, 4 warnings in 11.85s | final tree (rerun) |
| test_walk_forward_gate_attack_bar | new | file absent on main | 0 | 12 passed, 4 warnings in 90.82s (0:01:30) | final tree (rerun) |
| test_walk_forward_gate_attack_failopen | new | file absent on main | 0 | 10 passed, 4 warnings in 2.99s | final tree (rerun) |
| test_walk_forward_gate_attack_leak | new | file absent on main | 0 | 11 passed, 4 warnings in 25.96s | final tree (rerun) |
| test_walk_forward_gate_attack_res | new | file absent on main | 0 | 23 passed, 4 warnings in 11.74s | final tree (rerun) |
| test_walk_forward_gate_attack_stats | new | file absent on main | 0 | 58 passed, 10 warnings in 241.78s (0:04:01) | final tree (rerun) |
| test_walk_forward_gate_blind | new | file absent on main | 0 | 215 passed, 4 warnings in 351.44s (0:05:51) | final tree (rerun) |
| test_walk_forward_gate_core | new | file absent on main | 0 | 28 passed, 4 warnings in 188.10s (0:03:08) | final tree (rerun) |
| test_walk_forward_gate_core__REAL_UNITS | new | file absent on main | 0 | 28 passed, 4 warnings in 151.17s (0:02:31) | final tree (rerun) |
| test_walk_forward_gate_e2e | new | file absent on main | 0 | 10 passed, 4 warnings in 1509.09s (0:25:09) | final tree (rerun) |
| test_walk_forward_gate_loop_hook | new | file absent on main | 0 | 17 passed, 4 warnings in 155.72s (0:02:35) | final tree (rerun) |
| test_walk_forward_gate_s99f3 | new | file absent on main | 0 | 5 passed, 4 warnings in 4.00s | final tree (rerun) |
| test_walk_forward_gate_stats | new | file absent on main | 0 | 9 passed, 4 warnings in 514.08s (0:08:34) | final tree (rerun) |
| test_watcher_applied_record | 0 | 44 passed, 4 warnings in 126.62s (0:02:06) | 0 | 44 passed, 4 warnings in 369.50s (0:06:09) | first pass |
| test_watcher_followup_repairs | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_watcher_llm_integration | 0 | 13 passed, 4 warnings in 16.68s | 0 | 13 passed, 4 warnings in 14.95s | first pass |
| test_watcher_loop_lane_a | 0 | 30 passed, 0 failed; outputs <dir> | 0 | 30 passed, 0 failed; outputs <dir> | first pass |
| test_watcher_safety_repairs | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |
| test_why_report_auto | 2 | test_why_report_auto.py: error: the following arguments are required: --out | 2 | test_why_report_auto.py: error: the following arguments are required: --out | first pass |
| test_why_report_flags | 0 | 32 passed, 4 warnings in 4.39s | 0 | 32 passed, 4 warnings in 7.07s | first pass |
| test_why_report_runner | 2 | test_why_report_runner.py: error: the following arguments are required: --out | 2 | test_why_report_runner.py: error: the following arguments are required: --out | final tree (rerun) |
| test_window_anchor_brief2 | 0 | COMPLETION SENTINEL: PASS | 0 | COMPLETION SENTINEL: PASS | first pass |

Notes on the table:
- **First pass** means the 22-lane run on the tree as it stood at 23:46. That tree already had the lead's G18, R-9
  and P-3b changes, but not the U2 test-double addition or N-5. Every suite that names a file changed after
  23:46 was rerun on the final tree (`res3/`).
- **Rerun alone** applies to `test_item4c_history_binding`. Its first-pass result was 67/68: one gate,
  `Z.dev_shm_prng_unchanged`, saw `/dev/shm/prng/miner` appear at 00:02:00.37. The concurrent miner suite
  `test_s172_staging_partb`, in another lane, ended at 00:02:01; the unchanged `miner/range_miner_worker.py:1503`
  auto-creates that folder. Run alone on the final tree: 68/68, mutants 61/61.
- `test_gate12_cleantree_admission` (30/31) and `test_s172_phase4_coordinator` (62/63) fail only their
  "working tree equals HEAD" checks: W-NO-WEAKENING compares `.gitignore` with HEAD, and gate 22 compares changed
  `.py` files with an allowlist. Both are ALREADY RECORDED in s97a §4 rows 213-214, and expected green once the
  files are committed (UNVERIFIED, since nothing was committed).
- Every other suite has the same rc as base. The suites with base rc 1 or 2 fail on both sides for reasons on this
  box (missing dataset pointer, no CLI args under pytest), as in s99f's base run.


## 6. Files for landing, with sha256

The tree is this folder (identical to `.proof/fixed/`; `git status` against `5fe26c7`, ignoring `.proof/`). The paths and their hashes are below. Not for landing:
`data/` and every hidden folder (`.tmp`, `.pt_*`, `.wfroot`).

| Path | sha256 at `5fe26c7` (12) ("-" = new) | sha256 in `.proof/fixed` |
|---|---|---|
| `agents/walk_forward_gate_apply.py` | - | 46ec70e3e93578fa053a703ed61040ba9a34c02df21db75fc3edcac73f19b784 |
| `agents/walk_forward_gate_io.py` | - | 16004557c5ce003664e7b80e3d0d4966796d8f239c588d422144a3ea5072ccbe |
| `agents/walk_forward_gate.py` | - | 17bac1816f70bbc33077507c60c0b2f3886fcdd713f5f13b0968d3edfd51627d |
| `agents/walk_forward_gate_stats.py` | - | 2658369b248593b668eff8aa6549b17b3ffa42a9c94f1e4347130f90d89898b8 |
| `agents/watcher_agent.py` | 3f988a1ee4a0 | 53afd367566b20cd455a0d7d478b9433b9493d49c99b11bb7e81102a98a83501 |
| `agents/watcher_applied_record.py` | 6770509451bd | 468ab04b3c0ad9130821570207089022fad0f9cd25a785b15233970e0e09f899 |
| `agents/watcher_loop.py` | 8276dc671ba5 | c82e281e658ebdf07759b601255b3ba296386f26fffac4e4e7ddfc89880b33bc |
| `configs/walk_forward_gate.json` | - | 7a2a6f974aafc4b54eea104221d187d96e41662c1285aa50ccc6c58d57e8d1bc |
| `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md` | - | 970a006c4477c4c5f023944d406a0a9b37ad14a8e95e2128d3d294cf172caecc |
| `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` | - | 3897b100afd2d43aa838858fe7ec237700d392ba3200054a3fde246f84659fb7 |
| `docs/drafts/item7_v1/port_s97a/FIX1_test_gate_reservation.patch` | - | e40d1f8b154779e692ba2309c1988e93191e717e3187a03e93afc38ee9b38cb4 |
| `docs/drafts/item7_v1/port_s97a/TODO_PATCH_A1_ITEM7_20261204.patch` | - | 3f69b1f648046e7d38a73df12132fba29862742553b9bfec536f3dfe75a73e01 |
| `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch` | - | 5af1a40a19ea5bc2d8ad2f584581fee413bca9f35e8db4fabdb7e788bea9d301 |
| `docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md` | - | bceed88e7f7b321ec68508739c1666c3f50287bdd6aa50f856c6b4449fff2031 |
| `docs/drafts/item7_v1/READY_ITEM7_T_20261201.md` | - | 7cb0a3a1d2217c590dc09dbe8a1efe549cd5c196b039d6ccff47c694e1a13982 |
| `docs/drafts/item7_v1/READY_ITEM7_U1_DRIVER_20261201.md` | - | 9d30e1585dd6a22a18d3c2c41bddec941f33c029966f4eea532fc0c98bec1d63 |
| `docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md` | - | 20887e21e5aa942173211e254ffdaf51ed3c4bfd912b4e2c574a6a4949d6a9e4 |
| `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md` | - | aca8199ed092356418cee69100394afbe147a0185e44bdce5139ce340da45ceb |
| `docs/drafts/item7_v1/READY_ITEM7_U4_20261201.md` | - | 199ceb8304c06d035e4b028a3cfb5223bceadeeef87151c1e0a86bf4617f8b15 |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane1.txt` | - | 75a4affe1ca3604c2df1d79d49f071cb9d5725360ad357e20e25ba463f2b1c88 |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane2.txt` | - | 4009a4b5ae1d60cc666056e61dec03baa7c0bdd656b6dc9ea22f79beedaf3d68 |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane3.txt` | - | 5feb87bcbf92a7aa3c279475524d01911be138286ca5602be1d1ceaf57d54829 |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane4.txt` | - | 068fbeaa43ebdde3d2f18437a2c36bfdd8cf86f829a2edc15f15057c0df9a3a1 |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_after_accepted.txt` | - | 61d972fc119f4fb9c39313cba75c639f8eab9438d3671f344a36354f016a08b5 |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_closed.txt` | - | 213d9f4a5b662f756a0df8ec6b9a1909e31f648e431c797b707e34c75468e30a |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_no_rehash.txt` | - | 00e79654c60c06b933505793cd6c6a8d52e91274a83357ac2b3129cf4dc1290e |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_overwrite.txt` | - | c3f32876c63a23872cb59df1b9c2086e15c78ddc56177906a07285b9b60561e2 |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_chain_check.txt` | - | 2bddff84cf76c172c62fc706d5b0d217046bf93ffc68ecea1ed3b8ac6348cb5e |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_root_check.txt` | - | ff4713d1c9d405eec230e9d1437eb24888882f1ba4a7b91081340d1e6f3ba520 |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_pretty_json.txt` | - | f0c81ac9178a04985e81e14f2bd4296152f1e90d51321984e725a7f945161f0d |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_stop_takes_journal_lock.txt` | - | 5b4c9c92058038a428bae8f11df72a7a1885d810fac1494d6fab7413eac1b538 |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_NONE.txt` | - | 65f18dc05c41273c5207184b940362d1a7db9489aab84fa65fc34bb993810f43 |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_active_unchecked.txt` | - | 3335cd1968a26ae8786236b6d755e85ec2750b69e727b9db95c6afee47575771 |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_closed_interval.txt` | - | 97e2b8bbec80deb969a139aa0210b7a5489a39d1c5d5a82e3da76b5290b55eea |
| `docs/drafts/item7_v1/t_blind_evidence/SHA256SUMS_prefix.txt` | - | cbcd07af7827d6de58c626cd8ac8911bb1194722aa957f1ff793207b301ac364 |
| `.gitignore` | ecb98f2dcea8 | d8b54118ea1dd8254e81f8f8ba0c72dc3598e4d4029a5ddeb5d157edf0bbfa5b |
| `scripts/diagnostics/e2e_build_run_copy.py` | bd4d1ae8b133 | 23e5ec10e87bb79513dffd8feb0b1acc3b5714c6c5bf570202646dbdc035e22e |
| `scripts/diagnostics/e2e_step2_local.py` | - | 79f74d8355c4055427412fac394a37b46bb4e7c0017dddf5f37daebcf5e4d2ee |
| `scripts/diagnostics/e2e_step3_harness.py` | abae66acf523 | d887457d0b0b749883d309f20bf1a8700ac4c95c1ce02cf3e9a99b69e663936e |
| `scripts/diagnostics/e2e_step5_shim.py` | 302dcec95935 | 78a96a5142d15f1b715c7e7d43e76a0093361cb82da30b5d22616a4e287a282e |
| `scripts/diagnostics/e2e_walk_forward.py` | 3640f8457145 | 62f94892dadfe6f094618a301e9f80d1eeb313b63f82cc46e68afe66294ea237 |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | c10d971d947f | d61d4766ad74d048fc0523fee33e466848dd92e36d189a73f4dec2e79a2fed89 |
| `scripts/walk_forward_gate.py` | - | 33fd11853510ea7ef3de9a0718df462476de3dcf0ed12f6be12acd1b354dd9ad |
| `selfplay_orchestrator.py` | cdccbb75e039 | b7dbf41547acb9a20ba69256c9e74367243fce525d5625352bce08825e4db4fb |
| `tests/fixtures/wf_gate/attack/attack_wf.py` | - | 05345ce9c3a2c9a917f5864edff3ce7355f000bfe3078d45bb928e108e435a4b |
| `tests/fixtures/wf_gate/blind/fake_grader.py` | - | 2f44c0d950ba2bb600faeb0cf136266e0f1821f32920ad981bed011320a0b2d0 |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | - | 3b571c6a25e769e74c1a384e4b2c5960543f9781f7e14425397fe9761792e25b |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py` | - | 0dc31c1f240e33742ed869f04430f1f182337151d4077beefdfc8b2967e363f7 |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_reservation.py` | - | 15de498b42f8f6e5ed0d95e2406a245e024ae4076d23b910f28811e56cdda6eb |
| `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py` | - | b12659b16859e037c1c43c319e28f953ee01c3e43a838b426577756c2f082545 |
| `tests/fixtures/wf_gate/blind/wfgb_common.py` | - | eb24cf1282bf3cc23c9c55352301c0f18fd879f07e0db0b3c177c62bf04a9999 |
| `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` | - | 43c0ae6e266dbf1ea0db6e4c5a16329d1532fae16c1dd2219414ef24579be2be |
| `tests/fixtures/wf_gate/u2/cli_with_doubles.py` | - | 1fbd82a34bd0aece079dc7575c683832fe62f65dd5d365da537c6c501a698dbf |
| `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py` | - | 2230b584c869d7d91840a2a97b81cb858787b5ecbe1720855183c2a022933d97 |
| `tests/fixtures/wf_gate/u2/doubles/search_horizon.py` | - | 56df61e39c9adc136a2cffc098efa60649ed5035aa5438243352b28863607db1 |
| `tests/fixtures/wf_gate/u2/doubles/step2_provenance.py` | - | 58c247cacd78ef77a6957878dc4b290cdc2c25221a6142c98d94823f4e0777df |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py` | - | 149e5e387e789d5cb5eb0f62707ffc4155c13d98f62f1954d31395c62db1a8a2 |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py` | - | 2cc2427b5236811d8b5cdee79b149404d80c8bc088352857d3dd7250b96d08ce |
| `tests/fixtures/wf_gate/u2/fake_wf.py` | - | 56fd2adb7953e8f93404822b6b094add894a383da7c73247ac3b8a12df903d0e |
| `tests/fixtures/wf_gate/u2/harness.py` | - | b38d51615aa9d3fdd62201ab1cce1545af14d9ad461487a1b87cc38df5da8ff2 |
| `tests/fixtures/wf_gate/u2/run_mutants.py` | - | 05424cd2d1103a8ccdead2ddff9e91349d2e4f4a8cab2e9a98ad888465bd5187 |
| `tests/fixtures/wf_gate/u3/u3_doubles.py` | - | cd6b073dc73841285c706b9c2794499b539fc1b0cee106f44a3d9860d6459281 |
| `tests/fixtures/wf_gate/u4/u4_fixtures.py` | - | 45d2abfbf333f77d4e7e346ec894e0b65330973159165de5150fc808395da316 |
| `tests/test_discovery_boundary.py` | 095323422dc4 | 89d6a3325cb5010076970ddb961bffebd0145c46245990c431fee0d2539c43f9 |
| `tests/test_gate_reservation.py` | - | 8c8138fd7b175b2eeb023f40a7659cb6c34f57efb467da0bb559c74ec2405913 |
| `tests/test_search_horizon.py` | - | 23911f5748de613779537e5724c5d82519cf83d117c1b894dd46901bc647b68a |
| `tests/test_selfplay_nn.py` | b151bb75a4d3 | 3e0a1d89545dbeb27c1c91d901a8a70d8e5c4bb38ff43caf1a541e9e5237436a |
| `tests/test_step2_provenance.py` | - | 9666d33beccf442fd00e6ae4fe66cfb28c5e5a6f72d6dec6e3e677fd5515a008 |
| `tests/test_walk_forward_gate_apply.py` | - | aab58927b72e11e0d998849ea444dbab027f835ad5b47ee635c5a0863f16c192 |
| `tests/test_walk_forward_gate_attack_apply.py` | - | a4e8e22b3a24b7a05d937f0b08d224dd7b483c81cb0f359f6796998705456d38 |
| `tests/test_walk_forward_gate_attack_bar.py` | - | 74964aab56fe2f1222f0b1169b04d808ca945acdfb43ea94d1b6a91ad2cb43f3 |
| `tests/test_walk_forward_gate_attack_failopen.py` | - | 561240577bb640ac0641d5c71b5052966f287b7b5fb819f9401f16c6b1ce679a |
| `tests/test_walk_forward_gate_attack_leak.py` | - | 9738dd3cf33e18b34d3152e4027476c2917ee3337601e13cefa6b44a0e12ae6d |
| `tests/test_walk_forward_gate_attack_res.py` | - | 288dda318f56dd9dee62b3e6c05ed735053918d8720dcac63153ef35212f2379 |
| `tests/test_walk_forward_gate_attack_stats.py` | - | 66f9b36d16704dd0603d131816731df7a41037d5c31dce213a55a1b45bd6adde |
| `tests/test_walk_forward_gate_blind.py` | - | 12a4901da7b39e82fb7d83cc2d9582c314eb21f1777201cd3b60415ddb2f3846 |
| `tests/test_walk_forward_gate_core.py` | - | e7ca0dc60e9734563fe851b0027b5a5f9e608118471d8d5b88a14fa0a468215b |
| `tests/test_walk_forward_gate_e2e.py` | - | 2070488290a2a7c3cfa865e947db082e4d5b201f856f8e1bcae0ddc7f4ff6833 |
| `tests/test_walk_forward_gate_loop_hook.py` | - | 2dc62a6da455feff5d8c0fcea946477068a961f43eb9e97324f17de4e925774f |
| `tests/test_walk_forward_gate_s99f3.py` | - | d8782ff1b3e9f3fcfa6534671a8a9131667ca2ac35731ebf6952a908bf499771 |
| `tests/test_walk_forward_gate_stats.py` | - | aaeca6b53692d7bfe4ce2e0af0b9bdf8312ce5381ddf04577f636b3baf74ba8d |
| `tests/test_why_report_flags.py` | ff27205543ae | 8e9513e9ef9dbe62db22511be617bd93bda62832874af2142d18c1210529195e |
| `utils/gate_reservation.py` | - | e2cfbefb0b98b6d416e414c77c0a8681d15ff4c8f6593f205b1f98a975d32922 |
| `utils/search_horizon.py` | - | 8a2934389dc1f40f4d6810969fe592a4398a8cfd7f0374a6b74f38f7feae4f7c |
| `utils/step1_screen.py` | a7e32312d344 | 9116a1edf494607c5019e0a8ccc9d7e4c1d0454fa8c853f449dd853300ad911d |
| `utils/step2_provenance.py` | - | 0be333441edbc695e328932d35c0fffa0ce4f6a7baa710474812d076df268e91 |
| `window_optimizer.py` | 218c3a40c7e6 | 83d1a325c61be4a5f71edbe02d94648b540bee74a248956b507171fb34946e2d |

This report (`docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md`) is also for landing. Its own hash cannot be listed inside it; it is in the lead's chat summary.

**Owner-by-hand:**
- `agents/watcher_agent.py`: the port's merge of U3's 7 lines (+8/−1 against `5fe26c7`, `git diff --stat`). This
  pass did not change it; its sha256 equals the port's. `tests/test_why_report_flags.py` registers those lines.
- `agent_manifests/`: no change.

## 7. Left open, or UNVERIFIED

- P-9 (above).
- U2's `after_try` still calls `apply_pass` with no loop, so it refuses APPLY_OFF or N1_OFF by design. INTENT comes
  from `loop_cycle_hook` (U3 D6). This is as built, not a fault.
- `tests/test_gate12_cleantree_admission.py` W-NO-WEAKENING and `tests/test_s172_phase4_coordinator.py` gate 22 are
  red on any uncommitted tree that changes `.gitignore` or `.py` files. They are expected green after the owner's
  commit. This is ALREADY RECORDED (s97a §4, rows 213-214) and UNVERIFIED here, because nothing was committed.
- A real try still refuses WF_ARGS_INCOMPLETE until the owner names the dataset and survivor file in
  `wf.base_args` and `consumer`. It also refuses until `state_root` is set. Both are fail-closed by design.
- The selfcheck plugin of T (`tests/fixtures/wf_gate/blind/selfcheck/`) was not updated to the corrected blind
  tests. It is T-only and not part of the proof.

## 8. Questions for the owner (plain words)

1. **Gate state folder.** Every tree must share one gate state folder. Which absolute path on the box should it be?
   Until it is set, every gate command and every gate try refuses.
2. **Release rule (P1).** After a try, what should the journal show? The brief's shape, which is now the default,
   records the real verdict (PASS, FAIL, INSUFFICIENT or ERROR) and publishes PASS or CONTINUE separately. U2's
   build writes only CONTINUE for anything but PASS. Which one?
3. **Distinct k.** The plan says every pool must have exactly 100 different numbers on every pair. Step 6 takes the
   top 100 survivors' votes without removing repeats, so real pools may often fall short. Under the rule as built,
   such a try ends ERROR. Keep the strict rule, or allow fewer distinct values (and change the aggregate to match)?
4. **Run settings.** Which dataset, survivor file and run settings should a real try use (`wf.base_args`,
   `consumer`)? Until they are named, every try refuses.
5. **Block size.** Is 600 draws per block (8 origins on slice A) right? A fixed count of 8 blocks gives the same
   blocks on A.
6. **Chance test.** With the sign-flip test, the "beats chance" leg now needs both the sign flip and the exact
   count test to pass. That keeps false passes at or below the alpha level at every block layout, at a small cost
   in power. Acceptable?
7. **Calibration.** The first full calibration run for a layout counts, and a later run with another seed does not.
   Recalibrating needs a change of rule, scenario list or stats version. Is that the rule you want?
8. **Abstained draws.** If even one draw is abstained, the graded blocks differ from the declared ones, and a try
   can then end only INSUFFICIENT or ERROR, never PASS or FAIL. Keep that, or allow abstentions inside the declared
   blocks?
9. **Damaged active.json.** When active.json is missing or hand-edited, the loop stops and logs it. You repair it
   with `--restore-active`, which runs before the automatic recovery step. Keep the repair manual and in that
   order, or should the gate rewrite the file from the journal by itself?
10. **Rollback pointer bytes (P-9).** After a rollback, the file hashes match the original but the pointer file's
    bytes differ. Is that acceptable, or should the original bytes be restored?
11. **Practice data.** The committed setting lets a synthetic or practice dataset run when all its dates are
    outside slices A and B. The code default is to refuse. Keep the committed setting?
12. **Label blocks during a try.** During a gate try, each origin's Step 3 label block reads rows of slice A. That
    is why "step3_label_block" is an allowed try purpose. Is that intended?

## 9. Proposed TODO row text (for the agent editing `docs/TODO_CONSOLIDATED.md`; not edited here)

> Item 7 Lane 1 integration and fix pass (s99f3, 2026-12-05): port + s97x attack findings repaired; tree
> `~/tfm_worktrees/s99f/.proof/fixed`, report `docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md`, brief amendments
> `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md`. READY FOR OWNER REVIEW / LANDING. Open: P-9
> (ALREADY RECORDED U3 D5); owner questions 1-12 (state_root, release rule P1, distinct k, run settings, block size,
> chance test, calibration rule, abstention, active.json repair, P-9, practice data, label-block purpose).
