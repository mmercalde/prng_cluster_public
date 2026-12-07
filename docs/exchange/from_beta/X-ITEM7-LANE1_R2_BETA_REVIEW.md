# X-ITEM7-LANE1 R2 — Beta review of the Lane 1 walk-forward gate

2026-12-06 · Before commit · Base `1637ebe541b4565453e7d3737334711d1edb505c`

## Prior record

Checked Alpha’s R2 searches with `rg` across the item 7 plan, brief, READY and attack reports, Beta exchanges, TODO, prior rulings, proposals and chapter audits. Read the four named owner rulings locally. The plan rounds, A4-2d, A5-3a and A6-2 are **ALREADY RECORDED**. The backup snapshot race and the real-arm input hash gap are **NEW**. **CHANGES A RULING** — none. Hosts outside VM101, private archives and live gate data were outside this review.

**Finding 1 — Governing documents omitted from R2 (ALREADY RECORDED).** `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md:153`, `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md:269` and `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md:3` supply the Lane 1 contract and precedence. The authority amendment in `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10` and `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:97` govern the use of reserved draws. The later P1 and A4-2d owner rulings govern the release shape and seed rules.

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| 1. Root rule | OBJECTION | THEORETICAL — Calibration reads unpinned real-arm pool bytes once an owner config names that input, and the input is currently null. |
| 2. A4-2d (a) | NO OBJECTION | — |
| 3. Backup v4 | OBJECTION | LIVE — An ordinary try ending during a scheduled backup can put an open slice’s sealed subtype into the staged archive. |
| 4. Crash and reconcile | NO OBJECTION | — |
| 5. Attack4 `test_A4_2d` | NO OBJECTION | — |

1. **Root rule.** F5, the loaded-file hash and declaration binding cover the reviewed config and declaration routes. The real-arm pool input still comes from a path whose contents are read directly. The calibration record names the config hash, and it lacks the input file hash. Changing that file can change the required real-arm scenario once it is enabled. Bind and record the hash of the bytes fed to the harness. The direct `status()` helper still takes the caller’s slice map, while the CLI supplies the F5-checked config. The `--stop` F5 exception is already recorded. `agents/walk_forward_gate.py:487`, `:1634`, `:1846`, `:1855`, `:2106`, `:2578`, `configs/walk_forward_gate.json:47`, `agents/walk_forward_gate.py:589`, `scripts/walk_forward_gate.py:135`, `:153`, `:185`.
2. **A4-2d (a).** For a calibration that can govern, both entry points bind the configured state root. The first journaled calibration fixes the seed across geometries, and a full run rechecks under the journal lock. The alternate-geometry and alternate-folder fixtures cover those boundaries. `agents/walk_forward_gate.py:1612`, `:1751`, `:1815`, `:1875`, `:1910`, `tests/test_walk_forward_gate_a42d_s109r.py:55`, `:142`.
3. **Backup v4.** The patch filters a stable journal and requests mirror, withholds the head on a cut and limits the try folders to the two permitted files. In the uncut branch it queues the live journal path, and the staging loop reads it later. The backup lock serializes backups only. A normal `TRY_ENDED` append in that gap can leave the slice OPEN with its raw verdict and skip count in the saved journal. The head and mirror are eligible in the same branch. This is a distinct timing gap from the recorded A5-3a mirror issue. Stage the journal, head and mirror from one snapshot taken under the gate’s journal lock, and add a regression with an append between enumeration and staging. A subtype reaching a chooser can affect its next attempt on the same held-out draws. `docs/drafts/item7_v1/fixpass3_s109p/R1_tfm_state_backup_gate_state_v4.patch:60`, `:112`, `:179`, `:196`, `~/bin/tfm_state_backup.sh:51`, `:222`, `:483`, `agents/walk_forward_gate.py:2020`, `agents/walk_forward_gate_io.py:655`, `configs/walk_forward_gate.json:94`.
4. **Crash and reconcile.** F5 runs before recovery, and both restart modes discard the internal reconcile rows. The recovered `published` field uses the committed release rule. Under `brief`, the owner journal still holds the full row, and the already-recorded `--test` exit 3 applies to an ERROR in the new try. `agents/walk_forward_gate.py:583`, `:2020`, `:2335`, `:2359`, `:2661`, `:2681`, `scripts/walk_forward_gate.py:179`, `:223`, `docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v2.md:133`.
5. **Historical Attack4 test.** Keep its red result recorded as a test-shape issue. The unchanged test expects a named twin to reach calibration and stops on F5. Use the adapted test and folder-wide suite as the regression evidence for the intended behavior. `tests/attack4_item7/test_attack4.py:285`, `tests/test_walk_forward_gate_fixpass2_s109n.py:269`, `tests/test_walk_forward_gate_a42d_s109r.py:71`.

## Verification

All 158 landing hashes matched and `bash -n` passed on a temporary copy of backup v4. With the repository’s Torch environment active, I ran the suites separately using temporary fixture state and a fixture-only halt path. The A4-2d suite passed 10, A6 fix passed 21, Attack6 passed 6, Attack5 passed 12 and fix pass 2 passed 42. Attack4 passed 74 and reproduced the two recorded failures, `test_A4_2d` at F5 and `test_C4_3a` at the missing backup `TRY_ENDED` line.

The concurrent backup finding is from source inspection. An end-to-end backup run and a measured hit rate on reserved draws were UNAVAILABLE in these checks.

<details>
<summary>git status --porcelain at intake</summary>

```text
 M .gitignore
 M agents/watcher_agent.py
 M agents/watcher_applied_record.py
 M agents/watcher_loop.py
 M docs/exchange/LEDGER.md
 M scripts/diagnostics/e2e_build_run_copy.py
 M scripts/diagnostics/e2e_step3_harness.py
 M scripts/diagnostics/e2e_step5_shim.py
 M scripts/diagnostics/e2e_walk_forward.py
 M scripts/diagnostics/e2e_walk_forward_selftest.py
 M selfplay_orchestrator.py
 M tests/test_discovery_boundary.py
 M tests/test_selfplay_nn.py
 M tests/test_why_report_flags.py
 M utils/step1_screen.py
 M window_optimizer.py
?? agents/walk_forward_gate.py
?? agents/walk_forward_gate_apply.py
?? agents/walk_forward_gate_io.py
?? agents/walk_forward_gate_stats.py
?? configs/walk_forward_gate.json
?? docs/drafts/item7_v1/ATTACK5_ITEM7_FIXPASS2_20261206.md
?? docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md
?? docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md
?? docs/drafts/item7_v1/READY_ITEM7_A42D_20261206.md
?? docs/drafts/item7_v1/READY_ITEM7_A6FIX_20261206.md
?? docs/drafts/item7_v1/READY_ITEM7_CROSSCHECK_20261205.md
?? docs/drafts/item7_v1/READY_ITEM7_FINAL3_20261205.md
?? docs/drafts/item7_v1/READY_ITEM7_FIX2_20261205.md
?? docs/drafts/item7_v1/READY_ITEM7_FIXPASS2_20261206.md
?? docs/drafts/item7_v1/READY_ITEM7_FIXPASS3_20261206.md
?? docs/drafts/item7_v1/READY_ITEM7_FIXPASS_20261205.md
?? docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md
?? docs/drafts/item7_v1/READY_ITEM7_OWNER_ANSWERS_20261205.md
?? docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md
?? docs/drafts/item7_v1/READY_ITEM7_T_20261201.md
?? docs/drafts/item7_v1/READY_ITEM7_U1_DRIVER_20261201.md
?? docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md
?? docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md
?? docs/drafts/item7_v1/READY_ITEM7_U4_20261201.md
?? docs/drafts/item7_v1/crosscheck_s106a/
?? docs/drafts/item7_v1/final3_s105a/
?? docs/drafts/item7_v1/fixpass2_s109n/
?? docs/drafts/item7_v1/fixpass3_s109p/
?? docs/drafts/item7_v1/fixpass_s109e/
?? docs/drafts/item7_v1/fixr_s109r/
?? docs/drafts/item7_v1/fixt_s109t/
?? docs/drafts/item7_v1/owner_answers_s104a/
?? docs/drafts/item7_v1/port_s97a/
?? docs/drafts/item7_v1/t_blind_evidence/
?? docs/exchange/from_beta/X-ITEM7-LANE1_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v2.md
?? docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v3.md
?? docs/exchange/to_beta/X-ITEM7-LANE1_R2_ALPHA_REPLY.md
?? scripts/diagnostics/e2e_step2_local.py
?? scripts/walk_forward_gate.py
?? tests/attack2_item7/
?? tests/attack3_item7/
?? tests/attack4_item7/
?? tests/attack5_item7/
?? tests/attack6_item7/
?? tests/fixtures/wf_gate/
?? tests/test_gate_reservation.py
?? tests/test_search_horizon.py
?? tests/test_step2_provenance.py
?? tests/test_walk_forward_gate_a42d_s109r.py
?? tests/test_walk_forward_gate_a6fix_s109t.py
?? tests/test_walk_forward_gate_apply.py
?? tests/test_walk_forward_gate_attack_apply.py
?? tests/test_walk_forward_gate_attack_bar.py
?? tests/test_walk_forward_gate_attack_failopen.py
?? tests/test_walk_forward_gate_attack_leak.py
?? tests/test_walk_forward_gate_attack_res.py
?? tests/test_walk_forward_gate_attack_stats.py
?? tests/test_walk_forward_gate_blind.py
?? tests/test_walk_forward_gate_core.py
?? tests/test_walk_forward_gate_crosscheck_s106a.py
?? tests/test_walk_forward_gate_e2e.py
?? tests/test_walk_forward_gate_final3_s105a.py
?? tests/test_walk_forward_gate_fixpass2_s109n.py
?? tests/test_walk_forward_gate_fixpass3_s109p.py
?? tests/test_walk_forward_gate_fixpass_s109e.py
?? tests/test_walk_forward_gate_loop_hook.py
?? tests/test_walk_forward_gate_owner_s104a.py
?? tests/test_walk_forward_gate_s99f3.py
?? tests/test_walk_forward_gate_stats.py
?? utils/gate_reservation.py
?? utils/search_horizon.py
?? utils/step2_provenance.py
```

</details>
