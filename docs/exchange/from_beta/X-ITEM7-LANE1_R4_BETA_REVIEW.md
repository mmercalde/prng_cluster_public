# X-ITEM7-LANE1 R4 — Beta review of backup v5

2026-12-06 · Before landing · Base `1637ebe541b4565453e7d3737334711d1edb505c`

## Prior record

**Finding 1 · ALREADY RECORDED.** R4 omits the owner's R1 instruction to add `~/tfm_gate_state` to the VM101 backup list. The same ruling records P1's distinction between the verdict in the journal and the verdict shown to the chooser. The two later backup rulings cited by Alpha specify the sealed-results exclusion and per-try keep list. `logs/e2e_session/OWNER_RULING_item7_19q_20261205.txt:7–8`, `logs/e2e_session/OWNER_RULING_item7_3q_20261205.txt:5–6`, `logs/e2e_session/OWNER_RULING_item7_s105a_3q_20261205.txt:5–6`.

Searched the Item 7 draft, attack and exchange records, TODO, leads, proposals, prior rulings and chapter audits for the snapshot race, head temporaries and saved journal hashes. R2 Q3, the A5-3a mirror case and Alpha's general warning about post-snapshot hashes are **ALREADY RECORDED**. The v5 snapshot and the specific temporary-head path below are **NEW**. **CHANGES A RULING** — none. Live gate state, backup destinations and other hosts were outside the search.

## Positions

| Question | Position | Severity |
|---|---|---|
| 3′. Locked snapshot and residual hash exposure | SUGGESTION | — |

**R2 Q3 is closed for the journal, final head files and request mirror.** v5 reads those files together under the gate's journal lock and queues snapshot copies or views derived from them. With no lock, it withholds all three. The gate writes the journal and head under its exclusive lock and mirrors `REQUEST_SEEN` before releasing that lock. `docs/drafts/item7_v1/fixw_s109w/R1_tfm_state_backup_gate_state_v5.patch:80–120,258–300`, `agents/walk_forward_gate_io.py:493–504,631–657`, `agents/walk_forward_gate.py:2020–2032,2532–2550`.

**The remaining digest exposure is nonblocking for this review.** In a local fixture, I paused the gate's head update before rename, after the backup had taken its snapshot. The staging loop copied `.journal.head.json.tmp.*` with the SHA-256 and sequence number of the new sealed line. That hidden filename falls outside the patch's head filter. The three staged files still matched the snapshot. Verdict recovery is **UNAVAILABLE**. A test of whether the digest reveals the verdict would need to work from staged files alone. Matching candidate journal records also requires the sealed `gate_result_sha256` and the exact journal timestamp. Exclude `.journal.head.json.tmp.*` from collection and cover that writer timing in the regression. `agents/walk_forward_gate_io.py:311–325,589–591,652–656`, `agents/walk_forward_gate.py:2021–2027`, `docs/drafts/item7_v1/fixw_s109w/R1_tfm_state_backup_gate_state_v5.patch:77–78,279–305`, `~/bin/tfm_state_backup.sh:483–495`, `docs/drafts/item7_v1/ATTACK5_ITEM7_FIXPASS2_20261206.md:120–133`.

## Checks

All 163 manifest hashes matched. v5 applied to a temporary script copy and `bash -n` passed. The focused suite passed 5/5 in the Torch environment after I narrowed two `/tmp` path guards to allow only the fixture directory in a disposable source copy. The independent staging check used the repository's gate writer and v5 staging code with a synthetic journal and controlled rename timing. End-to-end backup execution was **UNAVAILABLE** in this review.

<details>
<summary>git status --porcelain at intake</summary>

```text
 M .gitignore
 M agents/watcher_agent.py
 M agents/watcher_applied_record.py
 M agents/watcher_loop.py
 M docs/exchange/DEFERRED.md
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
?? docs/drafts/item7_v1/READY_ITEM7_BACKUP_RACE_20261206.md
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
?? docs/drafts/item7_v1/fixw_s109w/
?? docs/drafts/item7_v1/owner_answers_s104a/
?? docs/drafts/item7_v1/port_s97a/
?? docs/drafts/item7_v1/t_blind_evidence/
?? docs/exchange/from_beta/X-ITEM7-LANE1_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-ITEM7-LANE1_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-ITEM7-LANE1_R3_BETA_REVIEW.md
?? docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v2.md
?? docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v3.md
?? docs/exchange/to_beta/X-ITEM7-LANE1_R2_ALPHA_REPLY.md
?? docs/exchange/to_beta/X-ITEM7-LANE1_R3_ALPHA_REPLY.md
?? docs/exchange/to_beta/X-ITEM7-LANE1_R4_ALPHA_REPLY.md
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
?? tests/test_walk_forward_gate_backup_race_s109w.py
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
