# X-B94-COMPARE R3 — Team Beta review before commit

2026-12-11 PST. Reviewed the staged package on `336063b536350fc85ad6420a7847d29f1d0e44b8`. Main was `ec37d21819c75c9c9ec6b8415667df41c2826a5e`. None of the 14 package paths changed between those commits.

`git status --porcelain` on main at intake

```text
?? docs/exchange/to_beta/X-B94-COMPARE_R3_ALPHA_REPLY_step5_failed_family_package.md
```

`git status --porcelain` in the staged review folder at intake

```text
 M meta_prediction_optimizer_anti_overfit.py
 M scripts/diagnostics/e2e_step5_shim.py
 M tests/test_benching_switch.py
 M tests/test_ch14_diag_land_defaults.py
 M tests/test_ch14_diag_wave1.py
 M tests/test_ch14_diag_wave2.py
 M tests/test_flag_model_binding.py
 M tests/test_r19_score_carryover.py
 M tests/test_s115_step5_split_seed.py
 M tests/test_step5_old_vmap_guard.py
 M training_health_check.py
?? docs/drafts/step5_b94_20261210/
?? docs/exchange/to_beta/X-B94-COMPARE_R3_ALPHA_REPLY_step5_failed_family_package.md
?? tests/test_b94_compare_failure_paths.py
?? tests/test_b94_held_sidecar.py
?? tests/test_b94_pair_restore.py
```

## Prior record

I checked Alpha’s searches and searched `docs/exchange/`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, the audits and `docs/TODO_CONSOLIDATED.md` for B94, Step 5 restart and overlap, archive reuse, checkpoint reads and incomplete `--regrade` records. I read the staged design, build and attack sections on publication, restart and diagnostics. I checked the cited owner decisions and read the WATCHER and Step 6 paths on the staged base. I did not search other hosts, archived fits, private project documents or unrelated agent folders.

| Item | Label | Governing record |
|---|---|---|
| Step 6 reopens checked artifacts. The counted W2 route requires frozen artifacts or verification of the bytes consumed | ALREADY RECORDED | Finding 1 below. `docs/TODO_CONSOLIDATED.md:125`, hash survey C4, X-HASH-POLICY R2 Q8 |
| Held sidecars, the one-line `--regrade` correction and the order of the all-fail exit fix | ALREADY RECORDED | `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:287–288,426–430`, B136 |
| Step 5 file hashes, WATCHER freshness and offline report attribution | ALREADY RECORDED | `CLAUDE.md:158`, survey B15 and C1/C2, B35 and B23, R3 limits 9–10 |
| Late child, overlapping parents and same-second refusal | ALREADY RECORDED | R3 limits 2–3, `ATTACK_s272a.md:59–85` |
| The same-second refusal replaces the earlier run’s evidence before it stops | NEW | Finding 2 below |

No item changes a ruling.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · R2 Q4, interrupted runs | NO OBJECTION | — |
| Q2 · R2 Q6, archived sidecar lookup | NO OBJECTION | — |
| Q3 · The new refusal paths | SUGGESTION | — |
| Q4 · Limits 1–3 on this system | NO OBJECTION | — |
| Q5 · Winner, score, files and single-model runs | NO OBJECTION | — |
| Q6 · Defer the left-over child case | NO OBJECTION | — |

## Reasoning

**Q1.** The R2 LIVE objection is resolved. Once the parent clears the canonical sidecar, the child writes only to its family folder. The parent replaces the canonical sidecar after the winner’s checkpoint copies or after baseline restoration. With the canonical sidecar absent, WATCHER’s freshness check falls through to dispatch and Step 6 refuses the missing sidecar. I reran the first-record stop, the stop after a prior child’s record, the pipe-loss case and the completed control. For a single compare invocation with no competing writer, I found no further stop that lets resume use a pair other than the chosen winner or the pre-run baseline. The resume tests reach the dispatch decision and the Step 6 loader boundary with stubs. `meta_prediction_optimizer_anti_overfit.py:213–238,432–434,461–469,573–586,616–642`, `agents/watcher_agent.py:1377–1398,2587–2624`, `prediction_generator.py:461–470`, `tests/test_b94_held_sidecar.py:104–137,151–205,251–275`.

**Q2.** The R2 lookup objection is resolved. The lookup helper treats only `FileNotFoundError` as absence. Winner publication uses the archive record, and a failure opening the sidecar or reading its metadata at publication propagates to the restoration-error record. The regular winner `stat` and `open` EIO tests passed. I also injected each error at the final baseline-sidecar publication after four failed stub children. Both probes raised, retained all four outcomes and the archived baseline sidecar, and left the canonical sidecar absent. Add those two checks to the regular suite when the all-fail branch next changes. B136 governs the exit status when restoration succeeds. `meta_prediction_optimizer_anti_overfit.py:88–95,219–249,616–640`, `tests/test_b94_held_sidecar.py:448–494`, `docs/TODO_CONSOLIDATED.md:350`.

**Q3.** With a single writer and a fresh run directory, I found no ordinary fit that triggers the unexpected-sidecar or reused-folder refusal. A read error on a successful child’s sidecar can stop a real fit, and proceeding would let another family win without comparing that score. The reused-folder refusal protects score attribution but changes the earlier run’s evidence before refusing. Reserve the run directory before touching the baseline or canonical outputs, and give a retry its own ID or refuse it before any of those writes. Finding 2 gives the reproduced effect. `meta_prediction_optimizer_anti_overfit.py:177–191,334–364,461–469,493–519`.

**Q4.** No LIVE objection on the evidence reviewed. Limit 1 can skip the health check on resume after the right pair is published. The corresponding test reaches the XGBoost loader with that winner’s sidecar. Limits 2 and 3 remain THEORETICAL on the current operating evidence. They require overlapping writers. The live WATCHER instance waits on the child’s output pipe and attempts process-group cleanup on timeout. The loop also checks recorded children and scans workspace processes when reconciling an unfinished cycle. A direct CLI relaunch has a separate entry point. I found no evidence that the reported overlap occurred in a normal run. `meta_prediction_optimizer_anti_overfit.py:616–651`, `tests/test_b94_held_sidecar.py:180–205`, `agents/watcher_agent.py:3722–3731,3768–3785,4428–4444,5510–5523`, `agents/watcher_loop.py:636–690,1281–1294,1925–1930`.

**Q5.** I found no additional wrong winner, score or file on the serialized compare path. The standalone writers still resolve the normal output path without the compare-child marker, and the shim reads the path named by the compare parent. I reran the synthetic shim control and its wrong-path mutant. The offline regrade limitation is real. When an incomplete summary is excluded, the six-hour lookback can still attach a report to an older completed run. Carry that status with B23 when regrade attribution is used as evidence. `meta_prediction_optimizer_anti_overfit.py:213–217,515–528,589–612,1750–1752,3833–3836,3917–3919`, `scripts/diagnostics/e2e_step5_shim.py:199–223,405–409`, `tests/test_s115_step5_split_seed.py:110–112,263–275`, `training_health_check.py:1845–1858,1888–1896`, `docs/TODO_CONSOLIDATED.md:236`.

**Q6.** The late child may wait on a named follow-up linked to survey B15/B35 and C4. Alpha’s archive-window case can make Step 5 return success on a mixed pair. A stable mismatch is refused when the sidecar carries the expected checkpoint digest, and that digest can be absent even with WATCHER’s full diagnostics if tree report staging fails. The archive-time check would catch the measured mismatch when the digest exists. The follow-up also needs to cover writes after publication. Verify both timings and exercise a sidecar without an identity block. Keep the existing counted W2 requirement from Finding 1. `meta_prediction_optimizer_anti_overfit.py:503–515,623–630,3550–3564,3586–3600,3728–3729`, `agent_manifests/reinforcement.json:175–188,195–202`, `prediction_generator.py:570–610,1935–1956`, `ATTACK_s272a.md:59–77,88–103`.

## Findings

1. **ALREADY RECORDED · The prior record missed C4 and the counted W2 precondition.** Limit 2 describes refusal when a mismatch is visible to Step 6’s digest checks. Step 6 hashes before and after load, and the loader opens the public sidecar and model independently. The previously measured truncated replacement between the first hash and the load can fault before the second check. The master list already requires the counted W2 path to freeze the artifacts Steps 5, 6 and the seal consume or verify the bytes actually used. Carry that record with the follow-up. `docs/TODO_CONSOLIDATED.md:125`, `docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md:333–334`, `docs/exchange/from_beta/X-HASH-POLICY_R2_BETA_REVIEW.md:51`, `prediction_generator.py:570–610,1397–1406,1935–1956`, `models/model_factory.py:289–325,372–375`.
2. **NEW · A refused same-second retry replaces the prior run’s evidence.** I fixed the compare clock to one second in scratch, completed a stub run, then invoked compare again with the same timestamp. Before starting any child, the second call copied the previous winner into the earlier `baseline_backup`, cleared the canonical sidecar and replaced the completed per-run summary with an incomplete record whose `models` map was empty. The existing collision test checks the refusal. This probe checked the earlier artifacts too. I found no such collision in an operational run. `meta_prediction_optimizer_anti_overfit.py:80–86,193–203,240–249,334–364,459–469`, `tests/test_b94_held_sidecar.py:662–670`.

## Evidence

- All 14 listed file hashes and the package diff SHA-256 matched. The staged diff had no whitespace errors. The lead’s fresh-copy proof on `ec37d21` remains pending for this review.
- With the Torch environment active, the three B94 suites and R19 score suite passed **217/217**, including the private-filesystem ENOSPC cases. The scratch baseline-restore probes and the S17 control and mutant behaved as described. Logs are under `/tmp/beta-b94-r3.D1FAghND/`.
- I read Alpha’s 51,174-case original-judge sweep and the standalone W11 package log, which records 6/6. The full sweep, full shim suite and full walk-forward proof were not independently rerun. GPU fits, a live pipeline resume and held-out pool hit rates were **UNAVAILABLE** for this review.
