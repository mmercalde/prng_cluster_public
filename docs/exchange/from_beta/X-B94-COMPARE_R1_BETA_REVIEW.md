# X-B94-COMPARE R1 — Team Beta review before commit

2026-12-10, read at 11:03 PST. Staged base `1d6e2f1a348fcf218489cbd9dffe4aa2d8a6e77f` in `/home/michael/tfm_worktrees/b94-20261210`. Main was `da9676690746bf14bfa9635aba436cb2da5a1d44` and its only porcelain entry at read time was `?? docs/exchange/to_beta/X-B94-COMPARE_R1_ALPHA_REVIEW_REQUEST_step5_failed_family_package.md`. The block below records staging `git status --porcelain` at read time.

```text
 M meta_prediction_optimizer_anti_overfit.py
 M tests/test_ch14_diag_land_defaults.py
 M tests/test_flag_model_binding.py
 M tests/test_r19_score_carryover.py
 M tests/test_step5_old_vmap_guard.py
?? docs/drafts/step5_b94_20261210/
?? tests/test_b94_compare_failure_paths.py
?? tests/test_b94_pair_restore.py
```

## Prior record

Alpha supplied searches, governing records, labels and search limits. I searched `docs/TB_RULING_*`, `docs/PROPOSAL_*`, chapter audits, the master list and exchange for B94, failed-family archive and restore, non-finite winner fallback, sidecar mismatch and interrupted rollback. I checked the named owner rulings, the current B94/B80/B109 and item 4c rows, and the relevant staged package and attack sections.

**Finding 1 — ALREADY RECORDED. The request misses the 10:50 owner ruling.** The question about `rc N, no output captured` was settled before this review. Michael called for keeping the last lines of each child's error output in a separate small change after the package lands. This ruling supersedes the open question in the request and leaves that follow-up outside this landing. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:100–102`, `docs/TODO_CONSOLIDATED.md:298`.

- **ALREADY RECORDED.** Clear failed-child model files, refuse a final NN metrics line without usable `r2`, hash each archived sidecar and restore the baseline sidecar on strict refusal. The item 4c ruling keeps strict refusal for this package and records the later split by failure reason. B109 carries the all-families-failed exit change. `OWNER_RULING_lead_recommends_20261207.txt:4`, `docs/drafts/todo_recount_20261207/LEAD_RECOMMENDS_LIST.md:29`, `OWNER_RULING_open_questions_20261209.txt:13–15`, `OWNER_RULING_item4c_compare_failure_20261130.txt:2–3`, `docs/TODO_CONSOLIDATED.md:108,284,298,313`, `CLAUDE.md:158`, `docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md:199–209`.
- **ALREADY RECORDED.** The independent attacks already document F5 fallback (A3), the separate N1–N3 final-restore gaps, and the older post-promotion NN gap. `docs/drafts/step5_b94_20261210/ATTACK_s180a.md:84–105`, `docs/drafts/step5_b94_20261210/ATTACK2_s183a.md:84–100,116–129`.
- **NEW.** The earlier per-child model rollback leaves the just-archived child's sidecar live while it changes the checkpoint. See Q4. No `CHANGES A RULING` item.

Search limits were the named staging folder, the main-tree documents and local evidence cited here. Rigs, live run state, private remote branches and other agents' work folders were outside the search.

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · Failed-family canonical files and archive | NO OBJECTION | — |
| Q2 · Final NN worker `r2` | NO OBJECTION | — |
| Q3 · Sidecar hash and recorded failure cause | NO OBJECTION | — |
| Q4 · Strict refusal leaves a consistent pair | OBJECTION | LIVE — An interrupted per-child rollback can strand a valid failed-child sidecar beside a restored or partially written checkpoint. |
| Q5 · Refused NN fit preserves the previous checkpoint | NO OBJECTION | — |
| Q6 · N1–N3 | OBJECTION | LIVE — An ordinary restore write error can discard the already-collected per-family failure record before the only summary write. |
| Q7 · Gate changes | NO OBJECTION | — |
| Q8 · Other wrong-winner path | OBJECTION | THEORETICAL — The fallback promotes an excluded family if it is the only successful child and its sidecar score is non-finite, a production input combination this review did not establish. |

## Reasoning

**Q1.** For the five listed canonical basenames, the parent records whether each file existed before the child, skips the model copies into a nonzero child's archive and restores the pre-child bytes or removes a newly created file. The snapshot includes a successful earlier child's bytes, and the failed-child branch touches canonical destinations only. This holds when rollback completes on regular files. Q4 covers interrupted rollback, and the attack's A5 remains recorded for the separate `neural_net_trial-1.pth` scratch file after worker death. `meta_prediction_optimizer_anti_overfit.py:263–267,294–296,375–378,396–418,3211–3229`, `docs/drafts/step5_b94_20261210/ATTACK_s180a.md:90–91`.

**Q2.** The final-fit parser checks the first JSON metrics line before accepting its score. It rejects missing values, strings, booleans, non-finite floats and integers that overflow float conversion. With no usable JSON line, the required Category B fields stay unset and the fit raises before promotion. The Optuna final refit calls this method before using the returned metrics. `meta_prediction_optimizer_anti_overfit.py:2182–2199,3235–3297`, `tests/test_b94_compare_failure_paths.py:156–182`.

**Q3.** In a completed summary, a successful archive copy supplies the hash from that family's archive path. A failed child can contribute its own sidecar, even if the JSON is incomplete, and its score remains null. Missing or unreadable archived bytes produce null with a reason. The failure-cause detail follows Finding 1. This verifies the file attribution for the staged writer and the completed summary. `meta_prediction_optimizer_anti_overfit.py:146–168,373–379,395–449`, `tests/test_b94_compare_failure_paths.py:268–315`.

**Q4.** The final refusal block clears the current sidecar before restoring baseline models and puts the baseline sidecar back last. The earlier per-child block archives the failed child's sidecar and then changes model files while that sidecar is still canonical. On the strict path, the next clear is before the next child or in the final refusal handler. I reproduced two states with regular files and a stubbed LightGBM child that wrote a valid sidecar and checkpoint before returning 1. An interruption just after per-child rollback left the old checkpoint beside the failed child's valid sidecar. An injected `ENOSPC` during the rollback write left a partial checkpoint beside the same sidecar. Both cases left no summary. That block runs before the `step2_apply` switch, so the exposure also exists in default compare mode. WATCHER has a process-group timeout and reports process failure. The effect shown here is the mismatched pair left on disk. A later Step 6 reader with a recorded checkpoint hash rejects that mismatch. `meta_prediction_optimizer_anti_overfit.py:373–379,395–418,452–478`, `agents/watcher_agent.py:2775–2795,2812–2817,3431–3444`, `prediction_generator.py:570–604`.

Archive and hash-check the failed child's sidecar, then clear its canonical path before restoring or removing any checkpoint. Add a fault case at the per-child restore boundary. The existing halfway test injects its fault in `baseline_backup` restore and cannot cover this earlier block. `tests/test_b94_pair_restore.py:115–130`.

**Q5.** Worker error, metrics refusal and errors in the remaining pre-promotion checks leave the prior `best_model.pth` in place. The refusal helper removes only the trial path. The first parent operation that can replace the prior checkpoint is `os.replace` after those checks. The accepted-fit window after that replace is the recorded older gap. `meta_prediction_optimizer_anti_overfit.py:3211–3229,3274–3298,3307–3323`, `tests/test_b94_pair_restore.py:164–193`, `docs/drafts/step5_b94_20261210/READY_s181a.md:78–81`.

**Q6.** N1 is live in my assessment. Alpha recorded the break but proposes treating it as nonblocking. I injected `ENOSPC` at a final `baseline_backup` copy after all four child statuses had been collected. The canonical sidecar was absent and no failure summary was written even though the fault was confined to the model copy. Persist the child outcomes independently of model restoration and record the restoration error when possible. N2 needs a copy that silently returns wrong bytes. N3 needs a child-created symlink at the canonical checkpoint path. The normal save paths write checkpoints at the named path, or copy staged bytes there, and the NN promotion uses a replace. I found no evidence of either N2 or N3 in current operation. `meta_prediction_optimizer_anti_overfit.py:87–92,433–478,1530–1574,3295–3298`, `docs/drafts/step5_b94_20261210/ATTACK2_s183a.md:84–86`.

**Q7.** The three successful-child comparisons validate the added digest against the actual per-family archive before excluding that field from the baseline comparison. The Chapter 14 gate updates the expected flags and also fails if any of the forbidden archive paths survives. Its control is a CatBoost failure that writes no sidecar. The separate B94 gate covers a failed child that writes its own sidecar and correctly archives it. `tests/test_step5_old_vmap_guard.py:960–987,1014–1022`, `tests/test_flag_model_binding.py:966–981`, `tests/test_r19_score_carryover.py:257–270`, `tests/test_ch14_diag_land_defaults.py:859–871,1066–1072,1084–1093`, `tests/test_b94_compare_failure_paths.py:268–289`.

**Q8.** Recorded A3 reproduces on this package. With LightGBM the only successful child and `NaN` in its sidecar, compare off reported `cannot win`, selected LightGBM with a null winner score and restored its checkpoint. Both fallback loops ignore score exclusion. The package test supplies three finite alternatives and does not reach that fallback. Tree final-fit code can serialize its calculated R² without a finite guard, but I did not establish this combination with current production inputs. Keep A3 on B94 and exercise the all-unscored branch before claiming F5 excludes every non-finite family from winning. `meta_prediction_optimizer_anti_overfit.py:420–428,441–443,480–519,1317–1343,2189–2215,3590–3604,1630–1633`, `tests/test_b94_compare_failure_paths.py:231–237`, `docs/drafts/step5_b94_20261210/ATTACK_s180a.md:84–85`.

## Evidence run and read

- Matching SHA-256 for the six requested hashed files before and after the checks. The seventh file's staged diff exactly matched `proposed_land_defaults_s187a.diff`. `git diff --check` passed. Main and staging base had no committed differences in the reviewed paths.
- With `~/venvs/torch` active, the three stubbed suites `test_b94_compare_failure_paths.py`, `test_b94_pair_restore.py` and `test_r19_score_carryover.py` passed **61/61**. Log `/tmp/beta-b94-tests.3UMQTPmz/pytest.log`. Four separate scratch probes reproduced the two Q4 cases, N1 and A3. Probe and log under `/tmp/beta-b94-probes.g5ntjC8S/`.
- Read the lead's compare proof log: **36/36** gates and **2/2** mutants, SHA-256 `e54d40354c473f8046a706db39ea7d4b72cc79dd55d9aab8c67061b8a236031b`, `/home/michael/tfm_worktrees/_briefs/20261210/b94_land_defaults_compare.log:43`. Beta execution of the remaining package suites, the full fresh-copy proof and a real fit for the fault cases is **UNAVAILABLE** for this review. No pool hit-rate measurement was part of these checks.
