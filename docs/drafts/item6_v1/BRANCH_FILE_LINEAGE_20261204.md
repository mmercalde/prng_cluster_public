# Branch file lineage: files changed on both a branch and main (lead, 2026-12-04)

Made by the lead on VM101 at main `549b73a`, read-only, with `lineage.sh` (below). Input: the 84 `DIFF BOTH_CHANGED`
lines of the lead's branch comparison of 11:50 (each file a branch changed that main also changed).

For each file the script asks one question: is the branch's version of the file, byte for byte, a version that main's
own history of that file once held? If yes (`MAIN_HAD_IT_AT_<commit>_<date>`), main took that exact file and then moved
on, so the branch holds nothing in that file that main did not already receive. If no (`NOT_A_MAIN_VERSION`), the file
must be read. `branch_only_lines=a/b` counts the branch file's distinct non-blank lines (b) that appear nowhere in
main's file (a). It is a size hint only: a line can be absent because main rewrote it.

Result: 31 of 84 are earlier versions of main's file. 53 are not and are still to be read by the lead.
Limits: content was compared by git blob id and by line; no file was read for meaning in this pass. A branch file that
main took and later changed on purpose and a branch file main never took look different here only by the first column.

## Table

```
NOT_A_MAIN_VERSION	origin/step2-repair	branch_only_lines=76/601	branch_last=2026-11-24	main_last=2026-12-03	full_scoring_worker.py
NOT_A_MAIN_VERSION	origin/step2-repair	branch_only_lines=46/374	branch_last=2026-11-24	main_last=2026-12-03	generate_step3_scoring_jobs.py
NOT_A_MAIN_VERSION	origin/step2-repair	branch_only_lines=221/2381	branch_last=2026-11-24	main_last=2026-12-03	meta_prediction_optimizer_anti_overfit.py
NOT_A_MAIN_VERSION	origin/step2-repair	branch_only_lines=107/836	branch_last=2026-11-24	main_last=2026-12-03	prediction_generator.py
NOT_A_MAIN_VERSION	origin/step2-repair	branch_only_lines=13/273	branch_last=2026-11-24	main_last=2026-12-02	run_scorer_meta_optimizer.sh
NOT_A_MAIN_VERSION	origin/step2-repair	branch_only_lines=70/392	branch_last=2026-11-24	main_last=2026-12-03	run_step3_full_scoring.sh
MAIN_HAD_IT_AT_4135951_2026-11-29	origin/step2-repair	branch_only_lines=5/535	branch_last=2026-11-23	main_last=2026-12-02	scorer_trial_worker.py
NOT_A_MAIN_VERSION	origin/step2-repair	branch_only_lines=9/662	branch_last=2026-11-24	main_last=2026-11-25	survivor_scorer.py
NOT_A_MAIN_VERSION	origin/step2-repair	branch_only_lines=7/417	branch_last=2026-11-24	main_last=2026-12-02	tests/test_step2_launcher_c1.py
MAIN_HAD_IT_AT_4135951_2026-11-29	origin/step2-repair	branch_only_lines=10/361	branch_last=2026-11-24	main_last=2026-11-29	tests/test_step2_worker_c2.py
NOT_A_MAIN_VERSION	origin/step2-repair	branch_only_lines=115/326	branch_last=2026-11-24	main_last=2026-12-03	utils/step2_config.py
MAIN_HAD_IT_AT_2384024_2026-11-25	origin/ch14-learn	branch_only_lines=37/855	branch_last=2026-11-23	main_last=2026-12-01	chapter_13_orchestrator.py
MAIN_HAD_IT_AT_7cac105_2026-11-25	origin/ch14-learn	branch_only_lines=7/552	branch_last=2026-11-23	main_last=2026-12-03	full_scoring_worker.py
NOT_A_MAIN_VERSION	origin/ch14-learn	branch_only_lines=33/2224	branch_last=2026-11-23	main_last=2026-12-03	meta_prediction_optimizer_anti_overfit.py
NOT_A_MAIN_VERSION	origin/ch14-learn	branch_only_lines=7/281	branch_last=2026-11-23	main_last=2026-11-25	models/feature_manifest.py
NOT_A_MAIN_VERSION	origin/ch14-learn	branch_only_lines=1/501	branch_last=2026-11-23	main_last=2026-11-26	per_survivor_attribution.py
MAIN_HAD_IT_AT_2384024_2026-11-25	origin/ch14-learn	branch_only_lines=39/802	branch_last=2026-11-23	main_last=2026-12-03	prediction_generator.py
NOT_A_MAIN_VERSION	origin/ch14-learn	branch_only_lines=29/329	branch_last=2026-11-23	main_last=2026-11-26	scripts/diagnostics/attribution_cycle.py
NOT_A_MAIN_VERSION	origin/ch14-learn	branch_only_lines=27/521	branch_last=2026-11-23	main_last=2026-11-25	tests/test_ll_feature_settings.py
NOT_A_MAIN_VERSION	origin/selfplay-nn	branch_only_lines=134/924	branch_last=2026-11-23	main_last=2026-12-04	chapter_13_acceptance.py
NOT_A_MAIN_VERSION	origin/selfplay-nn	branch_only_lines=57/59	branch_last=2026-11-23	main_last=2026-11-28	docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md
NOT_A_MAIN_VERSION	origin/selfplay-nn	branch_only_lines=128/1163	branch_last=2026-11-23	main_last=2026-11-28	inner_episode_trainer.py
NOT_A_MAIN_VERSION	origin/selfplay-nn	branch_only_lines=30/630	branch_last=2026-11-23	main_last=2026-12-04	modules/learning_telemetry.py
NOT_A_MAIN_VERSION	origin/selfplay-nn	branch_only_lines=53/203	branch_last=2026-11-23	main_last=2026-11-28	selfplay_fold_worker.py
NOT_A_MAIN_VERSION	origin/selfplay-nn	branch_only_lines=248/1100	branch_last=2026-11-23	main_last=2026-12-04	selfplay_orchestrator.py
NOT_A_MAIN_VERSION	origin/selfplay-nn	branch_only_lines=529/752	branch_last=2026-11-23	main_last=2026-12-03	tests/test_selfplay_nn.py
NOT_A_MAIN_VERSION	origin/selfplay-nn	branch_only_lines=44/715	branch_last=2026-11-23	main_last=2026-11-28	train_single_trial.py
NOT_A_MAIN_VERSION	origin/selfplay-nn	branch_only_lines=4/90	branch_last=2026-11-23	main_last=2026-11-28	utils/nn_feature_scaler.py
MAIN_HAD_IT_AT_00e2ee7_2026-11-22	origin/pwc-offset	branch_only_lines=2/257	branch_last=2026-11-23	main_last=2026-12-01	agent_manifests/window_optimizer.json
NOT_A_MAIN_VERSION	origin/pwc-offset	branch_only_lines=6/594	branch_last=2026-11-23	main_last=2026-11-25	docs/LEADS.md
MAIN_HAD_IT_AT_f916532_2026-11-22	origin/pwc-offset	branch_only_lines=0/16	branch_last=2026-11-23	main_last=2026-12-04	docs/exchange/DEFERRED.md
NOT_A_MAIN_VERSION	origin/pwc-offset	branch_only_lines=0/57	branch_last=2026-11-23	main_last=2026-12-04	docs/exchange/LEDGER.md
MAIN_HAD_IT_AT_f916532_2026-11-22	origin/pwc-offset	branch_only_lines=0/910	branch_last=2026-11-23	main_last=2026-12-01	utils/step1_search_ledger.py
MAIN_HAD_IT_AT_f916532_2026-11-22	origin/pwc-offset	branch_only_lines=18/1672	branch_last=2026-11-23	main_last=2026-12-04	window_optimizer.py
MAIN_HAD_IT_AT_f916532_2026-11-22	origin/pwc-offset	branch_only_lines=24/979	branch_last=2026-11-23	main_last=2026-12-04	window_optimizer_bayesian.py
MAIN_HAD_IT_AT_f916532_2026-11-22	origin/pwc-offset	branch_only_lines=13/3257	branch_last=2026-11-23	main_last=2026-12-04	window_optimizer_integration_final.py
NOT_A_MAIN_VERSION	origin/practice-streams	branch_only_lines=0/350	branch_last=2026-11-23	main_last=2026-12-04	docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md
NOT_A_MAIN_VERSION	origin/practice-streams	branch_only_lines=25/598	branch_last=2026-11-23	main_last=2026-12-04	scripts/practice/practice_streams.py
NOT_A_MAIN_VERSION	origin/practice-streams	branch_only_lines=31/355	branch_last=2026-11-23	main_last=2026-12-04	tests/test_practice_streams.py
NOT_A_MAIN_VERSION	s173_pre_split_backup	branch_only_lines=31/588	branch_last=2026-05-03	main_last=2026-11-21	persistent/pwc_worker_service.py
NOT_A_MAIN_VERSION	s173_pre_split_backup	branch_only_lines=208/1480	branch_last=2026-05-03	main_last=2026-11-21	persistent_worker_coordinator.py
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=18/38	branch_last=2026-11-23	main_last=2026-11-25	docs/drafts/loop_v1/runH_commands/00_base.sh
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=19/39	branch_last=2026-11-23	main_last=2026-11-25	docs/drafts/loop_v1/runH_commands/01_sieve_on.sh
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=19/39	branch_last=2026-11-23	main_last=2026-11-25	docs/drafts/loop_v1/runH_commands/02_target_hits.sh
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=20/40	branch_last=2026-11-23	main_last=2026-11-25	docs/drafts/loop_v1/runH_commands/03_rankers.sh
MAIN_HAD_IT_AT_7cac105_2026-11-25	origin/e2e-map	branch_only_lines=7/552	branch_last=2026-11-23	main_last=2026-12-03	full_scoring_worker.py
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=33/2224	branch_last=2026-11-23	main_last=2026-12-03	meta_prediction_optimizer_anti_overfit.py
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=7/281	branch_last=2026-11-23	main_last=2026-11-25	models/feature_manifest.py
MAIN_HAD_IT_AT_7cac105_2026-11-25	origin/e2e-map	branch_only_lines=76/830	branch_last=2026-11-23	main_last=2026-12-03	prediction_generator.py
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=9/683	branch_last=2026-11-23	main_last=2026-11-29	scripts/diagnostics/e2e_step3_harness.py
MAIN_HAD_IT_AT_50cd683_2026-11-25	origin/e2e-map	branch_only_lines=1/371	branch_last=2026-11-23	main_last=2026-12-03	scripts/diagnostics/e2e_step3_selftest.py
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=1/213	branch_last=2026-11-23	main_last=2026-11-25	scripts/diagnostics/e2e_step5_shim.py
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=9/1318	branch_last=2026-11-23	main_last=2026-11-25	scripts/diagnostics/e2e_walk_forward.py
NOT_A_MAIN_VERSION	origin/e2e-map	branch_only_lines=3/618	branch_last=2026-11-23	main_last=2026-11-25	scripts/diagnostics/e2e_walk_forward_selftest.py
MAIN_HAD_IT_AT_abdf9f7_2026-11-24	origin/anchor-brief2	branch_only_lines=2/265	branch_last=2026-11-23	main_last=2026-12-01	agent_manifests/window_optimizer.json
MAIN_HAD_IT_AT_bd5eb56_2026-11-24	origin/anchor-brief2	branch_only_lines=1/275	branch_last=2026-11-23	main_last=2026-11-24	docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md
MAIN_HAD_IT_AT_bd5eb56_2026-11-24	origin/anchor-brief2	branch_only_lines=11/587	branch_last=2026-11-23	main_last=2026-11-25	tests/test_step1_screen.py
MAIN_HAD_IT_AT_bd5eb56_2026-11-24	origin/anchor-brief2	branch_only_lines=9/780	branch_last=2026-11-23	main_last=2026-11-24	tests/test_window_anchor_brief2.py
NOT_A_MAIN_VERSION	origin/anchor-brief2	branch_only_lines=1/450	branch_last=2026-11-23	main_last=2026-11-25	utils/step1_screen.py
MAIN_HAD_IT_AT_bd5eb56_2026-11-24	origin/anchor-brief2	branch_only_lines=0/931	branch_last=2026-11-23	main_last=2026-12-01	utils/step1_search_ledger.py
MAIN_HAD_IT_AT_bd5eb56_2026-11-24	origin/anchor-brief2	branch_only_lines=17/1798	branch_last=2026-11-23	main_last=2026-12-04	window_optimizer.py
MAIN_HAD_IT_AT_bd5eb56_2026-11-24	origin/anchor-brief2	branch_only_lines=17/998	branch_last=2026-11-23	main_last=2026-12-04	window_optimizer_bayesian.py
MAIN_HAD_IT_AT_bd5eb56_2026-11-24	origin/anchor-brief2	branch_only_lines=10/3392	branch_last=2026-11-23	main_last=2026-12-04	window_optimizer_integration_final.py
NOT_A_MAIN_VERSION	origin/ch14-diag	branch_only_lines=28/2283	branch_last=2026-11-23	main_last=2026-12-03	meta_prediction_optimizer_anti_overfit.py
NOT_A_MAIN_VERSION	origin/ch14-diag	branch_only_lines=7/179	branch_last=2026-11-23	main_last=2026-11-25	tests/ch14_wave1_mutants.py
NOT_A_MAIN_VERSION	origin/ch14-diag	branch_only_lines=10/161	branch_last=2026-11-23	main_last=2026-11-28	tests/ch14_wave2_mutants.py
NOT_A_MAIN_VERSION	origin/ch14-diag	branch_only_lines=12/479	branch_last=2026-11-23	main_last=2026-11-27	tests/test_ch14_diag_wave1.py
NOT_A_MAIN_VERSION	origin/ch14-diag	branch_only_lines=16/508	branch_last=2026-11-23	main_last=2026-11-26	tests/test_ch14_diag_wave2.py
MAIN_HAD_IT_AT_ba1d73e_2026-11-25	origin/ch14-diag	branch_only_lines=7/748	branch_last=2026-11-23	main_last=2026-11-28	train_single_trial.py
MAIN_HAD_IT_AT_ba1d73e_2026-11-25	origin/ch14-diag	branch_only_lines=0/1341	branch_last=2026-11-23	main_last=2026-11-27	training_diagnostics.py
NOT_A_MAIN_VERSION	origin/ch14-diag	branch_only_lines=41/1233	branch_last=2026-11-23	main_last=2026-11-27	training_health_check.py
NOT_A_MAIN_VERSION	origin/e2e-grader	branch_only_lines=19/602	branch_last=2026-11-23	main_last=2026-11-25	docs/LEADS.md
MAIN_HAD_IT_AT_76234eb_2026-11-24	origin/e2e-grader	branch_only_lines=0/218	branch_last=2026-11-24	main_last=2026-11-28	docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md
MAIN_HAD_IT_AT_76234eb_2026-11-24	origin/e2e-grader	branch_only_lines=0/1247	branch_last=2026-11-23	main_last=2026-11-24	scripts/diagnostics/e2e_grader.py
MAIN_HAD_IT_AT_76234eb_2026-11-24	origin/e2e-grader	branch_only_lines=18/1314	branch_last=2026-11-24	main_last=2026-11-25	scripts/diagnostics/switch_check.py
MAIN_HAD_IT_AT_76234eb_2026-11-24	origin/e2e-grader	branch_only_lines=4/372	branch_last=2026-11-24	main_last=2026-11-25	tests/mutate_e2e_grader.py
NOT_A_MAIN_VERSION	origin/e2e-grader	branch_only_lines=3/786	branch_last=2026-11-23	main_last=2026-11-24	tests/test_e2e_grader.py
MAIN_HAD_IT_AT_76234eb_2026-11-24	origin/e2e-grader	branch_only_lines=5/382	branch_last=2026-11-24	main_last=2026-11-25	tests/test_switch_check.py
NOT_A_MAIN_VERSION	origin/e2e-vote	branch_only_lines=6/1202	branch_last=2026-11-23	main_last=2026-12-03	scripts/diagnostics/e2e_vote_harness.py
NOT_A_MAIN_VERSION	origin/e2e-vote	branch_only_lines=10/1098	branch_last=2026-11-23	main_last=2026-12-03	tests/test_e2e_vote_harness.py
NOT_A_MAIN_VERSION	origin/e2e-vote	branch_only_lines=4/275	branch_last=2026-11-23	main_last=2026-11-25	tests/test_e2e_vote_ll5.py
NOT_A_MAIN_VERSION	origin/e2e-vote	branch_only_lines=8/340	branch_last=2026-11-23	main_last=2026-11-25	tests/test_e2e_vote_ordering.py
MAIN_HAD_IT_AT_27ae7a9_2026-08-07	origin/s172-bp-r3-review	branch_only_lines=234/5126	branch_last=2026-08-07	main_last=2026-11-22	miner/range_miner_coordinator.py
MAIN_HAD_IT_AT_27ae7a9_2026-08-07	origin/s172-bp-r3-review	branch_only_lines=24/2484	branch_last=2026-08-07	main_last=2026-11-14	tests/test_s172_staging_backpressure.py
```

## Script

```bash
#!/bin/bash
# read-only: is the branch's version of each differing file an earlier version of main's file?
M=~/distributed_prng_analysis; R=/mnt/scratch/tfm_worktrees/_read/s91; W=$(mktemp -d /tmp/lineage.XXXXXX)
cd $M || exit 1
awk '/^### /{b=$2} /^DIFF/{print b"\t"$3}' $R/branches.txt | while IFS=$'\t' read -r b f; do
  tb=$(git rev-parse "$b:$f" 2>/dev/null)
  hit=$(git rev-list main -- "$f" | while read -r c; do [ "$(git rev-parse "$c:$f" 2>/dev/null)" = "$tb" ] && { git log -1 --format=%h_%ad --date=short $c; break; }; done)
  git show "$b:$f" | grep -v '^[[:space:]]*$' | sort -u > $W/t; git show "main:$f" | sort -u > $W/o
  only=$(comm -23 $W/t $W/o | wc -l); tot=$(wc -l < $W/t)
  bd=$(git log -1 --format=%ad --date=short "$b" -- "$f"); md=$(git log -1 --format=%ad --date=short main -- "$f")
  printf '%s\t%s\tbranch_only_lines=%s/%s\tbranch_last=%s\tmain_last=%s\t%s\n' "${hit:+MAIN_HAD_IT_AT_$hit}${hit:-NOT_A_MAIN_VERSION}" "$b" "$only" "$tot" "$bd" "$md" "$f"
done
rm -rf $W
```

## Read record, 2026-12-04 afternoon (lead)

Of the 53 differing files that are not an earlier version of main's file, the lead read 40. Method and its limit:
for each file, the lines that are on the branch and not in main's file were listed (`diff` with only new-line
output, branch against main `549b73a`) and each was checked against main by search. This is a line-level read, not
a full side-by-side read of each file.

- 29 files with 20 or fewer branch-only lines (two with none): nothing left to port. Main holds each in a later
  form. Examples: `survivor_scorer.py` (branch `BATCH_METADATA_FIELDS` is main's `METADATA_MERGE_FIELDS` with the
  `fallback_metadata_merge` setting); `utils/nn_feature_scaler.py` (main is version 1.1.0); LEADS L-8 and L-9 are in
  main's `docs/LEADS.md`; the e2e and ch14 test files differ by worktree paths and the old base `41ad509`.
- 11 files with 21 to 45 branch-only lines: 10 have nothing left to port (LL-3 exclusions, `record_event`, the scale
  guard, `write_practice`, stale-report and skip rules are on main in later forms).
- 1 real item: `s173_pre_split_backup:persistent/pwc_worker_service.py`. The S173 first-fault hooks
  (`ActiveJobState`, `write_gpu_bus_map`, `on_chunk_start/end`) are not in main's file. This is row A9: known, PWC,
  non-certifying. To decide: re-apply or retire with a record.
- 13 files still to read, all heavy, and these are the port work: `step2-repair` 6 (`full_scoring_worker.py`,
  `generate_step3_scoring_jobs.py`, `meta_prediction_optimizer_anti_overfit.py`, `prediction_generator.py`,
  `run_step3_full_scoring.sh`, `utils/step2_config.py`); `selfplay-nn` 6 (`chapter_13_acceptance.py`,
  `inner_episode_trainer.py`, `selfplay_fold_worker.py`, `selfplay_orchestrator.py`, `tests/test_selfplay_nn.py`,
  the X-SELFPLAY-NN R1 request); `s173_pre_split_backup:persistent_worker_coordinator.py`.
