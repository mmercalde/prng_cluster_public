# X-B128C-CURVES · R1 · Team Beta review before commit · 2026-12-26

## Prior record

**Finding 1 — ALREADY RECORDED, missed governing decision.** Michael approved the December 19 design **with all conditions**, including priority for output gradients under the 2 MiB cap and the three-way parity test. See `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:3133–3140,3147–3151`. The later practice decision is there too, at `:7525–7528`. It enables initial and subsequent practice recording, preserves telemetry for Chapter 14 and the console, and leaves the production default alone. I found no withdrawal of the two earlier conditions. One public switch is sufficient. Removing either condition **CHANGES A RULING**.

- I repeated the request's eleven grep searches over its listed set, excluding the request itself. File counts matched in order (2, 11, 4, 1, 5, 2, 7, 12, 0, 0, 0). I also searched owner rulings, console research, exchange, rulings, proposals, chapter audits, TODO and the supplied reports for B128, parity, thinning, history validation, practice import, missing copies and stale diagnostics.
- **ALREADY RECORDED** — `OWNER_RULING_open_questions_20261209.txt:18–19`, `docs/TODO_CONSOLIDATED.md:466,483`, `docs/exchange/from_beta/X-DESIGN-1219_R1_BETA_REVIEW.md:46–58`, `docs/research/console/O2_OBSERVATION_CONTRACT_v1.md:96–103,109–110`, `CLAUDE.md:68–83`. The practice importer omission, best-epoch validation limit and stale live copies are known (`l219a/READY_l219a.md:83–85`, `l214a/READY_l214a.md:108–113`, `pkg/READY_s876a.md:64–69`).
- **NEW** — measured effects on both practice records, the number of output observations needlessly lost, an earlier report graded fresh, and the contradictory histories and missing reasons below. No broad history, other workspaces, private run file, remote hosts, live state or unrelated drafts searched.

## Review basis

Main and review clone HEAD `c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1`. I reviewed `pkg/package_s882a.diff` (SHA-256 `7a97b379cfa3245905f2c2d07498fc30b06168e886daf1641214b80b398d7de5`) on the supplied item 26, join and item 27 stack. All 19 resulting files and 13 records matched the request's SHA-256 values. Code anchors below refer to that clone. Short record paths start at `docs/drafts/b128c_beta_r1_20261226/`.

Main `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-B128C-CURVES_R1_ALPHA_REVIEW_REQUEST_full_training_curves.md
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Design and O2 | OBJECTION | LIVE — Both normal practice imports lose the full history even when the source report contains it. |
| Q2 · Switch routing | NO OBJECTION | — |
| Q3 · Copy failures | OBJECTION | LIVE — After promotion an old pointer and old report can still be graded fresh together. |
| Q4 · Model and selection parity | NEEDS EVIDENCE | — |
| Q5 · Completeness | SUGGESTION | — |
| Q6 · Recipe and remaining proof | NO OBJECTION | — |

**My position is to hold for Q1 and Q3.** Keep the practice switch and the ability to continue after a report copy fails. Carry history through the practice importer, honor the output-gradient priority under pressure, and keep stale diagnostics out of current reads. The owner decides.

## Q1 · The recorder and the two console paths

**Row 15.** The historical extractor passed the 500-epoch round trip and checks the completed record's byte count (`tests/test_console_o2_ingest.py:774–791`, `observation_console/ingest/extract_step5.py:1215–1228`). The practice importer calls only `measurements`, which reads the last-ten sample. Its first and retrain records share that path. It keeps the first imported bytes when a later import differs (`observation_console/ingest/import_practice.py:164–174,199–200,248–255,380–387,393–399,428–435`, `observation_console/ingest/extract_step5.py:600–638`).

I added the same valid 20-round NN block to the synthetic first training and retrain in `tests/test_console_o2_practice.py:33–49,66–72,90–116`. The historical helper returned `recorded`. In both `first.json` and `retrain-a1.json` the report was recorded, validation loss had 10 points, and there was no `training_history`. The original reports still held all 20. This happens before the page reads anything. Reuse `extract_step5.training_history` after report identity checks. Check the size of the combined practice record and disclose an omitted history locally so one large family cannot abort the import (`import_practice.py:141–150,538–542`). Test both records before their first import. No page work is needed.

**Priority under pressure.** Histograms thin first, then all layer figures share one index (`training_diagnostics.py:495–514,518–537`). With `tests/test_training_curves.py:194–208` at 1,000 rounds and four layers, the package kept 502 values apiece for output and weight L2. With minimum histograms, all figures took 2,222,212 bytes. Omitting just the six parameter-gradient arrays per layer in a scratch size calculation left **all 1,000** output observations in 1,671,883 bytes against 1,933,312 available. This calculation measures space only. The validator currently requires weight-gradient fields (`observation_console/o2_validate.py:442–450,1396–1402`). Give those optional series a disclosed omission or coarser sampling before thinning output gradients, and teach the reader that representation. This is an explicit design condition. I saw no thinning in the ordinary 200-epoch, five-Linear fixture (909,386 bytes, both strides 1). The search chooses up to four hidden layers and 200 epochs (`meta_prediction_optimizer_anti_overfit.py:3840–3854`).

**Rows 1–14.** No other change requested for the normal final fit. Throughout this review TD is `training_diagnostics.py`, TW is `train_single_trial.py` and MP is `meta_prediction_optimizer_anti_overfit.py`.

| Rows | Verified scope |
|---|---|
| 1 | Compare children receive the options. Search folds omit diagnostics. Final NN and inline trees receive them (MP:961–969,2948–2961,3243–3264,3973–3983,4340–4347, TW:1165–1182). |
| 2–4 | Detached Linear output statistics are averaged equally by batch. The maximum is labelled mean of batch maxima. Weight and bias have separate definitions. The cancellation example passed with output L2 0.5, legacy last norm 0 and both parameter norms 0 (TD:309–317,365–388,451–454,1227–1238, `tests/test_training_curves.py:102–115`). |
| 5–8 | Both paths read gradients between backward and step. Parameter sums transfer once per epoch. Batch sizes include the tail. Reduction, nulls and gap counts are explicit (TW:738–779, TD:422–454,462–479,2104–2107, `tests/test_training_curves.py:154–175`). |
| 9–11 | Training activations are separate. The validation-only `dead_unit_pct` is accurately labelled. CD-03 is excluded. The new code adds no backward pass or replacement gradient. Normal cleanup removes hooks. The device sum lasts one epoch and module references remain, so “no tensor kept” should mean no per-batch tensor history (TD:318–322,348–354,386–388,1076–1086,1096–1112,1178–1194,1199–1225, TW:875–879). |
| 12–14 | Norms and 32-bin counts use end-of-epoch parameters. Best and terminal labels follow the trainer's strict improvement rule and indexing. The legacy sample and diagnosis are computed separately (TD:390–409,417–421,504–514,763–775,1279–1299, TW:784–797). Parity limits follow in Q4. |

## Q2 · Where the switch is set

The shipped manifest enables full diagnostics with curves false. Registration agrees (`agent_manifests/reinforcement.json:187–195,209–210`, `agents/registry/parameter_registry.py:449–458`, `agents/watcher_applied_types.py:131–135`). In `agents/watcher_loop.py:1576–1604,2491–2492,2517–2528,2581–2588,2614–2621`, practice requires the marker and bound request, excludes gate settings, and uses either the approval path or the explicit Step 5 override. The approver resolves the evidence paths and checks practice provenance (`agents/watcher_trigger_approval.py:92–107,127–131,707–714`).

In `agents/watcher_dispatch.py:483–484,502–505,531–549,587–602,618–636,715–735,949–954`, the checked path decides before changing directories. The other bound path passes the same predicate. With the current swap block, disabling request histories refuses a checked retrain. I found no normal practice route through the old pipeline fallback, unparameterized dispatch or gate (`:414–449,760–761,793–795`, `agents/watcher_loop.py:1576–1580,2724`). The two practice tests passed, including the Step 5 sequence on/on/on/off and the person's approval (`tests/test_practice_loop_item54.py:818–828,1740–1775`).

The predicate compares directories. A fabricated direct request can disagree with its separately bound data (`agents/watcher_loop.py:412–420`, `agents/watcher_dispatch.py:393–408,502–505`, `read/READ_s874a.md:28,35–39`). The last test changes the evidence pointer only. It proves routing on synthetic inputs. Initial training still depends on the external `l219a/practice2_first_training.diff:6–9`. Its installation is **UNAVAILABLE**.

## Q3 · Keep promotion independent and prevent stale reads

The temporary copy and replace protect each file. The promotion record and decision expose missing paths. The tests passed for refused and accepted retrains, including the earlier whole NN report left in place (`agents/retrain_check.py:178–187,237–256,387–392,610–618,653–656`, `tests/test_retrain_histories.py:1390–1452`). Retrying the report indefinitely would reintroduce the stoppage described in `read/READ_s874a.md:19,47–51`.

**The decision alone is insufficient.** I simulated ENOSPC on both replacements with an A pointer and A report. The freshness helper returned `fresh` without an expected ID and `stale` with B expected. On the matching A pair the fixed reader returned `compare_pointer_winner_report`, `fresh`, `critical` with archiving and action side effects stubbed. Replacing only the pointer with B let the prompt helper pair B with A's critical summary. The command-line check supplies no expected ID. WATCHER does supply one when available (`training_health_check.py:799–803,827–836,856–865,968–984,2001–2003`, `agents/watcher_agent.py:4828–4833`, `diagnostics_llm_analyzer.py:183–211,313–323`). I found no evidence of a different Step 6 model from this failure.

Make failed current names unavailable to readers, for example by moving surviving stale aliases aside within the same directory and preserving the historical originals. Alternatively have readers check the existing promotion evidence against the live sidecar. A warning file nobody reads would leave this result unchanged. Include the all-old and mixed cases. Correct the unconditional live-folder claim in `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:3985–3989`.

Both catches cover all `OSError` cases, including permissions, I/O and aggregated copy errors. The kept copy also ignores cleanup errors. An absent source directory skips both handlers. A failure hashing files or appending PROMOTED can still leave the promotion unfinished (`agents/retrain_check.py:120–121,237–256,612–618`). Keep the cause and exact affected paths where known. A mismatching hash proves a mismatch, not the age of the file. The 400-character prefix can lose the cause. The revised long-path tests correctly inspect the full exception separately (`tests/test_retrain_histories.py:1399–1409,1431–1450`).

## Q4 · What was equal

I ran a temporary CPU comparison with two Linear layers, dropout, Adam, mean MSE and a fixed seed. Full batch 6 and mini-batches 4+2 each stopped at round 2 and restored round 0. Off, output only (skip the parameter reader in the harness), and both matched exactly on batch and validation losses, serialized per-epoch model and optimizer states, RNG, restored parameters and predictions. Hooks were removed. This exercises the actual recorder in a small independent loop. The five submitted fit cases compare off and both only (`tests/test_training_curves.py:464–493`). The earlier 13 comparisons and six faults are Alpha's evidence on earlier bytes (`att/ATTACK_l211a.md:39–45`, `l214a/READY_l214a.md:102–104`).

I see no direct numerical change. With curves off, the two callbacks still execute when diagnostics exist and immediately skip the reduction. The save helper returns and the second tree read is skipped (TW:744–746,758–760, TD:866–869,1249–1255,2133–2139). The copy policy in Q3 acts even with curves off. A bound sidecar can change because it records the report hash (TD:232–235,286–291, MP:4584–4589).

The 600-second timeout includes reporting. A timeout propagates and can remove a potential winner from the successful candidates. Selection uses scores and successful-child fallbacks (MP:3997–4005,4138–4142,1093–1107,1187–1210). I measured no timeout or changed selection. Actual trainer parity on the final bytes, GPU headroom and end-to-end selection remain **UNAVAILABLE**. Use a test-only bypass for the output-only comparison. No additional operator switch is needed.

## Q5 · What “complete” means

A failed epoch is sufficiently disclosed by the round list, `every_round=false` and fault count. The half-epoch test retains [0, 2] and no stray batch entry (`tests/test_training_curves.py:240–263`). I also round-tripped a 20-of-21 fixture with the fault intact. The 5,000-row cap can exclude even the terminal or best observations. Their state labels do not guarantee samples. `every_round` describes the loss axis only (TD:418–427,489–514). On disk refusal the block and setting both disappear. The log is the only distinction from off (TD:878–891).

Two targeted corrections would improve the reader.

1. A synthetic 20-round history ending at index 100 passed the complete extractor and `record_problems` as recorded with `every_round=true`. The helper also accepted terminal round 1, stride 3 with every round present, and a missing layer round with stride 1. These were deliberate alterations. I did not see the recorder emit them. Validate bounds, dense coverage when claimed, terminal index and consistency of the sampled lists with the declared strides and retained exceptions (`observation_console/o2_validate.py:1333–1344,1360–1386`). Keep legitimate fault gaps and the tree sampling rule (TD:1955–1963).
2. With a temporarily lowered 60,000-byte limit, an 81,186-byte record correctly marked the history invalid, then said only ten rows had been written and this code could not capture activations. Those reasons are false for that source. Use the actual rejection reason for the affected missing entries. A recorded partial block also clears all four missing names, so consumers must inspect the axes and gaps (`observation_console/ingest/extract_step5.py:798–815,1215–1227`, `observation_console/o2_validate.py:448–450,1483–1484`).

## Q6 · Transition and remaining evidence

The program fingerprint changes once **per live installation**. Refusals can repeat. Each new checked request against old bytes can fail until a matching model is installed. The same refused request does not automatically retry. Setup can fail before the first practice draw. Verify the new first model uses the same program bytes, Step 2 pin and applicable settings. An arbitrary Step 5 invocation gives no such guarantee (`agents/retrain_swap.py:37–49,63–80,85–100`, `agents/retrain_check.py:433–454,559–567,586`, `agents/watcher_dispatch.py:550–557`, `scripts/practice/run_practice_loop.py:181–209`, `tests/test_retrain_histories.py:1470–1516`).

With synthetic pin values I obtained the same nonempty recipe for absent, false and true. Keep the observational switch and TD outside this recipe on the evidence above. Revisit if diagnostics begin affecting the update or selection rule. The recipe alone cannot prove hook parity.

- **Before landing** I recommend resolving Q1 and Q3, completing the owner-directed three-way check on the corrected trainer and running the five fit cases and already owed Chapter 14 and binding regressions in the authorized proof session. Target the structural contradictions in Q5. There is no reason to classify every plausible numeric or free-text mutation among the 230 individually.
- **Before first use** verify the external first-training command, fresh workspace, matching recipe and practice importer. During the first authorized run measure synchronized time, peak memory, report and cache sizes, and check one initial and one kept retrain history against their source hashes. No separate real-data run or new GPU prerequisite follows from this review.

## Checks run and limits

Activated `~/venvs/torch`, removed both halt environment overrides, hid CUDA and ran one named file at a time in a temporary copy including Git metadata. **356 passed** across the following selections.

| Pytest file under `tests/` | Selection | Passed |
|---|---|---:|
| `test_training_curves.py` | `not fit` | 20 |
| `test_console_o2_ingest.py` | all | 74 |
| `test_retrain_histories.py` | `not real_vote` | 239 |
| `test_retrain_swap.py` | `recipe` | 4 |
| `test_practice_loop_item54.py` | `training_history_is_on or approved_retrain_receives_pinned_histories` | 2 |
| `test_console_o2_practice.py` | all | 17 |

Read the requested test deltas first. The fixed seed is in the excluded vote fixture (`tests/test_retrain_histories.py:2293–2297`). The nonpractice control checks for an absent override (`tests/test_watcher_loop_lane_a.py:2025–2031`). Those two cases were read only. The synthetic probes above were separate. No real Step 5, pipeline, worker, vote, live data, live ledger, card or remote host was used. No hit-rate inference.

<details>
<summary>Review clone git status --porcelain at read, unchanged at recheck</summary>

```text
 M agent_manifests/reinforcement.json
 M agents/registry/parameter_registry.py
 M agents/watcher_applied_types.py
 M agents/watcher_dispatch.py
 M agents/watcher_loop.py
 M agents/watcher_trigger_approval.py
 M chapter_13_triggers.py
 M docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md
 M meta_prediction_optimizer_anti_overfit.py
 M observation_console/ingest/extract_step5.py
 M observation_console/o2_validate.py
 M scripts/practice/run_practice_loop.py
 M tests/test_b140_loop_staged_name.py
 M tests/test_b35_step2_pin_default.py
 M tests/test_console_o2_ingest.py
 M tests/test_loop_entry_replay.py
 M tests/test_practice_loop_item54.py
 M tests/test_practice_streams.py
 M tests/test_retrain_histories.py
 M tests/test_watcher_loop_lane_a.py
 M tests/test_watcher_safety_repairs.py
 M tests/test_watcher_trigger_approval.py
 M tests/test_why_report_flags.py
 M train_single_trial.py
 M training_diagnostics.py
 M watcher_policies.json
?? agents/retrain_check.py
?? agents/retrain_swap.py
?? docs/drafts/b128c_beta_r1_20261226/
?? tests/test_retrain_swap.py
?? tests/test_training_curves.py
```

</details>
