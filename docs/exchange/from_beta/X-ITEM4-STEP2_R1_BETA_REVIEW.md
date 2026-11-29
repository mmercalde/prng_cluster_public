# X-ITEM4-STEP2 R1 · Team Beta pre-commit review

## Prior record

- Searched with `rg -n -i` for `step2_apply|step2-apply|scorer-config-json|optimal_scorer_config\.pin|scorer settings|metadata\.step2|pin_digest`, then for stale chunks, ramdisk copies, failed transfers and Step 5 study reuse across `docs/` and the local owner and lead records. This included the catalog, Beta rulings and requests, proposals, chapter docs and audits, TODO, backlog, leads and the exchange. Read the linked plan, all four READY reports, the attack report, and the fresh-copy proof script and logs.
- **ALREADY RECORDED** · The scope and order rulings, the unchanged label recipe, the Step 2 audit repairs, Step 3 shared input paths, Step 5 study reuse, Attack B1 and N1–N8, the staged switch registration, and W2. See Finding 1 and the Q2–Q4 status notes.
- **NEW** · A stale Step 3 worker chunk can acquire the current config stamp and pass Step 5 even when the old and current config values differ. The reach suite's dry-run shell calls can also write the shared Step 3 ramdisk.
- **CHANGES A RULING** · None. The rigs, Proxmox, ser8 archives, private branches and live ramdisk contents were outside this review.

2026-11-29 · Main read at `435a46be6ba7f186185849a81a5e3d60eafe5b8f`. Candidate code anchors below refer to `~/tfm_worktrees/_land_item4_v1`. All 13 hashes supplied in R1 matched the landing set and proof A.

`git status --porcelain` at read time

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/from_beta/X-LANDING-STALL_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-LANDING-STALL_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-GRADING-LINK_R1_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-ITEM4-STEP2_R1_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-LANDING-STALL_R1_ALPHA_REVIEW_REQUEST_help.md
?? docs/exchange/to_beta/X-LANDING-STALL_R2_ALPHA_REVIEW_REQUEST_help.md
?? docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1. Switch-off parity for unstamped rows | NO OBJECTION | — |
| Q2. Refusal of stale or foreign inputs in on mode | OBJECTION | LIVE — A failed chunk refresh can leave yesterday's rows at the path a current Step 3 job reads and stamps. |
| Q3. Label parity across modes | NO OBJECTION | — |
| Q4. Commit after green proof | OBJECTION | LIVE — The submitted counted-run path can record the current pin against a model fit on the wrong survivor population. |

## Findings

1. **Governing records omitted from the request's list · ALREADY RECORDED.** O2 keeps the Step 2 objective and parks `max_offset`. The Step 2 lead answers preserve the label recipe. The registration ruling preserves the owner's hand-landing order, and W2 assigns Step 6's scored-row input to item 6. The linked plan cites these records. The earlier counted-grade review directly records the existing shared-history and reused-study risks. The Chapter 3 audit records F1/F2, F5, F10, F11 and F14, which establish the baseline for the Step 2 changes in this bundle. `logs/skipsw_session/OWNER_RULING_step2_O2_20261122.txt:1–2`, `logs/e2e_session/LEAD_ANSWERS_STEP2_STAGE2_20261124.txt:6–7`, `logs/e2e_session/OWNER_RULING_switch_registration_order_20261125.txt:4–6`, `logs/e2e_session/OWNER_RULING_W2_step6_survivor_source_20261127.txt:3–6`, `docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:45–59`, `docs/CHAPTER_3_ALIGNMENT_AUDIT.md:36–85,131–151,257–294,329–340`.

2. **The reach suite's shell cases can write the shared ramdisk · NEW proof issue.** The suite uses scratch directories and localhost fixtures, then calls the real Step 3 shell with `--dry-run`. The shell calls preload before parsing that flag. Preload checks for files in the host-wide `/dev/shm/prng/step3` and can stage the synthetic fixtures there. The suite's worktree status check cannot detect that write. The R6 map already records the shared path. Redirect preload to a test-owned directory or stub it in the shell cases, and rerun those cases. This is a source finding. The current contents of the shared directory and any write by Alpha's proof are **UNAVAILABLE**. `tests/test_item4_step2_reach.py:330–341,365–370,807–811,825–831,1110–1115`, `run_step3_full_scoring.sh:37–47,124–126,211–215`, base `ramdisk_preload.sh:20–23,104–129` and `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:169–183`.

## Answers

**Q1. Yes, for valid legacy rows.** The generator adds no delivery arg, the worker uses a single default scorer and writes no Step 2 stamp, and Step 5's new scan passes unstamped rows before the original fit path. I compared 40 CPU fixture rows to base with volatile timestamps removed in both batch and forced sequential fallback. Alpha's G1 also matched job and chunk bytes, normalized Step 5 logs, sidecar context and feature schema. Exact Step 5 model-byte parity is **UNAVAILABLE**. FIX1's refusal of stamped input under off addresses recorded B1. `generate_step3_scoring_jobs.py:263–266,366–379`, `full_scoring_worker.py:359–370,717–721`, `utils/step2_config.py:410–448`, `meta_prediction_optimizer_anti_overfit.py:3280–3295,3451–3459,3570–3573`, landing `docs/drafts/item4_v1/fix1_logs/reach_full.txt:3–8,14,43–46`.

**Q2. The coordinator checks the file it sees. The worker can still score an older chunk.** The generator refuses missing or mismatched config/pin bytes and a mismatched supplied NPZ before writing jobs. The jobs then use reusable filenames. Step 3 continues when chunk `scp` fails. A reachable worker with the prior file at that path can score it using the new JSON argument, then stamp the result with today's config SHA. Aggregation accepts the returned seeds and Step 5 checks the stamp against today's config before recording the pin's NPZ SHA. The old shared paths were already recorded. The new failure is that this path now produces a positive provenance record for the wrong survivor input. `generate_step3_scoring_jobs.py:230–266,366–379`, `run_step3_full_scoring.sh:226–249,382–409,474–507`, `full_scoring_worker.py:634–640,698–721`, `utils/step2_config.py:278–292,304–339,367–395`, `meta_prediction_optimizer_anti_overfit.py:3298–3313`, base `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:151–159`.

I generated chunks from two different 40-row NPZ fixtures. The direct wrong-NPZ control refused. Both jobs addressed the same chunk filename. When I supplied the retained first chunk to the scoring function and stamped the rows as the worker does, the Step 5 guard accepted all 40 and the record named the second NPZ. It still accepted the stale chunk with different current settings. The transfer failure is inferred from the shell, with fleet execution **UNAVAILABLE**. Separately, recorded N1 allows a different valid pin with identical config bytes to be credited for the rows. I reproduced that acceptance too. Recorded N2 remains a traceback on malformed input. The producer's remote NPZ check remains deferred under C3. `utils/step2_config.py:272–292,367–395,451–461`, `meta_prediction_optimizer_anti_overfit.py:3298–3313`, `run_scorer_meta_optimizer.sh:101–111,247–262,328–336`, landing `docs/drafts/item4_v1/READY_ITEM4_FIX1_20261128.md:172–183`.

**Q3. Yes, for the same chunk and histories.** Both scoring paths compute `holdout_quality` and `holdout_features` with the default-config scorer and the same per-row skip lookup. `holdout_hits` still comes from the shared PRNG call at the training-history offset. All three fields matched exactly on the 40 fixture rows in each path. Which histories the stock launcher actually stages is the separate, recorded R6 issue. `full_scoring_worker.py:359–368,385–395,432–449,484–507`, base `docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:45–55`.

**Q4. Close the worker-input gap before landing this as the counted-run path.** For the on arm, bind the job to its generated chunk bytes and verify those bytes at the reader. A failed transfer needs to stop dispatch for that copy or route the job to a verified one. Bind the aggregate and Step 5 record to the expected pin digest as well, so equal config bytes cannot substitute for the producer identity. An acceptance fixture should leave generation A's chunk behind during generation B's staging, require refusal before a scored artifact or fit is accepted, then pass with B's bytes. Check the recorded history staging risk on the same path. The signature allowance only makes the historical harness accept the added parameters. Its existing call sites still exercise the off route. Registration and fleet deployment remain separate, as recorded in READY. `run_step3_full_scoring.sh:226–249`, `generate_step3_scoring_jobs.py:230–266`, `utils/step2_config.py:367–395`, `scripts/diagnostics/e2e_step3_harness.py:198–219,526–531,682–687`, landing `docs/drafts/item4_v1/READY_ITEM4_CODE_20261128.md:153–163`.

Using another generation's survivors or another label window can change the learned ranking and make an apparent on/off hit-rate difference attributable to the inputs. The measurement is a paired walk-forward on the same untouched draws, using the declared generation and histories per arm, with membership hits compared at actual distinct `k` against `k/1000`. `CLAUDE.md:43–66`, `docs/exchange/from_beta/X-STEP2-WIRING_R1_BETA_REVIEW.md:104–107`.

**Evidence.** I ran syntax checks, C1 (18/18 cases, 14/14 mutants), C2 (10/10 gates, 10/10 mutants), and the CPU component probe in temporary directories with the torch environment. I read Alpha's FIX1 evidence (74/74 gates, 25/25 mutants). Proof A and B manifests identify the requested base and A's overlay. At the final log check both chains had started their first suite. A completed fresh-copy proof and GPU or fleet results are **UNAVAILABLE**. `~/tfm_worktrees/_proof/i4_proof_run.sh:6–19,55–62`, `~/tfm_worktrees/_proof/i4_A_logs/MANIFEST.txt:1–3,70`, `~/tfm_worktrees/_proof/i4_B_logs/MANIFEST.txt:1–2`, `~/tfm_worktrees/_proof/i4_A_logs/CHAIN.txt:1`, `~/tfm_worktrees/_proof/i4_B_logs/CHAIN.txt:1`, landing `docs/drafts/item4_v1/fix1_logs/reach_full.txt:100–126`.
