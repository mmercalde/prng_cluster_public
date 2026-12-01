## Prior record

- Searched `docs/TB_RULING_*`, `docs/PROPOSAL_*`, the chapter audits, the consolidated to-do, session changelogs and the exchange for `vmap`, `nn_gpu_worker`, `persistent_workers`, S96B, Phase 3A, scaling and fold diagnostics. Used `git log -G`, `git blame` and `git show` to trace the two manifest flags. Read Alpha’s note, the owner’s direction and Item 3 ruling, the learning loop and the Item 3 landing set. Checked four Item 3 source hashes against the local fresh proof copy A.
- **ALREADY RECORDED** — Selfplay vmap is deferred until NN is stable. Step 5 workers were introduced as opt-in. Chapter 6 audit B2 records the compare-mode flag drop. Chapter 14 audit S7 records final-model-only Step 5 diagnostics. S98 records fold batching and its BatchNorm trade-off. The owner’s selfplay amendment governs promotion. See Finding 1. `docs/TODO_CONSOLIDATED.md:117–119,169`, `docs/SESSION_CHANGELOG_20260219_S97.md:25–53`, `docs/CHAPTER_6_AUDIT.md:179–190`, `docs/CHAPTER_14_AUDIT.md:278–281`, `docs/SESSION_CHANGELOG_20260219_S98.md:51–79`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`.
- **NEW** — The Item 3 landing set allocates fold IDs from a completion list. That needs to change if dispatch overlaps, even though the fold directories are allocated exclusively. See Finding 2.
- **CHANGES A RULING** — None identified in the plan. The search covered local source, history and records. It did not cover other repositories, remote machines, chat archives or live state.

# X-NN-CARD-PACK R1 · Beta plan review before research

Date 2026-11-27. Base read `33f21ea0d31618b098d045859c3844ce2accca1a`. The prefix `item3/` in source anchors denotes `/home/michael/tfm_worktrees/_land_item3/`, the uncommitted landing set. Its trainer, fold worker, shared trainer and orchestrator matched `_proof/i3_A_33f21ea` by SHA-256 when read. Other source anchors are on the base.

`git status --porcelain` at first read:

```text
 M docs/exchange/LEDGER.md
?? docs/drafts/nn_card_packing_v1/
?? docs/drafts/selfplay_nn_v2/
?? docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md
```

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 | NO OBJECTION | — |
| Q2 | SUGGESTION | — |
| Q3 | NEEDS EVIDENCE | — |
| Q4 | NO OBJECTION | — |
| Q5 | SUGGESTION | — |

## Q1 · Order

Land and pin Item 3 as the serial baseline, then research selfplay on that code. Study the existing fold subprocess first because it already calls the shared trainer and produces the evidence that NN-VERIFY consumes. Keep any Step 5 proposal in a separate review, including any change to compare-mode argument forwarding. The owner’s direction calls for research against the current implementation, and the to-do already sequences selfplay batching after NN stability. `logs/e2e_session/OWNER_DIRECTION_nn_card_packing_20261127.txt:2–6`, `logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt:6–8`, `docs/TODO_CONSOLIDATED.md:117–119,169`, `item3/selfplay_fold_worker.py:155–190,204–244`, `item3/inner_episode_trainer.py:1104–1122`.

## Q2 · The two shapes

**(a) Several fold children on one card.** Keep the Item 3 child call, effective options and seed for each fold. Pass the split’s ID into the launcher and collect by that ID before ordered aggregation (Finding 2). Test out-of-order completion, one failed or timed-out child and cancellation with siblings in flight. Check that children are reaped, the failed arm is incomplete, fold evidence stays attributable and a retry cannot collect stale output. Measure host and device pressure from simultaneous interpreter start-up, caches and tensor loading. The note’s approximately 0.5 GB estimate is unmeasured. `item3/selfplay_fold_worker.py:153–190`, `item3/inner_episode_trainer.py:979–1003,1007–1064,1126–1142,1168–1195,1217–1245`, `docs/drafts/nn_card_packing_v1/NOTE_NN_CARD_PACKING_20261127.md:29–36`.

**(b) Several networks in one NN-only child.** Preserve independent initialization and dropout for each fold. Verify that reordering a batch or stopping a neighbor leaves a fold’s assigned random stream and result within the stated parity contract. Check per-network optimizer state, configured epoch cap, patience and restoration of the best state, including BatchNorm buffers used during evaluation. Test unequal split lengths and verify complete train and validation membership. Keep the per-fold input hashes, scaler arrays, target normalization, predictions and failure records available to the parent’s NN-VERIFY. Run a constant-feature, a small positive-scale and a constant-target fixture through the same verifier. Item 3’s current fold diagnostics are its own verification evidence. Its NN worker deliberately leaves Chapter 14 and W3 disabled. `item3/selfplay_fold_worker.py:155–190,204–244`, `item3/inner_episode_trainer.py:913–964,1104–1122`, `train_single_trial.py:548–553,716–740`, `models/wrappers/neural_net_wrapper.py:63–69`.

Both shapes are worth researching. The existing S98 implementation is unsuitable as a drop-in parity path. It uses per-model optimizer and patience state and requests different dropout masks. It also evaluates with BatchNorm batch statistics, truncates unequal splits, buckets epoch caps and reports metrics from the final parameter state. Those change the training or evaluation contract before any floating-point tolerance is applied. Keep the same fold inputs and trainer semantics in the proposed packed path. `nn_gpu_worker.py:378–389,461–489,678–706,738–775,781–848,854–900`, `train_single_trial.py:716–740`.

## Q3 · Step 5 history and present compatibility

**History verified.** S97 added `persistent_workers: false` as the manifest default in `4e340de`. S98’s `ad3cfe7` rewrote the same line with a trailing comma, which explains the blame result. S99 enabled the vmap flag by default while leaving the worker flag opt-in. The local manifest history contains no later on-to-off change. Today a direct single-family NN search needs persistent workers running and the vmap flag enabled to dispatch a batch. The default WATCHER compare path has the additional argument handoff already recorded in B2. `docs/SESSION_CHANGELOG_20260219_S97.md:25–53`, `docs/SESSION_CHANGELOG_20260220_S99.md:20–41`, `agent_manifests/reinforcement.json:106–114,144–155,173–183`, `meta_prediction_optimizer_anti_overfit.py:1900–1913,2155–2167,3349–3358,3490–3494`, `docs/CHAPTER_6_AUDIT.md:179–190`.

**A mismatch is visible in source.** Both persistent-worker fold paths train on raw `y`. The shared trainer standardizes `y` from the training fold and converts predictions back to the original scale. On `33f21ea`, the paths share an exact-zero-only feature scale guard. The Item 3 candidate retains that shared-trainer default and explicitly requests `value_constant` for its selfplay folds. S98 returns scaler shape rather than the scaler and transformed-input evidence Item 3 checks. Switching off vmap while leaving the persistent worker enabled still routes search folds through that worker’s own serial trainer. `nn_gpu_worker.py:232–255,340–369,659–674,729–735,873–900`, `train_single_trial.py:528–553,731–745`, `item3/train_single_trial.py:543–584,591–595`, `item3/selfplay_fold_worker.py:174–188,226–244`, `meta_prediction_optimizer_anti_overfit.py:2017–2032,2057–2072,2215–2228`.

**W3 and Chapter 14 belong to the separate final fit today.** Step 5 search folds supply the CV score that selects final-fit hyperparameters. The final subprocess calls `train_single_trial.py` and can stage a matched checkpoint and diagnostic report under W3. Chapter 14 audit S7 records the decision to generate training diagnostics only for that final fit. If Step 5 becomes a proposal, demonstrate the effective path in the NN compare child, compare packed CV scores and selected settings against the shared-trainer serial baseline, and verify the final checkpoint/report binding through the normal path. The size and downstream effect of the observed search-path differences are **UNAVAILABLE**. `docs/CHAPTER_14_AUDIT.md:278–281`, `meta_prediction_optimizer_anti_overfit.py:1929–1946,2009–2010,2196–2203,2235–2239,2686–2721,308–324`, `train_single_trial.py:651–669,775–825`.

## Q4 · CUDA isolation and masks

Both shapes can satisfy the parent-CUDA rule by starting CUDA only in a fresh child. Shape (a) gives each fold its own process and preserves the existing ownership and teardown boundary. Shape (b) must remain an NN-only child with one device assignment made before CUDA initialization. It shares a process lifetime and failure domain across folds, so the design needs to address the documented per-model teardown rule and F6’s per-fold CUDA cache. Surface any proposed relaxation explicitly. `docs/DESIGN_INVARIANT_GPU_ISOLATION.md:7–15,38–44`, `docs/PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md:143–149,257–261`, `item3/inner_episode_trainer.py:1012–1016,1044–1048`.

Carry the original caller mask through to the worker and select only within it. Exercise unset, empty, nonzero and UUID masks, the first-invalid-entry cut-off, and a named card that cannot open. Keep Item 3’s distinction between a recorded CPU fallback when no card is allowed or available under an unset mask and an incomplete NN arm when a named card cannot open. The legacy S96B launcher replaces `CUDA_VISIBLE_DEVICES` with its own numeric ID and its worker falls back to CPU when CUDA is unavailable. Reuse of those routines as-is would break F3/F5. `item3/inner_episode_trainer.py:754–792,1033–1038,1159–1192`, `item3/selfplay_fold_worker.py:66–88,114–150`, `meta_prediction_optimizer_anti_overfit.py:2270–2279`, `nn_gpu_worker.py:189–197`.

## Q5 · Acceptance for the VM101 measurement

- Use the same fixed list of folds, rows, feature order, seeds and effective settings at every concurrency. Item 3 defaults to three folds, so include a representative three-fold episode. Four and eight simultaneous jobs can be stress cases using a fixed larger workload with its own one-at-a-time control. Increasing `k_folds` between arms changes the training and validation sets. Report requested and observed concurrency and verified folds per wall-clock second, including process startup, verification and cleanup. Repeat runs enough to show timing spread. Record total peak card memory, utilization, host pressure and any fallback, retry or OOM. `item3/inner_episode_trainer.py:158–165,1007–1064,1104–1131,1217–1245`, `item3/selfplay_orchestrator.py:191–199`, `docs/TODO_CONSOLIDATED.md:169`.
- Repeat the serial GPU control first to establish whether exact comparison is reproducible. Shape (a) should match the serial fold by ID on deterministic outputs, including scaler and transformed-input hashes, predictions, best epoch and proxy metrics. Compare the episode’s aggregate and selected model as well. For shape (b), fix numerical tolerances before the comparison and apply them per fold. IDs, row membership, device policy and verifier decisions must agree exactly. Exercise short and long stopping behavior and prove the packed path was used. A fallback, failed verification or changed selection is material evidence for acceptance. `item3/selfplay_fold_worker.py:153–190,204–244`, `item3/inner_episode_trainer.py:913–964,1104–1122,1168–1195,1217–1245`, `nn_gpu_worker.py:1033–1058`.
- Treat these as throughput and training-equivalence checks. Any candidate settings to be promoted still go through walk-forward against the current settings on the same back draws withheld from selfplay. Report pool hits against the matched control and `k/1000`. A short fold benchmark gives no estimate of hit rate. `CLAUDE.md:43–66`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15–26`.

## Findings

1. **Prior record omits governing sources.** Add the selfplay authority amendment and the owner’s Item 3 scope ruling for the promotion gate, plus Chapter 14 audit S7 and its S94 decision for Step 5 diagnostics. Add Chapter 6 audit B2 as recorded status. I checked the current compare handoff. It still omits `persistent_workers`, `enable_vmap` and `k_folds` from the arguments sent to the NN child. This also makes the plan’s “likely off” stronger for that entry point. `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`, `logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt:6–8`, `docs/CHAPTER_14_AUDIT.md:278–281`, `docs/SESSION_CHANGELOG_20260216_S94.md:59`, `docs/CHAPTER_6_AUDIT.md:179–190`, `meta_prediction_optimizer_anti_overfit.py:259–316,3393–3421`.
2. **The Item 3 launcher assigns IDs from serial completion state.** The split loop owns `fold_idx` but does not pass it to `train_single_fold`. The subprocess helper derives the ID from `len(_SUBPROCESS_FOLD_RECORDS)` and appends only after collecting the result. Overlapping dispatch can therefore assign two folds the same ID even though exclusive directory creation gives them distinct paths. This is an inference for the proposed scheduler. Allocate IDs from the split before dispatch, keep collection scoped to the episode and test reversed completion with an injected failure. `item3/inner_episode_trainer.py:721–733,984–994,1126–1131,1217–1245`.

## Evidence limits

Ran read-only history, status, source searches and SHA-256 checks. Read the proposal and relevant Item 3 files. Training tests, GPU utilization and memory, GPU parity, failure recovery under overlap and hit rate are **UNAVAILABLE** in this plan review.
