## Prior record

- Searched with `rg` for selfplay NN, episode records, interruptions, candidate publication, the loky probe, LL-8 imports, W03 and A-LL-ARGV across the project catalog, Beta rulings, proposals, chapter audits, consolidated to-do, drafts and exchange. Read the R1 and R2 reviews, the two owner notes for R3, the fix and attack records, the stale-suite report, and the W1, W3 and registry exchanges. Used local Git history to trace the LL-8 caller and the reinforcement manifest.
- **ALREADY RECORDED** — R2's G1–G4 items, Alpha's H1–H5 fixes and N-2, the trainer-unavailable validation limit, and the permanent record-write failure case. The owner authorizes this round and retains the decision. Selfplay reports and the promotion gate remains walk-forward on reserved historical draws. `logs/e2e_session/OWNER_RULING_item3_beta_r3_20261127.txt:1–3`, `logs/e2e_session/OWNER_RULING_beta_rounds_item3_r3_guard_r2_20261128.txt:1–3`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–29`, `CLAUDE.md:43–66`.
- **NEW** — SIGINT at the record, telemetry and candidate publication boundaries, and two limits in the repaired test assertions. **CHANGES A RULING** — None.
- The search excluded the host, rigs, ser8 archives, private remotes and live run state.

# X-SELFPLAY-NN R3 · Beta code review before commit

Date 2026-11-28. Base read `33f21ea0d31618b098d045859c3844ce2accca1a`. `landing/` refers to `/home/michael/tfm_worktrees/_land_item3_v5/`. `proof/` refers to `/home/michael/tfm_worktrees/_proof/`. All 35 manifest entries matched both the landing set and the fresh-copy A files.

`git status --porcelain` at first read

```text
 M docs/exchange/DEFERRED.md
 M docs/exchange/LEDGER.md
?? docs/drafts/nn_card_packing_v1/
?? docs/drafts/selfplay_nn_v2/
?? docs/drafts/step5_vmap_guard_v1/
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-SELFPLAY-NN_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R2_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R3_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R2_ALPHA_REVIEW_REQUEST_design_rev2.md
```

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 | NO OBJECTION | — |
| Q2 | OBJECTION | LIVE — An ordinary Ctrl-C during result publication can omit the current episode from the published JSON or leave contradictory status for that episode. |
| Q3 | NO OBJECTION | — |
| Q4 | SUGGESTION | — |
| Q5 | NO OBJECTION | — |

## Findings

1. **Prior record, ALREADY RECORDED.** Add the W1 runner decision and the LL-7/LL-8 review's Q7 to Q4's prior record. They establish the child-process boundary the H3 allowance must preserve. The two LL-8 references were present in W1 at `689bc2b`, so the stale-test report and the gate comment attribute that mismatch to the wrong landing. W3 is the relevant change for the strict-stale mutant and the binding keys. `docs/exchange/to_beta/X-W1-RUNNER_R1_ALPHA_REVIEW_REQUEST_why_report_runner.md:18–20`, `docs/exchange/from_beta/X-LL7-LL8_R1_BETA_REVIEW.md:84–88`, `689bc2b:scripts/diagnostics/why_report_runner.py:32–35,82`, `689bc2b:tests/test_why_report_runner.py:366,530`, `landing/tests/test_ll8_attribution_cycle.py:945–959`, `landing/docs/drafts/stale_tests_v1/READY_STALE_TESTS_20261127.md:27–35`.

## Q1 · R2 fixes

- **G1.** With no usable winner, the opted-in branch keeps the NN arm and per-model results inside a `no_winner` episode. The loop writes that result and skips selection and emission. The NN-only and all-arms-failed gates verify `incomplete/fold_too_small`, linked telemetry and the absence of a candidate. `landing/selfplay_orchestrator.py:733–741,1098–1140`, `landing/tests/test_selfplay_nn.py:2513–2536`, `proof/i3v5_A_logs/A_selfplay_nn.log:9–10`.
- **G2.** Empty and unreadable inputs go through `input_failure`. An unavailable trainer gives a named NN an `incomplete/trainer_unavailable` record and skips candidate emission. I ran empty and invalid JSON through the actual loader and loop in scratch. Alpha's import-blocked gate covers the unavailable trainer. `landing/selfplay_orchestrator.py:942–981,1220–1246,1297–1320`, `landing/tests/test_selfplay_nn.py:2546–2559,2578–2587`, `proof/i3v5_A_logs/A_selfplay_nn.log:11–12`.
- **G3.** The constructor resolves relative overrides under the invocation directory and checks containment before initializing telemetry. The proof covers a sibling escape, nested traversal, a valid nested path and an explicit absolute destination. In scratch, a pre-existing symlink pointing outside the run directory was also refused. `landing/selfplay_orchestrator.py:400–414,559–583,1382–1387`, `landing/tests/test_selfplay_nn.py:2771–2800`.
- **G4.** The filter drops only the two-element `lscpu --parse=core` argv after reducing the executable to its basename. The proof's control retained five of seven calls, including different or extra arguments to `lscpu` and an ordinary Python child. `landing/tests/test_ch14_diag_land_defaults.py:445–490`, `proof/i3v5_A_33f21ea/data/i3v5_proof_A/land_defaults/console.log:3`.

## Q2 · Episode status and interruption

H1 records trainer-configuration refusal as `no_winner/config_failure`. H4 and H5 preserve the episode when an exception arises in training before a result is appended. The raised-episode writer attempts the JSON publication independently and before telemetry. I read the matching Attack 3 rerun controls for ordinary exceptions, trainer interruption, telemetry failure and a tree winner with an incomplete NN arm. The existing SIGINT gate raises from `train_best()`. Three later boundaries remain exposed. `landing/selfplay_orchestrator.py:773–787,1067–1081,1174–1211`, `landing/inner_episode_trainer.py:1168–1195,1443–1467`, `landing/tests/test_selfplay_nn.py:546–560,2694–2729`, `/home/michael/tfm_worktrees/_scratch_a3v4/data/attack3/harness_v4.log:3–7,16–21`.

1. **Episode missing after Ctrl-C during its first record write.** `run()` sets `appended` before it writes the JSON. A SIGINT before `os.replace` sees `appended=True`, skips the recovery writer and re-raises before the final write. I delivered one SIGINT immediately before the second episode record replace. Telemetry contained both episodes. The published JSON held only episode 1, with `run_finished: false`. The new bytes remained in `episode_record.json.tmp`. `landing/selfplay_orchestrator.py:731–736,780–787,1395–1412`.
2. **Conflicting NN statuses after Ctrl-C during the health snapshot.** `record_inner_episode()` appends its JSONL event before updating the snapshot. SIGINT escapes the snapshot's `Exception` handler and arrives at `run()` before the result is appended. In scratch the same policy ID acquired two events, first `complete`, then `incomplete`. The published episode record contained `incomplete/episode_exception` with `run_finished: false`. H5 handles a regular snapshot exception at this point. `landing/modules/learning_telemetry.py:368–398`, `landing/selfplay_orchestrator.py:829–849,780–785,1179–1211`.
3. **Candidate and record disagree after Ctrl-C during emission telemetry.** The initial episode JSON is written before emission. H5 sets the in-memory `is_candidate` flag right after publishing the candidate file. I delivered SIGINT on entry to the policy-emission telemetry call. The candidate existed, and the published episode still said `is_candidate: false`. The existing emission gate injects `RuntimeError`, so it reaches the final write that saves the updated flag. `landing/selfplay_orchestrator.py:731–736,770–787,1521–1555`, `landing/tests/test_selfplay_nn.py:511–518,2738–2755`.

On interruption, attempt to publish the current in-memory results with `run_finished: false` before re-raising, including when the episode was already appended. Preserve the result once it exists and give the episode event one publication path so that a snapshot interruption cannot append a contradictory event. Verify a single SIGINT immediately before the record replace, during the snapshot after the episode event, and after candidate publication. Persistent record storage failure is already recorded in Attack 3. These reproductions used writable storage and one signal each. `landing/docs/drafts/selfplay_nn_v2/ATTACK3_SELFPLAY_NN_20261128.md:126–136`.

## Q3 · Default behavior

- The emission guard blocks `error` and `mock` even under the tracked `-1.0` threshold. Alpha's tests verify that the base emitted both and that the landing set blocks both. `configs/selfplay_config.json:2–10`, `33f21ea:selfplay_orchestrator.py:532–534`, `landing/selfplay_orchestrator.py:762–771,950–981`, `landing/tests/test_selfplay_nn.py:2560–2572,2588–2611`.
- H2 rejects bad model names before an episode starts. With the trainer present, it checks the known names and requires an exact match to the parsed input. If the trainer cannot import, the fallback checks form and duplicates. Alpha already records that this fallback can accept a well-formed unknown name. The resulting unavailable-trainer or mock episode cannot emit. `landing/selfplay_orchestrator.py:128–151,256–281,366–381,942–960`, `landing/inner_episode_trainer.py:1638–1650`, `landing/docs/drafts/selfplay_nn_v2/READY_FIX3_CODE_SELFPLAY_NN_20261128.md:80–83`.
- Keep the episode when its health snapshot raises an ordinary exception after the event was written. A scratch `OSError` control kept one inner-episode event and allowed candidate publication. The emission telemetry has its own snapshot call, which can still raise after the candidate file and its emission event are written. Q2 covers the remaining interruption behavior. `landing/modules/learning_telemetry.py:389–400,438–442`, `landing/selfplay_orchestrator.py:770–779,1529–1552`.

## Q4 · Stale suites

- **Wave 2 W03 preserves the assertion.** Its new anchor covers the existing grade branch, and the mutation still routes stale input into that branch under the same credited test and tag. Alpha's fresh-copy log shows W03 applied and was killed with one hit. `landing/tests/ch14_wave2_mutants.py:37–43`, `training_health_check.py:1004–1025`, `proof/i3v5_A_logs/A_ch14_wave2_mutants.log:3`.
- **LL-8 preserves the intended W1 behavior for the calls on the base.** The two paths may name the script, and H3 catches direct imports, from-imports and positional literal dynamic imports there. The separate Step 6 import probe stays in the gate. The matcher only inspects positional arguments to `import_module()`, so `ac_imports()` returned false for `importlib.import_module(name="attribution_cycle")`. Include the keyword-literal form in that matcher and its negative control, or describe the supported forms precisely. The current runner uses the approved child process. `landing/tests/test_ll8_attribution_cycle.py:945–978,1027–1049`, `scripts/diagnostics/why_report_runner.py:32–35,92`, `proof/i3v5_A_logs/A_ll8_attribution_cycle.log:245`.
- **Registry keeps the owner-command and argv assertions but only conditionally checks the W3 additions.** The byte comparison takes its expected version from the presence of both binding keys in the manifest under test. I executed that comparison against the current bytes, against a copy with one binding key removed, and against a copy with both removed. The current and both-removed copies passed. The one-key removal failed. Select the expected W3 form with a pinned revision or ancestry check so a W3 descendant must have both keys. This can preserve the pre-W3 fixture case. `landing/tests/test_registry_ll_register.py:268–281,376–406`, `agent_manifests/reinforcement.json:184–190`, `docs/exchange/to_beta/X-REGISTRY-REPAIR_R2_ALPHA_CLOSING_NOTE.md:37–40`.

## Q5 · N-2

Keep N-2 recorded. If the episode fails before its result is retained, the failure result preserves the cause and identifies the named NN arm as incomplete. The no-winner guard prevents emission. Losing the completed fold details limits diagnosis, and the status still identifies a failed episode. Q2 covers cases where the episode record itself is missing or disagrees with another published artifact. `landing/docs/drafts/selfplay_nn_v2/ATTACK3_SELFPLAY_NN_20261128.md:190–193`, `landing/selfplay_orchestrator.py:733–741,1174–1189,1220–1246`.

## Verification and limits

I ran targeted checks in the Torch venv with CUDA hidden and bytecode disabled. The SIGINT checks injected the actual signal at specified call sites with synthetic training results. They used the reviewed run loop, JSON writer, and telemetry and candidate code. The input checks used the actual survivors loader. The LL-8 and registry checks executed the relevant test code in isolation. A Python audit hook confined writes to scratch and blocked child launches, network and SQLite. The first scratch setup hit that boundary during a Matplotlib cache initialization. I redirected the cache and reran in a fresh scratch directory. The successful check and output are at `/tmp/tfm-beta-r3.s3Karj/check.py` and `/tmp/tfm-beta-r3.s3Karj/results.txt:45,81,121,201,304,331–333`.

I read Alpha's proof and checked its hashes and completion markers. A was 20/20, including 40/40 NN gates and 53/53 mutants. B was 15/20, with the new NN suite absent. Independent full-suite reruns, hardware, real-data behavior, WATCHER behavior and hit rate are **UNAVAILABLE**. The CPU checks measure training and reporting behavior. The reserved-draw walk-forward remains the performance gate. `proof/i3v5_A_logs/CHAIN.txt:1–41`, `proof/i3v5_B_logs/CHAIN.txt:1–41`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15–26`.
