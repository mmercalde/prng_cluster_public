## Prior record

- Searched with `rg -il 'STEP5-VMAP-GUARD|step5_vmap_guard|old_vmap_path|old persistent.worker|S96B|nn_gpu_worker|persistent.workers|enable.vmap'` across the project catalog, Beta rulings and requests, proposals, chapters and audits, backlog, leads, consolidated to-do, changelogs and exchange. Used `git grep` for worker script references, spawn callers, private single-model calls, step-runner imports and consumers of the draft option classes. Read the inherited R1 and R2 searches, REV2, the owner notes, both READY reports, the attack report, and the learning-loop yardstick. `CLAUDE.md:17–35,43–66,75–97`.
- **ALREADY RECORDED** — The owner’s direction to refuse startup, the trainer mismatch, the historical standalone worker route, the manifest defaults, the compare flag drop, the Phase 3A follow-up, and the residual IPC exposure were covered by the earlier rounds. R2’s late private-Optuna refusal is addressed in this snapshot. The new attack run for T1 independently reproduces the test gap already recorded in the test READY report. `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt:1–3`, `logs/e2e_session/OWNER_RULING_guard_beta_code_round_20261128.txt:1`, `docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md:45–51`, `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md:39–57`, `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md:34–56`, landing `docs/drafts/step5_vmap_guard_v1/READY_GUARD_TESTS_20261128.md:97–105`.
- **NEW** — Code and test review against the R3 landing bytes, a temporary-write consequence of the known IPC exposure, the default Optuna mutation check, and the operator-facing help discrepancy. T2, A2, N1 and N2 are new observations in the attack record. B1 is parser behavior already present in the base. No owner ruling changes.
- Scope was this repository and the supplied local landing, proof and attack artifacts. Excluded the rigs, hypervisor hosts, ser8 archives, other repositories, live state and chat outside the files supplied.

# X-STEP5-VMAP-GUARD R3 · Beta code review before commit

Date 2026-11-28. First read about 12:44 PST. Base read `5c0e8d21c33448c81a66a73b086f0683e2426193`. Candidate code and test line anchors below refer to `/home/michael/tfm_worktrees/_land_step5guard_v1/`. All 11 paths hashed in the Alpha A manifest matched the landing set. `git status --porcelain` at first read follows.

```text
 M docs/exchange/DEFERRED.md
?? docs/drafts/step5_vmap_guard_v1/
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R2_ALPHA_REVIEW_REQUEST_design_rev2.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R3_ALPHA_REVIEW_REQUEST_code_before_commit.md
```

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · Coverage | NO OBJECTION | — |
| Q2 · Order and exit status | OBJECTION | THEORETICAL — A direct private objective call with a caller-supplied stale worker handle can write temporary fold inputs before restart refusal, and the guarded tree cannot produce that handle. |
| Q3 · Tests | SUGGESTION | — |
| Q4 · Remaining attack findings | NO OBJECTION | — |

## Finding 1 · Governing prior record omitted

**ALREADY RECORDED.** The consolidated chapter corrections carry B2 as open item R-21 and call for forwarding every parameter. The request inherits B2’s diagnosis from R1 and R2 and omits that repair record. Carry the owner’s newer direction into R-21 so that any future compare forwarding respects the disabled-path refusal. The Chapter 14 harness discrepancy is also already recorded in the LL-7/LL-8 review. `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:171–173`, `docs/CHAPTER_6_AUDIT.md:179–193`, `docs/exchange/from_beta/X-LL7-LL8_R1_BETA_REVIEW.md:82`, `meta_prediction_optimizer_anti_overfit.py:263–278,3391–3417`.

## Q1 · Coverage

- WATCHER emits the bare switch for a true Boolean. The shared CLI guard catches it in single-family and compare mode before the compare helper builds any children. The effective parsed value controls refusal, so both flag orders and the workers-off WATCHER default have the intended behavior. With no worker handle, `--enable-vmap` cannot enter the batch branch. `agents/watcher_agent.py:2433–2452`, `agent_manifests/reinforcement.json:173–183`, `meta_prediction_optimizer_anti_overfit.py:2172–2181,3365–3373,3391–3417`.
- `run()` refuses a true attribute before choosing a branch. A direct private Optuna entry checks it again. The first launch, both restart sites and a direct spawn call share the unconditional spawn refusal. A direct one-trial `_run_single_model()` call can still run the current single-shot trainer. The patch utility stops on the existing S96B marker. `meta_prediction_optimizer_anti_overfit.py:1673–1675,1721–1724,1845–1848,1914–1927,2263–2278,2433–2434,2532–2533,2930–2973`, `apply_s96b_patch.py:512–514`.
- The standalone script exits before calling the worker loop. All four retained worker entry functions refuse on direct call. The already-recorded IPC limitation still applies to caller-supplied handles for processes started before deployment or outside this tree. I found no route that starts the old trainer from the guarded tree. `nn_gpu_worker.py:228–242,648–671,927–947,955–963,1085–1089`, `meta_prediction_optimizer_anti_overfit.py:2394–2411,2476–2498`.

## Q2 · Order and exit status

Each fresh entry refusal precedes explicit CUDA or device work, Optuna setup and Step 5 output. The direct private Optuna probe returned the refusal with zero sentinels reached and no study directory. Both CLI refusals specify exit 1. Imported entries raise `RuntimeError` to their caller. On the optimizer CLI I reproduced exit 1 for the bare switch, exit 2 for the malformed `--persistent-workers true`, and exit 0 for help. The latter two terminate in parsing. The file boundary is Step 5 artifacts. Module loading precedes the guards and can create Python caches. `meta_prediction_optimizer_anti_overfit.py:400–407,1673–1695,1845–1909,2273–2278,3391–3417,3444–3459,3573–3574`, `nn_gpu_worker.py:93–108,196–208,234,662,930,957–958,1085–1089`, `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md:50`.

**NEW evidence for the known private IPC exposure.** I called the retained batch objective directly with a stale stub marked alive and two folds. At the stub’s `kill()` call, two real split NPZs already existed under disposable `output/tmp`. The restart then raised the guard reason. The `finally` cleanup removed the NPZs and their per-fold directories, leaving `output/tmp`. This qualifies the absolute ordering claim for a caller that supplies its own stale handle. The current Optuna entry cannot populate such a handle. The probe used a fake process object throughout. `meta_prediction_optimizer_anti_overfit.py:1914–1929,2172–2227,2486–2498,2521–2534,2642–2679`.

## Q3 · Tests

- The eight design guard removal cases reach their intended sentinels, including the separate worker main-block and worker-loop checks. Keep the T1 and T2 fixes. For T1 make the true-flag private Optuna case assert the refusal, zero hits and an absent study directory, and require its removal mutant to reach the study/device boundary. For T2 exercise a tree family alongside the NN in the existing degenerate and trainable matrix. `tests/test_step5_old_vmap_guard.py:130–145,159–184,213–249,457–466,701–728,739–770`.
- **Additional gap.** In a disposable copy I made the private Optuna guard unconditional. Both default checks and the private Optuna diagnostic still passed. The comparator uses a substituted compare child script and the flags-off `run()` control stops at the mocked training method. Add a private Optuna flags-off case that must reach the study sentinel, and check it with the unconditional mutation. Keep the default compare evidence for the four matching child argv lists and 33 output paths and their contents after filtering the baseline-varying fields. `meta_prediction_optimizer_anti_overfit.py:1845–1848,2930–2936`, `tests/test_step5_old_vmap_guard.py:335–347,525–542,559–608,708–711`.
- The refusal fixture inventories added paths, including directories, after return. If the gate claims zero writes throughout the call, also spy on relevant write/directory boundaries. The current inventory cannot see a transient create-and-cleanup or an overwrite of an existing fixture. `tests/test_step5_old_vmap_guard.py:366–379,419–423`.

## Q4 · Remaining attack findings

- **N1 and N2.** Use a tracked reference for both refusal messages. `git check-ignore` confirmed the current path is ignored. A dated note on the draft registry preserves the historical classification and records that the positive worker switch now refuses. The negative switch and vmap alone remain accepted with workers off. `.gitignore:85`, `meta_prediction_optimizer_anti_overfit.py:440–445,3365–3373,3391–3397`, `nn_gpu_worker.py:110–115`, `docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md:185–200`, `docs/drafts/loop_v1/REGISTRY_REPAIR_OPTION_CLASSES_20261124.json:1543–1570`.
- **A2 and B1.** Keep the importable support functions recorded. Calling the CUDA initializer or Adam self-test directly can do device work or run the optimizer sanity check. The retained training entry functions refuse separately. Keep malformed syntax as an argparse outcome. WATCHER marks any nonzero exit as failed. The lower-level executor still labels exit 2 as degenerate success. My tracked source search found only package-local references to that executor, and dynamic use is unverified. `nn_gpu_worker.py:196–208,522–567,616–626,955–963`, `meta_prediction_optimizer_anti_overfit.py:3365–3373,3391–3397`, `agents/watcher_agent.py:2441–2452,2495–2502`, `agents/step_runner/step_executor.py:112–125`, `agents/step_runner/__init__.py:75–79,216–220`.

## Finding 2 · CLI help still advertises the disabled path

**NEW.** The executed `--help` still describes persistent workers as “default OFF” and tells the operator to set the Boolean vmap flag to 16 after a smoke test. Update the help text in the same pass as the refusal reference, while preserving accepted syntax and defaults. The manifest likewise still describes the old speedup and serial S96B fallback. Its descriptions can be brought in line separately under the document review process. `meta_prediction_optimizer_anti_overfit.py:3365–3374,3395–3397`, `agent_manifests/reinforcement.json:106–114`.

## Evidence

- Ran the guard suite in a disposable checkout of `5c0e8d2` plus the landing code and tests, with `~/venvs/torch` activated, CUDA visibility empty and bytecode/cache writes disabled. `python -B -m pytest -p no:cacheprovider -q -rA tests/test_step5_old_vmap_guard.py -k 'not worker_script'` gave **25 passed, 1 deselected**, including eight removal mutants and the instrumented worker main block. The direct worker script result comes from Alpha’s 26-pass log. The separate unconditional Optuna mutation run gave **3 passed, 23 deselected**. I also ran the optimizer CLI exit probes and the fake-handle restart probe. Scratch logs are under `/tmp/tfm-beta-step5-guard-r3.jZX4tpXB/`.
- Read Alpha’s A and B manifests and proof logs. At first read they had the 18 A passes and 17 B passes reported in the request, with exit 4 for the expected absent guard test in B. By filing, both chains had finished. A had **21 passing entries**. B had **20 passing entries** plus the expected exit 4. Both logged 60 flag-model-binding passes and 87/87 Chapter 14 landing-default gates with 9/9 mutants killed. These are Alpha’s runs on the reviewed snapshot. `/home/michael/tfm_worktrees/_proof/g5v1_A_logs/CHAIN.txt:3–4,13–14,37–43`, `/home/michael/tfm_worktrees/_proof/g5v1_B_logs/CHAIN.txt:3–4,13–14,37–43`.
- Independent real training, hardware traces and held-out hit-rate evidence are **UNAVAILABLE** in this review. The results concern refusal and default routing. The project’s yardstick remains prediction-pool hits over `k/1000` on draws the sieve never saw.
