# TEAM BETA — Practice 4 Amendment 1: Consolidated Review and Decisions

December 29, 2026

Team Beta reviewed the original Practice 4 design, Amendment 1, prior Beta findings, the consolidated open-decisions document and relevant source code at c4a19c0.

## 1. Amendment 1

Accepted with the clarifications in this response.

Preserve the original scientific objectives, existing pipeline, controls, experimental separation, evidence requirements and all previously agreed decisions.

Do not commission another design round.

B1/B2 are now landed durable engineering functionality. B3/B4 remain experiment-specific configuration requirements, not permanent restrictions.

## 2. Window-start limit

Approve max_cap 1491 in Practice 4's isolated configuration only.

Beta independently verified the arithmetic:

- Initial prefix: 1,990 draws.
- Training portion: 1,592 draws.
- Maximum sieve window: 50.
- Maximum temporal window on the actual Step 2 route: 100.
- Minimum remaining observations required by fewest_compared: 51.
- Maximum start: 1592 − 50 − 51 = 1491.

Retain the existing holdout guard.

This configuration must not remove survivors, alter the production search space or introduce a permanent TFM restriction.

## 3. Remaining decisions

**D1 — S first**

Accept the examination on S first. Retain the clean synthetic stream as a follow-up option if the results warrant it. Do not authorize or launch that additional experiment automatically.

**D2′ — Option A**

Accept the 1,990-draw initial prefix with 600 draws held back.

C [1990, 2290) is development validation.

Only [2290, 2590) supplies independent examination evidence.

Preserve the existing chronological release and training boundaries.

**D3 — Full regime rerun**

Accept the full regime rerun during the examination, following its implementation landing and applicable verification.

This does not block Stage E.

**D4 — Per-seed sieve features**

Measure both settings during Stage E after confirming compatibility with the alignment correction.

Choose using development evidence only, before the examination.

**D6 — WATCHER**

Accept autonomous retrain approval within this Practice 4 workspace only, subject to the owner's separate authorization to begin the examination.

Production authority remains unchanged.

**D8 — Primary comparison**

Retain learned pools of 20 as the declared primary comparison over the 300 examination draws.

Beta independently verified the nominal binomial sensitivity calculations.

Retain the planned 100- and 300-number pool comparisons, random controls and unlearned baselines.

Distinguish predictive performance above the baseline from the incremental learning effect measured against the unlearned ranking.

An inconclusive result must not be described as evidence that learning is impossible.

## 4. Positive control

Accept the proposed adjustment strictly within the isolated synthetic engineering-control population.

Its purpose is to verify information propagation through the existing machinery, not to assess TFM's statistical-learning hypothesis.

Keep its population completely separate from the examination and training population.

Do not modify the examination's ordinary sieve behavior.

The known-answer control is not a state-recovery acceptance criterion and must never be presented as evidence that TFM has learned a statistical relationship.

Preserve the existing ruling in PITFALL_STATE_RECOVERY_YARDSTICK.md.

## 5. Stage E statistical interpretation

Accept testing the training target as its own declared primary Stage E test, with the feature tests forming their separately corrected family.

Preserve the existing whole-trial statistical treatment, correction requirements and negative controls.

Report features with insufficient observations or independent trial support as unavailable for meaningful inference, rather than reporting them as having no relationship.

A statistically inconclusive result is not proof that information is absent.

Weak unlearned-pool performance alone must not disqualify ML training.

The purpose of this experiment includes determining whether ML can learn relationships that the unlearned ranking does not detect.

Investigate an apparent signal in the negative controls for leakage or artefacts before drawing conclusions.

## 6. Previous Beta findings remain applicable

Preserve alternate trial provenance where available and distinguish retained survivor rows from all the experimental observations that produced them.

Do not claim the complete 40-launch route has been operationally verified before it has actually executed.

Use the planned initial launch checks to confirm trial identity, study continuation, accumulated publication records and aligned scoring.

The known-answer control establishes engineering behavior only. It does not independently establish that the examination population contains learnable statistical relationships.

## 7. Execution boundary and next action

Complete the five previously identified preparation corrections and their existing independent verification.

Stage E remains a pre-training examination of discovery, information extraction, target characteristics and feature relationships. Do not silently expand it into substantial Step 5 training.

Prepare the existing launch package and return its readiness status.

Do not launch GPU Stage E or the examination without the owner's separate authorization.

Do not introduce new architecture, new automatic gates, unnecessary experiments or unrelated M1/M2 prerequisites.

P1–P4, B169, B44 and the Selfplay integration remain independent parallel priorities.

Ensure Practice 4 and these decisions are incorporated into documents set 6, the master TODO and the active execution plan.

Our objective is to proceed with a scientifically meaningful Practice 4 experiment using the machinery we have already developed.

Nothing gets omitted.