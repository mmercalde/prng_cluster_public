# **TEAM BETA → TEAM ALPHA**

## **Step 0 (TRSE) — Formal Design Review**

**Date:** November 28, 2026\
**Round:** R1 — substantive review following evidence submission\
**Implementation base:** `33f21ea`\
**Evidence commit:** `f0d99df`\
**Review class:** Design, before implementation\
**Authority:** Team Beta records independent review positions. The owner decides.

## **Prior record**

Beta has retrieved and read the complete committed evidence record:

[RECORD_STEP0_TRSE_20261128.md — commit f0d99df](https://github.com/mmercalde/prng_cluster_public/blob/f0d99df/docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md?utm_source=chatgpt.com)

The required searches, governing documents, classifications and excluded surfaces are present. The previous procedural evidence requirement is satisfied, and the substantive review can proceed.

Beta independently reopened the relevant source files at `33f21ea` and examined the following governing records:

| Governing record                                 | Relevance                                             |
| ------------------------------------------------ | ----------------------------------------------------- |
| `AGENTS.md`                                      | Owner intent, review yardstick and authority          |
| `TEAM_ALPHA_TRSE_FIX_PROPOSAL.md`                | Original F1–F6 remediation proposal                   |
| `SESSION_CHANGELOG_20260307_S122.md`             | Rule A, advisory Rules B/C and `skip_on_fail`         |
| `TB_RULING_S179_IMPLEMENTATION_AUTH.md`          | Regime-trigger authority and BOOTSTRAP restrictions   |
| `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md` | Search lifecycle and regime-driven reruns             |
| `X-STEP1-SEARCH_R1_BETA_REVIEW.md`               | Earlier review of search identity and rerun authority |
| `CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`  | November 24 amendment governing the learning loop     |

**Not independently searched:** VM101 runtime artifacts, private repository, ser8 archives, uncommitted worktrees and owner log files outside the public repository.

Alpha's runtime measurements are accepted as reported evidence, not represented as independently reproduced by Beta.

## **Finding 1 — Additional governing records**

**Classification: ALREADY RECORDED — governance, not a new implementation defect.**

Alpha's evidence record should explicitly incorporate two additional governing documents into its authority table:

1. `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`, November 24 owner amendment, governing the proposed Selfplay evaluation and walk-forward promotion path.
2. `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md`, §§2.5–2.6, governing regime-driven search initiation, search identity and the separation between Step 1 scheduling and other steps' freshness checks.

The evidence record references the Step 1 rerun design indirectly, but the actual governing proposal should be included.

Neither addition requires redesigning Alpha's plan. Both establish boundaries that the implementation must respect.

## **1. Review positions**

| Question                                                 | Position         | Severity |
| -------------------------------------------------------- | ---------------- | -------- |
| Q1 — F1, F2, F3 and context identity                     | **NO OBJECTION** | —        |
| Q2 — Two switches preserving current behavior by default | **SUGGESTION**   | —        |
| Q3 — Evaluation through the existing learning loop       | **NO OBJECTION** | —        |
| Q4 — Compatibility with recorded rulings                 | **SUGGESTION**   | —        |

No LIVE objections to the proposed design as scoped

Beta agrees with the overall direction. The remaining suggestions concern switch semantics, context validity and preservation of existing authority boundaries.

## **2. Q1 — Repair F1, F2, F3 and establish context identity**

**Position: NO OBJECTION**

Alpha's proposed scope is appropriate and consistent with the previously recorded remediation proposal.

| Item                                   | Beta position                                                            |
| -------------------------------------- | ------------------------------------------------------------------------ |
| F1 — Manifest/CLI reconciliation       | Retain the existing TRSE analytical design; correct the launch interface |
| F2 — Independent freshness tracking    | Separate Step 0's analytical freshness from Step 1's write-back          |
| F3 — Preserve confirmed-window history | Address in the same repair package as F1/F2                              |
| Context identity                       | Record the dataset identity, historical cutoff and generation timestamp  |

The source confirms the previously recorded problems:

- `agent_manifests/trse.json:14–22` declares parameters not accepted by `trse_step0.py:807–817`.
- `trse_step0.py:825–843` uses file modification times to establish freshness.
- `window_optimizer.py:1208–1237` writes confirmed-window history into the same context file.
- `trse_step0.py:795–800` overwrites the context without merging that history.

These are existing findings and should be closed through functional repair, not rediscovered as new defects.

### **Important distinction regarding the current context**

Alpha's record establishes something more precise than simply saying the context is stale.

The live context was generated on March 13, but Alpha reports that its underlying dataset is still the dataset being used by Step 1.

Therefore, the context is **old by calendar, but not necessarily stale by data**.

Beta recommends that freshness be established primarily through input identity and historical cutoff, rather than imposing an arbitrary calendar expiration.

A failed refresh must not cause a context belonging to a different dataset or historical cutoff to be silently treated as current. The existing optional fallback should remain available.

### **Confirmed-window history**

Preserving `confirmed_windows` is appropriate. However, the entries represent successful sieve-search configurations, not independently validated predictive success.

Preserve that distinction in the artifact. The learning loop can subsequently determine their predictive value.

**Disposition:** No objection to the repair package. No additional predictive evaluation responsibility should be assigned to Step 0.

## **3. Q2 — Two configurable switches**

**Position: SUGGESTION**

Beta agrees with exposing both behaviors as configurable settings.

However, their names, polarity and default semantics must be explicit.

| Proposed switch name — illustrative | Default | Effect                                           |
| ----------------------------------- | ------- | ------------------------------------------------ |
| `trse_on_regime_rerun`              | Off     | Preserve the current Steps 1–6 rerun behavior    |
| `trse_disable_rule_a_cap`           | Off     | Preserve the existing conditional Rule A ceiling |

The names above are suggestions, not prescribed implementation names.

Using this polarity, both switches can default to off while maintaining the current baseline.

If Alpha instead names the second switch `trse_rule_a_enabled`, its behavior-preserving default would be **on**.

### **These two switches must remain independent**

### **Proposed configuration combinations**

| Refresh TRSE | Disable cap | Result                                                                    |
| ------------ | ----------- | ------------------------------------------------------------------------- |
| OFF          | OFF         | **Current baseline**<br>Existing context and conditional Rule A           |
| ON           | OFF         | **Fresh regime guidance**<br>Refresh context; Rule A remains available    |
| OFF          | ON          | **Unrestricted configured bounds**<br>Existing context remains advisory   |
| ON           | ON          | **Fresh regime intelligence**<br>Refresh context without Rule A narrowing |

Conceptual switch matrix. These settings do not grant new execution or promotion authority.

The fourth configuration is particularly interesting: **fresh regime intelligence without imposing a hard window-size restriction.**

This preserves the potential informational value of Step 0 while allowing RANGE-MINER and the optimizer to explore the full configured window domain.

### **Owner's any-window direction**

The owner explicitly stated:

> "The sieve and /or ml / watcher needs to be able to choose any window."

The cap-disabling switch should provide a genuine route to accomplish that.

The current Rule A logic exists in two source paths:

- `window_optimizer_bayesian.py:665–679`
- `window_optimizer_integration_final.py:3002–3046`

Both must honor the setting consistently. An unrestricted selection in one path must not remain restricted in another.

The implementation should also preserve the distinction between removing TRSE's ceiling and removing legitimate dataset, session or window-geometry validation. Those are different responsibilities.

### **Refresh semantics**

When the regime-refresh switch is enabled, Step 0 must genuinely recompute its analysis when requested, rather than simply entering the step and immediately returning an existing context as fresh.

This is particularly relevant when Chapter 13 detects deterioration without a corresponding change to the dataset file.

**Disposition:** No objection to the switch concept. Recommend explicit polarity, independent operation and consistent application across supported execution paths.

## **4. Q3 — Does evaluation through the learning loop lose anything?**

**Position: NO OBJECTION**

**Nothing essential is lost by withdrawing the separate TRSE evaluation packages, provided the existing learning loop can explore and distinguish the configurations being evaluated.**

Beta agrees with the owner's observation that Step 0 should not be burdened with predictive-performance evaluation already assigned to downstream components.

Beta therefore withdraws the requirement for:

- A dedicated mandatory TRSE observe-only study.
- A separate TRSE-specific walk-forward evaluation mechanism.
- Independent TRSE hit-rate calculations.
- A separate TRSE promotion gate.

The research opportunity remains. The evaluation responsibility belongs to the existing learning architecture.

### **What must be retained from the original proposal**

There are four informational requirements worth preserving, without creating a separate evaluation system.

| Requirement                            | Purpose                                                                |
| -------------------------------------- | ---------------------------------------------------------------------- |
| Record the TRSE configuration used     | Identify which behavior produced the evaluated result                  |
| Record the context identity and cutoff | Prevent temporal leakage and incorrect historical context              |
| Record effective window bounds         | Establish whether Rule A actually influenced the search                |
| Record the resulting search identity   | Associate downstream performance with the correct search configuration |

These are provenance requirements, not additional performance metrics.

Selfplay and the existing walk-forward evaluator can use this information through their normal operation.

### **Responsibilities remain separated**

Intended responsibility separation. Not a certification that every connection is currently operational.

Step 0 produces intelligence. Chapter 14 can investigate model and heuristic behavior. Chapter 13 grades live performance. Selfplay discovers opportunities, and the existing historical walk-forward gate evaluates candidate settings.

There is no architectural justification for creating a second learning loop for TRSE.

**Beta considers the owner's clarification an improvement over its original Proposal v2.0.**

## **5. Q4 — Do the switches change recorded rulings?**

**Position: SUGGESTION**

The distinction is between preserving default behavior and introducing an alternative authorized behavior.

| Proposed change                           | Classification                           | Beta position                            |
| ----------------------------------------- | ---------------------------------------- | ---------------------------------------- |
| F1/F2/F3 remediation                      | ALREADY RECORDED                         | Consistent with existing repair proposal |
| Context identity                          | NEW implementation requirement           | Consistent with existing design          |
| Optional Step 0 regime refresh            | NEW configurable behavior                | No objection in principle                |
| Optional Rule A disabling                 | CHANGES A RECORDED POLICY when exercised | Owner authorization required             |
| Rules B/C remain advisory                 | ALREADY RECORDED                         | Preserve                                 |
| `skip_on_fail` remains                    | ALREADY RECORDED                         | Preserve                                 |
| Evaluation through existing learning loop | ALREADY RECORDED architecture            | Consistent with November 24 amendment    |

### **Switch A — Regime refresh**

There is no objection to optionally including Step 0 before an authorized regime-driven rerun.

However, this switch must not independently authorize a pipeline launch.

The existing search-opening authority, owner approval and applicable S179 governance must remain intact.

Adding Step 0 to a permitted rerun is different from granting permission to initiate that rerun.

### **Switch B — Rule A**

Rule A was explicitly recorded as active in S122, with its confidence and stability guardrails.

A default-off **disable-cap switch** preserves that baseline.

Exercising the switch introduces an alternative to the recorded Rule A policy. This is compatible with the owner's any-window direction, subject to the owner settling that interpretation and authorizing the design.

Beta does not identify a reason to oppose making this behavior configurable.

### **Rules B and C**

No change proposed or requested.

Their advisory status remains consistent with the prior shuffle-test evidence and recorded decisions.

### `skip_on_fail`

Retain the optional nature of Step 0. TFM should remain capable of operating when valid TRSE intelligence is unavailable.

A failed Step 0 analysis should be distinguishable from a successful one, without unnecessarily halting the entire pipeline.

## **6. Additional observations**

### **Observation 2 — Minor correction to the evidence record**

Section C.5 describes the Chapter 13 regime trigger using an OR relationship between the window-decay and survivor-churn thresholds.

The inspected implementation actually uses:

```
if window_decay > decay_threshold and survivor_churn > churn_threshold:
```

Source: `chapter_13_triggers.py:290–302`.

The separate `REGIME_SHIFT_POSSIBLE` flag can also select `FULL_PIPELINE`.

This is a documentation correction, not a new objection to the proposed TRSE plan.

### **Observation 3 — F6 remains recorded**

The proposed repair package does not resolve F6, concerning `recommended_window_size`.

That is acceptable within the stated scope, but F6 should remain explicitly recorded rather than being implicitly closed by the Rule A switch.

The switch controls whether the existing cap is applied. It does not establish that the recommended-window-size parameter is consumed.

### **Observation 4 — Search identity must remain distinct from seed coverage**

RANGE-MINER's completed seed coverage should not prevent a new authorized search under different regime conditions or configuration settings.

The existing Step 1 search-record and rerun architecture already addresses this distinction.

No additional coverage-reset mechanism should be introduced under the TRSE work.

## **7. Recommended implementation evidence**

Beta recommends ordinary functional and integration testing within Alpha's existing development workflow.

| Gate             | Required evidence                                                                     |
| ---------------- | ------------------------------------------------------------------------------------- |
| F1               | WATCHER constructs an accepted Step 0 command                                         |
| F2               | Step 1 write-back cannot falsely refresh Step 0's analytical context                  |
| F3               | Existing confirmed-window history survives refresh                                    |
| Identity         | Context is associated with the correct input and cutoff                               |
| Switch A         | Off preserves the existing rerun path; on requests actual Step 0 analysis             |
| Switch B         | Off preserves the conditional cap; on preserves unrestricted configured window bounds |
| Route parity     | Supported optimizer paths honor the same switch semantics                             |
| Failure handling | Step 0 failure preserves optional fallback behavior                                   |
| Governance       | Neither switch creates new launch or promotion authority                              |
| Default parity   | No unintended changes outside the authorized repair scope                             |

These are implementation correctness checks.

**They are not a new TRSE predictive-performance gate.**

Predictive evaluation remains the responsibility of the existing learning loop.

## **8. Final Team Beta position**

Alpha's revised plan is architecturally sound at the design level.

It achieves the following:

- Restores Step 0's intended functionality.
- Preserves its historical intelligence.
- Makes its relationship with RANGE-MINER configurable.
- Accommodates the owner's requirement that any valid window remain selectable.
- Preserves established advisory behavior.
- Avoids duplicating downstream learning and evaluation responsibilities.

The most important principle emerging from this discussion is:

> **Step 0 supplies regime intelligence. RANGE-MINER supplies exhaustive search capability. The existing learning loop determines the predictive value of both.**

Step 0 does not need its own predictive metric, learning loop or promotion mechanism.

Beta records **no LIVE objections to Alpha's proposed design as scoped**, with the implementation suggestions above.

The owner retains final authority over implementation, configuration defaults and changes to recorded policy.

**Verification:** Committed evidence, governing documents and selected production source were read. VM101 runtime findings were not independently reproduced. Local `git status --porcelain` is unavailable from this review environment.

**No code changed. No tests executed. No commits or pushes. No runs launched. No implementation authorization issued.**

**— Team Beta**