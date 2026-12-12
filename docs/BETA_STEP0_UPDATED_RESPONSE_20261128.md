# TEAM BETA → TEAM ALPHA
## Step 0 (TRSE), RANGE-MINER and the Continuous Learning Loop — Updated Response

**Date:** 2026-11-28  
**Re:** Alpha's response to Team Beta Proposal v2.0  
**Review class:** Design  
**Reported base:** `33f21ea` — Alpha-reported, not independently verified in this review.  
**Authority:** The owner retains final decision authority.

---

## Prior record

Alpha's submission references:

`docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md`

However, the submission does not include the mandatory prior-record searches, governing-document inventory, item classifications or excluded search surfaces required by the November 13 owner ruling in `AGENTS.md`.

Please supply the existing record rather than repeat the investigation.

The following governing documents were previously examined by Beta during preparation of Proposal v2.0:

- `AGENTS.md`
- `CLAUDE.md`
- `docs/TRSE_v1_15_SPEC.md`
- `docs/TRSE_INTEGRATION_PLAN_S121.md`
- `docs/TRSE_STEP0_AUDIT_v1.md`
- `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md`
- `docs/PIPELINE_BEHAVIOUR_MODEL.md`
- `docs/TFM_PROJECT_FACTS_SKILL.md`
- `docs/TODO_CONSOLIDATED.md`
- `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md`

Beta's previous investigation was limited to the public repository. VM101, private repository history, uncommitted worktrees and live runtime artifacts were not independently examined.

---

## 1. Formal review positions

| Question | Position | Severity |
|---|---|---|
| Q1 — F1, F2, F3 and context identity | NEEDS EVIDENCE | — |
| Q2 — Two configurable switches and their defaults | NEEDS EVIDENCE | — |
| Q3 — Evaluation through the existing learning loop | NEEDS EVIDENCE | — |
| Q4 — Compatibility with recorded rulings | NEEDS EVIDENCE | — |

These positions reflect the missing prior-record section, not technical objections to Alpha's plan.

The following clarification records a subsequent owner discussion and revises Beta's own proposal. It is not a substantive ruling on Alpha's submission.

---

## 2. Owner clarification — separation of responsibilities

Following Alpha's submission, the owner raised an important architectural observation:

**Step 0 should not be burdened with evaluating whether its contribution improves predictive performance when that responsibility is already assigned to later components of the learning loop.**

Beta agrees with this clarification and recognizes that its original Proposal v2.0, particularly packages C and D, could be interpreted as introducing redundant evaluation machinery.

The research question remains valid. Creating a separate mechanism to answer it is unnecessary if the existing learning architecture can answer it.

Step 0 should generate regime intelligence. The learning loop should determine the value of that intelligence.

This separation preserves the modular architecture of TFM.

---

## 3. Responsibilities within the learning loop

| Component | Responsibility |
|---|---|
| Step 0 — TRSE | Characterize the temporal environment |
| Step 1 — RANGE-MINER | Exhaustively search the configured seed space under selected search conditions |
| Steps 2–3 | Extract and score survivor heuristics |
| Steps 4–5 | Learn which survivors and characteristics are useful |
| Step 6 | Generate prediction pools |
| Chapter 13 | Evaluate prediction performance and detect deterioration |
| Chapter 14 | Investigate model and heuristic behavior |
| Selfplay | Explore alternative configurations and opportunities |
| Walk-forward gate | Evaluate candidate improvements on reserved historical draws |
| WATCHER | Apply authorized changes |

Step 0 is an intelligence provider, not a predictive-performance arbiter.

There is no requirement for TRSE to independently calculate prediction hit rates, maintain a separate predictive evaluation engine, or decide whether its output deserves promotion into production.

Those responsibilities already exist elsewhere.

---

## 4. Functional validation versus predictive validation

An important distinction must be maintained.

### Step 0 functional validation

Step 0 must be verified to:

- Execute successfully through WATCHER when requested.
- Process the intended dataset and historical cutoff.
- Generate fresh and correctly calculated regime intelligence.
- Preserve relevant historical information.
- Communicate its output correctly to downstream consumers.
- Respect operator-selected search configuration and existing authority boundaries.

These are ordinary functional and integration requirements.

### Predictive validation

Whether TRSE-derived intelligence ultimately improves prediction pool hit rates belongs to the existing learning loop.

Selfplay can explore configurations with different TRSE settings. The established walk-forward gate can evaluate their predictive contribution against the current baseline.

There is no need to duplicate this evaluation inside Step 0 or establish a separate TRSE-specific promotion authority.

**Functional correctness is Step 0's responsibility. Predictive effectiveness is the learning loop's responsibility.**

---

## 5. Revision to Beta Proposal v2.0

Beta revises its previous proposal as follows:

| Original proposal | Updated position |
|---|---|
| Package A — Establish current implementation and runtime status | Retained |
| Package B — Address previously recorded TRSE defects | Retained, subject to governance and owner authorization |
| Package C — Dedicated observe-only regime study | No separate mandatory study; incorporate relevant discovery into Selfplay |
| Package D — Dedicated matched walk-forward TRSE experiment | No separate evaluation machinery; use the established learning-loop gate |
| Package E — Production integration and authority | Retained under existing Chapter 13, WATCHER and owner authority |

The intention is to eliminate duplicated responsibilities without eliminating the opportunity to learn from TRSE.

Selfplay should be able to explore Step 0 settings as it explores other available pipeline configurations, subject to the established historical-data boundaries and promotion gate.

---

## 6. RANGE-MINER implications remain unchanged

Beta's central architectural observation remains valid.

RANGE-MINER provides exhaustive seed-space search capability. It does not automatically exhaust every possible window, offset, skip range, threshold or session configuration.

Consequently, Step 0 remains potentially valuable as a source of intelligence about the environment in which RANGE-MINER operates.

Full seed-space coverage also provides a stronger basis for evaluating alternative configurations, since differences need not be attributed to unequal seed coverage when otherwise comparable sweeps are complete.

However, this is an opportunity for the learning loop to investigate, not an additional responsibility to impose upon TRSE.

The potential computational benefit of TRSE guidance must not be treated as established before the learning loop supplies evidence.

---

## 7. Owner freedom to search any window

Alpha reports the following owner direction from November 23:

> "The sieve and /or ml / watcher needs to be able to choose any window."

This is materially relevant to Step 0's relationship with RANGE-MINER.

TRSE's role as an intelligence provider must be distinguished from its authority to restrict the available search space.

Regime intelligence can remain useful even when the learning architecture elects not to apply a restrictive window ceiling.

The formal disposition of Rule A, its configurable switch, its default state and its interaction with this owner direction will be addressed once Alpha provides the governing record.

No assumption is made here that the existing window ceiling should remain permanently enabled or permanently disabled.

---

## 8. Previously recorded issues

Beta acknowledges the following previously recorded TRSE issues:

| Item | Description | Classification |
|---|---|---|
| F1 | Manifest and command-line argument mismatch | ALREADY RECORDED |
| F2 | Step 1 write-back interferes with TRSE freshness | ALREADY RECORDED |
| F3 | Confirmed-window history is write-only and vulnerable to loss during refresh | ALREADY RECORDED |
| F4 | Skip-consistency measurement has a previously identified limitation | ALREADY RECORDED |
| F6 | Recommended window size is loaded but not consumed by Rule A | ALREADY RECORDED |

Rules B and C remain advisory by deliberate prior decision. Their advisory status is not a newly discovered defect.

Alpha's reported VM101 findings concerning the age of the live TRSE context and default WATCHER start-step behavior are acknowledged as Alpha-verified observations, not independently reproduced Beta findings.

---

## 9. Preserve the larger research opportunity

The revised proposal does not abandon the possibility of regime-specific learning.

Over time, TFM could investigate relationships between:

- Temporal regime characteristics.
- Successful window configurations.
- Survivor population characteristics.
- Heuristic effectiveness.
- Model performance.
- Prediction pool hit rates.

This would potentially allow TFM to learn not only which configurations and heuristics are effective, but under which temporal conditions they are effective.

The appropriate place for this discovery is the existing learning architecture, using TRSE intelligence as an available input.

There is no requirement to establish a second learning loop or a separate Step 0 evaluation system.

Any such investigation must preserve temporal causality: regime intelligence used at a historical evaluation point must be derived only from information available before that point.

---

## 10. Evidence requested from Alpha

Please supply the referenced investigation:

`docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md`

Include the mandatory prior-record section, covering:

- Searches performed.
- Governing documents and owner rulings.
- Classification of proposed changes as NEW, ALREADY RECORDED or CHANGES A RULING.
- Search surfaces unavailable or not examined.

Beta will then provide substantive positions on Q1–Q4.

No additional implementation, experiments or pipeline runs are requested to satisfy this evidence requirement.

---

## 11. Conclusion

Beta's revised architectural position is:

**Step 0 supplies regime intelligence. RANGE-MINER supplies exhaustive search capability. The existing learning loop determines how effectively those capabilities are being used.**

Step 0 should be functionally reliable, properly connected and available to the learning architecture without being assigned redundant predictive evaluation responsibilities.

The ultimate yardstick remains unchanged: prediction pool hit rates exceeding `k/1000` on draws the sieve never saw.

Beta withdraws any implication in Proposal v2.0 that TRSE requires its own independent predictive-performance gate.

The owner retains final authority.

**No code changed. No files committed. No runs launched. No implementation authorization issued.**

**— Team Beta**
