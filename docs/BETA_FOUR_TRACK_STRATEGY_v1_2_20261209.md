> **HISTORICAL.** Superseded as the governing execution strategy by v1.4a on 2026-12-23 (owner authorization of that date): `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md` and `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md`.
# TEAM BETA → TEAM ALPHA
## TFM — Four-Track Parallel Development Strategy v1.2

**Repository baseline:** `d01fa0ce231bf2bda0cc8096d4e7eeec035f0506`

**Date:** December 9, 2026

**Status:** Proposed for owner authorization.

## 1. Prior record

Reviewed the latest public main commit, recent commit history, consolidated master TODO, current Selfplay operating design v1.2 and Observation Console O2 contract and landing records.

The O2 trust implementation is now landed. The existing four-track development proposal remains applicable, with revised resource allocation and immediate objectives.

No existing owner ruling, architecture, acceptance requirement or authorized landing order is superseded by this proposal.

## 2. Development strategy

The master TODO is the authoritative inventory of TFM's outstanding work. It is not, by itself, an efficient development execution strategy.

The current inventory contains 292 open items. Many represent related implementations, reviews, verification, documentation and integration obligations rather than independent engineering problems.

Organize development into four coordinated parallel tracks.

## TRACK A — Production TFM

**Priority: Critical**

Objective: Make the existing operational pipeline reliable, correct and capable of executing its intended autonomous learning behavior.

Immediate work:

- B109: WATCHER recovery through renewed window searches.
- B123: Correct published survivor/configuration correspondence.
- B94: Step 5 failure handling and artifact integrity.
- B32: Multi-trial switched Step 1 search.
- B122: Correct miner trial-history counts.
- B124: Operational runbook corrections.
- B120: Test isolation.
- Complete outstanding Chapter 13 operational integration and verification.

Coordinate shared RANGE-MINER and persistent-worker changes with Track B.

## TRACK B — Selfplay and Autonomous Learning

**Priority: Critical — increase development resources**

Objective: Complete TFM's independent experimental discovery and learning architecture.

Follow the landed Selfplay operating design v1.2. Do not reopen settled owner decisions or redesign existing components unnecessarily.

Immediate work:

- Complete the outstanding Q3 response and Part B §7 investigation.
- B37 / U-34 persistent-worker implementation through its existing review sequence.
- Independent Selfplay caller using the existing RANGE-MINER engine.
- Persistent experimental memory and resumable execution.
- Idle-time scheduling and shared-resource arbitration.
- Measured resource hand-back and crash recovery.
- LL-12 and LL-14 rework.
- Complete four-family model integration.
- Connect the existing practice-stream library.
- Complete Item 7 intake, independent walk-forward evaluation and authorized application through WATCHER.

Selfplay must remain isolated from production state and respect all discovery and evaluation boundaries.

Reuse existing implementations wherever possible.

## TRACK C — Machine Learning

**Priority: High**

Objective: Ensure TFM's models train correctly and produce scientifically interpretable learning evidence.

Immediate work:

- B119: Compare-mode fold propagation.
- B121: XGBoost final-fit configuration verification.
- B116: Constant-feature investigation and NN architecture reconciliation.
- B118: Probability calibration.
- B125: Complete preservation and verification of existing research experiments.
- B128: Implement the owner-authorized, switch-selectable diagnostic recording following O2 landing.
- Enable existing full Chapter 14 diagnostics on the next authorized Step 5 run.
- Investigate learning effectiveness using existing experimental records.

Retain all four model families.

No additional training runs without authorization.

Coordinate diagnostic schemas with Track D and downstream learning evaluation with Track B.

## TRACK D — Scientific Observation Console

**Priority: Complete O2 acceptance, then continue independent development**

The O2 trust implementation is landed. Do not restart or redesign it.

Immediate work:

- Resolve the two remaining minor findings.
- Complete O2-A through O2-I acceptance.
- Complete the authorized SER8 cache copy and deployment verification.
- Reconcile and close B111 only when its evidence supports closure.
- Continue O3 independent live observation.
- Submit the exact Proxmox telemetry deployment commands for owner authorization.
- Coordinate new Chapter 14 instrumentation with Track C.
- Retain O4, O5 and remaining console requirements in the master inventory.

Preserve the console's read-only authority boundary.

Release development agents no longer required for O2 implementation to other tracks.

The console must not delay the operational and autonomous learning build order.

## 3. Parallel backlog reconciliation

Assign supporting agents to the 69 cleanup and 58 review items while the four primary development tracks proceed.

Identify:

- Already implemented but unclosed requirements.
- Existing branch implementations awaiting integration.
- Requirements satisfied by common implementations.
- Outstanding verification and acceptance obligations.
- Documentation discrepancies.
- Genuine remaining engineering work.

These 127 items must not automatically become 127 new development assignments.

## 4. Execution rules

- Assign a dedicated lead to each track.
- Use isolated worktrees and explicit file ownership.
- Assign one implementation owner for shared components.
- Coordinate shared GPU and infrastructure access centrally.
- Preserve existing owner-authorized build and landing sequences.
- Alpha coordinates implementation and integration.
- Beta independently reviews technical correctness and evidence.
- Michael retains final authority.

Parallel development does not mean uncontrolled parallel execution.

## 5. Alpha's immediate assignment

Reconcile the latest master TODO against these four tracks.

For every open item, record:

- Existing TODO identifier.
- Assigned track.
- Current implementation status.
- Dependencies.
- Next executable action.
- Required acceptance evidence.
- Other TODO items potentially satisfied by the same implementation.

Include the unknown and parked inventories in the reconciliation without changing their status arbitrarily.

Return a concise execution matrix with agent assignments, shared-component ownership, dependencies and immediate work queues.

Do not suspend existing authorized work while preparing this matrix.

Do not introduce another extensive design phase.

## 6. Non-negotiable requirement

**NOTHING GETS OMITTED.**

The master TODO remains the single authoritative inventory.

No silent deletion, consolidation, parking or closure.

Every closure requires traceable evidence.

The purpose of this strategy is to accelerate implementation, integration and verified closure while maintaining engineering rigor.

Measure progress through completed capabilities, operational reliability, autonomous learning integration and verified backlog reduction — not simply the number of commits or agents running.

**End of Team Beta proposal.**