OWNER DIRECTION — M2 Cumulative Learning Integration and Parallel Execution Plan

December 29, 2026

Following the owner's and Team Beta's discussion of AlphaZero, Selfplay and TFM's existing walk-forward mechanisms, update the master TODO, Four-Track execution strategy and current parallel execution plan.

This is integration of existing approved functionality, not a new research or architecture project.

1. Fundamental M2 objective

Selfplay is TFM's virtual laboratory. Its purpose is to learn how to learn through cumulative experimental experience.

Selfplay must not merely execute experiments, generate reports, retain diagnostics or identify configurations. Knowledge acquired during previous experiments must actually be consumed by subsequent ML learning and experimental decisions.

Validated discoveries must be available to operational TFM through its existing qualification and application mechanisms.

TFM already possesses approximately 25 years of historical outcomes, objective scoring, mathematical search, ML training, walk-forward evaluation, qualification mechanisms and WATCHER.

Connect these existing components.

2. Walk-forward is Selfplay's verification and reward mechanism

This is a fundamental requirement of the integration.

Development walk-forward provides Selfplay with objective verification and reward, analogous to game outcomes providing AlphaZero with learning feedback.

Walk-forward is not merely retrospective analysis, report generation or final candidate qualification. It is the feedback mechanism that closes the Selfplay learning loop.

The outcomes of Selfplay experiments must be evaluated through the existing walk-forward mechanism. Those results must be retained and consumed by subsequent learning and experimental decisions.

The essential relationship is:

Selfplay experiments → Walk-forward verifies and rewards → ML learns → Selfplay improves → Repeat.

Preserve the distinction between:

- Development walk-forward, which supplies Selfplay's experimental verification and learning rewards.
- TFM's existing independent qualification mechanism, which determines whether discoveries qualify for operational adoption.
- WATCHER, which applies qualified improvements under existing authority.

Do not design replacement reward, evaluation or qualification mechanisms. These capabilities already exist within TFM.

3. Master TODO integration

Update and cross-reference the existing requirements:

Existing row| Responsibility
B41| Autonomous Selfplay execution and subsequent plays consuming previous discoveries
B11| Selfplay and walk-forward integration
A3 / LL12| Candidate hit and rank verification
LL13| Retention of learned policy lineage
LL14| Learning-guided experimental proposals
LL8 / Chapter 14| Diagnostic-guided learning
Item 6| Integration of learning components
Item 7 / B203| Existing walk-forward qualification
B44| All four ML families
B169| Persistent distributed execution

Include any additional existing rows directly associated with these requirements.

B41 already requires a later play to use what an earlier play discovered.

B11 already records the approved Selfplay/walk-forward connection, including the December 9 decisions that the walk-forward driver calls Selfplay after each origin, the candidate comes from Selfplay at the previous origin, and learned policy lineage is retained.

Make these requirements explicit within the active M2 completion path rather than leaving them scattered across historical documents.

Preserve every existing requirement, prior decision, implementation and relevant test.

Do not create duplicate backlog entries or a second tracking system.

4. Required functional learning cycle

M2 must establish the following continuous cycle:

1. Execute Selfplay experiments using existing TFM mathematical search and ML mechanisms.
2. Generate predictions using the existing pipeline.
3. Verify experimental performance and obtain objective rewards through development walk-forward.
4. Persist experimental experience, outcomes, rewards, model diagnostics, learned knowledge and lineage.
5. Feed accumulated experience into the existing ML, optimization and proposal mechanisms.
6. Ensure subsequent experiments actually consume and build upon that accumulated learning.
7. Submit eligible discoveries through TFM's existing qualification mechanisms.
8. Apply qualified improvements through WATCHER under existing authority.
9. Continue the learning cycle across experiments, idle periods and restarts.

Retaining information is not equivalent to learning from it.

Distinguish between information that is:

- Extracted during an experiment.
- Persisted in experimental memory.
- Actually consumed by subsequent learning.
- Used to influence subsequent experiments.
- Qualified and transferred into operational TFM.

Demonstrate the actual producer-to-consumer connections.

Configuration optimization alone must not be mistaken for the complete cumulative ML learning capability.

Preserve existing independent evaluation boundaries, operational separation, checkpoint recovery, study continuation and resource hand-back requirements.

5. Revised parallel execution priorities

M1 — Operational TFM

Continue prioritizing functional completion of the autonomous learning loop:

- Complete current correction packages and implementation landings.
- Complete WATCHER integration.
- Complete existing qualification and application mechanisms.
- Complete ingestion, grading, release, retraining and prediction connections.
- Complete operational verification and activation.

M1 must not unnecessarily wait for M2.

M2 — Autonomous Selfplay and cumulative learning

Continue B169, B44, LL12/LL14 and existing runner integration.

Explicitly schedule the remaining connections between Selfplay, development walk-forward, cumulative experimental memory, ML learning and operational qualification.

Elevate this integration to an active M2 functional completion priority alongside B169.

Do not postpone learning integration until all distributed computing and performance improvements are complete. Where dependencies permit, integration must proceed independently.

P1–P4 — Parallel computational acceleration

These remain active priorities supporting both M1 and M2:

- P1: Concurrent training of all four model families.
- P2: Concurrent neural-network folds.
- P3: Dual-GPU utilization through existing resource allocation mechanisms.
- P4: Multicore tree-training optimization based on measured performance.

Preserve all existing training-equivalence, performance, diagnostic, resource-management and observation requirements.

P1 and P2 must remain active and must not silently return to parked status.

Do not unnecessarily block functional learning integration on computational acceleration, or postpone acceleration until M1 and M2 are complete.

The Selfplay/walk-forward integration belongs within M2. It is not a separate P5 computational optimization project.

6. Functional completion criteria

M2 is not operationally complete merely because Selfplay can execute experiments autonomously.

Completion requires demonstration that:

- Selfplay executes experiments.
- Walk-forward verifies and rewards those experiments.
- Experimental knowledge and rewards persist.
- Subsequent learning actually consumes that accumulated experience.
- Subsequent experiments use the acquired knowledge.
- Eligible discoveries reach the existing TFM qualification mechanism.
- Qualified improvements can be applied to operational TFM.
- The cycle continues autonomously under existing resource and operational requirements.

Distinguish engineering completion, demonstrated cumulative learning and demonstrated predictive effectiveness. Do not claim one merely because another has been established.

7. Required response from Alpha

Provide:

1. The updated master TODO mapping.
2. The updated M1/M2 and P1–P4 parallel execution plan.
3. Current implementation status of the existing Selfplay/walk-forward connections.
4. The actual remaining integration dependencies.
5. Current agent assignments and the next actionable tasks.
6. Which integration tasks can proceed concurrently without interfering with existing M1, M2, P1 or P2 work.

Inspect existing implementations, branches, worktrees, plans and evidence before assigning development work.

Reuse before building.

Do not commission another comprehensive audit, duplicate learning architecture, new reward system, new qualification system or unnecessary administrative framework.

The documentation and prioritization update is authorized. Existing implementation, testing, hardware, landing and activation authorization boundaries remain unchanged.

The objective is functional completion, integration, operation and cumulative learning.

Selfplay experiments. Walk-forward verifies and rewards. ML learns. Selfplay repeats. TFM benefits.