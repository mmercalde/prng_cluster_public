# TEAM BETA → TEAM ALPHA
## TFM v1.4a — Parallel Execution Workflow and Role Layout (deployment reconciliation)

**Date:** December 23, 2026 (PST)  
**Companion document:** `TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`  
**Basis:** Original v1.4 workflow; Alpha's 7:13–7:19 PM deployment and workload snapshot, December 23, 2026 PST; consolidated M1 necessity review. This revision replaces the earlier workflow document, not the organizational structure.  
**Disposition:** Proposed operating layout for Michael's approval. Apply to existing sessions and records, not a new management system. No new production, host, repository-write or hardware authority is granted.

---

## 1. Objective

Use the existing development organization to finish TFM, not to maximize the number of assignments in progress.

The companion v1.4 document specifies **what remains to be completed**. This document specifies **who owns each part of the workflow and how necessary work moves to operational completion**.

Retain the four existing Alpha roles. Do not add a supervisor, fifth management session, separate orchestrator, new dashboard or another review stage. Keep the existing four engineering tracks and M1/M2 priorities. M1 does not wait for M2.

The central change: give completion, integration and acceptance capacity priority over starting additional packages. An unused agent slot is not a defect when no necessary, independent assignment is ready.

## 2. Organizational layout

```mermaid
flowchart TD
    O[Michael — owner and final authority]
    A[Alpha Advisor — single owner contact and priorities]
    L[Lead — implementation, attacks and review relays]
    F[Finisher — proof, integration staging and landing preparation]
    R[Launcher — scheduling and resource allocation]
    W[Claude / Codex / Gemini workers]
    B[Team Beta — independent review]
    Q[Existing M1 table and execution board]
    O <--> A
    A --> L
    A --> F
    A --> R
    L --> W
    R --> W
    L <--> B
    L --> F
    R --> F
    L --> Q
    F --> Q
    R --> Q
    Q --> A
    F --> A
```

The diagram represents responsibilities, not a new messaging or software implementation. Existing session-to-session orders and reporting channels remain in use. Michael continues to receive the consolidated report from the Advisor, not four separate reports.

## 3. Role responsibilities

| Role | Primary responsibility | Delivers | Does not do |
|---|---|---|---|
| **Michael** | Own architecture, priorities, authority and operational decisions | Decisions and explicitly authorized actions | Routine coordination that the Advisor can resolve under existing delegation |
| **Advisor** | Decide which necessary work should proceed and in what order | Scoped orders, resolved dependencies, one consolidated owner report | Run terminals, agents, commits, pushes or landings; invent new requirements |
| **Lead** | Own technical execution and independent review coordination | Reviewed implementation packages, clear technical dispositions, canonical repository records | Duplicate Finisher proofs, compete with its staging, or exceed delegated authority |
| **Finisher** | Turn reviewed work into verified, ready-to-land changes | Proof records, staging, precise owner landing commands, post-land verification | Redesign features, launch independent implementation efforts, or execute landings |
| **Launcher** | Allocate existing compute and agent slots to ready work | Actual launches, resource-safe scheduling, Kamrui proof support | Invent work to fill slots, change technical scope, or override host limits |
| **Team Beta** | Independent necessity, architectural-fit, correctness and evidence review | Specific objections, suggestions and dispositions | Introduce binding requirements or replace owner authority; duplicate existing review without cause |

### Advisor — owner intent and completion priorities

- Remain Michael's single point of contact. Continue using `claude/ADVISOR_TO_LEAD.md` and existing owner-ruling records.
- Prioritize the necessary operational gaps in the existing M1 table. Apply the v1.4 necessity dispositions and maintain the hold on unresolved excess work.
- Before a new assignment is issued, require the brief to identify the governing owner requirement, existing equivalent, exact gap and minimum sufficient action. Use the already-agreed two opening lines in briefs; no new approval form.
- Resolve ordinary execution questions under existing delegation. Bring Michael only decisions reserved to him, including new gates, waits, authority mechanisms, definitions of success, scope changes requiring approval and costly or irreversible actions. State any added time in days or draws in plain language.
- Pass owner commands intact, with the machine, working directory and prerequisites. Never present a stale command as ready.
- Derive the consolidated update from the existing board and master records. Do not independently reconstruct them each cycle.

### Lead — technical ownership and review

- Retain responsibility for technical scope, build/fix/attack coordination, Gemini's guarded builder route, and Beta/Gemini review relays as already authorized.
- Issue narrow implementation briefs. One implementation owner per shared component or file family. If two requirements touch the same seam, consolidate the implementation or explicitly order the patches.
- Prefer reuse, configuration and integration. Send actual residual defects to a builder, not a broad mandate to improve a subsystem.
- Keep independent attacks separate from the implementation author. Preserve the existing review classifications, fix-or-limit decisions and proof obligations; do not silently downgrade an outstanding blocker.
- Send reviewed, complete packages directly to the Finisher with the existing evidence and scope. Avoid another review of the same bytes unless required by a ruling, changed scope or demonstrated defect.
- Keep the canonical owner-ruling and master TODO records, and existing repository forwarding after landings. Coordinate with the Finisher so a landing-specific TODO edit is not independently rewritten.
- Prepare any required review-record landing command through the existing procedure. Do not commit, push, land, start a pipeline or contact hardware without the established authority.

### Finisher — completion and integration throughput

- Own the landing-ready queue, scratch staging, base/new proofs, landing-specific TODO changes, dry-run/ignore/conflict-marker/tree checks, and owner commands.
- Finish the highest-value necessary package that is actually ready, especially one whose landing unblocks multiple assignments. Preserve mandatory landing order and existing proof/relay rules.
- Use the existing measured targeted/full proof policy. A BASE failure is not automatically proof of equivalence: confirm the required assertions were reached on both sides. Retain named limits and incomplete results accurately.
- Coordinate the VM101 portion of proofs with the Launcher, which supplies the authorized Kamrui portion. Keep the existing one-file-at-a-time and machine-specific restrictions where they apply; no new blanket parallelism or proof limits.
- Report one actionable state: proof running, blocked with exact reason, ready for owner command, or landed and verified. A reviewed patch is not a landed capability.
- Present Michael the exact authorized landing commands only after checks are complete and the host is clear. Do not combine unrelated packages merely to save owner commands; batch only if the existing rules and evidence permit it.
- Byte-check the actual landing, retain required evidence and clean scratch files only under existing preservation and retirement authority. Never infer permission to remove unique verification evidence.

### Launcher — ready-work scheduling, not slot filling

- Maintain the existing job count and machine-capacity view. Use the latest owner-authorized memory, CPU, concurrency, isolation and Gemini rules; do not infer new quotas from the number of sessions.
- Assign free places to necessary **ready** work in the M1-first order below. Coordinate Claude and Codex launches with the Lead so there is one launch owner per job and no duplicate launch.
- Reserve capacity for attacks, proofs and integration when those are the actual bottleneck. A builder is not automatically the highest-value use of a free slot.
- Keep VM101 proof windows and the applicable Gemini restrictions intact. The Launcher owns the Kamrui proof scheduling already assigned to it.
- If nothing independent and necessary is ready, leave the slot empty or perform already-authorized M2 work under the existing priority rule. Do not start held, redundant, nonblocking or speculative work merely to show utilization.
- Report jobs waiting on dependencies separately from jobs waiting on resources. If a resource limit blocks a critical-path job, identify the exact constraint to the Advisor rather than inventing a workaround.

## 4. The work-to-completion flow

```text
Existing M1 requirement / owner ruling
                |
      Advisor: necessity + reuse + priority
                |
        Is the next action ready?
          /                  \
        no                    yes
 record actual dependency     |
                         Lead: scoped assignment
                              |
                      Launcher: reserve capacity
                              |
                 reuse / configure / integrate / fix / build
                              |
                    existing required attack / review
                              |
                  Finisher: proof and landing preparation
                              |
                    Advisor: exact owner command
                              |
                    Michael: authorized landing
                              |
                Finisher: verify; Lead: forward/update
                              |
           existing authorized configuration / acceptance
                              |
                    operational blocker eliminated
```

Not every item traverses every step. A setting, existing acceptance run or owner decision must not be sent through a new code-build cycle. A code change still follows its existing required verification route. A landed-but-disabled component remains unaccepted until its applicable authorization and operational evidence are satisfied.

### Handoff rule — use the existing package and board

The originating role updates the existing job entry and passes the information already available:

| Handoff | Minimum information |
|---|---|
| Advisor → Lead | Existing item ID, authority, exact gap, minimum action, blocking dependency |
| Lead → Launcher | Ready brief, base SHA, worktree/file ownership, required resources, next action |
| Builder/attack → Lead | Package location and identity, result, actual defects or limits, existing evidence |
| Lead → Finisher | Reviewed package identity, landing order, proof scope, unresolved limitations and approvals |
| Finisher → Advisor | Exact ready command or exact blocker; proof/staging identity |
| Owner landing → Finisher/Lead | Actual landed SHA, verification, forwarding and existing row update |

These are handoff contents, not new files, forms or approval steps. Reuse existing evidence references instead of copying full reports into several sessions.

## 5. Allocation order for available resources

Choose the highest-impact **ready** action under existing dependencies, not simply the oldest task or the first category below. All independent actions may proceed concurrently.

1. **Finish necessary work already near completion.** Proofs, reviews, refits and landings that clear dependencies (for example, B161's pending proof and the B109 activation chain in the reported board).
2. **Connect and configure existing functionality.** Dataset authority, existing decision paths, practice integration, scored-survivor settings and applicable deployment work.
3. **Correct demonstrated operational defects.** Narrow fixes for actual failure cases, including the outstanding B109/B137 and input/evidence consistency requirements.
4. **Execute existing acceptance and activation obligations.** Do not confuse readiness to run with owner authorization to run.
5. **Build the genuinely missing minimum.** Only where the necessity check establishes that the existing system cannot satisfy an authorized requirement.
6. **Advance existing M2 work** where M1 does not need the available slot, subject to the established owner rules.

The list is not a serial phase plan. Ingestion, WATCHER recovery, learning feedback, prediction integrity, deployment and practice integration can continue in parallel. Avoid competing edits and respect the companion handoff's specific holds, dependencies and existing acceptance obligations.

## 6. Prevent the completion queue from becoming the bottleneck

Use the existing board to distinguish ready-to-build, building, awaiting independent attack/review, awaiting proof, ready for owner landing, landed, awaiting activation and operationally accepted. These may be represented by the board's existing equivalent states; no status-system redesign is requested.

At each existing coordination check, the Advisor, Lead, Finisher and Launcher should identify the **actual constraint**:

| Observed situation | Response |
|---|---|
| Reviewed packages waiting for proof | Give available compatible capacity to the existing proof queue rather than launch more builders. |
| Packages waiting for a review relay | Send the highest-priority eligible review under existing relay rules; do not start overlapping packages. |
| Proofs complete, owner landing pending | Advisor presents the exact ready command and prerequisites; continue independent work. |
| Several jobs share one file family | Assign one owner or sequence the patches; do not create a preventable merge queue. |
| No ready M1 job due to dependency | Complete the dependency if authorized; otherwise advance eligible M2 or leave capacity available. |
| A proposed change duplicates landed functionality | Stop the excess work, retain its evidence, and apply the approved reuse disposition. |

Do not presume that the Lead or Finisher is currently overloaded: that was Beta's structural hypothesis, not measured fact. Use actual waiting reasons on the existing board to decide where to allocate resources. No fixed new work-in-progress caps, reporting cadence, test shortcuts or agent quotas are proposed.

## 6a. Actual deployment and bottleneck corrections — December 23, 7:19 PM snapshot

This section reconciles the workflow with reported deployment facts and supersedes any earlier assumption about current workloads. The snapshot is not a live host inspection. It does not authorize changes to the existing resource rules.

| Location | Existing allocation and constraints | Completion-oriented use |
|---|---|---|
| Anthropic cloud | Advisor; project documents only; no terminal | Issue scoped orders and owner decisions through the existing channel; no launch or terminal work |
| VM101 (Zeus) | Lead, Launcher, Finisher; 22 cores / 22 GB reported; two document-only worker places; one proof under 8 GB cap; Gemini and proof/landing activities conflict | Prioritize current necessary proofs and landing preparation; use document-only agents for ready briefs, package/identity comparison and records; no repository execution by those agents |
| Kamrui | Six places shared by independent Claude attacks and proof work; 4 GB cap/job, no swap, 8 GB available before new start; solar and market services coexist | Give necessary attacks and the proof queue priority; no launch that exceeds actual memory admission rules; do not treat six places as six guaranteed simultaneous maximum-memory jobs |
| SER8 | Five Codex clone places; proof lane two jobs at 6 GB each, 6 GB kept free; reported ~18 GB available at snapshot | Finish small scoped builds only when there is downstream review capacity; use compatible existing proof lane and read-only integration work; no assumption that five builders plus two proof jobs are simultaneously admissible |
| VM101 Gemini gate | One job at a time; 120,000-byte prompt limit; owner sudo for builder; no overlap with active proof | Use existing authorized windows; do not start a builder that displaces a necessary landing proof |
| Rigs and other GPUs | Rigs unavailable for TFM while owner works on them; second 3080 Ti and 1660 Ti not configured | No new GPU allocation, rig contact, configuration, or installation. CPU-side completion can continue. |

Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue.

### A. Make stop and hold orders reliable with the existing channel

Five launches occurred before the latest stop instruction was read, including a held item 47. This is a real admission-control problem, not a reason to create another orchestrator.

Proposed operating convention for owner approval as part of this workflow: before **every** new launch, the responsible Lead or Launcher reads the complete current `claude/ADVISOR_TO_LEAD.md` (not merely the newest heading), checks applicable holds, and records acknowledgment of the latest relevant order identifier or timestamp on its existing board. If the order source is inaccessible, stale/ambiguous, or the job's scope conflicts with a hold, do not admit the job until clarified. On receiving a stop, identify affected running jobs, acknowledge promptly, stop those specifically ordered stopped by the existing authorized procedure, preserve their evidence, and do not launch successors. No promise of instantaneous propagation through project docs; for an urgent stop the owner can use an already available direct session interface. Do not kill unrelated jobs or invent a new messaging service.

Lead and Launcher coordinate one launch owner per item and patch, using the same current board and orders. A slot left idle because the order is unclear is preferable to violating the hold. Existing authorized work not covered by the hold continues.

### B. Schedule attacks first when the attack queue is the constraint

Alpha reports Codex builds in 5–10 minutes, independent attacks in 20–75 minutes, and 23 builds today. This indicates an attack-capacity mismatch, not a measured optimal worker count. Do not add more packages to that queue simply because five Codex places are empty. Use existing free Kamrui capacity for ready M1 attacks and proofs first. Order the queue by dependencies unlocked, not by number of tests, age alone, or preference for a particular provider. Assign a downstream attack/review destination before starting more code in a shared component family. No fixed new WIP limit; use actual waiting reasons and existing board.

The 4 GB cap has killed one file twice. Do not repeat identical runs indefinitely or raise the cap by fiat. Record the resource failure as incomplete, not a passing comparison. First use the authorized existing VM101 or SER8 proof lane if the test is compatible; re-run BASE and NEW on the same compatible environment. Where the actual *attack* cannot run under existing limits, ask Michael once for a specific resource-safe alternative. If the attack queue remains the bottleneck after ordinary scheduling, the existing SER8 capacity is a candidate for a narrowly authorized Claude-attack pilot, **not a deployment instruction**: first establish whether the current launcher supports it, its isolation and resource budget, and whether it would displace proofs or user workloads. No installation, migration or new service without approval. Do not make this pilot a prerequisite to M1.

### C. Protect the single VM101 completion lane from avoidable base churn

Alpha reports B161 has waited since 2:52 PM and has been re-pinned four times while review-record landings advanced main. This is the observed throughput constraint, not evidence that the Finisher is at fault.

Finish B161's necessary comparison and landing checks before consuming VM101 on unrelated Gemini work. While a proof runs, Lead can prepare independent review records and next reviewed packages without changing the proof base. Coordinate an existing proof/landing window so Michael receives a current ready command as soon as the existing proof clears. **Ask Michael for one narrow decision if current rules do not already allow it:** may unrelated review-record-only landings wait until the active code proof/landing completes, or be grouped when their existing evidence and landing rules permit? No unauthorized batching, skip, or proof reuse. Where main changes, preserve the current base-SHA rules; any reuse across a docs-only change must be explicitly allowed by those rules, with the relevant code/test and evidence identities checked. Otherwise refit/re-prove as required. Never call changed bytes reviewed because the commit was documentation-labelled.

Kamrui environment differences are not automatically code defects. Classify a result as environment/setup, known baseline failure, genuine differential failure, or incomplete, using existing proof records. Compare both trees on the same machine and ensure assertions actually execute; move an unsuitable comparison to an authorized compatible lane rather than re-run a known setup failure repeatedly. SER8's existing proof lane can be used for compatible CPU proofs under current rules; do not move VM101-specific evidence elsewhere and call it equivalent.

### D. Daily board and file-transfer discipline

Use the existing three boards and owner orders file. Record exact queue state and blockers: waiting attack, review, proof, owner command or dependency. No extra dashboard or periodic report. Reuse package paths, hashes, and evidence references instead of repeatedly re-entering whole documents; when the project-doc channel cannot transfer an exact file, flag the limitation and use the existing owner-approved transfer route with an identity check. Do not assume a new connector or shared mount exists.

The owner remains the execution point for landings, sudo, first real reads, hardware, activation and installation. Do not increase the owner's workload through unrelated record-only commands while a critical package waits, where the current rules permit coordination. This does not delegate any additional authority.

## 7. One authoritative report, no duplicated administration

The master TODO remains the authoritative requirement inventory. The existing M1 table and execution board represent operational priority and current execution. Owner rulings remain authoritative for scope and permission. They serve different purposes; do not replace them with another document or maintain independent copies of the same status.

- Lead owns canonical technical status and requirement references.
- Finisher supplies proof/landing status and the coordinated landing-specific record edit.
- Launcher supplies actual job/resource status.
- Advisor resolves priority and presents the single consolidated report to Michael.

The next report should answer: what operational blocker was eliminated; what remains in the necessary critical path; which packages are ready for proof or owner landing; what is waiting and why; what next action each available agent can execute; and what owner decision is actually required.

Distinguish routine practice operation, complete autonomous practice learning, live operation and M2. Do not invent new acceptance thresholds or report a percentage complete from the M1 item count. A cancelled duplicate reduces work; it is not evidence that a capability has passed operational acceptance.

## 8. Immediate application

- Apply this workflow to the existing sessions without restarting them or suspending productive authorized jobs.
- Use the companion v1.4 handoff for specific item dispositions, workstream ownership and the current execution board. Its narrow unresolved checks and declared-test cleanup still apply; this document does not release holds independently.
- Advisor identifies the next ready M1 work; Lead and Launcher coordinate its actual execution; Finisher moves existing reviewed packages to completion. No new general review team or strategy discussion is required.
- Preserve all existing verification and authorization requirements, including any applicable GPU parity, host access, rig power, installation, real web reads, production execution, repository landings and switch-on controls. Michael retains final authority.

---

**BETA DISPOSITION: KEEP THE FOUR ROLES. REBALANCE AVAILABLE CAPACITY TOWARD INTEGRATION, PROOF, LANDING AND OPERATIONAL ACCEPTANCE.**

**The goal is not to keep every agent busy. The goal is to get TFM working as designed.**

**NOTHING GETS OMITTED does not mean EVERYTHING MUST BE BUILT.**

*Review boundary: this layout is based on Alpha's supplied role descriptions and the agreed v1.4 strategy, including the reported attack durations, base re-pins and order-channel delay; not direct observation of sessions, an independent benchmark or a new repository/runtime audit. The proposed division clarifies existing responsibilities; it does not grant additional authority or require new tooling.*
