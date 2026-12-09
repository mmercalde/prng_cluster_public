# TFM  Continuous Learning Loop

**Architecture overview  Version 1.0 (draft)  2026-11-28**  
**Prepared by:** Team Beta for owner and Team Alpha review.  
**Suggested repository destination:** `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`  
**Purpose:** A one-screen orientation for human and agent sessions. This is an explanatory companion to the canonical system map, not a replacement for governing documents, a new contract, or an implementation authorization.

## Prior record and source basis

This overview consolidates existing design intent, not new research findings. Targeted reads of the public repository `main` included `AGENTS.md` 14; `CLAUDE.md` lines 4373; `docs/PROJECT_FILE_CATALOG.md` (system-map and behavior-model entries); `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md` 17; `docs/PIPELINE_BEHAVIOUR_MODEL.md` 1.3; `docs/TB_UPDATE_SELFPLAY_REFRAMING_2026-07-28.md`; the November 24 amendment to `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`; and `docs/TODO_CONSOLIDATED.md` lines 132133. Recent public commit history was checked, with `5c0e8d2` the newest result returned. Step 0's planned changes are recorded at `18e4347`, with prior evidence at `f0d99df`.

**ALREADY RECORDED:** the owner-defined learning loop, the separate discovery role of Selfplay, the historical walk-forward gate, Step 0's passive role, and the November 28 repair and switch plan. **NEW:** presentation only  diagram and compact responsibility table. **CHANGES A RULING:** none proposed.

**Scope limitations:** targeted documentation reads, not a fresh exhaustive governance search or a code review. Private repository, VM101 worktree and runtime artifacts, ser8 archives, and the owner-intent project file not present in the public repository were not searched for this overview. No claim of current end-to-end execution is made. No repository files were modified.

## 1. The purpose and yardstick

Triangulated Functional Mimicry (TFM) is a white-hat research system for functional mimicry of PRNG surface output. It is not seed recovery or state reconstruction. The sieve deliberately retains a population of bidirectional survivors; scoring and learning determine how to rank them, and the survivors vote into prediction pools.

**The yardstick is whether pools of size `k` hit more often than `k/1000` on draws the sieve never saw.** The goal is improvement over that baseline, not 100% prediction. One window searched and trained once is a frozen pass, not a measurement of the continuous learning loop.

## 2. Architecture in one screen

The following diagram depicts **owner-intended architecture**, including planned TRSE integration. Solid arrows show conceptual data/control flow, not proof of production wiring; dashed arrows mark conditional or optional actions. WATCHER orchestrates authorized execution throughout the pipeline, not merely at its end.

```mermaid
flowchart TD
    D[Draw history] --> S0[Step 0 - TRSE<br/>Temporal regime intelligence]
    D --> S1[Step 1 - Window Optimizer / RANGE-MINER<br/>Search configurations and retain survivors]
    S0 -. Optional regime context .-> S1
    S1 --> S2[Step 2 - Scorer Meta-Optimizer<br/>Tune scoring configuration]
    S2 --> S3[Step 3 - Full Scoring<br/>Extract and score survivor heuristics]
    S3 --> S4[Step 4 - ML Meta-Optimizer<br/>Configure model learning]
    S4 --> S5[Step 5 - Anti-Overfit Training<br/>Learn which survivors to trust]
    S3 --> S5
    S5 --> S6[Step 6 - Prediction Generator<br/>Survivors vote into pools]
    S6 --> C13[Chapter 13 - Live Feedback<br/>Grade each new draw]
    C13 -. Routine learning when authorized .-> S3
    C13 -. Regime change: renewed search when authorized .-> S1
    C13 -. Planned optional TRSE refresh .-> S0
    S5 -. Training diagnostics / why-report .-> C14[Chapter 14 - Why-Report<br/>Understand model and heuristic behavior]
    subgraph Discovery[Separate historical discovery path]
        H[Permitted historical draws] --> SP[Selfplay in TFM idle time<br/>Explore and report candidates]
        SP --> WF[Walk-forward gate<br/>Reserved historical draws vs active settings]
        R[Reserved back draws] --> WF
    end
    WF --> A[Authorized candidate decision<br/>Human approval for now]
    A --> W[WATCHER<br/>Apply authorized changes]
    W -. Governed pipeline dispatch .-> S1
    classDef context fill:#e3f4ef,stroke:#0f766e,color:#12352f;
    classDef learning fill:#ede9fe,stroke:#7c3aed,color:#30205b;
    classDef governance fill:#e8eef7,stroke:#475569,color:#1e293b;
    class S0 context;
    class S4,S5,SP,WF learning;
    class C13,C14,A,W governance;
```

Plain-text equivalent (also readable by agents and non-Mermaid viewers):

```text
Draw history
  |-- Step 0: regime context (optional) --+
  +-------------------------------------v
  Step 1: Window Optimizer / RANGE-MINER
    -> Step 2: scoring configuration
    -> Step 3: survivor scores and features
    -> Step 4: ML configuration
    -> Step 5: model learning  ----> Chapter 14: why-report
    -> Step 6: prediction pools
    -> Chapter 13: grade new draws
         |-- routine learning: Steps 3 -> 5 -> 6
         +-- regime change: new window search (Steps 1-3), then learn/predict
             [optional Step 0 refresh is planned]

Separate discovery path:
  permitted historical draws -> Selfplay (TFM idle time) -> candidate report
  reserved historical draws  -> walk-forward gate <- candidate report
  passing candidate -> authorized decision / human approval -> WATCHER

WATCHER orchestrates all authorized pipeline actions.
```

## 3. Functions and responsibilities

| Component | Fundamental question | Responsibility |
|---|---|---|
| Step 0  TRSE | What temporal conditions are we operating under? | Characterize the temporal environment and provide regime context; no separate predictive metric. |
| Step 1  Window Optimizer / RANGE-MINER | What survives under selected search conditions? | Optimize window/search configurations; execute the bidirectional sieve across the configured seed interval and retain survivors. |
| Step 2  Scorer Meta-Optimizer | How should survivors be scored? | Optimize the scoring configuration used by full scoring. |
| Step 3  Full Scoring | What characteristics do survivors possess? | Extract mathematical/statistical heuristics and compute survivor scores and features. |
| Step 4  ML Meta-Optimizer | How should the learning models be configured? | Select model-learning configuration. |
| Step 5  Anti-Overfit Training | Which survivors and heuristics should we trust? | Train trees and the neural network using anti-overfit controls. |
| Step 6  Prediction Generator | What do survivors collectively predict? | Rank and combine survivor votes into prediction pools. |
| Chapter 13  Live Feedback | Are predictions working? Is performance deteriorating? | Grade each new draw, monitor results, identify adaptation needs and govern decisions. |
| Chapter 14  Why-Report | Why is a model learning or not learning? | Diagnose training, model and heuristic behavior. Poor model health calls for a why-report, not automatic removal of the family. |
| Selfplay | What alternative settings or windows of opportunity can be discovered? | In TFM idle time (around the draw times), replay permitted history, explore and report candidates; do not change main code or active settings. |
| Walk-forward gate | Does a candidate improve on current settings? | Evaluate on historical draws reserved from Selfplay, without future information reaching the sieve or training. |
| WATCHER | When and how should authorized work execute? | Orchestrate components and apply authorized settings within existing policy and owner authority. |

Step numbering follows the executable map in `PIPELINE_BEHAVIOUR_MODEL.md` 1.3. RANGE-MINER is the Step 1 execution backend, not a separate numbered learning step. Its exhaustive capability applies to seed coverage within the configured search; it does not exhaust the space of all window, offset, skip, threshold and session configurations.

## 4. Three complementary feedback paths

| Path | Purpose |
|---|---|
| Routine learning | New draws feed the authorized Steps 3, 5 and 6 path. Chapter 13 grades outcomes; Chapter 14 diagnoses learning behavior. |
| Regime adaptation | When what was working deteriorates, the intended response is a renewed window search and heuristic extraction (Steps 13), followed by downstream learning and prediction, not endless training on the old window. An optional Step 0 recomputation is planned under Item 6. |
| Ongoing discovery (TFM idle time) | Selfplay reports discoveries from permitted historical data; the existing walk-forward gate evaluates candidates on reserved back draws against active settings; WATCHER applies authorized changes. |

Selfplay is a discovery front-end to TFM's learning loop, not a second replacement learning system. Selfplay may use hits on its permitted historical draws as rewards, but it must not consume live outcomes or gate-reserved draws. Chapter 13 retains live grading. Human approval is required for changes under the current owner intent.

## 5. Step 0: role and planned integration

**Step 0 supplies intelligence. RANGE-MINER supplies search capability. The learning loop determines the predictive value of the resulting configuration.**

Step 0's multi-scale analysis provides context for the window search. Full seed-space coverage does not make this context redundant; it also does not prove that regime guidance is predictive. TRSE must be functionally correct and its context must be traceable. It does not require its own independent hit-rate metric, evaluation system or promotion gate.

The November 28 plan is recorded in `TODO_CONSOLIDATED.md:132-133` (commit `18e4347`). Its status is planned, not implementation certification:

- F1: remove the three unsupported keys from **Step 0's manifest only**, retaining its output and Step 1's separate context input.
- F2/F3: establish independent freshness by input identity and cutoff, preserve confirmed-window history, repair the write-back logger. F1 must not land without F3.
- Item 6: two independent switches preserving existing behavior by default: optional fresh TRSE analysis before an approved regime rerun, and optional disabling of Rule A's window cap across both paths.
- Preserve Rules B/C as advisory and Step 0's optional failure behavior; F6 stays open. Record settings, context identity, effective bounds and search identity for downstream evaluation.

The owner direction to allow any valid window is accommodated by the planned cap switch, without bypassing legitimate search geometry constraints or established governance. No new launch or promotion authority is created by a TRSE switch.

## 6. Governing references and maintenance

| Source (repository-relative) | Use |
|---|---|
| `CLAUDE.md`  The learning loop (2026-11-24) | Owner's definition of intended architecture |
| `AGENTS.md`  14 | Yardstick, review and owner authority |
| `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`  November 24 amendment | Governs Selfplay and promotion over older contract wording |
| `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md` | Existing canonical system-map reference and historical technical detail |
| `docs/PIPELINE_BEHAVIOUR_MODEL.md`  1.3 and Step 0 section | Executable numbering, data flow and documented implementation behavior |
| `docs/TB_UPDATE_SELFPLAY_REFRAMING_2026-07-28.md` | Discovery front-end framing |
| `docs/TODO_CONSOLIDATED.md`  Step 0 repair and switch rows | Tracked work; consult current state before claiming completion |
| `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md` | Alpha's detailed evidence and prior record |

Where older documents differ from later owner rulings, the owner rulings govern. The overview should be updated when the owner changes the intended architecture; detailed operational status belongs in the maintained behavior model, TODO and evidence records, not an independently maintained duplicate status table.

**Suggested placement:** the same Markdown file in ChatGPT's TFM project files and the repository `docs/` directory. Have Alpha reconcile it with the canonical map and catalog, then have the owner decide whether to add short links from `AGENTS.md` and `CLAUDE.md`. Do not treat this draft as a superseding contract or a permission to change execution behavior.
