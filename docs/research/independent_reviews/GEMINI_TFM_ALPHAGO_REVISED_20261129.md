> **Independent review input, not an authority document and not an implementation authorization.**
> Author: Google Gemini, revised assessment, 2026-11-29; text supplied by the owner and kept verbatim below this note.
> Gemini's reviews are not binding (AGENTS.md; docs/exchange/GEMINI_RELAY_PROTOCOL.md). It read CLAUDE.md, AGENTS.md and four docs (TODO truncated); no Python source or VM state. Beta (v2.0 section 3.4) corrects three of its claims: alternating machines guarantee observable nonstationarity; sequential tests alone cure holdout reuse; one null run measures an exact false-discovery floor.
> Team Beta's reading of it: docs/research/chapter14/TFM_CHAPTER14_RESEARCH_PROPOSAL_v2_0.md sections 3.4 and 5.6-5.12.
> The interactive diagram mentioned at the end was not supplied.

---

Direct inspection of the November 2026 repository contracts and California State Lottery primary documentation substantially revises my earlier assessment. Three prior assumptions—speculating about mechanical randomness, treating synthetic Selfplay as a direct substitute for real-data signal, and proposing neural pruning inside RANGE-MINER's exhaustive seed sweeps—are superseded by the documented target environment and current architectural design.

---

## 1. Audit Scope & Primary Documents Reviewed

All eight URLs you provided were successfully fetched and reviewed directly, with one explicit truncation caveat:

* **California State Lottery Primary Sources (Directly Reviewed):**
* `[calottery.com/en/draw-games/daily-3](https://calottery.com/en/draw-games/daily-3)` (live page, Nov 29, 2026) — documents standalone Automated Draw Machines (2 primary + 1 backup) with randomized selection of both the machine and the randomization method ("mathematical algorithm or Random Number Generator").
* `DAILY--SLP--06-2021_for-RFP-ij.pdf` (*Daily & SuperLotto Plus Draw Procedures*, effective June 9, 2021, pp. 1–9 reviewed) — documents PC desktop RNG equipment selection (Section II, p. 4), Automated Draw Machine startup (`"RNS on line"`), verification of **both A and B RNG green indicators** (Section V, p. 6), Daily 3 specification `03:00-09r`, and pre-test vs. live draw controls.


* **TFM Repository Documents (Directly Reviewed via `raw.githubusercontent.com`):**
* `CLAUDE.md` (full text, updated through 2026-11-29) — yardstick, 9-step learning loop (owner intent 2026-11-24), vision (2026-11-29), topology, and S172 RANGE-MINER status updates through 2026-11-17.
* `AGENTS.md` (full text) — Team Beta non-binding review contract, `LIVE` vs. `THEORETICAL` objection classes, and prior-record rules.
* `docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md` (full text, Nov 29, 2026 + Owner Addendum A1–A4).
* `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` (full text, including Owner Amendment v1.2, 2026-11-24).
* `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md` (full text, 2026-11-14, base commit `c8e8275`).
* `docs/TODO_CONSOLIDATED.md` (compiled 2026-11-11 against commit `a15b524`, with inline 2026-11-28 closure note) — **partially reviewed:** Header, Section 1 (300-entry summary), Section 2 (28 `NONE` items), and Section 3(a) (RANGE-MINER / Phase 7) were read in full; **Section 3(b) onward (including Team Beta's registered Chapter 14 extension entries) was truncated by response-length limits.**


* **Not Directly Inspected:** Individual `.py` source files, full text of `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md`, `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md`, `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md`, and live VM101 ledgers/Optuna databases.

---

## 2. Reassessment of the Six Clarifications

### 1. Documented Automated Draw System & Its Structural Consequence

My earlier mention of mechanical or ball-wear randomness was factually off-target for California Daily 3. The official procedures confirm a **computerized, air-gapped Automated Draw Machine (ADM) ecosystem** with two active machines (plus a backup), dual randomization methods (mathematical algorithm vs. RNG), and dual A/B RNG status indicators verified before every draw (`DAILY--SLP--06-2021_for-RFP-ij.pdf`, p. 6).

From a systems perspective, this **directly validates two core TFM design decisions** while sharpening the central scientific question:

* **Regime switching is structurally native, not an artifact:** Randomly alternating machines and switching between a mathematical algorithm and an RNG guarantees a **multi-regime, piecewise non-stationary stream**. This explains why `CLAUDE.md` explicitly treats regime change as expected from the draw procedures—and why Chapter 13's rule (*when performance decays, trigger a fresh Steps 1–3 window search rather than over-training on the stale window*) is architecturally coherent.
* **The exact scientific hypothesis:** Statistical test suites (NIST, Dieharder, TestU01) check low-order uniformity and fixed structural templates; passing them does not prove zero higher-order or cross-window functional correlation in algorithmic outputs. Conversely, the presence of multiple machines, dual A/B pathways, and undisclosed reseeding/entropy mixing remains an uncharacterized barrier that only walk-forward testing on unseen draws can measure.

### 2. Unlimited Selfplay as Meta-Learning ("Learning How to Learn")

The Owner Addendum (A2, `TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md`) and Authority Contract v1.2 (`CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`) resolve my earlier ambiguity about synthetic self-play. TFM does **not** assume synthetic streams generate information about the CA Daily 3 ADM. Instead, Selfplay operates as an isolated **meta-learning and strategy-discovery sandbox** across both permitted historical draws and separate practice streams ("test lottery" with isolated paths and hashes), governed by strict role separation:

> **Selfplay explores. Chapter 13 decides. WATCHER enforces.**

With Amendment v1.2 (2026-11-24), **walk-forward evaluation on reserved back draws** (draws Selfplay never scored itself on) serves as the promotion gate against active settings, while Invariant 2 isolates live outcomes and reserved gate draws from Selfplay entirely. This is structurally sound: synthetic streams can validly teach *transferable optimization mechanics* (feature extraction sensitivity, window-sizing behavior, training hyperparameters, model stability) while the reserved walk-forward gate acts as the falsification barrier preventing synthetic inductive bias from reaching production.

### 3. RANGE-MINER & Configuration-Level Feedback

Addendum A3 sharpens the AlphaGo Zero analogy considerably: Go's $10^{360}$ game tree cannot be enumerated, so AlphaGo Zero learned where to look; TFM applies **exhaustive brute force only where enumeration is tractable** (`[0, 2^{32})` in RANGE-MINER, delivering mathematically accountable coverage) and applies **machine learning to the non-enumerable outer space** (window geometry, skip ranges, session subsets, feature weighting, survivor trust, and regime timing).

Reading `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md` confirms that my earlier assumption—that Step 1 lacked a defined feedback architecture—missed an active, carefully constrained design:

* The proposal separates immutable **History** (`certified_coverage`) from repeatable, identity-hashed **Search records** (`search_id`, `dataset_sha256`, `search_space_digest`, `opened_reason`, `repeat_of`).
* It fixes six concrete as-built defects (P1–P8, including the cursor locking out reruns once `[0, 2^{32})` finishes, NULL study/session fields, resumed Optuna studies executing zero new trials on chunk 2+, and hit-rate write-back collisions).
* Crucially, §2.10 lays down `search_id` and `generation_id → search_id` keys for Optuna and ML reach **without silently wiring automatic cross-search warm-starts**, preserving the S167 and Route-A governance rulings.

### 4. Statistical Rigor vs. Integration Sequencing

Respecting TFM's stated engineering sequence makes sense: adding standalone predictive gates to individual sub-components before the 9-step continuous loop is wired violates the core principle in `CLAUDE.md` (*"one frozen pass does not measure the loop"*). Keeping the terminal yardstick anchored to unseen Step 6 pool hit rates above `k/1000`—and reserving an end-to-end negative control until the continuous loop is actually closed—avoids premature optimization while preserving falsifiability.

### 5. Chapter 14 & Team Beta's ML Extension Roadmap

`CLAUDE.md` (owner ruling 2026-11-24) establishes a notable departure from standard AutoML: **no model family (including the NN) is dropped for poor health; a poor result produces a Chapter 14 why-report.** Paired with Team Beta's registered roadmap (diagnostic-guided architecture exploration, residual MLPs, multi-task learning, experience replay/retention, controlled HPO, and selfplay method evaluation), TFM is explicitly moving toward a **self-diagnosing learning stack**. This aligns directly with the post-AlphaGo-Zero efficiency revolution led by **KataGo (Wu, 2019)**, which cut self-play compute roughly **50×** (~1.4 GPU-years vs. ~41 TPU-years) largely through auxiliary target decomposition, playout budget splitting, global pooling, and decoupling exploration from training targets.

---

## 3. Reassessed Architectural Comparison: TFM vs. AlphaGo Zero

| Dimension | DeepMind AlphaGo Zero (2017) | Reassessed TFM (Nov 2026 Architecture) |
| --- | --- | --- |
| **Discovery Division of Labor** | Pure learned search (1,600 MCTS PUCT playouts/move); enumeration impossible ($10^{170}$ states). | **Hybrid boundary (Addendum A3):** Exhaustive brute force where feasible (`RANGE-MINER` over `[0, 2^{32})`) + learned optimization over non-enumerable config, feature, and survivor spaces. |
| **Learned Evaluation** | Single unified 40-block ResNet on raw $19 \times 19 \times 17$ planes; dual policy/value heads. | Multi-family ensemble (Trees + NN, Steps 4–5) on 91/89 engineered features; **no family dropped on poor health**; planned residual MLP + multi-task expansion. |
| **Role of Self-Play** | **Direct domain mastery:** Exact rules simulator creates 29M ground-truth episodes with zero sim-to-real gap. | **Meta-learning ("how to learn"):** Unlimited episodes on permitted back draws + isolated synthetic practice streams; promotion strictly gated by reserved real walk-forward draws. |
| **Governance & Feedback** | Minimalist binary gate (greater than 55% over 400 games); no internal training-health controller. | **Tripartite authority separation** (`Selfplay → Ch. 13 → WATCHER`), 6 binding invariants, immutable history vs. repeatable search records, regime-triggered Steps 1–3 reruns, and Ch. 14 why-reports. |
| **Hardware Utilization** | Homogeneous hyperscale cloud (64 GPU workers + 19 CPU param servers training; 4 TPUs inference). | Heterogeneous bare-metal fleet (2× RTX 3080 Ti CUDA + 24× RX 6600 frozen ROCm CTs) achieving ~2.08M sps; persistent worker pools and strict host/CT parity discipline. |

---

## 4. Strict Status Taxonomy: Implemented, Integrating, Future, Demonstrated vs. Hypothetical

### Implementation Maturity

| Maturity Tier | Verified / Documented Mechanisms |
| --- | --- |
| **Already Implemented** | • Steps 0–6 core pipeline, bidirectional GPU sieves, 26-GPU CUDA/ROCm fleet (~2.08M sps), and frozen ROCm CT topology (`CLAUDE.md`).<br>

<br>• **RANGE-MINER Phases 3–6**, Gate 12 (`e9ca800`), and clean Run 4 attempt 3 credit over `[2^{31}, 2^{32})` on 2026-11-15 (`CLAUDE.md` §6 status note).<br>

<br>• Tripartite governance contract (`CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` v1.2), WATCHER CLI/manifests, and `PROPOSAL_S145` progressive sweep lineage.<br>

<br>• Foundational Chapter 13/14 diagnostic modules and Step 0 TRSE repair (2026-11-28). |
| **Currently Undergoing Integration / Verification** | • **Step 1 Search Record & Rerun (`PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md`):** Design ready for Beta review; separates history ledger from repeatable `search_id` records.<br>

<br>• **Brief I closure, Brief II, and Phase-7 soak** (50-trial WATCHER soak; promoting `use_range_miner: true` as default).<br>

<br>• **S176/S179 Walk-Forward Baseline & Autonomous Gating:** KPI regime triggers currently held audit-only until walk-forward baseline lands (`CONTRACT` v1.2 notice; `PROPOSAL_STEP1` §10).<br>

<br>• **Feature & Attribution Wiring (`TODO_CONSOLIDATED.md` §2):** P0-A (canonical 91/89 feature manifests), P0-B (Step-3 semantic parity), P0-C (ranked-prediction writer, canonical Ch. 13 model loader, NN scaler, A-NORM parity gate). |
| **Future Development (Registered / Proposed)** | • **Team Beta Chapter 14 ML Extension:** Diagnostic-guided NN exploration, residual MLPs, multi-task learning, experience replay/retention, controlled HPO, selfplay method evaluation.<br>

<br>• **Cross-search Optuna/ML feedback wiring** (`PROPOSAL_STEP1` §2.10 keys prepared, intentionally unwired pending S167/Route-A ruling) and cross-dataset survivor merge policy (§5, §9).<br>

<br>• **Delegated fleet execution** (adopted in principle only, nothing built) and Ch. 14 Phase 4–5 visualizations/TensorBoard. |

### Limitations: Demonstrated vs. Hypothetical

* **Demonstrated Limitations (Documented Engineering Facts in the Repo):**
1. **Step 1 Rerun & Ledger Coupling (P1–P8, `PROPOSAL_STEP1` §1):** Completing `[0, 2^{32})` currently blocks subsequent Step 1 commands; resumed Optuna studies hit zero remaining trials on chunk 2+; freshness checks skip regime reruns with unchanged files; hit-rate write-backs collide across searches sharing a seed start.
2. **Unclosed Loop Links (`TODO_CONSOLIDATED.md` §2 & `PROPOSAL_STEP1` §10):** S179 walk-forward gates are not confirmed landed on VM101; KPI regime triggers remain audit-only; P0-A/P0-B/P0-C attribution/feature-contract alignment is open; `_record_training_incident()` is defined but never called; WATCHER has a recorded failure-authority defect (marking Step 1 PASSED on file existence after exit code 1); RANGE-MINER still relies on manual fleet launch (`scripts/launch_fleet_manual.sh`).
3. **Hardware & Verification Friction (`CLAUDE.md` §6 & `TODO_CONSOLIDATED.md` §3a):** Open rig GPU-fault leads (`L-6`, `L-7`), unexplained 2026-08-22 mid-run freeze (`L-3` / shared-circuit sag hypothesis `H2`), and non-run-scoped `G-PROD-SHAPE` verifier aggregation.
4. **Single-Geometry Observation:** Attempt 9 published 0 rows at one pinned geometry—correctly documented in `PROPOSAL_STEP1` §1 as a single-geometry fact, not a verdict on predictive capability.


* **Hypothetical Limitations (Open Scientific Questions to Settle Empirically):**
1. **Target Information-Theoretic Ceiling:** Whether the CA Daily 3 ADM's actual combination of two machines, dual mathematical-algorithm/RNG modes, and internal reseeding leaves non-zero exploitable cross-draw mutual information $I(X_{t+1}; X_{1:t}) \gt 0$ in `mod 1000` surface outputs.
2. **Meta-Learning Transfer Across Generator Classes:** Whether learning strategies, feature rankings, and residual MLP configurations discovered on isolated synthetic practice streams (e.g., `java_lcg` or test PRNGs) generalize to an unknown external algorithmic draw process.
3. **Multiple-Testing & Adaptive Overfit Drift:** Whether continuous, unlimited Selfplay querying the same reserved walk-forward back-draw pool over hundreds of cycles eventually exhausts the statistical degrees of freedom of the reserved holdout set (creating *adaptive holdout leakage* even without touching live draws).



---

## 5. Novelty Audit: Which AlphaGo Zero / KataGo Recommendations Still Add Value?

Auditing my earlier recommendations against your November 2026 documents clarifies what is **already covered or out-of-scope** versus what remains **genuinely novel and actionable**:

| Earlier Recommendation | Status Against Current TFM Direction | What Remains Genuinely Novel |
| --- | --- | --- |
| **1. Neural Search Priors Inside RANGE-MINER** | **Misaligned at seed-stripe level; Keys prepared at config level.** RANGE-MINER's exhaustive `[0, 2^{32})` sweep is intentional for accountable coverage (Addendum A3); `PROPOSAL_STEP1` §2.10 already prepares `search_id` keys while honoring S167's ban on silent warm-starts. | **Explicit Configuration-Space Meta-Priors (Post-S179):** Once `search_id` history accumulates, training a lightweight bandit/policy prior over *non-enumerable* search parameters (window width, anchor offset, skip bounds, session subsets)—invoked only via an explicit opt-in flag—without touching RANGE-MINER's exhaustive seed coverage. |
| **2. Challenger-vs-Champion SPRT Gating** | **Structural Gate Exists; Statistical Stopping Rule Is Novel.** Authority Contract v1.2 establishes the reserved walk-forward challenger-vs-active gate. | **Anytime-Valid Testing (SPRT / e-value Martingales) + Holdout Budget Accounting:** Standard fixed-sample $p$-values break when continuous Selfplay repeatedly tests hundreds of candidates against the same reserved back-draw pool. Using an **anytime-valid sequential test (e-values / SPRT)** inside Chapter 13 controls false-promotion rate under continuous peeking and quantifies when a reserved walk-forward slice is statistically "spent." |
| **3. KataGo Auxiliary Multi-Task Targets & Playout Splitting** | **Multi-Task Learning Already Registered by Team Beta.** | **Three Specific KataGo Mechanics (Wu 2019) Not Yet Registered:**<br>

<br>1. **Playout Cap Randomization:** Splitting Selfplay compute (~75% cheap fast sweeps for value/regime estimation vs. ~25% deep full-scoring passes, training ranking/policy targets *only* on deep passes) to break the speed-vs-target-quality bottleneck.<br>

<br>2. **Forced Exploration + Target Pruning:** Explicitly pruning exploration-driven trials out of training targets so the NN/GBDT doesn't memorize exploration noise.<br>

<br>3. **Global Cohort Pooling (KataGo §3.3):** Feeding batch-level summary statistics (mean, max, dispersion across the active survivor pool) into hidden layers of Team Beta's planned **Residual MLP**, letting the network score each survivor *relative to its competing cohort* rather than in isolation. |
| **4. Sliding-Window Replay Aging** | **Experience Replay / Retention Already Registered by Team Beta.** | **Regime-Indexed Replay Banks (Driven by CA Daily 3 A/B Architecture):** Pure FIFO sliding-window eviction (AlphaGo Zero's 500k buffer) suffers **catastrophic forgetting** when an environment alternates between recurring discrete regimes (e.g., ADM Machine 1/2 or Algorithm vs. RNG A/B). Partitioning experience replay by Step 0 / Chapter 13 regime signatures allows instant warm recall when a previously seen regime returns. |
| **5. End-to-End CSPRNG Negative Control** | **Deferred Correctly to Post-Integration.** Appropriately lower priority than completing the continuous loop; individual sieve Monte Carlo checks already exist. | **One-Time Integrated Loop Calibration (Post-Closure):** Once `Selfplay → Ch. 13 walk-forward → WATCHER` runs end-to-end, executing one full blind multi-cycle loop against a matched-length `CSPRNG` twin stream measures the exact empirical false-discovery floor of the *entire adaptive system*—strengthening external scientific credibility if real draws show sustained lift. |

---

The interactive diagram below maps TFM's reassessed November 2026 closed-loop architecture—allowing you to toggle between **Implementation Maturity**, **Demonstrated vs. Hypothetical Limitations**, and **Novel AlphaGo Zero / KataGo Adaptations** across each node in the loop.
