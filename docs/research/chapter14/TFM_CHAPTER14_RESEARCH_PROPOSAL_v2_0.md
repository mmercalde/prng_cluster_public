# TFM — Chapter 14: Diagnostic-Guided Learning, Neural Architecture Exploration and Efficient Selfplay

**Research proposal v2.0 | 2026-11-29**  
**From:** Team Beta (ChatGPT), at the owner's request  
**For:** Team Alpha — future architectural review  
**Status:** Discussion / research only; no implementation, scheduling, promotion, or launch authority  
**Repository reference:** `mmercalde/prng_cluster_public`, owner vision commit `dd49f6470f82b61e814512c3aacb7eb0074abd15`; inherited code evidence pinned at `4135951527ba06846d910ee5e1c81af958f5025f` (v1.0 source review).  
**Relationship to current work:** Supersedes v1.0 as a research proposal only. The owner registered this research after Item 7; no work is authorized yet. Existing project chapters, contracts, TODO and owner directives govern. [T16–T18]

## Revision record

This is a complete replacement research document, not a second work package. It retains the v1.0 technical inventory and literature while adding the owner's November 29 Selfplay clarification, Gemini's two independent architectural assessments (initial and revised), KataGo research and a distinction between sequential inference and adaptive holdout reuse. It corrects the earlier narrow characterization of synthetic practice as primarily a test/control instrument.

| Revision area | v2.0 change |
|---|---|
| Research philosophy | Adopt owner vision: discover limits empirically; let the learning system learn |
| Selfplay | Explicitly include unlimited historical and isolated synthetic practice, as a source of transferable learning methods |
| Chapter 14 | Extend diagnostic-guided research to cohort context, richer representations, resource-efficient learning and retention |
| Search | Preserve exhaustive declared coverage; configuration-level research only |
| Statistical discipline | Clarify reusable holdouts, sequential monitoring and replicated negative controls; no new gate |
| Sequencing | Existing registered research after Item 7; no new TODO or launch authority |

## 1. Executive summary

TFM independently developed a learning-system architecture that shares an important organizing principle with AlphaGo Zero: computational search produces structured experience; learned evaluation extracts useful relationships from that experience; feedback influences subsequent decisions; the process repeats. TFM realizes these responsibilities with heterogeneous GPU search, bidirectional sieves, mathematical survivor features, competing learned models, historical and synthetic Selfplay, Chapter 13 feedback, and WATCHER orchestration. AlphaGo Zero realizes them with neural-guided tree search and game self-play. The analogy is architectural, not an assertion that the two algorithms or their domains are identical.

TFM also has an especially useful foundation for further research: **Chapter 14 observes the internal behavior of the training process and recommends adjustments.** The current system already has configurable neural-network depth and width, Optuna trials, input/target normalization, diagnostic hooks, attribution, a why-report mechanism, and a recently restored shared NN training path in Selfplay. These are natural ingredients for diagnostic-guided neural architecture search (NAS), automated machine learning (AutoML), and continual-learning experiments.

The proposal is to let Chapter 14 inform experiments in the isolated historical and synthetic learning environments, rather than silently rewrite the active system. Use proven techniques as candidate settings, let existing Selfplay discover useful configurations, evaluate candidates through the established walk-forward route, and allow WATCHER to apply only authorized changes. This requires no replacement of RANGE-MINER, no abandonment of the existing NN or tree models, and no extra predictive-performance gate for each component.

KataGo adds an especially relevant lesson: improvements to training-data quality, shared context and computational allocation can significantly reduce the cost of learning. Its published results are from Go, not performance estimates for TFM. Gemini independently identified these directions after reading the current project contracts. This revision treats them as complementary research hypotheses rather than as an argument to replace existing machinery.

**Recommendation:** finish the active continuous-learning implementation first. Retain this note for Alpha's future consideration. R-22 (winning NN architecture/patience handoff), D-23/G11 (diagnostic parameter routing), and G7–G9/LL-16 (parameter application and effective-value proof) are already recorded; this note must not create duplicate work packages or override their sequencing.

## 2. Governing intent and scope

The November 24 owner direction in `CLAUDE.md` and the amendment to the Selfplay/Chapter 13 authority contract establish the operative model [T1, T2]:

- TFM is functional mimicry of output patterns, not a PRNG state-recovery exercise.
- The complete learning loop is the unit of system-level assessment; the objective is an edge over `k/1000` for a pool of `k` distinct numbers in the specified 1,000-outcome uniform reference space.
- Selfplay continuously explores permitted historical observations and isolated practice streams, where ground truth is known. Its reward may include historical hits on observations it is authorized to use. Unlimited practice means unlimited experimentation, not unlimited independent observations from the real process. [T16, T17]
- The promotion gate is walk-forward on back draws reserved from Selfplay's exploration, compared with active settings. Chapter 13 grades new operational outcomes afterwards.
- On regime change, renew the window/survivor search (Steps 1–3), not merely retrain indefinitely on an old window.
- Do not bench an entire model family because of poor training health; investigate why. WATCHER executes authorized settings; currently a person approves each change.

These are constraints on the proposed extension, not new requirements. A single frozen search/fit is useful engineering or research evidence but does not represent the repeated learning process. Component health, loss and attribution are diagnostic signals, not separate promotion requirements.

## 3. What AlphaGo Zero actually does

### 3.1 From separate networks to a shared representation

The original AlphaGo combined policy and value networks with tree search [R1]. AlphaGo Zero combined the policy and value outputs in one residual network [R2, R3]. For state `s`, the network produces `(p, v) = f_theta(s)`: a move prior distribution and a scalar expected game outcome. The common representation is learned through both tasks.

Monte Carlo tree search (MCTS) uses network priors and position evaluations to improve action selection. Its search visit distribution `pi` becomes a target for the policy output. The completed game supplies outcome `z` for the value output. In the published method, the joint objective has the form:

```text
L(theta) = (z - v)^2 - pi^T log(p) + c ||theta||^2
```

Training data comes from games generated by repeated self-play. New network versions guide subsequent search; the original AlphaGo Zero training procedure evaluates candidate networks against the incumbent. This is a concrete example of iterative policy improvement and evaluation, with search results and actual outcomes serving different roles.

### 3.2 Map the roles, not the algorithms

| Learning responsibility | AlphaGo Zero | TFM architecture |
|---|---|---|
| Context | Go state/history | Draw history, TRSE context, search geometry |
| Computational discovery | MCTS guided by policy/value | RANGE-MINER and bidirectional sieves on the GPU fleet |
| Search result | Search-improved move distribution | Survivor population and search records |
| Representation | Residual convolutional tower | Engineered statistical, sieve, residue, temporal and global features |
| Learned evaluation | Value head | SurvivorQualityNet and competing tree regressors |
| Search guidance | Policy priors at tree nodes | Window/scorer optimization and configuration exploration |
| Experience | Generated legal self-play games | Permitted historical replay, isolated synthetic practice, run-scoped labeled survivor records |
| Evaluation and feedback | Game outcomes and incumbent comparison | Pool grading, walk-forward comparison, Chapter 13 |
| Training introspection | Conventional neural training measurements | Chapter 14 explicit layer health, feature attribution and why-reports |

Two distinctions matter for engineering. First, the GPU bank is TFM's search compute infrastructure, not a literal equivalent of MCTS. RANGE-MINER performs its declared coverage exhaustively; learned knowledge can inform the choice of subsequent authorized search configurations, not silently skip candidate ranges. Second, TFM cannot manufacture new authoritative outcomes by simulating hypotheses. Synthetic practice is also a learning source in its own right: it can teach transferable methods of learning and provide controlled feedback; it cannot create new evidence about the external generator. Reserved real historical observations supply the independent empirical comparison under the existing promotion contract. A TFM survivor regression label is not the same target as a Go game's terminal reward.

The transferable insight is the repeated **search → experience → learned evaluation → feedback → new decisions** relationship. The proposed Chapter 14 extension strengthens the learning-of-configurations side of that relationship without requiring TFM to implement MCTS or a Go-style policy head.

### 3.3 Owner clarification and the actual target environment

The November 29 owner addendum [T16] explicitly states that Selfplay is not limited to history: it uses separate practice streams with their own paths and hashes, as well as permitted back draws. It learns how to learn. The existing reserved real-data walk-forward comparison remains the authority boundary. This is an important correction to v1.0's narrower language. In this document, meta-learning is used in the broad sense of learning useful learning strategies across tasks, not a claim that TFM currently implements a particular gradient-based meta-learning algorithm.

The California Lottery publicly describes automated daily draw machines and selection of a machine and randomization method [R19]. This is the documented computerized target environment; speculative mechanical ball wear is not a useful premise for assessing this project. The exact generators, hidden state, entropy inputs and reseeding policy are not publicly established by that description. A PRNG is deterministic given its complete state and inputs; deterministic does not imply predictable from a reduced output sequence. Passing statistical randomness tests does not prove absence of every relationship, and multiple generation pathways motivate regime awareness without proving observable regime shifts. These are distinctions about what the evidence establishes, not preconditions for completing the learning system.

### 3.4 Independent architectural review: Gemini

The initial Gemini assessment recognized the search-amplified learning analogy, the heterogeneous GPU engineering and Chapter 14's distinctive diagnostics. It relied principally on the March S135 README and could not inspect the later implementation. Its revised assessment, supplied by the owner on November 29, reports reading the California sources and six current repository documents, with the TODO truncated and Python source and VM state unavailable. It withdrew three premises: mechanical randomness as the relevant target, synthetic practice as a substitute for external signal, and learned pruning inside exhaustive seed sweeps. It then distinguished implementation status from future development and proposed extensions based on KataGo.

Team Beta agrees with that corrected architectural framing. The two reviews are architectural assessments, not independent runtime demonstrations. Gemini's status claims must be reconciled against current records when the research is eventually reviewed; do not convert a reported historical defect or proposed repair into a new finding. The revised review's claims that alternating machines guarantees observable nonstationarity, sequential tests alone cure repeated holdout reuse, and one null experiment measures an exact false-discovery floor require correction. Sections 5.6–5.12 explain the research directions with these qualifications.

## 4. TFM foundation inventory at the referenced revision

### 4.1 The NN as actually implemented

The active Step 5 subprocess trainer uses `SurvivorQualityNet` in `models/wrappers/neural_net_wrapper.py` [T3]. This is a configurable feed-forward multilayer perceptron (MLP), with each hidden layer composed of a linear transform, BatchNorm1d, ReLU or LeakyReLU, and dropout. The final linear layer produces one scalar quality estimate. It is not a convolutional, recurrent, transformer, residual, or multi-head network today.

Default example for the previously documented 89-feature schema:

```text
89 inputs → 256 → 128 → 64 → 1 quality estimate
           [Linear / BN / LeakyReLU / Dropout per hidden layer]
```

The input width comes from actual data/schema. At 89 inputs, this example contains 65,153 trainable parameters (linear weights and biases plus batch-normalization affine parameters). Step 5's regular subprocess route forces feature normalization and LeakyReLU; its trainer uses normalized target regression with MSE, Adam by default, optional AdamW/SGD, validation-based early stopping and best-weight restoration. Step 6 requires its input scaler and target transform when using an NN checkpoint. Step 4 provides capacity planning; Step 5 performs data-driven model selection and training. [T3–T5]

The Step 5 Optuna NN search presently samples two to four hidden layers, first-layer width 64–256, later widths 32 to the preceding width, dropout 0.2–0.6, learning rate 1e-5–1e-2, batch-size choices 256/512/1024, 50–200 epochs, and patience 10–30. Actual full-batch execution can make the sampled mini-batch size inactive. These are existing controls, not proposed defaults.

**Already recorded R-22:** the winning trial's flat parameter record is passed to a final trainer expecting a nested `hidden_layers` list and `early_stopping_patience`. The November 11 audit found a sidecar recording `[84,45,35,32]` while the checkpoint used `[256,128,64]`; the owner recently supplied the matching historical sidecar (March 6, 2026). The source still exhibits this mismatch. At 89 inputs the selected example has 14,572 trainable parameters, versus 65,153 for the default. Correct execution/recording of selected settings is an existing repair, not a new discovery or a request to reorder work. [T4, T6]

### 4.2 Existing Chapter 14 instrumentation

`NNDiagnostics` uses PyTorch hooks on linear layers to capture activation and gradient statistics. Its diagnosis includes low gradient norms, feature sensitivity imbalance, dead-unit measurements, training/validation loss and overfit symptoms. It can recommend changing activation functions, reducing depth or adding skip connections, normalization and stronger regularization. The full diagnostic mode improves named feature-gradient reporting; the recent why-report work binds diagnostic evidence to its model/run. [T7–T9]

A critical nuance for future research: gradient norms are not a measurement of a layer's predictive contribution. A layer may have small gradients because training is near a stationary point; feature gradients depend on scaling and local sensitivity. The legacy dead-unit statistic measures exact zeros at a linear layer, not necessarily permanently inactive post-activation neurons. Chapter 14 provides an evidence source and hypotheses, not a causal verdict about which architecture is best. Use the recorded effective diagnostic definition and distinguish the final epoch from the restored best checkpoint when comparing them.

### 4.3 Existing experimental infrastructure (v1.0 pinned code review)

| Foundation | Repository evidence | Relevance |
|---|---|---|
| NN in Selfplay | Item 3, commit `5c0e8d2`; `inner_episode_trainer.py` NN options use the Step 5 trainer [T10] | Shared training semantics and an isolated place to test candidate options |
| Walk-forward harness | `scripts/diagnostics/e2e_walk_forward.py` [T11] | Per-origin train/label/grade boundaries, sealed votes, previous-block choice arms, per-family options |
| Isolated downstream execution | E2E thin-path map [T12] | Run-scoped work without requiring the full fleet for each model experiment |
| Feature attribution | LL-7/LL-8, commits `43caf0b`, `a85adb1` | Named signed contributions and observe-only cycle |
| Why-report runner / automation / binding | W1–W3, `689bc2b`, `14815a7`, `2b03fe8` | Diagnostic artifact and model identity available as the starting point for a hypothesis |
| NN checkpoint normalization guard | `8128dcb` | Preserves training/inference scaling contract |
| Old persistent-worker/vmap refusal | `fcd2aeb` | Do not reactivate disabled path to obtain experiment throughput |
| Step 0/Step 2 progress | `435a46b`, `4135951` | Wider configuration feedback architecture is actively being connected |

The walk-forward driver at the reviewed revision explicitly labels its historical work DEVELOPMENT and non-certifying. It is a useful research instrument, not authority to declare its already-inspected blocks a fresh promotion reserve. The future extension should reuse the owner's actual promotion path, not invent a second one or relabel past results.

## 5. Research methods worth adapting

The following literature-backed methods are candidates, not adopted features. The ordering is a suggested research sequence once the existing implementation is ready, not a proposed alteration of the active TODO.

| Method | Established precedent | Fit to TFM | Suggested priority |
|---|---|---|---|
| Effective hyperparameter search | Optuna [R4] | Use existing typed, executable settings faithfully | Foundation / existing work |
| Residual MLP | ResNet; tabular ResNet baselines [R5, R6] | Architecture alternative suited to structured features | Early research |
| Replay and warm starts | AlphaGo Zero; experience replay; continual learning [R2, R7, R8] | Reuse permitted historical experience and test retained representations | Early research |
| Diagnostic-guided search | Existing Optuna + Chapter 14; attribution [R4, R9] | Prioritize hypotheses rather than blindly rerun failed settings | Early research |
| Population-based training | PBT [R10] | Several independent model trajectories; scheduled exploration of training options | Later, resource dependent |
| Multi-task shared representations | Caruana; AlphaGo Zero [R11, R2] | Related supervised tasks with explicitly defined targets | Later research |
| Ranking-oriented objective | RankNet / learning-to-rank [R12] | Compare a ranking-oriented loss with current regression | Later research |
| Cohort-aware representations | KataGo; Deep Sets [R13, R14] | Investigate contextual learning on structured populations | Future research |
| Efficient experiment allocation and target provenance | KataGo; Hyperband [R13, R15] | Compare experiment budgets and evidence quality in isolated research | Future research |
| Regime-indexed retention | Continual learning [R8] | Preserve compatible prior experience without assuming regime recurrence | Extension of replay |
| Adaptive evaluation methodology | Reusable holdout; safe anytime-valid inference [R16, R17] | Review evidence reuse and statistical monitoring under existing authority | Cross-cutting research |
| Replicated negative controls | Existing TFM Monte Carlo lineage | Characterize null behavior of integrated research loop | Post-integration |

### 5.1 Residual networks: a directly relevant extension

He et al. showed that residual connections make deep networks easier to optimize [R5]. Gorishniy et al. evaluated a residual-style architecture as a strong tabular-data baseline, while retaining gradient-boosted tree comparisons [R6]. TFM's 89-feature vectors are tabular, so a compact residual MLP is a better initial architectural analogy than AlphaGo's board-image convolutional tower.

A residual block learns `y = x + F(x)` for compatible dimensions; a learned projection is required if dimensions differ. The identity path allows a direct gradient contribution through the block. The research question is whether this offers useful training behavior for the existing feature representation compared with the current MLP. No need to copy AlphaGo's depth or parameter count.

Potential candidate family: legacy MLP versus compact equal-width residual blocks, with a controlled capacity range. Preserve current architecture as the default. Implement model type/version and topology metadata before any candidate checkpoint is loadable; validate inference serialization, normalization, attribution and CPU/GPU execution. Chapter 14's layer names must remain interpretable when the graph has skip paths. **Adding a skip connection is a code-supported architecture choice, never an instruction for an agent to edit Python dynamically.**

### 5.2 Replay and continual learning

AlphaGo Zero's recent-game replay illustrates how repeated iterations can learn from more than the latest generated example. Schaul et al. demonstrate prioritized replay in DQN [R7]; that result does not mean high-error survivor rows should automatically receive more weight in TFM. Kirkpatrick et al. describe catastrophic forgetting when learning successive tasks [R8].

A modest TFM research direction is to retain versioned, permitted historical experience records and compare fresh fitting with compatible warm-start fitting. A record should bind feature names/order, target semantics, source observation cutoff, generating configuration, regime context, and model lineage. Repeated occurrences or overlapping windows must not silently count as independent experiences. Never import a reserve or operational grade into the exploration store. Any reuse of previously held-back observations must follow explicit historical-release policy for a new research round.

Start with a simple replay baseline, not sophisticated reinforcement learning. Warm starts require compatible model topology and scaler/target transforms; a changed normalization basis changes the representation seen by the weights. Record cold/warm initialization and optimizer state explicitly. Continual learning across regimes can preserve useful knowledge or preserve stale assumptions; Chapter 13's existing regime response remains intact.

### 5.3 Diagnostic-guided hyperparameter and architecture search

Optuna already supplies an optimization engine [R4]. The proposed contribution of Chapter 14 is to supply reasoned, testable hypotheses to an existing experimental runner. It should not become an alternative optimizer with a competing notion of success.

| Observed symptom | Possible hypothesis to investigate | What not to infer automatically |
|---|---|---|
| Very low gradients in early layers | Depth, normalization, residual topology, initialization | A small gradient proves a useless layer |
| Persistent activation saturation or inactivity | Activation choice or input distribution | Any negative preactivation is dead under LeakyReLU |
| Large feature-gradient spread | Scaling, correlated or constant columns, sensitivity differences | A high-sensitivity feature is causally predictive |
| Train/validation divergence | Capacity, dropout, regularization or early stopping | Every increase in dropout improves generalization |
| Rapid stopping | Convergence, optimizer or patience settings | Early stopping is inherently a failure |
| Poorly explained score behavior | Named attribution and controlled feature-group comparisons | Remove features automatically from a single attribution report |

Use measurements from the already implemented hooks, full mode and attribution tools where applicable. Integrated gradients, for example, assign input attribution relative to a reference along a path [R9]; they are explanatory rather than an independent outcome reward. For residual networks, inspect both residual and skip paths; for any architecture, retain layer-level and feature-level meaning separately.

### 5.4 Population-based training (PBT)

Jaderberg et al. explored populations of concurrently training models whose parameters and hyperparameters can be adjusted through exploit/explore operations [R10]. This differs from independent Optuna trials: PBT adapts configurations during training and may inherit compatible weights.

TFM's multi-model and multi-GPU organization makes population experiments a plausible longer-term direction. Keep each member isolated, version lineage, and allocate work through the existing scheduler. Compare it with independent trials at comparable resource budgets. Do not re-enable the old disabled vmap/persistent-worker path or conflate batching with PBT. Use actual measured device utilization; a 26-card search fleet does not imply every model experiment should occupy 26 cards.

### 5.5 Shared representations and alternative training objectives

Multi-task learning uses related tasks to improve a common representation [R11]. AlphaGo Zero supplies a well-defined example with distinct policy and value targets. TFM's current scalar NN has a value-like role; the system's configuration decisions operate at a different granularity. A unified network is not necessary to preserve the AlphaGo-inspired learning principle.

A future shared-trunk investigation would first define genuinely distinct, temporally valid supervised tasks, their inference consumers, and loss scales. For example, independently defined aspects of survivor assessment could be investigated as auxiliary targets if existing label semantics support them. An architecture/configuration policy would operate on experiment-level state and actions, not automatically on a per-survivor tensor; do not conflate those populations. Treat multi-head support as a separate model family with explicit compatibility rules. No auxiliary target may include information unavailable at its declared origin.

Separately, learning-to-rank research such as RankNet [R12] offers another way to think about TFM's existing regression-versus-ranking distinction. Investigate alignment of the existing training objective and downstream ordering in the permitted research environment; do not replace MSE or the existing pool metric by fiat. Auxiliary losses and diagnostic metrics are research settings, not independent release gates.

### 5.6 KataGo: learning efficiency rather than hardware expansion

David J. Wu's 2019 paper [R13] reports that KataGo exceeded ELF OpenGo's final playing strength after about 19 days on roughly 27 V100 GPUs. The paper estimates approximately 1.4 GPU-years for that run versus approximately 74 GPU-years for ELF OpenGo, the basis for its roughly fiftyfold compute comparison. The paper separately discusses AlphaZero's roughly 41 TPU-years; GPU-years and TPU-years are not equivalent arithmetic units. The improvement was the combined result of several techniques, including domain-specific features, not a universal multiplier attributable to one technique. It is interesting that the KataGo device count is close to TFM's 26 GPUs, but hardware generation, interconnect, numerical formats, workloads and learning environment differ.

| KataGo contribution | Published purpose | TFM research interpretation (not an adopted design) |
|---|---|---|
| Playout cap randomization | Balance search cost and quality of different training targets | Investigate whether inexpensive research trials and fully evaluated trials serve different experimental purposes |
| Forced playouts and policy target pruning | Explore moves without teaching the policy to reproduce artificial exploration visits | Separate the reason a trial was selected from what its evidence actually supports |
| Global pooling | Supply local representation layers with wider context | Investigate population-aware structured representations alongside the existing MLP |
| Auxiliary targets | Learn related components of game evaluation and subsequent actions | Extend the existing shared-representation/multi-task research with clearly defined labels |
| Domain-specific features | Improve learning efficiency using known game structure | Retain TFM's existing mathematical feature engineering rather than assume end-to-end learning always wins |

The shared lesson is to increase learning value per unit of compute. Do not transplant Go's search mechanics, playout ratios or performance figures into TFM. No specific hardware upgrade, fixed budget split or neural policy head is requested by this proposal.

### 5.7 Cohort context and permutation-invariant representations

KataGo's global pooling is a contextual mechanism over a spatial game board. TFM's data is structured rather than a board image, so the analogy is conceptual. Deep Sets [R14] offers a more directly relevant precedent for learning from unordered collections. Existing TFM global features are not equivalent to learned pooling over a population, and BatchNorm statistics are not a substitute for an explicit representation of context.

The research question is whether a compact network can better learn from a structured example when it also receives a representation of the relevant group, instead of assessing every example in isolation. This extends the residual MLP direction in §5.1. For future experiments on isolated, known-ground-truth practice data, Alpha may investigate the difference between existing fixed contextual features and learned order-invariant contextual representations. Consider permutation invariance, group identity, variable group sizes, missing values, duplicate handling, numerical stability and identical training/inference semantics. Context must never incorporate labels, future observations or reserved evaluation results. A GPU minibatch is not automatically a meaningful population. Context computed from an arbitrary shard may change with data loading or scheduling; any experiment would need explicit group semantics and reproducible behavior.

Chapter 14 would need to distinguish individual-feature sensitivity, contextual sensitivity and shared-representation health. These are diagnostic responsibilities, not independent predictive gates. Preserve the existing scalar MLP and tree comparators as controls in research. No new feature schema, checkpoint format or operational model has been authorized.

### 5.8 Computational budgets and evidence quality

KataGo's variable search budgets reflect the fact that different learning tasks can require different levels of computation. Hyperband [R15] provides a related general AutoML precedent: allocate resources across experiments rather than spend the maximum budget on every trial. The transferable question for Chapter 14 is how to make isolated training experiments informative and resource-efficient while preserving their meaning.

In controlled practice environments, compare experimental throughput and diagnostic completeness under explicitly identified resource budgets. Distinguish an incomplete, failed, exploratory or fully evaluated experiment; a cheap probe cannot be represented as a completed high-fidelity run. Preserve all evidence and failure records. An experiment selected to explore a less-understood option does not automatically constitute evidence that the option is superior. KataGo's specific policy-target pruning concerns MCTS visit counts and is not a directive to remove TFM's difficult examples, survivors or unfavorable evidence. Any selection mechanism would have to account for selection bias.

This research does not change RANGE-MINER's declared exhaustive coverage, the certification ledger, any mandatory proof, the scope of a counted search or existing Step 5 restrictions. It does not endorse Gemini's illustrative 75/25 budget split. No numeric default is proposed; use the existing scheduler and respect the owner's use-every-core rule where independent work can safely run concurrently. Concurrency still requires independent output paths, resource ownership and existing runtime isolation.

### 5.9 Configuration-level learning: architectural boundary

Gemini's original suggestion of neural seed-region pruning was withdrawn in its revised assessment. The owner addendum and Step 1 search record proposal [T16, T19] already establish the separation between accountable coverage and repeatable search configurations. The project has a defined wider feedback direction; unfinished integration is not evidence that feedback was omitted from the design.

Retain that division. A future research topic is whether learning about learning configurations in controlled practice can inform better experiment selection. This belongs to the established Selfplay/Optuna research space, not a replacement for the exhaustive miner or a new autonomous optimizer. Do not infer that adjacent seed values are related, that previous search results authorize a fresh search, or that an experiment may silently warm-start across search identities. The existing search-record proposal and owner authorization remain the governing design. Chapter 14 supplies observations and hypotheses; it does not own a separate dispatch authority.

### 5.10 Regime-indexed retention as an extension of replay

Gemini's revised review proposed retaining experience associated with potentially recurring regimes rather than relying exclusively on FIFO aging. This is a useful refinement of §5.2. A machine or algorithm change is not necessarily a change in observable statistics; inferred regime labels are uncertain and are not authenticated machine identities. Do not equate TRSE clusters with ADM A/B pathways.

For isolated practice research, consider whether retaining compatible learning experience across controlled regime changes reduces forgetting relative to fresh fitting or a simple recency-based baseline. Retention must respect the existing source cutoff, data roles, model topology, normalization and release policy. A stale configuration should not automatically regain authority when an old context appears to recur. Store provenance and allow uncertain or unmatched contexts rather than force every observation into a known category. The research question is knowledge retention, not immediate application of an old active configuration.

### 5.11 Continuous evaluation: sequential inference is not a reusable holdout

Gemini identified a genuine general issue: repeatedly choosing experiments based on feedback from a finite validation set can bias later estimates. This is an issue for any adaptive learning research, not proof that TFM has already suffered it. Dwork et al. [R16] describe methods for preserving validity in adaptive data analysis. Ramdas et al. [R17] review safe anytime-valid inference, which accommodates optional stopping under its specified assumptions. These are distinct problems. A sequential test on accumulating, appropriately controlled evidence is not a license to repeatedly query a fixed reserved dataset. SPRT or e-values alone do not solve adaptive reuse; there is no universal number of queries at which a holdout is 'spent'.

For Alpha's future research review, distinguish development replay from reserved comparison and operational observation. Preserve existing chronology, access and historical-release policy. Keep a record of what evidence was exposed, to whom and when. If a future statistical method is considered, its assumptions about observation dependence, selection, stopping and adaptive queries must be stated explicitly. Do not introduce a new promotion threshold, change the existing gate or create an extra acceptance test under this note. The original walk-forward route remains the authority for the registered research.

### 5.12 Integrated negative controls: a research instrument after integration

Gemini suggested running the integrated learning architecture on independent null streams. This extends TFM's earlier Monte Carlo research rather than replacing it. A controlled uniform or cryptographically generated practice stream can provide known experimental conditions. A single run is one observation, not the exact false-discovery floor of a complex adaptive system. Replicated runs, reproducible provenance, a clearly defined statistic and uncertainty estimates are needed to characterize a null distribution. The complete adaptive process, not only a favorable output, is the object of such an experiment.

This belongs to future isolated methodological research after the existing loop is connected. No new per-component predictive-performance hurdle, launch request or change to the owner's current implementation sequence is implied. A negative control measures the behavior of the research process under its defined null; it cannot determine the actual hidden mechanism of an external source.

## 6. Proposed Chapter 14 extension: observe → hypothesize → experiment → learn

```mermaid
flowchart TD
    A[Step 5 or Selfplay model training] --> B[Chapter 14 model-bound diagnostics]
    B --> C[Typed hypothesis and candidate settings]
    C --> D[Authorized isolated experiment queue]
    D --> E[Selfplay / common trainer / Optuna]
    E --> F[Run-scoped results and diagnostic evidence]
    F --> B
    F --> G[Existing walk-forward evaluation]
    G --> H[Existing approval and WATCHER application]
    H --> I[Operational TFM learning loop]
    I --> J[Chapter 13 outcome and regime feedback]
    J --> I
    J -. Authorized research context only .-> C
```

The inner experimental cycle is proposed. The authority and operational roles shown are the existing intended design, not a claim that every dispatch link already works. Chapter 13's reserved/live outcome data is not exposed to the exploration loop by the dotted conceptual arrow: only allowed contextual or disposition information passes under the governing contract.

### 6.1 Experiment contract (conceptual, not a second parameter registry)

Extend the existing parameter vocabulary and record formats; do not invent a competing registry. A candidate record should identify its diagnostic evidence and parent run/checkpoint, typed supported settings, data role/cutoff, resource budget, and intended behavior. An execution result should include the effective resolved settings and checkpoint identity, diagnostics, completion/failure status and experiment lineage. Persist the three-value audit already specified in G9: recommended, approved/applied, and effective. Use the existing model-binding and feature-schema identity work rather than duplicate it.

A recommendation that names a currently unsupported capability should be recorded as `unsupported` or a future research lead, not as an applied change. A failed trial is evidence for subsequent investigation, not a reason to silently bench a family. A developer must implement and review new model capabilities before a learner can select them. The agent proposes options, not executable code edits.

### 6.2 Permission to experiment versus permission to deploy

The existing Chain C boundary filters parameters to the receiving step's declared interface. It was retained to prevent ungoverned dispatch changes and misleading applied-parameter logs. In current code, the Step 5 manifest does not expose the six advisory fields (`normalize_features`, `nn_activation`, `learning_rate`, `dropout`, `n_estimators`, `max_depth`) through `default_params`. D-23/G11 already tracks the route. [T13–T15]

The proposed resolution is **not** to remove that filter. Instead, give the isolated experimental path a declared, bounded, typed vocabulary derived from the same source of truth. Some options already exist in the common trainer and Selfplay NN option dictionary; others require new model support. Distinguish available-in-trainer, available-in-experiment-runner, and authorized-for-operational-use. Preserve current defaults, owner authority, and a verified effective-value record. If an option is not effective on a path (for example mini-batch size under full-batch execution), say so in its result.

### 6.3 Why the isolated lottery structure matters

The owner explicitly includes the separate synthetic practice environment in the research architecture [T16]. The repository also provides run-copy and walk-forward instruments that separate historical training, labels, and grade observations [T11, T12]. They give a practical place to exercise the proposed experimental freedom. The historical isolation also avoids replacing the active model on every experimental fit.

It is important to preserve both **data isolation** and **execution isolation**. A new output directory alone does not prevent a subprocess from writing fixed relative artifact paths or using host-wide RAM disks, GPU caches, Optuna journals or shared service state. The November 22 thin-path map explicitly noted that some WATCHER and launcher paths could not be isolated as then written. A later Step 3 test fix addressed host-wide preload interference on its exercised path; do not assume that closes every isolation surface. The experiment runner should use existing isolated routes, verify output/path boundaries and resource ownership, and avoid main-tree/live model writes and unauthorized rig launches. Use synthetic fixture data for software checks where appropriate. Distinguish such fixtures from synthetic practice episodes whose purpose is learning. Dataset isolation is necessary but not sufficient: the practice data, labels, models, study journals, output artifacts, logs and dispatch identity must remain associated with their intended environment.

| Zone | Role | Allowed influence |
|---|---|---|
| Isolated exploration | Permitted historical and synthetic practice experience, model diagnostics, research candidates | Run supported experiments within authorized budget and data scope |
| Existing evaluation | Separate walk-forward assessment | Compare candidates with incumbent using existing promotion rules |
| Operational execution | WATCHER and active TFM loop | Apply owner-approved settings and grade new observations |

### 6.4 Ownership and scope of the proposed extensions

| Responsibility | Owning architectural area | Chapter 14's contribution |
|---|---|---|
| Diagnose training behavior | Chapter 14 | Model-bound measurements, why-reports and research hypotheses |
| Run authorized learning experiments | Selfplay / existing experiment runner | Diagnostic evidence and supported option suggestions |
| Model representation and objective | Shared trainer and model factory | Inspect training behavior and compare research alternatives |
| Research scheduling / resource allocation | Existing scheduler and Selfplay | Explain cost and diagnostic completeness |
| Retained experience | Existing research artifacts and lineage | Investigate forgetting and compatibility |
| Evaluation and authorization | Existing Chapter 13 / walk-forward / owner route | Report diagnostics; no competing promotion authority |
| Operational dispatch | WATCHER | Observe actual effective configuration; never bypass manifest boundaries |

The extension is Chapter 14-centered, not Chapter 14-owned end to end. This avoids creating an all-powerful diagnostic agent or duplicating the existing learning loop. No system is permitted to modify its own source code autonomously.

## 7. Suggested future research sequence (not a delivery schedule)

| Phase | Scope | Evidence of engineering completion |
|---|---|---|
| A — Complete current work | Existing TODO including R-22, D-23/G11, LL-16 as scheduled | Selected settings reach actual training; model-bound diagnostic records; existing feedback and promotion path |
| B — Reuse current experiment surface | Chapter 14 evidence produces bounded proposals for already supported settings | Valid experiment dispatch, reproducible effective values, isolated output, no production changes |
| C — One architecture alternative | Compact residual MLP beside current MLP | Model loading, serialization, normalization, diagnostics and attribution compatibility |
| D — Retention experiments | Replay, compatible warm-start settings, regime-indexed retention | Data provenance, chronology and lineage intact; same existing research/evaluation route |
| E — Broader representation research | Cohort context, multi-task heads, ranking objectives, PBT as separately scoped candidates | Each supported research capability is executable and observable; existing evaluation route retained |
| F — Learning efficiency | KataGo-inspired budget and evidence-quality studies in isolated practice | Resource accounting and experiment identity remain truthful; no coverage shortcuts |
| G — Cross-cutting methodology | Adaptive evaluation review and replicated integrated negative controls | Existing authority and data boundaries preserved; no new promotion gates |

Phase A is not new work; do not use this table to reschedule Alpha. The November 29 TODO entry explicitly places this research after Item 7, with R-22, D-23/G11, G7–G9/LL-16 and Items 6–7 as prerequisites [T18]. Phases B–G are an illustrative ordering for review, not individual TODO items or authority to implement. The remaining phases are suggestions for future owner direction. A practical first extension would reuse current supported switches and model-bound why-reports, not simultaneously add new architecture families, optimizers, replay, and dispatch changes. Compare configurations through the existing walk-forward framework, not a separate per-layer or per-component hit-rate acceptance rule.

## 8. Review questions for Alpha (when owner requests review)

1. Which proposed experimental capabilities are already implemented or scheduled under the current TODO and the parameter-vocabulary work? Cross-reference IDs rather than creating duplicates.
2. Can existing Selfplay NN options and common training code provide the first bounded diagnostic-guided experiments without a new runner or duplicate parameter registry?
3. Which isolation boundaries are already enforced and which are only assumptions in the current experimental environment?
4. Which Chapter 14 evidence is available for individual trials versus final checkpoints, and which measurements are associated with the restored best model?
5. If the owner later authorizes a residual MLP candidate, what is the smallest compatible addition to the model factory, checkpoint and diagnostic contracts?
6. How would retention and multi-task experiments fit the existing data-release and walk-forward authority rules?

7. Which KataGo concepts are genuinely new relative to the current code and prior research, and which are already recorded under different terminology?
8. Can contextual representation research define a meaningful, order-invariant group without introducing batch/shard dependence or future information?
9. How can resource allocation and experiment provenance remain separate from evidence quality and certified coverage?
10. Which experience-retention and statistical-evaluation questions belong to existing contracts rather than a Chapter 14 implementation?

There is no requested ruling, code review, launch, implementation or schedule change attached to this document. Alpha should assess it at the owner's chosen time.

## 9. Source record and limitations

### TFM source anchors

Inherited T1–T15 code/document references refer to the v1.0 pinned public revision; T16–T19 refer to the owner-vision revision. The updated note does not claim a fresh line-by-line audit of all inherited source. Historical documents may cite older source line numbers. Link destinations are repository file paths at that revision, not claims about private VM state.

- **[T1]** [`CLAUDE.md`, owner learning-loop direction](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/CLAUDE.md#L43-L71).
- **[T2]** [`docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`, November 24 amendment](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md#L10-L36).
- **[T3]** [`models/wrappers/neural_net_wrapper.py`, architecture](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/models/wrappers/neural_net_wrapper.py#L38-L79).
- **[T4]** [`meta_prediction_optimizer_anti_overfit.py`, sampled settings](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/meta_prediction_optimizer_anti_overfit.py#L2598-L2615) and [final fit](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/meta_prediction_optimizer_anti_overfit.py#L1948-L1970).
- **[T5]** [`train_single_trial.py`, normalization, NN build and training](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/train_single_trial.py#L493-L815); [`adaptive_meta_optimizer.py`, capacity planning](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/adaptive_meta_optimizer.py#L842-L889).
- **[T6]** [`docs/CHAPTER_6_AUDIT.md`, B3](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/docs/CHAPTER_6_AUDIT.md#L195-L207); [corrections register R-22](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/docs/CHAPTER_CORRECTIONS_REPORT_20261111.md#L176-L178).
- **[T7]** [`training_diagnostics.py`, hook attachment](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/training_diagnostics.py#L840-L915) and [NN diagnosis/layer health](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/training_diagnostics.py#L1016-L1138).
- **[T8]** [`watcher_policies.json`, benching and why-report defaults](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/watcher_policies.json#L165-L173); [W3 model-bound report commit](https://github.com/mmercalde/prng_cluster_public/commit/2b03fe873241804d512027721dc1cabc3d612fcd).
- **[T9]** [`docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md`, corrected retry description](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md#L1698-L1716); [LL-8 attribution cycle](https://github.com/mmercalde/prng_cluster_public/commit/a85adb196adf703c500a4c0cbdfae505d560fe18).
- **[T10]** [`inner_episode_trainer.py`, NN options](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/inner_episode_trainer.py#L129-L148); [Item 3 Selfplay NN commit](https://github.com/mmercalde/prng_cluster_public/commit/5c0e8d21c33448c81a66a73b086f0683e2426193).
- **[T11]** [`scripts/diagnostics/e2e_walk_forward.py`, driver description and L1–L6](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/scripts/diagnostics/e2e_walk_forward.py#L1-L55).
- **[T12]** [`docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md`](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md#L1-L30) (historical architecture map; not current status for every item).
- **[T13]** [`docs/CLAUDE_CODE_INSTRUCTIONS_CHAIN_C_TRUTHFULNESS_HOTFIX.md`](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/docs/CLAUDE_CODE_INSTRUCTIONS_CHAIN_C_TRUTHFULNESS_HOTFIX.md#L23-L44); [`agents/watcher_agent.py`, manifest filter](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/agents/watcher_agent.py#L2195-L2201); [Step 5 manifest](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/agent_manifests/reinforcement.json#L173-L189).
- **[T14]** [`docs/CHAPTER_CORRECTIONS_REPORT_20261111.md`, D-23](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/docs/CHAPTER_CORRECTIONS_REPORT_20261111.md#L536-L539).
- **[T15]** [`docs/drafts/loop_v1/AUTONOMY_SWITCH_MAP_20261123.md`, G1–G12](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/docs/drafts/loop_v1/AUTONOMY_SWITCH_MAP_20261123.md#L238-L253); [`docs/TODO_CONSOLIDATED.md`, current additions](https://github.com/mmercalde/prng_cluster_public/blob/4135951527ba06846d910ee5e1c81af958f5025f/docs/TODO_CONSOLIDATED.md#L117-L133).

- **[T16]** [Owner-adopted research philosophy and addendum A1–A4](https://github.com/mmercalde/prng_cluster_public/blob/dd49f6470f82b61e814512c3aacb7eb0074abd15/docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md#L145-L157), including synthetic practice and search philosophy.
- **[T17]** [Owner vision commit dd49f64](https://github.com/mmercalde/prng_cluster_public/commit/dd49f6470f82b61e814512c3aacb7eb0074abd15), including identical vision in CLAUDE.md and AGENTS.md and use-every-core direction.
- **[T18]** [Consolidated TODO at owner-vision revision](https://github.com/mmercalde/prng_cluster_public/blob/dd49f6470f82b61e814512c3aacb7eb0074abd15/docs/TODO_CONSOLIDATED.md#L117-L134), registered Chapter 14 research after Item 7.
- **[T19]** [Step 1 search record and rerun proposal v1.0](https://github.com/mmercalde/prng_cluster_public/blob/dd49f6470f82b61e814512c3aacb7eb0074abd15/docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md), a design record, not a claim of completed deployment.

### Research bibliography

- **[R1]** Silver, D. et al. (2016). *Mastering the game of Go with deep neural networks and tree search*. Nature 529, 484–489. [DOI](https://doi.org/10.1038/nature16961).
- **[R2]** Silver, D. et al. (2017). *Mastering the game of Go without human knowledge*. Nature 550, 354–359. [DOI](https://doi.org/10.1038/nature24270); [PubMed](https://pubmed.ncbi.nlm.nih.gov/29052630/). Primary paper; establishes the search/learning loop and unified network.
- **[R3]** Google DeepMind (2017). [*AlphaGo Zero: Starting from scratch*](https://deepmind.google/blog/alphago-zero-starting-from-scratch/). Author explanation of architecture and iterative self-play.
- **[R4]** Akiba, T. et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD. [arXiv:1907.10902](https://arxiv.org/abs/1907.10902).
- **[R5]** He, K., Zhang, X., Ren, S., Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR. [Proceedings](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
- **[R6]** Gorishniy, Y., Rubachev, I., Khrulkov, V., Babenko, A. (2021). *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 34. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html). Particularly relevant to TFM's structured inputs.
- **[R7]** Schaul, T., Quan, J., Antonoglou, I., Silver, D. (2016). *Prioritized Experience Replay*. ICLR. [arXiv:1511.05952](https://arxiv.org/abs/1511.05952).
- **[R8]** Kirkpatrick, J. et al. (2017). *Overcoming catastrophic forgetting in neural networks*. PNAS 114, 3521–3526. [DOI](https://doi.org/10.1073/pnas.1611835114).
- **[R9]** Sundararajan, M., Taly, A., Yan, Q. (2017). *Axiomatic Attribution for Deep Networks*. ICML, PMLR 70, 3319–3328. [Proceedings](https://proceedings.mlr.press/v70/sundararajan17a.html).
- **[R10]** Jaderberg, M. et al. (2017). *Population Based Training of Neural Networks*. [arXiv:1711.09846](https://arxiv.org/abs/1711.09846); [DeepMind explanation](https://deepmind.google/blog/population-based-training-of-neural-networks/).
- **[R11]** Caruana, R. (1997). *Multitask Learning*. Machine Learning 28, 41–75. [DOI](https://doi.org/10.1023/A:1007379606734).
- **[R12]** Burges, C. et al. (2005). *Learning to Rank using Gradient Descent*. ICML. [Microsoft Research](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/).

- **[R13]** Wu, D. J. (2019). *Accelerating Self-Play Learning in Go*. [Primary paper, arXiv:1902.10565](https://arxiv.org/abs/1902.10565). Sections 3–5 describe the general and Go-specific improvements and results; the abstract and introduction give the ELF OpenGo compute comparison.
- **[R14]** Zaheer, M. et al. (2017). *Deep Sets*. NeurIPS 30. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html).
- **[R15]** Li, L. et al. (2018). *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization*. JMLR 18(185), 1–52. [Paper record](https://jmlr.org/papers/v18/16-558.html).
- **[R16]** Dwork, C. et al. (2015). *The reusable holdout: Preserving validity in adaptive data analysis*. Science 349, 636–638. [PubMed](https://pubmed.ncbi.nlm.nih.gov/26250683/).
- **[R17]** Ramdas, A., Grünwald, P., Vovk, V., Shafer, G. (2023). *Game-Theoretic Statistics and Safe Anytime-Valid Inference*. Statistical Science 38(4). [arXiv:2210.01948](https://arxiv.org/abs/2210.01948).
- **[R18]** California State Lottery, *Daily & SuperLotto Plus Draw Procedures*, effective June 9, 2021. [Official procedural document, previously reviewed](https://static.www.calottery.com/-/media/Project/calottery/PWS/PDFs/RFP-Documents/DAILY--SLP--06-2021_for-RFP-ij.pdf). Retained source from the earlier discussion, not newly re-audited for v2.0.
- **[R19]** California State Lottery, [Daily 3 official game information](https://www.calottery.com/en/draw-games/daily-3), accessed November 29, 2026. Automated draw machines and randomized choice of draw method.

### Independent review record

- **[E1]** Gemini initial TFM vs. AlphaGo Zero assessment, owner-supplied text (`Pasted text(2).txt`), November 29, 2026.
- **[E2]** Gemini revised assessment, owner-supplied in the same conversation, November 29, 2026. Documents corrected premises, novelty audit and explicitly limited repository access. Neither assessment is a published empirical study or an authority document; preserve them as external review input.

**Research scope and disclosure.** This is a focused literature-informed architectural note, not a systematic review or a formal Team Beta implementation ruling. Published findings describe their respective domains; the proposed TFM adaptations are engineering hypotheses. Public repository source and records were inspected; private owner source documents, the current VM checkpoint, Alpha's uncommitted work, and live service state were not independently accessible. The Nature full-text page was blocked by a redirect; the public paper search excerpts, PubMed record and DeepMind author explanation were used for the comparison. No runtime experiments, deployments, repository edits, or GPU launches were performed. Suggested research ordering and experiment-contract details are Beta's proposals, not owner-approved decisions. For v2.0, the original proposal was reopened in full; the owner addendum and two Gemini assessments informed the changes. The KataGo primary paper, Deep Sets, Hyperband, reusable-holdout and anytime-valid inference publication records and official Daily 3 page were checked. The owner-vision commit and relevant contract/TODO excerpts were inspected in the preceding review; inherited v1.0 source references are retained rather than silently updated. No claim is made that an entire synthetic practice stack or every experimental dispatch surface has been verified on VM101. The proposed research ordering and boundaries are Beta's suggestions, subject to owner direction. No specific transfer outcome, compute reduction or predictive gain is asserted.

## 10. Closing position

TFM already contains the machinery for a promising extension to its training process: mathematical discovery, learned survivor evaluation, continual configuration exploration and diagnostic observation. AlphaGo Zero provides a useful precedent for integrating search with repeated learning; tabular residual networks, continual learning, multi-task learning and PBT provide established technical directions for future investigation.

The specific proposed contribution is to turn Chapter 14's model-bound observations into **supported experimental hypotheses**, tested in isolation and evaluated through TFM's existing learning loop. Retain the executable interface boundary, broaden experimental options deliberately, and record what really ran. KataGo provides an additional precedent for improving the efficiency of the learning process, not just the scale of compute. The owner-adopted philosophy and revised external review provide a common architectural vocabulary. Complete the current architecture first; review this expanded extension after the existing prerequisites and Item 7, when the owner chooses.

**Discover the limits through research, not assumption.**
