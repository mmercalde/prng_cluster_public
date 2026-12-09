# TFM Scientific Observation Console
## Illustrated O2 design addendum and O1 courtesy review — v1.0

**Author:** Team Beta  
**Recipient:** Team Alpha and project owner  
**Date:** December 8, 2026  
**Reviewed revision:** `391b6c8` (`mmercalde/prng_cluster_public`)  
**Classification:** Research design; no implementation or deployment authority  
**Owner direction:** **Telemetry first.** Existing build order unchanged.

---

## 1. Purpose and governing direction

The Scientific Observation Console is an independent instrument for observing how TFM searches, trains, evaluates and learns. It is not a controller and is not a separate promotion authority. Its role is to expose scientific evidence, not to manufacture conclusions from incomplete data.

O1 has established the synthetic prototype. The next priority is to connect SER8 to genuine, verified, completed diagnostic artifacts (O2), then extend observation to bounded live telemetry (O3) in accordance with the existing phase plan. The expanded visualization vision should be preserved, but visual sophistication must not delay the acquisition of trustworthy telemetry.

This addendum elaborates the existing B110–B115 and B126 research track. It does not establish a second Console, change Chapter 14's authority, introduce new GPU experiments, or advance a new archive project ahead of telemetry.

## 2. O1 courtesy review

**Disposition: NO OBJECTION to the architectural direction and synthetic prototype.**

The landed source includes a four-quadrant static browser application, standard-library loopback HTTP server, synthetic fixtures, panel-level provenance, theme and collapse controls, pool-percentage demonstration, infrastructure strip and event timeline.

| Surface | O1 assessment |
|---|---|
| Q1 candidate landscape | Consistent with synthetic-only 1,000-cell visualization and aggregate pool presentation |
| Q2 model diagnostics | Existing chart and effective-configuration presentation provides a foundation for real telemetry |
| Q3 Selfplay laboratory | Synthetic historical/practice activity and failure state represented |
| Q4 evaluation | Synthetic learning curves, sample counts and intervals; no new gate authority |
| Infrastructure and event strip | Present with explicit stale/unavailable states |
| Provenance and synthetic identification | Present at page, card and panel level |
| Independence | Loopback server and locally hosted assets; no production control route in inspected server |

Alpha reported 57/57 tests in both invocation modes, four red/green proof sets (13/13, 13/13, 16/16, 14/14) and 15/15 planted bugs caught. Beta inspected selected landed source and reports, but did not independently execute the suite or inspect the running host. This is a courtesy design review, not security certification.

### O2 transition findings

1. **Calibration:** B118 remains open. A score or confidence value is not a calibrated probability. In O1 the synthetic labels make invented figures appropriate for demonstration; in O2 the interface must distinguish real estimates, calibrated probabilities and unavailable values. Stage-specific estimates cannot inherit the final pool's calibration without evidence for those stages. The synthetic 1,000-cell heatmap must not become a view of unreleased production candidate details.
2. **Integrity:** the O1 server marks a changed hash but can still return parsed data (`serve.py:563–564,609`). For O2, a mismatch must disqualify the artifact from trusted comparison and replay. A quarantined inspection view, if provided, must be clearly separate from verified evidence.
3. **Historical status:** completed historical artifacts are not stale simply because of their age. Distinguish immutable historical records from the freshness of a live observation channel. Keep capture time, copy time and receive time separate.
4. **Family support versus missing capture:** O1's Q2 renderer can say “not provided by this model family” when a field is absent (`static/app.js:356–359`). In O2 distinguish an inapplicable metric from a supported metric that was not recorded, not yet available, or invalid.

These are transition requirements/recommendations for the existing track, not requests to reopen O1 or reprioritize the master build order.

## 3. Telemetry architecture — first priority

```mermaid
flowchart LR
 A[Zeus / VM101: completed diagnostics] --> B[SER8: verified ingestion and local cache]
 B --> C[Read-only browser: four quadrants]
```

*Figure 1. Proposed architecture; arrows represent one-way observation flow, not control. O2 uses completed artifacts. O3 live publishing is future work.*

### 3.1 Minimal O2 vertical slice

1. Select one preserved Step 5 experiment and locate its completed diagnostic artifacts and verified model metadata.
2. Copy permitted, closed artifacts to SER8 under the existing preservation and manifest contract.
3. Validate source/copy identities and parse the known artifact schemas. Produce an observation-only local representation.
4. Populate Q2 with the genuine model identity, effective configuration and available training measurements. Display missing values explicitly.
5. Verify that the same view works without access to VM101 or the GPU fleet.
6. Extend to other completed experiments using the same ingestion and validation path.

This is a proposed first vertical slice, not a new implementation authorization. Other quadrants may consume existing permitted completed records as their adapters become available. Do not wait for every advanced visualization before making authentic measurements visible.

### 3.2 Responsibilities

| VM101 / Zeus | SER8 |
|---|---|
| Existing TFM computation | Observation ingestion and local cache |
| Existing authoritative diagnostic records | Schema adaptation and provenance checks |
| Completed artifact publication/copy at approved boundaries | Rendering, comparison and replay |
| Later: bounded metric export at existing measurement boundaries | Later: one-way live observation |

No browser-driven GPU polling, direct active production SQLite access, continuous tensor transfers or reverse dispatch channel. Console failure, receiver outage and slow browsers must not block computation. A powered-off fleet must not prevent historical inspection.

### 3.3 Observation record contract

Use existing schemas where possible; the following is a conceptual adapter envelope, not an imposed production schema.

| Field/group | Meaning |
|---|---|
| schema/version | Format and measurement definition |
| classification | Synthetic, historical or live |
| source identity | Run, model family, trial, checkpoint, experiment and relevant source revision |
| data identity | Dataset/split identity and applicable feature/target definitions |
| sample identity | Epoch/round, phase, sequence, and measurement scope |
| time | Source measurement, artifact completion, copy and receive times where known |
| provenance | Original artifact path/identifier, manifest identity, SHA-256 and verification result |
| configuration | Selected, approved where applicable, configured, effective; no implied approvals |
| measurements | Units, values, validity and missing/inapplicable reasons |

Do not merge different trials, models or phases into one uninterrupted series. Distinguish normalized loss from raw-scale loss, validation from test, and final epoch from restored best checkpoint. Keep timing and measurement definitions with the data, not just the chart.

## 4. Effective Neural Architecture — the centerpiece of Q2

```mermaid
flowchart LR
 I[Input: 89] --> H1[Hidden 1: 191]
 H1 --> H2[Hidden 2: 147]
 H2 --> H3[Hidden 3: 89]
 H3 --> O[Output: 1]
 H1 -. selected layer .-> D[Inspector: dimensions, weights, gradients, activations]
```

*Figure 2. Design mockup only. Dimensions illustrate a previously reported Optuna-selected configuration, not a verified live network or a reconstructed checkpoint. Drawn nodes and connections are schematic. The linear parameter count includes biases, not normalization parameters.*

### 4.1 Dynamic topology

Construct the diagram from the actual model or verified checkpoint-associated effective metadata. Never substitute an Optuna suggestion for a model that was actually built. Show input dimension, hidden widths, activation, normalization, dropout, output shape and supported graph connections. Distinguish topology verified by checkpoint tensor shapes from settings requiring configuration or model construction evidence; weights alone cannot identify activation, dropout or all graph edges.

Use a compact graphical representation with explicit true dimensions. A layer with 191 units does not need 191 visible dots. Connection lines are schematic unless an actual weight statistic is deliberately mapped to them. Allow later residual paths, multiple heads and JEPA components when these architectures are supported and their representation contracts exist. No future model family is authorized by this design.

### 4.2 Layer selection and drill-down

| Measurement | Initial source | Availability limitation |
|---|---|---|
| Dimensions and linear parameter counts | Verified topology/checkpoint | Actual graph evidence needed for complex architectures |
| Weight histogram and norms | Saved checkpoint, safe offline extraction | Represents saved state only |
| Gradient statistics | Chapter 14 records | Cannot infer from final weights |
| Activation statistics | Existing diagnostic capture | Cannot infer historical values from final checkpoint |
| Inactive/dead-unit measurement | Recorded metric and definition | Linear preactivation zeros are not proof of permanently dead neurons |
| Feature attribution | Existing named-feature report | Attribution is not a causal performance guarantee |
| Weight changes over epochs | Recorded snapshots or measured deltas | Cannot reconstruct a missing trajectory |

If an artifact contains a Python-pickled model, do not blindly deserialize it in the web server. Use a trusted, isolated offline extraction process with restricted loading where supported, and hand the browser only validated observation data. No raw checkpoint loading per browser request.

### 4.3 Visual semantics

The layer selection highlight indicates the selected UI element, not neuron health. Future activity colors must have a documented quantity, units, scale, and time scope. Missing values must never be painted as inactive. Compare scales consistently across runs. The visual appearance of a network is not evidence that it predicts well.

## 5. Three observation modes

### 5.1 Snapshot — O2

Select a completed run and model family. Render the effective topology, model identity, selected/effective settings, checkpoint-derived statistics and available Chapter 14 report. Mark all final or restored-best measurements with their source state. A snapshot requires no retraining.

### 5.2 Historical comparison and replay — O2

```mermaid
flowchart TD
 A[Experiment A: verified snapshot] --> C[Side-by-side comparison]
 B[Experiment B: verified snapshot] --> C
 C --> R[Recorded epoch timeline: play, pause, seek]
 R --> M[Available measurements and diagnostic events]
```

*Figure 3. Design mockup. Both example architectures and loss curves are schematic; these are not results from the eleven experiments. The epoch marker represents an operator-selected recorded boundary, not a simulation of missing training data.*

Provide side-by-side views and an epoch selector with play/pause and seek where genuine time series exist. The UI displays recorded measurements at their real sample boundaries; do not fabricate intermediate values, gradient histories or weight movement. Align comparisons by declared epoch/step or wall-clock coordinates, without implying that distinct runs have synchronized training trajectories. Distinguish restored best checkpoint, terminal epoch and intermediate sampled state.

Overlay existing Chapter 14 why-report events and configuration recommendations only when they are bound to an identifiable run/model and timestamp or epoch. Display whether a recommendation was approved and actually applied when that evidence exists. A recommendation created after training must not be presented as though it occurred during training.

### 5.3 Live observation — O3, not O2

The network diagram describes the model instantiated for the current fit. Ordinary training changes weights and recorded activity, not topology; a new architecture/trial creates a new model identity. Use bounded updates at existing diagnostic boundaries and decouple producer sampling from browser rendering. Start with existing records; consider a small publisher only for demonstrated gaps. Retain source sequence/timestamps, report gaps and staleness, and never make production wait on a receiver.

Transport selection and overhead measurements remain governed by the original O3/O4 plan. No new telemetry instrumentation or GPU polling is authorized by this addendum.

## 6. First historical collection: eleven Step 5 experiments

The owner has already authorized preservation of the original eleven runs. Use verified copies after the existing preservation operation, not active scratch files. Relevant source locations as reported by Alpha:

- Nine replicates: `/mnt/scratch/step5_replicates_20261208`
- Seed-42 rerun: `/mnt/scratch/step5_rerun_20261208`
- Original run: `/home/michael/run06r2c_20261206`

The owner ruling is recorded as `logs/e2e_session/OWNER_RULING_step5_experiments_preservation_20261208.txt`. Alpha reported that the files were protected from routine cleanup; Beta has not independently verified the destination archives or their manifests.

### 6.1 Priority inventory

Identify all available selected/effective settings, model checkpoints, study/trial records, split information, loss and learning-rate histories, gradient/activation diagnostics, attribution, tree counts, and why-reports. Record availability and measurement scope for each model/run. Absence of a measurement is a valid inventory result.

### 6.2 Why these runs matter

The PRE CatBoost checkpoints were configured at 200 iterations and depth 8 despite varying selected settings. POST checkpoints used the selected settings. Both PRE and POST retained fewer trees under best-model selection in most runs. The console should expose selected, configured and retained complexity as distinct fields. R-22 provides a concrete test case for effective-configuration fidelity, not evidence by itself of improved held-out performance.

The NN was positive in 10/11 held-out survivor R² measurements, including all six POST runs; groups overlap and splits were unmatched. B116 records 37 constant features out of 89 in the original run. Keep these diagnostics separate from pool hit rate and standing walk-forward evaluation. No additional replicate or controlled training job is needed to build O2.

## 7. Proposed O2 acceptance evidence

These are suggested review targets for the existing B111 work, subject to Alpha's reconciliation and owner authorization.

| ID | Evidence |
|---|---|
| O2-A | At least one genuine completed experiment is displayed on SER8 with verified provenance and authentic Q2 data. |
| O2-B | Model identity and actual topology match source evidence; selected/effective mismatch is visible on an applicable PRE run. |
| O2-C | Missing, inapplicable, invalid, synthetic, historical and live states are not conflated. |
| O2-D | Hash mismatch or model/run mismatch excludes data from trusted comparisons; no silent substitution. |
| O2-E | Historical replay displays only recorded measurements; missing epochs remain explicitly missing. |
| O2-F | Offline comparison preserves separate model/run identities, measurement definitions and units. |
| O2-G | Console works from verified local copies with production and GPU fleet inaccessible; no live DB or device reads. |
| O2-H | No calibrated production probability is asserted without B118 evidence; no unauthorized production candidate detail is served. |
| O2-I | Storage, ingestion and browser resource use are bounded; malformed inputs fail locally without breaking unrelated panels. |

Start with O2-A and the real-data path. The additional visual capabilities are incremental targets, not prerequisites for first useful telemetry. Existing O1 regression evidence should be retained. No new gate outside Item 7 is created.

## 8. Existing-record reconciliation and sequencing

| Record | Relationship |
|---|---|
| B110 | O1 offline prototype, landed `391b6c8` |
| B111 | O2 historical artifacts and replay — primary scope of this addendum |
| B112–B115 | Later Console phases and owner questions; retain existing governance |
| B118 | Pool probability and calibration; no shortcut via UI labels |
| B126 | Expanded vision — elaborated here, not duplicate work |
| B116 | Existing Step 5 diagnostic research evidence |
| R-22 | Chosen/effective configuration fidelity |
| Chapter 14 | Measurement and diagnostic recommendations, not Console control |

**Recommended sequence within Console track:** verified genuine telemetry → effective topology snapshot → comparison → recorded replay → bounded live observation under O3. Keep the broader visual vision intact, but do not make it a reason to delay real-data integration. No master build-order change, no additional GPU jobs and no independent archive project are requested.

## 9. Sources and review limits

Pinned repository references:

- [Original Console proposal v1.0](https://github.com/mmercalde/prng_cluster_public/blob/391b6c8/docs/research/console/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_PROPOSAL_v1_0.md), especially §§4, 7–10 and 13.
- [Expanded Console vision](https://github.com/mmercalde/prng_cluster_public/blob/391b6c8/docs/research/console/BETA_NOTE_CONSOLE_VISION_AND_STEP5_FOLLOWUP_20261208.md), §C1–C7.
- [O1 build report](https://github.com/mmercalde/prng_cluster_public/blob/391b6c8/docs/drafts/console_v1/O1_BUILD_REPORT_20261208.md).
- [Landed O1 server](https://github.com/mmercalde/prng_cluster_public/blob/391b6c8/observation_console/serve.py), especially `build_panel`, `calibration_label`, `_summarise_q1_probability` and `Handler`.
- [O1 browser renderer](https://github.com/mmercalde/prng_cluster_public/blob/391b6c8/observation_console/static/app.js), especially `probFigure`, Q2 renderer and `load`.
- [Master TODO](https://github.com/mmercalde/prng_cluster_public/blob/391b6c8/docs/TODO_CONSOLIDATED.md), B110, B111, B118, B126.

Beta's source review was targeted and static. Alpha's checkpoint findings and test counts are reported evidence, not independently rerun. Host state, current archive verification and runtime performance were not examined. The illustrations are original design schematics supplied with this addendum, not screenshots or telemetry. The exact visual arrangement, color palette, layer selector and envelope fields are proposed design choices, not owner rulings.

**Team Beta — telemetry first.**
