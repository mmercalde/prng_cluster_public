# TFM SCIENTIFIC OBSERVATION CONSOLE
## Research Proposal v1.0

**Author:** Team Beta  
**Recipient:** Team Alpha and Project Owner  
**Date:** November 30, 2026  
**Classification:** Research and architectural proposal  
**Implementation authority:** None  
**Development sequencing:** Existing owner-approved build order unchanged.

## Prior record

### Searches and sources examined

Team Beta conducted read-only repository retrieval and targeted searches for dashboard, visualization, telemetry, observer, training diagnostics, replay and display-related material.

Repository surfaces examined:

- `docs/PROJECT_FILE_CATALOG.md`
- `docs/TODO_CONSOLIDATED.md`
- `docs/TODO_DISPLAY_AND_VISUALIZATION.md`
- `docs/CHAPTER_11_FEATURE_IMPORTANCE_VISUALIZATION.md`
- `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md`
- `docs/BACKLOG.md`
- `docs/LEADS.md`
- `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`
- `CLAUDE.md`
- `web_dashboard.py`
- `progress_display.py`
- `progress_monitor.py`
- `feature_visualizer.py`
- `docs/PROPOSAL_ZMQ_SQLITE_COORDINATOR_S158D_v1_0.md`

External research included Minigo/Minigui, CloudyGo, LizGoban, KataGo, ZeroMQ protocol documentation and browser Server-Sent Events documentation.

### Prior-record reconciliation

| Subject | Classification |
|---|---|
| Terminal progress monitoring | ALREADY RECORDED — December 2025 display TODO |
| GPU fleet dashboard | ALREADY RECORDED — existing web dashboard |
| Feature importance visualization | ALREADY RECORDED — Chapter 11 |
| NN training visualization | ALREADY RECORDED — Chapter 14 Phase 4 |
| TensorBoard integration | ALREADY RECORDED — Chapter 14 Phase 5, deferred |
| Selfplay learning loop | ALREADY RECORDED — current architecture reference |
| Off-host scientific observation console | NEW proposal |
| Unified four-quadrant observation display | NEW proposal |
| Full MOD 1000 candidate landscape | NEW visualization proposal |
| Independent telemetry transport | NEW proposal |
| Scientific session recording and visual replay | NEW proposal, subject to prior-record reconciliation by Alpha |
| Modification of existing owner rulings | NONE |

### Research limitations

Beta accessed the public repository through GitHub, not the canonical VM101 filesystem.

A comprehensive recursive search of every ruling, proposal, audit and exchange document was not possible. Public code search returned incomplete results.

Host state, private branches, operational logs, SER8 archives and uncommitted worktrees were not inspected.

Consequently, this is a research submission for Alpha's reconciliation, not a completed implementation audit. Alpha should complete the remaining prior-record search before authorizing any implementation brief.

No external monitoring application was installed or benchmarked.

---

# 1. Executive summary

The project owner has expressed interest in the scientific monitoring displays used by the AlphaGo development team and their open-source equivalents.

The objective is not to reproduce a board-game interface.

The objective is to develop an independent scientific instrument through which researchers can observe TFM:

- Searching.
- Training.
- Evaluating candidate pools.
- Conducting Selfplay experiments.
- Detecting regime changes.
- Comparing experimental learning methods.
- Evaluating proposed changes.
- Improving its learning methodology over time.

TFM already contains significant visualization infrastructure. Beta recommends retaining useful existing components while establishing a modern, independent observation layer.

The central architectural principle is:

**TFM performs the computation. The observation console observes the computation. Neither depends on the other for continued operation.**

---

# 2. External research findings

## 2.1 Minigui — Minigo

Repository:

https://github.com/tensorflow/minigo/tree/master/minigui

Source examined:

https://github.com/tensorflow/minigo/blob/master/minigui/serve.py

Inspected source blob:

`d32a167ef4ad7e737515575431096f3dcb0521a0`

Minigui uses:

- Flask.
- Flask-SocketIO.
- Background tasks reading engine output.
- Subprocess-based engine communication.
- Structured messages delivered to the browser.
- Interactive analysis and visualization.

Its architecture demonstrates that a computational engine and its graphical presentation can be separated.

However, Minigui also sends commands back to its engine. TFM should not reproduce that authority relationship.

**Recommended adaptation:** reuse the architectural concept of independently updating graphical components, while making the TFM observation channel read-only.

## 2.2 CloudyGo

Repository:

https://github.com/sethtroisi/cloudygo

Source examined:

https://github.com/sethtroisi/cloudygo/blob/master/web/cloudygo.py

Inspected source blob:

`b0c4234b50772db5b340dc5d513f36d0005a352d`

CloudyGo provides a separate analytical perspective on the training process.

The repository contains Flask-based web components, SQLite-backed data management, caching and historical training-run organization.

**Recommended adaptation:**

- Historical experiment comparison.
- Model lineage visualization.
- Training-run archives.
- Longitudinal learning curves.
- Separation of current activity from historical research.

TFM should maintain an independent observation database rather than repeatedly query active production databases.

## 2.3 LizGoban

Repository:

https://github.com/kaorahi/lizgoban

LizGoban visualizes:

- Candidate evaluations.
- Search visit counts.
- Prior values.
- Search convergence.
- Consistency of estimates.
- Alternative candidate paths.

Its configurable analysis-update interval is particularly relevant.

A candidate's changing assessment is itself useful scientific information, independently of the final selected result.

**Recommended adaptation:** candidate evolution and historical inspection using controlled Selfplay and synthetic research data.

LizGoban uses GPLv3 licensing. Beta recommends borrowing architectural ideas rather than copying implementation code without a licensing review.

## 2.4 KataGo

Documentation:

https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md

https://github.com/lightvector/KataGo/blob/master/docs/GTP_Extensions.md

KataGo exposes structured evaluations for individual candidate moves and supports incremental analysis reporting.

The distinction between computational results and their graphical representation is directly relevant.

**Recommended adaptation:** a versioned observation schema containing explicitly identified metrics, instead of parsing human-readable terminal output as the long-term interface.

## 2.5 Research conclusion

The external projects provide four complementary precedents:

| Project | Architectural contribution |
|---|---|
| Minigui | Live browser communication |
| CloudyGo | Historical experiment analysis |
| LizGoban | Candidate evolution visualization |
| KataGo | Structured analytical telemetry |

TFM does not need their game-specific logic, Monte Carlo Tree Search implementation or Go board representation.

The proposed console adapts their observability principles to TFM's existing scientific architecture.

---

# 3. Existing TFM infrastructure

The existing repository contains approximately 2,260 lines in `web_dashboard.py`, 1,423 lines in `feature_visualizer.py`, and 337 lines in `progress_monitor.py`.

These are substantial existing assets.

## 3.1 Components worth retaining

- Flask application architecture.
- Plotly visualization functions.
- Existing GPU status presentation.
- Optuna convergence visualizations.
- Historical statistics presentation.
- Feature importance charts.
- Feature drift visualizations.
- Existing progress-record readers, where compatible.

## 3.2 Existing limitations

The inspected `web_dashboard.py` includes:

- A hard-coded two-second browser refresh in its base template.
- Reads of `/tmp/cluster_progress.json`.
- Direct access to Optuna SQLite studies for several plots.
- Administrative endpoints that change settings, clear progress and shut down the dashboard.

These are characteristics of the inspected source, not allegations of measured production problems.

The proposed scientific console should not inherit administrative authority or require repeated full-page refreshes.

Chapter 11 additionally records that its older feature visualization components are not directly invoked by the pipeline at the audited revision.

Chapter 14 already records planned training charts and optional TensorBoard support.

The new proposal should reconcile these earlier plans rather than establish duplicate visualization subsystems.

---

# 4. Proposed display architecture

The preferred presentation is a dedicated, full-screen browser interface suitable for a 4K display.

Four primary quadrants provide continuous scientific observation.

## Quadrant 1 — Candidate landscape

This is the conceptual equivalent of the AlphaGo board.

In synthetic and isolated Selfplay research, display:

- The complete 000–999 output domain as a 1,000-cell heatmap.
- Ranked candidate scores.
- Relative support distributions.
- Candidate-pool membership.
- Changes between experimental snapshots.
- Selected candidate inspection.
- Pool identity and originating experiment.

Candidate scores, normalized support and calibrated probabilities must remain distinct quantities.

A normalized score is not automatically a probability.

Where calibration has not been established, the display must say so rather than attach an unsupported probability interpretation.

Production observation should initially present aggregate pool characteristics, provenance, completion status and historical sealed outcomes rather than expose unreleased candidate details.

## Quadrant 2 — Neural learning and model diagnostics

Display available Chapter 14 telemetry:

- Training and validation loss.
- Convergence curves.
- Gradient statistics.
- Activation distributions.
- Dead or inactive neuron measurements, where supported.
- Learning-rate history.
- Training duration.
- Model family and checkpoint identity.
- Recommended, approved and effective configuration values where established.

Alternative model families may have different diagnostic information.

The display must not manufacture equivalent metrics where a model does not provide them.

Chapter 14 why-reports should be accessible through the corresponding model/run identity.

## Quadrant 3 — Selfplay research laboratory

Display:

- Current research episode.
- Completed and queued episodes.
- Experiment identity.
- Historical replay versus synthetic practice mode.
- Experimental configurations under evaluation.
- Model training progress.
- Research lineage.
- Challenger evaluation state.
- Experiment completion and failure reasons.

Practice-stream activity must remain visibly distinct from historical real-data evaluations.

Synthetic practice performance is evidence about the learning method under controlled conditions, not evidence about an external generator.

## Quadrant 4 — Learning performance and evaluation

Display aggregate, completed evaluation evidence:

- Incumbent and challenger comparisons.
- Historical pool hit rates.
- Applicable random baseline.
- Evaluation sample counts.
- Uncertainty intervals where supported.
- Model lineage.
- Evaluation and promotion history.
- Completed walk-forward results.
- Rejected or inconclusive experimental outcomes.

The display consumes the existing acceptance decisions. It does not establish an alternative promotion gate.

---

# 5. Additional monitoring regions

A compact strip beneath the main quadrants should display computational infrastructure:

- Node availability.
- GPU activity.
- Temperature and power.
- Worker state.
- Job throughput.
- Memory pressure.
- Coordinator health.
- Sieve or training progress.

A separate event stream should display:

- WATCHER events.
- Experiment lifecycle events.
- Model completion.
- Diagnostic-report availability.
- Regime notifications.
- Evaluation completion.
- Operator decisions already recorded by the authoritative system.

These events are observations, not executable instructions.

---

# 6. Physical deployment

## Preferred topology

**Zeus / VM101**

- Existing TFM computation.
- Existing authoritative artifacts.
- Minimal observation adapter, if required.

**GPU rigs**

- Existing computational workers.
- No dashboard server per worker.
- No browser-driven polling of individual GPUs.

**SER8**

- Telemetry receiver.
- Observation cache.
- Research history database.
- Browser server.
- Visualization and replay engine.

**Display**

- Browser in full-screen or kiosk mode.
- Local SER8 display or another LAN workstation.

SER8 is proposed because it removes dashboard rendering, historical analytics, browser requests and observation-database workload from VM101.

The owner may select another independent host.

SER8's own resource usage must also be measured if it concurrently runs local LLM workloads.

---

# 7. Telemetry architecture

## 7.1 Primary principle

Calculate once, publish once, display many times.

The display must consume existing measurements wherever possible.

It must not recalculate expensive computational results simply to update a chart.

## 7.2 Proposed first implementation

Begin with a read-only observation adapter consuming completed, existing artifacts and bounded progress records.

The SER8 receiver maintains a local cache.

Browser clients obtain their data from SER8, never directly from the production coordinator.

The browser should receive incremental updates without reloading the entire page.

Only if existing artifact-based observations prove insufficient should Alpha consider adding lightweight publishing at existing metric-production boundaries.

## 7.3 Transport alternatives

### Alternative A — Cached snapshots over HTTP

Advantages:

- Minimal dependencies.
- Straightforward debugging.
- Easy compatibility with the existing Flask code.
- Appropriate for infrequently changing measurements.

Disadvantages:

- Requires bounded polling.
- Does not naturally provide intermediate event history.
- Requires explicit freshness metadata.

### Alternative B — Server-Sent Events

Advantages:

- One-way server-to-browser streaming.
- Browser-native `EventSource`.
- Automatic reconnection.
- Named events and event identifiers.
- No bidirectional command channel required.

Disadvantages:

- Requires connection lifecycle management.
- Reconnection does not guarantee historical recovery without server-side retention.
- Slow clients require bounded buffering.

### Alternative C — WebSockets / Socket.IO

Advantages:

- Proven in Minigui.
- Flexible structured communication.
- Supports highly interactive applications.

Disadvantages:

- Bidirectional communication is unnecessary for the initial TFM console.
- Additional lifecycle and authorization complexity.

### Alternative D — ZeroMQ PUB/SUB

Advantages:

- Lightweight broadcast architecture.
- Multiple subscribers.
- Bounded message queues.
- Slow subscribers can lose disposable updates without requiring production computation to wait.

Disadvantages:

- Late subscribers can miss messages.
- Network interruptions can create gaps.
- PUB/SUB does not provide durable historical evidence.
- Requires a bridge to ordinary browsers.

## 7.4 Beta recommendation

For the initial version, use cached snapshots and a single SSE stream from the SER8 web service.

Investigate ZMQ PUB/SUB only if measurement demonstrates a benefit for the inter-host telemetry channel.

Do not resurrect or modify the legacy ZMQ+SQLite computational coordinator.

Its historical use in S158D–S160 involved distributed job processing, which is a different requirement.

---

# 8. Observation data contract

The proposed observation envelope should identify:

- Schema version.
- Producer identity.
- Run identity.
- Experiment identity, where applicable.
- Event type.
- Source sequence number.
- Source timestamp.
- Receiver timestamp.
- Dataset classification: synthetic, historical or live.
- Payload units and semantics.
- Artifact identity where applicable.
- Freshness status.

The receiver must distinguish:

- Not yet available.
- Current.
- Stale.
- Disconnected.
- Missing.
- Invalid.
- Historical.

A missing value must never be displayed as zero.

A stale measurement must never silently appear current.

Metrics from different runs, models or datasets must not be merged into a single apparently continuous series without explicit identification.

---

# 9. Polling and computational overhead

The owner raised an important concern about taxing Zeus through monitoring.

Beta considers collection overhead more important than ordinary LAN bandwidth.

Potential costs include:

- Repeated SSH process creation.
- GPU synchronization.
- Additional tensor transfers.
- Large JSON parsing.
- Database lock contention.
- Disk reads of active training files.
- Coordinator-thread interference.
- Unbounded serialization queues.

The proposed system should avoid these operations on the computational path.

## Preliminary observation cadence

| Metric | Proposed cadence |
|---|---|
| GPU utilization | Every 2–5 seconds |
| GPU temperature | Every 5 seconds |
| Pipeline progress | Approximately once per second |
| NN loss | Existing epoch boundary |
| Gradient diagnostics | Existing sampling interval |
| Selfplay lifecycle | On recorded event |
| Synthetic candidate snapshot | On change, with bounded display frequency |
| Feature importance | On completed analysis |
| Evaluation results | On completed evaluation |
| WATCHER notifications | On recorded event |

These are design candidates, not requirements derived from benchmarking.

The producer cadence and browser rendering cadence should be independently configurable.

A browser may animate or refresh cached information without generating additional production queries.

## Illustrative bandwidth

A synthetic landscape containing 1,000 float32 measurements requires 4,000 bytes of raw payload.

At ten snapshots per second, that is 40,000 bytes per second, approximately 0.032% of a 1 Gbps link before serialization and protocol overhead.

This demonstrates that small numerical snapshots are not inherently bandwidth-intensive.

It does not demonstrate that obtaining those snapshots is computationally free.

---

# 10. Scientific flight recorder

Beta proposes a second major capability: historical visual replay.

The observation console should support two modes.

## Live mode

Observe currently available events and cached measurements.

## Replay mode

Select a recorded session and reconstruct its observable timeline.

Potential replay controls:

- Play.
- Pause.
- Playback-speed selection.
- Seek to an event.
- Select a model or experiment.
- Compare recorded diagnostic snapshots.
- Inspect completed evaluation results.

Replay must work independently of the computational cluster.

The fleet may be powered down while researchers investigate an archived session.

Importantly, visual replay is not computational reproduction. It reconstructs recorded observations, not the full internal state of every GPU or model.

## Durable versus disposable observations

Two classes of information must remain separate:

1. Disposable live telemetry, which may be sampled or dropped under load.
2. Authoritative scientific artifacts, which remain governed by existing TFM integrity and evidence contracts.

The observation recorder must not silently claim that a sampled session contains every computational event.

Missing intervals must be visible.

A dashboard database is not a substitute for sealed pools, model artifacts, grading records, evaluation evidence or existing provenance mechanisms.

---

# 11. Failure isolation

The proposed observation system must be nonessential to TFM execution.

Required design properties:

- No computational worker waits for a browser.
- No production job depends on dashboard availability.
- Observer queues are bounded by message count and bytes.
- Network failures do not trigger computational retries.
- Observer failures cannot alter active settings.
- Observer failures cannot trigger model promotion.
- No shared production database writes.
- No additional GPU synchronization merely for display.
- No automatic restart or shutdown authority over the fleet.
- No unbounded growth of observation history.

If the observer fails, TFM continues normally.

If TFM fails, the observer displays its last known state with appropriate freshness information.

---

# 12. Security and operational authority

The initial console should be LAN-restricted and read-only.

Existing dashboard administrative routes should not be exposed through the new observation interface.

Browser requests must terminate at the observation service.

Interactive visualization controls may change local presentation, filters and replay position, but must not change computational configuration.

The observer should run with separate credentials and minimal permissions.

Recorded telemetry should exclude credentials, secret material and unnecessary operational identifiers.

Retention and disk quotas must be configurable.

---

# 13. Suggested development phases

These are research recommendations, not a replacement for the owner's approved development order.

## Phase O0 — Source reconciliation

- Complete prior-record searches.
- Inventory existing observation artifacts.
- Verify current dashboard data contracts.
- Identify reusable chart components.
- Identify missing or stale metrics.
- Review licensing of external components.

No production changes.

## Phase O1 — Offline visualization prototype

Build the four-quadrant interface using explicitly labeled synthetic fixtures.

Demonstrate:

- Candidate-landscape visualization.
- Model diagnostics.
- Selfplay activity.
- Historical learning curves.
- Infrastructure strip.
- Event timeline.

No production connection required.

## Phase O2 — Historical observation and replay

Connect the prototype to copies of permitted completed research artifacts.

Validate:

- Model/run identity.
- Timeline construction.
- Missing-data handling.
- Replay correctness.
- Bounded storage.

No active computation required.

## Phase O3 — Independent live observation

Introduce limited observation of existing aggregate progress and diagnostic records.

Run the observer on SER8.

Use cached updates and SSE for browser communication.

No new computational decision authority.

## Phase O4 — Performance characterization

Measure observation overhead under controlled conditions.

Compare cached HTTP, SSE and ZMQ-based alternatives only where appropriate.

Select the simplest approach satisfying measured requirements.

## Phase O5 — Expanded research observability

After the appropriate learning-loop components become available, add their observation views.

This phase follows the existing availability of scientific artifacts and established authority contracts.

It does not create parallel acceptance mechanisms.

---

# 14. Proposed observer-specific acceptance tests

These tests assess the observation system, not TFM's predictive performance.

## Functional tests

- Display a complete synthetic research session.
- Display each supported diagnostic type with correct units.
- Preserve model/run identity.
- Distinguish unavailable metrics from measured zero.
- Replay recorded events in the correct order.
- Label simulated and historical data accurately.

## Failure-injection tests

- Disconnect the observation host.
- Terminate the browser.
- Terminate the observation service.
- Introduce a slow subscriber.
- Introduce duplicate and out-of-order events.
- Exhaust the observer's disk quota.
- Supply malformed observation data.
- Restart the observation receiver.

Verify that production computation remains unaffected.

## Performance tests

Compare:

A. Existing TFM without observation.

B. TFM with the minimal observation adapter.

C. TFM with an independent observer and one browser.

D. TFM with multiple browser clients.

Measure:

- Computational throughput.
- Training duration.
- Coordinator latency.
- Producer CPU usage.
- Producer memory usage.
- Disk I/O.
- Network traffic.
- Observer CPU and memory.
- Telemetry loss or coalescing.

Use repeated runs and report natural run-to-run variation.

Beta suggests investigating a throughput-overhead budget around 1%, but does not propose adopting this as a formal acceptance threshold before baseline variability is measured.

---

# 15. Open questions for Team Alpha

1. Which existing TFM artifacts already provide sufficient observation data without additional instrumentation?
2. Which parts of the original dashboard can be reused without importing its administrative authority or outdated data assumptions?
3. Does the Chapter 14 visualization plan already cover some proposed views?
4. Are existing progress records atomic, sufficiently identified and suitable for independent observation?
5. Which historical records are already sufficient for visual replay?
6. Can the first prototype operate entirely on SER8 using synthetic fixtures and copied completed artifacts?
7. What is the lowest-cost method of observing existing metrics without adding GPU synchronization?
8. Is there prior dashboard research outside the public repository that supersedes any part of this proposal?
9. What licensing constraints apply to reusable external components?
10. What measurements should establish an acceptable observer-overhead budget?

Alpha is invited to challenge the proposed architecture, identify simpler alternatives and reconcile it against existing work.

---

# 16. Owner decisions requested

Beta requests consideration of the following, not immediate implementation authority:

- Whether to register the Scientific Observation Console as a separate research track.
- Whether SER8 is the preferred observation host.
- Whether a four-quadrant display is the preferred initial presentation.
- Whether live observation and historical visual replay should both be long-term objectives.
- Where the research belongs in the existing TODO.

No changes to the current critical path are requested.

---

# 17. Relationship to the current development chain

The updated November 30 repository records the grading link as landed, with remaining conditions before live counted use.

Item 6 remains next in the primary development sequence.

The observation console does not replace or modify:

- Item 4 or its outstanding work.
- Item 6 continuous loop wiring.
- Item 7 standing walk-forward gate.
- R-22.
- D-23/G11.
- G7–G9/LL-16.
- Existing Selfplay authority boundaries.
- Chapter 14 research prerequisites.

An offline observation prototype may be architecturally independent, but its scheduling is the owner's decision.

Do not delay the continuous learning loop for display development.

---

# 18. References

1. Minigui source: https://github.com/tensorflow/minigo/tree/master/minigui
2. Minigui server: https://github.com/tensorflow/minigo/blob/master/minigui/serve.py
3. CloudyGo: https://github.com/sethtroisi/cloudygo
4. CloudyGo data layer: https://github.com/sethtroisi/cloudygo/blob/master/web/cloudygo.py
5. LizGoban: https://github.com/kaorahi/lizgoban
6. KataGo Analysis Engine: https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md
7. KataGo GTP Extensions: https://github.com/lightvector/KataGo/blob/master/docs/GTP_Extensions.md
8. ZeroMQ advanced PUB/SUB patterns: https://zguide.zeromq.org/docs/chapter5/
9. ZeroMQ socket semantics: https://zeromq.org/socket-api/
10. Server-Sent Events: https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events
11. TFM repository: https://github.com/mmercalde/prng_cluster_public

---

# 19. Final Team Beta position

The proposed TFM Scientific Observation Console should be more than a cluster dashboard.

It should become a scientific instrument for observing the system's behavior, understanding its learning process, examining completed experiments and investigating unexpected results.

The AlphaGo-inspired principle is not that TFM needs a Go board.

It is that researchers benefit from seeing the evolving behavior of a complex learning system rather than observing only its final result.

Build upon existing TFM infrastructure.

Keep observation independent from execution.

Measure overhead rather than assuming it.

Preserve scientific evidence independently from disposable display telemetry.

Start with the smallest useful version and allow actual research experience to guide its evolution.

**Submitted for Team Alpha research review and owner consideration.**

**Team Beta**

---

## Appendix A — Illustrative display arrangement

The interactive mockup accompanying the original chat proposal is represented below as a text wireframe for Markdown portability. It is not an implemented console or actual telemetry.

```text
┌──────────────────────────────────────────────────────────────────┐
│ TFM SCIENTIFIC OBSERVATION CONSOLE     Synthetic research session │
├─────────────────────────────────┬────────────────────────────────┤
│ 01 — CANDIDATE LANDSCAPE        │ 02 — NEURAL DIAGNOSTICS        │
│                                 │                                │
│ 1,000-cell MOD 1000 heatmap     │ Training / validation loss     │
│ Relative support distribution   │ Gradient / activation metrics  │
│ Ranked candidate inspection     │ Model and checkpoint identity  │
├─────────────────────────────────┼────────────────────────────────┤
│ 03 — SELFPLAY LABORATORY        │ 04 — LEARNING EVALUATION       │
│                                 │                                │
│ Experiment and episode state    │ Incumbent / challenger curves  │
│ Practice stream classification  │ Baseline and sample counts     │
│ Research lineage                │ Completed evaluation evidence  │
├─────────────────────────────────┴────────────────────────────────┤
│ FLEET TELEMETRY — Zeus / 6600 / 6600b / 6600c                    │
├──────────────────────────────────────────────────────────────────┤
│ SCIENTIFIC FLIGHT RECORDER — recorded event timeline             │
│ Session start ──────────────── seek position ─────────── current │
└──────────────────────────────────────────────────────────────────┘
```
