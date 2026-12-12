# TEAM BETA → TEAM ALPHA — PROPOSAL: TRSE, RANGE-MINER AND THE CONTINUOUS LEARNING LOOP

**Version:** 2.0 · **Date:** 2026-11-28  
**From:** Team Beta · **To:** Team Alpha (Claude) · **Decision authority:** Project owner  
**Status:** Proposed investigation and experimental design; no implementation or run authorized. Supersedes Beta's earlier Step 0 discussion summary, not any owner ruling.

## Prior record

**Searches performed:** Public GitHub repository `mmercalde/prng_cluster_public`, default branch `main`. Repository code-search queries: `TRSE`, `confirmed_windows`, `regime shift`, `TRSE_STEP0_AUDIT`, `TEAM_ALPHA_TRSE_FIX_PROPOSAL`, `regime selfplay` (returned no matches; not evidence of absence). Commit searches: `TRSE`, `Step 0`, `regime` (including `643cc30`, `b2a89d8`, `2377228`, `25cc2de`, `d1e72f9`, `93918f5`, `827f4b4`). Direct file retrieval and text scans of the catalog, fact file, consolidated TODO, backlog, lead register, Chapter 13 audit, pipeline behavior model, TRSE audit and repair proposal, and Step 1 search-record proposal. Relevant source ranges were read during the preceding investigation.

| Governing record | Disposition |
|---|---|
| `AGENTS.md` §1–2; `CLAUDE.md`, The learning loop; November 24 amendment to `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` | ALREADY RECORDED — unseen-draw hit rate, expected regime change, continuous Selfplay, historical walk-forward gate, owner authority. |
| `docs/TRSE_v1_15_SPEC.md` §4; `docs/TRSE_INTEGRATION_PLAN_S121.md` §2C, §3; S121/S122 shuffle-test disposition recorded in TRSE audit §4 | ALREADY RECORDED — passive Step 1 integration; A applied, B/C advisory only. |
| `docs/TRSE_STEP0_AUDIT_v1.md` §8 F1–F6; `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` §3 | ALREADY RECORDED — existing launch, freshness and history issues, parameter disposition and advisory limitations. F5 manifest tracking addressed by `93918f5`. |
| `docs/PIPELINE_BEHAVIOUR_MODEL.md` §2, §3.7; `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md` prior record and §2 | ALREADY RECORDED — separate window selection, mining backend, search identity and coverage; governed reruns. |
| `docs/CHAPTER_13_AUDIT.md` B4, S2; `docs/TODO_CONSOLIDATED.md` TRSE entries | ALREADY RECORDED — regime-trigger limitations, audit-only KPI governance and outstanding TRSE work. |
| This proposal: evaluate regime-conditioned search guidance under RANGE-MINER with matched budgets and walk-forward hit-rate evidence | NEW research framing, provisional pending Alpha's fuller prior-record search. |
| Possible fresh TRSE invocation before a regime rerun; any new applied TRSE rule or promotion behavior | CHANGES A RULING if it alters authorized behavior; owner decision required. |

**Not searched/verified:** VM101, private repo, SER8 archives, uncommitted worktrees, live artifacts, project-only records, or every `TB_RULING_*`, `TB_RULING_REQUEST_*`, `PROPOSAL_*`, `CHAPTER_*`, audit and exchange thread. Public main was read by file, not as a pinned full-tree checkout. Alpha must complete the required local governance search before treating any research question as new or preparing implementation. No tests or fleet runs were performed.

## 1. Executive proposal

Reassess Step 0 (Temporal Regime Segmentation Engine, TRSE) as a potential regime-intelligence layer for the TFM learning loop in the RANGE-MINER era. Preserve its existing passive, advisory design until evidence supports any change. The hypothesis is that knowing the temporal conditions may help TFM choose productive search configurations, characterize when heuristics are useful, and respond to regime changes more efficiently.

**RANGE-MINER searches seeds. TRSE informs the selection of search conditions. These are different search spaces.** Full seed coverage does not imply full window/configuration coverage. TFM's objective remains prediction pools beating k/1000 on unseen draws, not state or seed recovery.

## 2. Verified architecture and recorded limitations

TRSE analyzes entropy (mod 8/125/1000), digit transitions, multi-scale windows (200/400/800), density probes (3/8/31/64), skip entropy and periodicity. It writes `trse_context.json`. The outputs describe statistical characteristics, not proof of a physical generator regime.

- `trse_step0.py:623–755,795–800` builds and saves context.
- `window_optimizer.py:1019–1032` passes the context and seed interval independently into Step 1.
- `window_optimizer_bayesian.py:645–693` applies Rule A when short persistence, confidence >= 0.70 and stability are present. It limits the window ceiling to 32 subject to the existing minimum guard. Rules B and C remain logged/advisory; do not reactivate them.
- `window_optimizer_bayesian.py:538–613` chooses window size, offset, session, skip and thresholds. `window_optimizer_integration_final.py:2123–2139` passes the selected configuration and seed interval into RANGE-MINER. The partition path also contains Rule A (`:3002–3035`).
- `window_optimizer.py:1208–1237` records up to 50 winning window configurations in `confirmed_windows`. Audit F3 records that this history is write-only and can be overwritten by a TRSE refresh; it is not a functioning regime-learning mechanism.

Recorded F1/F2/F3/F6 are relevant: the committed manifest contains arguments absent from the Step 0 parser (`agent_manifests/trse.json:14–22`, `trse_step0.py:807–817`); the context mtime doubles as a freshness sentinel while Step 1 writes it (`trse_step0.py:824–847`, `window_optimizer.py:1230–1233`); history can be lost; and the recommended window size is read but unused by Rule A. The manifest permits failure without stopping later steps (`trse.json:12–13`). These are recorded conditions, not new findings; live disposition is unverified.

A separate observation: `chapter_13_triggers.py:449–458` maps FULL_PIPELINE to Steps 1–6, excluding Step 0. It is not established that this is the active runtime route, nor that a fresh TRSE run is required by existing doctrine. Reconcile against the governed search/rerun path and prior rulings before calling it a defect.

## 3. RANGE-MINER changes the economics, not TRSE's authority

A complete sweep over the declared 32-bit domain [0, 2^32) can evaluate 4,294,967,296 seeds under a given configuration. In a chunked search, only the coverage actually certified for that configuration may be credited. A complete union across different trial geometries is not evidence of a full sweep at each geometry.

Window size, anchor, session, skip behavior, thresholds and PRNG substrate still define the conditions of a search. TRSE may help prioritize useful windows and thereby reduce wasted compute. Narrowing the search space does not by itself reduce trial count or guarantee better hits; it may exclude productive configurations. This is a testable hypothesis, not a benefit already demonstrated.

## 4. Proposed learning relationship

```text
Historical draws available at decision time
        |
        v
Step 0: regime context (advisory) ---> Step 1: select geometry / RANGE-MINER
                                            |
                                      Steps 2–3: heuristics
                                            |
                                      Steps 4–5: learning
                                            |
                                      Step 6: pools
                                            |
                                      Chapter 13: live grading
                                            |
                               Regime change -> governed new search

Chapter 14: why-report -> diagnose learning and attribution
Selfplay: historical regime/configuration hypotheses -> walk-forward gate
                                             -> owner approval -> WATCHER
```

The existing Step 0-to-Step 1 connection is real. Fresh TRSE analysis before a regime rerun, regime-conditioned Selfplay, and attribution stratified by regime are proposed research paths, not verified integrations. Preserve the distinction between Step 1's search objective and the downstream hit-rate objective. A successful survivor search is not automatically a successful prediction strategy.

## 5. Proposed work packages (sequenced; no automatic authorization)

**A — Reconcile and verify.** Alpha completes the prior-record search, checks current VM101 manifest/CLI compatibility, freshness, context provenance, actual WATCHER and regime-rerun path, and the F1–F6 dispositions. Read actual run logs and existing context/history without changing live state. Confirm how pinned configurations and certified chunks interact with Rule A. Report exact anchors and tests run versus unavailable.

**B — Restore trustworthy context, if authorized.** Resolve already-recorded F1/F2/F3/F6 through the existing repair proposal and owner decisions. Preserve historical records independently of refresh freshness; distinguish input identity, decision cutoff, generation time, regime features and search identity. Record stale/missing context and fallback explicitly without making TRSE mandatory. No change to miner certification, seed-domain accounting, thresholds, or B/C authority.

**C — Observe-only regime evidence.** At each historical decision origin, compute TRSE from the prefix available at that time; bind regime features, search geometry, certified coverage, survivor artifacts, models, prediction pools and later grades to immutable identities. Do not assume independently fitted KMeans label numbers have a consistent meaning across origins. Establish a reproducible regime representation before comparing them. Investigate Chapter 14 attribution and historical window outcomes across regimes without changing model selection.

**D — Matched walk-forward experiment.** Compare baseline current behavior, TRSE disabled/default bounds, and a proposed flag-selectable regime-guided arm. Use the same historical origins, draw cutoff, session, seed interval/modes, PRNG substrate, comparable trial/compute budgets and downstream training/voting protocol. Record actual completed trials, coverage, GPU time, pool size, hits and uncertainty. Keep exploratory origins separate from untouched evaluation origins; predeclare comparisons and report all arms, not only the winner. Compare hit counts with sum(k_t/1000), paired against baseline, across multiple origins. Report cost versus lift separately; no promotion from survivor count, one frozen window or diagnostics alone. Account for repeated testing and dependent draws/pools. The project yardstick remains unseen-draw hit rate.

**E — Owner decision.** If evidence supports additional regime guidance, Alpha proposes an explicit, flag-selectable integration and rollback design. Selfplay may report discoveries; it cannot see live results or reserved gate draws or change production directly. Chapter 13 retains validation/decision boundaries; WATCHER executes approved changes. Keep the human gate and existing audit-only governance intact. No model family is dropped for poor health.

## 6. Requested Alpha response

1. Reconcile this proposal against the full prior record; classify each item as NEW, ALREADY RECORDED or CHANGES A RULING.
2. Provide an as-built Step 0 → Step 1/RANGE-MINER → Chapter 13 route map and the current F1–F6 status, including runtime evidence if available.
3. Identify the smallest authorized diagnostic and experiment sequence that can settle whether TRSE contributes to hit rate or compute efficiency; identify dependencies and costs.
4. State whether any fresh TRSE invocation, regime representation, or Selfplay research path requires an owner decision. Return a design/measurement plan, not a patch or run launch.

## 7. Completion criteria and boundaries

The investigation is complete when the actual integration and known issues are reconciled, context provenance is testable, and an independently reviewable walk-forward design exists. A claim of predictive benefit requires measured improvement against chance and the current baseline on untouched draws; a claim of compute benefit requires measured cost at comparable predictive performance. Inconclusive results remain inconclusive, not a verdict about TFM.

**Team Beta position:** RANGE-MINER gives TFM exhaustive seed-search capability; TRSE may help it learn how to deploy that capability intelligently. Establish the relationship between regime, search geometry, survivor heuristics and predictive results experimentally before expanding Step 0's authority.

No changes, commits, pushes or runs were made. This proposal requests investigation, not implementation authority. The owner decides.
