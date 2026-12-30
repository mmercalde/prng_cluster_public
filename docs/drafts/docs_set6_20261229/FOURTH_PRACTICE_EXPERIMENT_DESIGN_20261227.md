# Fourth TFM practice experiment: experimental design (for Team Beta's review)

Team Alpha (Claude, advisor session), 2026-12-27, 6:45 PM. Written for the owner's directive "Fourth TFM Practice Experiment" of today.
Repository references are to main `9691f25`. Nothing in this document has been run, set up, configured or generated. No GPU was used for it.

**Tags used throughout**
- **[ON]**: exists on main and is used as built.
- **[SETTING]**: exists on main, off by default, and is turned on by a setting only.
- **[IN DEV]**: being built now, not on main.
- **[NOT USED]**: excluded, with the reason given.
- **[PROPOSED]**: the only new item, one read-only analysis script (section 5.3).

---

## Prior record

Searched: `docs/TODO_CONSOLIDATED.md` (rows B25, B27, B38, B241, item 7, the cheap-screen, discovery-boundary and random-sampler rows); `docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md`; `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md` sections 9 and 16; `utils/step1_screen.py`; `scripts/practice/*.py`; `agents/watcher_loop.py`; `watcher_policies.json`; `miner/range_miner_worker.py`; `prng_registry.py`; the fact file sections 0, 2.3, 2.7, 2.21 and 2.53; `claude/M1_TABLE.md` row 55; `claude/ADVISOR_TO_LEAD_PART2.md`. Also read on VM101, without changing anything: the third run's `~/practice_third/spec.json` and `learn/optimal_window_config.json`.

| Item | Label |
|---|---|
| Practice-stream library, its controls (shuffled, uniform, reseed every session) and the measurement ladder, rungs 0 to 6 (`DESIGN_PRACTICE_STREAMS_20261123.md` sections 2.3 and 6) | ALREADY RECORDED. This design uses the library unchanged. Its rung 4 axis (reseeds) is used, and a 32-bit-state family is chosen (section 2). |
| Cheap screen: Step 1 scores a window by its own unlearned pools on a selection block, and declares confirmation blocks it never reads (`utils/step1_screen.py:1-41`, `:71`). Landed `bd5eb56`, off by default. | ALREADY RECORDED. Used as Step 1's objective. |
| Screen trial 1 (B38): 30 + 30 launches at 2^26 seeds. Its own limit: "with most windows empty at this seed range, the quick score mostly measured whether any survivors exist". | ALREADY RECORDED. Section 2 addresses that limit. |
| Third run's setup: one Step 1 trial only (`best_trial_number` 0) at a window set by hand (12 draws at place 25, midday, skip 0 to 16), from `play_once.py:51-52` warm start with `--trials` default 1 (`:200`); 2^24 seeds (`:201`); 800 survivors; stream `lr54_skip3_midday`: java_lcg, seed 12345, one session, 2,590 draws, pre 3 | ALREADY RECORDED (play_once, M1 row 55) |
| `generator_phase` is 0 by design in v1. An independent phase is DEP-ABI-V2, a separate certification that is not built (fact file 2.53; `miner/range_miner_worker.py:128-140`). | ALREADY RECORDED. Its consequence for the third run is NEW, as a computation (section 1). |
| Owner seed sizes: 2^26 seeds per window for screens and 2^28 for counted runs (B27, 2026-12-07 7:33 PM) | ALREADY RECORDED |
| The regime route on main records person-review requests only, and dispatch is held (`watcher_policies.json:215-216`). Regime rerun with grade write-back: yes for synthetic practice (owner, 2026-12-27 2:16 PM). It is built (s922a) and under attack (s927a). | STATUS |
| Owner limits that bind here: test lottery = a testing environment, not a third mechanism (12-24 5:17 PM); Step 0 gets no hit-rate experiment of its own (11-28); walk-forward gate prepared, not executed (12-27 2:16 PM); independent selfplay held; second 3080 Ti and rig power held; parallel training active, CPU development only (12-27) | ALREADY RECORDED |

Not searched: Beta exchange threads not named above, SER8 archives, Kamrui folders, the private repository.

---

## 1. Scientific objective

**One question:** can TFM, as built, learn to rank survivors into pools that beat `k/1000` on draws it never saw, **when the information is known to be there**? And when it fails, which part failed: finding the information (discovery), carrying it through scoring and voting (extraction), or learning from it (ML)?

**What the third run left open.** Step 1 ran one trial at a window set by hand. The third run never measured whether that window's survivors held any information about later draws. The arithmetic of its own construction says they could only have been mimics:
- With `generator_phase` 0, a survivor at place 25 must generate draws 25 to 36 directly.
- For that stream, the generator's own trajectory there is the java_lcg state after 100 advances. That state is **226,936,946,111,661** (computed today from seed 12345 with the kernel's arithmetic, `prng_registry.py:965-995`). It is far above the searched range of 2^24, and above Step 1's domain of 2^32.
- So whatever survived at place 25 shared properties with the stream. Whether such mimics carry forward information was not measured.
- The measured result fits that picture: TFM 6/21/56 hits against 4.20/20.17/54.72 expected over 211 draws, and random control pools 5/30/68.

This is a fact about the third run's construction, not a judgment of TFM. It changes how this experiment is designed: **information has to be measured before training, and has to be reachable by the configured search.**

**Questions A, B and C, as measurements**
- **A (do the searched windows still correlate with later data?):** for every Step 1 window, its survivors' unlearned pool hits on a later block that nothing selected on (section 5.1).
- **B (is there something to learn?):** whether the training target, and each feature, predicts survivors' performance on that later block, against negative controls (section 5.2).
- **C (discovery, extraction or ML?):** the reading table in section 7.3. It compares unlearned pools, learned pools and random pools on streams where the reachable information is known from the sealed truth folder.

---

## 2. Synthetic data and controls

All streams are made by `scripts/practice/practice_streams.py` from specs only. No generator code is new. The truth goes to a separate folder that no pipeline step reads (rules P2 and P7, `:16-31`; folder checks `check_output_dirs`, `:737`).

**Why a 32-bit-state family for the examination stream.** For java_lcg (48-bit state), a window is directly reachable only where the state happens to fall below the searched range. For a random state, that is about 2^26 / 2^48 of windows, which in practice is none. For `lcg32` (`prng_registry.py:3754-3765`; modulus 2^31−1, state below 2^31), a window searched at 2^28 seeds is reachable with probability 1/8 per trial. That makes discovery a real search, with an answer the sealed truth can certify afterwards.

RANGE-MINER covers `lcg32` in all four variants (`miner/range_miner_worker.py:107-125`). The family is a substrate, not a claim about the lottery (fact file 2.23 item 2).

| Stream | Spec (every value a declared field) | Role |
|---|---|---|
| **S, the examination stream** | `lcg32`, one session (midday), calendar from 2000-01-01, 2,590 draws (as the second and third runs); consumption pre 3 (the pre-test); `noise.replace_frac` 0.05; **one reseed at draw 2,440** (`reseed.every_sessions` 2440, 32-bit seed) = examination draw 151 | Information reachable and persistent from draw 0 to 2,439; one planted regime change inside the examination |
| **P_J, the third run's stream** | `lr54_skip3_midday`, the third run's published draws reused byte for byte (sha256 recorded) | Answers A for the third run: place 25 (its window), place 0 (reachable by construction, seed 12345), and a free search |
| **N1, uniform negative** | S's calendar, `noise.replace_frac` 1.0 (every draw uniform from a declared seed) | No information exists. Any "information" found is a leak or an artefact. |
| **N2, reseed-every-draw negative** | `lcg32`, `reseed.every_sessions` 1 | Generator output with no persistence (the library's third control) |
| S_anom (optional, Stage E only) | S plus `anomaly.prob` 0.003, units 1 to 2 (extra unpublished pre-test draws) | How variable gaps reduce discovery and forward information (ladder rungs 2 and 3) |

**Controls within the examination:**
- Random control pools, sealed and graded beside TFM's own [ON] (`scripts/practice/random_control.py`).
- Unlearned pools: the same survivors, ranked by the A0 match-rate key, with Step 6's vote rule [ON, computed after the run] (`utils/step1_screen.py:13-21`; `scripts/diagnostics/e2e_vote_harness.py:471`, `:632`).

**What "independently established" means here.** After Stage E, the experimenter reads the truth folder, never the pipeline. Using `prng_registry.get_cpu_reference` [ON], they count which Step 1 trials had a window whose generator state lay inside the searched range.

This certifies what information was reachable. TFM is still judged only by pool hits. The truth is used only to interpret the result, and that is said in every report.

---

## 3. Proposed pipeline configuration (stream S)

| Stage | Configuration | Tag |
|---|---|---|
| Step 0 (TRSE) | Runs. Its context is read by Step 1 as designed. Recorded; no hit-rate judgment of its own (owner 11-28). | [ON] |
| Step 1 | RANGE-MINER, `--prng-type lcg32`, both skip modes, Bayesian TPE, **40 trials, no hand-set window**, 2^28 seeds per trial; objective `screen_hits` with selection blocks inside [0, 1990) and `confirmation_blocks` [[1990, 2290), [2290, 2590)]; `--derived-anchor-domain`, `--anchor-holdout-guard`. Survivors of all trials accumulate as Step 1 is designed to do. Owner's survivor cap 50,000 stays. | [SETTING] |
| Step 1, discovery control | Random sampler arm, 20 trials, same settings (`--optuna-sampler optuna_random_control`) | [SETTING] |
| Step 2 | Scorer meta-optimizer as in the practice runs (100 trials, sample 450, pinned) | [ON] |
| Step 3 | Full scoring, `--step2-apply on`, `sequence_alignment practice` (one session; landed `9691f25`) | [ON] |
| Step 3 option | `per_seed_sieve_features`: Stage E measures it off and on (decision D4) | [SETTING] |
| Step 4 | As built: in a full rerun only (`agents/watcher_loop.py:70-71`) | [ON] |
| Step 5 | Four families, 20 trials each, full diagnostics; first model without the last 600 draws (decision D2) | [ON] |
| Step 6 | Pools of 20, 100 and 300, sealed before each draw is released | [ON] |
| Chapter 13 and WATCHER | Grades every draw. Retrain requests are approved by WATCHER in this practice workspace only (needs his yes for this run). Item 26 check on. | [ON] |
| Regime change | Chapter 13's regime request leads to a full rerun of Steps 1 to 6 if s922a has landed; otherwise it is recorded only (decision D3) | [IN DEV] |
| Attribution, Chapter 14, console | LL-8 attribution per cycle; Chapter 14 at "full"; import to the console afterwards | [ON] |

Steps 1 to 3 are run by the same commands `play_once.py` uses (`:366-422`), with family, trials and screen settings changed. `play_once.py` itself hard-codes java_lcg and the third run's window (`:51-52`, `:76`, `:383`). Running its commands by hand avoids a code change. Section 10 gives the alternative.

---

## 4. Capabilities: exercised or excluded

| Capability | Operational today | In this experiment |
|---|---|---|
| Step 1 Bayesian window optimizer | Yes | **Yes**: 40 searched trials (the third run had one pinned trial) |
| Window anchor I and II (derived anchor domain, anchor holdout guard) | Yes, opt-in (`window_optimizer.py:911`, `:979-987`) | **Yes** |
| Cheap screen and Brief II | Landed, off; trial 1 run 12-04; open rows TODO-SCREEN-2 to 7 (B25) | **Yes**, as the Step 1 objective. Limits in section 10. |
| Step 2: bidirectional sieve, constant and variable skip, CRT | Yes (the CRT lanes are equivalent to `% 1000`, fact file 2.17) | **Yes**, both modes. S has constant skip; S_anom tests variable gaps. |
| Scorer meta-optimizer | Yes | **Yes** |
| Full scoring, features, feature batteries | Yes (91 extracted / 89 trained; 5 placeholders with no producer, fact file 2.2) | **Yes**; Stage E counts the inputs that vary |
| Four ML families, anti-overfit | Yes | **Yes** |
| WATCHER decisions, autonomous in practice | Yes, practice workspaces | **Yes** (his yes for this run) |
| Chapter 13: grading and retraining | Yes | **Yes** |
| Chapter 13: regime change | On main: request recorded only (`watcher_policies.json:215-216`) | **Yes if s922a lands first**; otherwise detection only (D3) |
| Chapter 14 | Yes ("full"). In the third run `chapter14_verdicts.json` was not produced. | **Yes** |
| Feature attribution (LL-8) | Yes | **Yes**, per cycle |
| Selfplay | Engine yes (screen, both samplers); runner not built (selfplay design section 16 step 7); independent selfplay held by the owner | **Engine yes** (Stage E is selfplay's search engine); the runner and episodes are **not used** (held) |
| LLM advisory and parameter recommendation | The code exists; the practice loop forces it off (`agents/watcher_loop.py:653`, `:1521`) | **Not used**: turning it on changes the loop, which is not authorized |
| Temporal alignment (correction 2) | Landed `9691f25`, practice only, off by default | **Yes**, on (it requires one session) |
| Practice-stream library and controls | Yes | **Yes**: four streams plus one optional |
| Observation Console | Yes, import by hand (`observation_console/ingest/import_practice.py`) | **Yes**, after the run |
| Walk-forward gate (item 7) | Landed, not exercised; owner: prepare, do not execute | **Not used** (owner hold) |
| Seal-time check (items 52 and 53) | Not landed | **Not used** unless it lands first, then on his word |
| Concurrent training (P1, P2) | In development | **Not used** unless landed; it would shorten Step 5 only |
| `why_report_auto` | Off; needs a graded walk-forward block (`why_report_auto.py:10`) | **Not used**, tied to item 7 |

---

## 5. Evidence required before substantial training ("Stage E")

Stage E runs Steps 0 to 3 on S, P_J, N1, N2 (and optionally S_anom). It trains no model. Its blocks (S; P_J has the same layout on its own 2,590 draws):

| Block | Draws | Used by |
|---|---|---|
| Discovery and training | [0, 1990) | Step 1 windows and screen selection blocks, Step 2, Step 3 (target holdout inside it), Step 5's first model |
| **C, confirmation** | [1990, 2290) | **Stage E only.** No step reads it before the examination (to be verified at setup from the step records, not assumed). It enters training only as draws are released, as in the third run. |
| Examination | [2290, 2590) | Sealed one draw at a time; never read before release |

**5.1 Window persistence (question A).** For every Step 1 trial:
- anchor, size, skip mode and range, thresholds, survivor count and screen score;
- unlearned pool hits on C (k = 20, 100, 300) against the grader's exact Poisson-binomial expectation, plus the drawn number's rank (`scripts/diagnostics/e2e_grader.py`, R4/R7/R8, R24).

Reference rows come from P_J: place 25 (the third run's survivors, already on VM101) and place 0. Negative reference: N1 and N2.

**5.2 Information for the ML (question B).** On the accumulated population after Steps 2 and 3:
1. how many of the 89 inputs vary;
2. the training target's spread (holdout_quality) against N1 and N2;
3. **the rank correlation between the training target and each survivor's own forward performance on C** (overall and by subgroup), plus each varying input's correlation with that performance (Benjamini–Hochberg);
4. the same with `per_seed_sieve_features` on (D4).

Subgroups: Step 1 trial (anchor), skip mode, match-strength decile, and whether the trial's window was reachable by the truth count.

**5.3 The one proposed item.** A short read-only analysis script (CPU, VM101, one run per stream) that does 5.1 and 5.2. It imports the existing vote rule and grader. It is not a test framework, adds no gate, and is not committed unless the owner wants it. An attack agent reads it before it runs.

**5.4 What the Stage E report is for.** It goes to Michael and Beta with the truth count, before any training time is spent. It is a decision point for the owner. It is not a new automatic gate.

The proposed reading:
- **Forward information on S** (C-block hits above the exact test at p < 0.01, and a target–forward correlation above N1 and N2's) → the examination is worth running.
- **None on S, although the truth shows reachable windows** → the loss is in extraction or voting; stop and find it before training.
- **No reachable window landed** → run Step 1 with more trials. This is cheap and needs no training.
- **"Information" on N1 or N2** → a leak or an artefact; stop.

---

## 6. The 300-draw examination procedure

1. Owner's yes for the examination, after Stage E.
2. Set up the practice workspace from S's Stage E outputs (`scripts/practice/run_practice_loop.py setup`, `--sequence-alignment practice`, `--holdout` 300, `--controls-seed`). Step 5's first model is trained on [0, 1990).
3. `run_practice_loop.py run --primary-k 20 --seal-k 20 100 300`. For each draw, in order:
   - predict, seal TFM's and the random pools;
   - release, grade;
   - Chapter 13 decides; WATCHER approves retrains (item 26 check);
   - when it asks, the regime route runs (D3).
4. **Planted change at examination draw 151.** Measured: the draws from 151 to Chapter 13's regime request; whether and when a rerun ran; hits after it.
5. After the run: unlearned pools from each cycle's recorded survivor file; the segment analysis (draws 1–150, 151–300, after any rerun); Chapter 14; attribution; console import; evidence sha256 sums as for the third run.
6. Optional, decision D1: the same examination on a clean `lcg32` stream (S without the reseed and noise), which separates masking from capacity.

---

## 7. Evaluation criteria and baselines

**7.1 Yardstick.** Hits of pools of 20, 100 and 300 on examination draws against `k/1000`, with the expectation taken from each pool's distinct count (the grader's exact test). For orientation over 300 draws with no information: about 6, 30 and 90 hits. A one-sided p < 0.01 needs roughly 13, 44 and 113 (Poisson approximation, my arithmetic).

**7.2 Baselines (all reported side by side, per segment):**
- (a) `k/1000`;
- (b) random control pools (sealed);
- (c) unlearned pools from the same survivors;
- (d) for the third run's stream, the third run itself (place 25, one window).

Learning effect = learned minus unlearned hits. It is reported per family, per retrain, and per segment.

**7.3 Reading table (written down before the run):**

| Stage E (S) | Examination, segment 1 | Reading |
|---|---|---|
| Forward information | Learned ≥ unlearned, both above (a) and (b) | TFM keeps and uses the information; the ML adds what learned minus unlearned shows |
| Forward information | Unlearned above (a), learned not | ML limitation: the ranking discards informative survivors |
| None, reachable windows existed | — (not run) | Extraction or voting limitation |
| None, no reachable window | — (not run) | Discovery did not land at this search size |
| Any | Segment 2 does not recover | Regime-change limitation (search domain, Step 0 context or rerun), measured by section 6 step 4 |

No single pass/fail number is defined. Every number is development evidence, never a counted result.

---

## 8. Diagnostic information preserved

Kept as for the third run, with the owner's research-data rule (a SHA-256 list, verified copies):
- the four or five stream specs, published files and manifests; the truth folders kept separate;
- every Step 1 trial record and screen score;
- Step 0 context;
- each cycle's survivor file with its sha256;
- Step 2 pins and Step 3 outputs;
- all models, full training histories and Chapter 14 reports;
- attribution records;
- sealed TFM, random and unlearned pools with grades;
- WATCHER and Chapter 13 decisions and retrain checks;
- regime requests and reruns;
- the Stage E analysis output;
- the console import.

Nothing is deleted without the owner's yes.

---

## 9. Compute and time (estimates; nothing measured for `lcg32`)

| Part | Where | Estimate |
|---|---|---|
| Streams with controls | VM101 CPU | Seconds |
| Stage E, Step 1: S 40 + 20 trials at 2^28; N1, N2 20 trials each at 2^28; P_J 40 trials at 2^26 plus two pinned trials | VM101 3080 Ti, in sequence, unattended | About 6 to 10 h, from screen trial 1's median of 33 s per launch at 2^26, scaled by 4 for 2^28, plus assembly |
| Stage E, Steps 2 and 3, four populations | VM101 (rigs optional) | 15 to 60 min each (third run: Steps 1 to 3 in 12 min with 800 survivors; larger populations not measured) |
| Stage E analysis | VM101 CPU | Minutes |
| Examination, 300 draws | VM101 3080 Ti | 12 to 24 h (third run: 211 draws in 6.5 h with 800 survivors and four retrains; a population of up to 50,000 makes Steps 3 and 5 heavier). Rigs for Step 3 would shorten it (needs his power go). |
| Disk | VM101 | Several times the third run's evidence (56,933 files); free space checked before starting |

Agent work: the lead writes the commands and the analysis script; one attack agent reads both. No other development.

---

## 10. Genuine blockers, limitations and open decisions

**Blockers and limits (each with its smallest resolution)**
1. **The regime rerun is not on main** (s922a under attack). Without it, the planted change measures detection only. *Smallest:* finish s922a by the normal path, already authorized for synthetic practice, before the examination starts (D3).
2. **WATCHER cannot pass the screen objective.** `step1_objective` and `screen_config` are in neither the manifest nor the registry (cheap-screen row of `docs/TODO_CONSOLIDATED.md`). So the first search uses the screen, but a regime rerun searches by bidirectional count. *Smallest:* register the two keys (route hop 1, fact file 2.15), or accept the difference and report it.
3. **`play_once.py` hard-codes java_lcg and the third run's window.** *Smallest:* run its commands by hand (no code), or add two options with today's values as defaults (about 10 lines, his yes).
4. **Screen limits** (B25): variable-mode survivors vote with the base type in the screen (`utils/step1_screen.py:323`, TODO-SCREEN-4). This affects S_anom's hybrid windows, which are reported separately.
5. **`generator_phase` is 0** (by design, fact file 2.53). This is why S uses a 32-bit-state family. A java_lcg version of S would be reachable only where its state happens to be small. This is stated as the reason for the choice, not as a claim about real draws.
6. **One session only** under the alignment correction, so the midday/evening two-machine structure is not exercised.
7. **First non-java_lcg family through Steps 1 to 6 in a practice run**, as far as the record shows. Stage E is where any family-specific fault would show, before training.
8. Hardware: one 3080 Ti. The second card and rig power are held.

**Decisions for the owner (after Beta's review)**
- **D1.** Examination on S only, or also on the clean `lcg32` stream (about 12 to 24 h more)? *Recommended:* S first, and the clean stream only if S's segment 1 shows learned below unlearned.
- **D2.** Step 5's first model on [0, 1990), so that C is unread. The third run used "without the last 300". *Recommended:* yes, because C has to be clean.
- **D3.** Wait for s922a to land before the examination, or run with the regime route recording only? *Recommended:* wait, because the planted change exists to test it.
- **D4.** `per_seed_sieve_features` (landed `7cac105`, off): measured both ways in Stage E, and the examination uses what Stage E shows. It is the only independent per-seed sieve signal (fact file 2.3). The lead first confirms it works with the alignment correction.
- **D5.** 2^28 seeds per trial for S, N1 and N2 (your counted size) and 2^26 for P_J (your screen size)?
- **D6.** WATCHER approves retrains in this practice workspace only, as in the third run.
- **D7.** Rigs for Step 3 (power go), or VM101 alone?

*Nothing above is authorized by this design. Implementation, configuration, GPU use and execution wait for Beta's review and then the owner's authorization.*
