# Fourth practice experiment: amendment 1, complete (for Team Beta)

Team Alpha (Claude, advisor session), 2026-12-27, 7:40 PM. Amends `claude/FOURTH_PRACTICE_EXPERIMENT_DESIGN_20261227.md`; any section not named here stands as written.
References are to main `9691f25`. Checked by reading code and records only. Nothing was run, configured or launched, and no GPU was used.

This version replaces the 7:20 PM draft. It answers Beta R1 (points 1 to 4) and Beta's verification note of 7:13 PM (V1 to V4). It also covers two errors I found myself: point 5, and blocker A, which changes the examination stream's family.

---

## Blocker A. The alignment correction knows java_lcg only, so stream S cannot be `lcg32`

- **The fact.** `utils/sequence_alignment.py:357-358` refuses every family but java_lcg with mod 1000: *"sequence_alignment knows java_lcg with mod 1000 only"*. Its walk reconstruction is the java_lcg arithmetic (`:30-32`, the multiplier `0x5DEECE66D` and a 48-bit mask).
- **What follows.** With the correction on, Step 3 stops on an `lcg32` population. With it off, the practice set-up needs two sessions, and training runs with the misalignment that correction 2 exists to remove. Neither is acceptable for this examination.
- **Smallest resolution, no code (proposed).** Every stream in this experiment is java_lcg, the family that Steps 1 to 6, the alignment correction and three practice runs have already carried.
  - **S, the examination stream:** java_lcg, one seed below 2^28, one session (midday), 2,590 draws, consumption pre 3, `noise.replace_frac` 0.05, and one reseed at draw 2,440 (seed below 2^28). The reseed is the planted change, at examination draw 151.
  - **N1** (all draws uniform) and **N2** (reseeded at every draw, java_lcg) are unchanged in purpose.
  - **P_J** (the third run's stream) is unchanged.
- **What this does to reachability** (with `generator_phase` 0, fact file 2.53). A survivor can match S's generator state only in a window that starts at row 0 (the seed), or right at the reseed. Anywhere else, every survivor is a mimic. This matches TFM's objective (Beta point 1): the examination population is a mimicry population by construction.
- **Positive control.** The machinery check uses one **pinned trial at offset 0 on S**, through the existing warm-start flags (`window_optimizer.py:884-890`; the third run pinned its window the same way, `play_once.py:51-52`). It runs in its own tree, goes through Steps 2 and 3 and the Stage E analysis, and **never enters the examination population**.
- **Not proposed:** extending the alignment correction to `lcg32`. That would be new development under Beta review, and this assignment does not need it.
- **Withdrawn:** the 7:20 PM draft's `lcg32` rationale (design section 2, "Why a 32-bit-state family"; section 10 items 5 and 7).

---

## Point 1. The scientific objective (Beta R1 point 1)

**Two parts, reported apart:**
- **(a) Engineering verification.** The pinned offset-0 population on S, and P_J at place 0. Do Steps 2, 3 and 6 carry the information to pools? This is a check on the machinery only.
- **(b) The mimicry question, TFM's objective.** The 40-trial Bayesian population on S. Does forward information exist among survivors that pass both sieve directions without being the generator's state, and does the ML learn to rank them?

**Subgroup label, after the run, from the sealed truth folder only.**
- *State-matching:* reproduces the generator's draws over its window and the next 50 draws (`prng_registry.get_cpu_reference`).
- *Mimic:* every other survivor.
- The pipeline never sees the label. If a Bayesian trial happens to land at row 0 or at the reseed row, its state-matching survivors are reported apart.

**Reporting rule.** A result that rests on state-matching survivors is labelled engineering verification. It is never cited as evidence that the ML learned a statistical relationship.

---

## Point 2 and V3. The multi-trial path: existing work, reused

`play_once.py:209-210` refuses more than one trial (U-34, row B37). The existing mechanism is **U-34 option (d): chained one-trial launches that resume one Optuna study by name.**

- **Exact precedent: run07** (2026-12-13, `docs/drafts/run07_v1/RUN07_SERIES_RESULT_20261213.md`). Same objective (`bidirectional_count`), one study, three one-trial launches. Each launch had its own empty staging folder, and launches 2 and 3 printed `RESUMING study` (`:60`, `:109`). The published generation grew cumulatively, 12,436 + 1,777 = 14,213 rows, and Steps 2 and 3 consumed it whole: `[s81b] scored rows equal the NPZ (14213 seeds)` (`:110`, `:124-126`).
- **Operator loop:** `docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md` §4 P06 (`one_launch`) and §5 A1.2 (resume by name, with a grep stop when a launch does not resume). The screen flags (`--step1-objective screen_hits`, `--screen-config`) are dropped, which gives run07's form.
- **What changes:** only `--prng-type java_lcg` (unchanged from the third run), S's file, the seed range, the trial count and `--sequence-alignment` handling.
- **Unchanged:** `play_once.py` is not used or modified. U-34 option (b), persistent workers, stays switched off (`f7546c4`; row B169).

---

## V1. The random exploration arm

**The fact.** `utils/step1_sampler.py:73-76` refuses `optuna_random_control` when the objective is `bidirectional_count` (*"it is wired only through the cheap-screen path"*). It also refuses `--resume-study` (`:79-80`). So the random arm as designed cannot run. The 7:20 PM draft had not accounted for this.

**Options, both without code:**
- **(a) Drop the arm.** Write it into section 4 as an exclusion with this reason. The only thing lost is the Bayesian-against-chance comparison for discovery.
- **(b) The same control, by existing means (recommended).**
  - 20 windows are drawn uniformly from Step 1's search space with a declared random seed (window size, offset inside the guarded anchor domain, session, skip range, thresholds).
  - Each runs as a fresh one-trial study pinned with the warm-start flags, objective `bidirectional_count`.
  - The draw is the experimenter's, not Optuna's sampler, and is labelled so.
  - Its survivors are used for comparison only and never enter the examination population.
  - Cost: about 20 launches.

Separately, TPE's first 3 trials are random start-up trials in every Bayesian study (`window_optimizer_integration_final.py:4303`, `n_initial=3`; `window_optimizer.py:501`). They are reported as such.

---

## Point 3. Data boundaries (Beta R1 point 3)

**Facts:**
- The split is taken on the whole supplied file, at `int(0.8 × n)` (`window_optimizer.py:756-761`; `utils/dataset_histories.py:58-63`). `leave_out_last` only shortens the holdout.
- Practice set-up builds the prefix as the stream minus `--holdout N`. It refuses unless the scored file, the sidecar and the model are bound to that prefix's sha256 (`run_practice_loop.py:138-161`, `:236-238`).
- Screen confirmation blocks must lie inside Step 1's own file (`utils/step1_screen.py:497-505`).

With the original `--holdout 300`, block C [1990, 2290) would have fallen inside Step 3's target holdout. My original design was wrong here.

**Option A (proposed): one prefix for Stage E and the examination.** Generate S with `--holdout 600`, run Steps 0 to 5 on the 1,990-draw prefix, then set up with `--holdout 600` from the same outputs, so the binding check passes unchanged.

| Block | Draws | Read by | Status |
|---|---|---|---|
| Prefix | [0, 1990) | Steps 0 to 5. Existing split: train [0, 1592), holdout [1592, 1990) | Development |
| C | [1990, 2290) | The Stage E analysis only (from the truth folder, rows asserted in the script), then released one at a time by the loop | **Development validation**: used for decisions, never examination evidence |
| Examination | [2290, 2590) | Nobody, until each draw is released | **The only examination evidence** |

- The loop releases 600 draws; the first 300 (C) are reported as development.
- This replaces decision D2.
- Cost: the loop takes 24 to 48 hours.

**Option B:** Stage E on 1,990 draws, then Steps 1 to 5 again on 2,290 draws. It costs 6 to 10 more GPU hours, and the population examined would not be the one Stage E measured. *Not recommended.*

---

## V2. Survivor accumulation: what the pipeline itself excludes, and what the experiment adds

**Normal pipeline behaviour (unchanged):**

| Mechanism | Effect |
|---|---|
| One row per seed (`utils/run_finalizer.py:714-724`, `_select_l2_winners`) | A seed found by several trials or modes is kept once, carrying the winning record's trial. No survivor is lost. Multiple-trial seeds are counted and reported, and the subgroup tables use the kept record's trial. |
| The 50,000 cap: the P10 volume gate (`scripts/survivor_volume_gate.py:1-46`; cap file `config_manifests/survivor_volume.cap`) | **A pre-launch decision, not a truncation.** It predicts each phase's count for a given window and answers PROCEED or REFUSE. It removes no survivors. It can only check a window known before launch (a pinned trial), not a Bayesian trial. When it refuses, the decision goes to the owner, as in Run 3 and run07 (owner one-off, 2026-12-13 12:02 PM). No survivors are dropped without his word. |
| Large results | Spooled to disk instead of sent inline (`miner/range_miner_worker.py:1468-1474`); not cut. |
| Step 2 | Samples 450 survivors to tune the scorer only. Step 3 scores every survivor (run07: scored rows equal the NPZ). |
| Alignment checks in Step 3 (`utils/sequence_alignment.py:329-366`) | **Stop the run; never filter.** Rows are left unchanged ("None is dropped"). A trial is refused if its window reaches into the holdout, leaves fewer draws before the holdout than the inputs need, or used a constant skip range other than 0 to 16. `--anchor-holdout-guard` keeps windows clear of the holdout (`utils/window_anchor_domain.py:25-30`). The other two cases would show at Stage E as a stop, which is reported to the owner, not worked around. |
| Shared seeds | Refused by the alignment check (`:316-326`). After the one-row-per-seed finalizer it should not occur; this is confirmed on the first chained population. |

**Restrictions this experiment adds:** only that control populations (the pinned positive control, the random-window arm, P_J, N1, N2) are kept out of the examination population. Every survivor of the 40 Bayesian trials on S that passes the existing pipeline enters Steps 3 to 5.

**To confirm at the smoke (launch 1), not assumed:** the alignment check reads each trial's settings from the cumulative B123 settings record (`window_optimizer.py:1225-1246`; `window_optimizer_integration_final.py:3227-3250`). That every chained trial appears there is checked on the first two launches.

---

## Point 4 and V4. Comparable baselines, alignment, and no disqualification by unlearned pools

**Statistics (added to section 7):**
- Every expectation uses each pool's actual distinct count (the grader's exact test, `scripts/diagnostics/e2e_grader.py` R4, R7, R8).
- Learned, unlearned and random pools are compared draw by draw on the same draws, with an exact sign test on the draws where they differ.
- The pools of 20, 100 and 300 are nested, not three independent tests. Inference uses the one declared primary comparison (D8). Everything else is Holm-adjusted and labelled descriptive.
- The draws within one model generation are tested per draw. Learning effects are compared by generation and by segment.
- In Stage E, survivors of one trial share a window, so the tests use permutations with whole trials as the shuffled unit, and Benjamini–Hochberg correction across trials and features.
- No isolated result is conclusive: a reading of 7.3 applies only when it holds across k sizes and both segments, and N1 and N2 show nothing.

**Alignment in the measurements after the search:**
- The Stage E analysis builds its pools with `scripts/diagnostics/e2e_vote_harness.py`. On aligned rows, that file votes with each survivor's own place, as Step 6 does (`:928-933`, `utils.sequence_alignment.votes_at`). It refuses the one arm that would override places (`:531-533`).
- It runs on Step 3's scored rows, which carry the place records.
- **Correction to my 7:20 PM draft:** `utils/step1_screen.py` does not read alignment, so its scoring is **not** used; the harness replaces it. Section 5.1's "Cheap Screen scoring" means the harness's aligned unlearned pools.
- Grading, attribution and retraining in the loop already apply the correction in a practice workspace (`9691f25`).

**No disqualification by unlearned pools:**
- Weak or absent unlearned-pool performance on C does **not** keep a population, or any of its trials, from training. Every Bayesian survivor is trained on.
- The reading in 5.4 changes accordingly:
  - Training is withheld only for a fault: information on N1 or N2 (a leak), a pipeline stop, or a failed positive control (the machinery loses information it is known to carry).
  - "No unlearned signal on S's mimics" is reported to the owner as a finding, together with the feature-to-forward correlations of 5.2. *Recommended:* train anyway, because the examination asks what the ML can learn, including relationships that the unlearned ranking does not see.
  - In the examination, learned minus unlearned is the measure of exactly that.

---

## Point 5. Cheap Screen is not Step 1's objective

- **Why it cannot be.** A screen-objective run is admitted only on the fingerprinted real 4,402-draw prefix (`window_optimizer.py:2660-2673`; `configs/discovery_boundary.json`). `utils/discovery_boundary.py:12-15` says there is no switch for it; that is the owner's boundary of 2026-12-04. Beta confirmed this independently (7:13 PM).
- **What Step 1 uses instead.** `bidirectional_count`, TFM's original objective, for the first search and for any regime rerun alike. Design section 10 item 2 is withdrawn.
- **The screen's role** is observation only, through the harness (V4). It removes no survivor and steers no search.
- **Not proposed:** admitting synthetic files to the boundary check.

---

## Sections 3, 4, 9 and 10: the changes in short

- **Section 3, Step 1 row:** RANGE-MINER, `--prng-type java_lcg`, both skip modes, Bayesian TPE, 40 chained one-trial launches (run07's form), 2^28 seeds per trial, `bidirectional_count`, `--derived-anchor-domain`, `--anchor-holdout-guard`. The random arm follows V1, and the positive control is the offset-0 pinned trial.
- **Section 4:**
  - Cheap Screen: not the objective (point 5); its scoring is reproduced through the harness.
  - Random sampler: not usable with `bidirectional_count` (V1).
  - Alignment correction: on, java_lcg only (blocker A).
- **Section 9:** Stage E is unchanged at 6 to 10 hours (java_lcg at 2^28 is measured from run07 and Run 3). The examination loop is 600 draws under Option A, 24 to 48 hours.
- **Section 10:**
  - Items 2, 3, 5 and 7 are withdrawn.
  - D2 is replaced by **D2′: Option A or B** (recommended A).
  - New decisions:
    - **D8: the primary comparison.** Recommended: learned pools at k = 20 over the 300 examination draws, against the distinct-count expectation, with the paired random-control comparison beside it.
    - **D9: the random-window arm, V1 (a) or (b).** Recommended: (b).
    - **D10: java_lcg for every stream (blocker A).** Recommended: yes.
  - D1 and D3 to D7 are unchanged.

*Nothing here is authorized. Implementation, configuration, GPU use and execution wait for Beta's approval and then the owner's authorization.*

---

## Section 9 replaced: compute by hardware option (answer to Beta's compute question, 7:24 PM)

**M** means measured in an earlier TFM run (source given). **E** means extrapolated by me. No benchmark was run for this answer.

**Measured inputs**
- **Step 1, 25 workers (3080 Ti + 24 RX 6600), one-trial launch at 2^28, java_lcg:** launch to Step 1 PASSED took 5 to 6 min (Run 3 2026-12-08, three launches: 5.1, 5.9, 6.3 min; run07 2026-12-13: 5.0, 6.0, 4.0 min; this includes Step 0 and start-up). **M**
- **Step 1, 3080 Ti alone:**
  - screen trial 1 at 2^26: 23 to 178 s per launch, median 33 s, mostly fixed start-up and finish (row B38) **M**;
  - the run07 volume gate on the 3080 Ti swept one java_lcg phase over 2^28 seeds plus three phases on 2^26 samples in 32 s (11:56:55 to 11:57:27) **M**;
  - a full 2^28 trial (four phases) is therefore estimated at **1.5 to 3 min**. **E**
- **Third run on VM101 alone, 800 survivors** (`~/practice_third/times.tsv`, read only): Step 1 36 s at 2^24; Step 2 (100 trials, sample 450) 11.5 min; Step 3 17 s; Step 5 (four families × 20 trials, full diagnostics) 54.5 min. **M**
- **Third run loop:** 212 cycles in 331 min. Four retrain blocks stopped the loop for 49, 63, 66 and 69 min (247 min, 75% of the loop's time). The other 208 cycles averaged **24 s**. **M**
- **Run 3 and run07 with the rigs, 12,000 to 14,000 survivors:** Step 2 about 5 min, Step 3 about 2 min; Step 5 16.5 to 19 min (lighter Step 5 settings than the third run). **M**

**What stays sequential or cannot use the rigs**
- Step 1 trials of one study run one after another: TPE reads earlier trials, and there is one coordinator on port 5700 and one TFM run at a time. The five Stage E streams run one after another for the same reason.
- The practice loop is sequential by design: each draw is sealed before the next is released, and a retrain stops the loop (the gaps above).
- The practice workspace pins its execution set to `localhost` (the marker's `execution_set_nodes`). Steps 3, 5 and 6 inside the loop therefore run on VM101; the rigs could serve the loop only through a configuration change, which is not proposed.
- Step 5 trains its four families one after another today. Concurrent training (P1 families, P2 neural-net folds) is in development and not landed.

**Estimates.** About 103 trials at 2^28 and 42 at 2^26 in Step 1; 6 populations through Steps 2 and 3; Option A (600-draw loop, about 12 retrain requests at one per ~50 draws).

| Part | VM101 alone | VM101 + three RX 6600 rigs | Both 3080 Tis |
|---|---|---|---|
| Step 1, Stage E | 3 to 6 h (**E**, from M inputs) | 12 to 13 h (**M** per-launch time × trial count): slower at 2^28, because the fixed cost per launch is larger | Not estimated: the second card is held by the owner |
| Steps 2 and 3, 6 populations | 1.5 to 2 h (Step 2 **M**; Step 3 scaled linearly, **E**) | About 45 min (**M** per population) | — |
| Step 5, first model | 1 to 2 h (**E**, between the M figures above) | Same (Step 5 runs on VM101) | — |
| Loop, 600 draws | 14 to 30 h: 600 × 24 s = 4 h (**M** rate), plus 12 retrains × 50 to 70 min (**M** at 800 survivors), more for a larger population (**E**) | Same (pinned to localhost) | — |
| **Total** | **about 20 to 40 h** | **about 19 to 39 h with Step 1 kept on VM101 and only Steps 2 and 3 on the rigs**; using the rigs for Step 1 too makes it longer | — |

**Concurrent training, if landed and switched on before the start:** it acts on Step 5 and the retrain blocks, which were 75% of the third run's loop time. Ceiling: a retrain takes the longest family's time instead of the sum of four. The third run did not record per-family times, so the real gain is not known. If the families were equal, the loop would fall to about 7 to 14 h and the total to about 13 to 24 h (**E**, upper bound on the gain). Measuring the per-family split would need a GPU run, which needs the owner's yes.

**Recommendation.**
- Step 1 on VM101 alone. The time of launch 1 (the smoke) replaces the extrapolated 1.5 to 3 min with a measured figure, before the other launches; this is part of the run, not a benchmark.
- The rigs for Steps 2 and 3 only if the owner gives the power go (saves about 1 h).
- No new parallelisation.

The original 31 to 62 h came from the lcg32 assumptions and an over-scaled Step 1 figure, and is replaced by this table.
