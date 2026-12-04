# X-RANDOM-SCREEN R1 - Team Alpha pre-commit code review request

2026-12-04 PST. Round 1 of a new thread. Written by Alpha (lead). One round is planned.

Review class: **BEFORE COMMIT**. Step 1 launch path: the CLI, hops 2 and 3, and the study body that
every Step 1 run uses (CLAUDE.md "Beta reviews").

Base: main `f66b534`. Nothing of this is committed.

Candidate: one patch, `/mnt/scratch/s91/s90d_random_sampler.patch`, sha256
`9f1348b7a85f186bcdb6c8d9366e3253dca5d0656397da013caaa5d5e6d0d787` (138,708 bytes). It is applied,
uncommitted, in `/mnt/scratch/s91/beta-s90d` (a clone at `f66b534`).
**All file:line anchors below are in that tree.** Read there; do not write there.

| sha256 after apply | file |
|---|---|
| b86cdfcc069ecaf1429fe873ee0d46c3a25da7f260bf92b7bd5897873a214686 | window_optimizer.py (+64) |
| 3333e8bad7b2ad7500924c58685ba27a4d2f29ee2ef9dad8d5f105875f2e4ac7 | window_optimizer_bayesian.py (+4) |
| a4f26c2aaecab25c9d128d0872f92e545467beb8d1f833aa8c1e0c017c50f668 | window_optimizer_integration_final.py (+31) |
| 0b92e79e344daff44b5c511124d306e25af65c9b646ecf85e75049974612522c | utils/step1_sampler.py (new, 178 lines) |
| bf6e8c57ace903839b72d009a8969d8b1a5fa3544b8dfc04b4a98508602a3eb1 | tests/test_step1_random_screen.py (new, 1280 lines) |
| be3a1b248f64cd060c3f8ca6b0640a2a0bebede89d89f8ce8d0df1ea871a7443 | docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md (new) |
| e2ca8cd6ac788b3f9dfbf454a8474b4336444ef2dd5f0f03d3e763437cac511e | docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md (new) |

No file is in the owner-by-hand set. The WATCHER manifest and the parameter registry are not changed.

Separate from this thread: three inert pieces (the practice-stream library, the CD-17 trend record, the
LL-13 lineage fields) land on main under the owner's yes of 2026-12-04 04:02, in the after-commit class
you gave them in X-SELFPLAY-DESIGN R2 Q4. They touch none of the files above. A notice follows.

## Prior record

**Searches.** By the build agent on `f66b534`, 2026-12-03: seven searches, listed with their hits in the
READY note, section "Prior record". The lead did not re-run them. The lead read the patch to the three
tracked files and all of `utils/step1_sampler.py` on 2026-12-04.

**What already decides or records this subject.**
- `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md` Q3 (OBJECTION, LIVE) and its `:45`: "If
  uniform random is required, connect the existing `OptunaRandomSearch` through the screened launch path
  and prove both arms before use." This patch is that connection.
- Owner, 2026-12-03 21:12, verbatim: "Bayesian for the first run, and wire random in alongside it."
- Owner, 2026-12-04 04:02, verbatim, to the lead's numbered questions (3: send the random-sampler change
  to Beta before it lands; 4: discovery reads `[0, 4402)` only): "# 2 ye #3 yes #4 i agree".
  File: `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt`.
- `docs/TODO_CONSOLIDATED.md:85`: a random-strategy screen is refused as landed. `:303`: TPE against
  random is not certified. `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1006-1010`: the sampler label check before
  the study is recorded as open.
- S178: `--strategy random` fails closed. Unchanged here.

**Labels.** The connection: ALREADY RECORDED as wanted (your R2). NEW: the options `--optuna-sampler` and
`--optuna-sampler-seed`; the label check on every study; the post-search record check. CHANGES A RULING:
none.

**Not searched.** ser8 archives, the private repository, the rigs.

## What the patch does

1. **One new operator option.** `--optuna-sampler optuna_bayesian|optuna_random_control` with
   `--optuna-sampler-seed` (`window_optimizer.py:1910-1925`). The default is `optuna_bayesian` (TPE, as
   today). `--strategy bayesian` stays the only study route; `--strategy random` still fails closed.
2. **Random is accepted on the cheap-screen path only.** One validator and one refusal list
   (`utils/step1_sampler.py:38`, `:61`), called at the CLI (`window_optimizer.py:2127-2144`), hop 2
   (`:955-966`) and hop 3 (`window_optimizer_integration_final.py:2896-2909`). Random needs a screen
   objective and an integer seed 0..2**32-1, and is refused with `--resume-study`, `--step1-search-id` and
   `--config-file`. A screen objective already needs `--derived-anchor-domain` and `--anchor-holdout-guard`.
3. **The swap.** After every Brief II and screen refusal and after the screen plan is built, the inner
   Optuna entrypoint is replaced by `OptunaRandomSearch` with the same pruning and n_parallel
   (`window_optimizer_integration_final.py:3765-3775`; `utils/step1_sampler.py:89`). The kwargs travel
   hops 2 and 3 only when the sampler is not the default (`window_optimizer.py:1144-1146`, `:2334-2338`).
4. **A label check on every study.** `run_optimization` refuses, before any storage lookup or study
   creation, a sampler record that does not describe the sampler object: class, recorded class and seed
   (`window_optimizer_bayesian.py:492-495`; `utils/step1_sampler.py:126`, seed check `:105`).
5. **The saved record.** A non-default run's results must carry the study's own sampler record with the
   label and seed asked for, or the run is refused; no fallback label is written
   (`utils/step1_sampler.py:165`; `window_optimizer.py:1213-1218`;
   `window_optimizer_integration_final.py:3823-3825`).

## Evidence

- `tests/test_step1_random_screen.py`: 15/15 gates, 26/26 mutants, sentinel PASS (CPU, stub sieve, synthetic
  fixture).
- Fresh-copy proof s90p, A (four builds) beside B (`f66b534`), one run each, one tree per run:
  test_step1_screen 16/16 and 15/15, test_window_anchor_brief2 18/18 and 12/12,
  test_s172_d6_2_checkpoint_reconciliation 31/31, test_step0_switches_item6c 16/16, test_miner_skip_switch
  32/32 and 48/48, test_step1_bayes_storage_path PASS; same in A and B. Logs `/mnt/scratch/s90p/logs/`
  with `SHA256SUMS`. A also held the three inert pieces; they share no file with this patch.
- Attack s90dx (an agent that did not write the code): 1 BREAK (a seed above 2**32-1 passed every
  refusal), 9 WEAK, 4 NOTE. Fix pass 1 fixed or gated findings 1-11. Report and READY note are in the tree.

**Not run.** Any GPU, rig or real-draw run. No attack pass after fix pass 1. The walk-forward self-test.
`tests/test_chapter1_p0_corrections.py` (its clean control builds the coordinator). The build agent ran the
CLI twice without the test stub; by its reading both stopped at the local dataset pointer check before any
ssh; that was not measured. The rigs were off.

## Known and left open

- Attack #12: `step1_trial_history` has no sampler label, and a second arm at the same `seed_start` loses
  its rows (`INSERT OR IGNORE`). Until fixed, arms are compared from each arm's study file and results JSON.
  A to-do row is being added.
- Attack #13: the post-search refusal raises outside the `try` that records `search_raised`. Moot while
  `--step1-search-id` is refused with random.
- An explicit `--warm-start-*` pin is enqueued first under random too.
- WATCHER cannot pass the two new keys (same as `step1_objective` and `screen_config`; your R2 Q3 open).
- The seed check reads Optuna private attributes (`sampler._rng._rng`, `utils/step1_sampler.py:105-123`).

## Questions

Please keep to cases that can happen on this system as it runs today, and read only the sections and line
ranges you need. Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL`) / `SUGGESTION` /
`NEEDS EVIDENCE`.

- **Q1.** The default path. For a run without `--optuna-sampler`, is anything changed? The label check
  (`window_optimizer_bayesian.py:492-495`; `utils/step1_sampler.py:105-162`) now runs on every study,
  TPE included, and reads Optuna private attributes. Can it refuse a correct default run on this system
  today?
- **Q2.** Refusal order. Under random, can a study start before every Brief II and screen refusal has
  fired (`window_optimizer.py:2127-2144`; `window_optimizer_integration_final.py:2896-2909`, `:3765-3775`)?
- **Q3.** The record. Can a random run save results that do not name the sampler and the seed, or that
  name another (`utils/step1_sampler.py:165-178`; `window_optimizer.py:1213-1218`;
  `window_optimizer_integration_final.py:3823-3825`)?
- **Q4.** Does this close the first point of your R2 Q3 (the screen refuses random)? The dataset boundary
  is separate: the owner agreed at 04:02 that discovery reads `[0, 4402)` only.
- **Q5.** The open items above (#12, #13, the warm-start pin): may they wait, with a to-do row, while arm
  comparisons read the study files and the results JSON?
- **Q6.** The tests: do G-DEFAULT-OBJ, G-DEFAULT-CLI and G-DEFAULT-OW show the default path is unchanged, or
  is there a gap that matters?
