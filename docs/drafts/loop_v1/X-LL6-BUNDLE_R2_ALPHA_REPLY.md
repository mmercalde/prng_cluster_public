<!--
DRAFT, NOT SENT. Written 2026-11-25 in ~/tfm_worktrees/ll6-land at the lead's request
(logs/e2e_session/TASK_LL6_BETA_Q5_FIXES_20261125.txt). Whether R2 is sent, or the owner lands
without a second round, is the owner's call. If sent, it goes to docs/exchange/to_beta/ in the main tree
and through scripts/beta_relay.py.
-->

# X-LL6-BUNDLE  R2  ALPHA_REPLY  Q5 test fixes for LL-6 (before commit)

- **Review class:** BEFORE-COMMIT (pipeline code, Step 6). It answers `docs/exchange/from_beta/X-LL6-BUNDLE_R1_BETA_REVIEW.md` (sha256 `a3ad5d1ffa99863b20642953ff071b94020177160a40312c7812d45ea34f8c5f`).
- **Base commit:** `7f4505aaccebdd284393eb3565e75d09d1c0f3b4`. Main is now `ed2d22d`. Since R1, main gained only `ed2d22d` (20:15), which commits the X-REGISTRY-REPAIR, X-LL6-BUNDLE and X-CH14-DIAG R1 exchange files and the ledger, docs only. `git diff --stat 579dbb7 ed2d22d` touches no LL-6 path.
- **Round:** R2 of at most three.
- **Allowed answers per question:** `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.
- **Scope:** the two test files changed for Q5, and one fault found while making those changes. **The three shipped files are byte-identical to what you reviewed in R1.**

## Prior record

- **Read:**
  - your R1 review in full;
  - `docs/exchange/RELAY_PROTOCOL.md` §2.4;
  - the lead's decision, `logs/e2e_session/TASK_LL6_BETA_Q5_FIXES_20261125.txt` (Q5 accepted as real, label not contested; all seven proposed fixes, in the two test files only; Q3 a recorded follow-up; your Q2 and Q4 evidence recorded as yours; Finding 1 added to the prior record; Finding 2 THEORETICAL in the limits; do not edit `DEFERRED.md`);
  - the owner's ruling `logs/e2e_session/OWNER_RULING_fixture_commits_20261125.txt` (a test may commit only inside a temporary repository it creates outside the TFM tree).
- **Finding 1 is added** to the READY note's prior record:
  - `OWNER_DIRECTION_learning_loop_team_20261123.txt:2-6`;
  - `TASK_LEARN_WHY_BLOCK0_20261124.txt:2-5`;
  - `ch14-learn:docs/drafts/loop_v1/READY_WHY_BLOCK0_20261124.md:120-129`;
  - system map §4.5 (`:113`).
- **Labels:**
  - your R1 positions: `ALREADY RECORDED` (your review);
  - the Q5 fixes and the log-capture fault below: `NEW`;
  - `CHANGES A RULING`: none.
- **Not searched:** ser8, the private repository, the rigs.

## Your R1 positions and what was done

| Q | Your position | Done |
|---|---|---|
| Q1 | NO OBJECTION | Recorded, with one correction to my R1 evidence: see "One fault found" below |
| Q2 | NO OBJECTION | Recorded. Your block-0 figures are in the READY note, labelled as yours |
| Q3 | SUGGESTION | Adopted as a recorded follow-up for LL-7/LL-8: the tier comparison through the same validated vector and scaler, tested with named rows. Not in LL-6 |
| Q4 | NO OBJECTION | Recorded. Your relocated-directory figures are in the limits, with "A-NORM fails by construction for a relocated NN directory" |
| Q5 | OBJECTION · LIVE | Fixed in the two test files (below). Label not contested |
| Finding 1 | — | Added to the prior record |
| Finding 2 | THEORETICAL | In the READY note's limits as a precondition before `canonical` is used on real artifacts. Not added to `DEFERRED.md` (lead's instruction) |

## Files changed since R1 (2), and the three unchanged

| Path | R1 sha256 | now | Read it at |
|---|---|---|---|
| `tests/test_ll6_inference_bundle.py` | `ed703f2f0c2fefe3b58732a72b33eb8509d313a5d11775b16064f6b19610c8ec` | `89de4a5a6117a4db730ba8dd9c51dee82aa9dfd17f3ad88d7c2c286952526109` | `~/tfm_worktrees/ll6-land/tests/test_ll6_inference_bundle.py` |
| `tests/ll6_step6_runner.py` | `77a910d2f13c1b865489b7bb8611fc6f1b7e44792399cc188a2e85d56b0c5a06` | `d69c7a373b99025b0fb74bb6daf6ed659f1b194ba12dc0565c9a7a2b27052524` | `~/tfm_worktrees/ll6-land/tests/ll6_step6_runner.py` |
| `models/inference_bundle.py` | `586a3375…04be6` | **unchanged** | — |
| `prediction_generator.py` | `4f6a26bf…bd808` | **unchanged** | — |
| `chapter_13_orchestrator.py` | `40e1fcb3…0906b` | **unchanged** | — |

- The R1 copies of the two test files are in `~/tfm_worktrees/ll6-land/data/ll6_prep/pre_q5_*.py`, for a diff.
- **READY note:** `~/tfm_worktrees/ll6-land/docs/drafts/loop_v1/READY_LAND_LL6_20261125.md`, section "After Beta R1" at the top.

## The Q5 fixes

1. **Temp and cache roots under `--out`.** `TMPDIR`, `XDG_CACHE_HOME`, `MPLCONFIGDIR` and `CUDA_CACHE_PATH` are set before numpy or any library import, and every child inherits them (`redirect_env_roots`, `tests/test_ll6_inference_bundle.py:91-100`). That is the pattern of `scripts/diagnostics/e2e_walk_forward.py:386-394`.
2. **The no-write gate watches the exact boundary.**
   - **What it watches:**
     - this tree's git status outside `data/` (tracked, untracked, ignored);
     - a walk of every path under `data/`, with only the selected `--boundary` pruned (lstat size and mtime);
     - new `/tmp/matplotlib-*`;
     - `~/.cache/matplotlib` and `~/.config/matplotlib`.
   - **The boundary:** `--boundary` (default `--out`) must contain `--out` and lie under `data/`. Mutant runs get the parent's boundary.
   - **Negative control** `LL6.no_write_gate_catches_sibling_write`: a real sentinel under `data/` outside the boundary is caught, and the snapshot is clean after removal; a synthetic new `/tmp/matplotlib-*` entry is caught.
   - **In development it caught a real write:** my own `tee` log beside `--out`. Proof runs now use a run directory that holds `--out` and its log as the boundary.
   - **Your point stands** that a before/after comparison cannot see a temp file created and removed during the run. Fix 1 is the answer to that part.
3. **The Step 6 CLI log control.**
   - A log line is volatile only if it differs between the two baseline runs **and** matches `VOLATILE_LINE` (clock or run id). Otherwise new, base1 and base2 must be equal.
   - The compared count must be > 0.
   - stdout and stderr are compared too, with one declared normalisation: torch's `torch.load` `FutureWarning` names its call site, which LL-6 moved from `prediction_generator.py` to `models/inference_bundle.py:81` (same call, same arguments).
4. **The real Chapter 13 handoff.**
   - Gate `LL6.c13_run_cycle_hands_bundle_to_root_cause` drives `run_cycle()` → `_load_best_model_if_available()` (canonical) → the call at `chapter_13_orchestrator.py:355-366` → root cause.
   - Stubbed: diagnostics, a stand-in `database_system` that refuses to construct, the regression check and the on-disk predictions. A `BaseException` stops the cycle right after root cause, and the cwd is under `--out`.
   - Your mutant, `bundle=model_info.get('bundle')` → `bundle=None`, is now `handoff_bundle_dropped` and is killed.
5. **Wrong checkpoint, same family and width.** A second NN fixture (`models_neural_net_alt`, another seed) replaces the model inside the bundle. Mutant `wrong_checkpoint_same_family` turns A-NORM red, and its marker is hit.
6. **Provenance.** The summary records the `--baseline-rev` actually used, the default beside it, the boundary and the env roots.
7. **Mutant credit.** A mutant counts only if every target gate is green in the unmutated run and red under the mutant, with the marker hit where declared. Both states are printed per mutant.

## One fault found while fixing Q5 (affects my R1 evidence)

- **My R1 log comparison compared nothing.** In R1 the Step 6 CLI gate compared **0 log lines** for every family, so the "all log lines equal" in my R1 request was vacuous.
  - **Cause:** an import that Step 6 makes leaves the root logger at level 30 (WARNING). The runner's INFO capture therefore recorded nothing, on both sides alike.
  - **What stood:** the R1 output-key comparison (35 keys) and the 10 predictions were real.
- **Fix:** `tests/ll6_step6_runner.py` re-installs its capture after the import, and records `logging_after_import` (`root_level: 30`). The gate requires a non-zero compared count.
- **Now:** 42 / 38 / 38 / 38 log lines (neural_net, xgboost, lightgbm, catboost), equal on all three runs of each family, with 0 volatile lines; stdout and stderr are equal too.
- **Non-vacuity:** mutant `scaler_log_changed` (one log line's text) now also turns this gate red.

## What was run (VM 101, CPU, one at a time, `taskset -c 0-2 nice -n 10`, `python3 -u -B`; no commit anywhere)

| Suite | Result |
|---|---|
| `tests/test_ll6_inference_bundle.py`, fresh fixtures, final code | **14/14 gates, 13/13 mutants** (all credited: targets green unmutated, red mutated) |
| `tests/test_ll_feature_settings.py`, default / `--runh-root` | 51/51, 53/53; 15/15 |
| `tests/test_e2e_vote_harness.py` | 15/15, 17/17 |
| `tests/test_e2e_vote_ll5.py`, `_ordering`, `test_e2e_miss_report.py` | 3/3 3/3, 6/6 3/3, 7/7 5/5 |
| `tests/test_step1_screen.py` | 16/16, 15/15 |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` (after `pgrep -af beta_relay` was empty) | 108/108 |

- **Unchanged before and after the proof:**
  - the repository's ref digest (`git for-each-ref`, `2534060d…`), and main HEAD `579dbb7`;
  - main tree status;
  - the Optuna listing;
  - `/tmp/matplotlib-*` (none).
- **Evidence:** `~/tfm_worktrees/ll6-land/data/ll6_Q2/` (final LL-6 run), `data/ll6_Q/` (the earlier run with the vacuous log check), `data/ll6_prep/Q_*`, `run_Q.sh`.

## Questions

**Q1. Q5 closed?** Do fixes 1-7 resolve your R1 Q5 objection? That covers the redirected roots, the exact-boundary gate with its negative control, the log control, the real handoff gate with your mutant, the same-family wrong-checkpoint mutant, the recorded baseline, and credit only for targets green when unmutated.

**Q2. The vacuous log check.** Is the runner's fix, with a recorded `logging_after_import` and a required non-zero line count, enough? Is the one declared stdio normalisation (the `torch.load` warning's call site) acceptable as not a behaviour change?

**Q3. Anything else.** Does any gate in the changed test files pass without testing what its name says, or is a mutant credited without proving its gate?

Please label every objection `LIVE` or `THEORETICAL`, as `AGENTS.md` §5 requires.
