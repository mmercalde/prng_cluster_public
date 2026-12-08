# X-R22-FINALFIT R1 - Alpha review request: CODE review before commit (Step 5 final-fit settings package)

## Prior record

**Thread check.** No existing thread on these subjects: `docs/exchange/to_beta/` has no X-R22 or
X-FINALFIT entry, and no Beta review in `docs/exchange/from_beta/` covers R-22 or this package
(checked 2026-12-07 in worktree `~/.local/state/api-agents/worktrees/20261207-122901-s126a` at
`d97d26a`). This thread is new; this is Round 1.

**Searches run** (worktree at `d97d26a`, 2026-12-07; `/bin/grep -rniE`, hits read):
- Scope 1 — `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*.md`, `docs/TB_RULING_REQUEST_*.md`,
  `docs/PROPOSAL_*.md`, `docs/CHAPTER_*.md`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`,
  `docs/BACKLOG.md`, `docs/LEADS.md`:
  - `R-?22|final.fit|final_fit`
  - `study.reuse|FixedTrial|subsample_freq|split.seed|split_seed|seed_source|study marker|study_marker`
- Scope 2 — `docs/exchange/` (to_beta and from_beta):
  - `R-?22|final.fit|final_fit|study.reuse|split.seed|subsample_freq|FixedTrial`
- Also read: the five build records (s115a, s119a, s119b, s122a, s125a `*.result.json` under
  `~/.local/state/api-agents/worktrees/`) and the three owner rulings below.

**Documents that decide, authorise or record the subject:**

| Document | What it settles |
|---|---|
| `docs/TODO_CONSOLIDATED.md:95` | R-22 row: the winning Optuna NN settings do not reach the final fit; measured live in run06r2c (best trial layers 191/147/89 patience 19, checkpoint 256/128/64); "Step 5 code: Beta reviews before commit". Build item, moved up by the owner 2026-12-06 |
| `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:176-179` | R-22 (Ch6 B3): root cause — the sidecar names `n_layers`/`layer_i`/`patience`, the checkpoint reads `hidden_layers`/`early_stopping_patience`; repair: rebuild the training config from the best trial |
| `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:184-186` | R-23 (Ch6 B4): CatBoost's sampled `iterations` and `depth` are never used |
| `docs/CHAPTER_6_AUDIT.md:200-207` | B3 as measured; the recorded repair direction is exactly the FixedTrial replay this package builds |
| `docs/TODO_CONSOLIDATED.md:282` | B116: run06r2c Step 5 measurement; next step named is the R-22 fix then a Step 5 rerun on run06r2c's data (not part of this package) |
| `docs/TODO_CONSOLIDATED.md:79` | Item 4 piece C carries "the Ch6 B3 = R-22 refit fix" |
| `docs/TODO_CONSOLIDATED.md:157` | A21: location of the R-22 plan (`docs/drafts/r22_v1/PLAN_R22_NN_SETTINGS_20261129.md`, unsent, in the s15b worktree) |
| `docs/TODO_CONSOLIDATED.md:117` | LL-1..LL-18 row: where the owner's study-version tag TODO row belongs (see the landing note below) |
| `logs/e2e_session/OWNER_RULING_lgbm_subsample_freq_20261206.txt` | Owner's choice: LightGBM in-process trainer gets `subsample_freq: 1`; folded into this package; Beta reviews all before commit |
| `logs/e2e_session/OWNER_RULING_r22_r1_no_halt_20261207.txt` | Reopened incompatible Step 5 study: refusal and message allowed, NO halt; the study-version tag TODO row goes under LL-15/LL-16 |
| `logs/e2e_session/OWNER_RULING_r22_package_finish_20261207.txt` | "proceed" on: B1, R2, R1 (fresh study under a new name, warning, recorded, no halt), seed the flaky CatBoost test, option (a): seed the Step 5 train/test split, fixed seed recorded in `best_model.meta.json` |
| `docs/LEADS.md:913,934,956,1083-1102` | The shim's `--split-seed` concept predates this package (walk-forward "split-seed floor" experiments); this package extends it into Step 5, no new concept |
| `docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:55` | A LIVE-conditional objection about study reuse in the compare-archives path — a different route from the Optuna search studies this package touches; context only |
| `docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md:51` | Final fit and checkpoint binding in the NN subprocess path — context |
| `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md:3-4`, `X-ITEM4-STEP2_R1_BETA_REVIEW.md:5-6` | "Study reuse" in item 4c / Step 2 wiring context — not the R-22 Step 5 path |

**Labels:**

| Item | Label |
|---|---|
| NN final fit replays the best trial's settings (FixedTrial) | ALREADY RECORDED: `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:176-179`, `docs/CHAPTER_6_AUDIT.md:200-207`. Built here |
| CatBoost final fit reads `iterations`/`depth` | ALREADY RECORDED: `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:184-186`. Built here |
| LightGBM `subsample_freq: 1` | ALREADY RECORDED: owner ruling 2026-12-06. Built here |
| `--split-seed` default 42, `step5_split` record | NEW as a Step 5 setting; owner option (a) 2026-12-07 07:42. The shim's `--split-seed` itself is pre-existing (LEADS.md above) |
| Study reuse: replay + distribution check, refusal, fresh study, no halt, old study untouched | ALREADY RECORDED as owner intent (`OWNER_RULING_r22_r1_no_halt_20261207.txt`); the implementation is NEW |
| `_r22` study-name marker | NEW (s122a R-1) |
| Shim pass-through/refusal/reach check; G01 set-aside and its exactness gate | NEW (s115a, s119b, s125a) |
| Test set-asides (`land_defaults` step5_split/optuna_study_reuse; `selfplay_nn` effective_params) | NEW |
| Landing note: the study-version tag TODO row (owner 07:37) is owed under LL-15/LL-16 (`docs/TODO_CONSOLIDATED.md:117` does not carry it yet) | ALREADY RECORDED (ruling); docs row update owed at landing, not code |

No CHANGES A RULING item. Not searched: the host, ser8 archives, `.127`, the rigs, the private
repository's other branches, `logs/e2e_session/` beyond the three rulings named (`OWNER_RULING_R22_up_20261206.txt`,
cited by `docs/TODO_CONSOLIDATED.md:95`, was not re-read), worktree folders other than the five named.

## Request

- Date 2026-12-07. From Team Alpha to Team Beta. **Review class: CODE review before commit.** Round 1,
  authorised by the owner (the three rulings above). Nothing is committed.
- **Base commit:** `d97d26a` (`d97d26a23754d5b0fed3e68d856f4407c641c097`).
- **Landing set (read-only for you):** `/home/michael/.local/state/api-agents/worktrees/20261207-124806-s127a/`
  (worktree of s127a, the final assembly). The 12 files below, nothing else; the worktree also holds
  run residue (`data/`, `.pytest_cache/`, `__pycache__`, the probe's scratch) that is not part of the
  package. Provenance: s127a copied the 12 s125a package files into its own worktree and verified all 12
  hashes against `/mnt/scratch/tfm_worktrees/s125a/package_sha256_final.txt` (all OK), then changed three
  of them for the Q2/Q7 fixes — `meta_prediction_optimizer_anti_overfit.py`,
  `tests/test_s115_study_reuse.py`, `tests/test_r22_lightgbm_final_fit_settings.py`. The table above is
  the post-fix set, re-hashed in the s127a worktree.

| sha256 | file |
|---|---|
| `447801b472c773aefc23ea2f863267219cd58b809f24249f0699ca85880092db` | meta_prediction_optimizer_anti_overfit.py |
| `1dab81f504bc30d46bc4b22587e321636a10295164a2f3251e363c0fedfe5f7c` | scripts/diagnostics/e2e_step5_shim.py |
| `aeafe084f14f859cd991b217de41aaaaa5f71b6c616776bc9111deb4840c71ac` | scripts/diagnostics/e2e_walk_forward_selftest.py |
| `5046de31ba158bdcd375388ec493589b57ef037b61093de515a767df6c0b06e5` | tests/s115_step5_tree.py |
| `921ad14d84b4d7024d135e370d1d0a72d16352b06f3b91c890ef7c6ca8d84628` | tests/test_ch14_diag_land_defaults.py |
| `26682c75857bff32e7754358f5eda4a3a7f7eb6b5b105344d6ec6c309f4b710c` | tests/test_r22_catboost_final_fit_settings.py |
| `34b61cf5dc3c2dcd9c9396e49ad54e5250d8a82b86ef30e95c07a817a2f58b6e` | tests/test_r22_lightgbm_final_fit_settings.py |
| `af8b13646bd22ad1e1ce749a82606f4af1152a79f03e217a0b2f4eefdd85eb2c` | tests/test_r22_nn_final_fit_settings.py |
| `11effeba2980da60903d4f3ac4d456252505d1d9133944a2ce84aa4a5e8d23b2` | tests/test_s115_step5_split_seed.py |
| `6ca4d08ea378fcfdec3d91a624bb75b1c851c060f092aa3ed77e4f5171a7d8bd` | tests/test_s115_study_reuse.py |
| `1f03aa4ee3ccb4f179fc08e42b51394f6d8ae577c973d502157c34d849a7e035` | tests/test_selfplay_nn.py |
| `ddf267746c408ecc22778d7df430099cfdeb550673baa5664f8413964a079e00` | train_single_trial.py |

**What the package changes** (all line numbers are the landing-set files; `mpo` = meta_prediction_optimizer_anti_overfit.py):

1. **NN final fit replays the best trial's settings.** The R-22 root cause: Optuna stores the raw names
   `n_layers`/`layer_i`/`patience`, the trainers read `hidden_layers`/`early_stopping_patience`. After
   `study.optimize`, the best trial is replayed through the same sampler on a `FixedTrial` and the
   resulting config drives the final fit (`mpo:2081-2085`); the record shows the chosen settings next to
   what was built, `match`/`mismatched_keys` (`mpo:3132-3178`). `train_single_trial.py` and the inline
   trainer read the replayed names (`mpo:1158`; `train_single_trial.py:605,684`). The `--dropout` CLI
   override is shown on the chosen side, the trial's sampled value kept under `overrides` (`mpo:3141-3151`).
2. **CatBoost reads `iterations`/`depth`** (R-23/Ch6 B4): the sampled values reach the fit and are recorded
   (`mpo:1316-1328`).
3. **LightGBM `subsample_freq: 1`** (owner ruling 2026-12-06) so the tuned `subsample` takes effect; read
   back from the fitted booster (`mpo:1216-1218`, `:1244-1246`).
4. **Split seed:** `--split-seed` (default 42, `STEP5_SPLIT_SEED_DEFAULT`, `mpo:511`) drives a local
   `np.random.RandomState(seed).permutation` for the train/test split (`mpo:1764-1791`); recorded as
   `step5_split` `{seed, seed_source, generator, n_total, n_test, permutation_sha256}` in every sidecar
   writer (`mpo:3180-3190`). The global numpy RNG is not touched. Compare children receive the seed only
   when one is given (`mpo:297`).
5. **Study reuse, no halt:** before any trial runs, every stored trial of a reopened study — ANY state —
   is replayed through `_sample_hyperparameters(FixedTrial(params))`; out-of-range values count as not
   replayable, and each stored distribution is checked against the current one via
   `optuna.distributions.check_distribution_compatibility` (`mpo:2145-2179`; the any-state loop at
   `mpo:2159-2160`, [s127a Q2(b)]). All replay: reuse, recorded `reused: true`. Any fails: the old study is
   left untouched, a WARNING names both studies, the run continues on a fresh study
   `<old>_<UTC-with-microseconds>_p<pid>Z`, recorded `reused: false` with reason and first problems
   (`mpo:2185-2238`); a `DuplicatedStudyError` rolls a new name (attempt suffix) instead of halting
   ([s127a Q2(a)], `mpo:2211-2231`). Never a halt.
6. **_r22 marker:** every Step 5 study name ends in `_r22` (`STEP5_STUDY_MARKER`, `mpo:517,2020`), so a
   study named by pre-package code is never reopened, and `step5_study_marker: "_r22"` is written into
   `best_model.meta.json` (`mpo:3180-3190`).
7. **Shim and self-test:** the shim detects a module that declares `--split-seed` (either quote style),
   passes its own seed through, refuses a differing value, and after the module returns verifies the
   seed demonstrably reached the split (exit 1 and `split_seed_reached_module: false` otherwise)
   (`e2e_step5_shim.py:243-257,344-366`). The walk-forward self-test's G01 sets aside exactly the new
   fields — `split_seed_passed_to_module`, `split_seed_reached_module`, `first_permutation` and its
   recorded `first_permutation_sha256`, the appended `--split-seed VALUE` argv pair,
   `step5_split.seed_source`, `step5_study_marker` — nothing else, with an exactness gate that plants a
   `different_extra_field` that must still fail (`e2e_walk_forward_selftest.py:825-868,1028-1046`).
   `tests/test_ch14_diag_land_defaults.py:492-496,556-558` sets `step5_split`/`optuna_study_reuse` aside
   against the base; `tests/test_selfplay_nn.py:263-268` sets `effective_params` aside from the current
   side before the pinned comparison (B1).

**Test table** — two rounds, both CPU only, run from the s127a landing-set worktree, venv torch python,
nothing set in the shell. s127a logs: `suites_reuse3.log`, `suites_lgb.log` in `/mnt/scratch/tfm_worktrees/s127a/`;
s125a logs (`suites.log`, `g.log`, report `s125a_report.md`) in `/mnt/scratch/tfm_worktrees/s125a/`.

s127a (2026-12-07 — the suites of the three files the Q2/Q7 fixes changed; run sequentially so LightGBM
does not contend for cores):

| command | result |
|---|---|
| `~/venvs/torch/bin/python -m pytest tests/test_s115_study_reuse.py` | 16 passed (642 s) |
| `~/venvs/torch/bin/python -m pytest tests/test_r22_lightgbm_final_fit_settings.py` | 6 passed (659 s) |
| `~/venvs/torch/bin/python docs/drafts/r22_v1/Q2_PROBE_STUDY_REUSE_20261207.py` | Q2B-PROBE ok: true — no halt (exit 0), fresh study created and completed, crashed study's db byte-identical |

The reuse suite now runs 10 base scenarios (4 CLI + 6 repro kinds, `dist_fail` and `twice` added) and 8
strict mutants (RM7/RM8 added, both killed: RM7 restores the COMPLETE-only loop and re-reproduces the
Q2(b) Optuna ValueError halt on the FAIL-trial study; RM8 restores one-second fresh names and
re-reproduces the Q2(a) DuplicatedStudyError halt on the second refusal). The LightGBM suite adds the
`freq0` Q7 job (L7) and the ML4 mutant (branch deleted on top of the same fault; L7 killed).

s125a (2026-12-07 — the full package, unchanged for the untouched nine files; counts are s125a's):

| command | result |
|---|---|
| `~/venvs/torch/bin/python -m pytest tests/test_s115_step5_split_seed.py` | 6 passed (39 s) |
| `~/venvs/torch/bin/python -m pytest tests/test_r22_catboost_final_fit_settings.py` | 5 passed (36 s) |
| `~/venvs/torch/bin/python -m pytest tests/test_r22_nn_final_fit_settings.py` | 7 passed (26 s) |
| `python3 tests/test_selfplay_nn.py all --no-mutants` | 46/46 gates passed, 0 failed, 0 skipped (413 s) |
| `env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/diagnostics/e2e_walk_forward_selftest.py --sections G --g-workers 4` | 85 of 85 gates pass, exit 0 (574 s) |

G01 was not rerun in s127a: no field G01 compares changed in any path section G runs. Both G arms run the
same mpo, so `optuna_study_reuse` stays symmetric whatever path a G Step 5 run takes: the fresh-path
record (`{"reopened_study": null, "reused": null}`) is untouched by this round, and the renamed inner key
(`trials_checked`, reused path) and the new fresh-name format (refused path) take equal values in both
arms (equal trial counts on the same data; no G run refuses — no incompatible study is ever pre-created
for Step 5's Optuna path there). s125a's G01 control (109 json/jsonl files), G01 MUTANT kill and
set-aside exactness gate stand.

No hit rate is measured or claimed anywhere in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (eight)

Q1. **Is the FixedTrial replay faithful for every family, on the code?** The replay
   (`mpo:2145-2179,2081-2085`) must reproduce exactly the settings the best trial trained with, for the
   neural_net sampler (dependent `layer_i` ranges), lightgbm, catboost and xgboost, in both the inline and
   the NN subprocess routes. Gap to check: any sampled setting the replay or the final fit can silently
   drop or rename per family (the `--dropout` override is handled outside the replay at `mpo:3141-3151` —
   check it too). Out of scope: the xgboost final fit is not recorded (`mpo:2110-2111`; R-22 targets NN,
   CatBoost, LightGBM), the compare-archives path (X-E2E-GRADE), selfplay studies.

Q2. **Do the two R-22 R1 study-reuse fixes hold, on the code?** Both known halt paths are now fixed; check
   the fixes, and anything else you find. (a) Fresh-study names: the fresh name now carries microseconds
   and the pid, and a `DuplicatedStudyError` rolls a new name with an attempt suffix (`mpo:2211-2231`),
   so two refusals of the same study in the same second cannot collide; the one-second resolution with
   `load_if_exists=False` is gone. (b) Any-state replay check: `_s115_replay_problems` now iterates every
   stored trial (`mpo:2159-2160`), not just COMPLETE — the pre-fix code read COMPLETE only, so a marked
   study left by a crashed run (a FAIL/PRUNED trial carrying an old incompatible distribution, zero
   COMPLETE trials) was reused and the first new `suggest_*` raised `ValueError` from Optuna's own storage
   check, which runs against ALL stored trial params regardless of state; `study.optimize` has no `catch`
   (`mpo:2065`), so Step 5 halted. Both are proven and bound: probe
   `docs/drafts/r22_v1/Q2_PROBE_STUDY_REUSE_20261207.py`, sha256
   `ed77e461a22c60d80f02474a858ee30243b1db4dcbf7511931fa621a88a9912f` — through the real
   `_s115_open_study` + `study.optimize` path: no halt (exit 0), fresh study created and completed, the
   crashed study's db byte-identical; and `tests/test_s115_study_reuse.py` scenarios `dist_fail` (R8:
   refusal on a FAIL trial with an incompatible stored distribution) and `twice` (R9: two refusals in the
   same second -> two distinct fresh studies, both complete, old study byte-identical), with strict
   mutants RM7 (COMPLETE-only loop restored) and RM8 (one-second names restored), both killed. Gap to
   check: any remaining path that can reuse an incompatible study or halt — in particular whether skipping
   WAITING/RUNNING trials is right (they expose no params through `study.get_trials`, and Optuna's own
   check skips them the same way; docstring at `mpo:2145-2157`), and the fresh-name format. Out of scope:
   pre-existing uncaught exceptions in `study.optimize` that are unchanged from base, and the X-E2E-GRADE
   compare path.

Q3. **Does the `_r22` marker make old studies unreachable without losing anything the owner needs?** Old
   pre-package studies (names without the marker) stay on disk in `optuna_studies/`, untouched, but the
   trainer can never reopen them (`mpo:2020`). Gap to check: nothing the owner needs from those studies
   (their trials are scores from the pre-package trainers) is lost, and no tooling reads them by name.
   Out of scope: deleting or migrating old studies (none is planned), and the LL-15/LL-16 study-version
   tag row, which is a docs TODO owed at landing.

Q4. **Does the G01 set-aside hide anything beyond the named fields?** `g01_s115_setaside`
   (`e2e_walk_forward_selftest.py:825-868`) pops exactly `split_seed_passed_to_module`,
   `split_seed_reached_module`, `first_permutation`, the `--split-seed VALUE` argv pair,
   `first_permutation_sha256`, `step5_study_marker`, `step5_split.seed_source`. Gap to check: no other
   difference can pass G01 through this function — in particular the split's seed and
   `permutation_sha256` stay compared, `first_permutation` is only popped in shim-summary shapes, and the
   same question applies to the `land_defaults` and `selfplay_nn` set-asides (which pop whole keys).
   Out of scope: the exactness gate's own shape list (five shapes, `:1028-1046`).

Q5. **Does any change alter Step 5 results on an unchanged rerun, other than the intended settings?** The
   intended changes are: the final fit actually uses the tuned settings (items 1-3), the train/test split
   is now deterministic at seed 42 (item 4), and the first marked run starts a fresh study (item 6). Gap
   to check: nothing else changes a rerun's numbers — CV folds and the TPE sampler were already seeded
   (`mpo:2392` `random_state=42`, `:2192`), the shim seeds the same split the module now draws
   (`RandomState(N)` vs `np.random.seed(N)`), and the raw Optuna names riding along in
   `best_fit_config` are inert for the trainers. Out of scope: the rerun on run06r2c's data, which is the
   owner's next step after landing (B116, `docs/TODO_CONSOLIDATED.md:282`).

Q6. **Is the yardstick respected?** Confirm nothing in the 12 files tests, claims or gate-checks state
   recovery (finding "the true seed", survival of a generating candidate) and no hit rate is measured or
   claimed. Out of scope: the package's effect on hit rate, which is measured later by the item 7
   walk-forward gate on back draws.

Q7. **Does the binding test for the LightGBM `subsample_freq`-0 mismatch flag satisfy you?** The gap
   (s119a attack, HOLDS item 6, `~/.local/state/api-agents/worktrees/20261207-083428-s119a.result.json`)
   is closed: the branch at `mpo:3159-3162` flags a chosen subsample below 1 with `subsample_freq` not in
   effect, and `tests/test_r22_lightgbm_final_fit_settings.py` now binds it. The new `freq0` job runs the
   trainer with a `subsample_freq: 0` fault mutation (flag branch intact); its pinned-s06 run (chosen
   subsample 0.6, which then has no effect) must flag `subsample_freq` in `mismatched_keys` — check
   `L7_s06_subsample_freq_0_mismatch_flagged`. The strict mutant
   `ML4_subsample_freq_flag_branch_deleted` deletes the branch on top of the same fault and kills that
   check. The mutant is compound by necessity — with `subsample_freq` 1 nothing is ever flagged, so the
   deletion is only observable against a `subsample_freq`-0 run; the differential is the `freq0` job
   (same fault, branch intact, L7 green). Check the fault/mutant mechanics and that L7 is vacuous where it
   should be. Out of scope: the other three LightGBM mutants (ML1-ML3, unchanged).

Q8. **Do any readers of the new sidecar keys break or misread?** The package adds `step5_split`,
   `optuna_study_reuse`, `step5_study_marker` to `best_model.meta.json` and `split_seed_passed_to_module`,
   `split_seed_reached_module`, `first_permutation` to `shim_summary.json`. Gap to check: no consumer
   (WATCHER, Chapter 13/14, the walk-forward grader, `scripts/diagnostics/why_report_runner.py:184`, Step
   6, the selftest's own study checks) chokes on or silently misreads the new keys. Out of scope: adding
   new consumers of these keys.
