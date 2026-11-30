# READY — grading link fix 3 (s11h, 2026-11-28/29): unbound `_get_survivor_skip(None, ...)`

Team Alpha task agent. Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-225558-s11h_gradefix3`,
base main `435a46b`. Nothing committed, pushed or launched. No GPU (`CUDA_VISIBLE_DEVICES=""`), no
rigs, no ssh, no relay. Synthetic draws only.

## Prior record

**1. Searches run** (worktree at 435a46b plus the landing set; pattern
`_get_survivor_skip|unbound|self=None|survivor_source|grading link|GRADING_FIX`, then narrowed to
`_get_survivor_skip\(None|self=None|self is None|unbound call|step1_screen.py:299|e2e_step5_ranker.py:181`):

```
/bin/grep -rlE "$P" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* \
  docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md \
  docs/LEADS.md docs/exchange/ docs/drafts/grading_v1/
/bin/grep -rnE '<narrow pattern>' docs/ --include='*.md' --include='*.txt'
/bin/grep -rnE 'step1_screen|e2e_step5_ranker|test_step1_screen' docs/drafts/grading_v1/
```

**2. Documents found** that touch the subject:
- `docs/CHAPTER_7_AUDIT.md:271`, `docs/CHAPTER_7_PREDICTION_GENERATOR.md:1254` list
  `_get_survivor_skip` as a method. Neither decides unbound calls.
- `docs/drafts/grading_v1/READY_GRADING_SYNC_20261128.md:44,62-63`,
  `READY_GRADING_FIX1_20261128.md:279`, `READY_GRADING_FIX2_20261128.md:210`: earlier rounds ran
  `tests/test_step1_screen.py --only G-POOL-IDENTITY` only. That gate's stub carries a `config`
  (`tests/test_step1_screen.py:465-469`), so it could not see the break. The full suite is the
  lead's fresh-copy proof (`~/tfm_worktrees/_proof/gr1_A_logs/A_step1_screen.log`, sha256
  `15d891d3…91e6dd`; `gr1_B_logs/B_step1_screen.log`, sha256 `4946b2bd…7f81`).
- Owner ruling `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt` (main tree): W2 is built
  in this item. Not changed here.
- The other hits (catalog, proposals, chapters 10/11/13/14/6, BACKLOG, LEADS, exchange) are
  matches on "unbound" or "survivor_source" in other subjects. I read the matched lines. None
  decides this.

**3. Labels**
| Item | Label |
|---|---|
| The `self=None` break at `prediction_generator.py:613` (landing set) | ALREADY RECORDED (fresh-copy proof, class 2; logs above) |
| Guard in `_get_survivor_skip` (default intersection when no config) | NEW |
| Second broken caller `scripts/diagnostics/e2e_step5_ranker.py:181` | NEW (found by the caller search below) |
| Gate G46 + mutant M55 in `tests/test_grading_link.py` | NEW |
| No change to `utils/step1_screen.py` | as instructed |

**4. Not searched:** the host, ser8 archives, the private repository, project files not in the
repository.

## The break, before and after

The landing set's `prediction_generator.py:613` read `getattr(self.config, 'survivor_source', ...)`.
With `self=None` this raises `AttributeError` before any skip is read.

Fix (`prediction_generator.py:617-618`):
```python
        _cfg = getattr(self, 'config', None)
        if getattr(_cfg, 'survivor_source', 'intersection') == 'scored':
```
A `self` of None, a stub with no `config`, or `config=None` takes the default intersection
rule, which is today's behaviour. A real config with `survivor_source='scored'` still takes the
Step 3 rule (G46 checks this, and G25/G26 still pass). This is the only code line changed.
The docstring gained 4 lines naming the two callers.

Evidence (`docs/drafts/grading_v1/fix3/fix3_before_after.txt`), `_get_survivor_skip(None, case, 9)`:
- BEFORE (landing set): `AttributeError: 'NoneType' object has no attribute 'config'` on all 5 cases
- AFTER: `[7, 4, 3, 9, 9]` (skip, metadata.skip, features.skip_hypothesis, fallback, fallback)

`tests/test_step1_screen.py` (full, no `--only`):
- BEFORE (proof, landing set): G-PLANTED, G-HYBRID, G-PLANTED-OPT, G-PHASEC, G-DISTINCT FAIL;
  `COMPLETION SENTINEL: FAIL` (`A_step1_screen.log:1,19,67,143,162,212`)
- AFTER: 16/16 gates PASS, 15/15 screen mutants DETECTED, `COMPLETION SENTINEL: PASS`, rc 0

## Callers searched

Commands (whole repo, `.py`; `/bin/grep` so nothing is skipped by .gitignore):
```
/bin/grep -rnE 'PredictionGenerator\.[_a-zA-Z]+\(' --include='*.py' .
/bin/grep -rnE 'PredictionGenerator\.__new__|__new__\(PredictionGenerator' --include='*.py' .
/bin/grep -rnE '_get_survivor_skip|_build_prediction_pool|\.generate_predictions\(' --include='*.py' .
/bin/grep -rnE 'PredictionConfig\.[_a-zA-Z]+\(|__new__\((pg\.)?PredictionConfig' --include='*.py' .
/bin/grep -rnE 'compute_pipeline_health\(|generate_diagnostics\(|Chapter13Orchestrator\.[_a-z]+\(|__new__\(.*Orchestrator' --include='*.py' .
/bin/grep -rnlE '_get_survivor_skip|_build_prediction_pool|_last_pool|survivor_source' --exclude-dir=.git --exclude-dir=backups .   (non-.py)
```
The functions the grading set changed are listed from `git diff 435a46b`:
`PredictionConfig` (field, `from_json`, `to_dict`), `PredictionGenerator._get_survivor_skip`,
`generate_predictions`, `_build_prediction_pool` (now sets `self._last_pool`), and `main`
(prediction_generator.py); `compute_pipeline_health`, `generate_diagnostics` (new keyword
arguments with defaults), and the new `load_sealed_grading` (chapter_13_diagnostics.py);
`Chapter13Orchestrator.__init__` and the `generate_diagnostics` call at
`chapter_13_orchestrator.py:316`.

| Call site | Form | Breaks? |
|---|---|---|
| `utils/step1_screen.py:299` | `_get_survivor_skip(None, ...)` | **yes before fix**, fixed by the guard |
| `scripts/diagnostics/e2e_step5_ranker.py:181` | `_get_survivor_skip(None, r, default_skip)` | **yes before fix** (same line), fixed by the same guard; run by `e2e_walk_forward_selftest.py` W8 (PASS) |
| `tests/test_step1_screen.py:469-471` | bound to a `SimpleNamespace` stub; its config has no `survivor_source` | no (getattr default); `_last_pool` set on the namespace |
| `tests/test_ll_feature_settings.py:307,315` | `_build_prediction_pool(stub, ...)`; stub has a real `PredictionConfig` | no (`_last_pool` set on the stub) |
| `tests/test_1b_step6_nn_refusal.py:351,353` | `_nn_refusal`, `_require_nn_normalisation` | not changed by the set |
| `tests/test_ll6_inference_bundle.py:519` | `_load_nn_scaler` | not changed by the set |
| `scripts/diagnostics/e2e_vote_harness.py:153-155,544-545` | `inspect.signature` drift check | no; signatures unchanged |
| `e2e_vote_harness.py:765,917,1237`, `e2e_miss_report.py:427,434`, tests building `PredictionGenerator(cfg, log)` | real instances | no |
| `tests/test_ll7_signed_attribution.py:376`, `tests/test_ll6_inference_bundle.py:619-746` | `object.__new__(Chapter13Orchestrator)` then `post_draw_root_cause_analysis` / `_load_best_model_if_available` | not changed by the set; the changed call already uses `getattr(self, "_diag_kwargs", {})` (`chapter_13_orchestrator.py:316`) |
| `test_task_8_4.py:109-162` | `Chapter13Orchestrator.load_predictions_from_disk` | not changed by the set |
| `generate_diagnostics()` callers (`chapter_13_orchestrator.py:316`, `chapter_13_diagnostics.py:1208`, `tests/test_grading_link.py`) | new keyword arguments all have defaults | no |
| non-.py hits: `step6_restoration/INSTALL_v2.sh:426,429` (echo text), `prediction_generator.py.old_20251225_210408`, a `.diff` draft | not code that runs | no |

Result: two broken callers, both through the one line, both fixed by the one guard.

## Gate and mutant

- **G46** `test_G46_unbound_survivor_skip` (`tests/test_grading_link.py:2037`). It runs
  `prediction_generator` in memory from CODE's source. It checks `_get_survivor_skip` for 6
  survivors with `self` as None, as a no-config stub, as `config=None`, and as a default config,
  against the baseline module (`BASELINE_REV` fcd2aeb, whose prediction_generator.py equals
  435a46b's: `git diff --stat fcd2aeb 435a46b` is empty) and against the written rule
  `[7, 4, 3, 9, 0, 9]`. It also drives the real caller, `ScreenPlan._skips`
  (`utils/step1_screen.py:295-299`), and checks that a config with `survivor_source='scored'`
  still takes `holdout_quality.get_survivor_skip`.
- **M55** (PGSRC, `tests/test_grading_link.py:402,406-410`) puts back the unguarded line. Result:
  **KILLED** on tag `[G46]` with hits > 0.

## Runs (sequential; logs `docs/drafts/grading_v1/fix3/LOG_GRADING_FIX3_RUNS_20261128.txt`)

| Suite | Result | rc |
|---|---|---|
| `tests/test_step1_screen.py` (full) | 16/16 gates, 15/15 mutants detected, sentinel PASS | 0 |
| `tests/test_grading_link.py` | 46/46 (G01-G46) | 0 |
| `tests/test_grading_link.py --mutants` | 55/55 KILLED (M01-M55) | 0 |
| `tests/test_grading_code_gates.py --out …` | ALL PASS, ALL MUTANTS KILLED | 0 |
| `tests/test_1b_step6_nn_refusal.py --out …` | 8/8 gates, 9/9 mutants | 0 |
| `tests/test_selfplay_nn.py all --only G-STEP6-SAME,G-TST-DEFAULT` | 2/2 gates; mutants 6 killed, 0 not killed, 4 skipped (their gates are outside `--only`) | 0 |
| `tests/test_ll_feature_settings.py --out data/…` | 51/51, 15/15 mutants | 0 |
| `tests/test_ll6_inference_bundle.py --out data/…` | 14/14, 13/13 mutants | 0 |
| `tests/test_ll7_signed_attribution.py --out data/…` | 16/16, 10/10 mutants | 0 |
| `tests/test_ll8_attribution_cycle.py --out data/…` | 30/30, 23/23 mutants | 0 |
| `tests/test_e2e_vote_harness.py` (default and `--out-root`) | 15/15, 17/17 mutants (both runs) | 0 |
| `tests/test_e2e_vote_ordering.py` (default and `--out-root`) | 6/6, 3/3 mutants (both runs) | 0 |
| `tests/test_registry_ll_register.py` | 9/9 | 0 |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` (runs the ranker, caller 2) | 108/108 gates, 3262 s | 0 |
| `test_prediction_generator.py` (repo root) | 19 passed, 12 failed | 1 |

Notes:
- **Root `test_prediction_generator.py`, rc 1.** My name grep picked it up, but it does not import
  prediction_generator.py. It tests `SurvivorScorer` methods (`build_prediction_pool` and others)
  and the feature count of `prediction_generator_config.json`. That test file,
  `survivor_scorer.py` and the config are all unchanged from 435a46b
  (`git diff --quiet 435a46b -- …`), so this change cannot cause the failures. I did not run it
  at 435a46b, so "rc 1 at 435a46b too" is UNVERIFIED.
- Chain 1 started 6 suites with the wrong argument form: rc 2 for missing `--out`, rc 64 for the
  missing `all` subcommand, and rc 1 for the LL suites, which refuse an `--out` outside
  `<worktree>/data/`. Chains 2 and 3 reran them with the fix-2 forms
  (`docs/drafts/grading_v1/fix2/chain.sh.txt`). All of this is in the log. Only the reruns count.
- The live `optuna_studies/` listing in the main tree was the same before and after (diff rc 0).
- `data/` was moved out to `/mnt/scratch/tfm_fix3_tmp/data_moved_out_s11h`. It held .py tree
  copies made by the suites. No .py is left under `data/`. The `__pycache__` dirs my runs created
  were removed. TMPDIR for every run was `/mnt/scratch/tfm_fix3_tmp/tmp`.

## Landing file list (full set; sha256 from the worktree)

| File | Status vs main | sha256 | Origin |
|---|---|---|---|
| `chapter_13_diagnostics.py` | modified | `3edbfcd5e6c912ac43532cd3aba0efb59aad5d0f8fdd38498fcd42198ec79fb7` | copied unchanged |
| `chapter_13_orchestrator.py` | modified | `369af5830d1a7ff7e19e6bc1afaf486917d27c9190d87ac1877cd00d9a3ae3cd` | copied unchanged |
| `prediction_generator.py` | modified | `5e9cfa64fdccd1e35b397979bcd8b485251259f42d317938615004996a76b01f` | **changed here (s11h)** |
| `pool_contract.py` | new | `c9eb0bc3840b124aa812225a4c029283903e1cdf6e151447815c9c3606419174` | copied unchanged |
| `tests/test_grading_code_gates.py` | new | `24a4c74775166e43b8ecd3a2befe458a2a5154569ee19a5cd2cc891592dd70fd` | copied unchanged |
| `tests/test_grading_link.py` | new | `8a7143eeff29f37aa704968e9ec6298d3fc84dfa49e396500980c75801e2f1a0` | **changed here (s11h)** |
| `docs/drafts/grading_v1/LOG_GRADING_FIX1_RUNS_20261128.txt` | new | `30dfa0c46cb01e60e5f6c414eb1228e689530d19636ff0e4a7177659db19ae5b` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt` | new | `5be2db064210ed65da92df22a18741fa602dc8932151af8343ece2b787cbea12` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_CODE_GATES_20261128.txt` | new | `21f953ad07bc986cd8c5a3b99c883721a0132759dc4a272ab2e30c290df4d951` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_GATES_20261128.txt` | new | `99b2053d062dcb03bdfcbed3e435112740ab8f113a1d92bf4a4fab6c4e1d8aac` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_MUTANTS_20261128.txt` | new | `8cda56bdef8244c81deea516b50d354da6224d1536df80cc161a0961eaa6d421` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_SUITES_20261128.txt` | new | `4decf1259b453debbb73aaecc02be2fe9ccb88b65023f0fa101a555c2de20caa` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_TESTS_UNPATCHED_20261128.txt` | new | `1f58750fd68600589aee347b5ecb1c73142f12ab662c1cf2999952d6d69ef350` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md` | new | `5b5b1521e2b2bbf11001746805e0433d252c806b181d98e5dee7160ff29697b6` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX1_20261128.md` | new | `382eed761180265662f7c47ce2c4583f0736866293fb22ca58342c96d1fd2363` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX2_20261128.md` | new | `fd7d6f0fb046b0b68fc5543a87f1b4c6ad2f1fe664d7d950b794424d648000a7` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX3_20261128.md` | new | this file | new (s11h) |
| `docs/drafts/grading_v1/READY_GRADING_SYNC_20261128.md` | new | `a839e380c1692450cedf72e37ee42d4a1a65ded8f794cfca14e9c64466ef2d58` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_TESTS_20261128.md` | new | `4a5d1d6213281d48d7c3438d0ef509f77dd29ba674a34b56ce862346c69341a5` | copied unchanged |
| `docs/drafts/grading_v1/fix1_copyin_sha256.txt` | new | `9b14b2e4f51719b0a83ea202219c63b34de218ceb2d104d340a1ccc03eabaf26` | copied unchanged |
| `docs/drafts/grading_v1/fix1_repro_before_after.txt` | new | `4ff91137ac4190384bb521d694d987391308e0be700c3afa5bd78538c94e3933` | copied unchanged |
| `docs/drafts/grading_v1/fix2/LOG_GRADING_FIX2_RUNS_20261128.txt` | new | `06875d40e015c8d92af15059183f201f6927fa4db57e23141500e529fa317ca9` | copied unchanged |
| `docs/drafts/grading_v1/fix2/attack2_after_20261128.txt` | new | `567d613d132cd62677d0370058727c709c27bf00380d5d9d8fc369080a2d1fe7` | copied unchanged |
| `docs/drafts/grading_v1/fix2/attack2_before_20261128.txt` | new | `d18f9bd64b40f4cbb20eb9b105f1588a35c64d35248993d2f3828ed4c1933655` | copied unchanged |
| `docs/drafts/grading_v1/fix2/chain.sh.txt` | new | `fba2047e449f6da1369ae42996fcaa3c6253e4d407fff02c60b1be0be04b5ce1` | copied unchanged |
| `docs/drafts/grading_v1/fix2/fix2_copyin_sha256.txt` | new | `01e53fe4800160120ba2a262e01841ed97141ef9a95d00e25ac061f1e8bc26bf` | copied unchanged |
| `docs/drafts/grading_v1/fix2/new_gates_before_20261128.txt` | new | `8a2d11a21b53db7d7b322ca66fb950f5581484f5117ba209b27b408424e6679f` | copied unchanged |
| `docs/drafts/grading_v1/fix3/LOG_GRADING_FIX3_RUNS_20261128.txt` | new | `efcaf0296e50423763c6687d57857e4953858c88e0b93d2632c06f66a385d507` | new (s11h) |
| `docs/drafts/grading_v1/fix3/fix3_before_after.txt` | new | `a0433cf29828f2e0e7647152acc98687505ae877d40fbea284ba544f12e605db` | new (s11h) |
| `docs/drafts/grading_v1/fix3/chain1.sh.txt` | new | `e0b2add66e46592ea4d7d0e59f25373fc3d7a943b07a715f3cf52bdc3eba1768` | new (s11h) |
| `docs/drafts/grading_v1/fix3/chain2.sh.txt` | new | `dce62c866d0537a1cb87008392380104916a26fed7bbc8f9b8b1aa060169d49b` | new (s11h) |
| `docs/drafts/grading_v1/fix3/chain3.sh.txt` | new | `01a4bc1fe386cb96ab3d713286ed67cb7d515f4efcb5afd7cb205971a74d8030` | new (s11h) |

Copy-in check: all 25 hashed files of the fix-2 landing list matched byte for byte
(`sha256sum -c`, 0 mismatches). `FILES.txt` lists itself. It was copied in, then removed, and is
not part of the set. The lead's own `FILES.txt` needs the 5 new `fix3/` files and this report
added.

Not done here: an attack agent on this change. CLAUDE.md asks for one before any Beta round.
Owner landing: Michael commits and dual-pushes.
