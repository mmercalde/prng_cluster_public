## Prior record

after B160, no route writes downstream_score until B161; get_best_step1_params ranks by trial_score

```sh
set -o pipefail
rg --files docs |
  rg '/(PROJECT_FILE_CATALOG\.md|TB_RULING[^/]*|PROPOSAL_[^/]*|CHAPTER_[^/]*|[^/]*_AUDIT\.md|TODO_CONSOLIDATED\.md|BACKLOG\.md|LEADS\.md|exchange/.+)$' |
  sort -u |
  xargs -d '\n' rg -n -i 'B160|B161|S140b|S142-C|downstream_score|get_best_step1_params|run_id_verified|step1_run_identity' |
  tee /tmp/b160-r4-prior.txt
```

The search in this clone exited 0 with 26 matches. The host, SER8 archives, private repository, and project files outside the clone were outside the search. The round 3 manifest verified both inputs with `sha256sum -c docs/drafts/b160_20261215/SHA256SUMS_cx_b160_r3`, exit 0, 2 files OK.

| Label | Subject and record |
| --- | --- |
| ALREADY RECORDED | The round 3 owner ruling above, all-NULL test, and legacy skip log are in `docs/drafts/b160_20261215/READY_cx_b160_r3.md:3–7,21–24`. |
| ALREADY RECORDED | The prior score and write-back are recorded in `docs/CHAPTER_13_AUDIT.md:175` (Note N1), `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:612`, `docs/PROJECT_FILE_CATALOG.md:937`, and `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md:63,294`. The sealed skip is recorded under F5 in `docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md:43–49,158–165` and `docs/exchange/to_beta/X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md:125`. |
| ALREADY RECORDED | The automatic warm-start ruling is in `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md:44`. The previous canonical ID is recorded in `docs/exchange/to_beta/X-STEP1-SEARCH-CODE_R3_ALPHA_REPLY.md:21` and the history context in `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1508`. The existing G-DEFAULT-OW parity scope is in `docs/exchange/from_beta/X-RANDOM-SCREEN_R1_BETA_REVIEW.md:70`. |
| ALREADY RECORDED | BREAK-1, BREAK-2, BREAK-3, repeat-insert preservation, checkpoint ID hand-off, and study binding are reported in `docs/drafts/b160_20261215/attack_inputs/ATTACK_s386a.md:77–129`. |
| NEW | Round 4 implements the owner’s three break fixes and runs targeted red/green proofs for those changes and the three existing guards, mapped below. |

Attack input SHA-256 from `sha256sum`, exit 0, 2 files hashed. The supplied test hash matches the attack report at line 235.

```text
cd78115b4d92978871ba2765a1ab1deca493156e30f859d560caac2b49656609  docs/drafts/b160_20261215/attack_inputs/ATTACK_s386a.md
dae671768ae5b7e69cba9a2dd19a1c1b03341f85266bf1c467f36e43dd244350  tests/attack_s386a/test_attack_s386a_b160.py
```

## Code and test map

| Item | Code | Test |
| --- | --- | --- |
| BREAK-1 | `chapter_13_orchestrator.py:366–385` reconstructs the former target inside a non-fatal `Exception` handler, matching the exception boundary at `b1dee15:chapter_13_orchestrator.py:367–392`. The warning carries the legacy skip reason, former ID when available, hash of the bytes read, and named `config_error` such as `RecursionError` or `IsADirectoryError`. | `tests/attack_s386a/test_attack_s386a_b160.py:43` checks cycle continuation. `tests/test_b160_step1_run_identity.py:238–289` checks the structured skip, named failure, hash and former ID across seven config cases. |
| BREAK-2 | `database_system.py:151–175` creates new databases with the column and checks the installed schema before taking any write lock. Only an old schema needing an ALTER enters a write transaction and rechecks after locking. The trial insert and tied score writer take their own write transactions at `database_system.py:509,539`. | `tests/attack_s386a/test_attack_s386a_b160.py:55` tests the constructor and read under another writer. `tests/test_b160_step1_run_identity.py:212` requires the committed row inside one second while the held write has a different, uncommitted score. `tests/test_b160_step1_run_identity.py:292` checks migration and existing scores. |
| BREAK-3 | `tests/test_step1_random_screen.py:1021–1075` compares the pinned pristine captures and the live captures on the plain and screen arms. The B160 exemption names only `trial_history_context.run_id` and checks the pristine fixture ID and the live ID's 32-hex format. The existing boundary and tag exemptions remain at lines 1054–1060. The gate compares the remaining sorted JSON byte for byte at line 1071. | `tests/attack_s386a/test_attack_s386a_b160.py:119` runs the isolated gate. The gate proof below covers pre-exemption red, post-exemption green, old ID rejection and a change outside the exemption. |
| Checkpoint ID hand-off | `window_optimizer_integration_final.py:3695–3699,3915–3953` adopts the recovered ID and passes it into trial history. | `tests/test_b160_step1_run_identity.py:124` writes a real checkpoint pair and captures the context at the optimizer call before any trial. |
| Study binding | `window_optimizer_bayesian.py:933–937,962–972,1195–1204` binds fresh run IDs and checks the selected study before a checkpoint resume. | `tests/test_b160_step1_run_identity.py:152` runs the production selection code with a stubbed Optuna storage API. The unbound ID is refused before reopening the study and the bound ID reaches the reopening call. `tests/attack_s386a/test_attack_s386a_b160.py:97` checks deterministic legacy checkpoint IDs. |
| Repeat insert preserves the score | `database_system.py:502–527` inserts once per run and trial number. | `tests/attack_s386a/test_attack_s386a_b160.py:84` sets a downstream score, repeats the insert with a changed trial score, and checks both stored scores. |
| Cumulative identity and ranking | `utils/step1_run_identity.py:11`, `window_optimizer_integration_final.py:57–83,3052` and `database_system.py:151–152,544,558–571` cover new per-run IDs, partition backfill, isolated score updates and ranking. The write-back pause is at `chapter_13_orchestrator.py:359–385`. Previously scored rows use their stored scores through the existing COALESCE. | `tests/test_b160_step1_run_identity.py:78,199,225,292` covers four distinct overlapping-number rows, tied score isolation, all-NULL trial-score ordering and legacy score retention. |

`PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python3 /tmp/b160-r4/migration_probe.py` exited 0. The probe initialized a database with the unmodified `b1dee15` database module, then raced 12 simultaneous opens and ranked reads. All 12 completed. It verified one additive column and one preserved scored row.

The supplied attack tests are byte-identical to the input. The introductory claim that BREAK-1 passes at `b1dee15` applies to its outcome assertion. The new B160 skip text at `tests/attack_s386a/test_attack_s386a_b160.py:52` is absent in the pristine handler at `b1dee15:chapter_13_orchestrator.py:391–392`, as the attack's reproduction records at `ATTACK_s386a.md:228–229`. The strict NIT-2 xfail at `tests/attack_s386a/test_attack_s386a_b160.py:106` remains an expected failure.

## Acceptance, gate and mutants

```sh
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
python3 -m pytest -p no:cacheprovider -q tests/test_b160_step1_run_identity.py tests/attack_s386a
python3 -m pytest -p no:cacheprovider -q tests/test_b160_step1_run_identity.py tests/attack_s386a \
  -k 'not test_break3_default_ow_identity_gate'
PYTHONPATH=/tmp/b160-r4/stubs python3 -m pytest -p no:cacheprovider -q \
  tests/test_b160_step1_run_identity.py tests/attack_s386a
```

The native combined run exited 1 with 19 passed, 1 expected failure and 1 failure at the attack's G-DEFAULT-OW wrapper. Its child stopped at the unavailable CuPy import. The native selection excluding that wrapper exited 0 with 19 passed, 1 expected failure and 1 deselected. The combined run with temporary import stubs exited 0 with 20 passed and 1 expected failure. Logs are `/tmp/b160-r4/{final-native,native-available,final-shim}.log`.

The isolated gate command was `PYTHONPATH=/tmp/b160-r4/stubs PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= S90D_SCRATCH=<separate-scratch-dir> python3 tests/test_step1_random_screen.py --only G-DEFAULT-OW`. The temporary `sitecustomize.py` disables importing `sieve_filter`. The temporary Optuna package supplies a `TPESampler` class and no-op logging for construction. The existing gate captures the real optimizer call with its own search and save stubs at `tests/test_step1_random_screen.py:866–921`. The same temporary import stubs served all three gate runs.

| Gate run | Exit and result |
| --- | --- |
| Pristine `b1dee15` with original gate | Exit 0, 1 pass (`/tmp/b160-r4/gate-base.log`). |
| B160 production code with original gate | Exit 1, 1 failure at `DEFOW-identical`. The plain capture differed on the captured `run_id` (`/tmp/b160-r4/gate-pre.log`). |
| Same B160 production code with only the named exemption and value checks in that gate | Exit 0, 1 pass. Both captured arms passed (`/tmp/b160-r4/gate-post.log`). |

`python3 /tmp/b160-r4/run_mutants.py` exited 0 with 12 of 12 red results followed by 12 of 12 restored green results. Each change ran in a separate scratch copy. The driver selects the indicated pytest node or standalone gate. Logs and exit codes are `/tmp/b160-r4/mutant-<name>-{red,green}.{log,exit}`.

| Mutant | Selected check | Red → restored |
| --- | --- | --- |
| `narrow-config-except` | Restores the round 3 exception tuple. Both deep-config cases fail on cycle outcome. | Exit 1, 2 failures → exit 0, 2 passes |
| `fatal-unreadable-config` | Rethrows `OSError`. The unreadable-config case fails on cycle outcome. | Exit 1, 1 failure → exit 0, 1 pass |
| `reader-lock` | Takes the write lock on every open. Both reader tests encounter the held writer lock. | Exit 1, 2 failures → exit 0, 2 passes |
| `old-gate-id` | Restores the seed-derived ID. G-DEFAULT-OW rejects the live ID format. | Exit 1, 1 failure → exit 0, 1 pass |
| `gate-non-exempt-field` | Changes `n_initial` from 3 to 4. G-DEFAULT-OW rejects the remaining capture difference. | Exit 1, 1 failure → exit 0, 1 pass |
| `no-resume-id` | Drops recovered-ID adoption. The optimizer hand-off test sees a fresh ID. | Exit 1, 1 failure → exit 0, 1 pass |
| `no-study-binding` | Disables the binding guard. The unbound resume reaches the study reopening call. | Exit 1, 1 failure → exit 0, 1 pass |
| `repeat-overwrite` | Uses `INSERT OR REPLACE` and removes `ON CONFLICT DO NOTHING`. The repeat-insert test detects both scores being clobbered. | Exit 1, 1 failure → exit 0, 1 pass |
| `drop-null` | Filters out NULL scores. The all-NULL ranking test loses all three rows. | Exit 1, 1 failure → exit 0, 1 pass |
| `downstream-only` | Removes trial score from the sort. The all-NULL test catches the order. | Exit 1, 1 failure → exit 0, 1 pass |
| `generic-reason` | Replaces the prescribed legacy skip text. The nonzero seed case rejects it. | Exit 1, 1 failure → exit 0, 1 pass |
| `zero-seed` | Inserts zero into the reconstructed ID. The nonzero seed case rejects it. | Exit 1, 1 failure → exit 0, 1 pass |

## Existing suites and Kamrui handoff

`python3 /tmp/b160-r4/run_suites.py` completed with exit 0. It ran each of the 14 named suites in isolated before and after directories with read-only access to the clone's Git objects. Each command was `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= python3 tests/test_<suite>.py`. Both lanes set `G_BASE_ROOT=/tmp/b160-r4/ga2` to the archive of `2eb65de`. Child status and completed gate counts below matched across both lanes. Child output and exit files are `/tmp/b160-r4/{before,after}-<suite>.{log,exit}`.

| Suite | Pristine and round 4, per lane | Kamrui follow-up |
| --- | --- | --- |
| `c13_audit_result_g` | Exit 0, 10 passed | Completed here |
| `c13_lineage_ll13` | Exit 0, 5 passed | Completed here |
| `s172_d6_1_flush_durability` | Exit 0, 15/15 checks and 8 mutants killed | Completed here |
| `grading_link` | Exit 1, 46 passed, 16 failed. G17, G18 and G53 passed. | Optuna import failures |
| `chapter1_p0_corrections` | Exit 1, 1 pass and 2 fails before abort | Optuna and CuPy imports |
| `pwc_backup_step1` | Exit 1, driver printed 21/22 gates passed and 16/16 mutants killed, plus one held gate and one held mutant | Worker checks held by the suite at `tests/test_pwc_backup_step1.py:825–833` |
| `s172_d6_2_checkpoint_reconciliation` | Exit 1, 15 of 31 passed before abort | CuPy import before the integrated checks |
| `s172_miner_seed_start` | Exit 1, 0 passes and 10 fails before mutation results | CuPy imports and sandbox permission errors |
| `seed_domain_cursor_amendment` | Exit 1, 31 passed, 4 failed | Dispatch, cursor and config cases failed in both lanes. Logs include CuPy and the local worker hostname mismatch. |
| `step1_bayes_storage_path` | Exit 1, 2 passes, 1 fail before mutation results | Optuna import at P3 |
| `step1_credit_wal` | Exit 1, 0/12 gates, 5/5 mutants detected | CuPy-dependent import exits |
| `step1_random_screen` | Exit 1, 1 pass and 3 fails before abort | Full native suite needs Optuna and CuPy. The isolated G-DEFAULT-OW proof above used import stubs. |
| `step1_screen` | Exit 1, 2 passes and 2 fails before abort | Optuna and CuPy imports |
| `step1_search_record_stage1` | Exit 1, 2 PASS and 44 FAIL lines before final summary | Optuna, CuPy and the frozen dataset pointer |

The native attack wrapper in `tests/attack_s386a/test_attack_s386a_b160.py:119` also belongs in the Kamrui run. The local study binding proof isolates candidate selection from the installed Optuna and SQLite study backend.

## READY

The cumulative patch targets `b1dee158aa6b6729bf29e903028b273fc0d0cd87` (`git rev-parse HEAD`, exit 0). It carries the round 2 and 3 reports from the previous cumulative package, the round 4 report, and the listed code and test files. The supplied attack report stays alongside the inputs. The clone-only `AGENTS.md` stays outside the payload.

From the clone root, `sha256sum -c docs/drafts/b160_20261215/SHA256SUMS_cx_b160_r4` verifies the round 4 report and package. In a fresh archive of `b1dee15`, `git apply --check` and `git apply` both exited 0 for the package. All 11 applied files matched the build clone's bytes. The hashes below cover all payload files other than this report, whose hash is in the manifest.

```text
01c6d02f183d0098927169d4323e13c6467c4cd0eba423105cfa7f6280b26d9e  chapter_13_orchestrator.py
72df9bd9eb830f4886cb6f80ac48024b43b099c285f4e0c7cef063e1b5098efb  database_system.py
c03a49e1e976650a494c4d330e430415597731e3c32c5c336ca4cda1aceb89b6  window_optimizer_bayesian.py
2d96bbd658fd99e01373a61f0b4a0579bfaeb809b3eda1cdd453f88f29dee192  window_optimizer_integration_final.py
6baa9bdbff342ab02f43b0538b5baa064d7c3c7fdbab7580de7c35b128bb4f89  utils/step1_run_identity.py
92163f73702e003e14999161c95cc8154c84e77e9208bf1bf59ca289c70be45e  tests/test_b160_step1_run_identity.py
4d99f3c75feb47eff2def1714b16d6d31af62b07bcab38fefeea77dc1c057d56  tests/test_step1_random_screen.py
dae671768ae5b7e69cba9a2dd19a1c1b03341f85266bf1c467f36e43dd244350  tests/attack_s386a/test_attack_s386a_b160.py
7e7898463087cecfd7a92b258b0b0234d6bd6e0f6f17c021b4e0a67006c40c5d  docs/drafts/b160_20261215/READY_cx_b160_r2.md
f1d0fcdd03951047a280c57fb37b633272f3250648a80227f38748f3599363ca  docs/drafts/b160_20261215/READY_cx_b160_r3.md
```
