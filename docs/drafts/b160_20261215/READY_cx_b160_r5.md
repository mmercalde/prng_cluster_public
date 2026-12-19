## Prior record

after B160, no route writes downstream_score until B161; get_best_step1_params ranks by trial_score

```sh
set -o pipefail
rg --files docs |
  rg '/(PROJECT_FILE_CATALOG\.md|TB_RULING[^/]*|PROPOSAL_[^/]*|CHAPTER_[^/]*|[^/]*_AUDIT\.md|TODO_CONSOLIDATED\.md|BACKLOG\.md|LEADS\.md|exchange/.+)$' |
  sort -u |
  xargs -d '\n' rg -n -i 'B160|B161|S140b|S142-C|downstream_score|get_best_step1_params|run_id_verified|step1_run_identity' > /tmp/b160-r5/prior.txt
```

The search exited 0 and returned 26 matches. The search scope was this clone. The host, SER8 archives, private repository and project files outside the clone were outside that scope. `sha256sum -c docs/drafts/b160_20261215/SHA256SUMS_cx_b160_r4` exited 0 with both files OK.

| Label | Record |
| --- | --- |
| ALREADY RECORDED | Round 4's code and test map, existing guards, cumulative patch and suite record are in `docs/drafts/b160_20261215/READY_cx_b160_r4.md`. The score write-back pause, all-NULL ranking and legacy skip were ruled in round 3 and recorded in `docs/drafts/b160_20261215/READY_cx_b160_r3.md`, Prior record and Code and test map. |
| ALREADY RECORDED | Prior S140b scoring and write-back are in `docs/CHAPTER_13_AUDIT.md:175`, `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:612`, `docs/PROJECT_FILE_CATALOG.md:937` and `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md:63,294`. Sealed grading skips S140b under F5 in `docs/exchange/to_beta/X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md:125`. Earlier Step 1 history and warm-start context is in `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1508`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md:44` and `docs/exchange/to_beta/X-STEP1-SEARCH-CODE_R3_ALPHA_REPLY.md:21`. |
| ALREADY RECORDED | `docs/drafts/b160_20261215/attack_inputs/REATTACK_s388a.md` §4 records BREAK-4 and both GAPs, and §2 records NIT-2. Section 3 records the attacker's native suite results. |
| CHANGES A RULING | The round 5 owner brief moves additive migration from the first constructor to the first Step 1 history writer, replacing the round 4 BREAK-2 behavior described in READY_r4's Code and test map. |
| NEW | The round 5 implementation and its deterministic writer interleave and transaction traces are mapped below. |

`sha256sum` exited 0 on the four attack input files. The s388a test hash matches §7 of the re-attack. The s386a test hash below is from before the requested marker removal.

```text
cd78115b4d92978871ba2765a1ab1deca493156e30f859d560caac2b49656609  docs/drafts/b160_20261215/attack_inputs/ATTACK_s386a.md
933932adad31e06ae270531a5672f23f91a65b668b8a6e5c11b996a2b99417fd  docs/drafts/b160_20261215/attack_inputs/REATTACK_s388a.md
dae671768ae5b7e69cba9a2dd19a1c1b03341f85266bf1c467f36e43dd244350  tests/attack_s386a/test_attack_s386a_b160.py
72edcecc321d652e2ccff34a44785e4cb4b4a07951c5b7353028e46f0dd07930  tests/attack_s388a/test_attack_s388a_b160.py
```

## Code and test map

| Owner item | Code | Test |
| --- | --- | --- |
| 1. BREAK-4 | `database_system.py:48–56,125–162` uses the existing initialization statements. For a complete b1dee15 database those statements find the existing WAL mode, tables and indexes. The additive ALTER runs only in the Step 1 history writer helper at `:488–501`. An old reader sees the exact run ID stored in each returned row, such as `step1_java_lcg_0`, through `:566–574`. The SELECT uses the old columns directly. | `tests/attack_s388a/test_attack_s388a_b160.py:41,61` covers the held writer and the read-only file. `tests/test_b160_step1_run_identity.py:233–250` asserts the committed score and stored ID under a held UPDATE within one second, and checks the column is still absent after an unlocked read. |
| 2. Migration re-check | `database_system.py:489–501` checks for the column, acquires the write lock, then re-checks before ALTER if the first check found it missing. ALTER and DML use the same connection transaction at `:509–510,540–541`. | `tests/test_b160_step1_run_identity.py:253–278` lets a second real writer migrate, insert and commit just before the first writer acquires its lock. Both IDs must persist, and the old row remains unverified. The write-back-first case at `:281–292` checks that even an old row with a B160-shaped ID stays unverified and keeps its score. |
| 3. Write-path BEGIN IMMEDIATE | `database_system.py:495` starts the immediate transaction. Both the insert at `:509–519` and score write-back at `:540–548` invoke it before DML. | `tests/test_b160_step1_run_identity.py:295–321` uses a real SQLite trace on an already-current schema for each API. It asserts the immediate transaction precedes DML and checks the committed result. |
| 4. NIT-2 | `database_system.py:535–538` logs the refused ID and returns zero. | `tests/attack_s386a/test_attack_s386a_b160.py:106` passes as a normal test. The sole change to that supplied test file is the requested deletion of its strict-xfail marker. |
| Prior contract | `chapter_13_orchestrator.py:359–385` skips the legacy database write-back and logs the former target ID when available. The source search `rg -n 'write_downstream_score\(' -g '*.py' -g '!tests/**' .` exited 0 with three hits, the API definition and two occurrences in the historical patch generator at `apply_s140b_trial_history.py:144,564`. `database_system.py:566–574` ranks by trial score when downstream scores are NULL and uses existing stored downstream scores when present. | `tests/test_b160_step1_run_identity.py:324,347,391` covers all-NULL ranking, the exact legacy skip text and former ID, and preservation of previously scored rows. The earlier round 4 guards are in READY_r4's Code and test map. |

The supplied s388a test file was already present and stays byte-identical. Its `test_gap_concurrent_first_opens_of_b1dee15_db_migrate_once` has an obsolete expectation under the round 5 ruling. The children at `tests/attack_s388a/test_attack_s388a_b160.py:123–131` only construct a reader and rank results, while line 156 requires them to have added a column. It fails there with zero matching columns. The writer interleave at `tests/test_b160_step1_run_identity.py:253` exercises the intended race.

## Acceptance and mutant runs

```sh
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
python3 -m pytest -p no:cacheprovider -q --tb=short tests/test_b160_step1_run_identity.py tests/attack_s386a tests/attack_s388a
python3 -m pytest -p no:cacheprovider -q --tb=short tests/test_b160_step1_run_identity.py tests/attack_s386a tests/attack_s388a \
  -k 'not test_break3_default_ow_identity_gate and not test_gap_concurrent_first_opens_of_b1dee15_db_migrate_once'
PYTHONPATH=/tmp/b160-r4/stubs python3 -m pytest -p no:cacheprovider -q --tb=short \
  tests/test_b160_step1_run_identity.py tests/attack_s386a tests/attack_s388a \
  -k 'not test_gap_concurrent_first_opens_of_b1dee15_db_migrate_once'
```

| Run | Exit and count |
| --- | --- |
| Native `tests/attack_s388a -k break4` on round 4 | Exit 1, 2 failed and 9 deselected. The held writer produced `database is locked`, and the read-only file produced `attempt to write a readonly database` (`/tmp/b160-r5/break4-r4.log`). |
| Final native, complete selection above | Exit 1, 35 passed and 2 failed. The obsolete s388a assertion failed. The s386a G-DEFAULT-OW subprocess stopped on the unavailable CuPy import (`/tmp/b160-r5/native.log`). |
| Final native, excluding those two cases | Exit 0, 35 passed and 2 deselected. |
| Final with the round 4 CPU import stubs, excluding the obsolete assertion | Exit 0, 36 passed and 1 deselected (`/tmp/b160-r5/stubbed-compatible.log`). This ran G-DEFAULT-OW using the temporary Optuna construction stub and disabled sieve import described in READY_r4. A native run of that wrapper remains pending here. |

`python3 /tmp/b160-r5/run_mutants.py` exited 0. The driver loaded each variant of `database_system.py` in a separate pytest process and repeated the same selection against the restored source. All five mutants were detected and all five restored selections passed. The log pairs are `/tmp/b160-r5/mutant-<name>-{red,green}.{log,exit}`.

| Mutant | Change and observed result | Red → restored |
| --- | --- | --- |
| `reader-migrates` | Invokes the migration helper in the constructor whenever the column is missing. All three old-reader checks hit the held lock or a read-only write error. | Exit 1, 3 failures → exit 0, 3 passes |
| `no-recheck` | Reduces the ALTER guard to `if needs_migration:`. The delayed writer attempts a duplicate ALTER and its row is missing. | Exit 1, 1 failure → exit 0, 1 pass |
| `no-insert-begin` | Deletes the insert call to the shared write helper. The insert trace sees SQLite's implicit deferred BEGIN. | Exit 1, 1 failure → exit 0, 1 pass |
| `no-writeback-begin` | Deletes the score writer call to the shared write helper. The update trace sees SQLite's implicit deferred BEGIN. | Exit 1, 1 failure → exit 0, 1 pass |
| `unnamed-refusal` | Removes the refused ID from the warning. The former strict-xfail now fails on the missing ID. | Exit 1, 1 failure → exit 0, 1 pass |

## Named suites and local limits

`python3 /tmp/b160-r5/run_suites.py` exited 0 after executing all 14 named suites in each of two isolated lanes. The baseline used the round 4 archive of `b1dee15`. The second lane applied the six source and test overlays needed by these standalone suites. Each child ran `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= python3 tests/test_<suite>.py`, with an empty `optuna_studies/` and the round 4 `G_BASE_ROOT` archive of `2eb65de`. Per-child logs and status are `/tmp/b160-r5/{before,after}-<suite>.{log,exit}`. Exit codes and the counts below matched between lanes.

| Suite | Result per lane | Local limit |
| --- | --- | --- |
| `c13_audit_result_g` | Exit 0, 10 passed | |
| `c13_lineage_ll13` | Exit 0, 5 passed | |
| `s172_d6_1_flush_durability` | Exit 0, 15/15 checks and 8 mutants killed | |
| `grading_link` | Exit 1, 46 passed, 16 failed | Optuna imports |
| `chapter1_p0_corrections` | Exit 1, 1 pass and 2 fails before abort | Optuna and CuPy |
| `pwc_backup_step1` | Exit 1, 21/22 gates passed and 16/16 mutants killed | The suite held `G-S3-WORKER` and `M-S3b`. |
| `s172_d6_2_checkpoint_reconciliation` | Exit 1, 15 of 31 checks passed before abort | CuPy import before integrated checks |
| `s172_miner_seed_start` | Exit 1, 0 passed and 10 failed before mutant results | CuPy and sandbox permission errors |
| `seed_domain_cursor_amendment` | Exit 1, 31 passed and 4 failed | Dispatch, cursor and config cases failed in both lanes, with CuPy, local worker hostname and finalizer alias messages. |
| `step1_bayes_storage_path` | Exit 1, 2 passed and 1 failed before mutant results | Optuna at P3 |
| `step1_credit_wal` | Exit 1, 0/12 gates, 5/5 mutants detected | CuPy-dependent imports |
| `step1_random_screen` | Exit 1, 1 passed and 3 failed before abort | Optuna and CuPy |
| `step1_screen` | Exit 1, 2 passed and 2 failed before abort | Optuna and CuPy |
| `step1_search_record_stage1` | Exit 1, 2 PASS and 44 FAIL lines before final summary | Optuna, CuPy and the frozen dataset pointer |

## READY

The cumulative package targets `b1dee158aa6b6729bf29e903028b273fc0d0cd87` (`git rev-parse HEAD`, exit 0). It carries the prior round 2–4 READY reports, this report, and the cumulative B160 source and tests. The supplied attack reports and clone-only contract stay in the build clone. The package and report are hashed in `docs/drafts/b160_20261215/SHA256SUMS_cx_b160_r5`. Verify the two deliverables from the clone root with `sha256sum -c docs/drafts/b160_20261215/SHA256SUMS_cx_b160_r5`.

In a fresh archive of `b1dee15`, `git apply --check` and `git apply` both exited 0. The 13 applied payload files matched their build copies with `cmp`. The SHA-256 values below cover the 12 other payload files. This report's SHA-256 is in the manifest.

```text
01c6d02f183d0098927169d4323e13c6467c4cd0eba423105cfa7f6280b26d9e  chapter_13_orchestrator.py
ffc6384930cc4db2abb2ab4973a229c3ecc65bed4ade096f50dca5832ce391e5  database_system.py
4d99f3c75feb47eff2def1714b16d6d31af62b07bcab38fefeea77dc1c057d56  tests/test_step1_random_screen.py
c03a49e1e976650a494c4d330e430415597731e3c32c5c336ca4cda1aceb89b6  window_optimizer_bayesian.py
2d96bbd658fd99e01373a61f0b4a0579bfaeb809b3eda1cdd453f88f29dee192  window_optimizer_integration_final.py
6baa9bdbff342ab02f43b0538b5baa064d7c3c7fdbab7580de7c35b128bb4f89  utils/step1_run_identity.py
cc348f0ec3f99694b84ccc57459963844febcbf8df747687f65e444a43d0c348  tests/test_b160_step1_run_identity.py
2bb2be7b3ea9e7a0827c47f57794ada2e10e0c39430db3f88355b6b077416b91  tests/attack_s386a/test_attack_s386a_b160.py
72edcecc321d652e2ccff34a44785e4cb4b4a07951c5b7353028e46f0dd07930  tests/attack_s388a/test_attack_s388a_b160.py
7e7898463087cecfd7a92b258b0b0234d6bd6e0f6f17c021b4e0a67006c40c5d  docs/drafts/b160_20261215/READY_cx_b160_r2.md
f1d0fcdd03951047a280c57fb37b633272f3250648a80227f38748f3599363ca  docs/drafts/b160_20261215/READY_cx_b160_r3.md
6ea774cd634d2218ff2528a73eecd854b7fef8afea7f27b64c2e7537b78c7759  docs/drafts/b160_20261215/READY_cx_b160_r4.md
```
