## Prior record

after B160, no route writes downstream_score until B161; get_best_step1_params ranks by trial_score

- **CHANGES A RULING.** The owner’s 2026-12-15 13:45 addition makes the production write-back pause and its effect on new trial ranking explicit. Round 2 recorded the legacy skip and deferred sealed write-back under “Implementation” in `docs/drafts/b160_20261215/READY_cx_b160_r2.md`. The lead carries the sentence above into the B160 row.
- **ALREADY RECORDED.** Legacy is the default and the sealed route already skips S140b (`chapter_13_orchestrator.py:135,359–364`). Chapter 13’s audit describes the legacy score in Note N1 (`docs/CHAPTER_13_AUDIT.md:175`). The grading-link Fix 4 record documents the sealed skip (`docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md:49,164,274`). The round 1 SQLite probe records same-ID overwrite under “Verification and hash policy” in `docs/drafts/b160_20261215/READY_cx_b160.md`.
- **NEW.** The owner requested a regression case for all-NULL downstream scores and a legacy skip log containing the reason and the former target ID. At the base, the legacy target was `step1_<prng>_<seed_start>` (`b1dee15:chapter_13_orchestrator.py:369–376`). Round 2’s “config-to-`_0`” wording described the zero-seed fixture. The former general rule used the configured seed start.

The search exited 0 with 26 matching lines. It covered the catalog, rulings and ruling requests, proposals, chapters and audits, consolidated list, backlog, leads, and exchange. Search scope excluded the host, SER8 archives, private repository, and project files outside the clone.

```sh
set -o pipefail
rg --files docs |
  rg '/(PROJECT_FILE_CATALOG\.md|TB_RULING[^/]*|PROPOSAL_[^/]*|CHAPTER_[^/]*|[^/]*_AUDIT\.md|TODO_CONSOLIDATED\.md|BACKLOG\.md|LEADS\.md|exchange/.+)$' |
  sort -u |
  xargs -d '\n' rg -n -i 'B160|B161|S140b|S142-C|downstream_score|get_best_step1_params' > /tmp/b160-r3-logs/prior.txt
wc -l /tmp/b160-r3-logs/prior.txt
```

## Changes since round 2

1. The owner’s sentence for the B160 row appears above. Both Chapter 13 paths skip production write-back (`chapter_13_orchestrator.py:359–384`). The base update used `WHERE run_id=?` and replaced the downstream fields for every matching trial (`b1dee15:database_system.py:515–521`). The database still reads previously recorded scores when present through `COALESCE(downstream_score,trial_score)` (`database_system.py:550–563`).
2. The new SQLite test inserts three trials with scores 200, 300 and 100 and leaves all downstream scores NULL. It requires all three rows in descending trial score order (`tests/test_b160_step1_run_identity.py:134–144`). The production query is the one at `database_system.py:555–563`.
3. The legacy warning says `legacy grading: no run id` and logs `legacy_run_id=step1_<prng>_<seed_start>` as reconstructed from `optimal_window_config.json` (`chapter_13_orchestrator.py:366–384`). It uses `seed_range_start` as the fallback and the base defaults of `java_lcg` and zero. It logs the SHA-256 of the exact config bytes used, including readable malformed config. Missing or unusable config yields `legacy_run_id=unavailable`. The real-cycle test checks the warning and the untouched history database for five config cases, including a nonzero primary seed start with a conflicting fallback. It also checks the structured skip reason from round 2 (`tests/test_b160_step1_run_identity.py:147–193`).

## Acceptance and mutations

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python3 -m pytest -p no:cacheprovider -q tests/test_b160_step1_run_identity.py
```

The round 2 test file from its package ran against round 3 production code in a scratch tree. Exit 0, 5 passed (`/tmp/b160-r3-logs/round2-acceptance.log`). The round 3 file ran in the build clone. Exit 0, 10 passed (`/tmp/b160-r3-logs/acceptance.log`). Before the log change, the same command with `-k 'legacy_cycle or warm_start'` exited 1 with five failed log cases, one passing ranking case and four deselected (`/tmp/b160-r3-logs/pre-edit.log`).

Each mutant ran independently in a disposable copy. The command above selected just the indicated node by appending `::<node>` to the test path. The second run restored the source and repeated the same node. Logs and exit files are in `/tmp/b160-r3-logs/mutant-<name>-{red,green}.{log,exit}`.

| Mutant | Selected node and failed behavior | Mutated | Restored |
| --- | --- | --- | --- |
| `drop-null` | `test_warm_start_ranks_by_trial_score_when_all_downstream_scores_are_null` returned zero rows after filtering out NULL downstream scores. | exit 1, 1 failed | exit 0, 1 passed |
| `downstream-only` | The same ranking node returned 100, 300, 200 after dropping `trial_score` from the sort. | exit 1, 1 failed | exit 0, 1 passed |
| `generic-reason` | `test_legacy_cycle_skips_and_logs_missing_run[seed-start]` rejected the replacement phrase `write-back disabled`. | exit 1, 1 failed | exit 0, 1 passed |
| `zero-seed` | The same legacy node rejected the hardcoded target `step1_minstd_0` for seed start 100. | exit 1, 1 failed | exit 0, 1 passed |

## Existing suites

Ran all 14 suites from the round 2 record using `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= python3 tests/test_<suite>.py`. Each ran in its own scratch directory. The before lane used an archive of `b1dee15`. The after lane overlaid the round 3 production files. The C13 audit-result lanes both set `G_BASE_ROOT` to a fresh archive of pinned `2eb65de`. Counts and exit statuses matched across all 14 pairs. Logs and adjacent exit files are in `/tmp/b160-r3-logs/{before,after}-<suite>.{log,exit}`.

| Suite | Before | Round 3 | Observed result |
| --- | --- | --- | --- |
| `c13_audit_result_g` | exit 0, 10 pass | exit 0, 10 pass | Default parity passed. |
| `c13_lineage_ll13` | exit 0, 5 pass | exit 0, 5 pass | Default parity and lineage passed. |
| `grading_link` | exit 1, 46 pass, 16 fail | exit 1, 46 pass, 16 fail | Missing Optuna. Legacy G17, switch G18 and sealed S140b G53 passed in both lanes. |
| `chapter1_p0_corrections` | exit 1, 1 pass, 2 fail | exit 1, 1 pass, 2 fail | Missing Optuna and CuPy, with an exit before the final summary. |
| `pwc_backup_step1` | exit 1, 21 gates pass, 16 mutants killed | exit 1, 21 gates pass, 16 mutants killed | The suite held one worker gate and one worker mutant (`tests/test_pwc_backup_step1.py:825–833`). |
| `s172_d6_1_flush_durability` | exit 0, 15 pass, 8 mutants killed | exit 0, 15 pass, 8 mutants killed | All checks completed. |
| `s172_d6_2_checkpoint_reconciliation` | exit 1, 15 of 31 pass before abort | exit 1, 15 of 31 pass before abort | CuPy-dependent import prevented the integrated resume checks. |
| `s172_miner_seed_start` | exit 1, 0 pass, 10 fail | exit 1, 0 pass, 10 fail | CuPy-dependent exits and sandbox permission errors. |
| `seed_domain_cursor_amendment` | exit 1, 31 pass, 4 fail | exit 1, 31 pass, 4 fail | The same four dispatch, cursor and config matrix failures. |
| `step1_bayes_storage_path` | exit 1, 2 pass, 1 fail | exit 1, 2 pass, 1 fail | Missing Optuna stopped P3 and the later mutation driver. |
| `step1_credit_wal` | exit 1, 0 pass, 12 fail, 5 mutants detected | exit 1, 0 pass, 12 fail, 5 mutants detected | CuPy-dependent import exits. |
| `step1_random_screen` | exit 1, 1 pass, 3 fail | exit 1, 1 pass, 3 fail | Missing Optuna and a later CuPy-dependent exit. |
| `step1_screen` | exit 1, 2 pass, 2 fail | exit 1, 2 pass, 2 fail | Missing Optuna and a later CuPy-dependent exit. |
| `step1_search_record_stage1` | exit 1, 2 PASS and 44 FAIL lines | exit 1, 2 PASS and 44 FAIL lines | Missing Optuna, CuPy and the frozen dataset pointer. Driver stopped before its final summary. |

## READY

The cumulative patch is based on `b1dee158aa6b6729bf29e903028b273fc0d0cd87` (`git rev-parse HEAD`, exit 0, one commit). It carries the six payload files below, the round 2 report already carried in the previous patch, and this report. The previous round 2 report and patch both passed their existing manifest check (exit 0, two files OK). The round 3 report and patch hashes are in `SHA256SUMS_cx_b160_r3`.

```text
96aeabf4089a7efd89c5625215e22d157032075fbc3400575ff7112159303166  chapter_13_orchestrator.py
a338999bbd32d55fb38f3a966682aa287ac0f2f82a44158aff98f5db4c46dfa2  database_system.py
c03a49e1e976650a494c4d330e430415597731e3c32c5c336ca4cda1aceb89b6  window_optimizer_bayesian.py
2d96bbd658fd99e01373a61f0b4a0579bfaeb809b3eda1cdd453f88f29dee192  window_optimizer_integration_final.py
6baa9bdbff342ab02f43b0538b5baa064d7c3c7fdbab7580de7c35b128bb4f89  utils/step1_run_identity.py
0fa20186898289f1ff95d2025d89720b0ed6d3b4ffc09abe579a3c2cc0d02589  tests/test_b160_step1_run_identity.py
7e7898463087cecfd7a92b258b0b0234d6bd6e0f6f17c021b4e0a67006c40c5d  docs/drafts/b160_20261215/READY_cx_b160_r2.md
```
