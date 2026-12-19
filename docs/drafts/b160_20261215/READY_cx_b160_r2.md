## Prior record

The owner’s 2026-12-15 13:36 round 2 decision authorizes unique Step 1 history IDs and a named legacy write-back skip. It schedules positive production write-back for the sealed route in a later row, when the sealed record can identify the generation that fed it. The owner also deferred the ranking and credit decisions.

- **ALREADY RECORDED.** `docs/SESSION_CHANGELOG_20260314_S142.md:100` records S142-C’s seed-derived history key and parent-owned partition backfill. `docs/TODO_CONSOLIDATED.md:181` records the same-seed telemetry collision. The four-attempt reproduction in `docs/drafts/b160_20261215/READY_cx_b160.md` under “Verification and hash policy” stored three rows and overwrote the earlier score (probe exit 0).
- **ALREADY RECORDED.** `docs/CHAPTER_13_AUDIT.md:26,64,362` records the absent legacy pool producer and the old S140b formula. Commit `d1dfa3f` records the Step 6 and Chapter 13 sealed grading link (`git show -s --oneline d1dfa3f`, exit 0, one commit). Fix 4 records the sealed skip in `docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md:49,164,274`. The project facts describe the artifacts and Chapter 13 at `docs/TFM_PROJECT_FACTS_SKILL.md:204,404`.
- **ALREADY RECORDED.** `docs/TODO_CONSOLIDATED.md:353` and `docs/exchange/to_beta/X-B123-SETTINGS_R2_ALPHA_REPLY_step1_published_trial_settings.md:18,20,108` distinguish publication provenance from trial settings. `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:261` records that trial history remains telemetry. The report from round 1 traces the other readers and writers under “Read-only trace.”
- **NEW.** This patch implements the authorized identity and write-back isolation. The five acceptance cases and their mutations are recorded below.

The repository record search below exited 0 with 179 matching lines. It covered the catalog, rulings and ruling requests, proposals, chapters and audits, consolidated list, backlog, leads, and exchange. The host, SER8 archives, private repository, and project files outside the clone were outside the search scope.

```sh
set -o pipefail
rg --files docs |
  rg '/(PROJECT_FILE_CATALOG\.md|TB_RULING[^/]*|PROPOSAL_[^/]*|CHAPTER_[^/]*|[^/]*_AUDIT\.md|TODO_CONSOLIDATED\.md|BACKLOG\.md|LEADS\.md|exchange/.+)$' |
  sort -u |
  xargs -d '\n' rg -n -i 'B160|B123|S140b|S142-C|step1_trial_history|prediction_pool\.json'   > /tmp/b160-r2-logs/prior.txt
wc -l /tmp/b160-r2-logs/prior.txt
```

## Implementation

- **New run.** The shared Step 1 optimizer mints a UUID4-backed `step1_<hex>` ID before the Route A/B split (`window_optimizer_integration_final.py:3052`, `utils/step1_run_identity.py:11`). Route A passes the ID through the trial-history context to the Optuna callback (`window_optimizer_integration_final.py:3915,3953`, `window_optimizer_bayesian.py:454,464`). Route B tags each Optuna trial with the invocation and seed-range provenance. The parent backfills completed, attributed trials using that recorded origin, including trials a prior parent left pending for backfill in the same study. Partition survivor files are scoped by invocation (`window_optimizer_integration_final.py:57,3259,3515,3560,3629`).
- **Resume.** A fresh invocation puts its ID into the D6.2 checkpoint run ID. The optional `PRNG_CHECKPOINT_RUN_ID` environment value acts as a label prefix for newly launched runs. An explicit `--resume-checkpoint` restores the saved ID after the existing checkpoint recovery validates it. The serial Optuna path records that ID on the study before trials and checks the binding when selecting a study for a new-format checkpoint resume. `--resume-study` alone adds a new run within an existing study. Route B supports study reuse and retains the existing rejection of checkpoint resume (`window_optimizer_integration_final.py:1059,1095,2888,3693,3931`, `window_optimizer_bayesian.py:934,966,1195`). A pre-B160 checkpoint has no history ID. The serial path derives a stable ID for its resolved checkpoint path and selected study, so continuing that pair can retain identity without assigning old rows. Moving an old checkpoint to another root changes that derived ID (`utils/step1_run_identity.py:19,25`, `window_optimizer_bayesian.py:1199`).
- **Old database after migration.** The existing table, row IDs, trial fields, scores, timestamps, indexes and `UNIQUE(run_id, trial_number)` stay in place. Opening via `DistributedPRNGDatabase` adds `run_id_verified INTEGER NOT NULL DEFAULT 0` in a serialized, idempotent migration. The old rows read with marker 0 and are ineligible for downstream updates. Genuine new IDs are inserted with marker 1, and the targeted conflict action makes retries on the same run and trial number idempotent (`database_system.py:123,155,497`). Old Route B trials with no recorded origin in the Optuna study cannot be assigned a run by backfill. Migration preserves any existing history rows for them (`window_optimizer_integration_final.py:57–83`).
- **Write-back.** The DB update requires one valid run ID and matches that exact ID with marker 1. An invalid ID logs `unverified_step1_run_id`. A valid ID with zero eligible rows logs `unknown_step1_run_id`. The legacy Chapter 13 cycle records and logs `legacy_pool_missing_step1_run_id` and skips the DB entirely. The sealed skip and grading mode choices are at `chapter_13_orchestrator.py:355–364,1222–1229`. The tied acceptance case calls the production DB method with an explicit ID. Positive Chapter 13 production write-back is the owner’s later sealed row (`database_system.py:524–547`, `chapter_13_orchestrator.py:365–368`).
- **Ranking and readers.** Route B keeps the `COALESCE(downstream_score,trial_score) DESC, recorded_at DESC` query and its existing fields. Readers need no new column for ranking. Route A still builds warm-start trials from its explicit pin values. Publication uses the history identity, so the horizon can still join generation provenance to history using `run_id` (`database_system.py:550–563`, `window_optimizer_integration_final.py:3062,3915,4159`, `window_optimizer_bayesian.py:1205–1223`, `utils/search_horizon.py:383–401`).

## File hash policy

| Runtime file | Changed bytes and readers |
| --- | --- |
| D6.2 checkpoint members and `resume_provenance.json` | Checkpoint member identity carries the run ID, which contributes to the member digests. Recovery checks the member identity and content digest. The resume record and survivor summary carry the selector and recovered transaction provenance. `utils/checkpoint_d6_2.py:916,1024,1267,1295,1392`, `window_optimizer_integration_final.py:1138,1172,4280`. |
| Published generation `provenance.json` and the tip it names | The finalizer publishes the history ID and uses it in the generation ID. It records NPZ and sidecar hashes and verifies the lineage on subsequent reads. The horizon reads and hashes the sidecar and uses its ID for the trial join. Step 2 checks the canonical NPZ against the sidecar. `utils/run_finalizer.py:1146,1190,1330,1476,1501,1652,1675`, `utils/search_horizon.py:383–401`, `utils/step2_input_check.py:62–89`. |
| `prng_analysis.db`, Optuna studies, and the Step 1 search ledger | The DB gains the migration column and unique IDs in history. Coverage records carry the published ID and artifact digests. Optuna studies receive the study binding or per-trial origin. Chunk-open records carry the checkpoint selector. The horizon hashes trial DB and study inputs when present. `database_system.py:155,497`, `utils/seed_coverage_ledger.py:898`, `window_optimizer_bayesian.py:1195`, `window_optimizer_integration_final.py:3259,3701`, `utils/step1_search_ledger.py:880–916`, `utils/search_horizon.py:383–387,419,444`. |
| `bidirectional_survivors.json` and `chapter13_cycle_history.jsonl` | The survivor summary echoes the publication ID and hashes. The Step 1 metrics extractor reads the summary. The legacy cycle history includes the named skip, and Chapter 13 reads recent outcomes from the history. `window_optimizer_integration_final.py:4258–4282`, `agents/step_runner/metrics_extractor.py:173–205`, `chapter_13_orchestrator.py:365,534,1049`. |

The config’s existing metadata `run_id` and its writer are outside the history identity path (`window_optimizer.py:1346,1358`). Step 6 still hashes that config as `upstream_config` (`prediction_generator.py:242,252,1960`).

## Acceptance and mutations

Ran the five cases with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= python3 -m pytest -p no:cacheprovider -q tests/test_b160_step1_run_identity.py`. Exit 0, five passed. The checkpoint case writes and recovers real checkpoint members under temporary storage. The partition case exercises the production parent backfill with synthetic study trials. The legacy case runs the real cycle with synthetic diagnostics and a trigger stub.

Applied each edit independently in a disposable copy of the payload under `/tmp`. For each row the command above selected the named node by adding `::test_name` to the path, ran the mutant, restored the source, and ran the same node again. Each mutant and restoration ran one test.

| Acceptance node in `tests/test_b160_step1_run_identity.py` | Mutation and failed assertion | Red | Restored green |
| --- | --- | --- | --- |
| `test_overlapping_trial_numbers_store_four_rows` at line 72 | Backfill restored the seed-derived ID. Four attempts stored 2 rows. | exit 1, 1 failed | exit 0, 1 passed |
| `test_checkpoint_resume_keeps_id_and_fresh_run_changes_it` at line 89 | The checkpoint identity reader minted another UUID on recovery. The recovered ID differed from the original. | exit 1, 1 failed | exit 0, 1 passed |
| `test_tied_score_updates_only_own_run` at line 119 | Removed the equality predicate from the scored update. Run 2’s update matched 3 rows, including run 1. The green case also exercises seed start 100 and an unknown ID. | exit 1, 1 failed | exit 0, 1 passed |
| `test_legacy_cycle_skips_and_logs_missing_run` at line 132 | Restored the old legacy config-to-`_0` path. The cycle opened the history DB. | exit 1, 1 failed | exit 0, 1 passed |
| `test_additive_migration_preserves_old_rows_and_accepts_new` at line 160 | Suppressed the additive column migration. The first new run’s score update matched 0 rows after its insert failed. | exit 1, 1 failed | exit 0, 1 passed |

## Existing suites before and after

Each row used `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= python3 tests/test_<suite>.py` in separate scratch trees sourced from `b1dee15`. The after trees overlaid the production payload. For C13 audit-result parity, both phases used `G_BASE_ROOT=/tmp/b160-r2-ga2`, extracted from the pinned commit `2eb65de`. Counts below are the completed gate or check results reported by the suites. Logs are in `/tmp/b160-r2-logs/{before,after}-<suite>-proof.log` with adjacent exit files.

| Suite | Before | After | Limit or result |
| --- | --- | --- | --- |
| `c13_audit_result_g` | exit 0, 10 pass | exit 0, 10 pass | Includes default parity. |
| `c13_lineage_ll13` | exit 0, 5 pass | exit 0, 5 pass | Lineage and default parity. |
| `grading_link` | exit 1, 46 pass, 16 fail | exit 1, 46 pass, 16 fail | All 16 failures report missing Optuna. G17, G18 and sealed S140b gate G53 passed in both phases. |
| `chapter1_p0_corrections` | exit 1, 1 pass, 2 fail | exit 1, 1 pass, 2 fail | Missing Optuna and CuPy. The suite stopped before its final count. |
| `pwc_backup_step1` | exit 1, 21 pass, 1 held, 16 mutants killed | exit 1, 21 pass, 1 held, 16 mutants killed | The real-worker gate and its mutation were held. |
| `s172_d6_1_flush_durability` | exit 0, 15 pass, 8 mutants killed | exit 0, 15 pass, 8 mutants killed | Checkpoint I/O and isolation. |
| `s172_d6_2_checkpoint_reconciliation` | exit 1, 15 pass of 31 before abort | exit 1, 15 pass of 31 before abort | CuPy-dependent import stopped the suite before the integrated resume checks. |
| `s172_miner_seed_start` | exit 1, 0 pass, 10 fail | exit 1, 0 pass, 10 fail | CuPy-dependent import exits and sandbox permission errors. |
| `seed_domain_cursor_amendment` | exit 1, 31 pass, 4 fail | exit 1, 31 pass, 4 fail | Same four dispatch, cursor and config matrix failures. The SQLite database paths ran as part of both phases. |
| `step1_bayes_storage_path` | exit 1, 2 pass, 1 fail | exit 1, 2 pass, 1 fail | Optuna missing for P3 and for the later mutation driver. |
| `step1_credit_wal` | exit 1, 0 pass, 12 fail, 5 mutants detected | exit 1, 0 pass, 12 fail, 5 mutants detected | CuPy-dependent import exits. |
| `step1_random_screen` | exit 1, 1 pass, 3 fail | exit 1, 1 pass, 3 fail | Missing Optuna and later CuPy-dependent import exit. |
| `step1_screen` | exit 1, 2 pass, 2 fail | exit 1, 2 pass, 2 fail | Missing Optuna and later CuPy-dependent import exit. |
| `step1_search_record_stage1` | exit 1, 2 PASS, 44 FAIL lines | exit 1, 2 PASS, 44 FAIL lines | Missing Optuna, CuPy and the frozen dataset pointer. Driver exited before its final summary. |

An initial C13 audit-result baseline with no `G_BASE_ROOT` exited 1 with 9 passes and one missing-fixture failure. The pinned pair above supplies that fixture. The same gate results before and after do not establish the behavior of the gates that stopped or were held. In particular this clone did not execute the production Optuna-to-checkpoint resume end to end.

## Read-only inspection on VM101

Use the round 1 report’s read-only SQL for the pre-migration view. After a process has opened the database with this migration, the following query adds the count of rows eligible for exact-ID updates. The acceptance migration test verifies the marker and old row contents on a local fixture (exit 0, one pass when run on its own). VM101 counts were outside this build.

```sql
SELECT run_id, run_id_verified, COUNT(*) AS stored_trials,
       COUNT(downstream_score) AS scored_trials
FROM step1_trial_history
GROUP BY run_id, run_id_verified
ORDER BY run_id_verified, run_id;
```

## READY

Base `b1dee158aa6b6729bf29e903028b273fc0d0cd87` (`git rev-parse HEAD`, exit 0, one result). The initial `git status --short` exited 0 with two entries, the pre-existing clone-only `AGENTS.md` modification and the round 1 drafts. The round 1 manifest check exited 0 with both files OK.

Before edits, `rg -o -F -- '<literal>' | wc -l` ran with pipefail for each literal. All eight pipelines exited 0. The ignored and non-ignored files were handled by ripgrep’s default rules.

| Literal | Occurrences |
| --- | ---: |
| `run_id` | 5610 |
| `step1_trial_history` | 149 |
| `write_downstream_score` | 13 |
| `get_best_step1_params` | 28 |
| `seed_start` | 3342 |
| `INSERT OR IGNORE` | 58 |
| `S140b` | 196 |
| `S142-C` | 22 |

`sha256sum` exited 0 for these six payload files. The report’s and patch’s SHA-256 values are in `SHA256SUMS_cx_b160_r2` beside this report to avoid self-reference.

```text
95cac3fa3a001f4489e2e86ce27f736d9626508803e2de5650ec5afb3573534e  chapter_13_orchestrator.py
a338999bbd32d55fb38f3a966682aa287ac0f2f82a44158aff98f5db4c46dfa2  database_system.py
c03a49e1e976650a494c4d330e430415597731e3c32c5c336ca4cda1aceb89b6  window_optimizer_bayesian.py
2d96bbd658fd99e01373a61f0b4a0579bfaeb809b3eda1cdd453f88f29dee192  window_optimizer_integration_final.py
6baa9bdbff342ab02f43b0538b5baa064d7c3c7fdbab7580de7c35b128bb4f89  utils/step1_run_identity.py
48ad7f66ed18889378ef257951d02e7c0cf5bfb46d251357f2cd319c56e0678e  tests/test_b160_step1_run_identity.py
```
