# READY · Item 4 tests · Step 2 settings reach Steps 3 and 5 · 2026-11-28

Team Alpha task agent s12b (tests). Worktree on main `fcd2aeb`; the main tree was only read. No
commit, no push, no pipeline, no WATCHER, no relay, no GPU (`CUDA_VISIBLE_DEVICES=""` on every
python command), no rig, no ssh. Synthetic draws only; no draw file was read and no draw value
appears here.

## Prior record

### 1. Searches run

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "step2_apply\|step2-apply\|test_item4\|scorer-config-json\|item 4"` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (main tree) |
| S2 | `/bin/grep -n -i -E "step ?2 (repair\|wiring\|settings)\|item 4"` | `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` |
| S3 | `/bin/grep -n "X-STEP2\|ITEM4\|ITEM-4"` | `docs/exchange/LEDGER.md` |
| S4 | `ls tests/ \| grep -i -E "step2\|item4"`; `ls logs/e2e_session/ \| grep -i -E "item4\|step2"`, then read the item-4 hits | main tree |
| S5 | Read the plan (all), Beta `X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q3 and `X-STEP2-WIRING_R1_BETA_REVIEW.md` §4 | s10a worktree; main tree |
| S6 | `git show 930fa8b:tests/test_step2_launcher_c1.py`, `git show 930fa8b:utils/step2_config.py`, `git diff 41ad509 930fa8b -- run_scorer_meta_optimizer.sh` | repo history |
| S7 | Live code reads at `fcd2aeb` (cited below); read-only reads of the code agent's draft (s12a worktree) | this worktree; s12a |

### 2. Documents that already decide or record the subject

- Plan §5, the nine checks (`/home/michael/tfm_worktrees/sub/20261128-163254-s10a_item4/docs/drafts/item4_v1/PLAN_ITEM4_STEP2_REACH_20261128.md`, §5).
- Owner scope: "item 4 first version = Step 3 uses Step 2 seven scorer settings (switch step2_apply, default off) and Step 5 records the settings it trained on; the four NN settings are the next piece" (`logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt:1`).
- Smallest version of each link; runs drive changes (`logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:4`).
- Beta X-STEP2-WIRING R1 §4 (opinion, not binding): round-trip nondefault settings, missing keys, stale input IDs, wrong digest, batch and forced sequential fallback, reject mixed chunks, one key dropped at the boundary must fail a downstream assertion (`docs/exchange/from_beta/X-STEP2-WIRING_R1_BETA_REVIEW.md:104-107`). Ledger row `docs/exchange/LEDGER.md:58`.
- Beta X-LOOP-OVERVIEW R1: Step 2 transfer PARTIAL, linked to item 4 (`X-LOOP-OVERVIEW_R1_BETA_REVIEW.md:52`); Q3 (`:62-64`).
- Earlier test design for the same subject: private WIP `930fa8b` (`tests/test_step2_wiring_stage{1,2,3}.py`, `tests/test_step2_launcher_c1.py`), "not reviewed, not landed".
- The test pattern reused here (baseline at a fixed revision, gates as functions, mutants with call counters): `tests/test_ll_feature_settings.py:1-21`, `tests/ll_step3_runner.py:1-13`.
- "item 4" on 2026-11-25 is a **different** item (a doc-only landing package): `logs/e2e_session/OWNER_RULING_item4_20261125.txt:1`, `TASK_ITEM4_STAGING_20261125.txt:1-3`. Not this work.
- No TODO, BACKLOG or LEADS row names the item-4 test suite (S2; the only S2 hit, `docs/TODO_CONSOLIDATED.md:117`, is item 3). No exchange row for item 4 code or tests (S3).

### 3. Labels

| Item raised here | Label |
|---|---|
| The nine checks as gates | ALREADY RECORDED (plan §5) |
| Forced sequential fallback gates | ALREADY RECORDED (Beta R1 §4.2, `:105`) |
| Mutant per gate | ALREADY RECORDED (task standard; Beta R1 §4.3, `:106`) |
| Equal moduli tested at the worker, not the generator (deviation 3) | NEW (a finding about the ranges) |
| Suite harness fault found and fixed: symlinked scripts import the symlink target's modules | NEW (test-side only) |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside VM 101, ser8 archives, the private repository's other branches, project files
not in the repository, the rigs. `docs/CHAPTER_*` hits from S1 were not read; "item 4" is a
common phrase there.

---

## 1. What was written

| File | sha256 | Lines |
|---|---|---|
| `tests/test_item4_step2_reach.py` | `8d93d57edd34b410a3a13740aef86108977a3e3383e681b23636bc373ccf4e10` | 1146 |
| `tests/fixtures/item4_step2_config_nondefault.json.txt` | `cd782b43e235cabee200e39321034f888c6e9c91dd5f5764f6f6ae6b22999e23` | 13 |

Both logs below were made with the file at sha256 `41b5757a…f4f5d`; after them one comment
line was changed (a line-number citation, `:233-234` → `:236-237`). No code changed.

The fixture is the 11 Step 2 values with moduli 7, 97, 997 and other non-default settings, all
inside Step 2's ranges (`generate_scorer_jobs.py:52-66`). It is `.json.txt` because the repo
ignores `*.json` (`git status --ignored` showed `!!` on the `.json` name). Its sha256 equals the
config_sha256 the tests expect, because it is written in the same `indent=2` form Step 2 writes
(`run_scorer_meta_optimizer.sh:307-308`).

All other data is made at run time: 40 seeds (4 planted), a NPZ with 19 metadata columns, 800
train and 120 holdout synthetic draws built 60% from the planted seeds' own java_lcg output, so
match, temporal and holdout features are not all zero (`tests/test_item4_step2_reach.py`,
`make_data`).

Run (torch venv, CPU):
`CUDA_VISIBLE_DEVICES="" python3 -B -u tests/test_item4_step2_reach.py`
Output goes only to `logs/test_item4_step2_reach/run/` (git-ignored). No `.py` file is written
under `data/`. Gate Z checks `git status --porcelain` is the same before and after.

### How it runs

- **Run trees.** Each case runs in a scratch tree of symlinks to the code plus its own fixture
  files (`build_tree`). The generator and Step 5 are started through `runpy` with the run tree
  first on `sys.path` (`tree_python`, `:336`). Reason: `python <symlink>` puts the symlink
  target's directory first, so a mutated `utils/step2_config.py` was silently skipped. The first
  probe showed 4 refusal mutants "surviving" for that reason only; fixed, they are killed.
- **Baseline** = `git archive fcd2aeb`, not HEAD (`P0` checks it has no `--step2-apply`).
- **Worker** runs in a child of this file (`runner_main`, `:132`): it blanks
  `CUDA_VISIBLE_DEVICES`, replaces `setup_gpu_environment` with a no-op (`:147`; the real one
  sets `CUDA_VISIBLE_DEVICES=<gpu id>`, `full_scoring_worker.py:97-105`), and stops if torch sees
  CUDA before or after.
- **Step 5**: real CLI, lightgbm, `S88_FORCE_LGBM_CPU=1`, 1 trial, 2 folds.
- **Pin**: built by the test from the documented format (`make_pin`, `:227`), not by the code's
  writer, so a writer bug cannot hide a reader bug.

## 2. Gates (plan check → gate)

| Plan check | Gates |
|---|---|
| 1 off is today | `G1.gen_off_identical` (no flag; `--step2-apply off`), `G1.shell_off_identical`, `G1.worker_off_identical`, `G1.worker_off_identical_fallback`, `G1.step5_off_identical` |
| 2 settings arrive | `G2.gen_on_delivers`, `G2.shell_on_delivers`, `G2.worker_on_uses_settings`, `G2.rows_stamped`, and `_fallback` versions |
| 3 label unchanged | `G3.label_unchanged`, `G3.label_unchanged_fallback` |
| 4 transport | `G4.transport_bytes` (real `ScriptsCoordinator._build_command` heredoc, `scripts_coordinator.py:964-1000`, run with bash on localhost), `G4.transport_worker_parses` (worker argparse gets the same string) |
| 5 refusals | generator: `no_pin`, `no_config`, `pin_edited`, `pin_wrong_config_sha`, `config_edited_after_pin`, `pin_other_npz`, `config_missing_key`, `value_not_a_number`, `bad_mode`; worker: `equal_moduli`, `missing_key`, `extra_key`, `not_json`, `nan_threshold`; Step 5: `rows_unstamped`, `rows_mixed`, `no_pin`. Each needs a non-zero exit, a "refused" message naming the reason, no jobs/chunks/rows/model dir/study written, and a passing positive control |
| 6 Step 5 records | `G6.step5_records`: sidecar `data_context.step2` has config_sha256, pin_digest and the 11 params; the rest of `data_context` equals the off run (the fingerprint does not move) |
| 7 Step 6 refuses | `G7.step6_schema_check_fail_refuses_renamed` (LL-1 `check_rows_against_schema` in `fail`, `models/feature_manifest.py:297-305`) |
| 8 mutants | table below |
| 9 C1/C2 | `G9.c1_suite`, `G9.c2_suite` run the two ported suites |

Byte identity is over `scoring_jobs.json`, every chunk file, and the worker rows with
`metadata.timestamp` removed (wall clock). Step 5 off identity is over `data_context` without
`timestamp` and `survivor_source.file_path`, plus `feature_schema`.

## 3. Result on this unpatched tree (`fcd2aeb`): 13 of 62 gates pass

Log: `logs/test_item4_step2_reach/unpatched_fcd2aeb.log`
(sha256 `ccb002eab455829446f64e1a80af2328bbeb9fe4805a41ab0ad7fb08631f4e95`); results
`logs/test_item4_step2_reach/run/results.json`
(`50ef2c7ced3d5609c6c0b51372f7e37d361296b81c968487ff1cb7691add1f4d`). Exit 1, 69 s.

**Pass (13), as they should on today's code:** P0, P1; `G1.gen_off_identical` (no flag),
`G1.shell_off_identical`, `G1.worker_off_identical`, `G1.worker_off_identical_fallback`,
`G1.step5_off_identical` (today equals today); `G4.transport_bytes` (on a job the test built,
since the generator delivers nothing: the heredoc already carries the JSON string unchanged);
`G7` (LL-1 is landed); mutants `RM_transport_reencode`, `CFG_schema_check_warn`,
`RM_off_applies` (these need no item-4 code); `Z.worktree_unchanged`.

**Fail (49), and why:**

| Gates | Why they fail today |
|---|---|
| `G1.gen_off_identical (--step2-apply off)`, all `G5.gen_refuses *`, `G5.positive_control`, `G2.gen_on_delivers` | the generator has no `--step2-apply`: "unrecognized arguments" (rc 2). The refusal gates reject that message on purpose, so a missing flag never counts as a refusal |
| `G2.shell_on_delivers` | the shell ignores unknown options (`run_step3_full_scoring.sh:120-123`), so jobs carry no `--scorer-config-json` |
| `G2.worker_on_uses_settings`, `G2.rows_stamped`, `G3.label_unchanged` and their `_fallback` versions | no on rows exist (no jobs) |
| `G4.transport_worker_parses`, `G5.worker_positive_control`, all `G5.worker_refuses *` | the worker has no `--scorer-config-json` (rc 2) |
| `G6.step5_records`, all `G5.step5_refuses *` | Step 5 has no `--step2-apply` / `--step2-config` (rc 2) |
| 17 `MUTANT CM_*` | PENDING: the code text each mutant edits does not exist yet; PENDING counts as FAIL |
| `G9.c1_suite`, `G9.c2_suite` | `tests/test_step2_launcher_c1.py`, `tests/test_step2_worker_c2.py` absent |

## 4. Proof the suite can pass: the code agent's draft

To check that the gates are passable and the mutants are not dead, I ran the suite on a
read-only **copy** of the s12a draft (in `logs/sibling_probe/tree/`; the s12a worktree was not
touched), with `--skip-c1c2`. **60 of 60 gates pass; 20 of 20 mutants killed.** Log:
`logs/test_item4_step2_reach/probe_s12a_draft.log`
(`19039f63573b2065bbf74ff0128ed7b585a5063fb9051c2b3703c4f73a9d7c20`). Copy sha256s:
`utils/step2_config.py` `b32863e067d434c8f0e439ac47f7c254b44887786338d0f1a8e20b8d3aef651a`,
`full_scoring_worker.py` `83dbb17d08457ad8c724fe9579ff5006c7d7ce17e301d6a919846f0450de8bba`,
`generate_step3_scoring_jobs.py` `083f106ceeb79929b3c250540a256e2b98c602a96b3357abf95738a72ecb9602`,
`meta_prediction_optimizer_anti_overfit.py` `a231f28797479936af34f5fac49f51f68260da4bdb6fba7ae41dd45da01e96b4`,
`run_step3_full_scoring.sh` `8a4b2aa02e257c6bc5cdf9196f5a0b7820f97d99be419d9f54454afc20632328`. These equal the s12a files when I checked, but the
draft can still change. The lead reruns the suite on the final code.

What the draft run showed, as facts: residue features become `residue_7/97/997_*` on all 40 rows;
`temporal_stability_*` differs on 19 of 40 rows; the label (`holdout_quality`,
`holdout_features`, `holdout_hits`) equals the off run on all 40 rows and is non-zero on all 40;
the Step 5 fingerprint is unchanged by `on`. No hit-rate claim follows from any of this. The
measurement that settles item 4 is the walk-forward `off` vs `on` on unseen back draws (plan §5).

## 5. Mutant table (weaker code → gate it must turn red)

| Mutant | Weaker code | Target gate | unpatched | s12a draft |
|---|---|---|---|---|
| RM_transport_reencode | delivery re-encoded in transit (same values, other bytes) | G4.transport_bytes | KILLED | KILLED |
| CFG_schema_check_warn | Step 6 with `schema_check warn` instead of `fail` | G7 | KILLED | KILLED |
| RM_off_applies | every default scorer silently gets the Step 2 settings | G1.worker_off_identical | KILLED | KILLED |
| CM_gen_off_leaks | `off` takes the `on` path | G1.gen_off_identical | PENDING | KILLED |
| CM_shell_off_leaks | shell passes `on` by default | G1.shell_off_identical | PENDING | KILLED |
| CM_step5_off_checks | Step 5 checks/records with `off` | G1.step5_off_identical | PENDING | KILLED |
| CM_gen_drops_arg | pin checked, settings never passed | G2.gen_on_delivers + G2.worker_on_uses_settings | PENDING | KILLED |
| CM_shell_drops_flag | shell accepts `on`, does not forward it | G2.shell_on_delivers | PENDING | KILLED |
| CM_worker_ignores_config | settings received, scorer built with defaults | G2.worker_on_uses_settings | PENDING | KILLED |
| CM_worker_no_stamp | rows not stamped | G2.rows_stamped | PENDING | KILLED |
| CM_label_uses_applied | label from the applied scorer (batch) | G3.label_unchanged | PENDING | KILLED |
| CM_label_uses_applied_fallback | same, fallback path | G3.label_unchanged_fallback | PENDING | KILLED |
| CM_no_npz_check | pin's NPZ not compared | G5 pin_other_npz | PENDING | KILLED |
| CM_no_config_sha_check | config bytes not compared | G5 pin_wrong_config_sha | PENDING | KILLED |
| CM_no_digest_check | edited pin accepted | G5 pin_edited | PENDING | KILLED |
| CM_no_key_check | missing key not refused cleanly | G5 config_missing_key | PENDING | KILLED (by traceback, no clean refusal) |
| CM_no_distinct_check | equal moduli accepted | G5 worker equal_moduli | PENDING | KILLED |
| CM_worker_no_parse_check | worker trusts the delivery | G5 worker missing_key | PENDING | KILLED |
| CM_step5_no_row_check | Step 5 skips the row check | G5 step5 rows_mixed | PENDING | KILLED |
| CM_step5_no_record | Step 5 does not record | G6.step5_records | PENDING | KILLED |

The `CM_*` texts are taken from the s12a draft (`CODE_MUTANTS`, `:617`). If the final code words
a line differently, that row reads PENDING and fails, so the lead sees it; it cannot pass
silently.

## 6. Where I deviated from the plan, and why

1. **Check 1, Step 5:** compared `data_context` and `feature_schema`, not the whole sidecar, and
   did not test the compare-models child argv. The sidecar holds training results and
   timestamps; compare-models needs several model families per run. The compare-child argv
   (Beta R1 §4.1) is **not covered**.
2. **Check 4:** the job file goes through the real coordinator heredoc with bash on localhost;
   `distributed_worker.py` is not run, because it would start the worker with
   `CUDA_VISIBLE_DEVICES=<gpu id>` (`distributed_worker.py:351-360`). Its argv rule
   (`[python, -u, script] + args`, `:343`) is applied as read.
3. **Check 5, "two equal moduli":** cannot be reached through the generator. Step 2's ranges are
   5-20, 50-150 and 500-1500 (`generate_scorer_jobs.py:54-56`), so equal moduli are always out of
   range first. It is tested where it can happen, the worker's delivery check.
4. **Check 7:** tests the LL-1 check function directly with Step 3 rows, not a full Step 6 run on
   the intersection path (Step 6 is not changed in item 4, owner scope `:1`).
5. Generator runs use `--remote-base-path /REMOTE`, and the worker paths are remapped into the
   run tree (the generator hard-codes `/dev/shm/prng/step3`, `generate_step3_scoring_jobs.py:236-237`);
   nothing is written to `/dev/shm`.

## 7. Not covered (for the lead)

- Compare-models child argv under `on` (Beta R1 §4.1).
- One setting changed at a time (Beta R1 §4.2); the fixture changes all seven at once.
- An explicit "historical reuse" case (an old pin reused on purpose) (Beta R1 §4.1).
- `max_offset`: delivered and recorded only; no gate shows an effect, since it has none today
  (plan §4 A.4).
- The worker's `missing_key` keyword (`max_offset`) is weak: the draft's message lists every
  expected key, so the word is always present. The gate still needs rc≠0, "refused" and no
  output.
- C1/C2: the gates run the two suites, but I did not run them (absent here; the C1 suite reads
  run H files under `/home/michael/skipsw_run_thr3030`, `930fa8b:tests/test_step2_launcher_c1.py`).
- Pipeline, WATCHER, Chapter 13 and walk-forward: out of scope.
