# READY · Item 4c · Step 2 "on": train and holdout history bytes bound from job to Step 5 · 2026-11-29

Team Alpha task agent s12m (restart of s12l, which was stopped at 16:59 for memory). Worktree
`/mnt/scratch/tfm_worktrees/sub/20261129-200945-s12m_item4c` (= `/home/michael/tfm_worktrees/sub/…`), on main
`12751d0`. `12751d0` differs from `e29271d` (item 4b landed) only in docs; the five source files and `tests/` are
byte-equal at both (`git diff --quiet e29271d 12751d0 -- <5 files> tests/` → equal). Nothing was committed, pushed or
launched. No pipeline, WATCHER, relay, rig or ssh. No GPU (`CUDA_VISIBLE_DEVICES=""` on every python command).
TMPDIR `/mnt/scratch/s12m_tmp`. Synthetic draws only. The main tree was only read. Every suite ran in its own clone
under `/mnt/scratch/s12m_lanes/<name>`, inside a private tmpfs `/dev/shm` (`item4c_logs/shmjail.sh.txt`), at most
3 lanes at once, each started only with MemAvailable ≥ 4 GiB (`item4c_logs/queue.sh.txt`).

## Prior record

### 1. Searches run

Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` in this worktree (= main `12751d0`).

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rlin -- "<p>"` for each of `item 4c`, `4c`, `history binding`, `holdout history`, `train-history-sha256`, `aggregate_sha256` | SC |
| S2 | `/bin/grep -rln -i -E "\.ready sentinel\|ramdisk.{0,40}(stale\|by name)\|preload.{0,40}(stale\|trust)"` | SC |
| S3 | `/bin/grep -n -i -E "item 4c\|history.{0,10}(hash\|sha)"` | `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` |
| S4 | `ls` filtered for `item4` | main tree `docs/exchange/from_beta/`, `logs/e2e_session/` (read only) |
| S5 | Read in full: s12l's task, its changed files and logs (`/mnt/scratch/tmp_item4c/`), Beta R2 Q1-Q4 and the "Before the first counted on run" paragraph | as named below |

### 2. Documents that decide, authorise, schedule or record the subject

- **Beta R2 requirement** (`docs/exchange/from_beta/X-ITEM4-STEP2_R2_BETA_REVIEW.md:49`): "Before the first counted on
  run, verify the histories consumed by Step 3 on each scoring host, including any localhost retry. … require the
  current successful Step 3 result and its recorded SHA to match the scored file handed to Step 5. The stock shell
  preloads fixed names before it reads the CLI, and the cache accepts those names as evidence. … stop the handoff on
  a refused Step 3. Preserve that chain through the model and scored rows used by W2."
- **Owner ruling** (`logs/e2e_session/OWNER_RULING_item4c_and_offon_20261129.txt:1`, main tree): "ok- resolved" to
  "item 4c must land before the first counted --step2-apply on run"; the item as built here. Line 3: s12l stopped
  16:59, relaunch with fewer lanes.
- **Tracked build order** (`docs/TODO_CONSOLIDATED.md:39`): 4c "not landed; lands before the first counted `on` run".
- **Sync record** (`docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:10-11,202-208`;
  `4_ALPHA_NOTE_SEQUENCE_20261129.md:13-16`; Beta `3_BETA_REPLY_SEQUENCE_20261129.md:40`): 4c in flight, scope as above.
- **Item 4b pattern reused**: `docs/drafts/item4_v1/READY_ITEM4B_20261129.md`, `READY_ITEM4B_FIX1_20261129.md`.
- **Ramdisk sentinel history**: `docs/PROPOSAL_Unified_Ramdisk_Steps_3_and_5_v1_1.md:37` (".ready sentinel prevents
  redundant copies"), `:129` (manual clear = "stale data risk"); `docs/CHAPTER_9_ADDENDUM_v2_2_0.md:96` (remote stale
  sentinel removal). Read; they record the design 4c works around, they do not decide 4c.
- S1 `4c` hits outside the above (`TB_RULING_20260815_H1H2_R7_CERTIFICATION.md`, `CHAPTER_9_AUDIT.md`,
  `HYBRID_SKIP_BOUND_AUDIT.md`, several `to_beta/` replies): other subjects (commit ids, section numbers); not this item.
  `holdout history` hits in `CHAPTER_4_*` and `X-E2E-GRADE_R1_BETA_REVIEW.md`: describe the holdout file; no binding.

### 3. Items this document raises

| Item | Label |
|---|---|
| Job/worker/aggregate/Step 5 history binding under on | ALREADY RECORDED (Beta R2 :49; owner ruling :1; TODO :39). This is the build. |
| Preload trusts names and `.ready` | ALREADY RECORDED (Beta R2 :49). Worked around under on only; `ramdisk_preload.sh` unchanged. |
| Step 5 `--step3-binding` flag (new, optional, on only) | NEW (implementation detail; default = the record beside `--survivors`) |
| Gate `G1.remote_stale_history_refused_retry_rescores` (added by s12m) | NEW (test) |
| 4b gate `G1.transfer_fail_drops_node` stub now fails chunk copies only | NEW (test; keeps the 4b mutant killed by behaviour) |
| Chain through W2 (model and scored rows used by walk-forward) | ALREADY RECORDED (Beta R2 :49). NOT built here; see §5. |

No item changes a ruling.

### 4. Not searched

The host, ser8 archives, the private repository, project files not in the repository.

## 1. What s12l left and what I kept

s12l's worktree `/home/michael/tfm_worktrees/sub/20261129-161452-s12l_item4c` (read only). I read every changed line.

| File | Kept? |
|---|---|
| `full_scoring_worker.py`, `generate_step3_scoring_jobs.py`, `meta_prediction_optimizer_anti_overfit.py`, `run_step3_full_scoring.sh`, `utils/step2_config.py` | Kept byte-for-byte (`cmp` equal to s12l's). Checked against live code at `12751d0`. |
| `tests/test_item4_step2_reach.py` | Kept byte-for-byte (writes the Step 3 record beside its Step 5 on input, `:710-720,1107`). |
| `tests/test_item4b_input_binding.py` | Kept s12l's two edits (preload stub sets `RAMDISK_DIR`, `:84-86`; Step 5 input gets the record, `:541-542`) and changed the stub for `G1.transfer_fail_drops_node`: its scp now fails only the chunk copy (`stub_bin(..., chunks_only=True)`, `:410-423,727`), so the 4c history copy succeeds and a swallowed chunk failure keeps stubnode. Before, every scp failed, the 4c history copy dropped the node anyway, and `CM_shell_scp_swallowed` survived. |
| `tests/test_item4c_history_binding.py` | Kept, plus: base rev `12751d0` (`:62`); new gate and mutant for the localhost retry (§2 H3). |

The state the task named: in s12l's 16:37 log (`/mnt/scratch/tmp_item4c/logs/dev_item4b_2.txt:38-55`) five 4b mutants
were PENDING and `M.CM_shell_scp_swallowed` SURVIVED; its 16:43 proof was killed (rc 143) before its 4b and 4c suites finished.
In this run all five PENDING mutants find their text once and are KILLED (`item4c_logs/item4b.txt:49-51,62,64`) and
`CM_shell_scp_swallowed` is KILLED by behaviour (`:47`, nodes `['localhost', 'stubnode']`). The 4c gates
`G1.localhost_copy_fail_stops` and `G1.refused_step3_leaves_no_record` are green (`item4c_logs/item4c.txt`).

## 2. What is built (on only; off unchanged)

Anchors at this worktree.

- **H1 generator.** On, after the 4b binding, `bind_history` hashes the CLI-named train and holdout files and adds
  `--train-history-sha256 / --holdout-history-sha256` to every job's args and as job fields
  (`generate_step3_scoring_jobs.py:436-444`; `utils/step2_config.py:642-664`). It refuses a missing file and two
  different files with one basename (the jobs name both by basename under one ramdisk dir,
  `generate_step3_scoring_jobs.py:240-241`).
- **H2 worker.** If the job has the delivery or either hash: both hashes must be 64-hex, a hash without the delivery
  is refused, `--holdout-history` is required; each file is read once and its bytes must hash to the job's value
  (`full_scoring_worker.py:654-677`; `utils/step2_config.py:667-685`). The parsed history is those same bytes
  (`full_scoring_worker.py:716-735`, via `_history_from_data`, `:216-218`, the old body of `load_lottery_history`).
  Refusal = JSON error line, exit 1, no output file. Rows carry `metadata.step2_history` = both hashes (`:805-809`).
  This runs on every host; the localhost retry runs the same job args (`scripts_coordinator.py:1087-1092`), so the
  retry is checked the same way.
- **H3 shell, Phase 2.** Answer to "reloads or stops": **it reloads on localhost, and stops if the reload cannot be
  made or verified.** Under on, after job generation and before dispatch, the shell copies the CLI-named files to
  `$RAMDISK_DIR/<basename>` (the path the jobs read), removes `.ready`, then re-reads the files there against the
  job's hashes; a failed copy, a `.ready` it cannot remove, or a mismatch → exit 3, no dispatch
  (`run_step3_full_scoring.sh:246-283`). Remote nodes get the same two files by scp; a failed copy leaves that node
  out of dispatch and pull, like a failed chunk copy (`:308-317`). A remote file that is stale anyway (copy
  "succeeds", bytes old) is refused by that node's worker and the job is retried on localhost with the right bytes
  (gate below). `ramdisk_preload.sh` is not changed: it still trusts names and `.ready` (`ramdisk_preload.sh:62-76,
  108-112`), and under on its result is no longer used as evidence. A real on run removes the last
  `survivors_with_scores.step2_binding.json` first (`run_step3_full_scoring.sh:170-175`), so a run that stops before
  its aggregate leaves no record and Step 5 on refuses.
- **H4 aggregate.** After `check_aggregate`, it reads `TRAIN_HISTORY` once as bytes, checks one train and one holdout
  hash across jobs, the bytes against the train hash, and every row's `metadata.step2_history`
  (`run_step3_full_scoring.sh:461-478`; `utils/step2_config.py:688-720`). Global features are computed from those
  checked bytes (`run_step3_full_scoring.sh:487-491`). The sidecar records `train_history_sha256`,
  `holdout_history_sha256` next to `aggregate_sha256` (the summary dict is updated, `:473`, then written as in 4b).
- **H5 Step 5.** After the 4b checks, `check_step3_handoff`: every row has both hashes, one value of each across
  rows, equal to the Step 3 record's, and the scored file's sha256 equal to the record's `aggregate_sha256`; else
  exit 1 before any fitting (`meta_prediction_optimizer_anti_overfit.py:3298-3324`; `utils/step2_config.py:723-768`).
  Record = `--step3-binding` if given, else `<survivors stem>.step2_binding.json` beside `--survivors`
  (`meta_prediction_optimizer_anti_overfit.py:3453-3456,3473-3475`). `data_context.step2` gains
  `rows_train_history_sha256`, `rows_holdout_history_sha256`, `step3_aggregate_sha256`, `step3_binding_record`
  (`:3323`).
- **Off.** Every new path is behind `STEP2_APPLY == on` (shell), `scorer_config_json is not None` (generator), the
  delivery or a hash arg (worker), or `--step2-apply on` (Step 5). The one off-visible change is the new optional
  Step 5 argparse flag (help text only).

## 3. Gates (tests/test_item4c_history_binding.py; real code, synthetic data)

Run: `item4c_logs/item4c.txt` — SUMMARY gates 33/33, red-on-base 23/23 (each non-G0 gate run with the five files at
`12751d0`), mutants 25/25 killed, rc 0, 847 s.

| Gate | Shows | Mutant(s) it kills |
|---|---|---|
| G1.gen_binds_history | every on job carries both hashes once, = file sha256, arg = field | CM_gen_no_history_bind |
| G1.gen_refuses_missing_holdout | missing holdout → rc 1, no jobs | CM_gen_missing_unchecked |
| G1.gen_refuses_basename_clash | two files, one basename → refused | CM_gen_no_basename_check |
| G2.rows_carry_history | rows carry both hashes | CM_worker_no_history_stamp |
| G1.worker_refuses_wrong_train | other train bytes under the job's name → rc 1, no rows | CM_worker_train_unchecked |
| G1.worker_refuses_wrong_holdout | other holdout bytes → rc 1, no rows | CM_worker_holdout_unchecked |
| G1.worker_refuses_missing_hash | either hash dropped → refused | CM_worker_history_optional |
| G1.worker_refuses_half_bound_history | hashes without the delivery → refused | CM_worker_half_bound_ok |
| G1.aggregate_refuses_train_mismatch | TRAIN_HISTORY bytes ≠ jobs' → refused, nothing written | CM_agg_train_unchecked |
| G1.aggregate_refuses_rows_other_holdout | rows scored with another holdout under these jobs → refused | CM_agg_rows_unchecked |
| G2.sidecar_records_history | sidecar has both hashes + aggregate_sha256 = file | CM_agg_sidecar_no_history |
| G2.step5_refuses_other_holdout_same_pin_chunks | X and Y share pin and chunk bindings, differ in holdout; X's file with the current (Y) record → refused, nothing written | CM_s5_no_history_compare |
| G2.step5_refuses_two_holdouts | rows from two holdouts → refused | CM_s5_no_one_value |
| G2.step5_refuses_not_current_aggregate | same rows re-serialised (other sha) → refused | CM_s5_no_aggregate_sha |
| G2.step5_reads_explicit_record | `--step3-binding` is used | CM_s5_ignores_explicit_record |
| G3.step5_matching_passes_records | matching case trains; data_context has both hashes, aggregate sha, pin | CM_s5_no_record |
| G1.stale_default_ramdisk_reloaded | real preload keeps a stale default-named dir by name + `.ready`; CLI files in `cli/`; the run replaces them, drops `.ready`, all workers rc 0, rows + sidecar carry the CLI hashes, Step 5 on passes | CM_shell_no_reload |
| G1.localhost_copy_fail_stops | read-only ramdisk → rc 3, no dispatch | CM_shell_copy_fail_ignored |
| G1.sentinel_not_removable_stops | `.ready` cannot be removed → rc 3, no dispatch | CM_shell_sentinel_kept |
| G1.localhost_copy_unverified_stops | cp "succeeds", bytes stay stale → rc 3, no dispatch | CM_shell_no_local_verify |
| G1.history_transfer_fail_drops_node | remote history scp fails → node left out, dispatch goes on | CM_shell_remote_fail_ignored |
| **G1.remote_stale_history_refused_retry_rescores** (new, s12m) | stubnode's own ramdisk holds old train bytes, scp "succeeds" without replacing them: its worker refuses (rc 1, no rows, "history refused"), the localhost retry scores it rc 0, all 40 rows carry the CLI hashes. Red at base: stubnode scores the stale bytes, rc 0, no retry | CM_worker_train_unchecked_remote |
| G1.refused_step3_leaves_no_record | earlier good result + record in the tree; new on run stops (rc 3); record gone; Step 5 on refuses | CM_shell_keeps_old_record |
| G0.gen/worker/aggregate/shell(dry)_off_identical | off vs `12751d0`: jobs, chunks, stdout, rows, aggregate bytes | CM_worker_history_ungated (worker) |
| G0.shell_full_off_identical | full off shell run through the real preload: stdout+stderr, rows, aggregate, ramdisk files equal | CM_shell_reload_off_too |
| G0.step5_off_identical | Step 5 off: rc, data_context, feature_schema, masked stdout/stderr equal | — (no on-only Step 5 mutant reaches off) |
| P0, Z.* | base has 4b not 4c; worktree, host `/dev/shm/prng`, no .py under data/ unchanged | — |

Note on the new mutant: with the worker's train check removed, the rows still claim the CLI hashes (the stamp comes
from the args) and the aggregate's row check passes. The worker check is the only guard against a stale file a host
reads. That is by design (the worker is the only place the bytes are read), and the gate shows it holds.

## 4. Suites run (full, each in its own clone, ≤3 at once)

| Lane (log) | Suite | rc | Time | Result |
|---|---|---|---|---|
| `item4c_logs/item4c.txt` | `tests/test_item4c_history_binding.py` | 0 | 847 s | SUMMARY gates 33/33, red-on-base 23/23, mutants 25/25 |
| `item4c_logs/item4b.txt` | `tests/test_item4b_input_binding.py` | 0 | 482 s | SUMMARY gates 34/34, mutants 30/30 |
| `item4c_logs/reach.txt` | `tests/test_item4_step2_reach.py` | 0 | 349 s | 80/80 gates |
| `item4c_logs/c1.txt` | `tests/test_step2_launcher_c1.py` | 0 | 88 s | RESULT: PASS |
| `item4c_logs/c2.txt` | `tests/test_step2_worker_c2.py` | 0 | 2 s | RESULT: PASS |
| `item4c_logs/vmap_guard.txt` | `tests/test_step5_old_vmap_guard.py (pytest)` | 0 | 289 s | 33 passed |
| `item4c_logs/e2e_step3.txt` | `scripts/diagnostics/e2e_step3_selftest.py` | 0 | 98 s | 18/18 gates |
| `item4c_logs/e2e_wf.txt` | `scripts/diagnostics/e2e_walk_forward_selftest.py` | 0 | 5498 s | 108/108 gates (W7 main tree unchanged: PASS) |
| `item4c_logs/ch14_land_seeded.txt` | `tests/test_ch14_diag_land_defaults.py` | 0 | 3761 s | 87/87 gates, mutants 9/9 (see note) |
| `item4c_logs/ch14_land.txt` | `tests/test_ch14_diag_land_defaults.py, first run` | 1 | 4599 s | 85/86, rc 1: BOUNDARY.negative_control_has_a_sibling_file (note) |
| `item4c_logs/selfplay_nn.txt` | `tests/test_selfplay_nn.py all` | 0 | 2553 s | gates 46/46, mutants 59/59 |
| `item4c_logs/ll8.txt` | `tests/test_ll8_attribution_cycle.py` | 0 | 1706 s | 30/30 gates, 23/23 mutants |
| `item4c_logs/ll6.txt` | `tests/test_ll6_inference_bundle.py` | 0 | 233 s | 14/14 gates, 13/13 mutants |
| `item4c_logs/ll_fs.txt` | `tests/test_ll_feature_settings.py` | 0 | 146 s | 51/51 gates, 15/15 mutants |
| `item4c_logs/vote.txt` | `tests/test_e2e_vote_harness.py` | 0 | 134 s | gates 15/15, mutants 17/17 |
| `item4c_logs/why_runner.txt` | `tests/test_why_report_runner.py` | 0 | 486 s | 35/35 gates, 11/11 mutants |
| `item4c_logs/ch14_w1.txt` | `tests/test_ch14_diag_wave1.py (pytest)` | 0 | 183 s | 37 passed |
| `item4c_logs/ch14_w2.txt` | `tests/test_ch14_diag_wave2.py (pytest)` | 0 | 108 s | 37 passed |
| `item4c_logs/flag_bind.txt` | `tests/test_flag_model_binding.py (pytest)` | 0 | 76 s | 60 passed |
| `item4c_logs/benching.txt` | `tests/test_benching_switch.py (pytest)` | 0 | 25 s | 30 passed |
| `item4c_logs/registry.txt` | `tests/test_registry_ll_register.py` | 0 | 3 s | 9/9 passed |
| `item4c_logs/prng_enc.txt` | `tests/test_prng_encoding.py` | 0 | 1 s | All gates green |

All 23 lanes (the 21 suites, the seeded ch14_land rerun and the stopped fallback) ran the same bytes of the eight code and test files: each log's header lists their sha256 and the
header set hashes to one value for every lane (`9abe7ed6af69…`), equal to the final files. Lanes ran ≤3 at once
(`item4c_logs/queue.txt` start times and MemAvailable). The box was shared with other agents (load ~68 on 22 cores at
22:13), which is why e2e_wf took 5498 s against 2041 s in the 4b fix-1 proof.

**Note, ch14_land.** The first run's one red gate is `BOUNDARY.negative_control_has_a_sibling_file`. It needs an
existing file older than 120 s under `data/` outside `--out` to tamper with
(`tests/test_ch14_diag_land_defaults.py:233-248`). A fresh clone has no such file, so the red comes from the lane
setup, not from the code under test. Rerun in a fresh clone with one synthetic seed file
(`data/s12m_negctl/seed.txt`, mtime −1 h): 87/87, rc 0. The negative control then used that file and turned red and
then green again (`item4c_logs/ch14_land_seeded.txt`). I did not run this suite at `12751d0` in a fresh clone, so the
claim that the base also goes red there rests on that code reading.

**Note, e2e_wf_long.** A second e2e_wf copy with a longer time cap was started as a fallback when the first looked
likely to hit its 6000 s cap. It was stopped once the first passed; its log ends with the stop line. It is not
evidence.


## 5. Not closed, stated plainly

- **W2 chain not built.** Beta asks to "preserve that chain through the model and scored rows used by W2". Step 5 now
  records both history hashes and the aggregate sha in the model's `data_context.step2`; nothing in the walk-forward
  driver (`scripts/diagnostics/e2e_walk_forward.py`) reads or checks them. That belongs to item 7 (TODO :42).
- **Single writer not enforced.** Beta's "single writer for the scored artifacts through the fit" is not built: two
  concurrent on runs in one tree could interleave. Step 5's aggregate-sha check catches a scored file changed after
  its record was written, but not a record rewritten by a second run with its own matching file.
- **Remote `.ready` removal is best effort** (`run_step3_full_scoring.sh:316`, `|| true`). The worker check makes it
  safe for this run; a later off run may still trust a remote dir by name (off is unchanged by design).
- **`ramdisk_preload.sh` still trusts names and `.ready`.** Under on its result is not used as evidence; under off
  nothing changed.
- **Error prefix.** 4c aggregate refusals print under the 4b prefix `[item 4b] Step 3 aggregate refused`
  (`run_step3_full_scoring.sh:475`); cosmetic.
- **Jobs and the ramdisk path.** Jobs name `/dev/shm/prng/step3/<basename>` literally
  (`generate_step3_scoring_jobs.py:240-241`); the shell copies to `$RAMDISK_DIR`. If `RAMDISK_BASE` were changed
  they would differ; the worker would then refuse (fail closed), not score wrong bytes. Not changed here.
- **No real hardware.** Remote copy, retry and pull are stubbed (as in 4b). Real ssh/rig evidence: UNAVAILABLE.
- **No hit-rate result.** This is plumbing for the off-versus-on walk-forward (item 7 first case); it measures
  nothing about hit rate against `k/1000`.

## 6. Landing list (vs `12751d0`)

| File | Status | sha256 |
|---|---|---|
| `docs/drafts/item4_v1/item4c_logs/benching.txt` | new | `896c2eb9d4dbe03cce029473318ad549b83a49cbaec57146a50466123f19e1a5` |
| `docs/drafts/item4_v1/item4c_logs/c1.txt` | new | `eba26b2bd93158c8564838ec31ed5155904532444535bff1e00c9ff12ddfdba3` |
| `docs/drafts/item4_v1/item4c_logs/c2.txt` | new | `766bff339ac2144296e4fd40f41e62a058730389a95ece40909f7e3dfbfe698b` |
| `docs/drafts/item4_v1/item4c_logs/ch14_land.txt` | new | `44cbd68195a7ccab7056cbe8fcb247f3c3338fb186e7313d487d73ade0646b58` |
| `docs/drafts/item4_v1/item4c_logs/ch14_land_seeded.txt` | new | `beae9c15aff335728d56ae1c67856ade557d80d0b305c04ff73be9582658fa1d` |
| `docs/drafts/item4_v1/item4c_logs/ch14_w1.txt` | new | `b865ef9113577b967f2bc6a9766e741d7382c526df376f01d40e18d3798c0373` |
| `docs/drafts/item4_v1/item4c_logs/ch14_w2.txt` | new | `72e620fa1ec91675067ae2dfd560c3e9e1db0b8fdce069ab6fb4bd7648e09d53` |
| `docs/drafts/item4_v1/item4c_logs/e2e_step3.txt` | new | `9cb51421d45c76b680e863516d8e85e3571600230e1b8b66bf215cbbd061ed30` |
| `docs/drafts/item4_v1/item4c_logs/e2e_wf.txt` | new | `dbcc79e1481194cb163c4f46a1e6f88f47ea1e832fc92e97c45fa2a9f8b7f67b` |
| `docs/drafts/item4_v1/item4c_logs/e2e_wf_long.txt` | new | `49354b874580a1c272fd1aea3972eca12f9fb69dd669dbe6b4a834eb9ca0062a` |
| `docs/drafts/item4_v1/item4c_logs/flag_bind.txt` | new | `fd3560fe12a64aedfa60895a000899fcde5778a1e35d065048a24265d0e0567c` |
| `docs/drafts/item4_v1/item4c_logs/item4b.txt` | new | `1e060796873adfc455dbe1c82f7db34de259b6ef838eb061251269e26282934b` |
| `docs/drafts/item4_v1/item4c_logs/item4c.txt` | new | `8275b0e5086e10ae5ca5e427c6771a816aa1a2b9d5487fcbd7afdb29f95a459f` |
| `docs/drafts/item4_v1/item4c_logs/lane.sh.txt` | new | `016c9209a8699868b1cfec58073d69492bba5ed009d3a698197b178bee00b041` |
| `docs/drafts/item4_v1/item4c_logs/ll6.txt` | new | `bd5e7c05a190df66d2892511129ced8fbccc1f928b277d7c09eb727e46f187ce` |
| `docs/drafts/item4_v1/item4c_logs/ll8.txt` | new | `7e13af1095fae73a71bbb2a60ed0f3cd51f7f50e904ebca2c506696893edf074` |
| `docs/drafts/item4_v1/item4c_logs/ll_fs.txt` | new | `2e46d074c926e70aee13f3c29d553442a5e5cf302cf1348c896a5360f160eabc` |
| `docs/drafts/item4_v1/item4c_logs/prng_enc.txt` | new | `88e1c511c5fce817d934c2a50b2ec5a93efbb635f265be78d50ce6083fe4a613` |
| `docs/drafts/item4_v1/item4c_logs/queue.sh.txt` | new | `ef2632af1ceed9f1e3472cf4b75138003c0b264477605f674da9d0303b2fc7b5` |
| `docs/drafts/item4_v1/item4c_logs/queue.txt` | new | `fe71437357b2edd7d7593294ec9196daa166502715bbeb450dff4e198ee7d548` |
| `docs/drafts/item4_v1/item4c_logs/queue_nohup.txt` | new | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/item4_v1/item4c_logs/reach.txt` | new | `4fcde25af9a2b6732fdc9d2cbaeec8538a68ee7135a31f6131752a14e6b48975` |
| `docs/drafts/item4_v1/item4c_logs/registry.txt` | new | `6f56ebe36ce97b2db94b8152bca5d4c88198e4e72385c22cc1cc6d152ac3ed74` |
| `docs/drafts/item4_v1/item4c_logs/selfplay_nn.txt` | new | `303fe7eff109cc3582893de959b395fcfbcd76863dd20b7e3b3bcf11f788f892` |
| `docs/drafts/item4_v1/item4c_logs/shmjail.sh.txt` | new | `79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2` |
| `docs/drafts/item4_v1/item4c_logs/summary.txt` | new | `bfc051aba695a78d710a177f6fb0a7d3e99c74b73fc361aae7e4e46006d4bd60` |
| `docs/drafts/item4_v1/item4c_logs/vmap_guard.txt` | new | `ebd7841f2d176c7f4fd76dd237da8bf74efb51e0f06e6f5e04746c35651c2f1e` |
| `docs/drafts/item4_v1/item4c_logs/vote.txt` | new | `69e6a20d85fd5df7ffdad23012129d05862aebcbe7b2442407986667660df6d0` |
| `docs/drafts/item4_v1/item4c_logs/why_runner.txt` | new | `f0995f3afc2671067cabea3ded7dbc47a88116773c3758392864b749041924b9` |
| `full_scoring_worker.py` | modified | `4de76488600446ec880c60c793d28e7858e781a74b91ab86078acf6921ca3c9c` |
| `generate_step3_scoring_jobs.py` | modified | `c8ac82ddafb8c7cf336c23d3ddbf0fe9ecb480973c7062c4b7ab830290871e72` |
| `meta_prediction_optimizer_anti_overfit.py` | modified | `00bd95dd616a57ff6de6b4d2ccb966279709589396219ce7275e31ccebbf0d7f` |
| `run_step3_full_scoring.sh` | modified | `84234eca6f5ddcd70dfbadb02aad6ca4ba45fc7a1391c5ca12a37fe49993aa78` |
| `tests/test_item4_step2_reach.py` | modified | `d82cad337dd254443a6784b19f4164279f4981d96e50ac7b6cfb575cdb35a544` |
| `tests/test_item4b_input_binding.py` | modified | `f2e8039f63ff23c4660a9b3f70cec6a4ae63af06be1659f458189e1c9ea60f4a` |
| `tests/test_item4c_history_binding.py` | new | `34171f77edfb4f5348ebd2596c8421eb44c0a3a6b42496101c538d92b0ad007d` |
| `utils/step2_config.py` | modified | `bd1a20b8f3a5866e7ab66c6079eaf03f81c100ee4646a2792a9abfc7044ae86b` |
| `docs/drafts/item4_v1/READY_ITEM4C_20261129.md` | new | this file (its own sha256 cannot be inside it) |

Owner-by-hand set (memory note on `owner_land`): none of these files is in it. Nothing committed. Every lane clone
under `/mnt/scratch/s12m_lanes/` (with its `data/`) is outside the worktree; the worktree has no `data/` changes
and no `.py` under `data/`.

