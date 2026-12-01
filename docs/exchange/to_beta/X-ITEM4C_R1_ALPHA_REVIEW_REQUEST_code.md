# X-ITEM4C R1 - pre-commit code review: item 4c, Step 3 history bytes bound through to Step 5

Sent by the Alpha lead 2026-11-30 09:53 PST with the owner's yes (09:52). Drafted by agent s12r; lead fresh-copy proof filled in by the lead.

Review class: worker and launch path for runs that count (CLAUDE.md "Beta reviews"; Step 3
worker, Step 3 launch shell, Step 5). Base: main `d1dfa3f` (item 4 v1 `4135951`, item 4b
`e29271d` and the grading link are on it). Code under review: 8 code and test files in the s12p
worktree `/home/michael/tfm_worktrees/sub/20261130-060437-s12p_4cport` (item 4c + fix 1, ported
onto `d1dfa3f`). Hashes at the end. s12r re-hashed all 8 on 2026-11-30 with `sha256sum`; all 8
equal `READY_ITEM4C_PORT_20261130.md` §6. Owner order: 4c lands before the first counted
`--step2-apply on` run (`logs/e2e_session/OWNER_RULING_item4c_and_offon_20261129.txt:1`). Not
binding.

Short names: `p:` = a path in the s12p worktree. `READY_4C` = `p:docs/drafts/item4_v1/READY_ITEM4C_20261129.md`
(agent s12m). `READY_FIX1` = `p:docs/drafts/item4_v1/READY_ITEM4C_FIX1_20261129.md` (agent s12o).
`READY_PORT` = `p:docs/drafts/item4_v1/READY_ITEM4C_PORT_20261130.md` (agent s12p). `ATTACK1` =
`/home/michael/tfm_worktrees/sub/20261129-225644-s12n_item4cattack/docs/drafts/item4_v1/ATTACK_ITEM4C_20261129.md`
(agent s12n). `ATTACK2` =
`/home/michael/tfm_worktrees/sub/20261130-060437-s12q_4cattack/docs/drafts/item4_v1/ATTACK_ITEM4C_FIX1_20261130.md`
(agent s12q).

This is plumbing. It is not a hit-rate result. TFM's hit rate against `k/1000` on unseen draws is
not measured here. `--step2-apply` stays default off. The first hit-rate measure of on versus off
is item 7's first acceptance case (`OWNER_RULING_item4c_and_offon_20261129.txt:2`).

## Prior record

### Searches run (main tree `/home/michael/distributed_prng_analysis` at `d1dfa3f`, read only, 2026-11-30)

Scope for S1-S8 = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, each as `/bin/grep -rlE -i -- "<pattern>" <scope>`.

| # | Pattern | Hits |
|---|---|---|
| S1 | `item 4c\|item4c\|X-ITEM4C` | TODO_CONSOLIDATED.md; from_beta X-GRADING-LINK_R2; to_beta X-GRADING-LINK_R2; sync/1_BETA_REQUEST, 2_ALPHA_ANSWER, 3_BETA_REPLY, 4_ALPHA_NOTE (all `_SEQUENCE_20261129.md`) |
| S2 | `step3-binding\|step3_binding` | 0 hits (the flag is 4c's, not landed) |
| S3 | `history binding\|train-history-sha256\|holdout_history_sha256` | 0 hits |
| S4 | `single writer\|single-writer` | from_beta X-ITEM4-STEP2_R2 (:49, this subject); from_beta X-W3-BINDING_R1 (:42, model-digest writer, other subject); PROPOSAL_DUAL_GPU_PARALLEL_TRAINING_v2_0.md:204 and CHAPTER_13_IMPLEMENTATION_PROGRESS_v1_6.md:55 (other subjects) |
| S5 | `IncompleteJSONError\|ijson` | 0 hits |
| S6 | `lottery-data.{0,60}(bound\|bind\|not bound)` | 0 hits |
| S7 | `option 2` | TODO_CONSOLIDATED.md (:40, this subject); PROPOSAL_Infrastructure_Improvements_v1_0.md (other subject) |
| S8 | `compare.models child\|compare child` | TODO_CONSOLIDATED.md:40; CHAPTER_6_AUDIT.md:44 (K = 20 folds do not reach compare children, same family, other flag); from_beta X-CH14-DIAG_R3 :79 (CatBoost child exits 1 without CUDA); other hits on W3, vmap guard, W2 hook, Step 2 wiring (other flags) |
| S9 | `ls logs/e2e_session/ \| grep -i "4c\|item4"` | `OWNER_RULING_item4_20261125.txt`, `OWNER_RULING_item4_scope_20261128.txt`, `OWNER_RULING_item4c_and_offon_20261129.txt`, `OWNER_RULING_item4c_compare_failure_20261130.txt`, `TASK_ITEM4_STAGING_20261125.txt` |
| S10 | `/bin/grep -rln "train_history_sha256\|step3_aggregate_sha256\|rows_holdout_history" --include=*.py` in `p:` (non-test code) | `full_scoring_worker.py`, `generate_step3_scoring_jobs.py`, `utils/step2_config.py` only. Step 6, the seal, Chapter 13 and the walk-forward driver read none of the 4c keys |
| S11 | `ls ~/tfm_worktrees/_proof/ \| grep i4c` | `i4c_A_logs`, `i4c_B_logs`, run scripts and nohup logs: the lead's proof, running at drafting time |

Hits read in context. Each build and attack agent's own search is in its report's Prior record
(READY_4C, READY_FIX1, READY_PORT, ATTACK1, ATTACK2).

Also read in full: your X-ITEM4-STEP2 R2 review; your X-GRADING-LINK R2 review (Q3, Q4, Finding 1);
READY_4C, READY_FIX1, READY_PORT; ATTACK1; ATTACK2; `docs/TODO_CONSOLIDATED.md:39-45`; both 4c owner
rulings; the merged Step 5 lines `p:meta_prediction_optimizer_anti_overfit.py:300-370, 3318-3345, 3478-3506, 3548-3556`;
`p:run_step3_full_scoring.sh:48-81, 596-614`.

### Documents that decide, authorise, schedule or record the subject

Owner rulings (main tree `logs/e2e_session/`, git-ignored):

| Record | What it holds |
|---|---|
| `OWNER_RULING_item4c_and_offon_20261129.txt:1` | Michael, 2026-11-29: "ok- resolved" to "item 4c must land before the first counted --step2-apply on run". Scope: train and holdout history files hashed per job and checked by the worker, the aggregate and Step 5; Step 5 tied to the current Step 3 aggregate sha256 |
| same file `:2` | Off-versus-on walk-forward is item 7's first acceptance case; `--step2-apply` stays default off until it passes; item 4 closes then |
| `OWNER_RULING_item4c_compare_failure_20261130.txt:1-3` | Michael, 2026-11-30 03:33: "keep strict for 4c's landing, then add option 2 as a small follow-up". Strict: under on, any failed compare child fails Step 5. Option 2 (later, not built): a refusal fails the parent; a crash drops that model and the sidecar records it; needs a distinct refusal exit code |
| `OWNER_RULING_record_training_input_on_20261129.txt` | Step 5 `--record-training-input` defaults on (grading link). Its pass-on to compare children is the other half of the one hand-merged hunk |

Tracked and exchange records:

| Record | What it holds |
|---|---|
| `docs/exchange/from_beta/X-ITEM4-STEP2_R2_BETA_REVIEW.md:49` | The source of 4c: verify histories on each scoring host incl. localhost retry; current successful Step 3 result and its recorded SHA must match the scored file handed to Step 5; preload trusts fixed names; single writer through the fit; stop the handoff on a refused Step 3; preserve the chain through W2 |
| same, `:37` (Finding 2) | Same pin and NPZ can carry labels from an earlier scoring pass; Step 5 could not tell |
| `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:52` | Q3: "Item 4c remains due before the first counted `--step2-apply on` run"; counted W2 needs proof of the actual histories |
| same, `:58` | Q4: "If 4c changes the base first, use that base for the proof." (Grading landed first, at `d1dfa3f`; 4c is ported onto it) |
| `docs/TODO_CONSOLIDATED.md:39` | Item 4 row: 4c not landed; lands before the first counted `on` run |
| `docs/TODO_CONSOLIDATED.md:40` | Strict compare at 4c landing; option 2 follow-up |
| `docs/TODO_CONSOLIDATED.md:41` | Grading link LANDED; "Label-history hashing is item 4c" |
| `docs/TODO_CONSOLIDATED.md:45` | Step 6 re-reads the scored file after the W2 check; same frozen artifacts needed before counted W2 use (your grading R2 Q3) |
| `docs/TODO_CONSOLIDATED.md:47` | Item 7 NOT BUILT; it holds the off-versus-on case |
| `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:10-11, 202-208`; `4_ALPHA_NOTE_SEQUENCE_20261129.md:13-16` | 4c scope and place in the sequence |
| `docs/CHAPTER_6_AUDIT.md:44`; `docs/exchange/from_beta/X-CH14-DIAG_R3_BETA_REVIEW.md:79` | Compare children miss a flag (other flag); CatBoost child exits 1 without CUDA |
| `CLAUDE.md:348-351` | Every build gets an attack agent before any Beta round; the full suite list runs once, in the lead's fresh-copy proof |

Build and attack reports (worktrees, not in the repository): READY_4C (build), ATTACK1 (B1, B2,
G-1..G-3, T-1..T-5), READY_FIX1 (B1, B2 fixed), ATTACK2 (0 BREAK on fix 1; N-1..N-4; TG-1..TG-4),
READY_PORT (onto `d1dfa3f`, one hand-merged hunk).

### Labels

| Item raised here | Label |
|---|---|
| 4c: history hashes per job, checked by worker, aggregate and Step 5; Step 5 tied to the aggregate sha256 | ALREADY RECORDED (your X-ITEM4-STEP2 R2 :49; owner ruling `:1`; TODO:39). This is its build |
| 4c answer to your R2 Finding 2 (same pin, earlier labels) | ALREADY RECORDED as a gap (R2 :37); the gate that closes it is NEW (`G2.step5_refuses_other_holdout_same_pin_chunks`) |
| Step 5 flag `--step3-binding` | NEW (implementation detail; default = record beside `--survivors`) |
| ATTACK1 B1 (preload stop kept the old record) and its fix | NEW to you; recorded only in ATTACK1 and READY_FIX1 |
| ATTACK1 B2 (`--step3-binding` dropped for compare children) and its fix | NEW to you; recorded only in ATTACK1 and READY_FIX1 |
| Strict compare: any failed child fails Step 5 under on | ALREADY RECORDED (owner ruling 2026-11-30 03:33; TODO:40). Not for re-decision; Q3 asks only whether it is built as ruled |
| Option 2 | ALREADY RECORDED (TODO:40). NOT built, by the ruling |
| Port onto `d1dfa3f` and its one hand-merged hunk | NEW |
| A compare child gets both `--step3-binding` and `--record-training-input` | NEW (probe, READY_PORT §2) |
| Single writer not enforced (ATTACK1 T-3, T-5; ATTACK2 N-2) | ALREADY RECORDED (your R2 :49; READY_4C §5). N-2 is a NEW consequence of it |
| `--lottery-data` not bound (ATTACK1 T-4; ATTACK2 N-3) | ALREADY RECORDED in the attack reports; not in the repository (S6: 0 hits) |
| W2 chain: walk-forward driver does not read the 4c keys | ALREADY RECORDED (READY_4C §5; item 7, TODO:47) |
| N-1: truncated scored file under on ends Step 5 with an `ijson` traceback | NEW (ATTACK2); pre-4c code; not in the repository (S5: 0 hits) |
| Test gaps TG-1..TG-4 | NEW (ATTACK2) |
| CHANGES A RULING | None |

### Not searched

The Proxmox host, ser8 archives, the private repository, project files that are not in the
repository (e.g. `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`), the rigs, live run state.

## What 4c does, in plain words

Before 4c, Step 5 under `on` checked that the scored rows carry the right Step 2 pin and chunk
digests (item 4b). It could not tell which train and holdout history files Step 3 used to make
the labels. Your R2 Finding 2 showed that the same pin and NPZ can carry labels from an earlier
pass. 4c closes that under `on`. Off is unchanged.

1. **Generator.** Each job gets the sha256 of the CLI-named train and holdout files, as args and
   as job fields. A missing file, or two different files with one basename, is refused
   (`p:generate_step3_scoring_jobs.py:436-444`; `p:utils/step2_config.py:642-664`).
2. **Worker.** It reads each history file once, checks the bytes against the job's hash, and
   parses those same bytes. Wrong bytes: exit 1, no output. Rows carry both hashes in
   `metadata.step2_history` (`p:full_scoring_worker.py:654-677, 716-735, 805-809`;
   `p:utils/step2_config.py:667-685`). This runs on every host, the localhost retry included.
3. **Shell.** Under on (not `--dry-run`), the last binding record is removed first, before the
   preload (`p:run_step3_full_scoring.sh:50-81`, `rm` at `:79`). After job generation it copies
   the CLI files over the ramdisk path the jobs read, removes `.ready`, and re-reads them against
   the hashes; any failure stops before dispatch, exit 3 (`:276-311`). A remote node whose copy
   fails is left out (`:338-342`). The preload's fixed names and `.ready` are no longer evidence
   under on; `ramdisk_preload.sh` is unchanged.
4. **Aggregate.** One train and one holdout hash across jobs; TRAIN_HISTORY bytes equal the
   train hash; every row's hashes equal both (`p:utils/step2_config.py:688-720`, called
   `p:run_step3_full_scoring.sh:495`). Global features use the checked bytes (`:500, 518`). The
   record (`survivors_with_scores.step2_binding.json`) is written last, after the scored file, with
   both hashes and `aggregate_sha256` (`:599-614`).
5. **Step 5.** Under on, after the 4b checks, `check_step3_handoff`: every row has both hashes,
   one value of each, equal to the record's; the scored file's sha256 equals the record's
   `aggregate_sha256`. Else exit 1 before any fit (`p:utils/step2_config.py:723-768`; called
   `p:meta_prediction_optimizer_anti_overfit.py:3329-3332`). Record = `--step3-binding` if given,
   else the file beside `--survivors` (`:3481-3484`, `:3332`). `data_context.step2` gains
   `rows_train_history_sha256`, `rows_holdout_history_sha256`, `step3_aggregate_sha256`,
   `step3_binding_record` (`:3343`; `p:utils/step2_config.py:766-768`).
6. **Compare route (fix 1, B2).** Each child gets `--step3-binding` when one was given
   (`p:meta_prediction_optimizer_anti_overfit.py:311-313`; args dict `:3555`). Under on, any
   child with rc ≠ 0 makes the parent print an `[item 4]` error and return 1 before a winner is
   chosen or restored (`:360-369`). This is the strict rule as the owner ruled it.

Step 5 fits only on the scored rows. `--lottery-data` feeds only a count, `data_context.train_draws`
(`p:meta_prediction_optimizer_anti_overfit.py:1647`; ATTACK2 N-3). So the history bytes inside the
fit are the bytes the worker hashed, the bytes the aggregate hashed, and the record Step 5 ties
to the scored file.

## Attack 1 (s12n): 2 BREAKs, both fixed in fix 1

- **B1.** The shell ran the preload (fixed default names) before it parsed the CLI and before it
  removed the old record. A preload stop (missing default source, read-only ramdisk) exited rc 1
  under `set -e` and left the old pair. Step 5 on then trained on the old result. In case T1b the
  new run asked for another holdout and Step 5 trained on rows from the old one
  (ATTACK1 :71-95). That is your "stop the handoff on a refused Step 3", not met.
  **Fix 1:** a read-only pre-scan of the arguments, same shape as the parse loop, removes the
  record right after `set -e`, before anything that can stop the run
  (`p:run_step3_full_scoring.sh:50-81`). Gates `G1.preload_missing_source_leaves_no_record`,
  `G1.preload_readonly_ramdisk_leaves_no_record`, `G1.python_local_fail_leaves_no_record`,
  `K.off_stop_keeps_old_record`, `K.dry_run_on_keeps_old_record`; red on s12m code and on base;
  6 mutants KILLED (READY_FIX1 §1).
- **B2.** `--step3-binding` was not passed to compare children, and the parent exited 0 with a
  refused child (ATTACK1 :101-119). Compare-models is the WATCHER Step 5 route
  (`agent_manifests/reinforcement.json:176`, `"compare_models": true`, re-read in main `d1dfa3f`).
  **Fix 1:** item 6 above. Gates `G2.compare_children_get_step3_binding`,
  `G2.compare_refused_child_fails_parent`, `G0.compare_off_child_fail_rc_unchanged`; 4 mutants
  KILLED (READY_FIX1 §2).

## Attack 2 (s12q, on fix 1): 0 BREAK

ATTACK2 :5. It ran on the s12o code at `12751d0`, not on the port (ATTACK2 :7-11).

- B1 and B2 repros re-run on the fix: all refused (ATTACK2 :87-100).
- Pre-scan versus parse loop: 11 hand cases + 5,000 random argv lists, 0 disagreements (:101-110).
- Step 5 handoff (same pin and chunks, other holdout bytes of the same length, so the 4c check is
  the one under test): symlinked scored file, symlinked record, relative paths, pre-4c record,
  upper-case sha, one changed value: all refused; GOOD pair trains (:128-148).
- Aggregate mixing histories: 11/11 cases as expected (:161-170).
- Kill states: SIGKILL at preload, jobs file, dispatch, Phase 5, after the scored file rewrite:
  each time no record and Step 5 on refused; the no-kill control trained on the new holdout
  (:236-247).
- Off: whole `best_model.meta.json` equal to `12751d0` except fit metrics, within main's own
  run-to-run noise (`np.random.permutation` without a fixed seed); no key added or removed (:212-219).
- Notes N-1..N-4 and test gaps TG-1..TG-4: see "What is not closed".

## The port onto `d1dfa3f` and its one hand-merged hunk

The grading link landed first (`d1dfa3f`). Two of 4c's files changed under it:
`meta_prediction_optimizer_anti_overfit.py` and `tests/test_item4_step2_reach.py`. Both were
merged with `git merge-file` (READY_PORT §2 :62-92). The other six files were byte-copied.

- **One hunk by hand:** `p:meta_prediction_optimizer_anti_overfit.py:308-320`, in
  `_s88_run_compare_models`. Both sides added lines right after the `--step2-apply on` line.
  4c's `--step3-binding` pass-on sits inside the `on` block (`:311-313`). The grading link's
  `--record-training-input` pass-on sits outside it (`:319-320`). No design choice: two
  independent additions to `cmd`. The merged change lines equal the union of both sides plus one
  blank line (`p:docs/drafts/item4_v1/item4c_port_logs/merge_record.txt`).
- **Probe: a compare child gets both flags** (`item4c_port_logs/probe_both_flags.py.txt`; real
  parent `main()` with `--compare-models`, children recorded, not run). on + default: all 4
  children carry `--step3-binding REC.json` and `--record-training-input on`. on + `off`: `REC.json`
  and `off`. on, no binding given: no `--step3-binding`, `on`. off: no `--step3-binding`, `on`.
  PROBE PASS (`probe_port.txt`). Control on pristine `d1dfa3f`: argparse rejects
  `--step3-binding`, rc 2 (`probe_pristine_d1dfa3f.txt`).
- **Real child:** the lightgbm compare child ran on the merged code with `on`,
  `--step3-binding` and `--record-training-input`, rc 0. Its sidecar holds the 4 new
  `data_context.step2` keys and the grading link's `data_context.training_input`, whose
  `file_sha256` equals the aggregate sha256 (rows 40) (`item4c_keep.txt`,
  `compare_child_both_flags.txt`; READY_PORT :100-104). The refuse case: child rc 1, no sidecar.
- 4c touches no grading file (`git diff --stat d1dfa3f` in `p:` is empty for `prediction_generator.py`,
  `pool_contract.py`, `chapter_13_diagnostics.py`, `utils/training_input.py`). The grading suites
  were re-run on the port: gl_gates 62/62, mutants 85/85 KILLED, codegates 13/13 (READY_PORT §3).

## Off parity

Every new path is behind `STEP2_APPLY == on` (shell), `--scorer-config-json` (generator), the
delivery or a hash arg (worker), or `--step2-apply on` (Step 5), including the strict check at
`:360` (READY_4C §2 "Off"; ATTACK2 :203-222). Off-visible changes: new optional flags only (Step 5
`--step3-binding`; worker `--train-history-sha256`, `--holdout-history-sha256`, which the worker
refuses without `--scorer-config-json`). The shell pre-scan only reads arguments under off.

Gates: `G0.gen/worker/aggregate/shell(dry)_off_identical`, `G0.shell_full_off_identical` (full off
run through the real preload: stdout, stderr, rows, aggregate, ramdisk files equal),
`G0.step5_off_identical`, `G0.compare_off_child_fail_rc_unchanged`, `K.off_stop_keeps_old_record`.
On the port, the B. rows ran against the real pre-port base `d1dfa3f` (`--baseline-rev d1dfa3f`;
READY_PORT :157-160).

## Strict compare rule (owner ruling, built as ruled)

`OWNER_RULING_item4c_compare_failure_20261130.txt:1-2`: "keep strict for 4c's landing, then add
option 2 as a small follow-up". The parent cannot tell a refusal from a crash by rc (both 1). So
under on, any failed child fails the compare run, a CatBoost child on a box without CUDA included
(READY_FIX1 §5.1; X-CH14-DIAG R3 :79). Off still picks a winner from the others. Effect on the
fit: none; no rows change. It can stop an on Step 5 that today would train 3 of 4 families.
Option 2 is not built.

## What is not closed, stated plainly

1. **Single writer is not enforced.** Your R2 :49 asks for one. Not built. Step 5's aggregate-sha
   check catches a scored file changed after its record was written. It does not catch a record
   rewritten together with its own matching file by a second writer (ATTACK1 T-3; READY_4C §5).
   Step 5 reads `--survivors` several times for checks, then again to fit; a swap between reads
   is not caught (ATTACK1 T-5). ATTACK2 N-2: if the scored file and its record are both swapped
   during a compare run (no `--step3-binding`), two children can fit different pairs and the
   winner is picked across them. All need a second writer during Step 5. A guard was proposed,
   not built: the parent passes the record's `aggregate_sha256` to each child, and each child
   requires it. The Step 6 re-read is the same class, recorded at `docs/TODO_CONSOLIDATED.md:45`.
2. **`--lottery-data` is not bound** (ATTACK1 T-4; ATTACK2 N-3). It feeds only
   `data_context.train_draws`, a count. ATTACK2 P3 replaced both history files after Step 3, and
   Step 5 trained on the rows Step 3 scored. Effect on the model: none. The recorded count can
   name a different file.
3. **N-1.** Under on, a truncated `survivors_with_scores.json` makes `check_scored_rows` raise
   `ijson.common.IncompleteJSONError`, which is not a `ValueError` (ijson 3.4.0, yajl2_c, measured
   by ATTACK2). It is not caught at `p:meta_prediction_optimizer_anti_overfit.py:3333`, so Step 5
   exits 1 with a traceback and no model, not with the `[item 4]` refusal line. Fails closed. The
   code is from before 4c. Possible fix: add the ijson error class to that catch. Not done here.
4. **W2 chain.** Step 5 writes the history hashes and aggregate sha into `data_context.step2`.
   Nothing downstream reads them: Step 6, the seal, Chapter 13 and the walk-forward driver read
   none of the 4c keys (S10). The scored file reaches W2 by the grading link's
   `training_input.file_sha256`, which on the probe equals the aggregate sha256. Reading the
   history chain in walk-forward belongs to item 7 (TODO:47).
5. **Remote `.ready` removal is best effort** (`|| true`). The worker check makes this run safe;
   a later off run may still trust a remote dir by name. `ramdisk_preload.sh` still trusts names
   and `.ready`; under on its result is no longer evidence (READY_4C §5).
6. **Jobs name `/dev/shm/prng/step3/<basename>` literally**; the shell copies to `$RAMDISK_DIR`.
   If `RAMDISK_BASE` changed they would differ and the worker would refuse: fails closed
   (READY_4C §5).
7. **No real hardware.** Remote copy, retry and pull are stubbed, as in 4b. Real ssh and rig
   evidence: UNAVAILABLE.
8. **Test gaps (ATTACK2 :272-276).** TG-1: no gate SIGKILLs a real on Step 3 between the record
   removal and the record write (P5 did, by hand). TG-2: no gate uses a symlink or a relative path
   for `--survivors` or `--step3-binding` (P3 did). TG-3: no gate feeds Step 5 on a truncated
   scored file (N-1). TG-4: compare gates run only the lightgbm child for real; the other three
   are checked on their command lines.
9. **Theoretical, not gated:** ATTACK1 T-1 (cp through a pre-existing symlink at the ramdisk path;
   no code makes such links), T-2 (CLI history path is the ramdisk file itself; fails closed,
   UNVERIFIED by run); READY_FIX1 §5.2 (`rm -f` on an unwritable run dir stops the run with the
   record kept).

## Evidence (agent runs)

All logs in `p:docs/drafts/item4_v1/item4c_port_logs/` (READY_PORT §3). Each suite in its own
fresh clone of `d1dfa3f` + the 8 files, own `TMPDIR`, private tmpfs over `/dev/shm`, at most 3
lanes, SIGINT reset to default. Every lane log header lists the 8 sha256; all equal the landing
list.

| Suite | Result | Log |
|---|---|---|
| `tests/test_item4c_history_binding.py --baseline-rev d1dfa3f --prefix-src <s12m>` | gates 47/47; red-on-base/prefix 33/33; mutants 35/35 | `item4c.txt` |
| `tests/test_item4b_input_binding.py` | 34/34; mutants 30/30 | `item4b.txt` |
| `tests/test_item4_step2_reach.py` | 80/80 | `reach.txt` |
| `tests/test_step2_worker_c2.py` | 10/10; mutants 10/10 | `c2.txt` |
| `tests/test_step2_launcher_c1.py` | 18/18; mutants 14/14 | `c1.txt` |
| `scripts/diagnostics/e2e_step3_selftest.py` | 18/18 | `e2e_step3.txt` |
| `tests/test_grading_link.py` gates / `--mutants` | 62/62 / 85/85 KILLED | `gl_gates.txt`, `gl_mutants.txt` |
| `tests/test_grading_code_gates.py` | 13/13; 13/13 KILLED | `codegates.txt` |
| `tests/test_step5_old_vmap_guard.py` | 33 passed | `vmap_guard.txt` |
| `tests/test_ch14_diag_land_defaults.py` (seeded negative control) | 87/87; 9/9 | `ch14_land_seeded.txt` |
| `tests/test_selfplay_nn.py all` | 46/46; 59/59 | `selfplay_nn.txt` |
| 11 more suites (ll8, why_runner, ll6, ch14 wave1/2, ll_feature_settings, vote, flag_bind, benching, registry, prng_encoding) | all rc 0 | READY_PORT :141-151 |

24 suite runs, all rc 0. Not run by the agent: the walk-forward self-test and
`tests/phase6/wall_ab_gate.py` (real GPU and rigs). Note: `ch14_land` ran only seeded; its
unseeded red in a fresh clone comes from lane setup, not code (READY_4C :196-202; base not run
that way). No GPU, rig or fleet run. Main tree `git status` and live `optuna_studies/` equal
before and after (READY_PORT :166-169).

## Lead fresh-copy proof

Run i4c, 2026-11-30 06:59-09:07 PST, by the Alpha lead. Scripts and logs: `~/tfm_worktrees/_proof/i4c_proof_run.sh`, `i4c_wf_run.sh`, `i4c_4b_run.sh`, `i4c_4c_run.sh`; logs `~/tfm_worktrees/_proof/i4c_A_logs/` and `i4c_B_logs/` (one `CHAIN.txt` and `MANIFEST.txt` per lane).

- Phase A = fresh clone of main `d1dfa3f` + the 8 code and test files from `~/tfm_worktrees/_land_item4c_v1` (every A lane MANIFEST: `sha_match yes`). Phase B = fresh clone of `d1dfa3f` unchanged. Both ran at the same time, 4 suite lanes each, plus the walk-forward and the 4b/4c binding suites each in their own clone. Clones and TMPDIRs on the big disk; result JSON files copied into each lane's logs before cleanup (`results_kept` in every MANIFEST).
- 41 suite runs per phase, CPU only (`CUDA_VISIBLE_DEVICES=""`), SIGINT restored for selfplay.
- Walk-forward self-test: A 108 of 108, B 108 of 108.
- `tests/test_item4c_history_binding.py --baseline-rev d1dfa3f`, alone in a fresh clone (A): gates 47/47, red-on-base 33/33, mutants 35/35. B: the file does not exist on main (rc 2, expected).
- `tests/test_item4b_input_binding.py`, alone in a fresh clone: A 34/34, B 34/34.
- Root `test_prediction_generator.py` run as a script: A and B the same 12 failures (pre-existing; TODO backlog row). Its failure lines are identical in A and B.
- Every other suite: rc 0 in both phases.
- One lane artifact, stated plainly: in the shared lane clone, the 4c suite's hygiene gate `Z.no_py_under_data` failed (46/47) because other suites in that same clone write mutant `.py` files under `data/`. The same artifact hit the 4b suite in the grading proof this morning. The rerun alone in a fresh clone (above) is the result that counts.

No failure in A that is not also in B, apart from B lacking the new 4c file.

## Landing list (vs `d1dfa3f`; from READY_PORT §6, the 8 code and test files re-hashed by s12r 2026-11-30)

| File | vs d1dfa3f | sha256 |
|---|---|---|
| `full_scoring_worker.py` | modified | `4de76488600446ec880c60c793d28e7858e781a74b91ab86078acf6921ca3c9c` |
| `generate_step3_scoring_jobs.py` | modified | `c8ac82ddafb8c7cf336c23d3ddbf0fe9ecb480973c7062c4b7ab830290871e72` |
| `meta_prediction_optimizer_anti_overfit.py` | modified | `e4e14a809178aab7db09fd4aa7888417c5afbe609a0dd0378061748b0a779d70` |
| `run_step3_full_scoring.sh` | modified | `c572afd3306da4e7f0fdacdb645fc133e949fc4912f7e3348909e8a73a95cee8` |
| `tests/test_item4b_input_binding.py` | modified | `f2e8039f63ff23c4660a9b3f70cec6a4ae63af06be1659f458189e1c9ea60f4a` |
| `tests/test_item4c_history_binding.py` | new | `50d969c536fe111c40e4c4859f3721778df557aa8aa86edf6cda58e07c808715` |
| `tests/test_item4_step2_reach.py` | modified | `726145fccae4585b02a88d531c2feefbe338a6d4c414b5b037942d97700ebd0b` |
| `utils/step2_config.py` | modified | `bd1a20b8f3a5866e7ab66c6079eaf03f81c100ee4646a2792a9abfc7044ae86b` |

Plus `docs/drafts/item4_v1/` evidence: READY_ITEM4C, READY_ITEM4C_FIX1, READY_ITEM4C_PORT and 84
log files, each with its sha256 in READY_PORT §6 (READY_PORT itself is not hashed in its own list).
None of the files is in the owner-by-hand set.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` ·
`NEEDS EVIDENCE`.

Q1. **History binding.** Does 4c meet your R2 :49 ask to verify the histories Step 3 consumed on
each scoring host, the localhost retry included, and to require the current Step 3 result and its
recorded sha to match the scored file handed to Step 5? Evidence: worker one-read check,
shell reload with re-read, aggregate checks, Step 5 `check_step3_handoff`; gates G1.worker_*,
G1.stale_default_ramdisk_reloaded, G1.remote_stale_history_refused_retry_rescores,
G1.aggregate_*, G2.step5_*. Does `G2.step5_refuses_other_holdout_same_pin_chunks` close your R2
Finding 2 (same pin and NPZ, earlier labels)?

Q2. **Stop the handoff on a refused Step 3.** Is the fix-1 B1 order (record removed right after
`set -e`, before the preload, by a read-only pre-scan) sufficient? Evidence: the three G1 early-stop
gates, K.dry_run/K.off, ATTACK2 pre-scan fuzz (5,011 argv lists, 0 disagreements) and the SIGKILL
states. A kill before `:79` keeps the last good pair, untouched, as if no run started (ATTACK2 N-4).

Q3. **Compare route and the port.** Is the compare route correct: each child gets the same
`--step3-binding` and, after the hand-merged hunk, the grading link's `--record-training-input`
(probe, real lightgbm child)? Is the strict rule built as the owner ruled it (`:360-369`, before
any winner is chosen or restored; off unchanged)? The rule itself is an owner ruling, not for
re-decision.

Q4. **Off parity.** Is off parity acceptable on this basis: the G0 gates against `d1dfa3f`,
ATTACK2's whole-sidecar off comparison (only fit metrics differ, within main's run-to-run noise),
and new optional flags as the only off-visible change?

Q5. **Open items: before commit or before the first counted on run?** Single writer not enforced
(T-3, T-5, N-2); `--lottery-data` not bound (N-3); N-1 traceback; the W2 history chain not read
downstream (item 7); test gaps TG-1..TG-4. Which, if any, must close before commit of this
default-off code, and which before the first counted `--step2-apply on` run?

Q6. **Commit.** With the lead fresh-copy proof filled in above, does anything else block commit of
this set?
