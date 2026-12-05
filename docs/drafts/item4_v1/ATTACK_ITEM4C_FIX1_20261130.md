# ATTACK · Item 4c fix 1 · Step 3 → Step 5 history binding · 2026-11-30

Team Alpha attack agent s12q. I did not write item 4c or its fix.

**Result: 0 BREAKs.**

Code under attack: worktree `/home/michael/tfm_worktrees/sub/20261129-231417-s12o_item4cfix1` (= `/mnt/scratch/…/s12o_item4cfix1`).
It is main `12751d0` plus an uncommitted diff. I copied its 8 code and test files into a private clone,
`/home/michael/agent_lanes_20261130/s12q/code` (checked out at `12751d0`). All 8 sha256 values equal s12o's landing list
(READY_ITEM4C_FIX1 §6), which is `attack_s12q/code_under_attack_sha256.txt`. A second clone, `…/s12q/base`, holds a clean
`12751d0`. I did not use the port onto `d1dfa3f`.

What I did not do:
- Nothing was committed, pushed or launched.
- No pipeline, WATCHER, relay, rig, ssh or GPU was used. Every python run had `CUDA_VISIBLE_DEVICES=""`.
- Draws were synthetic only (suite fixtures). No real draw value was read or printed.
- Every run that could write `/dev/shm` ran inside `shmjail.sh`, a private tmpfs mounted over `/dev/shm` in a user and
  mount namespace. Inside it, the preload's `RAMDISK_BASE` also points to `<run>/_ramdisk` (suite helper `tree()`). The
  host `/dev/shm` held 0 entries after the runs.
- The main tree was only read. Its `git status` shows 4 untracked `docs/exchange/` files from other sessions; I wrote none.

Limits on load: at most 2 probes ran at a time. MemAvailable was at least 15 GiB at each start, and `/home` had 460 GB
free.

## Prior record

### 1. Searches run

Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. I searched it in this worktree,
which is main `d1dfa3f`.

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rlinE -- "<p>"` for `step3-binding`, `step3_binding`, `item 4c`, `compare.models.{0,80}(child\|refus\|fail)`, `history binding`, `strict` | SC |
| S2 | `/bin/grep -niE "4c" docs/TODO_CONSOLIDATED.md` | file |
| S3 | `ls logs/e2e_session/ \| grep -i "4c\|strict\|compare"`, then each hit read | main tree (read only) |
| S4 | Read in full: s12o `READY_ITEM4C_FIX1_20261129.md`; s12n `ATTACK_ITEM4C_20261129.md` with its repros `r1_*` and `r2_*`; the s12o diff against `12751d0` (all 5 source files) | as named |
| S5 | `/bin/grep -n "4c"` in `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md` | file |

### 2. Documents that decide, authorise, schedule or record the subject

- `docs/TODO_CONSOLIDATED.md:39`: item 4c is "not landed; lands before the first counted `on` run"
  (`OWNER_RULING_item4c_and_offon_20261129.txt`).
- `docs/TODO_CONSOLIDATED.md:40` and `logs/e2e_session/OWNER_RULING_item4c_compare_failure_20261130.txt`: 4c lands
  strict, so any failed compare child under on fails Step 5. Option 2, which fails only on a refusal and drops a model
  that crashed, is a follow-up.
- `docs/TODO_CONSOLIDATED.md:41` and Beta `X-GRADING-LINK_R2_BETA_REVIEW.md:52`: "Item 4c remains due before the
  first counted `--step2-apply on` run". Label-history hashing is item 4c.
- Beta `X-ITEM4-STEP2_R2_BETA_REVIEW.md:49` (cited by s12n and s12o): "stop the handoff on a refused Step 3".
- s12n attack: B1 and B2, T-1…T-5 and G-1…G-3. s12o READY §5 lists 4 open items: strict compare, `rm -f` on an unwritable
  dir, 3 of 4 compare children not run for real, and T-1…T-5 not touched.
- S1 `step3-binding` and `step3_binding`: no hits in SC, because the flag is not landed. `history binding`: no hits.
  `strict`: hits are about other subjects (KPI and window-anchor rulings).

### 3. Items this report raises

| Item | Label |
|---|---|
| B1 and B2 re-run on fix 1: closed | ALREADY RECORDED (s12n B1, B2; s12o §1, §2). The re-run is NEW evidence |
| Pre-scan and parse loop agree on 5,011 argv lists | NEW evidence; no defect |
| Symlink, relative-path, foreign-aggregate, pre-4c record and kill-state probes: all refused | NEW evidence; no defect |
| N-1: under on, a truncated scored file ends Step 5 with an uncaught `ijson` traceback (rc 1) | NEW note. The code is from before 4c (`iter_rows`, `check_scored_rows`, item 4) |
| N-2: if the scored file and its record are both swapped during a compare run, the children can fit different pairs | NEW consequence of ALREADY RECORDED single-writer limits (s12n T-3, T-5; READY_ITEM4C §5) |
| N-3: Step 5 `--lottery-data` is not bound | ALREADY RECORDED (s12n T-4); re-measured here |
| Strict compare failure | ALREADY RECORDED (owner ruling 2026-11-30). Not a break |
| Test gaps TG-1…TG-4 | NEW |

No item changes a ruling.

### 4. Not searched

The host, the ser8 archives, the private repository, and project files that are not in the repository.

## Target 1 · B1 and B2 closed, with near variants: no BREAK

**Code read.**
- `run_step3_full_scoring.sh` in s12o: `set -e` is at `:48`. The pre-scan runs at `:56-81` and removes the record at
  `:79`. That is before `source ramdisk_preload.sh` (`:87`), the `PYTHON_LOCAL` check and the parse loop (`:139-183`).
- `meta_prediction_optimizer_anti_overfit.py`:
  - each child gets `--step3-binding` at `:311-313`;
  - the parent fails on any failed child at `:353-361`;
  - the args dict carries the value at `:3538`;
  - the parent check `:3487` runs before the compare route `:3506`, so the parent refuses before any child is launched.

**Probes.**
- **s12n r1, unchanged**, run on the fix (`attack_s12q/r1.py.txt` → `r1_stdout.txt`):

  | Case | Step 3 rc | Old record kept | Step 5 on |
  |---|---|---|---|
  | T1 | 1 | no | rc 1, refused |
  | T1b (other holdout) | 1 | no | rc 1, refused |
  | T2 | 1 | no | rc 1, refused |
  | Control (rc 3) | 3 | no | rc 1, refused |

  On `12751d0`+s12m, s12n saw rc 0 and a model written for T1, T1b and T2.
- **s12n r2.** I made one change so it records the parent's return value: `parent_rc = mpo.main()`
  (`r2.py.txt` → `r2_stdout.txt`). The record sits in `rec/`, not beside `--survivors`. The single-model control gave
  rc 0. The compare parent returned 0, and all 4 children carry `--step3-binding`. The lightgbm child ran for real and
  gave rc 0.
- **Near variants of B1: does the pre-scan ever disagree with the real parse?** Probe `p2_prescan_fuzz.py.txt`, harness
  `p2_harness.sh.txt`, output `p2_stdout.txt`.
  - Method: the harness takes lines `:56-81` and `:139-183` of the shell under test, unchanged except that `rm` becomes
    an echo marker. It ran 11 hand cases and 5,000 random argv lists, 5,011 in all. Tokens included `--step2-apply=on`,
    a missing value, a value flag swallowing `--dry-run` or `--step2-apply`, repeated flags, `ON` and `"on "`.
  - Result: 0 disagreements, and 17 lists were real "on, not dry-run".
  - A first run reported 15 disagreements. They came from a substring bug in my harness (`apply=--step2-apply=on`
    matched `apply=on`). After the fix there were 0. The fixed script is the one kept.
  - The two loops have the same shape and the same defaults (`STEP2_APPLY="off"` `:127`, `DRY_RUN=false`). No
    environment variable feeds either loop.
- **Fix-1 gates, re-run in my clone.** `tests/test_item4c_history_binding.py --only-gates` (`suite4c_only_gates.txt`):
  41 of 41 PASS. That includes G1.preload_*, G1.python_local_*, G2.compare_*, K.* and every G0.* gate. I did not re-run
  mutants or the red-on-base rows.

## Target 2 · Step 5 trains on history bytes other than those Step 3 scored: no BREAK

**What Step 5 fits on.**
- Step 5 reads X and y only from the scored rows (`load_survivors_with_features`, `:1617-1621`, target
  `holdout_quality`).
- `--lottery-data` feeds only `len()` into `data_context.train_draws` (`:1640`, `:3568-3576`).
- The history bytes inside the fit therefore come from three places:
  - the worker's labels and features, computed from bytes it hashed and then parsed in one read
    (`full_scoring_worker.py:669-671`, `:717`, `:733`);
  - the aggregate's global features, computed from the TRAIN_HISTORY bytes it hashed (`run_step3_full_scoring.sh:502-503`,
    `:515-519`);
  - the record, which Step 5 ties to the scored file's sha256 (`utils/step2_config.py:723-768`).

**Probe.** `p3_step5_handoff.py.txt` → `p3_stdout.txt`.
- Setup: real Step 5 on (lightgbm, 1 trial, CPU). GOOD is a real on Step 3 result from r1. Run B is a second real on
  Step 3 with the **same pin and the same chunks** and holdout bytes that differ but have the same length. That way the
  4c check, not the 4b pin check, is the one under test. A first run used B with another pin and was refused by the 4b
  pin check; it is kept as `p3_first_run_stdout.txt`.

| Case | Step 5 | Refused by |
|---|---|---|
| control: GOOD pair | rc 0, trained, holdout `b5072fad614d` | — |
| train and holdout files replaced after Step 3 (same names, same length, other bytes) | rc 0, trained on GOOD's rows | not refused. Step 5 does not read these files for the fit (see N-3) |
| scored file, same rows, one value changed | rc 1 | `aggregate_sha256` |
| scored path is a **symlink** to B's file; GOOD's record beside the link | rc 1 | "rows' holdout history 3d06f2… is not the current Step 3 run's" |
| record path is a symlink to B's record | rc 1 | holdout history |
| **relative** `--survivors` (B's file) and relative `--step3-binding` (GOOD's record) | rc 1 | holdout history |
| relative paths, GOOD pair | rc 0, trained | — |
| record from before 4c (history fields removed, `aggregate_sha256` right) | rc 1 | train history ≠ None |
| record `aggregate_sha256` in upper case | rc 1 | aggregate sha |

The symlink and relative cases pass because `sidecar_path_for` does not resolve links
(`utils/step2_config.py:635-639`). The record is then compared by content (history hashes plus the scored file's
sha256), so a link on either side does not help.

## Target 3 · an aggregate mixing jobs scored on different histories: no BREAK

**Code read.**
- `check_aggregate_history` (`utils/step2_config.py:688-720`) requires:
  - one train hash and one holdout hash across jobs (`:703`);
  - each job's argument equal to its field;
  - TRAIN_HISTORY bytes equal to the train hash;
  - every row's `metadata.step2_history` equal to both hashes (`:716`).
- The 4b `check_aggregate` refuses result files that belong to no job, so the later `glob("chunk_*.json")` at `:555`
  sees only job files.

**Probe.** `p4_aggregate_mix.py.txt` → `p4_stdout.txt`. It calls the real functions on crafted inputs. 11 of 11 cases
ended as expected:
- Refused: jobs with two holdouts; jobs with two trains; one row from another holdout; a row with no history; a row that
  is not a dict; other TRAIN_HISTORY bytes; job argument ≠ job field.
- Duplicate flag: a job whose args name `--holdout-history-sha256` twice. The aggregate reads the first; the worker's
  argparse takes the last. Rows stamped with the worker's view are refused. Rows stamped with the aggregate's view
  match the aggregate, but the worker would only write those after it verified those bytes. So the mismatch fails
  closed.
- Step 5 side: rows with two holdouts and a self-consistent record (`aggregate_sha256` recomputed) → refused
  "more than one holdout history".

## Target 4 · a stale or foreign aggregate accepted: no BREAK

In P3, these were all refused:
- a foreign aggregate (B) beside GOOD's record, reached through a symlink or a relative path;
- GOOD's file with B's record;
- a pre-4c record;
- an edited scored file.

In P5 (below), an old pair left in the run dir is refused after any later kill, because its record is gone.

A self-consistent old pair copied elsewhere and named explicitly with `--step3-binding` still trains. That is s12n
T-3, the single-writer limit, ALREADY RECORDED; I did not re-argue it.

## Target 5 · compare-models children: no BREAK

**Code read.**
- The parent check (`:3487`) runs before `_s88_run_compare_models` (`:3506`). A parent that would refuse exits 1 before
  any child starts, so no child trains when the parent would refuse.
- Under on, each child gets `--step2-apply on --step2-config` and, when one was given, `--step3-binding`, the same
  value (`:308-313`).
- Children run in the parent's cwd (`:323`, no `cwd=`), so relative paths resolve the same.
- An empty `--step3-binding ""` gives the default in both the parent (`step3_binding or sidecar_path_for`, `:3325`) and
  the child (flag not passed).
- With `S88_COMPARE_MODELS_CHILD` set, the compare route is skipped and the in-process path runs after the same
  parent check.

**Probes.**
- r2 (above), and gates G2.compare_children_get_step3_binding, G2.compare_refused_child_fails_parent and
  G0.compare_off_child_fail_rc_unchanged (all PASS in `suite4c_only_gates.txt`).
- Strict failure on any child: owner ruling 2026-11-30, intended, not a break.

## Target 6 · `--step2-apply off` equals main 12751d0: no BREAK

**Code read.**
- The pre-scan only reads arguments under off (`:56-81`, removes nothing).
- Every other new path is gated on `STEP2_APPLY == on`, on a hash argument, or on Step 5 `step2_apply == 'on'`.
- `:355` fail check: off is not reached.

**Probes.**
- Suite G0.* (6 gates) and K.off_stop_keeps_old_record: PASS.
- `p6_off_sidecar.py.txt` → `p6_stdout.txt` compares a full off Step 3 run (real shell, preload and worker) on new code
  against `12751d0`, in a dir holding an earlier on record:
  - Step 3: rc 0/0, and the earlier record was kept byte-equal by both.
  - Step 5 off, run on the same input by both codes, compared on the **whole** `best_model.meta.json` (times and paths
    dropped): the only differences were `training_metrics.r2`, `train_mae` and `val_mae`.
- `p6b_off_noise.py.txt` → `p6b_stdout.txt`: two base runs differ from each other as much (r2 −0.00016 vs −0.34), and so
  do two new runs. That is fit noise; Step 5 splits without a fixed seed (`_create_splits`, `np.random.permutation`).
  No key is added or removed under off.

New flags are accepted under off: Step 5 `--step3-binding`, and the worker's `--train-history-sha256` and
`--holdout-history-sha256` (the worker refuses these without `--scorer-config-json`). Existing calls are unchanged.

## Target 7 · a crash or kill at a write leaves a half record that is later accepted: no BREAK

**Write order in an on run.**
1. Remove the record (`:79`).
2. Write the ramdisk copies and `scoring_jobs.json`.
3. The workers write result files.
4. Write `survivors_with_scores.json` (`:599`).
5. Write the record last (`:612`).

The old record is gone before step 2, so a kill at or after the removal leaves no record. A kill before `:79` leaves
the old pair, untouched and consistent, the same as if the run had never started.

**Probes.**
- `p5_real_kill.py.txt` → `p5_stdout.txt`: a real on run with other holdout bytes, started in a dir holding GOOD's pair,
  then SIGKILL to its process group at preload, jobs file, dispatch, Phase 5, and after the scored file was rewritten.
  Each time the record was gone and Step 5 on gave rc 1 without training. The no-kill control finished, wrote a new
  record, and Step 5 trained on the **new** holdout (`3d06f2…`).
- P3 kill states:
  - scored file written, no record → "binding record … missing";
  - record half-written → JSON error, refused;
  - scored file half-written, no record → rc 1;
  - an **off** run killed mid-write, so the old on record is kept (off never removes it) → rc 1, with an `ijson` traceback
    (N-1);
  - off rows finished beside an old on record → refused, "not from Step 2 config".

## Notes (not breaks)

- **N-1.** Under on, a truncated `survivors_with_scores.json` makes `check_scored_rows` raise
  `ijson.common.IncompleteJSONError` (`utils/step2_config.py:771-780` via `meta_prediction_optimizer_anti_overfit.py:3319`).
  That class is not a `ValueError` (measured: `issubclass(…, ValueError)` is False, ijson 3.4.0 yajl2_c). It is not
  caught at `:3326`, so Step 5 exits 1 with a traceback and no model, not with the `[item 4]` refusal line.
  - Fail closed. The code is from before 4c (the same `iter_rows` and `check_scored_rows` are in `12751d0`).
  - Hit-rate effect: none.
  - Possible fix, flag-free: add the `ijson` error class to the catch at `:3326`.
- **N-2.** Each compare child re-checks the pair. If the scored file **and** its record are both replaced during a
  compare run (no `--step3-binding`), one child can fit pair A and another pair B, and the winner is picked across them.
  - This needs a second writer during Step 5, the same class as s12n T-3/T-5 (READY_ITEM4C §5, single writer).
  - Measurement that would settle whether it matters: none needed until more than one writer exists.
  - Possible guard: the parent passes the record's `aggregate_sha256` to every child, and each child requires it.
- **N-3.** Step 5's `--lottery-data` and the run-dir history files are not bound (s12n T-4). P3 replaced both history
  files after Step 3, and Step 5 trained on the rows Step 3 scored. That is correct for the fit, because only
  `data_context.train_draws` (a count) comes from `--lottery-data`.
  - Hit-rate effect: none on the model. The recorded count can name a different file.
- **N-4.** A kill before `:79` keeps the last good pair. That pair still matches itself and the run did no work, so
  this is the same as "no new run". It is not a refused Step 3.

## Test gaps (listed once)

- **TG-1.** No suite gate SIGKILLs a real on Step 3 between the removal and the record write. P5 does, but it is racy
  by nature, and each case prints where it died.
- **TG-2.** No gate uses a symlink or a relative path for `--survivors` or `--step3-binding` (P3 covers both).
- **TG-3.** No gate feeds Step 5 on a truncated scored file (N-1).
- **TG-4.** The compare gates run only the lightgbm child for real (READY_ITEM4C_FIX1 §5.3).

## Evidence (`docs/drafts/item4_v1/attack_s12q/`, sha256)

| File | sha256 |
|---|---|
| `code_under_attack_sha256.txt` | `2d59e2a736736bad3b3e7d5309c4f36c320a1340ee5c19692f5f614271023aac` |
| `shmjail.sh.txt` | `79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2` |
| `r1.py.txt` | `b89ccb7c90e1f6f4cfcc65fafe4c1150bf4b30b8850dabb839f03dbf14dc38e9` |
| `r1_stdout.txt` | `ba65fb0ff4508512c4099a465d79f482507b599ff75fc8173dfa594e126cbf85` |
| `r2.py.txt` | `bdb2ff82a4c8baf840d3eb3d26d12c830a0af90a4c739f0e9d88583dce8d540f` |
| `r2_stdout.txt` | `dc4347defe5bb59140e3629d71b03d551ddb249c3599877c83305d1d0b482bbf` |
| `p2_prescan_fuzz.py.txt` | `13246c9fde0e5860b38b627e8461ef3ec031e28d1334ddf045dc95f757724b7d` |
| `p2_harness.sh.txt` | `fe530c857f24fb56bc921cd6b07920564c6e0890d40bad095e3cfff680214900` |
| `p2_stdout.txt` | `8405c60c6c408a037cb2a4212e87dfa6bc439c0581c1116b60c5f1e44a95b1a6` |
| `p3_step5_handoff.py.txt` | `c3188610de48e6fef6f031a7230cccb481b6e2640fdb0e3a2a94df63beb6c1f5` |
| `p3_stdout.txt` | `4d4d9d64da4daf16cf486c65082ee97828f4dc013e5ee533b325458514055072` |
| `p3_first_run_stdout.txt` | `c02b88d8694fdd5299fd91201b8f2b65038460df568e424ff215a5910e795932` |
| `p4_aggregate_mix.py.txt` | `cde4236bafe39686d07ebfa9429f8fe07861cf9ac9c6dd4fa13bfbb6e16a6ae6` |
| `p4_stdout.txt` | `4290aa5069ba8e19096851e64f749990ec351279cc7676ac15da51d4e5bfb191` |
| `p5_real_kill.py.txt` | `79359f129005edd4fd1e3d03acde38719a164e1cf398d6dbd61f96442743ec83` |
| `p5_stdout.txt` | `5c4bc8aa7bbd11db9c912fe0a6637624a190394a051caca19b57e17e9de2df0d` |
| `p6_off_sidecar.py.txt` | `2af9849d5475aa15a0f1ea9228cc36124793e274b98f33f01448e0c7a0af6708` |
| `p6_stdout.txt` | `3803041634287b58ff173644312101ab8ae66ecf3fe5ec5523310ca70ab6de8a` |
| `p6b_off_noise.py.txt` | `e1b90699d6153e7f08209d58dd1e14282e2fba7a2e2f6c4377c61ebcc54aa89b` |
| `p6b_stdout.txt` | `fb5bee2348b87528feea07add3550b2dd5de80bbe1afe4375714747af60a1d12` |
| `suite4c_only_gates.txt` | `6cd67cec7d0ebecb1eec1cf6996eee794b40a66614d6cf1f040b41b85fab91c9` |

**Rerun.** Use the torch venv and run from `/home/michael/agent_lanes_20261130/s12q`:

```
CUDA_VISIBLE_DEVICES="" probes/shmjail.sh python3 -B -u probes/<probe>.py code <args>
```

Args per probe:
- r1: `code out/r1`
- r2: `out/r1/t/good out/r2`
- p3 and p5: `code out/r1/t/good out/pN`
- p6: `code out/p6`
- p6b: `code out/p6`
- p4: `code out/p4`, no jail needed
- p2: `code/run_step3_full_scoring.sh out/p2 5000`

The scratch trees stay under `/home/michael/agent_lanes_20261130/s12q/out`; none is under `data/`.
