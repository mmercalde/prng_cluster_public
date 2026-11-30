# READY · grading link fix 6 (s17c, 2026-11-29/30) · attack-5 X1 and Step 5 default on

Team Alpha task agent. Worktree `/mnt/scratch/tfm_worktrees/sub/20261129-210253-s17c_gradefix6`,
HEAD `12751d0` (= main), clean at start. Nothing committed, pushed or launched. No relay run
(Beta or Gemini). CPU only (`CUDA_VISIBLE_DEVICES=""` on every python command). Synthetic draws
only (the gate fixtures, dates in 2000 and 2020). No rigs, no ssh. The main tree was read only:
`git status --porcelain` and the `optuna_studies/` listing were the same before and after
(`fix6/dev/main_status_before.txt`, `fix6/dev/main_optuna_diff.txt` is empty). Nothing was
written under `/dev/shm`. TMPDIR and all run output were outside the worktree
(`/mnt/scratch/s17c_*`). The worktree has no `data/` and no `.py` file under data/.

This is plumbing for counted grades and the Step 5 → Step 6 binding. It is not a hit-rate
result. TFM's hit rate against `k/1000` on unseen draws is not measured here.

## Prior record

**Searches run** (main tree `/home/michael/distributed_prng_analysis`, read only). Scope =
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`:

    /bin/grep -rlE "<pattern>" <scope>
    "_close_torn_line|pool_grade_torn|torn-line marker|torn line marker"  -> 0 hits
    "record-training-input|record_training_input|training_input"         -> docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md
    "grading fix 6|GRADING_FIX6"                                         -> 0 hits
    "survivor_count_only"                                                -> 0 hits
    "X1|attack-5|ATTACK_GRADING_FIX5" -> 20 files. Read with -w and a grading/torn/marker
        filter: the only X1 is docs/CHAPTER_11_AUDIT.md:303 (feature importance). Unrelated.
    ls logs/e2e_session/ | grep OWNER_RULING -> OWNER_RULING_record_training_input_on_20261129.txt

I also read the s17b attack report and its repros, the s17a port notes
(`docs/drafts/grading_v1/port_s17a/`), the s11l fix-5 report (`READY_GRADING_FIX5_20261129.md`)
and its round-2 job lists.

**Documents that decide or record the subject**

| Record | What it holds |
|---|---|
| `logs/e2e_session/OWNER_RULING_record_training_input_on_20261129.txt` (main tree, git-ignored) | 2026-11-29 21:00 PST: Step 5 `--record-training-input` defaults to ON; off stays and writes nothing; built in fix 6 (s17c) with the X1 fix |
| s17b `.../ATTACK_GRADING_FIX5_20261129.md` target 1, test gaps 1-3 | X1 (torn-line closer crash) and the three test gaps fix 6 closes |
| `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:451` | the owner question on the default (now answered by the ruling above) |
| `docs/drafts/grading_v1/READY_GRADING_FIX5_20261129.md` §5 item 1 (in this tree) | the row-count binding under the off default |
| `docs/TODO_CONSOLIDATED.md:40` | grading link row: "ACTIVE. Fix 5 in a worktree; then attack, proof, Beta X-GRADING-LINK R2, landing" |

**Labels**

| Item | Label |
|---|---|
| (a) X1 fix: closing in one write + a reader that closes a cut closing again | NEW (X1 is recorded only in the s17b attack report, which is not in the repository) |
| (b) Step 5 default on | ALREADY RECORDED (owner ruling file above). This is the build of that ruling |
| G59 changed to the new default; G60, G61, G62 new; mutants M80-M85 new | NEW |
| Expectation updates in item4, landdef and vmap-guard suites (only the new key/flag) | NEW, caused by the ruling |
| selfplay SIGINT reds under my queue | NEW harness finding (not code). See §5 |
| `test_prediction_generator.py` red | ALREADY RECORDED as red by s11l (`fix5/logs/SUMMARY.txt`: `root_pg_before rc=1`, `root_pg_after rc=1`); same 12 failures on pristine 12751d0 here |
| CHANGES A RULING | none |

Rule 8 of CLAUDE.md: this ruling changes an acceptance criterion (the Step 5 sidecar at
defaults). The ruling file is in git-ignored `logs/`. A tracked line naming it (the "Build
order (owner)" section of `docs/TODO_CONSOLIDATED.md`, or the grading row at `:40`) is not
written yet. I may not write the main tree. That line is for the lead or the owner.

**Not searched:** the host, ser8 archives, the private repository, project files that are not
in the repository.

## 1. Port carried from s17a

s17a (`/home/michael/tfm_worktrees/sub/20261129-200940-s17a_gradeport`) ported grading fix 5
onto 12751d0. The lead stopped it at 21:05, before its proof finished. I copied every file it
changed or added, byte for byte (`git -C <s17a> status --short`: 4 tracked M files, 4 new files,
and `docs/drafts/grading_v1/`). I did not use s17a's partial run logs as proof. Hashes:
`fix6/port_copy_sha256.txt`.

| File | s17a status | sha256 (s17a = copy here, before fix 6) |
|---|---|---|
| `chapter_13_diagnostics.py` | M | `ef06f9dbc21bf433e0a6e9105d3800f653d03587ff49feb5bfa17d238eb82aae` |
| `chapter_13_orchestrator.py` | M | `896045e5a53be67b66c2ed125828a3645da85a3f44fcc07f38d2045b713d7989` |
| `meta_prediction_optimizer_anti_overfit.py` | M | `27a3ad56a8a4b6f7711645d09776a0c0a90d0fa8e358b0eeaff4d6573321b5ec` |
| `prediction_generator.py` | M | `30450168f426d1906bccc1fd4cd151cde8d6795e58d510d748b169e34cdc8a99` |
| `pool_contract.py` | new | `a52e672d978d53b4275ddd5d4dc20ee8da49fbae1e5cdff52adc7a18c10ead37` |
| `tests/test_grading_code_gates.py` | new | `18d6d4fdc097bea9809d0aa91b6956cb4522be59216f14f03c0b8b63565c86f8` |
| `tests/test_grading_link.py` | new | `e43629fe8ffa74b0b550b80eeb3dfa311bb93877805516b19cfff0e2429a9721` |
| `utils/training_input.py` | new | `661fca7d5ed48064976b35defadaa4b29cd947e646846e8d64dc7d9f3109a384` |
| `docs/drafts/grading_v1/` | new | 194 files, every sha256 equal to s17a's (`diff` of both sorted sha256 lists: empty) |

## 2. Fix 6 (a): attack-5 X1, a crash inside the torn-line closing

**Measured fact (before):** `_close_torn_line` wrote and fsynced `"\n"`, then appended the marker
as a second write. A stop after the newline and before the marker's last byte left a
terminated bad line that no marker names. The reader then raised on every later read. G60 on the
s17a code: **263 of 266 cut states not recovered** (`fix6/dev/before_G60.txt`).

**Change** (`pool_contract.py`):
- `_read_grades_ex` (`pool_contract.py:1071-1123`). The unnamed bad lines are taken as torn when,
  after the first of them, only bad lines and torn-line markers follow (`:1104-1109`). `torn` then
  names that first line. `torn["more"]` lists the later ones, for example a marker cut short
  (`:1112`). A bad line with any grade after it still raises (`:1121`). That is the fix-2
  hand-edit rule.
- `_close_torn_line` (`pool_contract.py:1130-1155`). The closing is now **one write, fsynced**.
  It writes a newline only if the file does not already end with one (`:1139-1145`), then one
  marker per torn line, `torn` then `more` (`:1146-1151`). Every byte prefix of that write is a
  state the reader takes as torn again, so the next run closes it again.
- Unchanged: the marker format, the F2 `first_for_key` pin logic, fix 5's
  `_end_whole_grade_tail`, and the lock.

**Gate G60** (`tests/test_grading_link.py`, `test_G60_x1_cut_inside_torn_closer`). It uses G57's
draws with the a5_r1 family-B shape: cycle 1's last grade line is cut mid-object. The test runs
the real next cycle once to learn the closing's bytes (265 bytes: a newline and the marker for
line 2). Then it cuts at **every byte from 0 to 265**. Each of the 266 states is restored, and the
next real `generate_diagnostics` cycle and a rerun must:
- not raise, keep the state's bytes, and glue nothing;
- count 3 with 2 hits, and keep the pins (1 HIT) (2 MISS) (3 HIT);
- add nothing on the rerun, and leave a reader with no torn line.

Next, one state cut inside the marker is closed again. That re-closing names lines 2 and 3 (529
bytes), and every byte inside it is cut the same way (530 states). Last, a bad line followed by
a grade, with or without markers between, must still be refused.

Result on fix 6: 266/266 and 530/530 clean, both hand edits refused
(`fix6/dev/result_dev_G60.json.txt`). In the full run: gl_gates G60 PASS.

The attack's own repros on fix 6:
- a5_r4: cycles 3-4 and the reader run, counted 2 (`fix6/dev/a5_r4_on_fix6.txt`).
- a5_r1 sweep: families A/B/C 37/43/32 states, **0 not clean** (`fix6/dev/a5_r1_on_fix6.txt`).

**Mutants (all KILLED by G60, `fix6/logs/mut13.txt`):**

| Id | Patch | Meaning |
|---|---|---|
| M80 | `if not later:` → `if not later and n == len(lines) and tail_open:` | the reader keeps fix 2's rule |
| M81 | `for t in [torn] + list(torn.get("more") or ()):` → `for t in [torn]:` | the closer names only the first torn line |
| M82 | `later = [...]` → `later = []` | every unnamed bad line is torn, even with grades after it |

The old fix-2 mutants were kept, all KILLED by G44 (`fix6/logs/mut12.txt`):
- M50 is re-anchored to the new torn branch (`if not later:` → `if False:`), with the same meaning.
- M51 and M52 still match the source unchanged.

G44 and G57 pass (gl_gates 62/62).

**Trade-off, stated plainly:** a hand edit that appends one bad line at the very end of the
grade file, with nothing but markers after it, is now taken as torn. It is kept in the file and
named by a marker, not refused. A bad line anywhere before a grade is still refused (G44, G60).
This is the shape the attack proposed. No counted grade can hide in that tail line: a grade
there is bad JSON, so it was never counted.

## 3. Fix 6 (b): Step 5 `--record-training-input` default on (owner ruling 2026-11-29 21:00)

**Change** (`meta_prediction_optimizer_anti_overfit.py`):
- `:3451-3458`: `default='on'`; help and comment name the ruling. `off` stays and writes nothing.
- `:3527`: `args_dict['record_training_input']` (default `'on'`).
- `:3596-3600`: the record is written when the value is `on` (the default). It is still added
  after the fingerprint, so `fingerprint_hash` does not move.
- `:310-316`: the compare-models parent passes its value, **on or off**, to each child. So an off
  parent's children write nothing (a child on its own default would write the record). A direct
  caller of `_s88_run_compare_models` whose `args_dict` has no such key adds no flag. Those are
  the tests in bench, ch14 wave1/2 and flagbind, which stay unchanged and green.
- Docstrings only: `utils/training_input.py:1-14`; `prediction_generator.py:1118-1130` (binding
  case b now reads "off, or a model from before fix 6"). Step 6's logic is unchanged.

**Gates** (`tests/test_grading_link.py`):
- **G59 updated** (`test_G59_b2_step5_records_training_input`):
  - no switch = on: `training_input` equals the record of the `--survivors` file;
  - `on`: the same;
  - `off`: no `training_input`;
  - the rest of `data_context` is equal in all three (timestamp aside);
  - `--compare-models` with no switch: the kept sidecar carries the record;
  - `--compare-models --record-training-input off`: the kept sidecar has none, which proves the
    children got `off`;
  - Step 6's binding accepts the real record and refuses the 20-row foreign set.
  - On the s17a code it FAILS: "no switch (default on): training_input None"
    (`fix6/dev/before_G59.txt`).
- **G61 new** (`test_G61_default_sidecar_equals_main`, attack gap 2):
  - runs main 12751d0's Step 5 (`git show`, as `.src`) twice, and this tree's Step 5 with no
    switch once, on the same file;
  - the default sidecar must equal main's except `data_context.training_input`, which must be
    the record;
  - the same key paths at every level;
  - `data_context` equal key by key (timestamp aside);
  - every other value equal unless it differs between main's own two runs, or is a
    `training_metrics` score. The 80/20 split is unseeded (`docs/CHAPTER_6_AUDIT.md:140`). The
    measured noise is run ids, `checkpoint_path`, start/end times and 5 fit scores
    (`fix6/dev/result_dev_G61.json.txt`);
  - FAILS on the s17a code (`before_G61.txt`).
- **G62 new** (`test_G62_default_sidecar_refuses_rescored`, attack gap 3, the a5_r2 shape):
  - real Step 5 with no switch, on the scored file Step 6 reads; its sidecar's binding keys are
    put on the fixture model;
  - a same-count rescored file (3,731 feature values changed, the same seeds and 41 rows) is
    **refused** at Step 6: rc 1, `STEP 6 REFUSED`, no ledger;
  - the own file seals bound by `training_input`;
  - control: the same sidecar without `training_input` (what main or `off` writes) seals the
    rescored file by `survivor_count_only`;
  - FAILS on the s17a code: "Step 5 with no switch wrote no data_context.training_input"
    (`before_G62.txt`).

**Mutants (all KILLED, `fix6/logs/mut01.txt`, `mut14.txt`):**

| Id | Gate | Patch | Meaning |
|---|---|---|---|
| M77 | G59 | `if getattr(args, 'record_training_input', 'on') == 'on':` → `if False:` | no record when asked (re-anchored) |
| M78 | G59 | the child `cmd.extend([... args_dict["record_training_input"]])` → `pass` | children do not get the switch (re-anchored; killed by compare_off) |
| M79 | G59 | `default='on'` → `default='off'` | fix 5's default (inverted for the new default) |
| M83 | G61 | after the record, `data_context.pop('survivor_source')` | the default sidecar differs from main's beyond the new key |
| M84 | G62 | `default='on'` → `default='off'` | under the default, the rescored file seals |
| M85 | G62 | `ti = dc.get("training_input")` → `ti = None` | Step 6 ignores the record (count only) |

**Expectations updated where the new key or flag is the only reason** (each with a comment
naming the ruling):
- `tests/test_item4_step2_reach.py:665-669` `dc_core`. G1.step5_off_identical compares the base
  435a46b sidecar with the new tree's no-flag sidecar. Only `data_context.training_input` is set
  aside. item4 is green with its mutants (`fix6/logs/item4.txt`).
- `tests/test_ch14_diag_land_defaults.py`:
  - `_drop_training_input` (`:425-432`) is used by `structure()` (`:444`) and `snapshot_after`
    (`:755`): only `data_context.training_input` is set aside;
  - `_drop_record_training_input` (`:481-494`), used in `child_calls` (`:508`): only the
    `--record-training-input <v>` pair is dropped from child argv. BASE_REV 7f4505a has neither.
  - My first edit missed `structure()`. landdef_single went red on it: NN structure gates and
    the S06 row (`fix6/logs/landdef_single.txt`, 3 FAIL, all on `best_model.meta.json`
    structure). I fixed it and reran both parts: landdef_single2 87/0, landdef_compare2 30/0.
- `tests/test_step5_old_vmap_guard.py:964-982` `g_default_vs_base`. The watcher-argv compare run
  versus base 33f21ea drops the pair from the new children's argv. It also requires each new
  child to carry `--record-training-input on` (`new_children_record_training_input_on`). vmap
  33/33.
- Walk-forward W13 and the other LL-3 checks needed no change: walkforward 108/108.

## 4. Runs (full suites, no `--only`)

How they ran:
- Each suite ran in its own clone under `/mnt/scratch/s17c_lanes/<name>`: a `git clone --shared`
  of main at 12751d0, plus the 11 changed or new files.
- Each had its own `TMPDIR` and `GRADING_SELFTEST_DIR`.
- At most 4 lanes ran at once, longest first, and a lane started only with MemAvailable ≥ 4 GB
  (`fix6/bin/sched.sh.txt`, starts logged in `fix6/logs/sched.txt`).
- The walk-forward started first, after the code was final.
- The suite set: s11l's round-2 lists (item4b2 was a rerun of item4b, so it ran once), plus
  every other suite that imports or calls a changed file. I grepped tests/, scripts/ and the
  root for importers. The additions are `test_phase_8_soak.py --mode synthetic` and
  `test_task_8_4.py`, both importing `chapter_13_orchestrator`. Two importers were not run:
  `test_s95_gpu_detection.py` imports no changed file (it holds a copy of one function) and
  `test_subprocess_isolation_gpu.py` needs a GPU. The new G60-G62 mutants are in `mut13`/`mut14`.
- Which file copies each lane got: `fix6/logs/lane_files_vs_final.txt`. 35 lanes have all 11
  files equal to the final ones. 15 early lanes have every file final except
  `tests/test_ch14_diag_land_defaults.py`. No suite but the landdef suites reads that file (grep),
  and both landdef suites were rerun on the final copy. 3 lanes are pristine 12751d0 controls.
- landdef_compare (first run) was stopped by me at 07:11Z, because its copy predated the
  `structure()` fix. It was rerun as landdef_compare2.

| Suite | Command | Gates | Mutants | rc | seconds | Log |
|---|---|---|---|---|---|---|
| walkforward | `python3 scripts/diagnostics/e2e_walk_forward_selftest.py` | 108 PASS, 0 FAIL | 4 mutant lines | 0 | 6237 | `docs/drafts/grading_v1/fix6/logs/walkforward.txt` |
| landdef_compare | `python3 -B tests/test_ch14_diag_land_defaults.py --part compare --out data/ch14_land/defaults_s17c_compare` | 3 PASS before the stop |  | STOPPED by s17c (old file copy) |  | `docs/drafts/grading_v1/fix6/logs/landdef_compare.txt` |
| landdef_single | `python3 -B tests/test_ch14_diag_land_defaults.py --out data/ch14_land/defaults_s17c_single` | 84 PASS, 3 FAIL | 9 mutant lines | 1 | 6872 | `docs/drafts/grading_v1/fix6/logs/landdef_single.txt` |
| mut01 | `python3 tests/test_grading_link.py --mutants M77,M78,M79` |  | 3/3 KILLED | 0 | 1680 | `docs/drafts/grading_v1/fix6/logs/mut01.txt` |
| selfplay | `python3 -B tests/test_selfplay_nn.py all` | 40 pass, 6 fail |  | 1 | 1729 | `docs/drafts/grading_v1/fix6/logs/selfplay.txt` |
| ll7 | `python3 -B tests/test_ll7_signed_attribution.py --out data/s17c/ll7` | 26 PASS, 0 FAIL | 10 mutant lines | 0 | 1683 | `docs/drafts/grading_v1/fix6/logs/ll7.txt` |
| ll8 | `python3 tests/test_ll8_attribution_cycle.py --out data/s17c/ll8` | 53 PASS, 0 FAIL | 23 mutant lines | 0 | 1015 | `docs/drafts/grading_v1/fix6/logs/ll8.txt` |
| why | `python3 -B tests/test_why_report_runner.py --out data/w1_build/t_s17c` | 46 PASS, 0 FAIL | 11 mutant lines | 0 | 328 | `docs/drafts/grading_v1/fix6/logs/why.txt` |
| ll6 | `python3 tests/test_ll6_inference_bundle.py --out data/s17c/ll6` | 27 PASS, 0 FAIL | 13 mutant lines | 0 | 272 | `docs/drafts/grading_v1/fix6/logs/ll6.txt` |
| item4 | `python3 tests/test_item4_step2_reach.py` | 80 PASS, 0 FAIL | 27 mutant lines | 0 | 269 | `docs/drafts/grading_v1/fix6/logs/item4.txt` |
| mut02 | `python3 tests/test_grading_link.py --mutants M73,M74,M75,M76` |  | 4/4 KILLED | 0 | 161 | `docs/drafts/grading_v1/fix6/logs/mut02.txt` |
| gl_gates | `python3 tests/test_grading_link.py` | 62 pass, 0 fail |  | 0 | 347 | `docs/drafts/grading_v1/fix6/logs/gl_gates.txt` |
| mut14 | `python3 tests/test_grading_link.py --mutants M83,M84,M85` |  | 3/3 KILLED | 0 | 171 | `docs/drafts/grading_v1/fix6/logs/mut14.txt` |
| mut13 | `python3 tests/test_grading_link.py --mutants M80,M81,M82` |  | 3/3 KILLED | 0 | 86 | `docs/drafts/grading_v1/fix6/logs/mut13.txt` |
| mut03 | `python3 tests/test_grading_link.py --mutants M01,M06,M16,M19,M20,M37` |  | 6/6 KILLED | 0 | 86 | `docs/drafts/grading_v1/fix6/logs/mut03.txt` |
| mut04 | `python3 tests/test_grading_link.py --mutants M02,M07,M17,M43,M44,M45` |  | 6/6 KILLED | 0 | 76 | `docs/drafts/grading_v1/fix6/logs/mut04.txt` |
| mut05 | `python3 tests/test_grading_link.py --mutants M08,M18,M39,M40,M46,M67` |  | 6/6 KILLED | 0 | 55 | `docs/drafts/grading_v1/fix6/logs/mut05.txt` |
| mut06 | `python3 tests/test_grading_link.py --mutants M05,M15,M25,M35,M69,M70,M71,M72` |  | 8/8 KILLED | 0 | 113 | `docs/drafts/grading_v1/fix6/logs/mut06.txt` |
| ch14w1mut | `python3 tests/ch14_wave1_mutants.py --out data/ch14/mutants_s17c` | see log |  | 0 | 166 | `docs/drafts/grading_v1/fix6/logs/ch14w1mut.txt` |
| ch14w1 | `python3 -m pytest -q tests/test_ch14_diag_wave1.py --basetemp=data/ch14/pytest_tmp -p no:cacheprovider` | pytest: 37 passed, 0 failed |  | 0 | 331 | `docs/drafts/grading_v1/fix6/logs/ch14w1.txt` |
| item4b | `python3 -B tests/test_item4b_input_binding.py` | 64 PASS, 0 FAIL |  | 0 | 421 | `docs/drafts/grading_v1/fix6/logs/item4b.txt` |
| llfs | `python3 tests/test_ll_feature_settings.py --out data/s17c/llfs` | 51 PASS, 0 FAIL | 15 mutant lines | 0 | 104 | `docs/drafts/grading_v1/fix6/logs/llfs.txt` |
| harness | `python3 tests/test_e2e_vote_harness.py --out-root data/s17c/harness` | 15 PASS, 0 FAIL |  | 0 | 154 | `docs/drafts/grading_v1/fix6/logs/harness.txt` |
| vmap | `python3 -B -m pytest -q tests/test_step5_old_vmap_guard.py --basetemp=data/s17c/vmap_pt -p no:cacheprovider` | pytest: 33 passed, 0 failed |  | 0 | 158 | `docs/drafts/grading_v1/fix6/logs/vmap.txt` |
| mut09 | `python3 tests/test_grading_link.py --mutants M11,M21,M26,M31,M41,M42,M57` |  | 7/7 KILLED | 0 | 148 | `docs/drafts/grading_v1/fix6/logs/mut09.txt` |
| mut10 | `python3 tests/test_grading_link.py --mutants M12,M22,M27,M32,M47,M48,M58` |  | 7/7 KILLED | 0 | 138 | `docs/drafts/grading_v1/fix6/logs/mut10.txt` |
| mut11 | `python3 tests/test_grading_link.py --mutants M13,M23,M28,M33,M53,M54,M63` |  | 7/7 KILLED | 0 | 146 | `docs/drafts/grading_v1/fix6/logs/mut11.txt` |
| mut07 | `python3 tests/test_grading_link.py --mutants M03,M09,M29,M36,M38,M49,M68` |  | 7/7 KILLED | 0 | 86 | `docs/drafts/grading_v1/fix6/logs/mut07.txt` |
| mut12 | `python3 tests/test_grading_link.py --mutants M14,M24,M34,M50,M51,M52,M64,M65,M66` |  | 9/9 KILLED | 0 | 70 | `docs/drafts/grading_v1/fix6/logs/mut12.txt` |
| grader_mut | `python3 tests/mutate_e2e_grader.py` | see log |  | 0 | 102 | `docs/drafts/grading_v1/fix6/logs/grader_mut.txt` |
| ch14w2 | `python3 -m pytest -q tests/test_ch14_diag_wave2.py --basetemp=data/ch14/w2/pytest_tmp/wave2 -p no:cacheprovider` | pytest: 37 passed, 0 failed |  | 0 | 54 | `docs/drafts/grading_v1/fix6/logs/ch14w2.txt` |
| flagbind | `python3 -m pytest -q tests/test_flag_model_binding.py --basetemp=data/s17c/flagbind_pt -p no:cacheprovider` | pytest: 60 passed, 0 failed |  | 0 | 62 | `docs/drafts/grading_v1/fix6/logs/flagbind.txt` |
| step1 | `python3 tests/test_step1_screen.py` | 16 PASS, 0 FAIL |  | 0 | 89 | `docs/drafts/grading_v1/fix6/logs/step1.txt` |
| b1_refusal | `python3 tests/test_1b_step6_nn_refusal.py --out ABSLANE/data/s17c/1b` | 8 PASS, 0 FAIL |  | 0 | 51 | `docs/drafts/grading_v1/fix6/logs/b1_refusal.txt` |
| ch14w2mut | `python3 tests/ch14_wave2_mutants.py --out data/ch14/w2/mutants_s17c` | see log |  | 0 | 43 | `docs/drafts/grading_v1/fix6/logs/ch14w2mut.txt` |
| codegates | `python3 tests/test_grading_code_gates.py --out data/s17c/codegates` | see log | 1 mutant lines | 0 | 37 | `docs/drafts/grading_v1/fix6/logs/codegates.txt` |
| ordering | `python3 tests/test_e2e_vote_ordering.py --out-root data/s17c/ordering` | 6 PASS, 0 FAIL |  | 0 | 37 | `docs/drafts/grading_v1/fix6/logs/ordering.txt` |
| ll5 | `python3 tests/test_e2e_vote_ll5.py --out-root data/s17c/ll5` | 3 PASS, 0 FAIL |  | 0 | 33 | `docs/drafts/grading_v1/fix6/logs/ll5.txt` |
| benchmut | `python3 -B tests/bench_switch_mutants.py --out data/bench_switch/mutants` | 1 PASS, 0 FAIL |  | 0 | 40 | `docs/drafts/grading_v1/fix6/logs/benchmut.txt` |
| bench | `python3 -B -m pytest -q tests/test_benching_switch.py --basetemp=data/bench_switch/pt -p no:cacheprovider` | pytest: 30 passed, 0 failed |  | 0 | 18 | `docs/drafts/grading_v1/fix6/logs/bench.txt` |
| mut08 | `python3 tests/test_grading_link.py --mutants M04,M10,M30,M55,M56,M59,M60,M61,M62` |  | 9/9 KILLED | 0 | 22 | `docs/drafts/grading_v1/fix6/logs/mut08.txt` |
| soak8 | `python3 test_phase_8_soak.py --mode synthetic` | 11 pass, 0 fail |  | 0 | 0 | `docs/drafts/grading_v1/fix6/logs/soak8.txt` |
| task84 | `python3 test_task_8_4.py` | see log |  | 0 | 0 | `docs/drafts/grading_v1/fix6/logs/task84.txt` |
| registry | `python3 -B tests/test_registry_ll_register.py` | pytest: 9 passed, 0 failed |  | 0 | 2 | `docs/drafts/grading_v1/fix6/logs/registry.txt` |
| c2 | `python3 tests/test_step2_worker_c2.py` | 10 PASS, 0 FAIL |  | 0 | 1 | `docs/drafts/grading_v1/fix6/logs/c2.txt` |
| root_pg | `python3 test_prediction_generator.py` | see log |  | 1 | 3 | `docs/drafts/grading_v1/fix6/logs/root_pg.txt` |
| landdef_compare2 | `python3 -B tests/test_ch14_diag_land_defaults.py --part compare --out data/ch14_land/defaults_s17c_compare` | 30 PASS, 0 FAIL | 2 mutant lines | 0 | 2672 | `docs/drafts/grading_v1/fix6/logs/landdef_compare2.txt` |
| landdef_single2 | `python3 -B tests/test_ch14_diag_land_defaults.py --out data/ch14_land/defaults_s17c_single` | 87 PASS, 0 FAIL | 9 mutant lines | 0 | 1578 | `docs/drafts/grading_v1/fix6/logs/landdef_single2.txt` |
| selfplay2 | `python3 -B tests/test_selfplay_nn.py all` | 40 pass, 6 fail |  | 1 | 824 | `docs/drafts/grading_v1/fix6/logs/selfplay2.txt` |
| selfplay3 | `python3 -B tests/test_selfplay_nn.py all   (SIGINT reset to default: sigdfl.py.txt)` | 46 pass, 0 fail |  | 0 | 805 | `docs/drafts/grading_v1/fix6/logs/selfplay3.txt` |
| selfplay_pristine_queue | `python3 -B tests/test_selfplay_nn.py all   (PRISTINE 12751d0, through the queue)` | 40 pass, 6 fail |  | 1 | 701 | `docs/drafts/grading_v1/fix6/logs/selfplay_pristine_queue.txt` |
| selfplay_pristine_ign | `python3 -B tests/test_selfplay_nn.py all   (PRISTINE 12751d0, started directly)` | 46 pass, 0 fail |  | 0 | 803 | `docs/drafts/grading_v1/fix6/logs/selfplay_pristine_ign.txt` |
| root_pg_pristine | `python3 test_prediction_generator.py   (PRISTINE 12751d0)` | see log |  | 1 | 3 | `docs/drafts/grading_v1/fix6/logs/root_pg_pristine.txt` |

Totals: 85/85 grading-link mutants KILLED (M01-M85, 14 groups). gl_gates 62/62. Final suite
set: the 46 in the job list, with landdef_single2, landdef_compare2 and selfplay3 counted in
place of the first runs. The pristine controls are not counted. **45 of 46 green. 1 red:
root_pg, which was red before this change.** selfplay3 is green only with SIGINT restored
(§5).

## 5. Red, stated plainly

1. **selfplay and selfplay2, rc 1: 6 SIGINT gates fail** (G-SIGINT-RECORD, -SNAPSHOT, -EMIT,
   -LOGWRITE, -STALE, -COUNTERS). The cause is my queue, not the code.
   - The queue starts each job with `&` from a non-interactive bash. That sets SIGINT to ignored
     in the child, and python then never sees the gates' SIGINT.
   - Measured: a probe started through the queue has `SigIgn ...1007` (SIGINT ignored); started
     directly, `...1001` (`fix6/logs/sigprobe.txt`).
   - Control 1: **pristine 12751d0 through the same queue: the same 6 gates fail**
     (`selfplay_pristine_queue.txt`).
   - Control 2: pristine started directly: 46/46.
   - The s17c lane with SIGINT reset to default (`fix6/bin/sigdfl.py.txt`): **selfplay3 46/46
     gates, 59/59 mutants killed, rc 0**.
   - s11l's runs used xargs and did not hit this.
2. **root_pg (`test_prediction_generator.py`), rc 1, 19 passed / 12 failed.** The same 12
   failures appear on pristine 12751d0 (`root_pg_pristine.txt`; diff of the failure lines is
   empty). s11l recorded it red both before and after its change. It is red before fix 6, and fix
   6 does not change it.
3. landdef_single (first run) was red from my own incomplete expectation edit (§3). Fixed and
   rerun green; the first log is kept.

Not done and open: the tracked TODO line for the ruling (Prior record, rule 8). Beta
X-GRADING-LINK R2 has not seen fix 6. Any attack on fix 6 itself should come from an agent that
did not write it.

## 6. Landing list (sha256, vs 12751d0)

| File | vs 12751d0 | sha256 | Origin |
|---|---|---|---|
| `chapter_13_diagnostics.py` | modified | `ef06f9dbc21bf433e0a6e9105d3800f653d03587ff49feb5bfa17d238eb82aae` | s17a port, unchanged |
| `chapter_13_orchestrator.py` | modified | `896045e5a53be67b66c2ed125828a3645da85a3f44fcc07f38d2045b713d7989` | s17a port, unchanged |
| `meta_prediction_optimizer_anti_overfit.py` | modified | `3b1aec034102d043395bcb17f9b9b26a4d94d28a451f22a602e0fa231faee162` | **s17a port, changed by fix 6** |
| `prediction_generator.py` | modified | `1a4510da6d822ef540b7bf8e7b9ee1c7ac899bdd723960553c260173c35e220a` | **s17a port, changed by fix 6** |
| `tests/test_ch14_diag_land_defaults.py` | modified | `56b636f502c63a0214acc5b37bb3377ac6d9517c54d962943255f97f038154ee` | **changed by fix 6** |
| `tests/test_item4_step2_reach.py` | modified | `54acd3c4b9a21530bbb454dbf896ab4d31b9feeba2fde7e52b61dedce1157cdb` | **changed by fix 6** |
| `tests/test_step5_old_vmap_guard.py` | modified | `8cc5c429f7d986d0876f38b491b5472eaafa80d13f73a6f8c94209bf4cda6e1a` | **changed by fix 6** |
| `pool_contract.py` | new | `7631e17d973dc49682c96922aebd3022cd63440ada0c3cb50bf9e8d573d657e1` | **s17a port, changed by fix 6** |
| `tests/test_grading_code_gates.py` | new | `18d6d4fdc097bea9809d0aa91b6956cb4522be59216f14f03c0b8b63565c86f8` | s17a port, unchanged |
| `tests/test_grading_link.py` | new | `3ad348c1955df99139f959291246d8c42c5ef6fa610689601a5131716e496284` | **s17a port, changed by fix 6** |
| `utils/training_input.py` | new | `df24453f22fa66bf559ec5d267b33a54567fed8d0125dc16cd5d2f375695c026` | **s17a port, changed by fix 6** |

`docs/drafts/grading_v1/` is all new against 12751d0. The 194 files carried from s17a are
unchanged, and fix 6 adds `fix6/` (evidence) and this report. Every file:

| File | sha256 |
|---|---|
| `docs/drafts/grading_v1/fix1_copyin_sha256.txt` | `9b14b2e4f51719b0a83ea202219c63b34de218ceb2d104d340a1ccc03eabaf26` |
| `docs/drafts/grading_v1/fix1_repro_before_after.txt` | `4ff91137ac4190384bb521d694d987391308e0be700c3afa5bd78538c94e3933` |
| `docs/drafts/grading_v1/fix2/attack2_after_20261128.txt` | `567d613d132cd62677d0370058727c709c27bf00380d5d9d8fc369080a2d1fe7` |
| `docs/drafts/grading_v1/fix2/attack2_before_20261128.txt` | `d18f9bd64b40f4cbb20eb9b105f1588a35c64d35248993d2f3828ed4c1933655` |
| `docs/drafts/grading_v1/fix2/chain.sh.txt` | `fba2047e449f6da1369ae42996fcaa3c6253e4d407fff02c60b1be0be04b5ce1` |
| `docs/drafts/grading_v1/fix2/fix2_copyin_sha256.txt` | `01e53fe4800160120ba2a262e01841ed97141ef9a95d00e25ac061f1e8bc26bf` |
| `docs/drafts/grading_v1/fix2/LOG_GRADING_FIX2_RUNS_20261128.txt` | `06875d40e015c8d92af15059183f201f6927fa4db57e23141500e529fa317ca9` |
| `docs/drafts/grading_v1/fix2/new_gates_before_20261128.txt` | `8a2d11a21b53db7d7b322ca66fb950f5581484f5117ba209b27b408424e6679f` |
| `docs/drafts/grading_v1/fix3/chain1.sh.txt` | `e0b2add66e46592ea4d7d0e59f25373fc3d7a943b07a715f3cf52bdc3eba1768` |
| `docs/drafts/grading_v1/fix3/chain2.sh.txt` | `dce62c866d0537a1cb87008392380104916a26fed7bbc8f9b8b1aa060169d49b` |
| `docs/drafts/grading_v1/fix3/chain3.sh.txt` | `01a4bc1fe386cb96ab3d713286ed67cb7d515f4efcb5afd7cb205971a74d8030` |
| `docs/drafts/grading_v1/fix3/fix3_before_after.txt` | `a0433cf29828f2e0e7647152acc98687505ae877d40fbea284ba544f12e605db` |
| `docs/drafts/grading_v1/fix3/LOG_GRADING_FIX3_RUNS_20261128.txt` | `efcaf0296e50423763c6687d57857e4953858c88e0b93d2632c06f66a385d507` |
| `docs/drafts/grading_v1/fix4/c01_grading_code_gates.log` | `4b2171c9143c02a5d47421849d032629e553826d1b4cf744b3e9282f48ab88c6` |
| `docs/drafts/grading_v1/fix4/c02_step1_screen_full.log` | `4c88e43e4349d9dfe0db6b1c6d700cd1e721b6824f36989137eaac0a6ca3881d` |
| `docs/drafts/grading_v1/fix4/c03_1b_step6_nn_refusal.log` | `87e3d16139e183b3eea09f3859a82c621a85d32815cf22eae2f6f369afaecfa2` |
| `docs/drafts/grading_v1/fix4/c03b_1b_step6_nn_refusal_abs_out.log` | `fa7f1ec0a3c51500740e5a02500bb2121a5095e60a662c7c07b12fb04c001fd7` |
| `docs/drafts/grading_v1/fix4/c04_item4_step2_reach.log` | `6e72c15e5dcf6c1baf09b7d235fc3167ffe4faeeb522bfe0269a8bc8f6ca2f0f` |
| `docs/drafts/grading_v1/fix4/c05_e2e_vote_harness.log` | `2e2cad0281c86a045731c3d2b964add7c80f2043d976986bca2ded3fe9c358b2` |
| `docs/drafts/grading_v1/fix4/c06_e2e_vote_ordering.log` | `22778ec502cd17df9372a1f8d9bd0c1852da0eb706e5dc33a45f090ff307c9b6` |
| `docs/drafts/grading_v1/fix4/c07_e2e_vote_ll5.log` | `07dad8b02feccf5f96525211867433b1666f16555167500bd0efe7ed230a0b3c` |
| `docs/drafts/grading_v1/fix4/c08_ll6_inference_bundle.log` | `63aef15bd111a3316e20c6bc665bcbbdf24174ee0fee2874b16725e2f072fbb0` |
| `docs/drafts/grading_v1/fix4/c09_ll7_signed_attribution.log` | `eb90b0587ca9dd10ce415d33ee87115fa0e8e77d8cb0f6771bb02e53af7c277e` |
| `docs/drafts/grading_v1/fix4/c10_ll8_attribution_cycle.log` | `b54dc023e504a7357b51e4413bf8a02b109e30364829e8c286d48c00d69e3d63` |
| `docs/drafts/grading_v1/fix4/c11_ll_feature_settings.log` | `88732bd3ee14e75a6263f53d7f434266ebd20c6933a2bd01c3bc9bacb2b255bb` |
| `docs/drafts/grading_v1/fix4/c12_registry_ll_register.log` | `20de4ff50cfd94ada73402ae34dacc73cbe0c7239f02298466ae4ba0a64c4c8e` |
| `docs/drafts/grading_v1/fix4/c13_selfplay_nn_all.log` | `411a98dd163929f8165a3f9d32c132e6b274c91fc45f3bc0110b617205d40895` |
| `docs/drafts/grading_v1/fix4/c14_e2e_walk_forward_selftest.log` | `f05a8adb446ef21969d42e6b8e5fa7edf617215652ca09ce1faea4ddd354c180` |
| `docs/drafts/grading_v1/fix4/chain1.sh.txt` | `9413554269282dbaa41af8a1e7b4d812f2ae7d0cc6eb2467e36b5a0a6b281920` |
| `docs/drafts/grading_v1/fix4/chain2.sh.txt` | `ddd1a1892055d5d386bfda3bf7912239e75c47af00d5584b0f3bfa68c7053722` |
| `docs/drafts/grading_v1/fix4/f01_grading_link_gates.log` | `9d3132a4a4715866d52468be45d047b00ec83e34083ba35bb5543e5824eac916` |
| `docs/drafts/grading_v1/fix4/f02_grading_link_mutants.log` | `213a96e8cb25fe6ad1df67d770a57fd91433f194ca301438207b99717140efab` |
| `docs/drafts/grading_v1/fix4/f03_grading_code_gates.log` | `888c13cf487c862a8b60c5ef51c4a82a954e7d4a516882778292cc343381d640` |
| `docs/drafts/grading_v1/fix4/fix4_copyin_sha256.txt` | `6b7f292a2cd16e5183aed5ff555ab15fba4a824d0691c066682d5ccd64e3a8a9` |
| `docs/drafts/grading_v1/fix4/g30_tmpdir_before_after_20261129.txt` | `c786452da2cb80f2060c60587acf6325c1fffc7c511dcb3bfebd3186635fa438` |
| `docs/drafts/grading_v1/fix4/m00_grading_link_gates.log` | `b0b49d3c88d365494276397445faa723d09ba8fb446154046d5cb5441d7229b5` |
| `docs/drafts/grading_v1/fix4/m01_grading_link_mutants.log` | `0f6152e2f9f55792f77a5da57e530a1ceb441051467c76f682eab4261dcc9811` |
| `docs/drafts/grading_v1/fix4/new_gates_before_20261129.txt` | `81e15cdc1fd4a7529becb412ce4f5719400de7468eb9e45becc531523e089ab9` |
| `docs/drafts/grading_v1/fix4/r08_ll6_inference_bundle.log` | `303ac624e4cee07964c2f28d7df5ffd1cb52b1cf2de5befc9befe61a807d325a` |
| `docs/drafts/grading_v1/fix4/r09_ll7_signed_attribution.log` | `e5f2cd490761821e91c6e692a2d5a2fe52e662f98f89ca314ef84e9d489f982b` |
| `docs/drafts/grading_v1/fix4/r10_ll8_attribution_cycle.log` | `c1e70e8dcc0983647b7878a4bb58178f9d74528f1328a8b09f00ec4d21d74930` |
| `docs/drafts/grading_v1/fix4/root_tests_before_after_20261129.txt` | `0f0ea464d39f1d19102d8377f0ef91023b674ca3852337da50d66cc87068a4b6` |
| `docs/drafts/grading_v1/fix4/SUMMARY1.txt` | `69411c897ae654b414cbb818e9706c62a66704c51d1ee3802cf4c3576f04b3a3` |
| `docs/drafts/grading_v1/fix4/SUMMARY2.txt` | `7f863aa49c2fbe90eb2e0e233c78cc83070c945e9387c0649153bdbafed409d3` |
| `docs/drafts/grading_v1/fix5/b1_b2_repro_before_after_20261129.txt` | `96ff3e2a8dc4f4a133e944c98ef7fe20e3b4b532fd72f270ddae59b2bda0a6d5` |
| `docs/drafts/grading_v1/fix5/fix5_copyin_sha256.txt` | `84bbb6bc78a8c3cda806663f28c813fae58b72fb43ed397101f975a810eb970d` |
| `docs/drafts/grading_v1/fix5/logs/after_G58.txt` | `5d1387246538363748cd07a6d1e8daca9963c72131447ffaf2fccaebeff74085` |
| `docs/drafts/grading_v1/fix5/logs/b1_refusal.txt` | `bc94de9b18cde4fc5d4524e4f5b9bbbb88848c1dc64f17ded429066867769eff` |
| `docs/drafts/grading_v1/fix5/logs/before_G57.txt` | `7adeea11f6074449bbbab29ac9934a61191029f17da9d91c675df733a47cd119` |
| `docs/drafts/grading_v1/fix5/logs/before_G58.txt` | `8d61da0f4e0277cd69f20ed4f94063f69744b17a3fa5b1731052be9d0df6f2ac` |
| `docs/drafts/grading_v1/fix5/logs/before_G59.txt` | `d7eeb72daea0caded5dd8076d8894fa3044b6115055687d641ec2ab655de54c9` |
| `docs/drafts/grading_v1/fix5/logs/benchb.txt` | `8e4551c841c82293edadae4c3d8c496df3c525592bb25cf1ec09885ded3932fd` |
| `docs/drafts/grading_v1/fix5/logs/benchmut.txt` | `56dc0c266d99e08a050fd599913f293e8f44a4fbd09da9c55cf6087c2500ee62` |
| `docs/drafts/grading_v1/fix5/logs/bench.txt` | `3a792cf7d7d633f09215efb2f224b698d1166039385eacb7cdb87d9c3382083b` |
| `docs/drafts/grading_v1/fix5/logs/ch14w1b.txt` | `8d82bcf417dbc142c73bda851e2220af858cdcf53c961927e1306e233389cd9b` |
| `docs/drafts/grading_v1/fix5/logs/ch14w1mut.txt` | `ba5904fb146512ed2d0ef2f8e067728168aa9a3bd61d3a044bf7761e743347c7` |
| `docs/drafts/grading_v1/fix5/logs/ch14w1.txt` | `bb53ce5133099eb996cf9446ea0225d6d97f4d1e0440f5ea8a058031ba02af71` |
| `docs/drafts/grading_v1/fix5/logs/ch14w2b.txt` | `f6d0d860d9e352f347bad7aa0eebc2098972fe120eecfc13dd2b52651bf3c392` |
| `docs/drafts/grading_v1/fix5/logs/ch14w2mut.txt` | `36ecb752f06834686652ff85f2858a458648ac9d3284f323ee71e61f09ae9404` |
| `docs/drafts/grading_v1/fix5/logs/ch14w2.txt` | `fbc8b9edfb7e6e383bc9bd928aab7e8e212278454f23fe5fd6bbad1fb8f172c3` |
| `docs/drafts/grading_v1/fix5/logs/codegates.txt` | `de3107232f5a034684db51715a3409aaf472c82b3d6ed3f91f2e3122b87fd06f` |
| `docs/drafts/grading_v1/fix5/logs/flagbindb.txt` | `76e3e803db3e78f9f573dbd5cdb4ac0a3d9195a3da3ed6694c3ad3d06cc23220` |
| `docs/drafts/grading_v1/fix5/logs/flagbind.txt` | `642a9e7a4d14f539a4a2daf38f1b0dd0888ffed978018c0d93e00fcafb8c6f47` |
| `docs/drafts/grading_v1/fix5/logs/gl_gates.txt` | `31fceb809a0fa1379d8da41370c078c159a69b87340f26bb25dcfe1c4f871530` |
| `docs/drafts/grading_v1/fix5/logs/grader_mut.txt` | `0278ac45caa4a7548a6e3f1661bb24b00b435143be3b1c2ad9e1daa569f82752` |
| `docs/drafts/grading_v1/fix5/logs/harness.txt` | `736d6ae10a3cfd21a9463c6ed78c50c62d5f1a20767e8b5108218f0ac0f0b285` |
| `docs/drafts/grading_v1/fix5/logs/item4.txt` | `4e7908fa45a1748ca228e5ade1753d1f9f7f858887c47690038a4cd80e24eca0` |
| `docs/drafts/grading_v1/fix5/logs/job2.sh.txt` | `7d8a8c5e776e25c669bcdbb36335fa13fb911b6fae4e75bd12db05d1e1fac8e9` |
| `docs/drafts/grading_v1/fix5/logs/job3.sh.txt` | `5cacb4d9ea882588a579d0c15a3c9f3736a88dc9ea50fee53d648b8f16a0593b` |
| `docs/drafts/grading_v1/fix5/logs/jobR2.sh.txt` | `93fc30b2438d7150b8b39952dc4ecccf0e7d5b4430460597afa0132377f143b5` |
| `docs/drafts/grading_v1/fix5/logs/jobR2s.sh.txt` | `a9e56193856c802e9e5ddc8d9ebb73fbe0dbf066df3016e8167f8427463cd3cb` |
| `docs/drafts/grading_v1/fix5/logs/jobs2_list.txt` | `6646190c13be612762c7b6d9181738cfeff5e13cb9ec368cb4fe9d3cc6a388ff` |
| `docs/drafts/grading_v1/fix5/logs/job.sh.txt` | `c985a89ec1ac4067ac5fb4c438a6df32460887288bdc01c0d592f576ff794120` |
| `docs/drafts/grading_v1/fix5/logs/jobs_list.txt` | `5a53eddf0c1958837ecfa570ab53e797d6732a97e465b5f23a518ccc96eb4173` |
| `docs/drafts/grading_v1/fix5/logs/jobsR2b_list.txt` | `41843016e7a7f81291dbd9e8d23f8f40e65082099d21f08a8240b3bf67364bdf` |
| `docs/drafts/grading_v1/fix5/logs/jobsR2_list.txt` | `56e738816656c4441dae932e2f9d72c2b4cf448db3e7eda27823ad540795c658` |
| `docs/drafts/grading_v1/fix5/logs/landdef_compare2.txt` | `e574cdf4e3f40b93df1cd6af86347cea3c08b7d9d21ebbc422a136c5181cfbec` |
| `docs/drafts/grading_v1/fix5/logs/landdef_compare.txt` | `1306ccfcb000e975873c78dc2ec8230a810669d0aae7f31df91564735c524bc7` |
| `docs/drafts/grading_v1/fix5/logs/landdef_single2.txt` | `7937e9d562ef3cd8bc72b9a0bc16a31ae01aa488e7447cf09116760137a7d1e0` |
| `docs/drafts/grading_v1/fix5/logs/landdef_single.txt` | `0a67185a8067d0a238307b2db6e6e3cdf576f58d764023e9d411ce80e844db71` |
| `docs/drafts/grading_v1/fix5/logs/landing.sh.txt` | `b60f725c0bddb357f3d5f5ab8b631bf4ebd044a8e15b475a1f22b8d40209d668` |
| `docs/drafts/grading_v1/fix5/logs/ll5.txt` | `34383fe767d4eb141f70a6fc9ba412908bdf26f0b1bc3c0db963ce4fd30d172c` |
| `docs/drafts/grading_v1/fix5/logs/ll6.txt` | `a31bdf90c37f7e25cb8a6390f2a8472fd76b49558b99acda7eef9d879bff5a94` |
| `docs/drafts/grading_v1/fix5/logs/ll7.txt` | `01625abb666af29adf816f477203b5bf992709c05b9f41736721c2b34070b825` |
| `docs/drafts/grading_v1/fix5/logs/ll8.txt` | `1face97fe4a6e17cdc0a6ae2134e44a40d1309a3c407c1feb383ce6baa977127` |
| `docs/drafts/grading_v1/fix5/logs/llfs.txt` | `95e96cc0545181babf8e6538d1da49da66b6e76a6ee6fe1ed17573ce52dff18f` |
| `docs/drafts/grading_v1/fix5/logs/main_head_before_r2.txt` | `0ba98d6b415724ebe28d6b8fbdd0014ad816288a0ae9530f170af09ad84b0c7a` |
| `docs/drafts/grading_v1/fix5/logs/main_optuna_after_r2.txt` | `c48ddc5840500f6d6e42217f344ae596347c75748d3f4ced3c43447c8cf11ecb` |
| `docs/drafts/grading_v1/fix5/logs/main_optuna_before_r2.txt` | `c48ddc5840500f6d6e42217f344ae596347c75748d3f4ced3c43447c8cf11ecb` |
| `docs/drafts/grading_v1/fix5/logs/main_optuna_before.txt` | `c48ddc5840500f6d6e42217f344ae596347c75748d3f4ced3c43447c8cf11ecb` |
| `docs/drafts/grading_v1/fix5/logs/main_optuna_now.txt` | `c48ddc5840500f6d6e42217f344ae596347c75748d3f4ced3c43447c8cf11ecb` |
| `docs/drafts/grading_v1/fix5/logs/main_status_after_r2.txt` | `cc697900ee2b3419d7083672f68e2243f7bcce8c0d69ddf822b0401b0c19176c` |
| `docs/drafts/grading_v1/fix5/logs/main_status_before_r2.txt` | `cc697900ee2b3419d7083672f68e2243f7bcce8c0d69ddf822b0401b0c19176c` |
| `docs/drafts/grading_v1/fix5/logs/main_status_before.txt` | `cc697900ee2b3419d7083672f68e2243f7bcce8c0d69ddf822b0401b0c19176c` |
| `docs/drafts/grading_v1/fix5/logs/main_status_before_wf2.txt` | `c7e39de66659d9c4cdbce43bc478ae448b1e36e8061ada02c45675f65e889176` |
| `docs/drafts/grading_v1/fix5/logs/main_status_now.txt` | `cc697900ee2b3419d7083672f68e2243f7bcce8c0d69ddf822b0401b0c19176c` |
| `docs/drafts/grading_v1/fix5/logs/mklane2.sh.txt` | `8da8a62a8f09b0b9a7a77b260559ab176b25fa2f7d14732a34d8dca65308e84d` |
| `docs/drafts/grading_v1/fix5/logs/mklane.sh.txt` | `d54aa0c9939119db73970134b318c4c0394e23a42feb4a36aa9f804f7f7e42a2` |
| `docs/drafts/grading_v1/fix5/logs/mut01.txt` | `ff23b97fa6120cc43fd3c439043b3dee548214b0fc639a82b4585709c66885e2` |
| `docs/drafts/grading_v1/fix5/logs/mut02.txt` | `63b1c029a8493872b0f07fc66e3330d9b12fd2b6b32b005877661fbc455cc5ec` |
| `docs/drafts/grading_v1/fix5/logs/mut03.txt` | `1242a52ce374970a95fa057e6f3bb3bb3738681d2462c716ccff4a16a1e51463` |
| `docs/drafts/grading_v1/fix5/logs/mut04.txt` | `24ee07a8649773e58e15ab604e8bc7855ad905daf0a89a82e29f1d82d0e089cd` |
| `docs/drafts/grading_v1/fix5/logs/mut05.txt` | `8418941b66924ff41dfcf2338a9f2f172ec89ceda2efd8ea57b921698e305728` |
| `docs/drafts/grading_v1/fix5/logs/mut06.txt` | `6a43f79908ae168edea56e7299760b6d8f1aa02c46737cec0b6aff20a9e2f6f1` |
| `docs/drafts/grading_v1/fix5/logs/mut07.txt` | `38fbc6ca2732327576a11fcd43958ec77311ef1f3bb29df167469acf8893f318` |
| `docs/drafts/grading_v1/fix5/logs/mut08.txt` | `0e0ff37d2f425ad0f59c6e9dbac77331c72846c4cf859ca01476ccff40ce7fac` |
| `docs/drafts/grading_v1/fix5/logs/mut09.txt` | `7b1abc68acd7040b6601a1537653060159c677c64641e748ba5c39a61b49a284` |
| `docs/drafts/grading_v1/fix5/logs/mut10.txt` | `f9517e9ba141fb1f574437721828392b0a6d17a02976f087b560ce7a6fe2ab08` |
| `docs/drafts/grading_v1/fix5/logs/mut11.txt` | `9fa9575d7843e3da4d0d2d12d08e6404a179c5e2bc2a163f79c87716f41324e7` |
| `docs/drafts/grading_v1/fix5/logs/mut12.txt` | `a7c9119b3b3031114013c53f8f5475081053c98baf2d55c42f02edba8197beba` |
| `docs/drafts/grading_v1/fix5/logs/ordering.txt` | `6e71b2c3d69e2b19a1b86234d5dc08782ce3557dff6fd820324c11d65d4b9138` |
| `docs/drafts/grading_v1/fix5/logs/pristine_step2_worker_c2.txt` | `68ae9ab5f9d3205ee49f04d89d864e598eaf96f41c8d846249e94ddaabcb18eb` |
| `docs/drafts/grading_v1/fix5/logs/r2_b1_refusal.txt` | `09fb286f881f03fe2a3ba885680f0ed0599c87540976392b7eb9107980257b0e` |
| `docs/drafts/grading_v1/fix5/logs/r2_benchmut.txt` | `24fb68f170a458acb7c69063c6aa09dcc5221447e96f33dbfcc4124ffedc033e` |
| `docs/drafts/grading_v1/fix5/logs/r2_bench.txt` | `77eaabca4dca3a90e54ea025f573f3c6a34ed4a6f872c77ae33b54851a78b9fc` |
| `docs/drafts/grading_v1/fix5/logs/r2_c2.txt` | `11707a6f7891d79443ff191f0f10cb1c08fc8737cf710566bcd097846921e954` |
| `docs/drafts/grading_v1/fix5/logs/r2_ch14w1mut.txt` | `c87c25348c5f5820229be2fa25aac72a3a52b3f3d2fd241d4d5a6eda5efec595` |
| `docs/drafts/grading_v1/fix5/logs/r2_ch14w1.txt` | `c7304f4ceefb00c476fa9a8205de849c01bdaf3b0d6108d574c8e3e3a44e829e` |
| `docs/drafts/grading_v1/fix5/logs/r2_ch14w2mut.txt` | `d841fbf7ae518152a38005a41403eb7ad7b5b1c016e02ee0000d3feafde5ea0b` |
| `docs/drafts/grading_v1/fix5/logs/r2_ch14w2.txt` | `ffdcc2166de39f83a2628c1472e8f4a4f5caa33ea738cd7e68fb36374734a638` |
| `docs/drafts/grading_v1/fix5/logs/r2_codegates.txt` | `25018e081b428b05d9e67a58aba4e8e123e3be024b3bfd1d076523dcb6617a35` |
| `docs/drafts/grading_v1/fix5/logs/r2_flagbind.txt` | `b97343ac8c55e459fa4bbc65bf20e584d0f0433ea3c482473acaaad4d4b78e51` |
| `docs/drafts/grading_v1/fix5/logs/r2_gl_gates.txt` | `1122861e51339be4c5fd722de9e0c1992b4ce78f0d4dc26474625ffe67a18ada` |
| `docs/drafts/grading_v1/fix5/logs/r2_grader_mut.txt` | `d9e97ffc337114d9dadb264445f4866c0345f88b35a744f7704e2283a3da9ff5` |
| `docs/drafts/grading_v1/fix5/logs/r2_harness.txt` | `b71bd4454bd28fe6c775cbf4338267a33768f814503aac216362f6eb824e594c` |
| `docs/drafts/grading_v1/fix5/logs/r2_item4b2.txt` | `4cdbbaed727b8e50268d789492f9f9f12c17b88b31fa6a25403e83d4157a2f16` |
| `docs/drafts/grading_v1/fix5/logs/r2_item4b.txt` | `9c4b895988ae539e72302326e20664b7a974e5601699be08e7d496c31bab52a1` |
| `docs/drafts/grading_v1/fix5/logs/r2_item4.txt` | `0be458bb3fd8d181855e81bb1cefbfcc8e9595dcfa219a13ab4e332881513d4f` |
| `docs/drafts/grading_v1/fix5/logs/r2_landdef_compare.txt` | `9ff444308500db44264eef1b0a4729212d1bb1534cfcc6b72afba57db39db425` |
| `docs/drafts/grading_v1/fix5/logs/r2_landdef_single.txt` | `0068676775a07beb143d0ce7acb33da5fbd4e8111b4e2d83656f1de08c46f7f8` |
| `docs/drafts/grading_v1/fix5/logs/r2_ll5.txt` | `063ac994d730a355c2c6f9dfd5be2a03f10a466e6a891ddbea275e110f66d7f1` |
| `docs/drafts/grading_v1/fix5/logs/r2_ll6.txt` | `e1ba428728b688352f8ba74081b8a55e8a49bf55302a6be081fc4e0439cef636` |
| `docs/drafts/grading_v1/fix5/logs/r2_ll7.txt` | `af30774aa52e4196bdf27faf4f95890f094c8baa5b1cd9bdbf9ef8b74990fd2f` |
| `docs/drafts/grading_v1/fix5/logs/r2_ll8.txt` | `11320978a611e795d640894a9cbd13c02f234ea4d92a466ef83ebf6738a66f41` |
| `docs/drafts/grading_v1/fix5/logs/r2_llfs.txt` | `732bd976d393d9d97d2e52b7cdacb73cc476029b9efa61e607bfc51dc2b3a0e3` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut01.txt` | `224d2d6c0ee597a6e702a74edab9fe639e55ab3e97bf033134b7e5932b7a299f` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut02.txt` | `86ba28f2752a7004b1ff19e227afd1a5d50aff68f8a2c17a27a62dff7ec57c15` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut03.txt` | `5f9e51bc8e3ed4de0cc8d2f2d38a918f9b428a3ab82e9bbf8ffc4fd707ecb711` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut04.txt` | `98845f06928e2716301ffa9a9aadb2522e1a387c844d70c90236a726f90ca90d` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut05.txt` | `81f9033940b08c9201b9ae27a1f6f59015acaed59db7ffc8a377d06d1effdac0` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut06.txt` | `a09cc4d3309dd370730f34764616faf741d2659987c00dded80b4e0215bddc96` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut07.txt` | `1750eea854729bf236d5e0daba3c43b7a6a06dc66d7e6da71cf217ffbbc6abfa` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut08.txt` | `b1a64caedabc6f8ff14942885e59cad4944492149c8b7e160699703fe50447db` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut09.txt` | `92436b674da968e789ae71fbe9a867a879877f6cdeb17d439c654e78229e2a5e` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut10.txt` | `388f370a3f5fbce1ab99f530a145e90a7a0eb8e08eca73aab8a8e4a29f30574f` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut11.txt` | `14eddd92f58ac787f7b2c805d882d09ea0ef3606be2ca4c5c1ac20dc24f7251c` |
| `docs/drafts/grading_v1/fix5/logs/r2_mut12.txt` | `cbc2be8aae4adb781ff203c87998c49531bdc8fd3c53b4fd5a6d8ac0c76db679` |
| `docs/drafts/grading_v1/fix5/logs/r2_ordering.txt` | `ff25aa4615fdc4f6697e6f97f2476ee8b597983957d8613015351303fe2ab4ec` |
| `docs/drafts/grading_v1/fix5/logs/r2_registry.txt` | `c9d642a25111539b9690b662b2a1adefe59386669f8a2d7baba367632506a53c` |
| `docs/drafts/grading_v1/fix5/logs/r2_root_pg.txt` | `684d9107a53455df1b8174703ef04017c258597cf30c602416df59af26cc247b` |
| `docs/drafts/grading_v1/fix5/logs/r2_selfplay.txt` | `258b5e3be0e9f1dd864211a2e1723874b5b9e564ebe7789d70b8eab17b4256fa` |
| `docs/drafts/grading_v1/fix5/logs/r2_step1.txt` | `aad818b649b6fb9cb2f4183d18bf511344514002b9465809fc32447474af83ba` |
| `docs/drafts/grading_v1/fix5/logs/r2_vmap.txt` | `c7554b7edee81874f63b57e350aa24a4df4c5b525ea5298bf4c2b9a301f5621e` |
| `docs/drafts/grading_v1/fix5/logs/r2_walkforward2.txt` | `fa2433a18a8cd63e872b756cb58259ebc990ef3eeaa1f42990bacbbdff0f3d3d` |
| `docs/drafts/grading_v1/fix5/logs/r2_walkforward.txt` | `bc8dccae181b231c229cb203ddfcb79371d1f5505dadb931362f774410bd8de1` |
| `docs/drafts/grading_v1/fix5/logs/r2_why.txt` | `2c1fa3f410b4f5e87188c0e3547985549224a87ca014e83039fa8ce93c24a009` |
| `docs/drafts/grading_v1/fix5/logs/registry.txt` | `c682d6794e9b1ba6b72458b1c6b0e7f06149c90c7e5c95f2e3a5c251ec3fa985` |
| `docs/drafts/grading_v1/fix5/logs/root_pg_after.txt` | `0ad80d6d5be66a3112e29f394e99cb42249196c17272c6fce4eff3c58483a8cd` |
| `docs/drafts/grading_v1/fix5/logs/root_pg_before.txt` | `3bd84229e3238123bbb2bbec4985ce40519c3483afd309dab7a0757cd5705b06` |
| `docs/drafts/grading_v1/fix5/logs/runlane.sh.txt` | `6cfc911b9851c35a42f4dcc931075aa59fd3d8391dfa0109130580bb978f516c` |
| `docs/drafts/grading_v1/fix5/logs/selfplay.txt` | `13e6de5c39a822860fc3ad00da01810ad2118c12341618207af8373d6f7cfb73` |
| `docs/drafts/grading_v1/fix5/logs/shm_before.txt` | `1553369d5db1e37c49c013494234c15697404472b82d8d5ee2ba109fb74e8c29` |
| `docs/drafts/grading_v1/fix5/logs/step1.txt` | `825e95bb9e15989d6b9ecd49d7810a1888cceca278d5d57baba0d77a01c0c757` |
| `docs/drafts/grading_v1/fix5/logs/SUMMARY.txt` | `e21bc6f78e2c6398f2a706a84173876558f705589cf67366dceecaba5602df7c` |
| `docs/drafts/grading_v1/fix5/logs/vmap.txt` | `6829cf027bc241e96e26483877f7e8d46f7a12beafe8ad14b53addc56bbc174a` |
| `docs/drafts/grading_v1/fix5/logs/walkforward2.txt` | `0a4e0e03eb76c2e1881ba8b61e9dc5d933afa536ab85203d51f65e93c40cdb67` |
| `docs/drafts/grading_v1/fix5/logs/walkforward.txt` | `41b3e7acb50748c519eca70cd771ed59f77c8a0d870594dab8b6a4750e6dc655` |
| `docs/drafts/grading_v1/fix5/logs/wf2_launch.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix5/logs/why.txt` | `8d2700969e1f03d59c8aa71f1bb97f898ef31008e58c3bf4b79fb34ab563e62f` |
| `docs/drafts/grading_v1/fix5/logs/xargs2.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix5/logs/xargsR2b.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix5/logs/xargsR2.txt` | `bd014df89ded7b06d0a83b2ff30de9ba981bdc01aaac4bbdcc54e2d6c1a188a3` |
| `docs/drafts/grading_v1/fix5/logs/xargs.txt` | `39d991ccbc162f58d326569a58835ac4718481beea8764ff853f94c1f20c1c6e` |
| `docs/drafts/grading_v1/fix5/new_gates_before_after_20261129.txt` | `3aa2933f2c1d2b1fcc347972a1d7c7b2874613212a654c8eda133b2448a02e5e` |
| `docs/drafts/grading_v1/fix5/rebase_e29271d/meta_prediction_optimizer_anti_overfit.dd49f64_based.py.txt` | `245542d528182ec0fce78515ef87f8249a17d5fd8f29c310211ad47bd7f9d11d` |
| `docs/drafts/grading_v1/fix5/rebase_e29271d/rebase_check.txt` | `20a3ec3687dfe25522d2a813a3c5a138ca5c6d9cba8c56fe29a866d2cdcd88e2` |
| `docs/drafts/grading_v1/fix5/rebase_e29271d/step5_fix5_hunks_vs_dd49f64.diff.txt` | `4d121562723a158adab4468a9694330f1da7d290bd121d309520962eaa42f623` |
| `docs/drafts/grading_v1/fix5/rebase_e29271d/step5_merged_vs_e29271d.diff.txt` | `607fe648300950139ed0a36b979136dbd809db097433fed7e78580d54c73ae3a` |
| `docs/drafts/grading_v1/fix6/bin/files.txt` | `6a47230ac723be616cdbdd1e2450124b147f33d450020960010b5d7023544ecf` |
| `docs/drafts/grading_v1/fix6/bin/job_p.sh.txt` | `d2f8feda6b905503357ba6524b2e54ef4c1d78d7e3b2420d7ab9472ac4df475a` |
| `docs/drafts/grading_v1/fix6/bin/jobs2.txt` | `81af61f2a73688f91694cad1b26288904cfa1c1041351fb2c35b4227640576ba` |
| `docs/drafts/grading_v1/fix6/bin/job.sh.txt` | `a21c68eafa510c5fef293eba4894851ca55ae9a2076e2c25d51946bbb599f699` |
| `docs/drafts/grading_v1/fix6/bin/jobs.txt` | `4a35b379ff195e19de0d5098147ede2c29bb100aa0e26906d0a200abcb944445` |
| `docs/drafts/grading_v1/fix6/bin/mklane_p.sh.txt` | `46834dfa50169e30ce3af9bd8a94d53b60fabc752f4440b1bc9699dd249f083e` |
| `docs/drafts/grading_v1/fix6/bin/mklane.sh.txt` | `5a33308f876283f850ba747427a9342ec7d22d4f1fb8e415ce3771b54ad748ca` |
| `docs/drafts/grading_v1/fix6/bin/probe_list2.txt` | `e5ea794211052aeb7cc79eadabef1b4bfb04dc44deb435cf75558b7d33b54871` |
| `docs/drafts/grading_v1/fix6/bin/probe_list.txt` | `acec37d07d83922b5986f4073582a4be4f7b5c93f32c63e88b3cda774769c8fb` |
| `docs/drafts/grading_v1/fix6/bin/runlane.sh.txt` | `ad1f116d18a2d8a2646c1029f0d6c2eee0104d25a92f29c49304a6d52e05cb10` |
| `docs/drafts/grading_v1/fix6/bin/sched2.sh.txt` | `554eacf41ce10f43458a8068b92895b14c9d1b3d76cb0c4780e5ffe6cae9ce73` |
| `docs/drafts/grading_v1/fix6/bin/sched_probe2.sh.txt` | `4f899a0d4297f9b14082f60577cab6ed90a5592d5989561dc9b97296e9549823` |
| `docs/drafts/grading_v1/fix6/bin/sched_probe.sh.txt` | `4fff212dbdf9dca04cfdafd01fcad0685222fa42a54b9715c18340aa500ba648` |
| `docs/drafts/grading_v1/fix6/bin/sched.sh.txt` | `8e8c9ddb50e533e1e06522cbe9d854b01aa53a1ed5322cb2337951487a23cd10` |
| `docs/drafts/grading_v1/fix6/bin/sigdfl.py.txt` | `45a58b69c995aeaee4ad87a45d463bc1824387366ba4cfd00762c08276070a6b` |
| `docs/drafts/grading_v1/fix6/bin/tables.py.txt` | `a5d17200e3beda99ae0f543e4a6d9ffc49096bd5a72b00049dddcaac00264b2c` |
| `docs/drafts/grading_v1/fix6/dev/a5_r1_on_fix6.txt` | `473551f6bb332c70502c5d38144141fab4181d480727bc54c2f2e26dfed2e1da` |
| `docs/drafts/grading_v1/fix6/dev/a5_r4_on_fix6.txt` | `cf4d286b2f67bbe35c99f80fd4f0acf1c3fd5c774cb2b8ec73b742016f5dd904` |
| `docs/drafts/grading_v1/fix6/dev/before_G59.txt` | `0cdee987f1923f4816f83eda05c962391b3213981cb3123820e023e23ab6c72f` |
| `docs/drafts/grading_v1/fix6/dev/before_G60.txt` | `fad8d8926f0a0c81a0d635a5e0009270f467062a55771e42e2eddb7828ba49ac` |
| `docs/drafts/grading_v1/fix6/dev/before_G61.txt` | `5deac4d10e6837ac7d9299e7d4bb6d9cb2ff07b0a8f240ad415267412911104b` |
| `docs/drafts/grading_v1/fix6/dev/before_G62.txt` | `10df6da68369ebed5189d8033c7e5a7469e5663fdd73149fa2f9ca283dd07723` |
| `docs/drafts/grading_v1/fix6/dev/dev_G44.txt` | `746591b2eb1e7be77313b8a5d74e1c4bf866aee7196b72d47d39ed2fb0c9e454` |
| `docs/drafts/grading_v1/fix6/dev/dev_G57.txt` | `7c033777c4978a86d76a713572c1c8dfbc5da03eb7055627aba778aed5f91e85` |
| `docs/drafts/grading_v1/fix6/dev/dev_G59.txt` | `a3ba9be9d062616bfe474df11094a36a5be7469f849eb3b82f734f1a7ca0c20a` |
| `docs/drafts/grading_v1/fix6/dev/dev_G60.txt` | `dbfb963be6669fa093b3dd2e42a6224b4bef4e1c040d4f00611d9f37e72394c5` |
| `docs/drafts/grading_v1/fix6/dev/dev_G61.txt` | `a8d8f4804209ff4b9758461daaa6332f017768e5b4265631c594f96bd82c1453` |
| `docs/drafts/grading_v1/fix6/dev/dev_G62.txt` | `df203d908394afe3e020d5483aa4f941e2c6d7d98a2802e3b27acc51961b70b1` |
| `docs/drafts/grading_v1/fix6/dev/main_optuna_before.txt` | `ea41e75943b39a1d8d024209a9353c10dc8136db2513ae060e3c6d2eab196710` |
| `docs/drafts/grading_v1/fix6/dev/main_optuna_diff.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/dev/main_status_before.txt` | `cc697900ee2b3419d7083672f68e2243f7bcce8c0d69ddf822b0401b0c19176c` |
| `docs/drafts/grading_v1/fix6/dev/result_before_G59.json.txt` | `e9ede48ed8b8895aa55a8c1bb0b193aa66bc8b460a2df0d8ff6c35c18f1fbb52` |
| `docs/drafts/grading_v1/fix6/dev/result_before_G60.json.txt` | `0c7d16f6b8d2764de9a0c63a17900d475d812de20c230c0c810626a63ddd909d` |
| `docs/drafts/grading_v1/fix6/dev/result_before_G61.json.txt` | `559a1916c651125b5f3d5a3a4ad60a3e097c08a20a286135865c4595515de699` |
| `docs/drafts/grading_v1/fix6/dev/result_before_G62.json.txt` | `16ce94396d82c30cde9e553c20b3ffa35636b86c5fa5cb12e138b709abfb2884` |
| `docs/drafts/grading_v1/fix6/dev/result_dev_G59.json.txt` | `2a7eee9cb4127cb241d6fd1396e93d41c66aa853bf85314e301749fa9c8d3757` |
| `docs/drafts/grading_v1/fix6/dev/result_dev_G60.json.txt` | `b9f4442df5810b5efdc4cd5e5f7897fbe885d58b7418d35db21c2b6189ebd716` |
| `docs/drafts/grading_v1/fix6/dev/result_dev_G61.json.txt` | `3c562e619b21a639c44723b0a6da340f175831966084e5e871cdd654ff1cb4dc` |
| `docs/drafts/grading_v1/fix6/dev/result_dev_G62.json.txt` | `16bb79375e381a12d10f966faeeb6cadd4f2505e92a67c5fdf5ab8e73d05e255` |
| `docs/drafts/grading_v1/fix6/logs/b1_refusal.txt` | `a99a8d046a85af0616edab060fa34df0bdcbccee9173fd3327c346e69543cb4d` |
| `docs/drafts/grading_v1/fix6/logs/benchmut.txt` | `426b590a81a9541000e88c1076a68f36deefd18d73e003c26c700d56fc0e6593` |
| `docs/drafts/grading_v1/fix6/logs/bench.txt` | `2dbf4c9bba15ac5e7d4bc257cb2a0480c8a3142a73275b508bc5796e0a7c903f` |
| `docs/drafts/grading_v1/fix6/logs/c2.txt` | `7c37cf77bebe271552a99a21df3f71cbe68da34632c47f30f660966cc8314e74` |
| `docs/drafts/grading_v1/fix6/logs/ch14w1mut.txt` | `4b5a7b5c9d202d1bfcdf353de9710628c9226aaf34771fef5725a094b9d53b11` |
| `docs/drafts/grading_v1/fix6/logs/ch14w1.txt` | `2c99c6f6fffbb7f16bcfb291f0ce713ad1430ed14dfd1e4a1f60e5924c25aefe` |
| `docs/drafts/grading_v1/fix6/logs/ch14w2mut.txt` | `eae840f23fcebe5b2c4abcf9de737060f8f0ee5c10dc08854843492057da7f1d` |
| `docs/drafts/grading_v1/fix6/logs/ch14w2.txt` | `3d56ce0769cd89c464889b06226289e4b87428d9c437ff311a40d6b335ee9cf5` |
| `docs/drafts/grading_v1/fix6/logs/codegates.txt` | `be007c7abb868fef41915df45dc785864c30b16e95353a170b5cef574f4776c8` |
| `docs/drafts/grading_v1/fix6/logs/code_sha256_at_launch.txt` | `856e2887c18323fe20b5dd46d268cb1077cf3c29b7d7762a209593754b1e4d51` |
| `docs/drafts/grading_v1/fix6/logs/code_sha256_final.txt` | `1ef28e4b8f6d91921136536c934c0ebe58009380f3d12c6abef5a848d44ccfef` |
| `docs/drafts/grading_v1/fix6/logs/flagbind.txt` | `7ac235104b9a290f610e6a04145d30d2f1a5529564cfc29882aacc99c24fc5af` |
| `docs/drafts/grading_v1/fix6/logs/gl_gates.txt` | `2ae5dc0793826df219c85348a23f7713e9e40fd4fde4be272e20d98bfc575f6e` |
| `docs/drafts/grading_v1/fix6/logs/grader_mut.txt` | `766d6d5443d31c8f5f62e555ed526636f64c01a86f0ffcbfdd8016e537b9647e` |
| `docs/drafts/grading_v1/fix6/logs/harness.txt` | `985742c0bd8b94e8c05a6f367e399846210083639763001cc31f6814f4d90482` |
| `docs/drafts/grading_v1/fix6/logs/item4b.txt` | `5ba0245c1238e9fb13e1309abfd76f99d5b5a370514f6cbfe7b867eeb1cb2d96` |
| `docs/drafts/grading_v1/fix6/logs/item4.txt` | `52bfffae547bc4ceb810a5867ecfd109a8256652fdd3fb0df9883ab5b297bbc4` |
| `docs/drafts/grading_v1/fix6/logs/landdef_compare2.txt` | `820531b663fdea47fbb61bff3540c46555afe04dee5b915eaa53b6aa36178b77` |
| `docs/drafts/grading_v1/fix6/logs/landdef_compare.txt` | `2940a89bccc7f6bd1dfe213d898fa54464b0a529aa9eef17067119df18c41759` |
| `docs/drafts/grading_v1/fix6/logs/landdef_single2.txt` | `0c0b4298d2631e878cea172f2ee9dc8b238b57d5453004ffb2eb55a7ec0918cb` |
| `docs/drafts/grading_v1/fix6/logs/landdef_single.txt` | `d619bcdad86a37341c4c918c16fcbc6e220945aad8b7a6bbbbb260fc982dc858` |
| `docs/drafts/grading_v1/fix6/logs/lane_files_vs_final.txt` | `09827fd19f1d54e591818fe297e2cb4520cee8a4198c8c05684aeeb87a6b4e24` |
| `docs/drafts/grading_v1/fix6/logs/ll5.txt` | `5fa616a77ccd6861d8ae2cd5f6fbf31e10a3fca53bff7b974673cf96046d3a80` |
| `docs/drafts/grading_v1/fix6/logs/ll6.txt` | `30a2de1c3297967b28d99e7724f3b6fc6f886520c57218a439e88e0a9812e605` |
| `docs/drafts/grading_v1/fix6/logs/ll7.txt` | `609150dfeea7a0e9dd1c6da88a473584b7ec0a54fe723ec5a6d5572ca8ed3e49` |
| `docs/drafts/grading_v1/fix6/logs/ll8.txt` | `6954bedadf2d47cee25324771c341b84f4937196c14ceff33b3372286cacd60d` |
| `docs/drafts/grading_v1/fix6/logs/llfs.txt` | `c7e36032f4adb1440d79c03f398791fcd4b7441c6810cae908d74d5d75f792b0` |
| `docs/drafts/grading_v1/fix6/logs/mklane_b1_refusal.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_benchmut.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_bench.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_c2.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_ch14w1mut.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_ch14w1.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_ch14w2mut.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_ch14w2.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_codegates.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_flagbind.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_gl_gates.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_grader_mut.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_harness.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_item4b.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_item4.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_landdef_compare2.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_landdef_compare.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_landdef_single2.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_landdef_single.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_ll5.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_ll6.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_ll7.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_ll8.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_llfs.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut01.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut02.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut03.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut04.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut05.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut06.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut07.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut08.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut09.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut10.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut11.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut12.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut13.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_mut14.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_ordering.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_registry.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_root_pg_pristine.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_root_pg.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_selfplay2.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_selfplay3.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_selfplay_pristine_ign.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_selfplay_pristine_queue.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_selfplay.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_sigprobe.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_soak8.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_step1.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_task84.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_vmap.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_walkforward.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mklane_why.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/mut01.txt` | `0ecbe530fe0b6f66b496a70f22a81d8b9ab38126c9cd0e5de21cb31658dfab19` |
| `docs/drafts/grading_v1/fix6/logs/mut02.txt` | `ff1aa4d8543a1d76df09f225c8bf317c92b0f748335c5e721bc735a4c0d28a2d` |
| `docs/drafts/grading_v1/fix6/logs/mut03.txt` | `d876ca823e165ffab428b13907987ec165aabef60c7a5bdac5262e8f5f83a239` |
| `docs/drafts/grading_v1/fix6/logs/mut04.txt` | `16d9bd736603c986fee3e10513a9b91c835a18e5059bfd7b846049133d6f3910` |
| `docs/drafts/grading_v1/fix6/logs/mut05.txt` | `63adae719e573bce2098b7ee0f86b6281378fb9da4e45d9bb8315aaa69ffee91` |
| `docs/drafts/grading_v1/fix6/logs/mut06.txt` | `c750a5d7ea1ec36a02ff42d75f0c4f50cad748b84e142cbeff04c447d7dd1811` |
| `docs/drafts/grading_v1/fix6/logs/mut07.txt` | `6fb6a1900212019febe568c3895e9f067d31fe2987518723219fdd62663cfcc7` |
| `docs/drafts/grading_v1/fix6/logs/mut08.txt` | `dea7e3df52daf64b4c9921c544e81f087da572f4fe804890d136ba23ea9f0cc1` |
| `docs/drafts/grading_v1/fix6/logs/mut09.txt` | `5aa474c6a32edc0a6771dd0147065e895cccaafbc52894a57fb8a4a223506e96` |
| `docs/drafts/grading_v1/fix6/logs/mut10.txt` | `e256db19df39f5e24a500b64846db946f49508eb0a7acbd90b81a67cc654fcd0` |
| `docs/drafts/grading_v1/fix6/logs/mut11.txt` | `e6f8209b2a56de1d991e8e3756498ce1f90499d9556b69637dac9609c4d5406c` |
| `docs/drafts/grading_v1/fix6/logs/mut12.txt` | `4c639a29c70fd21bd6d6206887c1b224084a015603100d2cfac343988d20f477` |
| `docs/drafts/grading_v1/fix6/logs/mut13.txt` | `a1e8d301a9cca9f7561582506fd449c2541f28394ecda066b40d77012f825ef9` |
| `docs/drafts/grading_v1/fix6/logs/mut14.txt` | `705ff26ae7135acc3e9387fd07686da175466c0dc1097f8830d14d93f2f2c5d1` |
| `docs/drafts/grading_v1/fix6/logs/ordering.txt` | `cda6f3b102b4df0d3bfe8cc7f7ede0c2cbd8f8f3c2d51d4080ea2ca28314eb4a` |
| `docs/drafts/grading_v1/fix6/logs/registry.txt` | `263c5ddb37101b8a58bc1a75810da56e77d360f28ca6143224a5322acfdddfb9` |
| `docs/drafts/grading_v1/fix6/logs/root_pg_pristine.txt` | `0f09d970e1f7b12e9b758bf55cd845d867c8e0fd71ed8380791de08f8884a917` |
| `docs/drafts/grading_v1/fix6/logs/root_pg.txt` | `ce182d71f3d5884b1261c1f8672633f6147d95ebaefd9d09ddcdb6a97269eaaa` |
| `docs/drafts/grading_v1/fix6/logs/sched2.txt` | `1c75a543205bf28cb4b1c06d2b90f0d2b49d0cf3248a843c73026693e2dc12e9` |
| `docs/drafts/grading_v1/fix6/logs/sched_probe2.txt` | `a697ea6bac03e72239b118f1511eed48ba0a786fd86f571611746cc415d3e858` |
| `docs/drafts/grading_v1/fix6/logs/sched_probe.txt` | `05caf4061783e0cb3ca58e0de289cce86951f09cc2d219d058f7cd4cb30e09ad` |
| `docs/drafts/grading_v1/fix6/logs/sched_stdout.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `docs/drafts/grading_v1/fix6/logs/sched.txt` | `6acacd1335e4a0456799df5d22aed5feac6a69d0a47b577c5b2965b1a050af42` |
| `docs/drafts/grading_v1/fix6/logs/selfplay2.txt` | `3927543bb9389f4340bd588744150b42319872d1b29f59e3d370b2cd43bd95ff` |
| `docs/drafts/grading_v1/fix6/logs/selfplay3.txt` | `7e1bb8b14e531e7478c5a39ce8b7ccd4e0b6c2ca3d945f466557b4156ef0338c` |
| `docs/drafts/grading_v1/fix6/logs/selfplay_pristine_ign.txt` | `a4f064310e1f929aedada7e04971e5c240db97a47dd944989013f64d1e6db12a` |
| `docs/drafts/grading_v1/fix6/logs/selfplay_pristine_queue.txt` | `9baa238c5ee214db039be59433c12d776fb9fb729c3454b80a1040d180732eaa` |
| `docs/drafts/grading_v1/fix6/logs/selfplay.txt` | `5d2c0f9390340ae877e836fddd111716474878fc1e15340a7b748424eda96650` |
| `docs/drafts/grading_v1/fix6/logs/sigprobe.txt` | `a645296f0daaa6d2959ad5150e33ee2b9570e1488caf7d2e0da605b56cfc4bba` |
| `docs/drafts/grading_v1/fix6/logs/soak8.txt` | `352a5ce033beeaf1a40f21790ffda226dca1825ade0b6f25690e4e72498c4e4f` |
| `docs/drafts/grading_v1/fix6/logs/step1.txt` | `b6058776ba2d6af71da0597fca80d9b3e8fc74f647aaf6046d21ec1ab5ca2aee` |
| `docs/drafts/grading_v1/fix6/logs/SUMMARY.txt` | `4f78ab2f79044114b8d635f24c542f3e8653b13e6932768d9cc0bd285e9ac926` |
| `docs/drafts/grading_v1/fix6/logs/task84.txt` | `9421c139e36cd691950db92b50b915fec162ffdeac0d2c900bbadf8616d781c6` |
| `docs/drafts/grading_v1/fix6/logs/vmap.txt` | `fd35a67765a658620f6fde957de313f624b15d92a99ed9a0c56c6da22c5a020c` |
| `docs/drafts/grading_v1/fix6/logs/walkforward.txt` | `6073989efd9c1de049eb9f8e57399bc5f86a50485417d701b93202da2e27504b` |
| `docs/drafts/grading_v1/fix6/logs/why.txt` | `f3a7efe4d3ee580c9ebce8510a276d507176b98f5c4015b1c329bd2411f8dd07` |
| `docs/drafts/grading_v1/fix6/port_copy_sha256.txt` | `25660ab5d4bb668cc91542dad2b9e2675b3f674d670ce3177d39097779c5c4b3` |
| `docs/drafts/grading_v1/LOG_GRADING_FIX1_RUNS_20261128.txt` | `30dfa0c46cb01e60e5f6c414eb1228e689530d19636ff0e4a7177659db19ae5b` |
| `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt` | `5be2db064210ed65da92df22a18741fa602dc8932151af8343ece2b787cbea12` |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_CODE_GATES_20261128.txt` | `21f953ad07bc986cd8c5a3b99c883721a0132759dc4a272ab2e30c290df4d951` |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_GATES_20261128.txt` | `99b2053d062dcb03bdfcbed3e435112740ab8f113a1d92bf4a4fab6c4e1d8aac` |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_MUTANTS_20261128.txt` | `8cda56bdef8244c81deea516b50d354da6224d1536df80cc161a0961eaa6d421` |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_SUITES_20261128.txt` | `4decf1259b453debbb73aaecc02be2fe9ccb88b65023f0fa101a555c2de20caa` |
| `docs/drafts/grading_v1/LOG_GRADING_TESTS_UNPATCHED_20261128.txt` | `1f58750fd68600589aee347b5ecb1c73142f12ab662c1cf2999952d6d69ef350` |
| `docs/drafts/grading_v1/port_s17a/step5_port_vs_12751d0.diff.txt` | `a349850305fdb420f65a47bf1882ecf5bdd599575058418779850940f4ed5785` |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md` | `5b5b1521e2b2bbf11001746805e0433d252c806b181d98e5dee7160ff29697b6` |
| `docs/drafts/grading_v1/READY_GRADING_FIX1_20261128.md` | `382eed761180265662f7c47ce2c4583f0736866293fb22ca58342c96d1fd2363` |
| `docs/drafts/grading_v1/READY_GRADING_FIX2_20261128.md` | `fd7d6f0fb046b0b68fc5543a87f1b4c6ad2f1fe664d7d950b794424d648000a7` |
| `docs/drafts/grading_v1/READY_GRADING_FIX3_20261128.md` | `fab8b268ccc6147701da590026ba8e4f3e82809ed869b687999cdeb352958328` |
| `docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md` | `39ead1a8104ea49a2f8c63cf9f2e841d5f9582b6fcac783610789d908418839c` |
| `docs/drafts/grading_v1/READY_GRADING_FIX5_20261129.md` | `c3c5cbedc45d0ae4a215dd383cc5ff0627be344ba5b167ab639ab1ca7d432a97` |
| `docs/drafts/grading_v1/READY_GRADING_SYNC_20261128.md` | `a839e380c1692450cedf72e37ee42d4a1a65ded8f794cfca14e9c64466ef2d58` |
| `docs/drafts/grading_v1/READY_GRADING_TESTS_20261128.md` | `4a5d1d6213281d48d7c3438d0ef509f77dd29ba674a34b56ce862346c69341a5` |
| `docs/drafts/grading_v1/READY_GRADING_FIX6_20261129.md` | this file |
