# ATTACK · grading fix 6 (s17d, 2026-11-30)

Team Alpha attack agent. I did not write fix 6. Target: `/home/michael/tfm_worktrees/sub/20261129-210253-s17c_gradefix6`
(read only, HEAD `12751d0` plus uncommitted changes). I copied it to `/mnt/scratch/s17d_attack/code/` and ran everything there
(`pool_contract.py` sha256 `7631e17d...`, Step 5 `3b1aec03...`). A second copy, `/mnt/scratch/s17d_attack/code_base/`, holds
main's Step 5 file (`git show 12751d0:...`, sha256 `8cff3662...`).

What I did not do:
- I committed nothing, pushed nothing and launched nothing.
- I ran no relay, no GPU (`CUDA_VISIBLE_DEVICES=""`), no rigs and no ssh.
- I used synthetic draws only: the gate file's own fixture, with dates in 2000.
- I wrote nothing under `/dev/shm`.
- I did not write to the main tree. Its `git status --porcelain` and its `optuna_studies/` listing were the same before and
  after my runs (checked twice).
- TMPDIR and all run output stayed in `/mnt/scratch/s17d_attack/`.
- At most 2 probe processes ran at a time. Part C below is one probe that forks 3 short workers.
- I ran targeted repros only, no full suites.

This is plumbing for counted grades and the Step 5 → Step 6 binding. It is not a hit-rate result. TFM's hit rate against
`k/1000` on unseen draws is not measured here.

## Prior record

**Searches run.** These covered the main tree `/home/michael/distributed_prng_analysis` (read only). Scope:
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`

    /bin/grep -rlE "<pattern>" <scope>
    "_close_torn_line|pool_grade_torn|torn-line marker|torn line marker"   -> 0 hits
    "record-training-input|record_training_input|training_input"           -> docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md
    "grading fix 6|GRADING_FIX6|ATTACK_GRADING_FIX6"                       -> 0 hits
    "forged marker|hand-edit|hand edit"  -> 5 files. I read the hits: CHAPTER_14_AUDIT:419, CHAPTER_1:525/564/2206/2222,
        CHAPTER_2:640, CHAPTER_CORRECTIONS_REPORT:660, X-OWNER-LAND notice:65. None is about the grade file. Unrelated.
    "pool_grades"                         -> docs/exchange/to_beta/X-GRADING-LINK_R1_ALPHA_REVIEW_REQUEST_code.md
    ls logs/e2e_session/ | grep OWNER_RULING  -> OWNER_RULING_grading_link_20261128.txt,
                                                 OWNER_RULING_record_training_input_on_20261129.txt

I also read:
- the s17c READY report, §2 and §3;
- the s17b fix-5 attack report and its four repro scripts;
- `chapter_13_diagnostics.py` at `12751d0` (for the pre-existing item P1).

**Documents that decide or record the subject**

| Record | What it holds |
|---|---|
| `logs/e2e_session/OWNER_RULING_record_training_input_on_20261129.txt` (main tree, git-ignored) | 2026-11-29 21:00: Step 5 `--record-training-input` defaults to ON; off stays and writes nothing; built in fix 6 with the X1 fix |
| s17c `READY_GRADING_FIX6_20261129.md` §2, §3 | fix 6 as built; the hand-edit trade-off (§2 last paragraph) |
| s17b `ATTACK_GRADING_FIX5_20261129.md` target 1, gaps 1-3, T1-T4 | X1; the three gaps fix 6 closes; theoretical notes T1-T4 |
| `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:451` | the owner question on the default, now answered by the ruling |
| `docs/TODO_CONSOLIDATED.md:40` | grading link row: "ACTIVE. Fix 5 in a worktree; then attack, proof, Beta X-GRADING-LINK R2, landing" |

**Labels**

| Item | Label |
|---|---|
| Fix 6 X1 repair holds at every byte, including repeated crashes | NEW measurement |
| Trade-off: a bad last line with only markers after it is taken as torn | ALREADY RECORDED (READY fix 6 §2). Measured here: it hides no counted grade |
| Step 5 default on: record present and correct in every path tried; no other sidecar change | NEW measurement |
| P1: concurrent Chapter 13 runs and `.previous_diagnostics.json` (pre-existing, main `12751d0`) | NEW. Not in any record found. Not caused by fix 6 |
| T1-T4 of the fix-5 attack | ALREADY RECORDED (s17b). Not re-argued |
| CHANGES A RULING | none |

**Not searched:** the host, ser8 archives, the private repository, project files that are not in the repository.

## Target 1 · `_read_grades_ex` and `_close_torn_line` — no BREAK

**Code read.**
- The reader (`pool_contract.py:1071-1123`) takes the unnamed bad lines as torn when only bad lines and markers follow the
  first of them (`:1108`). Otherwise it raises (`:1120`).
- The closer (`:1130-1155`) makes one write, fsynced: a newline if one is needed, then one marker per torn line.
- The read, the close and the append all run under one lock (`:1205`, `:1250`).
- The grade file has one writer, `grade_sealed_ledger`. My grep over all `.py` outside `tests/` and `docs/` found no other
  caller of `_close_torn_line`, `append_records(grades…)` or `_read_grades_ex`.

**s1, exhaustive cut sweep** (`attack_fix6/a6_s1_exhaustive_cut_sweep.py.txt`; outputs `a6_s1_lane0.txt`, `a6_s1_lane1.txt`).
- The scenario is G57's: lines 1 HIT and 2 MISS are graded in cycle 1; line 3 is sealed and published before cycle 2.
- Each crash state runs a real cycle (`generate_diagnostics`, sealed), then a rerun, then a third run.
- A state passes only if all of these hold:
  - no run raises;
  - the state's bytes are kept as a prefix;
  - no line has `}{` (two grades glued together);
  - counted 3, hits 2;
  - the pins are (1 HIT) (2 MISS) (3 HIT);
  - one `first_for_key` per key;
  - no ledger line has two final grade lines;
  - the rerun and the third run add nothing;
  - the reader then reports no torn line.

| Family | States | Not clean |
|---|---|---|
| A: cycle 1 cut at **every** byte 0..1963 | 1,964 | 0 |
| B: line 2 torn at 5 points (first byte, ¼, ½, two bytes before `}`, one before); cycle 2's whole write (closing + grades) cut at **every** byte | 11,145 | 0 |
| D: repeated crashes. 800 random walks, up to 6 cuts deep, each cut into the next run's write (half of the cuts inside the closing). Includes re-closings with `more` and cuts inside them | 4,797 | 0 |
| **Total** | **17,906** | **0** |

**Control: the judge does detect X1.** I ran the same script, ⅛ of the states, on the fix-5 `pool_contract.py` (s11l, sha256
`a52e672d...`) via `GRADING_POOL_CONTRACT_PATH`. Result: **195 not clean**, all `ValueError ... line 2: bad JSON` (the X1
shape) (`a6_s1_control_fix5_pool_contract.txt`).

I patched the script after the fix-6 lane runs and before the control. The patch only records an exception from the
"full write" helper in family D instead of aborting the lane. On fix 6 no lane aborted: both lanes printed `TOTAL`. The
archived script is the patched one.

**The fix-5 repros rerun on fix 6:**
- a5_r1: 37/43/32 states, 0 not clean (`a5_r1_grade_cut_sweep_on_fix6.txt`).
- a5_r4: cycles 3 and 4 ran and counted 2; the reader found no torn line (`a5_r4_torn_closer_crash_on_fix6.txt`).

**s3 part H, the trade-off and its neighbours** (`a6_s3_hand_edit_and_concurrency.py.txt`, output `…concurrency.txt`).
Each case starts from cycle 2's clean file (3 grades counted):

| Case | Result |
|---|---|
| H1: last counted grade damaged in place (1 byte), newline kept | taken as torn; line 3 regraded; counted 3, pins clean, rerun adds nothing |
| H2: H1 plus a marker for another line after it | same as H1 |
| H3: last counted grade cut to half, newline kept | same as H1 |
| H4: a middle counted grade damaged (grades follow) | refused: `ValueError line 1: bad JSON ... must not be hand-edited` (fix-2 rule kept) |
| H5: forged marker naming a **valid** counted grade line | the grade still counts (markers skip only bad lines, `:1103`) |
| H6: middle grade damaged **and** a forged marker naming it by its sha256 | the damaged line is skipped and **regraded**; counted 3, pins clean |

So the trade-off hides no counted grade here. A grade that is lost to a damaged line is graded again from the sealed ledger,
because its ledger line no longer has a final grade.

**s3 part C, concurrency under the lock.** 60 trials started from the torn state. Each trial had 3 processes at once; 30
trials SIGKILLed one of them at a random time.
- In every trial the grade file afterwards passed the s1 judge: no lost, duplicated or mis-pinned grade.
- 42 worker errors and one "after" error came from a different file. See P1 below.

## Target 2 · Step 5 default on — no BREAK

**s2 / s2b** (`a6_s2_step5_default_probe.py.txt`, `a6_s2b_compare_sidecars_and_nn.py.txt`, outputs `.txt`). These run the
real Step 5 CLI on the fixture's scored file (41 rows). Every run goes through `e2e_step5_shim.py`, which seeds the split
and records each child's argv.

| Run (fix 6 unless noted) | Sidecars | `training_input` |
|---|---|---|
| single lightgbm, no switch | 1 | equals `record_for_file(--survivors, 41)` |
| single, `--survivors` a relative symlink | 1 | sha256 and rows equal; `file` is `link.json` (see T-a) |
| single neural_net, no switch (cwd symlink to `train_single_trial.py`) | 1 | equal |
| `--compare-models`, no switch | kept sidecar + 3 children | all 4 equal. Each child's argv has `--record-training-input on` |
| main `12751d0`, single / compare / nn | — | none (as expected) |

**Diff against main.** I compared fix 6's sidecars with main's, using main-vs-main runs to measure noise.
- Single lightgbm, single neural_net, and the compare-models kept sidecar give the same picture:
  - no key only in fix 6 beyond `data_context.training_input`;
  - no key only in main;
  - no value differs outside main's own run-to-run noise and the time and path keys;
  - `data_context` is equal once `training_input` and `timestamp` are set aside.
- In compare mode, main's own two runs differ in the winning model (`model_type`), so the noise set there is wide.

**Step 6.** Step 6 reads the same `models_dir/best_model.meta.json` that it binds (`prediction_generator.py:318`, `:1273`,
`:1550`). The binding compares the file's sha256 and row count only (`:1143`). Every default record above equals the record of
the file given. Under a record, only a file with the same bytes and row count seals. The fix-5 attack r2 rescore and
reordered cases are refused under a record, and so is fix 6's G62. I found no scored seal of a file that is not the training
input.

The s2 "compare vs main" lines in `a6_s2_step5_default_probe.txt` read `models/best_model.meta.json`, which compare mode does
not write. They compared empty objects and mean nothing. s2b redoes the check on the kept sidecar
(`models/reinforcement/best_model.meta.json`).

Two children fail in both trees, for the same reasons:
- the compare-mode catboost child fails because it needs CUDA (`CUDA error 100`);
- the neural_net child fails because it needs `train_single_trial.py` in the cwd.

These are environment issues, not fix 6.

## Target 3 · off — no BREAK

- `--record-training-input off` and `--record-training-input=off` (single): no `training_input`.
- `--compare-models --record-training-input off`: neither the kept sidecar nor any of the 3 child sidecars has one, and each
  child's argv has `--record-training-input off` (`a6_s2_step5_default_probe.txt`, `[cmp_off]`). G59 checks only the kept
  sidecar; this run also checks the children.

## Pre-existing finding (not fix 6; not a BREAK under the stopping rule)

**P1. Concurrent Chapter 13 runs can break `.previous_diagnostics.json`, and the breakage sticks.**

**How it is written and read.** `save_diagnostics` writes the file in place with `open('w')` + `json.dump`. There is no lock
and no rename (`chapter_13_diagnostics.py:1114`; main `12751d0`: `:909`). `generate_diagnostics` reads it with `json.load`
(`:335` → `:89`; main `:196`).

**What concurrent runs did:**
- s3 part C: 42 worker runs raised `JSONDecodeError` at `:89` (reading a half-written file).
- s3 part C trial 40, with no kill: the next single run raised `Extra data`.
- s4 (40 trials) and s4b (200 trials): 13 and 73 worker errors at `:89 <- :335 <- :992`. Neither left a bad file, so the
  sticky state appeared once in 300 trials.

**What the damaged state does** (s5, `a6_s5_previous_diag_sticky.txt`, the state built by hand):
- every later cycle raises `Extra data`;
- the grade file still gets its grades: line 3 is graded once and the pins are clean.

**Why it is not a fix-6 BREAK:**
- counted grades are not lost;
- the Chapter 13 diagnostics run fails until someone deletes or fixes that file;
- the code is main's and fix 6 does not touch it.

**As a prediction about hit rate:** none on counted grades. The cost is lost Chapter 13 output (diagnostics and triggers),
and so a regime-change signal could be missed while the file stays broken.

**The measurement that would settle it:** run Chapter 13 diagnostics and the orchestrator concurrently, in the same cwd, in
the real loop. This is NEW; I found it in no record. It is for the lead, as a backlog item.

## Test gaps (listed once)

1. G60 cuts the first closing and one re-closing. No gate cuts the grade append that follows a re-closing with `more`, or
   chains of more than 2 crashes. s1 families B and D do both by hand.
2. G59 checks the kept sidecar only for compare-models off. No gate checks the children's own sidecars (s2 `[cmp_off]` does).
3. G61 compares single lightgbm only. No gate compares the compare-models kept sidecar or the single neural_net sidecar with
   main (s2b does, by hand).
4. No gate runs Chapter 13 concurrently and checks the non-grade files (P1).

## Theoretical notes (recorded, not argued)

- **T-a.** The record's `file` is the name of the path given (`utils/training_input.py:38`). For a symlink it is the link's
  name. Step 6 does not compare `file` (`prediction_generator.py:1143`), so nothing changes in behaviour.
- **T-b.** With a non-default `--target-field`, `e2e_step5_shim.py` trains on a derived survivors file (`:153-156`). Under the
  new default, the record then names the derived file. A scored Step 6 on the original Step 3 file would be refused, where
  before fix 6 it sealed by row count. No current path does this: the walk-forward vote runs through its own harness, not
  Step 6 `--survivor-source scored` (`scripts/diagnostics/e2e_walk_forward.py:1185-1203`). It fails closed.
- **T-c.** Step 6 echoes the sidecar's `data_context` into its prediction output (`prediction_generator.py:365`), so that
  output gains `training_input` under the default. I found no reader of that key there (UNVERIFIED: I did not search
  readers outside the repository).
- **T-d.** Every crash state tested here is a byte prefix of the append. If a file system persisted a later block of one
  write before an earlier one, the result would not be a prefix. An example is a zero-filled first block of a 3-grade
  append: the bad first line is followed by whole grades, so the reader would raise (`:1120`) until someone edits the file
  by hand. That needs file-system behaviour outside the append-and-fsync model the code assumes.
- **T-e.** A hand-forged marker can name a damaged middle line (H6). The grade is regraded, not lost, as measured. If the
  grading data had changed in between, the regrade could differ from the first decision. That needs a hand edit.

## Runs and evidence

Scripts are kept as `.py.txt` and outputs as `.txt` in `docs/drafts/grading_v1/attack_fix6/`. The sha256 list is in
`docs/drafts/grading_v1/attack_fix6_sha256.txt`. The outputs drop the reader's expected `WARNING:` lines and blank lines;
the raw files are in `/mnt/scratch/s17d_attack/out/`.

Run command: `python <script> /mnt/scratch/s17d_attack/code /mnt/scratch/s17d_attack/work/<run>`. s1 adds `<lane> 2 400`.
s2 and s2b add `code_base` and modes. The control sets `GRADING_POOL_CONTRACT_PATH`. Every run used:
- `~/venvs/torch`;
- `CUDA_VISIBLE_DEVICES=""`;
- `PYTHONDONTWRITEBYTECODE=1`;
- `TMPDIR=/mnt/scratch/s17d_attack/tmp`.

Clean-up state:
- the work dirs stay in `/mnt/scratch/s17d_attack/work/`;
- this worktree has no `data/` and no `.py` under data/;
- the main tree's git status and `optuna_studies/` were unchanged.

**BREAK count: 0.** Target 1: 0. Target 2: 0. Target 3: 0. Pre-existing finding P1 (not fix 6): 1.

Owner landing: Michael commits and dual-pushes.
