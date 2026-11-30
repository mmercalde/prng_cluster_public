# READY · grading link fix 5 (s11l, 2026-11-29) · attack 3, B1 and B2

Team Alpha task agent. Worktree `/mnt/scratch/tfm_worktrees/sub/20261129-124707-s11l_gradefix5b`,
HEAD `dd49f64` (main `4135951`, item 4 landed, plus one docs-only commit). Nothing committed,
pushed or launched. No relay run. CPU only (`CUDA_VISIBLE_DEVICES=""`), synthetic draws only
(dates in 2000 and 2020, seeded), no rigs, no ssh. The main tree was read only. Nothing was
written under `/dev/shm`. TMPDIR and all run output: `/mnt/scratch/s11l_*` (outside the tree).

This restarts s11k, which was killed at 12:32 when VM101 shut down and wrote no report. I read
s11k's diff and reused its B1 approach and the shape of its G57-G59 gates after checking each
line myself. Every gate and mutant below was run by me. Where I differ from s11k: B2 binds on the
scored **file's sha256 and row count**, not on a hash of normalised rows (no float or Decimal
normalisation to get wrong), and the record lives in a 40-line module.

**Main moved during this task.** At 16:50 main went `dd49f64` → `877cf60` → `e29271d` (item 4b,
which edits `meta_prediction_optimizer_anti_overfit.py`, 14 lines in `_item4_step2_check`). My
Step 5 change was a 3-way merge onto `e29271d`'s file with no conflict
(`fix5/rebase_e29271d/rebase_check.txt`: the merged file is exactly `e29271d` plus my four hunks,
and exactly my dd49f64-based file plus 4b's hunk). **The worktree's
`meta_prediction_optimizer_anti_overfit.py` is now the merged file** (land it on `e29271d`; its
`git diff` against this worktree's HEAD `dd49f64` also shows 4b's hunk). No other file in the set
is touched by 4b. Every suite was run twice: round 1 on `dd49f64` + fix 5, round 2 on `e29271d` +
fix 5 (merged Step 5), plus item 4b's new `tests/test_item4b_input_binding.py` and
`tests/test_step2_worker_c2.py`.

## Prior record

**Searches run** (main tree `/home/michael/distributed_prng_analysis`, read only), each over
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`:

    /bin/grep -rliE "<pattern>" <scope above>
    patterns: "pool_grades|grade file"  "torn"  "training_input|training input"  "survivor_count"
              "survivor_source"  "foreign"  "record-training-input|record_training_input"  "data_context"

Hits read in context. `torn` hits outside the grading link are KPI governance and the Step 1
credit WAL. `training input` hits are Chapter 14 (NN input gradients), another subject.
`survivor_count` / `data_context` hits are Step 5 sidecar descriptions (Chapter 6, 10-13) and KPI
work; they describe the field, they do not decide this subject. `record-training-input`: 0 hits.

**Documents that decide or record the subject**

| Record | What it holds |
|---|---|
| `/home/michael/tfm_worktrees/sub/20261129-082858-s11j_gradeattack3/docs/drafts/grading_v1/ATTACK3_GRADING_20261129.md` | B1 and B2, the two breaks fixed here; N1-N8 notes |
| `docs/exchange/from_beta/X-GRADING-LINK_R1_BETA_REVIEW.md:45` (finding 3) | Step 6 scored rows and the model "can come from a different generation"; the request for a refusal |
| `docs/exchange/from_beta/X-GRADING-LINK_R1_BETA_REVIEW.md:56` | the same torn shape for the ledger: "an unterminated final line containing a complete JSON object is accepted" |
| `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md:45` | the item 4 scored-input identity gap (ALREADY RECORDED there) |
| `docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md` §1 F2, F6 | fix 4: torn ledger/receipt tails closed (`close_open_tail`); F6 Step 2 stamp check |
| `docs/drafts/grading_v1/READY_GRADING_FIX2_20261128.md:128-136` | n1: a bad-JSON torn last grade line is skipped, closed and marked |
| `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:892, 1243` | the sidecar's `data_context.survivor_source` (incl. `survivor_count`) as Step 5 writes it |
| `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt:1` | earliest sealed pool per draw counts (the F2 pin protected here) |
| main commit `e29271d` (item 4b, landed 2026-11-29 during this task) | edits `meta_prediction_optimizer_anti_overfit.py` `_item4_step2_check`; pins the Step 2 suites' base to `435a46b` |

**Labels**

| Item | Label |
|---|---|
| B1 fix: a whole grade line with no newline is ended before the next append | NEW fix of attack-3 B1 (a variant of ALREADY RECORDED n1, `READY_GRADING_FIX2:128-136`) |
| B2 fix: Step 6 scored rows bound to the model's training input, Step 2 on or off | NEW fix of attack-3 B2, the residual of ALREADY RECORDED Beta R1 finding 3 |
| Step 5 `--record-training-input off|on` (default off) | NEW switch, default = today's sidecar |
| Step 6 now refuses a scored run whose sidecar records no training input at all | NEW refusal (only test fixtures lacked the field; every Step 5 since v3.1 writes it). See §4 |
| `test_step2_worker_c2` G-F5-HEAD-RED red on pristine `dd49f64` | pre-existing, not this change; ALREADY fixed in main `e29271d` (item 4b commit message: "Step 2 suites use fixed base 435a46b"). Status only, §5 item 4 |
| Main moved to `e29271d` during the task; Step 5 rebased | NEW (process fact). §0 header, §5 item 5 |
| CHANGES A RULING | none |

**Not searched:** the host, ser8 archives, the private repository, and project files outside the
repository (e.g. `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`).

This work is plumbing for counted grades. It is not a hit-rate result. TFM's hit rate against
`k/1000` on untouched draws is UNAVAILABLE here.

## 0. Setup (copy-in)

`docs/drafts/grading_v1/fix5/fix5_copyin_sha256.txt`: the fix-4 grading set from
`/home/michael/tfm_worktrees/sub/20261129-041025-s11i_gradefix4`, as listed in
`READY_GRADING_FIX4_20261129.md` §5: **63/63 OK, 0 FAILED**, plus that report.

The task said to copy every changed or new file of s11i. s11i is based on `435a46b`, before item 4
landed. Its item 4 files are byte-identical to this HEAD (12 files and `docs/drafts/item4_v1/`, 54
files), except one: **`tests/test_item4_step2_reach.py` was NOT copied.** Main's copy is newer
(item-4 fix 2, Beta X-ITEM4-STEP2 R1 finding 2, `redirect_preload`); s11i's would revert landed
code. Both sha256 are in the copy-in file.

## 1. What changed

### B1 · a grade line cut after its `}` (attack-3 B1)

- `pool_contract.py:1132` `_end_whole_grade_tail(path)`: if the grade file's last line has no
  final newline, append one bare `\n` (flush + fsync). Nothing is rewritten. Returns the line
  number ended.
- `pool_contract.py:1225-1228`: inside `grade_sealed_ledger`, under the grade-file lock, only when
  writing and only when `_read_grades_ex` found **no** torn line (so the reader already accepted
  that last line as a whole grade). A bad-JSON torn tail still takes the fix-2 path
  (`_close_torn_line`, marker). Runs before `append_records`, so the next grade starts on its own
  line.
- The return value gains `grade_tail_closed` (`:1239`); Chapter 13 reports it in
  `sealed_grading.grade_tail_closed` (`chapter_13_diagnostics.py:291`).
- Dry run (`write=False`): nothing is touched, the cut grade is still read and counted.
- Effect: the cut grade, its `first_for_key` pin and every later grade are kept; no `}{`; no
  hand edit needed.

### B2 · Step 6 scored rows bound to the model's training input (attack-3 B2)

- New `utils/training_input.py`: `SCHEMA = "tfm.step5.training_input.v1"`, `file_sha256`,
  `record_for_file(path, rows) -> {schema, file, file_sha256, rows}`.
- Step 5 (`meta_prediction_optimizer_anti_overfit.py`): `--record-training-input off|on`, default
  **off** (`:3452`; line numbers are the merged file). On: `data_context.training_input = record_for_file(args.survivors,
  len(optimizer.X))` (`:3594-3596`), added after the fingerprint is computed, so `fingerprint_hash`
  and every other key are unchanged. `--compare-models` passes the switch to each child (`:313-314`,
  `:3523`), so the kept sidecar carries it. Off adds no flag and no key.
- Step 6 (`prediction_generator.py:1118` `_w2_training_input_binding`, called at `:1233` from
  `_w2_input_identity`, which gets `scored_path=args.survivors_scored` at `:1549`). For
  `--survivor-source scored`, Step 2 on **or off**:
  - a. sidecar has `training_input`: the scored file's sha256 **and** its row count must equal the
    record. Else `STEP 6 REFUSED`, rc 1, nothing sealed.
  - b. no `training_input` (today's default sidecar): `data_context.survivor_source.survivor_count`
    must equal the row count. Else refused. If equal, the seal records `binding:
    "survivor_count_only"`, the file sha256, the sidecar's `file_path` and whether it matches, and
    a warning is printed. A path mismatch alone does not refuse (a copied file is legal).
  - c. neither: refused.
  - The fix-4 F6 checks (Step 2 stamp vs `data_context.step2`, label end) are unchanged and still
    run first; G54 still covers the on case.
  - The binding is written into each seal: `w2_input.training_input_binding`.

### Test changes that move an expectation

- `tests/test_grading_link.py` F6 fixture (`:1532-1541`): the fixture sidecar now carries
  `data_context.survivor_source` (file, resolved path, `survivor_count` = the 41 rows it was fit on),
  as every real Step 5 writes it. Without it Step 6 now refuses (rule c). No other expectation moved.
- `tests/test_grading_code_gates.py:383, 396-399`: the S2 fixture's hand-built sidecar gains
  `training_input = record_for_file(sv, len(X))` for the file the fixture model was fit on.
- New gates G57, G58, G59 and mutants M70-M79 (below). No existing gate or mutant was removed or
  weakened.

## 2. Before / after on both repros

Repro scripts run unchanged (copied from s11j `attack3/*.py.txt`, sha256 match). Full text:
`docs/drafts/grading_v1/fix5/b1_b2_repro_before_after_20261129.txt`. "Before" = main `dd49f64` +
the fix-4 set; "after" = main `dd49f64` + fix 5.

| Repro | Before (fix 4) | After (fix 5) |
|---|---|---|
| `a3_r1` torn grade line | cycle 2 writes one line with `}{`; cycle 3 and the reader raise `ValueError ... bad JSON (Extra data ...)`; both counted grades and the pin lost | cycle 2: 2 lines, no `}{`; cycle 3 runs: due `GRADED_MISS`, `graded=2 hits=1`; reader fine |
| `a3_r3` foreign scored set, Step 2 off | own rc 0 sealed 1; **foreign (20 rows) rc 0 sealed 1** | own rc 0 sealed 1; **foreign rc 1, `STEP 6 REFUSED`, nothing sealed** |

The attack's sidecar shape (today's `survivor_source.survivor_count` 41 at `/elsewhere/...`) is
bound by rule b; its 20-row foreign set is refused on the count.

## 3. Gates and mutants

New gates (`tests/test_grading_link.py`). Before/after:
`docs/drafts/grading_v1/fix5/new_gates_before_after_20261129.txt`.

| Gate | What it proves | On fix-4 code | On fix 5 |
|---|---|---|---|
| G57 (`:2741`) | through the real `generate_diagnostics` path: a grade cut after `}`; dry run writes nothing and counts 2; the next cycle ends the line, appends on a new line, no `}{`, no torn marker, pins `(1 HIT) (2 MISS) (3 HIT)`, counted 3 hits 2, `grade_tail_closed == 2`; rerun adds nothing | FAIL `[G57] the new grade was glued onto the cut line ('}{')` | PASS |
| G58 (`:2855`) | Step 6 CLI, Step 2 off: the attack's 20-row foreign set refused under today's sidecar (count 41) and under a `training_input` sidecar; a same-count file with one feature changed refused under `training_input`; a sidecar recording nothing refused; the own 41 rows seal under both shapes with the binding and the file sha256 in `w2_input` | FAIL `[G58] foreign20_today_sidecar: rc 0, ledger 1` | PASS |
| G59 (`:2940`) | Step 5's real CLI: no switch and `off` write no `training_input`; `on` writes `{schema, file, file_sha256, rows: 41}` and the rest of `data_context` equals off (fingerprint unchanged); `--compare-models on` carries it to the kept sidecar; Step 6's binding accepts that real record and refuses the foreign set | FAIL `[G59] Step 5 off: rc 2` (switch unknown) | PASS |

New mutants, each against its gate, all **KILLED** (`mut01`, `mut02`, `mut06` logs):

| Mutant | Kind | Weakening |
|---|---|---|
| M70 | PCSRC → G57 | the whole cut grade is not ended (next grade glued on) |
| M71 | PCSRC → G57 | ended with the torn closer (the grade line turns bad) |
| M72 | PCSRC → G57 | the reader treats a whole cut grade as torn (grade and pin dropped) |
| M73 | SRC → G58 | Step 6 does not bind rows to the training input |
| M74 | SRC → G58 | `training_input` checked on row count only (sha256 ignored) |
| M75 | SRC → G58 | today's sidecar: `survivor_count` not compared |
| M76 | SRC → G58 | a sidecar recording no training input is accepted |
| M77 | MPOSRC → G59 | Step 5 does not record `training_input` when asked |
| M78 | MPOSRC → G59 | compare-models does not pass the switch to its children |
| M79 | MPOSRC → G59 | Step 5 records `training_input` by default |

## 4. Runs

Full suites, no `--only`. Each suite ran in its own clone (`git clone --shared` of the main repo,
read only, fix-5 files overlaid; `/mnt/scratch/s11l_lanes/<name>`; scripts `fix5/logs/mklane*.sh.txt`,
`job*.sh.txt`), with its own TMPDIR and its own `GRADING_SELFTEST_DIR`, 10-11 side by side, longest
first. `test_grading_link.py --mutants` ran as 12 parallel batches covering all 79 mutants. Every
suite that imports or calls a changed file (`pool_contract.py`, `prediction_generator.py`,
`chapter_13_diagnostics.py`, `meta_prediction_optimizer_anti_overfit.py`, `utils/training_input.py`;
found by `/bin/grep -rlE` over `tests/ scripts/diagnostics/ *.py`) was run. Logs (`.txt`):
`docs/drafts/grading_v1/fix5/logs/`.

R1 = `dd49f64` + fix 5. R2 = `e29271d` (current main) + fix 5 with the merged Step 5. Log names
are `fix5/logs/<name>.txt` (R2 names start `r2_`).

| Suite | R1 `dd49f64` | R2 `e29271d` (landing base) |
|---|---|---|
| `tests/test_grading_link.py` (`gl_gates`) | **59/59 gates**, rc 0 | **59/59**, rc 0 |
| `tests/test_grading_link.py --mutants`, 12 parallel batches (`mut01`-`mut12`) | **79/79 KILLED**, 0 survived, 0 not run; rc 0 ×12 | **79/79 KILLED**; rc 0 ×12 |
| `tests/test_grading_code_gates.py --out data/s11l/codegates` | ALL PASS, ALL MUTANTS KILLED, rc 0 | same, rc 0 |
| `tests/test_step1_screen.py` | 16/16 gates, 15/15 mutants, rc 0 | same, rc 0 |
| `tests/test_1b_step6_nn_refusal.py --out <abs>` | 8/8, 9/9, sentinel PASS, rc 0 | same, rc 0 |
| `tests/test_item4_step2_reach.py` | 79/80, rc 1: G9.c2 = `test_step2_worker_c2` G-F5-HEAD-RED, also red on **pristine** `dd49f64` (`pristine_step2_worker_c2`) | **80/80**, rc 0 (item 4b pinned the c2 base to `435a46b`) |
| `tests/test_step2_worker_c2.py` (R2 only, item 4b changed it) | — | 10/10 gates, 10/10 mutants, rc 0 |
| `tests/test_item4b_input_binding.py` (R2 only, new in item 4b; calls Step 5) | — | 34/34 gates, 30/30 mutants, rc 0 (`r2_item4b2`; first try `r2_item4b` was killed by the signal named below) |
| `pytest tests/test_step5_old_vmap_guard.py` | 33 passed, rc 0 | 33 passed, rc 0 |
| `tests/test_e2e_vote_harness.py` | 15/15, 17/17, rc 0 | same, rc 0 |
| `tests/test_e2e_vote_ordering.py` | 6/6, 3/3, rc 0 | same, rc 0 |
| `tests/test_e2e_vote_ll5.py` (imports Step 6) | 3/3, 3/3, rc 0 | same, rc 0 |
| `tests/test_ll6_inference_bundle.py` | 14/14, 13/13, rc 0 | same, rc 0 |
| `tests/test_ll7_signed_attribution.py` | 16/16, 10/10, rc 0 | same, rc 0 |
| `tests/test_ll8_attribution_cycle.py` | 30/30, 23/23, rc 0 | same, rc 0 |
| `tests/test_ll_feature_settings.py` | 51/51, 15/15, rc 0 | same, rc 0 |
| `tests/test_registry_ll_register.py` (Step 6 argv) | 9/9, rc 0 | same, rc 0 |
| `tests/test_selfplay_nn.py all` | 46/46 gates, 59/59 mutants, 0 skipped, rc 0 | same, rc 0 |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | first run 107/108 (W7, see note a); rerun `walkforward2` **108/108**, rc 0 | first run stopped by its own memory guard at start (note b); rerun `r2_walkforward2` **108/108**, rc 0 |
| `pytest tests/test_ch14_diag_wave1.py` | 37 passed, rc 0 (`ch14w1b`; note c) | 37 passed, rc 0 |
| `tests/ch14_wave1_mutants.py` | 25/25 killed, rc 0 | same, rc 0 |
| `pytest tests/test_ch14_diag_wave2.py` | 37 passed, rc 0 (`ch14w2b`) | same, rc 0 |
| `tests/ch14_wave2_mutants.py` | 36/36 killed, rc 0 | same, rc 0 |
| `pytest tests/test_benching_switch.py` | 30 passed, rc 0 (`benchb`) | same, rc 0 |
| `tests/bench_switch_mutants.py` | 21/21 ok, rc 0 | same, rc 0 |
| `pytest tests/test_flag_model_binding.py` | 60 passed, rc 0 (`flagbindb`) | same, rc 0 |
| `tests/test_why_report_runner.py` | 35/35, 11/11, sentinel PASS, rc 0 | same, rc 0 |
| `tests/test_ch14_diag_land_defaults.py` (single) | first run 85/86 (note d); rerun `landdef_single2` **87/87**, 9/9 mutants, rc 0 | **87/87**, 9/9, rc 0 |
| same, `--part compare` | first run stopped by me (note d); rerun `landdef_compare2` **30/30**, 2/2 mutants, rc 0 | **30/30**, 2/2, rc 0 |
| `tests/mutate_e2e_grader.py` | 117/117 killed and credited, rc 0 | same, rc 0 |
| root `test_prediction_generator.py` | 19 pass / 12 fail, rc 1, **same lines on the fix-4 tree** (`root_pg_before`); as recorded in fix 4 | 19 / 12, rc 1, same lines |

Notes.
- a. W7 is "main tree git status unchanged". During R1 another session ran Beta relay round
  X-ITEM4-STEP2 R2 in the main tree (`main_status_before.txt` vs `main_status_now.txt`:
  `LEDGER.md`, two `X-ITEM4-STEP2_R2_*` files, `logs/beta_relay/X-ITEM4-STEP2_R2.log`). No
  `__pycache__` in the lane or new in main. The rerun, with the main tree quiet, passed W7.
- b. `GUARD STOP ... MemAvailable 1980 MiB < floor 2048 MiB` with 10 suites starting at once. The
  guard signalled its process group, which was the runner's group, so it also ended the first
  item 4b run and stopped the runner launching jobs. The remaining R2 jobs were relaunched with one
  session each (`setsid`, `jobR2s.sh.txt`), 7 side by side.
- c. The first R1 runs of the four pytest suites errored at setup (`FileNotFoundError` on
  `--basetemp`): pytest does not make its parents and a fresh clone has no `data/`. Rerun with the
  parents made; R2 made them from the start.
- d. `BOUNDARY.negative_control_has_a_sibling_file`: the suite overwrites an existing old file
  under `data/` outside `--out` to prove its boundary gate turns red. A fresh clone's `data/` is
  empty. Reruns (and all of R2) put one old non-empty file at `data/s11l_negctl/sibling.txt`. I
  stopped the first compare run after two of its runs (both rc 0) because it would hit the same
  red.
- Not run: `test_s95_gpu_detection.py`, `test_subprocess_isolation_gpu.py` (import Step 5, need a
  GPU; this task is CPU only).

Main tree, read only throughout: `optuna_studies/` listing unchanged in both rounds
(`main_optuna_*`); its git status changed only by the other session (note a) and by Michael's
commits `877cf60`, `e29271d`; unchanged during R2 (`main_status_before_r2.txt` /
`main_status_after_r2.txt`). `/dev/shm/prng` listing unchanged (`shm_before.txt`).

## 5. Open items (for Michael)

1. **Default binding is a row count.** With Step 5's default (`--record-training-input off`), Step 6
   binds scored rows by `survivor_count` only. A same-count foreign file passes (marked
   `survivor_count_only` in the seal, with its sha256, so it can be found later). Turning the switch
   on in the Step 5 launcher/WATCHER manifest binds by file sha256. Whether to make `on` the
   default is your call; it changes the sidecar (one added key).
2. **Rule c is a new refusal.** A scored Step 6 run whose sidecar has neither `training_input` nor
   `survivor_source.survivor_count` now stops. Every Step 5 since v3.1 writes the count
   (`compute_data_context`, `meta_prediction_optimizer_anti_overfit.py:596-600`); only hand-built
   test sidecars lacked it. Scored mode is not used outside tests today (search: only
   `prediction_generator.py` and the two grading test files use `--survivors-scored`; other hits are
   the Step 3 metric `survivors_scored`).
3. **Same applied Step 2 stamp, different Step 3 run** (attack 3, B2 last sentence): now refused
   when the sidecar has `training_input` (file sha256), and by count otherwise.
4. **`tests/test_step2_worker_c2.py` G-F5-HEAD-RED was red on pristine main `dd49f64`** (no change
   applied; log `pristine_step2_worker_c2.txt`): the gate took git HEAD as the unfixed
   `scorer_trial_worker.py`. Not caused by fix 5. **Already fixed upstream**: item 4b
   (`e29271d`, "Step 2 suites use fixed base 435a46b") pins the base; on `e29271d` + fix 5 it is
   10/10 and `test_item4_step2_reach.py` is 80/80. Status only.
5. **Landing base.** Land this set on `e29271d` (current main). The Step 5 file in this worktree is
   the merged one (`27a3ad56...`); do not land the dd49f64-based copy
   (`fix5/rebase_e29271d/meta_prediction_optimizer_anti_overfit.dd49f64_based.py.txt`, evidence only).
6. Attack-3 notes N1-N8 are unchanged (not in this task).

## 6. Landing file list (grading set; sha256 from this worktree)

| File | Status vs main | sha256 | Origin |
|---|---|---|---|
| `chapter_13_diagnostics.py` | modified | `ef06f9dbc21bf433e0a6e9105d3800f653d03587ff49feb5bfa17d238eb82aae` | **changed here (s11l)** |
| `chapter_13_orchestrator.py` | modified | `896045e5a53be67b66c2ed125828a3645da85a3f44fcc07f38d2045b713d7989` | copied unchanged |
| `docs/drafts/grading_v1/fix1_copyin_sha256.txt` | new | `9b14b2e4f51719b0a83ea202219c63b34de218ceb2d104d340a1ccc03eabaf26` | copied unchanged |
| `docs/drafts/grading_v1/fix1_repro_before_after.txt` | new | `4ff91137ac4190384bb521d694d987391308e0be700c3afa5bd78538c94e3933` | copied unchanged |
| `docs/drafts/grading_v1/fix2/attack2_after_20261128.txt` | new | `567d613d132cd62677d0370058727c709c27bf00380d5d9d8fc369080a2d1fe7` | copied unchanged |
| `docs/drafts/grading_v1/fix2/attack2_before_20261128.txt` | new | `d18f9bd64b40f4cbb20eb9b105f1588a35c64d35248993d2f3828ed4c1933655` | copied unchanged |
| `docs/drafts/grading_v1/fix2/chain.sh.txt` | new | `fba2047e449f6da1369ae42996fcaa3c6253e4d407fff02c60b1be0be04b5ce1` | copied unchanged |
| `docs/drafts/grading_v1/fix2/fix2_copyin_sha256.txt` | new | `01e53fe4800160120ba2a262e01841ed97141ef9a95d00e25ac061f1e8bc26bf` | copied unchanged |
| `docs/drafts/grading_v1/fix2/LOG_GRADING_FIX2_RUNS_20261128.txt` | new | `06875d40e015c8d92af15059183f201f6927fa4db57e23141500e529fa317ca9` | copied unchanged |
| `docs/drafts/grading_v1/fix2/new_gates_before_20261128.txt` | new | `8a2d11a21b53db7d7b322ca66fb950f5581484f5117ba209b27b408424e6679f` | copied unchanged |
| `docs/drafts/grading_v1/fix3/chain1.sh.txt` | new | `e0b2add66e46592ea4d7d0e59f25373fc3d7a943b07a715f3cf52bdc3eba1768` | copied unchanged |
| `docs/drafts/grading_v1/fix3/chain2.sh.txt` | new | `dce62c866d0537a1cb87008392380104916a26fed7bbc8f9b8b1aa060169d49b` | copied unchanged |
| `docs/drafts/grading_v1/fix3/chain3.sh.txt` | new | `01a4bc1fe386cb96ab3d713286ed67cb7d515f4efcb5afd7cb205971a74d8030` | copied unchanged |
| `docs/drafts/grading_v1/fix3/fix3_before_after.txt` | new | `a0433cf29828f2e0e7647152acc98687505ae877d40fbea284ba544f12e605db` | copied unchanged |
| `docs/drafts/grading_v1/fix3/LOG_GRADING_FIX3_RUNS_20261128.txt` | new | `efcaf0296e50423763c6687d57857e4953858c88e0b93d2632c06f66a385d507` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c01_grading_code_gates.log` | new | `4b2171c9143c02a5d47421849d032629e553826d1b4cf744b3e9282f48ab88c6` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c02_step1_screen_full.log` | new | `4c88e43e4349d9dfe0db6b1c6d700cd1e721b6824f36989137eaac0a6ca3881d` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c03_1b_step6_nn_refusal.log` | new | `87e3d16139e183b3eea09f3859a82c621a85d32815cf22eae2f6f369afaecfa2` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c03b_1b_step6_nn_refusal_abs_out.log` | new | `fa7f1ec0a3c51500740e5a02500bb2121a5095e60a662c7c07b12fb04c001fd7` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c04_item4_step2_reach.log` | new | `6e72c15e5dcf6c1baf09b7d235fc3167ffe4faeeb522bfe0269a8bc8f6ca2f0f` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c05_e2e_vote_harness.log` | new | `2e2cad0281c86a045731c3d2b964add7c80f2043d976986bca2ded3fe9c358b2` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c06_e2e_vote_ordering.log` | new | `22778ec502cd17df9372a1f8d9bd0c1852da0eb706e5dc33a45f090ff307c9b6` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c07_e2e_vote_ll5.log` | new | `07dad8b02feccf5f96525211867433b1666f16555167500bd0efe7ed230a0b3c` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c08_ll6_inference_bundle.log` | new | `63aef15bd111a3316e20c6bc665bcbbdf24174ee0fee2874b16725e2f072fbb0` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c09_ll7_signed_attribution.log` | new | `eb90b0587ca9dd10ce415d33ee87115fa0e8e77d8cb0f6771bb02e53af7c277e` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c10_ll8_attribution_cycle.log` | new | `b54dc023e504a7357b51e4413bf8a02b109e30364829e8c286d48c00d69e3d63` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c11_ll_feature_settings.log` | new | `88732bd3ee14e75a6263f53d7f434266ebd20c6933a2bd01c3bc9bacb2b255bb` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c12_registry_ll_register.log` | new | `20de4ff50cfd94ada73402ae34dacc73cbe0c7239f02298466ae4ba0a64c4c8e` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c13_selfplay_nn_all.log` | new | `411a98dd163929f8165a3f9d32c132e6b274c91fc45f3bc0110b617205d40895` | copied unchanged |
| `docs/drafts/grading_v1/fix4/c14_e2e_walk_forward_selftest.log` | new | `f05a8adb446ef21969d42e6b8e5fa7edf617215652ca09ce1faea4ddd354c180` | copied unchanged |
| `docs/drafts/grading_v1/fix4/chain1.sh.txt` | new | `9413554269282dbaa41af8a1e7b4d812f2ae7d0cc6eb2467e36b5a0a6b281920` | copied unchanged |
| `docs/drafts/grading_v1/fix4/chain2.sh.txt` | new | `ddd1a1892055d5d386bfda3bf7912239e75c47af00d5584b0f3bfa68c7053722` | copied unchanged |
| `docs/drafts/grading_v1/fix4/f01_grading_link_gates.log` | new | `9d3132a4a4715866d52468be45d047b00ec83e34083ba35bb5543e5824eac916` | copied unchanged |
| `docs/drafts/grading_v1/fix4/f02_grading_link_mutants.log` | new | `213a96e8cb25fe6ad1df67d770a57fd91433f194ca301438207b99717140efab` | copied unchanged |
| `docs/drafts/grading_v1/fix4/f03_grading_code_gates.log` | new | `888c13cf487c862a8b60c5ef51c4a82a954e7d4a516882778292cc343381d640` | copied unchanged |
| `docs/drafts/grading_v1/fix4/fix4_copyin_sha256.txt` | new | `6b7f292a2cd16e5183aed5ff555ab15fba4a824d0691c066682d5ccd64e3a8a9` | copied unchanged |
| `docs/drafts/grading_v1/fix4/g30_tmpdir_before_after_20261129.txt` | new | `c786452da2cb80f2060c60587acf6325c1fffc7c511dcb3bfebd3186635fa438` | copied unchanged |
| `docs/drafts/grading_v1/fix4/m00_grading_link_gates.log` | new | `b0b49d3c88d365494276397445faa723d09ba8fb446154046d5cb5441d7229b5` | copied unchanged |
| `docs/drafts/grading_v1/fix4/m01_grading_link_mutants.log` | new | `0f6152e2f9f55792f77a5da57e530a1ceb441051467c76f682eab4261dcc9811` | copied unchanged |
| `docs/drafts/grading_v1/fix4/new_gates_before_20261129.txt` | new | `81e15cdc1fd4a7529becb412ce4f5719400de7468eb9e45becc531523e089ab9` | copied unchanged |
| `docs/drafts/grading_v1/fix4/r08_ll6_inference_bundle.log` | new | `303ac624e4cee07964c2f28d7df5ffd1cb52b1cf2de5befc9befe61a807d325a` | copied unchanged |
| `docs/drafts/grading_v1/fix4/r09_ll7_signed_attribution.log` | new | `e5f2cd490761821e91c6e692a2d5a2fe52e662f98f89ca314ef84e9d489f982b` | copied unchanged |
| `docs/drafts/grading_v1/fix4/r10_ll8_attribution_cycle.log` | new | `c1e70e8dcc0983647b7878a4bb58178f9d74528f1328a8b09f00ec4d21d74930` | copied unchanged |
| `docs/drafts/grading_v1/fix4/root_tests_before_after_20261129.txt` | new | `0f0ea464d39f1d19102d8377f0ef91023b674ca3852337da50d66cc87068a4b6` | copied unchanged |
| `docs/drafts/grading_v1/fix4/SUMMARY1.txt` | new | `69411c897ae654b414cbb818e9706c62a66704c51d1ee3802cf4c3576f04b3a3` | copied unchanged |
| `docs/drafts/grading_v1/fix4/SUMMARY2.txt` | new | `7f863aa49c2fbe90eb2e0e233c78cc83070c945e9387c0649153bdbafed409d3` | copied unchanged |
| `docs/drafts/grading_v1/fix5/b1_b2_repro_before_after_20261129.txt` | new | `96ff3e2a8dc4f4a133e944c98ef7fe20e3b4b532fd72f270ddae59b2bda0a6d5` | new (s11l) |
| `docs/drafts/grading_v1/fix5/fix5_copyin_sha256.txt` | new | `84bbb6bc78a8c3cda806663f28c813fae58b72fb43ed397101f975a810eb970d` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/after_G58.txt` | new | `5d1387246538363748cd07a6d1e8daca9963c72131447ffaf2fccaebeff74085` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/b1_refusal.txt` | new | `bc94de9b18cde4fc5d4524e4f5b9bbbb88848c1dc64f17ded429066867769eff` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/before_G57.txt` | new | `7adeea11f6074449bbbab29ac9934a61191029f17da9d91c675df733a47cd119` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/before_G58.txt` | new | `8d61da0f4e0277cd69f20ed4f94063f69744b17a3fa5b1731052be9d0df6f2ac` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/before_G59.txt` | new | `d7eeb72daea0caded5dd8076d8894fa3044b6115055687d641ec2ab655de54c9` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/benchb.txt` | new | `8e4551c841c82293edadae4c3d8c496df3c525592bb25cf1ec09885ded3932fd` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/benchmut.txt` | new | `56dc0c266d99e08a050fd599913f293e8f44a4fbd09da9c55cf6087c2500ee62` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/bench.txt` | new | `3a792cf7d7d633f09215efb2f224b698d1166039385eacb7cdb87d9c3382083b` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ch14w1b.txt` | new | `8d82bcf417dbc142c73bda851e2220af858cdcf53c961927e1306e233389cd9b` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ch14w1mut.txt` | new | `ba5904fb146512ed2d0ef2f8e067728168aa9a3bd61d3a044bf7761e743347c7` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ch14w1.txt` | new | `bb53ce5133099eb996cf9446ea0225d6d97f4d1e0440f5ea8a058031ba02af71` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ch14w2b.txt` | new | `f6d0d860d9e352f347bad7aa0eebc2098972fe120eecfc13dd2b52651bf3c392` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ch14w2mut.txt` | new | `36ecb752f06834686652ff85f2858a458648ac9d3284f323ee71e61f09ae9404` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ch14w2.txt` | new | `fbc8b9edfb7e6e383bc9bd928aab7e8e212278454f23fe5fd6bbad1fb8f172c3` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/codegates.txt` | new | `de3107232f5a034684db51715a3409aaf472c82b3d6ed3f91f2e3122b87fd06f` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/flagbindb.txt` | new | `76e3e803db3e78f9f573dbd5cdb4ac0a3d9195a3da3ed6694c3ad3d06cc23220` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/flagbind.txt` | new | `642a9e7a4d14f539a4a2daf38f1b0dd0888ffed978018c0d93e00fcafb8c6f47` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/gl_gates.txt` | new | `31fceb809a0fa1379d8da41370c078c159a69b87340f26bb25dcfe1c4f871530` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/grader_mut.txt` | new | `0278ac45caa4a7548a6e3f1661bb24b00b435143be3b1c2ad9e1daa569f82752` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/harness.txt` | new | `736d6ae10a3cfd21a9463c6ed78c50c62d5f1a20767e8b5108218f0ac0f0b285` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/item4.txt` | new | `4e7908fa45a1748ca228e5ade1753d1f9f7f858887c47690038a4cd80e24eca0` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/job2.sh.txt` | new | `7d8a8c5e776e25c669bcdbb36335fa13fb911b6fae4e75bd12db05d1e1fac8e9` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/job3.sh.txt` | new | `5cacb4d9ea882588a579d0c15a3c9f3736a88dc9ea50fee53d648b8f16a0593b` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/jobR2.sh.txt` | new | `93fc30b2438d7150b8b39952dc4ecccf0e7d5b4430460597afa0132377f143b5` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/jobR2s.sh.txt` | new | `a9e56193856c802e9e5ddc8d9ebb73fbe0dbf066df3016e8167f8427463cd3cb` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/jobs2_list.txt` | new | `6646190c13be612762c7b6d9181738cfeff5e13cb9ec368cb4fe9d3cc6a388ff` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/job.sh.txt` | new | `c985a89ec1ac4067ac5fb4c438a6df32460887288bdc01c0d592f576ff794120` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/jobs_list.txt` | new | `5a53eddf0c1958837ecfa570ab53e797d6732a97e465b5f23a518ccc96eb4173` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/jobsR2b_list.txt` | new | `41843016e7a7f81291dbd9e8d23f8f40e65082099d21f08a8240b3bf67364bdf` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/jobsR2_list.txt` | new | `56e738816656c4441dae932e2f9d72c2b4cf448db3e7eda27823ad540795c658` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/landdef_compare2.txt` | new | `e574cdf4e3f40b93df1cd6af86347cea3c08b7d9d21ebbc422a136c5181cfbec` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/landdef_compare.txt` | new | `1306ccfcb000e975873c78dc2ec8230a810669d0aae7f31df91564735c524bc7` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/landdef_single2.txt` | new | `7937e9d562ef3cd8bc72b9a0bc16a31ae01aa488e7447cf09116760137a7d1e0` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/landdef_single.txt` | new | `0a67185a8067d0a238307b2db6e6e3cdf576f58d764023e9d411ce80e844db71` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/landing.sh.txt` | new | `b60f725c0bddb357f3d5f5ab8b631bf4ebd044a8e15b475a1f22b8d40209d668` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ll5.txt` | new | `34383fe767d4eb141f70a6fc9ba412908bdf26f0b1bc3c0db963ce4fd30d172c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ll6.txt` | new | `a31bdf90c37f7e25cb8a6390f2a8472fd76b49558b99acda7eef9d879bff5a94` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ll7.txt` | new | `01625abb666af29adf816f477203b5bf992709c05b9f41736721c2b34070b825` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ll8.txt` | new | `1face97fe4a6e17cdc0a6ae2134e44a40d1309a3c407c1feb383ce6baa977127` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/llfs.txt` | new | `95e96cc0545181babf8e6538d1da49da66b6e76a6ee6fe1ed17573ce52dff18f` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_head_before_r2.txt` | new | `0ba98d6b415724ebe28d6b8fbdd0014ad816288a0ae9530f170af09ad84b0c7a` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_optuna_after_r2.txt` | new | `c48ddc5840500f6d6e42217f344ae596347c75748d3f4ced3c43447c8cf11ecb` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_optuna_before_r2.txt` | new | `c48ddc5840500f6d6e42217f344ae596347c75748d3f4ced3c43447c8cf11ecb` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_optuna_before.txt` | new | `c48ddc5840500f6d6e42217f344ae596347c75748d3f4ced3c43447c8cf11ecb` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_optuna_now.txt` | new | `c48ddc5840500f6d6e42217f344ae596347c75748d3f4ced3c43447c8cf11ecb` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_status_after_r2.txt` | new | `cc697900ee2b3419d7083672f68e2243f7bcce8c0d69ddf822b0401b0c19176c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_status_before_r2.txt` | new | `cc697900ee2b3419d7083672f68e2243f7bcce8c0d69ddf822b0401b0c19176c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_status_before.txt` | new | `cc697900ee2b3419d7083672f68e2243f7bcce8c0d69ddf822b0401b0c19176c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_status_before_wf2.txt` | new | `c7e39de66659d9c4cdbce43bc478ae448b1e36e8061ada02c45675f65e889176` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/main_status_now.txt` | new | `cc697900ee2b3419d7083672f68e2243f7bcce8c0d69ddf822b0401b0c19176c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mklane2.sh.txt` | new | `8da8a62a8f09b0b9a7a77b260559ab176b25fa2f7d14732a34d8dca65308e84d` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mklane.sh.txt` | new | `d54aa0c9939119db73970134b318c4c0394e23a42feb4a36aa9f804f7f7e42a2` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut01.txt` | new | `ff23b97fa6120cc43fd3c439043b3dee548214b0fc639a82b4585709c66885e2` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut02.txt` | new | `63b1c029a8493872b0f07fc66e3330d9b12fd2b6b32b005877661fbc455cc5ec` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut03.txt` | new | `1242a52ce374970a95fa057e6f3bb3bb3738681d2462c716ccff4a16a1e51463` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut04.txt` | new | `24ee07a8649773e58e15ab604e8bc7855ad905daf0a89a82e29f1d82d0e089cd` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut05.txt` | new | `8418941b66924ff41dfcf2338a9f2f172ec89ceda2efd8ea57b921698e305728` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut06.txt` | new | `6a43f79908ae168edea56e7299760b6d8f1aa02c46737cec0b6aff20a9e2f6f1` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut07.txt` | new | `38fbc6ca2732327576a11fcd43958ec77311ef1f3bb29df167469acf8893f318` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut08.txt` | new | `0e0ff37d2f425ad0f59c6e9dbac77331c72846c4cf859ca01476ccff40ce7fac` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut09.txt` | new | `7b1abc68acd7040b6601a1537653060159c677c64641e748ba5c39a61b49a284` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut10.txt` | new | `f9517e9ba141fb1f574437721828392b0a6d17a02976f087b560ce7a6fe2ab08` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut11.txt` | new | `9fa9575d7843e3da4d0d2d12d08e6404a179c5e2bc2a163f79c87716f41324e7` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/mut12.txt` | new | `a7c9119b3b3031114013c53f8f5475081053c98baf2d55c42f02edba8197beba` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/ordering.txt` | new | `6e71b2c3d69e2b19a1b86234d5dc08782ce3557dff6fd820324c11d65d4b9138` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/pristine_step2_worker_c2.txt` | new | `68ae9ab5f9d3205ee49f04d89d864e598eaf96f41c8d846249e94ddaabcb18eb` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_b1_refusal.txt` | new | `09fb286f881f03fe2a3ba885680f0ed0599c87540976392b7eb9107980257b0e` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_benchmut.txt` | new | `24fb68f170a458acb7c69063c6aa09dcc5221447e96f33dbfcc4124ffedc033e` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_bench.txt` | new | `77eaabca4dca3a90e54ea025f573f3c6a34ed4a6f872c77ae33b54851a78b9fc` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_c2.txt` | new | `11707a6f7891d79443ff191f0f10cb1c08fc8737cf710566bcd097846921e954` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_ch14w1mut.txt` | new | `c87c25348c5f5820229be2fa25aac72a3a52b3f3d2fd241d4d5a6eda5efec595` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_ch14w1.txt` | new | `c7304f4ceefb00c476fa9a8205de849c01bdaf3b0d6108d574c8e3e3a44e829e` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_ch14w2mut.txt` | new | `d841fbf7ae518152a38005a41403eb7ad7b5b1c016e02ee0000d3feafde5ea0b` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_ch14w2.txt` | new | `ffdcc2166de39f83a2628c1472e8f4a4f5caa33ea738cd7e68fb36374734a638` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_codegates.txt` | new | `25018e081b428b05d9e67a58aba4e8e123e3be024b3bfd1d076523dcb6617a35` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_flagbind.txt` | new | `b97343ac8c55e459fa4bbc65bf20e584d0f0433ea3c482473acaaad4d4b78e51` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_gl_gates.txt` | new | `1122861e51339be4c5fd722de9e0c1992b4ce78f0d4dc26474625ffe67a18ada` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_grader_mut.txt` | new | `d9e97ffc337114d9dadb264445f4866c0345f88b35a744f7704e2283a3da9ff5` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_harness.txt` | new | `b71bd4454bd28fe6c775cbf4338267a33768f814503aac216362f6eb824e594c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_item4b2.txt` | new | `4cdbbaed727b8e50268d789492f9f9f12c17b88b31fa6a25403e83d4157a2f16` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_item4b.txt` | new | `9c4b895988ae539e72302326e20664b7a974e5601699be08e7d496c31bab52a1` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_item4.txt` | new | `0be458bb3fd8d181855e81bb1cefbfcc8e9595dcfa219a13ab4e332881513d4f` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_landdef_compare.txt` | new | `9ff444308500db44264eef1b0a4729212d1bb1534cfcc6b72afba57db39db425` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_landdef_single.txt` | new | `0068676775a07beb143d0ce7acb33da5fbd4e8111b4e2d83656f1de08c46f7f8` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_ll5.txt` | new | `063ac994d730a355c2c6f9dfd5be2a03f10a466e6a891ddbea275e110f66d7f1` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_ll6.txt` | new | `e1ba428728b688352f8ba74081b8a55e8a49bf55302a6be081fc4e0439cef636` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_ll7.txt` | new | `af30774aa52e4196bdf27faf4f95890f094c8baa5b1cd9bdbf9ef8b74990fd2f` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_ll8.txt` | new | `11320978a611e795d640894a9cbd13c02f234ea4d92a466ef83ebf6738a66f41` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_llfs.txt` | new | `732bd976d393d9d97d2e52b7cdacb73cc476029b9efa61e607bfc51dc2b3a0e3` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut01.txt` | new | `224d2d6c0ee597a6e702a74edab9fe639e55ab3e97bf033134b7e5932b7a299f` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut02.txt` | new | `86ba28f2752a7004b1ff19e227afd1a5d50aff68f8a2c17a27a62dff7ec57c15` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut03.txt` | new | `5f9e51bc8e3ed4de0cc8d2f2d38a918f9b428a3ab82e9bbf8ffc4fd707ecb711` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut04.txt` | new | `98845f06928e2716301ffa9a9aadb2522e1a387c844d70c90236a726f90ca90d` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut05.txt` | new | `81f9033940b08c9201b9ae27a1f6f59015acaed59db7ffc8a377d06d1effdac0` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut06.txt` | new | `a09cc4d3309dd370730f34764616faf741d2659987c00dded80b4e0215bddc96` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut07.txt` | new | `1750eea854729bf236d5e0daba3c43b7a6a06dc66d7e6da71cf217ffbbc6abfa` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut08.txt` | new | `b1a64caedabc6f8ff14942885e59cad4944492149c8b7e160699703fe50447db` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut09.txt` | new | `92436b674da968e789ae71fbe9a867a879877f6cdeb17d439c654e78229e2a5e` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut10.txt` | new | `388f370a3f5fbce1ab99f530a145e90a7a0eb8e08eca73aab8a8e4a29f30574f` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut11.txt` | new | `14eddd92f58ac787f7b2c805d882d09ea0ef3606be2ca4c5c1ac20dc24f7251c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_mut12.txt` | new | `cbc2be8aae4adb781ff203c87998c49531bdc8fd3c53b4fd5a6d8ac0c76db679` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_ordering.txt` | new | `ff25aa4615fdc4f6697e6f97f2476ee8b597983957d8613015351303fe2ab4ec` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_registry.txt` | new | `c9d642a25111539b9690b662b2a1adefe59386669f8a2d7baba367632506a53c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_root_pg.txt` | new | `684d9107a53455df1b8174703ef04017c258597cf30c602416df59af26cc247b` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_selfplay.txt` | new | `258b5e3be0e9f1dd864211a2e1723874b5b9e564ebe7789d70b8eab17b4256fa` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_step1.txt` | new | `aad818b649b6fb9cb2f4183d18bf511344514002b9465809fc32447474af83ba` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_vmap.txt` | new | `c7554b7edee81874f63b57e350aa24a4df4c5b525ea5298bf4c2b9a301f5621e` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_walkforward2.txt` | new | `fa2433a18a8cd63e872b756cb58259ebc990ef3eeaa1f42990bacbbdff0f3d3d` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_walkforward.txt` | new | `bc8dccae181b231c229cb203ddfcb79371d1f5505dadb931362f774410bd8de1` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/r2_why.txt` | new | `2c1fa3f410b4f5e87188c0e3547985549224a87ca014e83039fa8ce93c24a009` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/registry.txt` | new | `c682d6794e9b1ba6b72458b1c6b0e7f06149c90c7e5c95f2e3a5c251ec3fa985` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/root_pg_after.txt` | new | `0ad80d6d5be66a3112e29f394e99cb42249196c17272c6fce4eff3c58483a8cd` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/root_pg_before.txt` | new | `3bd84229e3238123bbb2bbec4985ce40519c3483afd309dab7a0757cd5705b06` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/runlane.sh.txt` | new | `6cfc911b9851c35a42f4dcc931075aa59fd3d8391dfa0109130580bb978f516c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/selfplay.txt` | new | `13e6de5c39a822860fc3ad00da01810ad2118c12341618207af8373d6f7cfb73` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/shm_before.txt` | new | `1553369d5db1e37c49c013494234c15697404472b82d8d5ee2ba109fb74e8c29` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/step1.txt` | new | `825e95bb9e15989d6b9ecd49d7810a1888cceca278d5d57baba0d77a01c0c757` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/SUMMARY.txt` | new | `e21bc6f78e2c6398f2a706a84173876558f705589cf67366dceecaba5602df7c` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/vmap.txt` | new | `6829cf027bc241e96e26483877f7e8d46f7a12beafe8ad14b53addc56bbc174a` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/walkforward2.txt` | new | `0a4e0e03eb76c2e1881ba8b61e9dc5d933afa536ab85203d51f65e93c40cdb67` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/walkforward.txt` | new | `41b3e7acb50748c519eca70cd771ed59f77c8a0d870594dab8b6a4750e6dc655` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/wf2_launch.txt` | new | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/why.txt` | new | `8d2700969e1f03d59c8aa71f1bb97f898ef31008e58c3bf4b79fb34ab563e62f` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/xargs2.txt` | new | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/xargsR2b.txt` | new | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/xargsR2.txt` | new | `bd014df89ded7b06d0a83b2ff30de9ba981bdc01aaac4bbdcc54e2d6c1a188a3` | new (s11l) |
| `docs/drafts/grading_v1/fix5/logs/xargs.txt` | new | `39d991ccbc162f58d326569a58835ac4718481beea8764ff853f94c1f20c1c6e` | new (s11l) |
| `docs/drafts/grading_v1/fix5/new_gates_before_after_20261129.txt` | new | `3aa2933f2c1d2b1fcc347972a1d7c7b2874613212a654c8eda133b2448a02e5e` | new (s11l) |
| `docs/drafts/grading_v1/fix5/rebase_e29271d/meta_prediction_optimizer_anti_overfit.dd49f64_based.py.txt` | new | `245542d528182ec0fce78515ef87f8249a17d5fd8f29c310211ad47bd7f9d11d` | new (s11l) |
| `docs/drafts/grading_v1/fix5/rebase_e29271d/rebase_check.txt` | new | `20a3ec3687dfe25522d2a813a3c5a138ca5c6d9cba8c56fe29a866d2cdcd88e2` | new (s11l) |
| `docs/drafts/grading_v1/fix5/rebase_e29271d/step5_fix5_hunks_vs_dd49f64.diff.txt` | new | `4d121562723a158adab4468a9694330f1da7d290bd121d309520962eaa42f623` | new (s11l) |
| `docs/drafts/grading_v1/fix5/rebase_e29271d/step5_merged_vs_e29271d.diff.txt` | new | `607fe648300950139ed0a36b979136dbd809db097433fed7e78580d54c73ae3a` | new (s11l) |
| `docs/drafts/grading_v1/LOG_GRADING_FIX1_RUNS_20261128.txt` | new | `30dfa0c46cb01e60e5f6c414eb1228e689530d19636ff0e4a7177659db19ae5b` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt` | new | `5be2db064210ed65da92df22a18741fa602dc8932151af8343ece2b787cbea12` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_CODE_GATES_20261128.txt` | new | `21f953ad07bc986cd8c5a3b99c883721a0132759dc4a272ab2e30c290df4d951` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_GATES_20261128.txt` | new | `99b2053d062dcb03bdfcbed3e435112740ab8f113a1d92bf4a4fab6c4e1d8aac` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_MUTANTS_20261128.txt` | new | `8cda56bdef8244c81deea516b50d354da6224d1536df80cc161a0961eaa6d421` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_SUITES_20261128.txt` | new | `4decf1259b453debbb73aaecc02be2fe9ccb88b65023f0fa101a555c2de20caa` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_TESTS_UNPATCHED_20261128.txt` | new | `1f58750fd68600589aee347b5ecb1c73142f12ab662c1cf2999952d6d69ef350` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md` | new | `5b5b1521e2b2bbf11001746805e0433d252c806b181d98e5dee7160ff29697b6` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX1_20261128.md` | new | `382eed761180265662f7c47ce2c4583f0736866293fb22ca58342c96d1fd2363` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX2_20261128.md` | new | `fd7d6f0fb046b0b68fc5543a87f1b4c6ad2f1fe664d7d950b794424d648000a7` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX3_20261128.md` | new | `fab8b268ccc6147701da590026ba8e4f3e82809ed869b687999cdeb352958328` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md` | new | `39ead1a8104ea49a2f8c63cf9f2e841d5f9582b6fcac783610789d908418839c` | copied unchanged (s11i report) |
| `docs/drafts/grading_v1/READY_GRADING_SYNC_20261128.md` | new | `a839e380c1692450cedf72e37ee42d4a1a65ded8f794cfca14e9c64466ef2d58` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_TESTS_20261128.md` | new | `4a5d1d6213281d48d7c3438d0ef509f77dd29ba674a34b56ce862346c69341a5` | copied unchanged |
| `meta_prediction_optimizer_anti_overfit.py` | modified | `27a3ad56a8a4b6f7711645d09776a0c0a90d0fa8e358b0eeaff4d6573321b5ec` | **changed here (s11l)**, Step 5 |
| `pool_contract.py` | new | `a52e672d978d53b4275ddd5d4dc20ee8da49fbae1e5cdff52adc7a18c10ead37` | **changed here (s11l)** |
| `prediction_generator.py` | modified | `30450168f426d1906bccc1fd4cd151cde8d6795e58d510d748b169e34cdc8a99` | **changed here (s11l)** |
| `tests/test_grading_code_gates.py` | new | `18d6d4fdc097bea9809d0aa91b6956cb4522be59216f14f03c0b8b63565c86f8` | **changed here (s11l)** |
| `tests/test_grading_link.py` | new | `e43629fe8ffa74b0b550b80eeb3dfa311bb93877805516b19cfff0e2429a9721` | **changed here (s11l)** |
| `utils/training_input.py` | new | `661fca7d5ed48064976b35defadaa4b29cd947e646846e8d64dc7d9f3109a384` | **new (s11l)** |
| `docs/drafts/grading_v1/READY_GRADING_FIX5_20261129.md` | new | this file | new (s11l) |

`*.log` files are git-ignored (`git status --ignored` shows the fix-4 logs as `!!`): landing them
needs `git add -f`. All fix-5 logs are `.txt`. Nothing under `data/` or `logs/` in this worktree
(none was written here: all run output went to `/mnt/scratch/s11l_*`, outside the tree), so there
was nothing to move out; no `.py` file under `data/`. None of these files is hand-landed or governed
(`scripts/owner_land.py:86-87` HAND_LANDED_FILES/DIRS; `scripts/gate12_parity_gate.py:174`
GOVERNED_FILES). Owner landing: Michael commits and dual-pushes.
