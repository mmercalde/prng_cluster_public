# READY: item 7 Lane 1, the owner's 19 answers built (s104a, 2026-12-05)

Task `s104a-item7-owner-answers`. Folder `/mnt/scratch/tfm_worktrees/s104a`. The clone is at `1637ebe`, and the s99f
Lane 1 set is laid on top of it. Nothing was committed or pushed. No GPU was used, and no pipeline was run.
The ruling that governs this work is `/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_item7_19q_20261205.txt`,
sha256 `3ed677a5467480732de1ada4a86c7260d9533836c1e693dcefef809586730ab6` (`sha256sum` run here).

## Prior record

**Searches run** (grep `-rlI` over this clone's `docs/`, `CLAUDE.md`, `AGENTS.md`, the s103b owner summary and the
s101x attack 2 report):

| Searched for | Result |
|---|---|
| `tfm_gate_state` | Only in `s103b/OWNER_SUMMARY_ITEM7_20261205.md` (the lead's recommendation). |
| `skipped draw`, `skip counter`, `skipped_draws` | Hits in older docs, all about other subjects (S92/S93 changelogs, masking, grading K3, an item 6 request). None is about a gate journal counter. |
| `LABEL_BLOCK_PAST_ORIGIN`, `at or after the origin`, `grade_block_records` | s103b summary row R12 (`:48`, "if Beta confirms it never reads at or after the origin"). Also run-copy manifests and the H3 harness READY (these describe the file, not the gate). |
| `adopt-journal-head` | Only s103b (the recommendation). |
| `one_true_leg ... fail` | `docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md:97-115` (see finding K1). |

**Documents read** (only the sections needed): the ruling file; FIX §8 (`READY_ITEM7_FIX_20261204.md:463-494`); FIX2 §2,
§3 and §5 (`READY_ITEM7_FIX2_20261205.md:74-242`, `:351-377`); the s103b row table (`:43-55`); the U2 READY calibration
table (`:85-115`).

**Labels:**

| Item | Label |
|---|---|
| F1-F7, R1, R8, R12 code, tests and mutants (below) | NEW |
| P1, R3, R5, R6, R7, R9, R10, R11 (code already does what the ruling says) | ALREADY RECORDED (FIX / FIX2) |
| K1: under F1, the committed `per_draw_exact` defaults cannot pass calibration | ALREADY RECORDED (U2 READY `:97-115`). It matters more now: F1 makes those scenarios mandatory. It is owner question 1. |
| K2: the Step 3 run copy took draws at and after the origin in a gate try (R12) | NEW finding, repaired below |

**Not searched:** Beta's exchange folder for a reply to Beta Q1/Q2; Zeus; the s99f lane logs beyond the reports named.

## 1. Base build

- **Clone.** `git clone -q --shared /home/michael/distributed_prng_analysis /mnt/scratch/tfm_worktrees/s104a`, HEAD
  `1637ebe`.
- **The s99f set has 93 paths, not 92.** `git -C s99f status --short -uall` lists 93: 15 modified tracked files and 78
  untracked files. The plain `--short` view folds the untracked folders and shows 55 lines. The list is in
  `owner_answers_s104a/s99f_files.txt`.
- **How it was laid on.**
  - Tracked files: `git -C s99f diff 5fe26c7` was saved to `owner_answers_s104a/s99f_tracked.diff` (sha256
    `b5c6ecde…61fa`). `git apply --check` passed, then `git apply`.
  - Untracked files: `cp -p` of each path in `s99f_untracked.txt`.
  - Check: `sha256sum -c` of all 93 against s99f gave no mismatch.
  - The sha256 of every file taken from s99f is in Appendix A.
- **No conflict.**
  - `git diff --name-only 5fe26c7 1637ebe` lists 90 files. All are under `docs/`, plus `AGENTS.md` and `CLAUDE.md`, so
    the change is docs only.
  - `comm -12` of those 90 paths against the 93 s99f paths is empty, so no path is in both.

## 2. The 19 answers

Line numbers are in this tree.

| # | Ruling | Already so, or changed | Where (file:line) | Test |
|---|---|---|---|---|
| P1 | Shape (a): the journal records the real verdict; the chooser sees PASS or CONTINUE. | Already so | `agents/walk_forward_gate.py:200` (default `brief`), `:1628` `_journal_verdict`; `configs/walk_forward_gate.json:91` | core `test_G19c_b_status_identical_for_every_non_pass[brief]` |
| R1 | Gate state folder `/home/michael/tfm_gate_state`, and add it to the backup list | **Changed** (config). Backup-list patch written, not applied. | `configs/walk_forward_gate.json:4`; patch in §3 | new `test_s104a_R1_committed_state_root_is_the_shared_folder` |
| R3 | Exactly 100 distinct values: keep strict | Already so. Counting shortfalls in the Step 0-6 runs is the owner's later measurement; there is no code here. | `walk_forward_gate.py:1010` (`exact`), `:1358-1360` | blind `test_G08e_aggregate_checks[both_k_99]` |
| R4 | Real-try data = the Step 0-6 outputs | Nothing to build. `wf.base_args` names no dataset, so a try refuses `WF_ARGS_INCOMPLETE` until the owner fills it. | `configs/walk_forward_gate.json:78` | (existing) |
| R5 | 600 draws per block (a setting) | Already so | `configs/walk_forward_gate.json:78` (`--block-length 600`) | e2e `test_committed_geometry_gives_eight_origins_on_a` |
| R6 | "Beats chance" needs both tests | Already so | `agents/walk_forward_gate_stats.py:8`, `:137` | stats suite |
| R7 | The first full calibration counts; a reseed does not | Already so | `walk_forward_gate.py:1471` `_governing_run`, `:1565` | stats `test_G19b_record_promotion_and_missing_real_arms` |
| R8 | One skipped draw ends the try INSUFFICIENT or ERROR (keep); add a skip counter | Keep: already so (`:1352`, `:1763`). **Counter added** (§3). | `walk_forward_gate.py:1383`, `:1650`, `:1782` | 4 new tests (§3) |
| R9 | `active.json` repair stays manual | Already so | `agents/walk_forward_gate_apply.py:313`; `scripts/walk_forward_gate.py:151` | apply suite |
| R10 | P-9 stays a flagged known failure | Already so | `tests/test_walk_forward_gate_attack_apply.py:475` (`xfail strict`) | 1 xfailed, before and after |
| R11 | Practice data allowed outside A and B: keep the setting | Already so | `configs/walk_forward_gate.json:54`; `utils/gate_reservation.py:418` | gate_reservation suite |
| R12 | Label blocks may read A only if they never read at or after the origin; add a proof test | **Finding K2, repaired** (§3) | `utils/gate_reservation.py:675`; `scripts/diagnostics/e2e_build_run_copy.py:292-387`; `scripts/diagnostics/e2e_walk_forward.py:1973` | 2 new tests, plus the real end-to-end try (§3) |
| F1 | All 8 calibration scenarios required | **Changed.** The loader refuses a short list (`walk_forward_gate.py:330`). `calibration_for` adds the 8 as a floor (`:1576`). | as named | new `test_s104a_F1_loader_…` (8 cases), `test_s104a_F1_record_of_a_short_list_…`. G19b, the basis test and attack2 X2_5 now use the full list. |
| F2 | Refuse a wf run with no `ok` flag | **Changed.** `step2.ok` and `device_readback.ok` must be present and True (`walk_forward_gate.py:1124`, `:1128`). The three fake drivers now write them, as the real driver does (`e2e_walk_forward.py`, `write_gate_result`). | as named | new `test_s104a_F2_…` (9 refusals plus a control) |
| F3 | A missing journal head refuses; add `--adopt-journal-head` with a reason | Refusal: already so (`agents/walk_forward_gate_io.py:568`). **Switch added**: `scripts/walk_forward_gate.py:157`. It needs a non-blank reason, takes the journal lock, runs before reconcile, and calls `io.journal_head_adopt` (`io:657`). | as named | new `test_s104a_F3_cli_adopt_journal_head_…` (real CLI, subprocess) |
| F4 | A PASS found after a crash with no calibration: keep PASS; apply still refused | Already so | `walk_forward_gate.py:1857`; apply `_calibration` `walk_forward_gate_apply.py:677` | attack_bar B-3; blind G21c |
| F5 | A non-committed config refuses before the try is declared; tie the hook horizon to the survivor file's hash | **Changed.** `declare_try` calls `require_committed_reservation` before any journal line (`walk_forward_gate.py:616`). The hook does the same for a context config (`:966`) and needs the generation's `artifact_sha256` to equal the NPZ's sha256 (`:931`, `:976`). | as named | new `test_s104a_F5_try_…`, `test_s104a_F5_hook_…` |
| F6 | Tries without the one-time secret are refused everywhere | **Changed.** `check_range` refuses a gate try whose TRY_DECLARED records no token hash, and refuses a missing token (`utils/gate_reservation.py:555`). The builder (`e2e_build_run_copy.py:336`) and the hook (`walk_forward_gate.py:912`) already refused. | as named | `test_s101x_gate_try_needs_…` gains one line (`assert ck(gtb) == "GATE_TRY_UNVERIFIED"`) |
| F7 | Tries declared before the calibration settings were recorded count as "no calibration" | Already so | `agents/walk_forward_gate_stats.py:527` | stats `test_s99f4_calibration_status_uses_the_declared_basis` |

**Test edits these changes forced.** Each keeps the assertion of correct behaviour it had before.

- **F5: the sandbox config stands in for the committed one, in-process only.**
  - `harness.stand_in_committed` (monkeypatch). The core `sb` fixture and the blind `root` fixture use it, and the core
    G19c_b sandbox also uses it.
  - The CLI wrapper reads `WF_GATE_U2_COMMITTED_CONFIG`. This is `tests/fixtures/wf_gate/u2/cli_with_doubles.py` only;
    the production CLI has no such route.
  - attack2 X1_1 patches `default_config_path` to its own config. Without that, the new check would refuse before the
    binding check that X1_1 tests.
  - s99f3's stub gains a pass-through and a `provenance.json`.
- **F6: fixtures now record the token's hash, as the gate does.**
  - `u4_fixtures.plant_declaration` makes and records a token when none is given, and returns it in the gate_try.
  - `legacy_no_token=True` keeps the old pre-token form.
  - Attack X1-2a and X1-2b drop the token (`gt.pop("child_token")`), because the attacker knows the try but not its
    token.
  - attack_res R3, blind G11 (two tests) and the gate_reservation fixtures now write the token's hash.
- **F2: `ok: True` added** in the three fake drivers and in attack_failopen F6b's arm, so F6b still tests the markers.

## 3. The three additions

### R1: gate state folder

- **Config.** `configs/walk_forward_gate.json:4` is now `"state_root": "/home/michael/tfm_gate_state"`. The folder was
  not created. `ls /home/michael/tfm_gate_state` gives "No such file or directory", checked before the change, after
  the base runs, after the after runs and after the mutants. The new R1 test asserts that loading the config creates
  nothing.
- **The backup list.**
  - The script is `/home/michael/bin/tfm_state_backup.sh`, 754 lines, sha256
    `8522f250add97b34d545b4d72c2319dd1b02c5328fff957bd6ab9a00a740487e`.
  - The systemd units in `~/tfm_state_backup_units/` start it.
  - It writes the snapshot tree `~/tfm_state_backup`. Copy 1 is rsync to `root@192.168.3.128:/mnt/crucial-bk/tfm-small-backup`.
    Copy 2 is the snapshot's git repo; its remote was not opened (UNVERIFIED that it is the "private state-backup repo").
  - Its "list" is a sequence of `walk_tree(...)` sections inside an embedded Python block, not a file of paths.
- **The patch.** `owner_answers_s104a/R1_tfm_state_backup_gate_state.patch` adds one line after `walk_tree(INBOX, "inbox")`:
  ```
  if os.path.isdir(os.path.join(HOME, "tfm_gate_state")): walk_tree(os.path.join(HOME, "tfm_gate_state"), "gate_state")  # item 7 gate state folder (owner R1 2026-12-05)
  ```
  - It was checked on a copy in `.proof/r1chk/`: `patch --dry-run` passed, the patch applied, and the embedded Python
    parses (`ast.parse`).
  - The live script was not edited.
  - Optional for the lead: the README text the script writes (`:536`) does not list `gate_state/`.
- **For the owner.** The gate folder holds the sealed per-try results (`tries/<slice>/<i>/gate_result.json`, folder
  mode 0700). Backing it up copies them to both backup targets. The ruling asks for this; it is stated here so the
  choice is made knowingly.

### R8: skipped-draw counter

- **The counter.** `skipped_draws(origins, grade_index)` (`agents/walk_forward_gate.py:1383`) counts, per declared
  origin block, the targets that are not `graded` in both arms: abstained, pending, missing, or a row of another arm.
  - It reads only the grader's per-draw rows (`combined_index`, `status`); no draw value.
  - It returns `{"count", "blocks": [{"origin", "block": [b_i, b_next], "count"}]}`, listing every block whose count is
    not 0.
  - A block that was never graded has count `null`, and so does the total.
- **Where it is written.**
  - `run_try` computes it for every verdict, ERROR included (`:1782`). It never changes the verdict; if the count itself
    fails, that is recorded as unknown.
  - It goes into `gate_result.json` and into the try's TRY_ENDED journal line as `skipped_draws` (`:1650`).
  - A crashed try that reconcile finishes from a sealed result carries that result's counter. A crash ERROR carries
    `null`.
- **Which journal lines carry it.** Only TRY_ENDED. TRY_DECLARED is written before anything is graded, so it cannot know
  the count.
- **Tests.**
  - blind `test_s104a_R8_skip_counter_on_insufficient_names_count_and_block`: 307 skipped, of which 300 are in origin 0;
    origin 1 has 4 in the challenger only and 3 in the incumbent only.
  - blind `…_on_error`: one undeclared abstention, the try ends ERROR, count 1 in origin 1.
  - blind `…_zero_on_a_clean_try`.
  - Unit test `test_s104a_R8_skipped_draws_unit_unknown_block_and_missing_rows`.
- **Status view.** `status()` (`:457`) does not show the counter, so the published view is unchanged.

### R12: label blocks and the origin (finding K2, repaired)

- **K2: what the code did before.**
  - In a gate try, wf wrote each origin's holdout file to the try's span end. The old line was
    `hold_end = GT["span"][1]`, now `e2e_walk_forward.py:1973`.
  - The run-copy builder (Step 3's input) then:
    - read that holdout;
    - checked the grade rows `[b_i, span end)` under purpose `step3_label_block` with the gate try (old
      `e2e_build_run_copy.py:364`);
    - wrote the admitted rows into the run copy's `grade_block_records.json`. Those are draws at and after the origin.
  - Only the label block `[T, b_i)` was fed to Step 3. Step 3's harness takes `label_block_history.json` only
    (`e2e_step3_harness.py:351`), and `grade_block_records.json` has no consumer in the wf route (grep).
  - Even so, under the `step3_label_block` purpose the reservation admitted ranges at or after the origin, and those
    draws reached the Step 3 run copy.
  - A label range ending inside an origin's block was admitted too, if it stayed inside the try span. The only guard
    was wf's after-the-fact L1 check.
- **Repair, three layers (no setting; nothing removed).**
  1. **Reservation** (`utils/gate_reservation.py:675`). Inside a gate try, a `step3_label_block` range that reads the
     active slice must end exactly at one of the try's declared origin starts (`declaration.geometry.cuts[:-1]`, read
     by `_verify_gate_try`, `:592`). Anything else is refused with the new code `LABEL_BLOCK_PAST_ORIGIN`, which is
     added to `ERROR_CODES`. A declaration with no cuts admits no label block into the slice. Other purposes are
     unchanged.
  2. **Builder** (`e2e_build_run_copy.py:292-387`).
     - In a gate try the holdout must end at the label block's end. Otherwise it refuses `LABEL_BLOCK_PAST_ORIGIN`
       before anything is written.
     - No grade row is read. They are recorded as withheld with the code `GATE_TRY_AT_OR_AFTER_ORIGIN`, and the
       gate's own grader grades the origin's block.
     - An empty grade block is admitted only in a gate try.
     - Outside a gate try nothing changes.
  3. **wf** (`e2e_walk_forward.py:1973`). In a gate try the holdout ends at the label end (`b_i`), not the span end.
- **Tests (the proof the ruling asks for).**
  - `tests/test_gate_reservation.py::test_s104a_R12_label_block_in_a_gate_try_never_reaches_its_origin`. For each
    origin, every range end from origin + 1 to the slice end is refused unless it is itself a declared origin start.
    This includes ranges ending inside a block and ranges ending at the span end. A declaration with no cuts is
    refused. Controls: `wf_arms` and `gate_try` are not affected.
  - `…::test_s104a_R12_builder_in_a_gate_try_holds_nothing_at_or_after_the_origin`.
    - (a) A holdout ending at origin + 1 or at the span end is refused, and nothing is written.
    - (b) A label count one past the origin is refused.
    - (c) The right shape gives rc 0, a label block of `[T, origin)`, and an empty `grade_block_records.json`.
  - `tests/test_walk_forward_gate_e2e.py::test_real_gate_try_end_to_end` (real gate, real wf child, real builder,
    real Step 3, CPU) now asserts that every origin's holdout ends at its `b_i`. It also asserts that every run copy's
    label block ends at a declared origin start and holds no grade row. Passed after the change (338 s).
- **The limit, stated plainly.** The reservation sees ranges, not which origin a run copy is for. A label block ending
  at the next origin's start passes the reservation, because it is exactly that origin's legitimate block. Tying a run
  copy to its own origin stays with wf's L1 check (`e2e_walk_forward.py`, L1) and its self-test mutant
  `label_includes_origin`. The ruling's "do not rely on Beta's confirmation alone" is met by the tests above, and this
  limit is recorded here.

### Mutants (`.proof/mutants.py`; each is one exact replacement in a lane copy; results in `.proof/res/mutants*.json`)

20 mutants: 19 killed, 1 equivalent.

| Mutant | Result |
|---|---|
| M-F1a loader check off; M-F1b record floor off | killed |
| M-F2a `step2.ok` absent admitted; M-F2b `device_readback.ok` absent admitted | killed |
| M-F3a CLI reason check off; M-F3b adopt branch never taken | killed |
| M-F5a declare check off; M-F5b hook committed check off; M-F5c hook generation tie off | killed |
| M-F6 pre-token try admitted | killed |
| M-R8a not journaled; M-R8b one arm only; M-R8c not on ERROR; M-R8d no block named | killed. M-R8b survived the blind tests on the first run (the unit test killed it); the blind INSUFFICIENT test was strengthened with skips in each arm alone, and the rerun killed it. |
| M-R12a reservation rule off; M-R12b span end counted as an origin; M-R12c builder holdout check off; M-R12e wf holdout back to the span end | killed |
| M-R12d builder reads grade rows in a gate try | **equivalent while the builder's holdout check stands.** The holdout then ends at the label end, so the grade range is empty. It is kept as a second line of defence and is not separately testable. |
| M-R1 committed `state_root` null | killed |

## 4. Tests

CPU only (`CUDA_VISIBLE_DEVICES=` empty), all cores: up to 20 suites side by side, each in its own lane copy (`.proof/run.sh`).
"Base" is the base build before any edit (frozen copy `.proof/base_tree`). "After" is this tree. Logs are in
`.proof/res/{base,base2,base3,after}__*.log`, and the summary is in `.proof/res/summary.tsv`.

| Suite | Base | After |
|---|---|---|
| test_walk_forward_gate_blind | 215 passed | 218 passed (+3 R8) |
| test_walk_forward_gate_core | 28 | 28 |
| core, `WF_GATE_U2_REAL_UNITS=1` | 28 | 28 |
| test_walk_forward_gate_stats | 10 | 19 (+8 F1 cases, +1 F1 record) |
| test_walk_forward_gate_apply | 77 + 1 skip | 77 + 1 skip |
| test_walk_forward_gate_loop_hook | 17 | 17 |
| six attack files, one process | 169 + 1 xfail (P-9) | 169 + 1 xfail (P-9) |
| test_walk_forward_gate_s99f3 | 5 | 5 |
| test_gate_reservation | 25 | 27 (+2 R12) |
| test_search_horizon | 11 | 11 |
| test_step2_provenance | 13 | 13 |
| attack2_item7, one process | 77 + 1 skip | 77 + 1 skip |
| test_walk_forward_gate_owner_s104a (new) | — | 15 |
| test_walk_forward_gate_e2e (10 tests, one process each) | 10 passed (†) | 10 passed (real try 338 s) |
| e2e_step3_selftest | 18/18 | 18/18 |
| test_selfplay_nn (`all --parallel 12`) | 46/46 gates, 59/59 mutants | 46/46 gates, 59/59 mutants |
| test_selfplay_trend_record | 5 | 5 |
| test_c13_lineage_ll13 | 5 | 5 |
| test_why_report_flags | 32 | 32 |
| test_discovery_boundary | PASS | PASS |
| test_hash_fields_b7_b9_b10_b11 | B9, B9_PATHS, B9_SOURCE_KINDS FAIL | the same 3 FAIL (gate lines identical, `diff` empty). Already recorded in FIX2 §3. |
| test_loop_entry_replay | 12 failed (setup refusal) | the same 12 (`diff` of FAILED lines empty). Already recorded in FIX2 §3. |
| e2e_walk_forward_selftest `--sections G` | not finished: the 570 s per-call cap was hit at `--g-workers 20` (22 gates printed, all PASS) | not run |
| e2e_walk_forward_selftest `--sections W` | not run (about 35 min in FIX2 §3) | not run |
| s104a mutants | — | 19 of 20 killed, 1 equivalent (§3) |

† `test_L3_plan_only_frame_over_active_slice_refused` failed on the first base run because the fresh lane had no
`data/` folder (`FileNotFoundError` at `out.mkdir`). The runner now creates `data/`, and the rerun passed, both base and
after.

## 5. Files to land, with sha256

95 paths: the 93 s99f paths (22 of them changed here), plus `tests/test_walk_forward_gate_owner_s104a.py` and the R1
patch. Add this report too; its own sha256 cannot be written inside it, so take it with `sha256sum` at landing. The list
is also in `owner_answers_s104a/landing_paths.txt` and `landing_sha256.txt`.

Kept in `owner_answers_s104a/` as provenance, owner's call whether to land them: `s99f_files.txt`,
`s99f_untracked.txt`, `s99f_sha256.txt`, `s99f_tracked.diff`, `landing_table.md`, `s99f_table.md`. Not to land:
`.proof/` (lanes, logs, base copy).

| Path | vs s99f | sha256 |
|---|---|---|
| `agents/walk_forward_gate_apply.py` | same | `5d1ab29839045093b63246c957b5e9320dda648a9fe8bc5e0c070579257e6433` |
| `agents/walk_forward_gate_io.py` | same | `e08c61020655d72b463c3a6c6918b209d924dcf3d7c63fb1f035190f6272ff86` |
| `agents/walk_forward_gate.py` | CHANGED | `18e0a6deb60c83cc132e8e3c190cf176c501a4922741c1a2576c6e458d61a4d2` |
| `agents/walk_forward_gate_stats.py` | same | `128c7f0c3bf44cf378eeef97b58a9297e29c219493c4463c3a5cc991ea9babd5` |
| `agents/watcher_agent.py` | same | `53afd367566b20cd455a0d7d478b9433b9493d49c99b11bb7e81102a98a83501` |
| `agents/watcher_applied_record.py` | same | `468ab04b3c0ad9130821570207089022fad0f9cd25a785b15233970e0e09f899` |
| `agents/watcher_loop.py` | same | `c82e281e658ebdf07759b601255b3ba296386f26fffac4e4e7ddfc89880b33bc` |
| `configs/walk_forward_gate.json` | CHANGED | `9fd3614099b86adecde6c291e5dc770d1704fa4bf2d7e22d66db6e22705c4011` |
| `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md` | same | `970a006c4477c4c5f023944d406a0a9b37ad14a8e95e2128d3d294cf172caecc` |
| `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` | same | `3897b100afd2d43aa838858fe7ec237700d392ba3200054a3fde246f84659fb7` |
| `docs/drafts/item7_v1/owner_answers_s104a/R1_tfm_state_backup_gate_state.patch` | NEW | `941d4dd62dea1b91b8133dd77b538c41eb45335c6f4ddb34e51f71e2a3096c73` |
| `docs/drafts/item7_v1/port_s97a/FIX1_test_gate_reservation.patch` | same | `e40d1f8b154779e692ba2309c1988e93191e717e3187a03e93afc38ee9b38cb4` |
| `docs/drafts/item7_v1/port_s97a/TODO_PATCH_A1_ITEM7_20261204.patch` | same | `3f69b1f648046e7d38a73df12132fba29862742553b9bfec536f3dfe75a73e01` |
| `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch` | same | `5af1a40a19ea5bc2d8ad2f584581fee413bca9f35e8db4fabdb7e788bea9d301` |
| `docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md` | same | `eeef12467a3827273849a5984ebe430e218c440c212c789acd162a3e0a7a8198` |
| `docs/drafts/item7_v1/READY_ITEM7_FIX2_20261205.md` | same | `61fe43f75c6027a41dc7dd0bcb8df046c325a65aab53802ade3dd1896977376c` |
| `docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md` | same | `bceed88e7f7b321ec68508739c1666c3f50287bdd6aa50f856c6b4449fff2031` |
| `docs/drafts/item7_v1/READY_ITEM7_T_20261201.md` | same | `7cb0a3a1d2217c590dc09dbe8a1efe549cd5c196b039d6ccff47c694e1a13982` |
| `docs/drafts/item7_v1/READY_ITEM7_U1_DRIVER_20261201.md` | same | `9d30e1585dd6a22a18d3c2c41bddec941f33c029966f4eea532fc0c98bec1d63` |
| `docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md` | same | `20887e21e5aa942173211e254ffdaf51ed3c4bfd912b4e2c574a6a4949d6a9e4` |
| `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md` | same | `aca8199ed092356418cee69100394afbe147a0185e44bdce5139ce340da45ceb` |
| `docs/drafts/item7_v1/READY_ITEM7_U4_20261201.md` | same | `199ceb8304c06d035e4b028a3cfb5223bceadeeef87151c1e0a86bf4617f8b15` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane1.txt` | same | `75a4affe1ca3604c2df1d79d49f071cb9d5725360ad357e20e25ba463f2b1c88` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane2.txt` | same | `4009a4b5ae1d60cc666056e61dec03baa7c0bdd656b6dc9ea22f79beedaf3d68` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane3.txt` | same | `5feb87bcbf92a7aa3c279475524d01911be138286ca5602be1d1ceaf57d54829` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane4.txt` | same | `068fbeaa43ebdde3d2f18437a2c36bfdd8cf86f829a2edc15f15057c0df9a3a1` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_after_accepted.txt` | same | `61d972fc119f4fb9c39313cba75c639f8eab9438d3671f344a36354f016a08b5` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_closed.txt` | same | `213d9f4a5b662f756a0df8ec6b9a1909e31f648e431c797b707e34c75468e30a` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_no_rehash.txt` | same | `00e79654c60c06b933505793cd6c6a8d52e91274a83357ac2b3129cf4dc1290e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_overwrite.txt` | same | `c3f32876c63a23872cb59df1b9c2086e15c78ddc56177906a07285b9b60561e2` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_chain_check.txt` | same | `2bddff84cf76c172c62fc706d5b0d217046bf93ffc68ecea1ed3b8ac6348cb5e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_root_check.txt` | same | `ff4713d1c9d405eec230e9d1437eb24888882f1ba4a7b91081340d1e6f3ba520` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_pretty_json.txt` | same | `f0c81ac9178a04985e81e14f2bd4296152f1e90d51321984e725a7f945161f0d` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_stop_takes_journal_lock.txt` | same | `5b4c9c92058038a428bae8f11df72a7a1885d810fac1494d6fab7413eac1b538` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_NONE.txt` | same | `65f18dc05c41273c5207184b940362d1a7db9489aab84fa65fc34bb993810f43` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_active_unchecked.txt` | same | `3335cd1968a26ae8786236b6d755e85ec2750b69e727b9db95c6afee47575771` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_closed_interval.txt` | same | `97e2b8bbec80deb969a139aa0210b7a5489a39d1c5d5a82e3da76b5290b55eea` |
| `docs/drafts/item7_v1/t_blind_evidence/SHA256SUMS_prefix.txt` | same | `cbcd07af7827d6de58c626cd8ac8911bb1194722aa957f1ff793207b301ac364` |
| `.gitignore` | same | `d8b54118ea1dd8254e81f8f8ba0c72dc3598e4d4029a5ddeb5d157edf0bbfa5b` |
| `scripts/diagnostics/e2e_build_run_copy.py` | CHANGED | `5b97f8d5f16248d76c6077426363db1a429e9f53936e453592466fba552db170` |
| `scripts/diagnostics/e2e_step2_local.py` | same | `79f74d8355c4055427412fac394a37b46bb4e7c0017dddf5f37daebcf5e4d2ee` |
| `scripts/diagnostics/e2e_step3_harness.py` | same | `d887457d0b0b749883d309f20bf1a8700ac4c95c1ce02cf3e9a99b69e663936e` |
| `scripts/diagnostics/e2e_step5_shim.py` | same | `78a96a5142d15f1b715c7e7d43e76a0093361cb82da30b5d22616a4e287a282e` |
| `scripts/diagnostics/e2e_walk_forward.py` | CHANGED | `93f94342360c113e2f9b6de9bc11222649bf8b8ece307fb89a8a59c30ad6e90c` |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | same | `d61d4766ad74d048fc0523fee33e466848dd92e36d189a73f4dec2e79a2fed89` |
| `scripts/walk_forward_gate.py` | CHANGED | `8a59fa0374d24c43b5ace6d67cf6692ab8ac85e89b3025c2f205ac1fdf0c0e8f` |
| `selfplay_orchestrator.py` | same | `f8e8057d19bf2520fe782d4dceb699c40c1e5c381e5d628953c833594ec8003d` |
| `tests/attack2_item7/test_gate_core.py` | CHANGED | `a666f5b845075533d298192d19a31a941b642b2a2c1babaa8e94f90a311b95bc` |
| `tests/attack2_item7/test_io_apply.py` | same | `70ad5198576d1c4e81d5b761c3b251ed8d54f47f706dfd59faf0d637f95df446` |
| `tests/attack2_item7/test_res_leak.py` | CHANGED | `5af6d787595cfddf7539e6ffa86c24438cd7aeb5906275f9aa6e3d743a9f3abc` |
| `tests/fixtures/wf_gate/attack/attack_wf.py` | CHANGED | `85ac1430a8c291ef5614fea61baadbdf2df8b9ed2118773f9c6ec03fe0c62189` |
| `tests/fixtures/wf_gate/blind/fake_grader.py` | same | `2f44c0d950ba2bb600faeb0cf136266e0f1821f32920ad981bed011320a0b2d0` |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | CHANGED | `90756697c4754b4139c9e63c6d362c37102751b88666e6c11e7c27a57a310bc9` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py` | same | `0dc31c1f240e33742ed869f04430f1f182337151d4077beefdfc8b2967e363f7` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_reservation.py` | same | `15de498b42f8f6e5ed0d95e2406a245e024ae4076d23b910f28811e56cdda6eb` |
| `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py` | same | `b12659b16859e037c1c43c319e28f953ee01c3e43a838b426577756c2f082545` |
| `tests/fixtures/wf_gate/blind/wfgb_common.py` | same | `eb24cf1282bf3cc23c9c55352301c0f18fd879f07e0db0b3c177c62bf04a9999` |
| `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` | same | `43c0ae6e266dbf1ea0db6e4c5a16329d1532fae16c1dd2219414ef24579be2be` |
| `tests/fixtures/wf_gate/u2/cli_with_doubles.py` | CHANGED | `91f41e85df26368c2ea11da2b961b0fe86ef647a639c95e8bb794cd32ceaf6be` |
| `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py` | same | `2962ce77b5e5267b920aec3bd1fdb646fa1b086b2b0c0fcb76075095a43cd38c` |
| `tests/fixtures/wf_gate/u2/doubles/search_horizon.py` | same | `56df61e39c9adc136a2cffc098efa60649ed5035aa5438243352b28863607db1` |
| `tests/fixtures/wf_gate/u2/doubles/step2_provenance.py` | same | `58c247cacd78ef77a6957878dc4b290cdc2c25221a6142c98d94823f4e0777df` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py` | same | `149e5e387e789d5cb5eb0f62707ffc4155c13d98f62f1954d31395c62db1a8a2` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py` | same | `2cc2427b5236811d8b5cdee79b149404d80c8bc088352857d3dd7250b96d08ce` |
| `tests/fixtures/wf_gate/u2/fake_wf.py` | CHANGED | `542eca3f10a03cfa066226550262f110cb7c0f020d2033d9ebc77f30c3e7d040` |
| `tests/fixtures/wf_gate/u2/harness.py` | CHANGED | `a98e28d51e94efcb6222acbd023b5757cbf616991b619b27f21fcc8b7f942eb9` |
| `tests/fixtures/wf_gate/u2/run_mutants.py` | same | `05424cd2d1103a8ccdead2ddff9e91349d2e4f4a8cab2e9a98ad888465bd5187` |
| `tests/fixtures/wf_gate/u2/unit_isolation.py` | same | `c54108b464985569597d6f5df9a617228eff0843044e727e4e72fc80d836bd74` |
| `tests/fixtures/wf_gate/u3/u3_doubles.py` | same | `cd6b073dc73841285c706b9c2794499b539fc1b0cee106f44a3d9860d6459281` |
| `tests/fixtures/wf_gate/u4/u4_fixtures.py` | CHANGED | `8265e94922a147d5a6496b5baec69210e06ee461a5646ff3ad94d67aa5e17c45` |
| `tests/test_discovery_boundary.py` | same | `89d6a3325cb5010076970ddb961bffebd0145c46245990c431fee0d2539c43f9` |
| `tests/test_gate_reservation.py` | CHANGED | `22a7d0904f949c3e24427d26b1f5c8aeaaeb3f37112f35d62ba8a91b1db3d888` |
| `tests/test_search_horizon.py` | same | `23911f5748de613779537e5724c5d82519cf83d117c1b894dd46901bc647b68a` |
| `tests/test_selfplay_nn.py` | same | `3e0a1d89545dbeb27c1c91d901a8a70d8e5c4bb38ff43caf1a541e9e5237436a` |
| `tests/test_step2_provenance.py` | same | `9666d33beccf442fd00e6ae4fe66cfb28c5e5a6f72d6dec6e3e677fd5515a008` |
| `tests/test_walk_forward_gate_apply.py` | same | `a98f53cad7d9c3e36a18650509a71e6477b31a7e1adb071909bc126e902d3b4a` |
| `tests/test_walk_forward_gate_attack_apply.py` | same | `7c4866bb82ba5c985ce023428641bfae24ea28cc719b87df2ba5941f03d744dc` |
| `tests/test_walk_forward_gate_attack_bar.py` | same | `c436c840ced62ff02af06c450fb4717fe34d1109887e87bb296dc8ad09ac1630` |
| `tests/test_walk_forward_gate_attack_failopen.py` | CHANGED | `549c51cabcda8a1218bfa40c7955d5545fe4750f1c33ec0bd0da7fdd6d02cde1` |
| `tests/test_walk_forward_gate_attack_leak.py` | same | `affcd94a7f1ce11f17f6f4073a60ff94a8cd66e212919658643d40cde89d4b2a` |
| `tests/test_walk_forward_gate_attack_res.py` | CHANGED | `1e94113348e500f8af7db8c59aa0e6f1ae1f327f1cfd01c86545cdb824a84a7f` |
| `tests/test_walk_forward_gate_attack_stats.py` | same | `66f9b36d16704dd0603d131816731df7a41037d5c31dce213a55a1b45bd6adde` |
| `tests/test_walk_forward_gate_blind.py` | CHANGED | `95bffa6f449b953bcf452bc417fb84f02fc2b5eee7c52e12726079184fc3ecf1` |
| `tests/test_walk_forward_gate_core.py` | CHANGED | `6522927a9bd13e68a51c79feb5f94ae45390c3e8ae195466edd7d3244905f3cd` |
| `tests/test_walk_forward_gate_e2e.py` | CHANGED | `a2b679a41fd77c3b979a149cf40fbe8010afd0b87a49b5448c7d7e0547bd461c` |
| `tests/test_walk_forward_gate_loop_hook.py` | same | `fcbbafee9656f7df043d97c677b1b751b870d112c02a7718389ce024b973c32b` |
| `tests/test_walk_forward_gate_owner_s104a.py` | NEW | `b934a1a46490e0ff19641c719aef9624dde44c61c3fe02abf0962ee566b86f59` |
| `tests/test_walk_forward_gate_s99f3.py` | CHANGED | `78a1c75a3afef423f9e2a1caebb0b922b23f29c52b57ac9ae029392dc533f470` |
| `tests/test_walk_forward_gate_stats.py` | CHANGED | `020e70e0a0b2e5c337b869b2ea2b3e1c81c0b38349e4da230fa99f1c95a12990` |
| `tests/test_why_report_flags.py` | same | `8e9513e9ef9dbe62db22511be617bd93bda62832874af2142d18c1210529195e` |
| `utils/gate_reservation.py` | CHANGED | `00ca62c3321c7f3a9c6ffe57cc5c9893cbf6fb289b65895a151ab46f801b6f85` |
| `utils/search_horizon.py` | same | `89ca1243dd2493bea355e446cc844872697d04c7a9af303510e7c54950da46ef` |
| `utils/step1_screen.py` | same | `9116a1edf494607c5019e0a8ccc9d7e4c1d0454fa8c853f449dd853300ad911d` |
| `utils/step2_provenance.py` | same | `0be333441edbc695e328932d35c0fffa0ce4f6a7baa710474812d076df268e91` |
| `window_optimizer.py` | same | `83d1a325c61be4a5f71edbe02d94648b540bee74a248956b507171fb34946e2d` |

## 6. UNVERIFIED and side effects

- The W and G wf self-tests were not run to completion (§4). They exercise `e2e_walk_forward.py`; my change there is
  inside the gate-try branch only (`hold_end`), and the selftest runs outside a gate try (its hook context has no
  `gate_try`, `e2e_walk_forward_selftest.py:731`). G's R0 uses the real `search_input_horizon`. Its fixture generation
  comes from `u4_fixtures.add_generation`, which records the NPZ's sha256 as `artifact_sha256`, and the F5 hook test
  asserts that for the same helper. Whether W and G still pass in full is UNVERIFIED.
- Copy 2 of the backup script is UNVERIFIED as the private state-backup repo (its git remote was not read).
- **Stray writes outside my folder:** `/tmp/s104a_files.txt` (a list of s99f paths) and `/tmp/x` (5 lines of the
  backup script's text). Neither holds a draw value or a secret. Per the rules they were not deleted.
- One read-only `grep -r` over `~` ran past the 120 s tool limit and was moved to the background by the tool. It was
  stopped at once (TaskStop). It wrote nothing. Nothing started here is still running.
- Test runs may have sent Telegram reminders through notify_telegram (allowed).

## 7. Proposed TODO row text (for the agent editing `docs/TODO_CONSOLIDATED.md`; not edited here)

> Item 7 Lane 1, owner answers built (s104a, 2026-12-05). Report `docs/drafts/item7_v1/READY_ITEM7_OWNER_ANSWERS_20261205.md`. F1, F2, F3 (`--adopt-journal-head`), F5, F6 and R1 (state_root = /home/michael/tfm_gate_state) are changed. R8 (TRY_ENDED.skipped_draws) and R12 (`LABEL_BLOCK_PAST_ORIGIN`; no draw at or after the origin in a gate try's Step 3 run copy) are added. Mutants: 19 of 20 killed, 1 equivalent. The backup-list patch is waiting for the lead. Open: owner question 1 (calibration can never pass under F1 with the per_draw_exact defaults); W and G self-tests not rerun.

## 8. Questions for the owner

1. **F1 and the calibration defaults (K1).** With all 8 scenarios required, the committed `per_draw_exact` settings
   cannot pass calibration.
   - Measured here at 20,000 replicates, seed 20261201, blocks 6×628 + 2×629:
     - `one_true_leg_paired`: rate 0.00525, upper 95 0.00617;
     - `one_true_leg_chance`: rate 0.00435, upper 95 0.00520;
     - the rule is upper 95 ≤ 0.005.
   - U2 READY `:97-115` recorded the same.
   - So `promotion_requires_calibration: true` refuses every apply until something changes: the replicate count (about
     110,000 replicates would be needed for a rate near 0.0047; an estimate, UNVERIFIED), the rule, or the pass test.
     `block_signflip` passes all 8 at 3,000 replicates (measured here). Which do you want?
2. **R8 under the masked journal shape.** Under `journal_verdict_shape: continue_only_masked` (not the default), a
   non-zero `skipped_draws` tells a journal reader that the try was not FAIL. Under the default shape the journal
   verdict shows that anyway. Keep the counter in both shapes, as built?

## Appendix A. sha256 of every file taken from s99f (as taken, before edits here)

| Path | sha256 |
|---|---|
| `.gitignore` | `d8b54118ea1dd8254e81f8f8ba0c72dc3598e4d4029a5ddeb5d157edf0bbfa5b` |
| `agents/watcher_agent.py` | `53afd367566b20cd455a0d7d478b9433b9493d49c99b11bb7e81102a98a83501` |
| `agents/watcher_applied_record.py` | `468ab04b3c0ad9130821570207089022fad0f9cd25a785b15233970e0e09f899` |
| `agents/watcher_loop.py` | `c82e281e658ebdf07759b601255b3ba296386f26fffac4e4e7ddfc89880b33bc` |
| `scripts/diagnostics/e2e_build_run_copy.py` | `e4254070a7845035b4fa8f4fceb140eb2790a7e3adfff815750575d6c604a55b` |
| `scripts/diagnostics/e2e_step3_harness.py` | `d887457d0b0b749883d309f20bf1a8700ac4c95c1ce02cf3e9a99b69e663936e` |
| `scripts/diagnostics/e2e_step5_shim.py` | `78a96a5142d15f1b715c7e7d43e76a0093361cb82da30b5d22616a4e287a282e` |
| `scripts/diagnostics/e2e_walk_forward.py` | `62f94892dadfe6f094618a301e9f80d1eeb313b63f82cc46e68afe66294ea237` |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | `d61d4766ad74d048fc0523fee33e466848dd92e36d189a73f4dec2e79a2fed89` |
| `selfplay_orchestrator.py` | `f8e8057d19bf2520fe782d4dceb699c40c1e5c381e5d628953c833594ec8003d` |
| `tests/test_discovery_boundary.py` | `89d6a3325cb5010076970ddb961bffebd0145c46245990c431fee0d2539c43f9` |
| `tests/test_selfplay_nn.py` | `3e0a1d89545dbeb27c1c91d901a8a70d8e5c4bb38ff43caf1a541e9e5237436a` |
| `tests/test_why_report_flags.py` | `8e9513e9ef9dbe62db22511be617bd93bda62832874af2142d18c1210529195e` |
| `utils/step1_screen.py` | `9116a1edf494607c5019e0a8ccc9d7e4c1d0454fa8c853f449dd853300ad911d` |
| `window_optimizer.py` | `83d1a325c61be4a5f71edbe02d94648b540bee74a248956b507171fb34946e2d` |
| `agents/walk_forward_gate.py` | `2235a05b64919f7538b994026b2ec4d0efb935734ecdb85c423592897d914124` |
| `agents/walk_forward_gate_apply.py` | `5d1ab29839045093b63246c957b5e9320dda648a9fe8bc5e0c070579257e6433` |
| `agents/walk_forward_gate_io.py` | `e08c61020655d72b463c3a6c6918b209d924dcf3d7c63fb1f035190f6272ff86` |
| `agents/walk_forward_gate_stats.py` | `128c7f0c3bf44cf378eeef97b58a9297e29c219493c4463c3a5cc991ea9babd5` |
| `configs/walk_forward_gate.json` | `7a2a6f974aafc4b54eea104221d187d96e41662c1285aa50ccc6c58d57e8d1bc` |
| `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md` | `970a006c4477c4c5f023944d406a0a9b37ad14a8e95e2128d3d294cf172caecc` |
| `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` | `3897b100afd2d43aa838858fe7ec237700d392ba3200054a3fde246f84659fb7` |
| `docs/drafts/item7_v1/READY_ITEM7_FIX2_20261205.md` | `61fe43f75c6027a41dc7dd0bcb8df046c325a65aab53802ade3dd1896977376c` |
| `docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md` | `eeef12467a3827273849a5984ebe430e218c440c212c789acd162a3e0a7a8198` |
| `docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md` | `bceed88e7f7b321ec68508739c1666c3f50287bdd6aa50f856c6b4449fff2031` |
| `docs/drafts/item7_v1/READY_ITEM7_T_20261201.md` | `7cb0a3a1d2217c590dc09dbe8a1efe549cd5c196b039d6ccff47c694e1a13982` |
| `docs/drafts/item7_v1/READY_ITEM7_U1_DRIVER_20261201.md` | `9d30e1585dd6a22a18d3c2c41bddec941f33c029966f4eea532fc0c98bec1d63` |
| `docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md` | `20887e21e5aa942173211e254ffdaf51ed3c4bfd912b4e2c574a6a4949d6a9e4` |
| `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md` | `aca8199ed092356418cee69100394afbe147a0185e44bdce5139ce340da45ceb` |
| `docs/drafts/item7_v1/READY_ITEM7_U4_20261201.md` | `199ceb8304c06d035e4b028a3cfb5223bceadeeef87151c1e0a86bf4617f8b15` |
| `docs/drafts/item7_v1/port_s97a/FIX1_test_gate_reservation.patch` | `e40d1f8b154779e692ba2309c1988e93191e717e3187a03e93afc38ee9b38cb4` |
| `docs/drafts/item7_v1/port_s97a/TODO_PATCH_A1_ITEM7_20261204.patch` | `3f69b1f648046e7d38a73df12132fba29862742553b9bfec536f3dfe75a73e01` |
| `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch` | `5af1a40a19ea5bc2d8ad2f584581fee413bca9f35e8db4fabdb7e788bea9d301` |
| `docs/drafts/item7_v1/t_blind_evidence/SHA256SUMS_prefix.txt` | `cbcd07af7827d6de58c626cd8ac8911bb1194722aa957f1ff793207b301ac364` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane1.txt` | `75a4affe1ca3604c2df1d79d49f071cb9d5725360ad357e20e25ba463f2b1c88` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane2.txt` | `4009a4b5ae1d60cc666056e61dec03baa7c0bdd656b6dc9ea22f79beedaf3d68` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane3.txt` | `5feb87bcbf92a7aa3c279475524d01911be138286ca5602be1d1ceaf57d54829` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane4.txt` | `068fbeaa43ebdde3d2f18437a2c36bfdd8cf86f829a2edc15f15057c0df9a3a1` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_NONE.txt` | `65f18dc05c41273c5207184b940362d1a7db9489aab84fa65fc34bb993810f43` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_after_accepted.txt` | `61d972fc119f4fb9c39313cba75c639f8eab9438d3671f344a36354f016a08b5` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_closed.txt` | `213d9f4a5b662f756a0df8ec6b9a1909e31f648e431c797b707e34c75468e30a` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_no_rehash.txt` | `00e79654c60c06b933505793cd6c6a8d52e91274a83357ac2b3129cf4dc1290e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_overwrite.txt` | `c3f32876c63a23872cb59df1b9c2086e15c78ddc56177906a07285b9b60561e2` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_chain_check.txt` | `2bddff84cf76c172c62fc706d5b0d217046bf93ffc68ecea1ed3b8ac6348cb5e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_root_check.txt` | `ff4713d1c9d405eec230e9d1437eb24888882f1ba4a7b91081340d1e6f3ba520` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_pretty_json.txt` | `f0c81ac9178a04985e81e14f2bd4296152f1e90d51321984e725a7f945161f0d` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_stop_takes_journal_lock.txt` | `5b4c9c92058038a428bae8f11df72a7a1885d810fac1494d6fab7413eac1b538` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_active_unchecked.txt` | `3335cd1968a26ae8786236b6d755e85ec2750b69e727b9db95c6afee47575771` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_closed_interval.txt` | `97e2b8bbec80deb969a139aa0210b7a5489a39d1c5d5a82e3da76b5290b55eea` |
| `scripts/diagnostics/e2e_step2_local.py` | `79f74d8355c4055427412fac394a37b46bb4e7c0017dddf5f37daebcf5e4d2ee` |
| `scripts/walk_forward_gate.py` | `33fd11853510ea7ef3de9a0718df462476de3dcf0ed12f6be12acd1b354dd9ad` |
| `tests/attack2_item7/test_gate_core.py` | `bdd9e35728aff1b4add1357eddc62e50cfb27013c5ee431f4d08c0b9e1f369ea` |
| `tests/attack2_item7/test_io_apply.py` | `70ad5198576d1c4e81d5b761c3b251ed8d54f47f706dfd59faf0d637f95df446` |
| `tests/attack2_item7/test_res_leak.py` | `a3bb738bfaf7a55ae6635be705bae4404ce7062b110dae4d6a189cebc509dab9` |
| `tests/fixtures/wf_gate/attack/attack_wf.py` | `05345ce9c3a2c9a917f5864edff3ce7355f000bfe3078d45bb928e108e435a4b` |
| `tests/fixtures/wf_gate/blind/fake_grader.py` | `2f44c0d950ba2bb600faeb0cf136266e0f1821f32920ad981bed011320a0b2d0` |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | `3b571c6a25e769e74c1a384e4b2c5960543f9781f7e14425397fe9761792e25b` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py` | `0dc31c1f240e33742ed869f04430f1f182337151d4077beefdfc8b2967e363f7` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_reservation.py` | `15de498b42f8f6e5ed0d95e2406a245e024ae4076d23b910f28811e56cdda6eb` |
| `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py` | `b12659b16859e037c1c43c319e28f953ee01c3e43a838b426577756c2f082545` |
| `tests/fixtures/wf_gate/blind/wfgb_common.py` | `eb24cf1282bf3cc23c9c55352301c0f18fd879f07e0db0b3c177c62bf04a9999` |
| `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` | `43c0ae6e266dbf1ea0db6e4c5a16329d1532fae16c1dd2219414ef24579be2be` |
| `tests/fixtures/wf_gate/u2/cli_with_doubles.py` | `1fbd82a34bd0aece079dc7575c683832fe62f65dd5d365da537c6c501a698dbf` |
| `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py` | `2962ce77b5e5267b920aec3bd1fdb646fa1b086b2b0c0fcb76075095a43cd38c` |
| `tests/fixtures/wf_gate/u2/doubles/search_horizon.py` | `56df61e39c9adc136a2cffc098efa60649ed5035aa5438243352b28863607db1` |
| `tests/fixtures/wf_gate/u2/doubles/step2_provenance.py` | `58c247cacd78ef77a6957878dc4b290cdc2c25221a6142c98d94823f4e0777df` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py` | `149e5e387e789d5cb5eb0f62707ffc4155c13d98f62f1954d31395c62db1a8a2` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py` | `2cc2427b5236811d8b5cdee79b149404d80c8bc088352857d3dd7250b96d08ce` |
| `tests/fixtures/wf_gate/u2/fake_wf.py` | `56fd2adb7953e8f93404822b6b094add894a383da7c73247ac3b8a12df903d0e` |
| `tests/fixtures/wf_gate/u2/harness.py` | `b38d51615aa9d3fdd62201ab1cce1545af14d9ad461487a1b87cc38df5da8ff2` |
| `tests/fixtures/wf_gate/u2/run_mutants.py` | `05424cd2d1103a8ccdead2ddff9e91349d2e4f4a8cab2e9a98ad888465bd5187` |
| `tests/fixtures/wf_gate/u2/unit_isolation.py` | `c54108b464985569597d6f5df9a617228eff0843044e727e4e72fc80d836bd74` |
| `tests/fixtures/wf_gate/u3/u3_doubles.py` | `cd6b073dc73841285c706b9c2794499b539fc1b0cee106f44a3d9860d6459281` |
| `tests/fixtures/wf_gate/u4/u4_fixtures.py` | `d32fc3625156c6d556d8bdb39c6201c7110b5be270724067845131968c0298f2` |
| `tests/test_gate_reservation.py` | `ef9dde8057a0325eedee556de39ee048b4a2fa5c53a1be1825da6a6d905d9ca1` |
| `tests/test_search_horizon.py` | `23911f5748de613779537e5724c5d82519cf83d117c1b894dd46901bc647b68a` |
| `tests/test_step2_provenance.py` | `9666d33beccf442fd00e6ae4fe66cfb28c5e5a6f72d6dec6e3e677fd5515a008` |
| `tests/test_walk_forward_gate_apply.py` | `a98f53cad7d9c3e36a18650509a71e6477b31a7e1adb071909bc126e902d3b4a` |
| `tests/test_walk_forward_gate_attack_apply.py` | `7c4866bb82ba5c985ce023428641bfae24ea28cc719b87df2ba5941f03d744dc` |
| `tests/test_walk_forward_gate_attack_bar.py` | `c436c840ced62ff02af06c450fb4717fe34d1109887e87bb296dc8ad09ac1630` |
| `tests/test_walk_forward_gate_attack_failopen.py` | `e36858a824ad0fe1163e4105b46b5b709b2fbc0fd6e1b458dded446b7bfb7805` |
| `tests/test_walk_forward_gate_attack_leak.py` | `affcd94a7f1ce11f17f6f4073a60ff94a8cd66e212919658643d40cde89d4b2a` |
| `tests/test_walk_forward_gate_attack_res.py` | `3c5e9ee1f61ce90a4ac0902db45e2fd1c4071691a0ee8e07ba4a9f5b9574909b` |
| `tests/test_walk_forward_gate_attack_stats.py` | `66f9b36d16704dd0603d131816731df7a41037d5c31dce213a55a1b45bd6adde` |
| `tests/test_walk_forward_gate_blind.py` | `e0f923294fb6d89f42c23055c04558e8c24ab365dd48206f8b2b41dc6a2da7a0` |
| `tests/test_walk_forward_gate_core.py` | `f23c7a14775ebb127c32e46f6d2169a4db90735e838f4b41a03675ff20bf362a` |
| `tests/test_walk_forward_gate_e2e.py` | `2070488290a2a7c3cfa865e947db082e4d5b201f856f8e1bcae0ddc7f4ff6833` |
| `tests/test_walk_forward_gate_loop_hook.py` | `fcbbafee9656f7df043d97c677b1b751b870d112c02a7718389ce024b973c32b` |
| `tests/test_walk_forward_gate_s99f3.py` | `a554168de46bb0f93d4295848cbf8687e23062947317b02496e5815f5cbf4559` |
| `tests/test_walk_forward_gate_stats.py` | `db68ae1dc035a293c33d69efc36b4ae356fc522858acc5d0549bc44ea1453aac` |
| `utils/gate_reservation.py` | `125d7b23b755fa7188f7adaa2f6e72e8440d16321535048e15320f932e812b4d` |
| `utils/search_horizon.py` | `89ca1243dd2493bea355e446cc844872697d04c7a9af303510e7c54950da46ef` |
| `utils/step2_provenance.py` | `0be333441edbc695e328932d35c0fffa0ce4f6a7baa710474812d076df268e91` |
