# READY: item 7 Lane 1, fix pass 2 for attack 4 (s109n, 2026-12-06)

Task `s109n-item7-fixpass2`, kind build. Folder `/home/michael/tfm_worktrees/s109n` (= `/mnt/scratch/tfm_worktrees/s109n`),
cloned `--shared` from `/home/michael/distributed_prng_analysis` at `1637ebe`. Nothing was committed, pushed or relayed.
No GPU was used and no pipeline was run. `/tmp/agent_halt` was not touched, and `~/bin/tfm_state_backup.sh` was not
edited. Nothing was written outside the folder: TMPDIR and pytest `--basetemp` were in `tmp/`.

## Prior record

- **Searched:** `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/exchange/`, `docs/drafts/item7_v1/` and
  `docs/TODO_CONSOLIDATED.md`.
- **Terms:** `CONFIG_NOT_AS_LOADED`, `load_records_capped`, `declared_dataset_sha256`, `journal_torn`, `A4-1`, `A4-2`,
  `A4-3`, `A4-4`, `fixpass2`, `s109n`.
- **Result:** no hits, except `journal_torn` in `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md`. That is where
  the gate's torn-append folder was introduced. No earlier work on these findings exists.
- **Documents read (sha256):**
  - s109e's `READY_ITEM7_FIXPASS_20261205.md`: `a7548523…e0dc9`.
  - s109y's `ATTACK4_ITEM7_FIXPASS_20261205.md` (in s109y's folder): `554c7a78…5b7c7`.
  - s109e's `fixpass_s109e/landing_sha256.txt`: `b16dfb93…f337`.
  - `tests/attack4_item7/test_attack4.py`: `1db1a5cd8dca659bf80cb825cad528c08f3913118021ebc12b34d704e86e298b`,
    copied unchanged.
- **Rulings applied:** owner 2026-12-05 21:12 (fix before the next run) and 22:10 (attack, then fix, then a narrow
  re-attack). The owner rules the attack cites (F5, R7, 3q-3, R12) are as s109y's report quotes them.

## 0. Summary

- **Fixed:** all 12 attack-4 tests that have one clear fix now pass. Those are A4-1b, A4-1c, A4-2a, A4-2b,
  A4-2c ×3, A4-3a ×2, A4-3b, A4-4b and A4-4c.
- **Still red in s109y's file, and why:**
  - **A4-2d** is not built, by order. It now fails for another reason: its named twin configs are refused
    `CONFIG_NOT_COMMITTED`, and the test does not catch that. The route itself is still open by other means
    (§2.6, owner question 1).
  - **`test_C4_3a`** is s109y's control, and it reds by design. It asserts that the FAIL hash can still be
    recovered from the saved view, which is the leak A4-3a fixes. It now gets an IndexError, because no line after
    the cut is saved.
- **Attack files:**
  - s106x's attack3 file: 8/8 with the v3 backup.
  - s109y's attack4 file: 74 passed, 2 failed (the two above). Before the fixes it was 63 passed, 13 failed.
- **New suite:** `tests/test_walk_forward_gate_fixpass2_s109n.py`, 41 passed and 1 strict xfail (the open A4-2d
  route).
- **Mutants:** 28 of 29 killed. The survivor, N02, is equivalent in every caller (§3.3).
- **Regression:** every regression suite keeps its count (§3.2).
- **Backup patch:** v3 is `fixpass2_s109n/R1_tfm_state_backup_gate_state_v3.patch`, sha256 `49b778ff…7099`. Applied
  to the live script, it gives `32a22654…2eec`.

## 1. Base check

- `git clone -q --shared /home/michael/distributed_prng_analysis /home/michael/tfm_worktrees/s109n`, HEAD `1637ebe`.
- s109e's 132 paths were copied with `rsync --files-from`: the 130 rows of `landing_sha256.txt`, that file, and the
  READY report. `sha256sum -c --quiet docs/drafts/item7_v1/fixpass_s109e/landing_sha256.txt` printed nothing and
  exited 0.
- The tree before my edits was frozen with rsync as `.proof/base_tree` (not landed).
- s109y's run reproduced on that frozen base: `test_attack4.py` gave **13 failed, 63 passed**
  (`tmp/res/base_tree__test_attack4.log`), and attack3 gave 8 passed.
- **Runner** (`tmp/one.sh`, `tmp/batch.sh`; not landed). One suite per process and at most 3 lanes, as the brief
  asks. Each lane has its own TMPDIR, `WF_GATE_BLIND_ROOT`, `LOOP_TEST_DIR` and `--basetemp`. `PYTHONPATH=tmp/site`
  holds a sitecustomize copied from s109y's, which points `agents.walk_forward_gate_io.AGENT_HALT_PATH` at an
  absent lane path (`S109N_LANE_HALT`). `S106X_PATCHED_BACKUP` names the backup script that the attack files
  exec block 2b from:
  - `tmp/r1v2/bin/tfm_state_backup.sh` is the live script with the v2 patch. Its sha256 is `e2bea6d6…6d86d`, which
    matches s109e.
  - `tmp/r1v3/bin/tfm_state_backup.sh` is the live script with the v3 patch.

## 2. Changes, with file:line

Three of s109e's files changed. The rest of the 130 are byte-identical to s109e (§5). Diff against the base, as
added/removed lines:
- `agents/walk_forward_gate.py`: +132/−6.
- `utils/gate_reservation.py`: +60/−5.
- `scripts/diagnostics/e2e_build_run_copy.py`: +82/−5.

### 2.1 A4-1b/c: the config a try uses must be the committed file as loaded (owner F5)

- `utils/gate_reservation.py:361-388` `require_committed_config` reads the named file **once**
  (`named_bytes = named_p.read_bytes()`, `:373`). It compares the keys of those bytes
  (`_raw_config_object(p, data)`, `:335`) and returns their sha256 (`"config_sha256"`, `:386`).
- `agents/walk_forward_gate.py:406-438` `_require_config_in_use(cfg, where, checked_sha256)` refuses
  **CONFIG_NOT_AS_LOADED** when:
  - the dict has no `_config_path` or `_config_sha256`;
  - the checked bytes are not the bytes the dict was loaded from;
  - the file no longer loads;
  - the file's sha256 now differs.

  It returns the freshly loaded dict.
- `agents/walk_forward_gate.py:441-450` `_require_dict_is_file` compares every key as canonical JSON, so `1` and
  `1.0` differ, and so do `0.5` and `0.05`. It names the differing keys, never their values.
- **declare_try**, `agents/walk_forward_gate.py:690-700`: F5 runs, then both checks. They run before any journal
  line is written.
- **run_try**, `agents/walk_forward_gate.py:1931-1939`: the declared `config_sha256` must be the dict's. Then both
  checks run again. On a mismatch the try ends **ERROR** before any child runs (`gate_result` children `[]`).
- **Consequence:** a long-running `--serve` process (`scripts/walk_forward_gate.py:61`) must be restarted after any
  edit of the config file. Until then its tries are refused.

### 2.2 A4-2a/b: calibration only under the committed config (owner F5)

- `agents/walk_forward_gate.py:1689-1702` `run_calibration` runs `require_committed_config` and then
  `_require_config_in_use` (the file must be the loaded bytes). Both happen before any work, runs.jsonl line or
  record. A named config (another pools file, 10 replicates, an n_min twin, even another `description`) is
  refused `CONFIG_NOT_COMMITTED`.
- **No dict compare here, on purpose.** The committed file with a seed or replicate count named through the dict is
  still allowed. s109e's tests, stats' `short` dict and s109e's owner question 2 rely on that, and the seed stays
  fixed by R7.
- **Rejected alternative:** "calibration_for counts only records under the committed config sha256". Every later
  committed config edit, even one to `description`, would then make the geometry's existing run count for nothing,
  while it still fixes the seed. That would burn the geometry.

### 2.3 A4-2c: the seed-fixing first run is also read from the write-once records (owner R7)

- `agents/walk_forward_gate.py:1617-1651` `_seed_fixing_record` finds the earliest record in
  `calibration/records/` for the geometry, by `created_utc` (microseconds). It is a **problem** (fail closed) when:
  - a record does not parse;
  - a record is not named by its own sha256;
  - a record has no `created_utc`;
  - two records share the earliest time with different seeds.
- `agents/walk_forward_gate.py:1654-1680` `_seed_fixed_mismatch` works as follows:
  - a record problem lets no seed through;
  - when both the first runs.jsonl line and the earliest record exist, they must name the same seed. Otherwise the
    reason is "runs.jsonl was changed", and no seed counts;
  - the seed source is the runs.jsonl line if present, otherwise the record.
- **Effect:**
  - Deleting runs.jsonl, or starting a new file, leaves the earliest record fixing the seed.
  - Moving or dropping a line makes the two sources disagree, and then nothing counts. It is fail closed, and the
    owner must resolve it.
- **Rejected alternative:** a hash chain and head mark on runs.jsonl. s109e's tests write runs.jsonl lines by hand,
  and the records are already write-once and named by sha256.
- **Limit:** deleting the records too (they are mode 0444, but the owner's own files) still resets the geometry.
  UNVERIFIED as an attack, §6.

### 2.4 A4-3a/b: backup patch v3 (owner 3q-3)

The v3 patch is next to v2: `docs/drafts/item7_v1/fixpass2_s109n/R1_tfm_state_backup_gate_state_v3.patch`. It
has two hunks, `@@ -241,6 +241,151 @@` and `@@ -534,6 +679,7 @@`. Line numbers below are in the patched script
`tmp/r1v3/bin/tfm_state_backup.sh`.

- **Closure by span (A4-3b).**
  - `gate_span` (`:293`) accepts only a list of two ints.
  - In `gate_journal_view` (`:299`), each line's span is its own `span`, or else the span of the latest
    `TRY_DECLARED` before it for the same (slice, try_index).
  - Closed spans are the spans of `TRY_ENDED` lines with `slice_state CLOSED`.
  - A line whose span cannot be found counts as open (fail closed).
- **Cut, not rewrite (A4-3a).** The first line on a span that is not closed, with `skipped_draws` or a verdict other
  than its published one, cuts the journal. The saved view is the lines **before** it, and nothing from that line
  on is saved.
- **The head is not saved when the journal is cut.** `journal.head.json` and `journal.head.json.refused.*` are
  withheld (`gate_head_ok`, `:369`).
- **Why the cut.** Each later line carries the sha256 of the line before it, and the head carries the last one's.
  So any saved line after the sealed one, or the head, would let a guess of the sealed line be checked.
- **Where the view is written.** It goes to `WORK/gate_journal_view/journal.jsonl` (file 0600, folder 0700). The
  `EXCLUDED` line records that the journal is saved only up to its first sealed line, without the line count.
- **`journal_torn/` is never saved** (`gate_state_sealed`, `:284`). A torn append can hold a sealed `TRY_ENDED`.
- **An unparseable journal** is withheld together with its head (as in v2).
- The README text in hunk 2 was updated to match.
- **Checks:** `bash -n` passes, and the embedded Python compiles. Re-applying the patch to the live script
  (`8522f250…487e`) gives `32a2265408f2205432960d1865273b9bf661e7797ebdd896a96c2c0390d02eec` both times.

### 2.5 A4-4b / A4-4c: the builder's dataset in a gate try (owner R12)

- **A4-4b.**
  - `utils/gate_reservation.py:429-436` `load_records_capped(path, n)` returns (records 0..n-1, whether there is
    more).
  - The core reader `_records_prefix` (`:444-522`) decodes record by record. After record n-1 it looks only at the
    next non-space character: `]` means no more, `,` means more. Record n is never decoded.
  - A non-list file is refused `KEY_MAP_UNVERIFIED`; it is not read whole.
  - `_load_key_prefix` (`:439`) stays a thin wrapper with s109e's signature, so s109e's spy test is unchanged.
- **In the builder:**
  - In a gate try, `main` sets `_GATE_ROW_CAP = origin` around `load_dataset` (`e2e_build_run_copy.py:286-319`,
    reset in `finally`). `load_dataset` (`:169-180`) then decodes at most `origin` records.
  - A longer file is refused `DATASET_PAST_ORIGIN … (rows past the origin were not read)` (`:336-341`).
  - A gate try without `--holdout-end-index` is refused before `--dataset` is read. If the try itself does not
    verify (ended, unknown or changed), its own `GATE_TRY_UNVERIFIED` refusal comes first (`:292-313`; the child token is taken from the hook context, as `main` does later). That keeps
    attack2's `test_X1_CONTROL_builder_ended_try_refuses` on its code (§3.2).
- **A4-4c.** `--dataset-prefix-of` is bound by sha256 only (`e2e_build_run_copy.py:438-454`). The file must be
  either the try's declared dataset or the reserved dataset:
  - The declared dataset comes from `utils/gate_reservation.py:774-795` `declared_dataset_sha256`. It verifies the
    try, re-reads the declaration, checks its sha256, and returns `dataset.sha256`.
  - The reserved dataset is `reservation.dataset_sha256`.
  - Anything else is refused `DATASET_PREFIX_MISMATCH … bound by sha256 only`, even when the keys match
    (`key_prefix`).

### 2.6 A4-2d: not built (owner choice), and what is still open

After §2.2 the attack test's own route (four named n_min twin configs) is refused `CONFIG_NOT_COMMITTED`. The test
does not catch that, so it now errors on that line, not on the seed. The finding itself still stands by three
routes:
1. The committed **file** with `n_min` named through the dict (`dict(cfg, n_min=999)`). `run_calibration` does not
   compare the dict (§2.2). My strict xfail `test_A4_2d_open_twin_geometry_through_the_dict_is_not_seed_fixing`
   records this route.
2. An owner commit of another n_min.
3. Another state folder, or calling `gstats.calibrate` directly. No journal can see these (s109y's limit).

The options are written in §8 Q1.

## 3. Tests: before and after

### 3.1 Attack files

| File | Base (s109e's set, v2 backup) | After (this set, v3 backup) |
|---|---|---|
| s109y `tests/attack4_item7/test_attack4.py` | 13 failed, 63 passed | **2 failed, 74 passed** (A4-2d; C4_3a by design) |
| s106x `tests/attack3_item7/test_attack3.py` | 8 passed | 8 passed |

The 12 A4 tests that went from red to green:
- A4-1b and A4-1c;
- A4-2a and A4-2b;
- A4-2c delete_runs_jsonl, move_777_line_first and second_runs_file;
- A4-3a error and insufficient;
- A4-3b;
- A4-4b and A4-4c.

Logs: `tmp/res/base_tree__test_attack4.log`, `tmp/res/s109n__test_attack4_h.log`.

### 3.2 Every suite, one per process, ≤3 lanes

"Before" is the count in s109y's Regression table (marked y) or in s109e's report (marked e), plus my own
base-tree runs of the six attack files. "After" is on the final code. Every log listed was started after the last
edit to the file it tests.

| Suite | Before | After | Log `tmp/res/s109n__…` |
|---|---|---|---|
| fixpass_s109e | 27 (y) | 27 | `test_walk_forward_gate_fixpass_s109e_h.log` |
| crosscheck_s106a | 43 (y) | 43 | `test_walk_forward_gate_crosscheck_s106a.log` |
| core | 28 (y) | 28 | `test_walk_forward_gate_core.log` |
| core, `WF_GATE_U2_REAL_UNITS=1` | 28 (y) | 28 | `test_walk_forward_gate_core_real.log` |
| stats | 19 (y) | 19 | `test_walk_forward_gate_stats.log` |
| gate_reservation | 27 (y) | 27 | `test_gate_reservation_h.log` |
| owner_s104a | 15 (y) | 15 | `test_walk_forward_gate_owner_s104a.log` |
| final3_s105a | 4 (y) | 4 | `test_walk_forward_gate_final3_s105a.log` |
| s99f3 | 5 (y) | 5 | `test_walk_forward_gate_s99f3_h.log` |
| apply | 77 + 1 skip (y) | 77 + 1 skip | `test_walk_forward_gate_apply.log` |
| blind | 226 (e) | 226 | `test_walk_forward_gate_blind.log` |
| loop_hook | 17 (e) | 17 | `test_walk_forward_gate_loop_hook_f.log` |
| attack2_item7 (directory, one process) | 77 + 1 skip (e) | 77 + 1 skip | `attack2_item7_h.log` |
| e2e | 10 (e) | 10 | `test_walk_forward_gate_e2e_h.log` |
| attack_apply | 47 + 1 xfail | 47 + 1 xfail | `test_walk_forward_gate_attack_apply_f.log` |
| attack_bar | 13 | 13 | `…attack_bar_f.log` |
| attack_failopen | 16 | 16 | `…attack_failopen_f.log` |
| attack_leak | 11 | 11 | `…attack_leak_h.log` |
| attack_res | 24 | 24 | `…attack_res_f.log` |
| attack_stats | 58 | 58 | `…attack_stats_f.log` |
| **new** fixpass2_s109n | n/a | 41 + 1 strict xfail | `test_walk_forward_gate_fixpass2_s109n_h.log` |

Three process notes:
- **An early smoke batch mixed code versions.** It started before my last `_records_prefix` refactor, and its
  fixpass_s109e run failed 2 tests, both on the spy's signature. That run is superseded by the `_h` run above.
- **I stopped the smoke batch on purpose.** I stopped it with `pkill -f` on its xargs, so that the final run could
  be on the final code. A follow-up `kill` of its three running suites (e2e, stats, blind) was denied by the
  session's permission check, so I let them run to the end. Their logs are used above, because all three
  started after the last edit to the code they test.
- **attack2 went red once on the final regression.** On the `_f` run it had 1 failure: `test_X1_CONTROL_builder_ended_try_refuses`
  expected `GATE_TRY_UNVERIFIED`, and my new origin refusal came first. The builder fix in §2.5 puts the try's own
  refusal first. The first version of that fix verified the try without its child token, so my own `test_A4_4b_gate_try_without_origin_is_refused_before_reading` failed on the `_g` run (`GATE_TRY_UNVERIFIED … child token`). It now takes the token from the hook context. The `_h` runs (every suite that uses the builder: e2e, attack2, attack3, attack4, gate_reservation, attack_leak, fixpass_s109e, s99f3 and the new file) are on the final builder, and the mutants were re-run on it too.

### 3.3 Mutants

`docs/drafts/item7_v1/fixpass2_s109n/mutants_s109n.py` makes one exact replacement per mutant in a fresh rsync lane,
3 lanes at a time. The target is the new test file. Results are in `mutants_result.txt`.

- **28 of 29 killed. None was NOT_APPLIED.**
- **Survivor N02** (`fresh["_config_sha256"] != sha` disabled) is equivalent in every caller:
  - In declare_try and run_calibration, the F5 bytes check (`checked_sha256`, killed as N01) refuses first.
  - In run_try, `_require_dict_is_file` compares `_config_sha256` as a key, so a changed file is refused there.
  - It only narrows the time between the F5 read and the fresh load. I kept it as defence in depth.
- **N15 survived the first round:** keeping the lines after the cut was not caught, because in every scenario the
  sealed line was the last one. I added `test_A4_3a_lines_after_the_sealed_line_are_not_saved`, and N15 is now
  killed.
- **s109e's mutant M16** (the text `if args.gate_try is not None and len(dataset) != E:`) no longer applies: that
  line now also checks `rows_beyond_cap` (`e2e_build_run_copy.py:336`). My N24 covers it.

## 4. Side effects, process record

- **Message and behaviour changes.**
  - New refusal code text `CONFIG_NOT_AS_LOADED` (a `TryRefused`/`GateError` code string; no enum was added).
  - `run_calibration` now refuses every named config. **Calibration therefore can only pass after the owner
    commits `calibration_real_arm_pools`** into the committed config (it was already required there).
- **What was written:**
  - Only inside the folder. The `__pycache__` folders under the tree are git-ignored, and come from e2e child
    processes that run without `-B`.
  - `data/wf_gate/e2e_test_*` is from the e2e suite, inside the folder and git-ignored as before.
- **Not touched:** `/tmp/agent_halt`, `~/bin/tfm_state_backup.sh` (sha256 `8522f250…487e` before and after),
  `docs/TODO_CONSOLIDATED.md` and `/home/michael/distributed_prng_analysis`.
- **No real draw value** was read or printed. All data is synthetic fixtures.
- **Processes:** at the end of the turn none of mine were running (`pgrep -af tfm_worktrees/s109n` printed only the
  API-agent worker that runs this session).

## 5. Files to land, with sha256

The full list is `docs/drafts/item7_v1/fixpass2_s109n/landing_sha256.txt`, in `sha256sum` format, run from the
repository root. It holds:
- s109e's 130 rows, with my final versions of the three changed files;
- s109e's landing file and READY report;
- my new files: the new test file, s109y's attack4 file (unchanged), the v3 patch, and the mutant script and its
  result.

It does not list itself or this report. See §5a for the values.

### 5a. Changed and new rows

| Path | sha256 | |
|---|---|---|
| `agents/walk_forward_gate.py` | `f10e75b4a60d1e1c3bee9b327ca094ef846a410e3db04704ae20cb79a495c110` | changed |
| `utils/gate_reservation.py` | `d66c70e4615ea29335bfdbfd625b73834d1099eea893ea72bf6e4ef938cf9f15` | changed |
| `scripts/diagnostics/e2e_build_run_copy.py` | `e61a0a475d73b271c6f2398c624e786bce4c0dd235a31b8dd0969288c0f04d7e` | changed |
| `tests/test_walk_forward_gate_fixpass2_s109n.py` | `9994705057f5e1cc3576c8db52af04722923e583bca31d355b9666593e281683` | new |
| `tests/attack4_item7/test_attack4.py` | `1db1a5cd8dca659bf80cb825cad528c08f3913118021ebc12b34d704e86e298b` | new |
| `docs/drafts/item7_v1/fixpass2_s109n/R1_tfm_state_backup_gate_state_v3.patch` | `49b778ff993902dc25b154ce4b99052f22143cd578a2539b9a96e30bf9387099` | new |
| `docs/drafts/item7_v1/fixpass2_s109n/mutants_s109n.py` | `d24f3699b1e3848c66e683fee373b2b7cf77ad415a64849b7d5283c892d394b1` | new |
| `docs/drafts/item7_v1/fixpass2_s109n/mutants_result.txt` | `3a70b7a490817658f7c436fed7fbd3f72a3f151dc1bcfb16d37e523033eae5ff` | new |

The landing file has 137 rows. `sha256sum -c --quiet docs/drafts/item7_v1/fixpass2_s109n/landing_sha256.txt` printed nothing and exited 0. The other 127 of s109e's rows are byte-identical to s109e's values. Patched backup script (not landed; for checking): `32a2265408f2205432960d1865273b9bf661e7797ebdd896a96c2c0390d02eec`.

## 5b. The v3 patch

`docs/drafts/item7_v1/fixpass2_s109n/R1_tfm_state_backup_gate_state_v3.patch`, sha256 `49b778ff993902dc25b154ce4b99052f22143cd578a2539b9a96e30bf9387099`. It is made against the live `~/bin/tfm_state_backup.sh` (`8522f250…487e`, not edited) and replaces s109e's v2. To apply it, the owner runs `patch` from `~` (`a/bin/…`, `b/bin/…` labels, `-p1`). The full text:

```diff
--- a/bin/tfm_state_backup.sh
+++ b/bin/tfm_state_backup.sh
@@ -241,6 +241,151 @@
 if os.path.isdir(INBOX):
     walk_tree(INBOX, "inbox")
 
+# 2b. ~/tfm_gate_state: the item 7 walk-forward gate's state folder (owner R1 2026-12-05;
+#     configs/walk_forward_gate.json "state_root"), EXCEPT the sealed per-try results (owner 3q-3
+#     2026-12-05). The gate keeps one folder per try, tries/<slice>/<i>/ (mode 0700), and moves a
+#     crashed try's folder to tries/<slice>/orphans/<i>_<time>/. In such a folder only the two files
+#     written before any child runs are saved: declaration.json (bound to the journal's
+#     TRY_DECLARED line) and arms_file.json (made from it). Everything else under tries/ is a sealed
+#     result and is never copied: gate_result.json, gate_result.pre_reconcile_<time>.json, wf.log,
+#     grade/<arm>/origin_<j>/, and any file a later gate version adds there (a keep-list, not a
+#     drop-list). One MANIFEST_EXCLUDED line records the withheld results without their names,
+#     sizes or count (a size or a file count can tell a FAIL from an ERROR).
+#     [s109e A3-3, s109n A4-3a/b, patch v3] journal.jsonl: under the default journal shape (brief)
+#     a TRY_ENDED line holds the true verdict (FAIL/INSUFFICIENT/ERROR) and skipped_draws (owner
+#     P1, 3q-2). That is sealed while the try's SPAN is open. A line is open unless a TRY_ENDED
+#     line for the same span says slice_state CLOSED: closure is keyed by span, as the gate keys
+#     it (agents/walk_forward_gate.py _slice_view), never by slice name, so a name reused for a new
+#     span is open (A4-3b). A line whose span cannot be found is treated as open (fail closed).
+#     Each journal line carries prev_sha256 = the sha256 of the line before it, and
+#     journal.head.json the last line's sha256, and the lines are canonical JSON, so a rewritten
+#     line's original can be found by trying the few sealed verdicts and counters against those
+#     hashes (A4-3a). So while any line is open and carries a verdict other than its published
+#     one, or skipped_draws: the journal is saved only UP TO (not including) the first such line,
+#     and journal.head.json, journal.head.json.refused.<time> and every later line are not saved.
+#     Nothing saved then names a hash of a sealed line. When no line needs it (the masked shape,
+#     or every such span closed) the journal and its head are saved unchanged. The cut view is
+#     written under the backup's own work folder (WORK/gate_journal_view, mode 0700) and is a
+#     record, not a restore source (MANIFEST_EXCLUDED says so, without a line count). A journal
+#     that does not parse line by line is not saved at all, nor its head (a sealed subtype cannot
+#     be ruled out). journal_torn/ (bytes of an append cut by a crash; never durable, so never
+#     part of the journal) is never saved: such bytes can be a sealed TRY_ENDED line. The rest of
+#     the folder (locks, STOP history, active.json, blobs/, checkpoints/, staging/, calibration/,
+#     ledgers) is saved like ~/tfm_inbox.
+import json as _gate_json
+GATE_STATE = os.path.join(HOME, "tfm_gate_state")
+GATE_TRY_KEEP = {"declaration.json", "arms_file.json"}
+GATE_JOURNAL = "journal.jsonl"
+GATE_HEAD_PREFIX = "journal.head"
+GATE_TORN_DIR = "journal_torn"
+GATE_VIEW_DIR = os.path.join(globals().get("WORK") or os.path.join(HOME, ".cache", "tfm_state_backup"),
+                             "gate_journal_view")
+
+def gate_state_sealed(rel):
+    parts = rel.split(os.sep)
+    if parts[0] == GATE_TORN_DIR:
+        return True
+    if parts[0] != "tries":
+        return False
+    in_try_dir = len(parts) == 4 or (len(parts) == 5 and parts[2] == "orphans")
+    return not (in_try_dir and parts[-1] in GATE_TRY_KEEP)
+
+def gate_span(v):
+    if isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) and not isinstance(x, bool)
+                                                   for x in v):
+        return (v[0], v[1])
+    return None
+
+def gate_journal_view(src):
+    """(bytes, cut) of what may be saved, or None when the journal does not parse. cut is True
+    when the journal had to be cut before its first sealed line (then its head is withheld)."""
+    try:
+        with open(src, "rb") as fh:
+            raw = fh.read()
+    except OSError:
+        return None
+    lines = raw.splitlines()
+    recs = []
+    for ln in lines:
+        if not ln.strip():
+            recs.append(None)
+            continue
+        try:
+            recs.append(_gate_json.loads(ln))
+        except ValueError:
+            return None
+    # the span of each line: its own "span", else the span of the latest TRY_DECLARED before it
+    # for the same (slice, try_index); None when neither is found
+    decl, spans = {}, []
+    for o in recs:
+        sp = None
+        if isinstance(o, dict):
+            key = (repr(o.get("slice")), repr(o.get("try_index")))
+            sp = gate_span(o.get("span"))
+            if o.get("type") == "TRY_DECLARED" and sp is not None:
+                decl[key] = sp
+            if sp is None and "span" not in o:
+                sp = decl.get(key)
+        spans.append(sp)
+    closed = {sp for o, sp in zip(recs, spans) if sp is not None and isinstance(o, dict)
+              and o.get("type") == "TRY_ENDED" and o.get("slice_state") == "CLOSED"}
+    for i, (o, sp) in enumerate(zip(recs, spans)):
+        if not isinstance(o, dict) or ("verdict" not in o and "skipped_draws" not in o):
+            continue
+        if sp is not None and sp in closed:
+            continue
+        if "skipped_draws" in o or o.get("verdict") != o.get("published", "WITHHELD"):
+            keep = lines[:i]
+            return b"".join(x + b"\n" for x in keep), True
+    return raw, False
+
+def gate_add_journal(src, dest, got):
+    if got is None:
+        EXCLUDED.append((src, -1, "gate journal and its head withheld (s109e A3-3): it does not "
+                                  "parse line by line, so a sealed verdict subtype cannot be ruled out"))
+        return
+    data, cut = got
+    if not cut:
+        add_file(src, dest)
+        return
+    os.makedirs(GATE_VIEW_DIR, mode=0o700, exist_ok=True)
+    view = os.path.join(GATE_VIEW_DIR, GATE_JOURNAL)
+    tmpv = view + ".tmp"
+    fd = os.open(tmpv, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
+    with os.fdopen(fd, "wb") as fh:
+        fh.write(data)
+    os.replace(tmpv, view)
+    add_file(view, dest)
+    EXCLUDED.append((src, -1, "gate journal saved only up to its first line that is sealed while "
+                              "its span is OPEN (owner 3q-3; s109e A3-3, s109n A4-3a): that line, "
+                              "every later line and journal.head.json are not saved (their hashes "
+                              "would name the sealed line); a record, not a restore source"))
+
+if os.path.isdir(GATE_STATE):
+    gate_withheld = 0
+    gate_got = None
+    if os.path.isfile(os.path.join(GATE_STATE, GATE_JOURNAL)):
+        gate_got = gate_journal_view(os.path.join(GATE_STATE, GATE_JOURNAL))
+    gate_head_ok = os.path.isfile(os.path.join(GATE_STATE, GATE_JOURNAL)) is False or \
+        (gate_got is not None and not gate_got[1])
+    for dp, dn, fn in os.walk(GATE_STATE, followlinks=False):
+        dn[:] = sorted(d for d in dn if d != ".git")
+        for f in sorted(fn):
+            src = os.path.join(dp, f)
+            rel = os.path.relpath(src, GATE_STATE)
+            if gate_state_sealed(rel):
+                gate_withheld += 1
+            elif rel == GATE_JOURNAL:
+                gate_add_journal(src, os.path.join("gate_state", rel), gate_got)
+            elif rel.startswith(GATE_HEAD_PREFIX) and not gate_head_ok:
+                pass                                  # recorded by gate_add_journal's line
+            else:
+                add_file(src, os.path.join("gate_state", rel))
+    if gate_withheld:
+        EXCLUDED.append((os.path.join(GATE_STATE, "tries") + "/", -1,
+                         "gate sealed per-try results (owner 3q-3) and journal_torn/: not saved "
+                         "in either copy; names, sizes and count withheld"))
+
 # 3. main-tree git-ignored config/state (read-only listing)
 CONFIG_DIRS = {"", ".claude", "agent_manifests", "config_manifests"}
 CONFIG_EXT = {".json", ".jsonl", ".yaml", ".yml", ".toml", ".conf", ".cfg", ".ini", ".txt"}
@@ -534,6 +679,7 @@
 main/logs/      = ~/distributed_prng_analysis/logs/
 main/config/    = git-ignored small config/state files of ~/distributed_prng_analysis (same relative paths)
 inbox/          = ~/tfm_inbox/
+gate_state/     = ~/tfm_gate_state/ except the sealed per-try results (tries/<slice>/<i>/ keeps declaration.json and arms_file.json only) and journal_torn/; while a try's span is OPEN with a sealed verdict, journal.jsonl stops before that try's TRY_ENDED line and journal.head.json is not saved
 miner_ledger/   = consistent copy of ~/miner_staging/miner_ledger.db (copy 1 only: over 95 MB)
 worktrees/<sub|api>/<name>/ = HEAD.txt, uncommitted.patch (git diff HEAD --binary),
                   drafts/ (docs/drafts files not identical to HEAD), untracked/ (non-ignored, < 5 MB),
```

## 6. UNVERIFIED

- **The A4-2d dict route is still open.** The committed file with `n_min` named through the dict is a separate seed
  key. A strict xfail records it, and nothing blocks it.
- **Deleting the calibration records** (owner-owned files, mode 0444) together with runs.jsonl resets a geometry's
  first run. I did not test it as an attack. No journal-based fix can stop someone who can delete the state folder.
- **The backup v3 was not run as a whole script.** Block 2b was exec'd from the patch's `+` lines (my tests) and
  from the patched script (attack3 and attack4, `S106X_PATCHED_BACKUP`), with `add_file`, `EXCLUDED` and `WORK`
  supplied. A full `--dry-run` would read `~` widely, so it was not run.
- **Whether `gate_result_sha256` in a sealed `TRY_ENDED` could be brute-forced** is moot under v3, because the line
  is not saved. I did not assess it otherwise.
- **`--serve` restart after a config edit** (§2.1) was found by reading only. No serve process was started.
- **s109e's open points stand as written** (apply under a named config; the vote child and the grader get the whole
  dataset).

## 7. Proposed TODO row text (for the agent editing `docs/TODO_CONSOLIDATED.md`; not edited here)

> Item 7 Lane 1, attack 4 (s109y) fixed except A4-2d (s109n, 2026-12-06). Report `docs/drafts/item7_v1/READY_ITEM7_FIXPASS2_20261206.md`. A4-1b/c (F5): declare_try and run_try refuse CONFIG_NOT_AS_LOADED unless the config file still has the bytes the dict was loaded from (the bytes F5 compared) and the dict equals the file as loaded; a --serve process must restart after a config edit. A4-2a/b (F5): run_calibration refuses a named config before any work. A4-2c (R7): the seed-fixing first run is also read from the write-once calibration records; runs.jsonl and records must agree, else no seed counts. A4-3a/b (3q-3): backup patch v3 (fixpass2_s109n/R1_..._v3.patch, replaces v2) cuts the saved journal before its first sealed line on an open span, withholds journal.head* and journal_torn/, and keys closure by span. A4-4b/c (R12): in a gate try the builder decodes at most origin records of --dataset and binds --dataset-prefix-of by sha256 only. s109y attack 74/76 (A4-2d open by owner choice; C4_3a control red by design), s106x attack 8/8, new suite 41 + 1 strict xfail, mutants 28/29 killed (1 equivalent); every regression suite keeps its count. Open: A4-2d (owner question), s109e's Q3 and Q4.

## 8. Questions for the owner

1. **A4-2d, seed shopping on outcome-equal geometries.** Not built, by order. There are two options:
   - **(a) One seed per state folder for all geometries.** The first calibration run in the folder, of any
     geometry, fixes the seed for every later geometry.
     - *For:* closes twin-geometry shopping (n_min, node_alpha, any key that leaves the outcome unchanged) without
       knowing which keys matter.
     - *Against:* a geometry change that the owner wants (new slice lengths, a new pass test) can never get a fresh
       seed in that folder, so a bad-luck first seed sticks for good. A new seed then needs a new state folder
       (how the gate treats a second folder for one config: UNVERIFIED).
   - **(b) Leave `n_min` (and any key that only gates `n < n_min`) out of the seed key**, keyed by geometry minus
     those keys.
     - *For:* the n_min twins in s109y's test share one seed, and other geometries keep their own seed.
     - *Against:* it closes only the keys someone has proved outcome-neutral. A future pass test that uses another
       such key reopens it. It also needs a proof per pass test that the key is neutral for the slice lengths in
       use, which s109y's control `test_C4_2d` shows only for block_signflip on slice A.

   Either way, route 1 in §2.6 (n_min through the dict) is closed by (a), and also by (b) for n_min. Routes 2 and
   3 stay outside the gate. This ties to s109e's Q2.
2. **s109e's Q1** (`named_config_free_keys`, committed `[]`) is unchanged in substance. Note that it now also governs
   calibration: a named config that differs only in `description` is refused there too.
3. **s109e's Q2** (short calibration runs with another seed): unchanged. They still run and still never count.
   With fix §2.3 they now also leave a record, and that record fixes the seed if runs.jsonl is lost. Under option
   (a) above, a short peek would fix the seed for the whole folder.
4. **s109e's Q3** (apply under a named config): **still open.** run_try now refuses a config other than the
   declared one (§2.1), but `apply` was not changed or checked (`agents/walk_forward_gate_apply.py`, by reading).
5. **s109e's Q4** (the vote child and grader get the whole dataset): unchanged. My A4-4b change caps only the
   builder's `--dataset`. The builder still hashes the whole declared file named by `--dataset-prefix-of` (sha256
   over the bytes, no records parsed past the prefix length).
