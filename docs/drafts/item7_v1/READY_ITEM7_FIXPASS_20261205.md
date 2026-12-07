# READY: item 7 Lane 1, fix pass for attack 3 (s109e, 2026-12-05)

## Prior record

**Searches run** (this clone; `S` as CLAUDE.md lists it):

```
S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"
grep -rlIE "<term>" $S          # and the same over docs/drafts/item7_v1 (outside fixpass_s109e/)
```

| Term | Hits |
|---|---|
| `named_config_free_keys\|require_committed_config\|CONFIG_NOT_COMMITTED` | 0 |
| `seed shop\|CALIBRATION_SEED_FIXED\|first calibration run` | 0 |
| `published-only\|journal view\|gate_journal_view` | 0 |
| `dataset_prefix\|DATASET_PAST_ORIGIN\|stops at the origin` | 0 |
| `A3-1\|A3-2\|A3-3\|A3-4\|ATTACK3_ITEM7` | 0 |

**Documents read** (only the sections needed):
- s106a's READY (`docs/drafts/item7_v1/READY_ITEM7_CROSSCHECK_20261205.md`, sha256
  `2ece128e8bfa92dd491ba7d4ffdcd08ce382e390ab63899c856abde91dc0e8b2`): prior record, §4, §5, §6, §8.
- s106x's attack report `/home/michael/tfm_worktrees/s106x/ATTACK3_ITEM7_LANE1_20261205.md`, all of it, and its tests
  `tests/attack3_item7/test_attack3.py` (sha256 `fdd3320802c2c9922d232844e5e5e38a579b51938e23dc3b9037d8481d06c899`).
- The three owner rulings, in full:
  - `logs/e2e_session/OWNER_RULING_item7_19q_20261205.txt` `3ed677a5467480732de1ada4a86c7260d9533836c1e693dcefef809586730ab6`
  - `logs/e2e_session/OWNER_RULING_item7_3q_20261205.txt` `84d78ca11eb12d4c3adfcb40e2a5ebf4a0977931cfe40ad590c326654c253f02`
  - `logs/e2e_session/OWNER_RULING_item7_s105a_3q_20261205.txt` `b6c24c2237701bfe28c4fa5c75325c8efb08bb2754004a66a1d53f12042deb7e`
- s104a's backup patch `docs/drafts/item7_v1/owner_answers_s104a/R1_tfm_state_backup_gate_state.patch` (sha256
  `6d82c170fbb1e09d62f9fff224d93458f5aaa743dc8807860c270660b7127450`); `~/bin/tfm_state_backup.sh` `:68-125`, `:180-240`,
  `:476-520` (read only).
- s103b's Beta R1 draft (`/home/michael/tfm_worktrees/s103b/docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v1.md`,
  sha256 `c3eff072105d56cf91cbcf74d14382244f233a9ab80c8585544c62ea2b2afcb8`), all of it.
- Gate code around each finding: `utils/gate_reservation.py` reservation and binding (`:280-470` before my edits),
  `agents/walk_forward_gate.py` loader, `declare_try`, calibration, `_end_try`, reconcile;
  `scripts/diagnostics/e2e_build_run_copy.py:230-470`; `scripts/diagnostics/e2e_walk_forward.py:176-200`, `:1940-2040`.

**Labels:**

| Item | Label |
|---|---|
| A3-1 F5 compared only the reservation part of a named config | ALREADY RECORDED (s106x ATTACK3 A3-1); fixed here. The ruling is F5 (19q). |
| A3-2 calibration runs below full let the seed be shopped | ALREADY RECORDED (s106x A3-2); fixed here. The ruling is R7 (19q). |
| A3-3 the backup copied the journal with the sealed subtype | ALREADY RECORDED (s106x A3-3); fixed here, in the backup patch, which is the option that changes no ruling (see §2). |
| A3-4 the builder in a gate try loaded the whole dataset | ALREADY RECORDED (s106x A3-4); fixed here. The ruling is R12 (19q). |
| New setting `named_config_free_keys` (committed `[]`) | NEW (my design choice, following "every value a setting"). Question 1. |
| The prefix binding failed in the real e2e try when the config names no reserved-file path | NEW, found and fixed during this pass (§2 A3-4, §4). |
| `apply` reads the config it is run with, not the try's declared config | NEW observation, by reading only. Not changed (outside the four findings). Question 3. |
| The vote child and the grader still get the whole dataset in a gate try | ALREADY RECORDED (s106x A3-4, "Same pattern elsewhere"). Not changed. Question 4. |
| CHANGES A RULING | None. |

**Not searched:** Beta's exchange folder beyond `docs/exchange/`; Zeus; SER8; `~/tfm_state_backup`; git history
before `1637ebe`.

## 0. Summary

**This is a restart after a crash.** The first run of this task stopped at about 23:08 on 2026-12-05, when the Zeus
host went down hard (owner ruling `logs/e2e_session/OWNER_RULING_reboot_option2_20261205.txt`, sha256 `625bacb72d42509fad346d80a471362e9db09dbd565ca983886069152afa283e`).
The restarted run (from 23:21) checked every file of the first run (§1a) and threw away every test result from before
the crash. Every test, self-test and mutant in §3 was run again after the restart. Pre-crash logs are kept apart in
`.proof/precrash/` and are not relied on.

Task `s109e-item7-fixpass`. Folder `/home/michael/tfm_worktrees/s109e` (resolves to `/mnt/scratch/tfm_worktrees/s109e`).
The clone is at `1637ebe` with s106a's 124 files laid on top, plus the changes below. Nothing was committed or pushed.
No GPU was used (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` empty in every run). No pipeline
was run. `~/bin/tfm_state_backup.sh` was not edited (sha256 `8522f250add97b34d545b4d72c2319dd1b02c5328fff957bd6ab9a00a740487e`,
read only).

In short: the four attack-3 findings are fixed. s106x's attack file now passes 8 of 8 (it was 5 failed, 3 passed).
My new suite has 27 tests, and 22 mutants were all killed. Every gate suite gives the same counts before and after
(W and G: §3).

## 1. Base check

- `git clone -q --shared /home/michael/distributed_prng_analysis /mnt/scratch/tfm_worktrees/s109e`, HEAD `1637ebe`.
- s106a's set: `git diff --name-only 1637ebe` plus `git ls-files -o --exclude-standard` in s106a's tree gives
  **124 paths**. That is s106a's 122 table rows, plus its `landing_sha256.txt` and its report. Each was copied with
  `cp -p`.
- **The hashes matched.** `sha256sum -c --quiet docs/drafts/item7_v1/crosscheck_s106a/landing_sha256.txt` gave
  **122 of 122 OK**. The landing file itself is `f9f08efa046849ecb558662a5e1b1494eac3b187ed2be71f48eb47d4cc755a5b`,
  the value s106a's report names. s106a's report, as laid on, is
  `2ece128e8bfa92dd491ba7d4ffdcd08ce382e390ab63899c856abde91dc0e8b2`. Its §5 says "take at landing".
- Frozen "before" tree: `.proof/base_tree`, copied before my first edit (with `.git`). It also holds s106x's attack
  file, unchanged, so that the before and after runs of it can be compared.
- s106x's patched backup was rebuilt as `tmp/r1v1/bin/tfm_state_backup.sh` from the live script plus s104a's patch.
  Its sha256 is `5ff054d366ad4f54490f7a04fc4d6957f2539352444ff3ca779b88b87aad5b5f`, the same as s106x's copy.
- Before any fix, s106x's attack file in the base tree gave **5 failed, 3 passed**. That is exactly s106x's result
  (`.proof/res/base__tests_attack3_item7_test_attack3.log`).

## 1a. Restart check (after the crash)

- `git status`: HEAD still `1637ebe`; the path list (`git diff --name-only 1637ebe` plus untracked) equals the one the
  first run saved (`tmp/now_paths.txt`), plus this report.
- **No damaged file.** No landing path is zero length or holds NUL bytes, except five files that are empty in
  `1637ebe` itself (`git cat-file -s`: `launch_all_gpus.sh`, three `__init__.py`, one `visualizations/*.html`).
- s106a's hash list: `sha256sum -c` gives 114 OK and exactly the 8 files I changed as differing (§2) in this tree,
  and 122 of 122 OK in the frozen base tree `.proof/base_tree`.
- Every changed or new Python file parses (`ast.parse`); `configs/walk_forward_gate.json` loads; its only difference
  from s106a is the new key. The diffs against s106a end where §2 says (read in full after the restart).
- s106x's attack file is still `fdd33208…c899`. The v2 backup patch, applied again to the live
  `~/bin/tfm_state_backup.sh` (`8522f250…487e`), again gives `e2bea6d6…6d86d`; v1 again gives `5ff054d3…5b5f`.
- The prior-record searches were run again: still 0 hits outside my own files. The three owner rulings have the same
  sha256. Owner ruling files written after the first run: only `OWNER_RULING_reboot_option2_20261205.txt` names this
  task (it says the self-tests are restarted after the reboot and the code stays on disk).
- `/tmp/agent_halt` no longer exists after the reboot. The lane runner still points the halt path at an absent lane
  file (§3), so base and after ran the same way as in the first run.

## 2. Changes, with file:line

### A3-1. A named config must be the committed one, every key (owner F5)

- `utils/gate_reservation.py:329-381`. `require_committed_config(config_path)` (`:361`) first runs
  `require_committed_reservation` (unchanged), then compares **every top-level key** of the named file with the
  committed file (`default_config_path()`). Values are compared as canonical JSON (`canonical_json`), so `1`, `1.0`
  and `true` are different values; key order and whitespace do not count. The file's location is not compared.
  - Any difference is refused `CONFIG_NOT_COMMITTED` (new code, `:74`). The message names the keys, never their values.
- **The "path keys" of the task.** The only thing left out is the file's own location. All other keys are compared,
  including `description`, `state_root`, `stop_file`, `wf`, `consumer` and `grader`. A key can be freed only by the
  **committed** file's new setting `named_config_free_keys` (`configs/walk_forward_gate.json:37`, committed `[]`). A
  named file cannot free a key itself, because the list is itself compared.
  - The list may never name the keys of `NAMED_CONFIG_NEVER_FREE` (`utils/gate_reservation.py:330`;
    `agents/walk_forward_gate.py:206`, the same tuple). Those keys are the list itself, `schema`, `slices`,
    `reservation`, `state_root`, `stop_file`, `reservation_dataset_match`, `reservation_foreign_dataset` and
    `horizon_source`.
  - The loader checks the list (`agents/walk_forward_gate.py:323-329`), and so does `named_config_free_keys`
    (`utils/gate_reservation.py:345`).
- `agents/walk_forward_gate.py:176` adds the key to `CONFIG_KEYS`. It is **required**: there is no code default.
- `declare_try` now calls `require_committed_config` (`agents/walk_forward_gate.py:638-648`). This happens before any
  journal line, so a refused try is never declared or spent.
- **Not changed:** the wf child's hooks (`check_reservation`, `search_input_horizon`) and the builder's
  `--gate-config` keep the reservation-only rule. Their config is the gate's own, which `declare_try` has already
  checked. s101x X1-3 kept them reservation-only on purpose.
- The U2 double `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py:47-52` gains a pass-through
  `require_committed_config`.

### A3-2. The first calibration run of any size fixes the seed (owner R7)

- `agents/walk_forward_gate.py:1553-1577`.
  - `_seed_fixing_run` returns the **first** line in `calibration/runs.jsonl` for the geometry, whatever its replicate
    count, stats version, rule or scenario list.
  - `_seed_fixed_mismatch` returns a reason when a seed is not that run's seed. It fails closed: if the first line
    has no integer seed, every seed mismatches.
- `run_calibration`: a run that could govern (replicates at or above the configured count) with any other seed is
  refused `CALIBRATION_SEED_FIXED` before any work (`:1598-1603`). Nothing is journaled.
- `calibration_for` never counts a governing run whose seed is not the fixed seed (`:1660-1664`). This also covers a
  full run line written by hand.
- A shorter run with another seed is still allowed. It is journaled and can never count. s106x's attack test assumes
  it runs. Question 2 asks whether to refuse it outright.

### A3-3. The backup saves a published-only journal while a slice is open (owner 3q-3)

- **Why the backup and not the gate.** The task allowed either "back up a journal with only the published verdict"
  or "keep the subtype in sealed files". The second would change owner P1 ("Journal records the real result") and
  3q-2 ("skipped_draws counter: kept in the default journal shape (a)"). So the gate is unchanged, and the backup
  patch does the work.
- New patch `docs/drafts/item7_v1/fixpass_s109e/R1_tfm_state_backup_gate_state_v2.patch` (sha256
  `2effe3904f002d5aa6002e85fde32610fbfee94c404340319c32b89881c41c64`). It **replaces** s104a's v1 patch; apply only
  v2. Applied to the live script, it gives `tmp/r1v2/bin/tfm_state_backup.sh`, sha256
  `e2bea6d6144161bbda93ddf037de008222373a02f534d36a4745da544eb2d86d`. `bash -n` passes and the embedded Python
  compiles. The patch, block 2b:
  - The keep-list for `tries/` is unchanged from v1: only `declaration.json` and `arms_file.json` of each try are
    saved (owner 3q-3).
  - `journal.jsonl` is saved through `gate_add_journal`. A slice counts as open when no TRY_ENDED of that slice says
    `slice_state: CLOSED`. On an open slice, any line that carries `verdict` or `skipped_draws` gets
    `verdict = published` (or `WITHHELD` if it has no `published`), and `skipped_draws` is dropped. Every other line
    is kept byte for byte.
  - When nothing changes (masked shape, or every slice closed), the journal itself is saved unchanged. That keeps the
    hash chain valid whenever it can be kept.
  - A changed view is written to `WORK/gate_journal_view/journal.jsonl` (mode 0600, in a 0700 folder). In the live
    script, `WORK` is `~/.cache/tfm_state_backup`, the backup's own cache; in a dry run it is `<dry>/cache`. A
    MANIFEST_EXCLUDED line says the view's hash chain does not verify against `journal.head`.
  - A journal that does not parse line by line is **not saved at all**, with a reason line, because a sealed subtype
    cannot be ruled out.
  - The README line for `gate_state/` says the journal is a published-only view while a slice is open.
- s106x's attack tests run the block from the patched script (`S106X_PATCHED_BACKUP=tmp/r1v2/...`). My tests take the
  block straight from the v2 patch file's `+` lines, so they test what will be applied.

### A3-4. In a gate try the builder's dataset stops at the origin (owner R12)

- **wf** (`scripts/diagnostics/e2e_walk_forward.py:1989-2007`, `:2022-2023`, `:2031-2033`). In a gate try, wf writes
  `origin_<i>/split/dataset_prefix.json`: the declared dataset's records `[0, hold_end)`, copied whole, after the
  declared file's sha256 is checked. That file is the builder's `--dataset`. wf also passes the declared dataset as
  `--dataset-prefix-of` with its digest. The origin record keeps `dataset_prefix` {path, sha256, rows}. Outside a
  gate try nothing changes.
- **Builder** (`scripts/diagnostics/e2e_build_run_copy.py`):
  - `:274-283`: in a gate try, a `--dataset` longer than `--holdout-end-index` is refused `DATASET_PAST_ORIGIN`, and
    nothing is written.
  - `:358-380`, args `:535-540`: with `--dataset-prefix-of` the builder checks the digest, then checks that
    `--dataset` is exactly the declared file's first `len(--dataset)` records. Otherwise it refuses
    `DATASET_PREFIX_MISMATCH`.
  - It then binds **the declared file** to the reservation, by sha256 (`bind_p`, used at both `check_range` calls).
    The run record keeps `inputs.dataset.prefix_of`.
- **Reservation** (`utils/gate_reservation.py:412-484`):
  - `load_records_prefix` / `_load_key_prefix` parse a JSON record list one record at a time and stop after record
    n-1. The bytes beyond are read at most one 64 KiB chunk ahead and never decoded. UTF-8 split across chunks is
    handled.
  - `_prefix_binding` (the route used when no `--dataset-prefix-of` is given, e.g. s104a's fixture) now uses the key
    reader instead of parsing the whole reserved file (`:529`).
- **Found during this pass.** My first version bound the prefix itself, through `_prefix_binding`. That needs the
  reserved file at `reservation.dataset_path`, or a config key map for that exact length. The real e2e try names
  neither, so its builder refused `DATASET_MISMATCH` (superseded run, `.proof/res/superseded/after__tests_test_walk_forward_gate_e2e.log`).
  The committed config names `daily3.json`, which exists in the main tree but not in every clone. The
  `--dataset-prefix-of` route needs no such file. That run's after batch was stopped, and every suite was run again
  on the final code.
- **What the builder still reads:** the bytes of the whole declared file, to take its sha256 (its identity proof). No
  record at or after the origin is decoded in the builder process. Question 4.

### Test edits outside my new file

- `tests/test_gate_reservation.py:325-357`: `_builder_fixture` writes `dataset_prefix.json` (rows `[0, hold_end)`)
  when a holdout end is named, and `_run_builder` passes it. This is what wf now does. Without it, s104a's shape (c)
  and s106x's A3-4 test would hit the new `DATASET_PAST_ORIGIN` refusal. No assertion was changed.
- `tests/test_walk_forward_gate_e2e.py:471-480`: the real try now also checks, for every run copy, that `--dataset`
  was `dataset_prefix.json`, that its row count equals the label block's end, and that `prefix_of` is the declared
  dataset (by sha256).
- `tests/attack3_item7/test_attack3.py`: s106x's file, copied unchanged (sha256 `fdd33208…c899`).

## 3. Tests: before and after

- Runner: `.proof/run.sh` (s106a's, with `TMPDIR` in the lane), and `.proof/run2.sh`, which is the same plus a mode
  for script-style suites. Each suite ran in its own lane copy, CPU only. "Base" is `.proof/base_tree`; "after" is
  this tree. Logs are in `.proof/res/`; the summary is `.proof/res/summary.tsv`. At most 3 lanes ran at once.
- **Host halt file.** In the first run, `/tmp/agent_halt` existed (it was gone after the reboot; the lane setting was
  kept anyway, so it changes nothing). Before the crash: It was written 20:38 by another run and says "Escalated at step 6
  ... explicit step failure override". While it exists, the gate's `stop_present()` is true
  (`agents/walk_forward_gate_io.py:51`, `:741`), and every suite that does not point the halt path elsewhere refuses
  each try. I did not touch it.
  - Each lane points the module constant `AGENT_HALT_PATH` at an absent lane path through `.proof/site/sitecustomize.py`
    (`PYTHONPATH`, `S109E_LANE_HALT`). Several suites already do this per test (`tests/test_walk_forward_gate_blind.py:1924`,
    `tests/test_walk_forward_gate_apply.py:50`).
  - This file is runner-only and is not landed. My own test file does it per test (an autouse fixture).
  - In the first run, before I added it, s106x's file gave 6 failed, 2 passed on the base tree, with A3-1 "passing" only because STOP
    refused the try.

| Suite | Base | After |
|---|---|---|
| tests/attack3_item7/test_attack3.py (s106x; backup = v1 patched for base, v2 patched for after) | 5 failed, 3 passed | **8 passed** |
| test_walk_forward_gate_fixpass_s109e (new) | — | **27 passed** |
| test_walk_forward_gate_blind | 226 | 226 |
| test_walk_forward_gate_core | 28 | 28 |
| core, `WF_GATE_U2_REAL_UNITS=1` | 28 | 28 |
| test_walk_forward_gate_stats | 19 | 19 |
| test_walk_forward_gate_apply | 77 + 1 skip | 77 + 1 skip |
| test_walk_forward_gate_loop_hook | 17 | 17 |
| six attack files, one process | 169 + 1 xfail | 169 + 1 xfail |
| test_walk_forward_gate_s99f3 | 5 | 5 |
| test_gate_reservation | 27 | 27 |
| attack2_item7 | 77 + 1 skip | 77 + 1 skip |
| test_walk_forward_gate_owner_s104a | 15 | 15 |
| test_walk_forward_gate_final3_s105a | 4 | 4 |
| test_walk_forward_gate_crosscheck_s106a | 43 | 43 |
| test_walk_forward_gate_e2e | 10 (744 s) | 10 (746 s) |
| test_search_horizon | 11 | 11 |
| test_step2_provenance | 13 | 13 |
| test_step1_screen (script) | SENTINEL PASS | SENTINEL PASS |
| test_chapter1_p0_corrections (script) | SENTINEL PASS | SENTINEL PASS |
| test_discovery_boundary (script) | 25 gates PASS; SENTINEL FAIL | identical |
| e2e_walk_forward_selftest `--sections G --g-hooks real --g-workers 3` | 83 of 83 gates pass (1704 s) | **83 of 83 gates pass** (2117 s) |
| e2e_walk_forward_selftest `--sections W` | 108 of 108 gates pass (6610 s) | **108 of 108 gates pass** (6603 s) |

- **test_discovery_boundary's FAIL is the same on both trees and is not caused by this change.** All 25 of its
  gates pass. Its own mutant self-check marks 11 of 83 mutants UNAVAILABLE ("… is inside a git work tree; set TMPDIR
  outside any repository"), because the task rules put `TMPDIR` inside my folder, which is a git tree. The PASS/FAIL
  lines of base and after are identical once timings are stripped (`diff`).
- G ran with `--g-workers 3`, not s106a's 8, to stay within 3 lanes.
- **Mutants:** `docs/drafts/item7_v1/fixpass_s109e/mutants_s109e.py`, result `fixpass_s109e/mutants_result.txt`.
  Each mutant is one exact replacement in a fresh lane copy, run against my suite (M19 against the real e2e try).
  The result is **22 of 22 killed**.
  - M03 (free list read from the named file) first survived, because the list is itself compared, which makes the
    mutant nearly equivalent. One assertion was added: a named file's own malformed list is only a difference
    (`CONFIG_NOT_COMMITTED`), never parsed. After that it was killed. All 21 fast mutants were then run again on the
    final suite: 21 of 21 killed. After the restart, all 22 were run again (`.proof/mut_fast.txt`, `.proof/mut_m19.txt`).
  - M19 (wf hands the builder the whole dataset) is killed by the real e2e try. After the restart I ran the mutated
    lane once more to read the reason: the builder refuses `DATASET_PAST_ORIGIN: ... (--holdout-end-index 220); it has
    360 rows`, so the try ends `WF_RESULT_INCOMPLETE` and the test fails. It is killed by the intended guard, not by a
    setup error.

## 4. Side effects, process record

- **Writes outside my folder: none by me that I know of.** `TMPDIR`, `--basetemp`, `WF_GATE_BLIND_ROOT` and
  `LOOP_TEST_DIR` were inside the lane in every run. The tool harness writes its own output under
  `/tmp/claude-1000/`.
- **Processes.** Everything ran under `nohup` inside this folder, and I waited for each batch (marker files
  `base_done`, `after_done`, `wg_done`).
  - Twice my `pkill -f` pattern also matched my own tool shell; it killed only processes of mine.
  - Once I briefly edited `.proof/run.sh` while base jobs were reading it. I restored the exact bytes within a
    minute and moved the change to `run2.sh`. No base result was garbled: every base count matches s106a's, and the
    e2e base run started before the edit and gave 10 passed.
  - The first after batch, on the pre-fix A3-4 code, was stopped by me. Its logs are in `.proof/res/superseded/`.
- **Restart.** The first run's batches were cut by the host crash at about 23:08 (G after was running). After the
  restart: the old `.proof/res`, `.proof/lanes`, `.proof/mlanes` and mutant results were moved to `.proof/precrash/`
  (the lane trees hold read-only folders made by the self-tests, so they were moved, not deleted). One driver,
  `.proof/driver.sh` under `nohup`, then ran: all 41 pytest and script jobs (`.proof/jobs_r2.txt`, 3 lanes), the 21
  fast mutants (3 lanes), G base then G after (3 workers each), then W base, W after and M19 together (3 lanes).
  `.proof/run3.sh` sets s106x's `S106X_PATCHED_BACKUP` (base: v1-patched script; after: v2-patched). I waited for the
  driver's end marker `.proof/r_all_done`; nothing was left running.
- Test runs may have sent Telegram reminders (allowed).
- Not to land: `.proof/`, `tmp/` (both in `.git/info/exclude`).

## 5. Files to land, with sha256

- **132 paths**: s106a's 124, of which 116 are unchanged and 8 changed by me. Then my new files: the test
  file, s106x's attack file, the v2 backup patch, the mutant script and its result, the Beta request v2,
  `fixpass_s109e/landing_sha256.txt`, and this report.
- `fixpass_s109e/landing_sha256.txt` holds every row below except itself and this report, in `sha256sum` format.
  Its own sha256: `b16dfb936c26980256d83df65d32998f872c98c58fdc4aceb84090fdf338f337`. This report: take its sha256 at landing.
- **Landing order.** `configs/walk_forward_gate.json` and `agents/walk_forward_gate.py` must land together. The new
  key is required, so the old loader refuses the new config (`unknown config key(s)`) and the new loader refuses the
  old one (`missing config key(s)`).
  - `scripts/diagnostics/e2e_walk_forward.py` and `e2e_build_run_copy.py` must also land together: the new wf passes
    `--dataset-prefix-of`, which the old builder does not know.
- **The backup patch.** Apply `fixpass_s109e/R1_..._v2.patch` to `~/bin/tfm_state_backup.sh` (owner by hand), not
  s104a's v1. v1 stays in the tree as history.
- s106a's table is now history for the 8 changed files; this table governs.

| Path | vs s106a | sha256 |
|---|---|---|
| `.gitignore` | same | `d8b54118ea1dd8254e81f8f8ba0c72dc3598e4d4029a5ddeb5d157edf0bbfa5b` |
| `agents/walk_forward_gate.py` | CHANGED | `abe856f3dd3b11e7b14b572579c5c78b20ba896f4f9900e5ae9a173b12a91390` |
| `agents/walk_forward_gate_apply.py` | same | `90c486e1ad2a5a254ced09eb33e5b1bce3a5a84bcd76db18fe16a84dd3dc15e7` |
| `agents/walk_forward_gate_io.py` | same | `e08c61020655d72b463c3a6c6918b209d924dcf3d7c63fb1f035190f6272ff86` |
| `agents/walk_forward_gate_stats.py` | same | `c18c9be9e732f4534de8b11f620763df7cbd3c6e46e186feb323f878dedcaa4f` |
| `agents/watcher_agent.py` | same | `53afd367566b20cd455a0d7d478b9433b9493d49c99b11bb7e81102a98a83501` |
| `agents/watcher_applied_record.py` | same | `468ab04b3c0ad9130821570207089022fad0f9cd25a785b15233970e0e09f899` |
| `agents/watcher_loop.py` | same | `c82e281e658ebdf07759b601255b3ba296386f26fffac4e4e7ddfc89880b33bc` |
| `configs/walk_forward_gate.json` | CHANGED | `696d5fe8b7095a22c5603b0f849ec6acdcb528109bce7f385235c55818d055f7` |
| `docs/drafts/item7_v1/BRIEF_AMENDMENTS_ITEM7_LANE1_20261204.md` | same | `970a006c4477c4c5f023944d406a0a9b37ad14a8e95e2128d3d294cf172caecc` |
| `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` | same | `3897b100afd2d43aa838858fe7ec237700d392ba3200054a3fde246f84659fb7` |
| `docs/drafts/item7_v1/READY_ITEM7_CROSSCHECK_20261205.md` | same | `2ece128e8bfa92dd491ba7d4ffdcd08ce382e390ab63899c856abde91dc0e8b2` |
| `docs/drafts/item7_v1/READY_ITEM7_FINAL3_20261205.md` | same | `23967ced639b586cc5db470869dfda6b70c453f165cbea38d94f319b83dab341` |
| `docs/drafts/item7_v1/READY_ITEM7_FIX2_20261205.md` | same | `61fe43f75c6027a41dc7dd0bcb8df046c325a65aab53802ade3dd1896977376c` |
| `docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md` | same | `eeef12467a3827273849a5984ebe430e218c440c212c789acd162a3e0a7a8198` |
| `docs/drafts/item7_v1/READY_ITEM7_OWNER_ANSWERS_20261205.md` | same | `c5ff2340435a41c28c4d300f699668bb5cb2c6a1665b602697f4faa4177f264e` |
| `docs/drafts/item7_v1/READY_ITEM7_PORT_20261204.md` | same | `bceed88e7f7b321ec68508739c1666c3f50287bdd6aa50f856c6b4449fff2031` |
| `docs/drafts/item7_v1/READY_ITEM7_T_20261201.md` | same | `7cb0a3a1d2217c590dc09dbe8a1efe549cd5c196b039d6ccff47c694e1a13982` |
| `docs/drafts/item7_v1/READY_ITEM7_U1_DRIVER_20261201.md` | same | `9d30e1585dd6a22a18d3c2c41bddec941f33c029966f4eea532fc0c98bec1d63` |
| `docs/drafts/item7_v1/READY_ITEM7_U2_20261201.md` | same | `20887e21e5aa942173211e254ffdaf51ed3c4bfd912b4e2c574a6a4949d6a9e4` |
| `docs/drafts/item7_v1/READY_ITEM7_U3_20261201.md` | same | `aca8199ed092356418cee69100394afbe147a0185e44bdce5139ce340da45ceb` |
| `docs/drafts/item7_v1/READY_ITEM7_U4_20261201.md` | same | `199ceb8304c06d035e4b028a3cfb5223bceadeeef87151c1e0a86bf4617f8b15` |
| `docs/drafts/item7_v1/crosscheck_s106a/landing_sha256.txt` | same | `f9f08efa046849ecb558662a5e1b1494eac3b187ed2be71f48eb47d4cc755a5b` |
| `docs/drafts/item7_v1/crosscheck_s106a/mutants_result.txt` | same | `5100f0bb764f86ee2eff393ff5a6c14815cdd542a759a066adb805cd1ed05aea` |
| `docs/drafts/item7_v1/crosscheck_s106a/mutants_s106a.py` | same | `6a57ddab9d67a41c39d2795661572733bfa93467603a3227c3c30412a750b4a1` |
| `docs/drafts/item7_v1/final3_s105a/base_paths.txt` | same | `9f92a50a3e271cd5aa0ae5765490887656ced7372a563f7025743219589fd2eb` |
| `docs/drafts/item7_v1/final3_s105a/base_sha256_s104a.txt` | same | `77209d39bec6268dafb729caff775aa3792a0ce862a6d00fffe600d10587b07e` |
| `docs/drafts/item7_v1/final3_s105a/calibration_block_signflip_record.txt` | same | `ce70e26f312e1c20190164d2b62e43e3c3a1e01e333a9b47c0ee648e61cb5677` |
| `docs/drafts/item7_v1/final3_s105a/calibration_per_draw_exact_record.txt` | same | `58365a14d7e3f25559bbde7c51c780aab18dbd56ec6e582c46478edde2fd1fa3` |
| `docs/drafts/item7_v1/final3_s105a/listing_clean.txt` | same | `9231bfa112704aba6f9d2cb894059ee81d8a5fac3eeb9e47d782d10a5d61387f` |
| `docs/drafts/item7_v1/final3_s105a/listing_error.txt` | same | `97b4d240dea26be11cd37fc197b0c59a14a51dbd3a2070406b7f116b75b6079f` |
| `docs/drafts/item7_v1/final3_s105a/listing_insufficient.txt` | same | `0da5f943faf4015c14faa65255c5e0673040677031be10df88e85f18e3cf9e31` |
| `docs/drafts/item7_v1/final3_s105a/mutants_result.txt` | same | `933cc61289528ef8ee4f685c73fe056ef5ac05811bf533195a75f49343bc9ea1` |
| `docs/drafts/item7_v1/final3_s105a/mutants_s105a.py` | same | `48a21ff048a165815ec17c279c6ec22a497df50941244d63b55de1e9822311c8` |
| `docs/drafts/item7_v1/final3_s105a/r1_patch_check_test.py` | same | `4bdda2f8c4d7df874a408b78d15e1fbd43f39095076b634cb7bb8015b4643ee8` |
| `docs/drafts/item7_v1/final3_s105a/s104a_tracked.diff` | same | `f10bc0fb01aa2113b415a8c7f5deacea493e36e1aaf6b0324cf06ea67c8e09c2` |
| `docs/drafts/item7_v1/final3_s105a/s104a_tracked.txt` | same | `3b763fb56b80c8f74e411c11d4bd7f3a2d9d5d23323844cf0ab73d825433080d` |
| `docs/drafts/item7_v1/final3_s105a/s104a_untracked.txt` | same | `664738633ec8e8317ab4641b2275ce3e23f1f2cecbe89c39762a0c0d8daccf13` |
| `docs/drafts/item7_v1/fixpass_s109e/R1_tfm_state_backup_gate_state_v2.patch` | NEW | `2effe3904f002d5aa6002e85fde32610fbfee94c404340319c32b89881c41c64` |
| `docs/drafts/item7_v1/fixpass_s109e/mutants_result.txt` | NEW | `c57ad613f9cd79b050dd6d688806caa8e2eae30b5077305ec583387c852bf485` |
| `docs/drafts/item7_v1/fixpass_s109e/mutants_s109e.py` | NEW | `f48cad6d32a03cdde938bdabe97aa8c5c0be306609a3863a0d8c2467e5406b31` |
| `docs/drafts/item7_v1/owner_answers_s104a/R1_tfm_state_backup_gate_state.patch` | same | `6d82c170fbb1e09d62f9fff224d93458f5aaa743dc8807860c270660b7127450` |
| `docs/drafts/item7_v1/owner_answers_s104a/landing_paths.txt` | same | `3b9190331c8e5dd4a6af31575e2b92473b28aaeb0d2fefff2d2dae54b550e2a0` |
| `docs/drafts/item7_v1/owner_answers_s104a/landing_sha256.txt` | same | `b997c5ec73d688405e801a614b1749e7054752e1b68bfaac01aaf8b8b35e8bf1` |
| `docs/drafts/item7_v1/owner_answers_s104a/landing_table.md` | same | `8c7756042bb118844cbdfecadd571183b7afb8923c065deb003058b4e531bdae` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_files.txt` | same | `faa5698c5fea238863d2d70b2a7c165d8c6ad9610e08fc502955bdfa274a0593` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_sha256.txt` | same | `4aea8de79a1858b447ca5fbb18ae108c1507afc097241bd6b4f10aacb220b7f2` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_table.md` | same | `07fa0dc103d6fde0df50a083d82088577123c3cad57cdb2bae8503ea766b01dc` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_tracked.diff` | same | `b5c6ecde25826a3085a0337cae1be5cbd47c2ca772f99e2226826772ba9661fa` |
| `docs/drafts/item7_v1/owner_answers_s104a/s99f_untracked.txt` | same | `3b6e6344e57f75a4241268278d2cbc1c0bfb22a262dede66d4c06c518bfda5da` |
| `docs/drafts/item7_v1/port_s97a/FIX1_test_gate_reservation.patch` | same | `e40d1f8b154779e692ba2309c1988e93191e717e3187a03e93afc38ee9b38cb4` |
| `docs/drafts/item7_v1/port_s97a/TODO_PATCH_A1_ITEM7_20261204.patch` | same | `3f69b1f648046e7d38a73df12132fba29862742553b9bfec536f3dfe75a73e01` |
| `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch` | same | `5af1a40a19ea5bc2d8ad2f584581fee413bca9f35e8db4fabdb7e788bea9d301` |
| `docs/drafts/item7_v1/t_blind_evidence/SHA256SUMS_prefix.txt` | same | `cbcd07af7827d6de58c626cd8ac8911bb1194722aa957f1ff793207b301ac364` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane1.txt` | same | `75a4affe1ca3604c2df1d79d49f071cb9d5725360ad357e20e25ba463f2b1c88` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane2.txt` | same | `4009a4b5ae1d60cc666056e61dec03baa7c0bdd656b6dc9ea22f79beedaf3d68` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane3.txt` | same | `5feb87bcbf92a7aa3c279475524d01911be138286ca5602be1d1ceaf57d54829` |
| `docs/drafts/item7_v1/t_blind_evidence/red_at_HEAD_lane4.txt` | same | `068fbeaa43ebdde3d2f18437a2c36bfdd8cf86f829a2edc15f15057c0df9a3a1` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_NONE.txt` | same | `65f18dc05c41273c5207184b940362d1a7db9489aab84fa65fc34bb993810f43` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_after_accepted.txt` | same | `61d972fc119f4fb9c39313cba75c639f8eab9438d3671f344a36354f016a08b5` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_hz_closed.txt` | same | `213d9f4a5b662f756a0df8ec6b9a1909e31f648e431c797b707e34c75468e30a` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_no_rehash.txt` | same | `00e79654c60c06b933505793cd6c6a8d52e91274a83357ac2b3129cf4dc1290e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_blob_overwrite.txt` | same | `c3f32876c63a23872cb59df1b9c2086e15c78ddc56177906a07285b9b60561e2` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_chain_check.txt` | same | `2bddff84cf76c172c62fc706d5b0d217046bf93ffc68ecea1ed3b8ac6348cb5e` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_no_root_check.txt` | same | `ff4713d1c9d405eec230e9d1437eb24888882f1ba4a7b91081340d1e6f3ba520` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_pretty_json.txt` | same | `f0c81ac9178a04985e81e14f2bd4296152f1e90d51321984e725a7f945161f0d` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_io_stop_takes_journal_lock.txt` | same | `5b4c9c92058038a428bae8f11df72a7a1885d810fac1494d6fab7413eac1b538` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_active_unchecked.txt` | same | `3335cd1968a26ae8786236b6d755e85ec2750b69e727b9db95c6afee47575771` |
| `docs/drafts/item7_v1/t_blind_evidence/selfcheck_res_closed_interval.txt` | same | `97e2b8bbec80deb969a139aa0210b7a5489a39d1c5d5a82e3da76b5290b55eea` |
| `docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v2.md` | NEW | `f45f1c5f9b946b2a56f849138789f09e49faf48836eb24c00eda91d1e4268b59` |
| `scripts/diagnostics/e2e_build_run_copy.py` | CHANGED | `d4799f71ce3369b526d43180e00dfc2834a07698fcce265696bbe950f7678d33` |
| `scripts/diagnostics/e2e_step2_local.py` | same | `79f74d8355c4055427412fac394a37b46bb4e7c0017dddf5f37daebcf5e4d2ee` |
| `scripts/diagnostics/e2e_step3_harness.py` | same | `d887457d0b0b749883d309f20bf1a8700ac4c95c1ce02cf3e9a99b69e663936e` |
| `scripts/diagnostics/e2e_step5_shim.py` | same | `78a96a5142d15f1b715c7e7d43e76a0093361cb82da30b5d22616a4e287a282e` |
| `scripts/diagnostics/e2e_walk_forward.py` | CHANGED | `3cded8265748bb41f437a3347730954cc8e85d86ec550a3e2c9534e3fe84bd3e` |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | same | `d61d4766ad74d048fc0523fee33e466848dd92e36d189a73f4dec2e79a2fed89` |
| `scripts/walk_forward_gate.py` | same | `8a59fa0374d24c43b5ace6d67cf6692ab8ac85e89b3025c2f205ac1fdf0c0e8f` |
| `selfplay_orchestrator.py` | same | `f8e8057d19bf2520fe782d4dceb699c40c1e5c381e5d628953c833594ec8003d` |
| `tests/attack2_item7/test_gate_core.py` | same | `a666f5b845075533d298192d19a31a941b642b2a2c1babaa8e94f90a311b95bc` |
| `tests/attack2_item7/test_io_apply.py` | same | `70ad5198576d1c4e81d5b761c3b251ed8d54f47f706dfd59faf0d637f95df446` |
| `tests/attack2_item7/test_res_leak.py` | same | `5af6d787595cfddf7539e6ffa86c24438cd7aeb5906275f9aa6e3d743a9f3abc` |
| `tests/attack3_item7/test_attack3.py` | NEW | `fdd3320802c2c9922d232844e5e5e38a579b51938e23dc3b9037d8481d06c899` |
| `tests/fixtures/wf_gate/attack/attack_wf.py` | same | `85ac1430a8c291ef5614fea61baadbdf2df8b9ed2118773f9c6ec03fe0c62189` |
| `tests/fixtures/wf_gate/blind/fake_grader.py` | same | `2f44c0d950ba2bb600faeb0cf136266e0f1821f32920ad981bed011320a0b2d0` |
| `tests/fixtures/wf_gate/blind/fake_wf.py` | same | `90756697c4754b4139c9e63c6d362c37102751b88666e6c11e7c27a57a310bc9` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_io.py` | same | `0dc31c1f240e33742ed869f04430f1f182337151d4077beefdfc8b2967e363f7` |
| `tests/fixtures/wf_gate/blind/selfcheck/ref_reservation.py` | same | `15de498b42f8f6e5ed0d95e2406a245e024ae4076d23b910f28811e56cdda6eb` |
| `tests/fixtures/wf_gate/blind/selfcheck/selfcheck_plugin.py` | same | `b12659b16859e037c1c43c319e28f953ee01c3e43a838b426577756c2f082545` |
| `tests/fixtures/wf_gate/blind/wfgb_common.py` | same | `eb24cf1282bf3cc23c9c55352301c0f18fd879f07e0db0b3c177c62bf04a9999` |
| `tests/fixtures/wf_gate/u1/gate_hooks_stub.py.txt` | same | `43c0ae6e266dbf1ea0db6e4c5a16329d1532fae16c1dd2219414ef24579be2be` |
| `tests/fixtures/wf_gate/u2/cli_with_doubles.py` | same | `91f41e85df26368c2ea11da2b961b0fe86ef647a639c95e8bb794cd32ceaf6be` |
| `tests/fixtures/wf_gate/u2/doubles/gate_reservation.py` | CHANGED | `b29b2815c68b5c9ba081e9de4005f7d256424b8eeeb131a81e577f98710bb823` |
| `tests/fixtures/wf_gate/u2/doubles/search_horizon.py` | same | `56df61e39c9adc136a2cffc098efa60649ed5035aa5438243352b28863607db1` |
| `tests/fixtures/wf_gate/u2/doubles/step2_provenance.py` | same | `58c247cacd78ef77a6957878dc4b290cdc2c25221a6142c98d94823f4e0777df` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py` | same | `149e5e387e789d5cb5eb0f62707ffc4155c13d98f62f1954d31395c62db1a8a2` |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_io.py` | same | `2cc2427b5236811d8b5cdee79b149404d80c8bc088352857d3dd7250b96d08ce` |
| `tests/fixtures/wf_gate/u2/fake_wf.py` | same | `542eca3f10a03cfa066226550262f110cb7c0f020d2033d9ebc77f30c3e7d040` |
| `tests/fixtures/wf_gate/u2/harness.py` | same | `937dfa4d3690aa14f65992835cc0e81c955de5250fe78ab44833d30e5abb0c95` |
| `tests/fixtures/wf_gate/u2/run_mutants.py` | same | `05424cd2d1103a8ccdead2ddff9e91349d2e4f4a8cab2e9a98ad888465bd5187` |
| `tests/fixtures/wf_gate/u2/unit_isolation.py` | same | `c54108b464985569597d6f5df9a617228eff0843044e727e4e72fc80d836bd74` |
| `tests/fixtures/wf_gate/u3/u3_doubles.py` | same | `cd6b073dc73841285c706b9c2794499b539fc1b0cee106f44a3d9860d6459281` |
| `tests/fixtures/wf_gate/u4/u4_fixtures.py` | same | `8265e94922a147d5a6496b5baec69210e06ee461a5646ff3ad94d67aa5e17c45` |
| `tests/test_discovery_boundary.py` | same | `89d6a3325cb5010076970ddb961bffebd0145c46245990c431fee0d2539c43f9` |
| `tests/test_gate_reservation.py` | CHANGED | `8bed6966beceb2dced5a67ad132495e57d8bac3e3a5fb7c58f8d1971b70f56d3` |
| `tests/test_search_horizon.py` | same | `23911f5748de613779537e5724c5d82519cf83d117c1b894dd46901bc647b68a` |
| `tests/test_selfplay_nn.py` | same | `3e0a1d89545dbeb27c1c91d901a8a70d8e5c4bb38ff43caf1a541e9e5237436a` |
| `tests/test_step2_provenance.py` | same | `9666d33beccf442fd00e6ae4fe66cfb28c5e5a6f72d6dec6e3e677fd5515a008` |
| `tests/test_walk_forward_gate_apply.py` | same | `a98f53cad7d9c3e36a18650509a71e6477b31a7e1adb071909bc126e902d3b4a` |
| `tests/test_walk_forward_gate_attack_apply.py` | same | `7c4866bb82ba5c985ce023428641bfae24ea28cc719b87df2ba5941f03d744dc` |
| `tests/test_walk_forward_gate_attack_bar.py` | same | `c436c840ced62ff02af06c450fb4717fe34d1109887e87bb296dc8ad09ac1630` |
| `tests/test_walk_forward_gate_attack_failopen.py` | same | `549c51cabcda8a1218bfa40c7955d5545fe4750f1c33ec0bd0da7fdd6d02cde1` |
| `tests/test_walk_forward_gate_attack_leak.py` | same | `affcd94a7f1ce11f17f6f4073a60ff94a8cd66e212919658643d40cde89d4b2a` |
| `tests/test_walk_forward_gate_attack_res.py` | same | `1e94113348e500f8af7db8c59aa0e6f1ae1f327f1cfd01c86545cdb824a84a7f` |
| `tests/test_walk_forward_gate_attack_stats.py` | same | `66f9b36d16704dd0603d131816731df7a41037d5c31dce213a55a1b45bd6adde` |
| `tests/test_walk_forward_gate_blind.py` | same | `132dadc0523f05ce9f051adf8c5d7fe45dc41dff3e33dfd02c8583cb28894c88` |
| `tests/test_walk_forward_gate_core.py` | same | `6522927a9bd13e68a51c79feb5f94ae45390c3e8ae195466edd7d3244905f3cd` |
| `tests/test_walk_forward_gate_crosscheck_s106a.py` | same | `7a0e2b920bfc4dbafde99173a5aba865c7105f2c0fec4ab37139a5c72463998a` |
| `tests/test_walk_forward_gate_e2e.py` | CHANGED | `dc73da11844dde0d65a5edaea244429cb813c08606dbc6a4bfc5b57726142e7a` |
| `tests/test_walk_forward_gate_final3_s105a.py` | same | `079a833495d5bc66a60281f3c5d65b08b0a96e0095a7a6998fe5464622d41f68` |
| `tests/test_walk_forward_gate_fixpass_s109e.py` | NEW | `44982d676af4f9a7ec4eb2f31604e5caec0ddabe58a059e682489b341b7782e2` |
| `tests/test_walk_forward_gate_loop_hook.py` | same | `fcbbafee9656f7df043d97c677b1b751b870d112c02a7718389ce024b973c32b` |
| `tests/test_walk_forward_gate_owner_s104a.py` | same | `b934a1a46490e0ff19641c719aef9624dde44c61c3fe02abf0962ee566b86f59` |
| `tests/test_walk_forward_gate_s99f3.py` | same | `78a1c75a3afef423f9e2a1caebb0b922b23f29c52b57ac9ae029392dc533f470` |
| `tests/test_walk_forward_gate_stats.py` | same | `020e70e0a0b2e5c337b869b2ea2b3e1c81c0b38349e4da230fa99f1c95a12990` |
| `tests/test_why_report_flags.py` | same | `8e9513e9ef9dbe62db22511be617bd93bda62832874af2142d18c1210529195e` |
| `utils/gate_reservation.py` | CHANGED | `4855f037be13ba5e140f714a35cb17c0086278c001c60a3b8b9c4ec0f5674191` |
| `utils/search_horizon.py` | same | `89ca1243dd2493bea355e446cc844872697d04c7a9af303510e7c54950da46ef` |
| `utils/step1_screen.py` | same | `9116a1edf494607c5019e0a8ccc9d7e4c1d0454fa8c853f449dd853300ad911d` |
| `utils/step2_provenance.py` | same | `0be333441edbc695e328932d35c0fffa0ce4f6a7baa710474812d076df268e91` |
| `window_optimizer.py` | same | `83d1a325c61be4a5f71edbe02d94648b540bee74a248956b507171fb34946e2d` |
| `docs/drafts/item7_v1/fixpass_s109e/landing_sha256.txt` | NEW | `b16dfb936c26980256d83df65d32998f872c98c58fdc4aceb84090fdf338f337` |
| `docs/drafts/item7_v1/READY_ITEM7_FIXPASS_20261205.md` | NEW (this report) | take at landing |

## 6. The Beta R1 request, updated

New file: `docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v2.md` (sha256 in §5). It replaces s103b's
unsent v1 draft. Its header still says `PENDING` for the owner's yes, and it was **not sent**: no relay was run.
What changed from v1:
- The base is now `1637ebe` with this folder's set.
- The owner rulings are cited by sha256.
- History now runs through attack 3 and this pass.
- The open points are new: the vote and grader children, the hash read, the journal view, short calibration runs.
- Each question is re-anchored to current lines, and Q7 names my two shared-fixture edits.

## 7. UNVERIFIED

- **No real gate try under the committed config was run.** The committed config names no run settings. Every try
  here is synthetic (the e2e test's tree, or the blind fake wf).
- **The backup patch was not run as a whole script.** Its block 2b was run with `exec`, both by s106x's harness and
  by mine, with `add_file`, `EXCLUDED` and `WORK` supplied. A full `tfm_state_backup.sh --dry-run` with the patch was
  not run: it would read `~` widely and write its dry-run folder. Whether `link_or_copy` hard-links the view file is
  untested; by reading, `os.replace` gives each run a new inode.
- **`apply` under a named config** (Question 3) is by reading only: `agents/walk_forward_gate.py:748` records
  `config_sha256` in the declaration; I found no comparison of it at apply time in `agents/walk_forward_gate_apply.py`.
- **The vote child and the grader** still get the whole declared dataset in a gate try
  (`e2e_walk_forward.py:2371`, `:2473`). What they read was not checked.
- **Hard links and inode behaviour** of the view file inside the backup's stage: by reading only.

## 8. Proposed TODO row text (for the agent editing `docs/TODO_CONSOLIDATED.md`; not edited here)

> Item 7 Lane 1, attack 3 (s106x) fixed (s109e, 2026-12-05). Report `docs/drafts/item7_v1/READY_ITEM7_FIXPASS_20261205.md`. A3-1 (F5): declare_try refuses CONFIG_NOT_COMMITTED unless every key of the named config equals the committed config (gate_reservation.require_committed_config); new required setting named_config_free_keys, committed []. A3-2 (R7): the first calibration run of any replicate count fixes the geometry's seed; a full run with another seed refuses CALIBRATION_SEED_FIXED and calibration_for never counts one. A3-3 (3q-3): backup patch v2 (fixpass_s109e/R1_tfm_state_backup_gate_state_v2.patch, replaces s104a's v1) saves a published-only journal view while a slice is open; the gate's journal is unchanged (P1, 3q-2). A3-4 (R12): in a gate try wf gives the builder a dataset file that stops at the origin, plus the declared dataset, bound by sha256, of which only the first rows are parsed; a longer file refuses DATASET_PAST_ORIGIN. s106x attack 8/8, new suite 27/27, mutants 22/22 killed; every gate suite equal before and after. Land config with gate code, and wf with builder. Open: apply under a named config; vote and grader children still get the whole dataset.

## 9. Questions for the owner

1. **`named_config_free_keys`, committed `[]`.** Today no key of a named config may differ, not even `description`.
   Keep it, or free some keys (for example `description`)? The reservation keys can never be freed.
2. **Short calibration runs with another seed** are allowed but never count. Refuse them outright (stricter, saves
   compute), or keep them as evidence? s106x's attack test was written assuming they run.
3. **Apply under a named config** (by reading; not changed). Should `apply` also refuse unless its config is the
   committed one, or is the try's declared `config_sha256`? Today a PASS declared under the committed config could be
   applied by a run whose config says `promotion_requires_calibration: false`. UNVERIFIED by test.
4. **The vote child and the grader** still get the whole declared dataset in a gate try, and the builder still hashes
   the whole declared file. Give the vote child a prefix too (it already gets `--data-cutoff-index b_i`), or accept as
   is? The grader needs the origin's block by design.
