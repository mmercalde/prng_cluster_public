## Prior record

**First command:** `git rev-parse --short=7 HEAD` printed `ebb6f68`. **Inputs:** `sha256sum -c --quiet SHA256SUMS_lead` in `~/s798a_inputs` printed nothing, exit 0 (26 files plus the list, all match).

**Searches run** at `ebb6f68` in the worktree, scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, each as `/bin/grep -rlE -- "<term>" S`:

| Term | Files | Read, and what it records |
|---|---|---|
| `B227`, `B228` | 0 | the numbers are free on HEAD (rows end at B226, then B230) |
| `round A` | 1 | `docs/exchange/to_beta/X-B129-ROUND-A_R1_ALPHA_REVIEW_REQUEST_loopback_round_a.md` (the request) |
| `b129_round_a`, `BASE_SHA256`, `item 45` | 0 | none of this landing set is on main yet |
| `X-B129-ROUND-A` | 4 | the request; Beta's review; `docs/exchange/DEFERRED.md:76` (Q1 deferred: "requires loop-back enabled"); `docs/exchange/LEDGER.md:192` |
| `worker-kill` | 1 | the request `:44`, `:146`, `:223`: the other kill lines "stay, by ruling", not asked |
| `stage4_miner_launch`, `test_stage4_miner_launch` | 14, 12 | the X-PWC-STAGE4 and X-PWC-SHUTDOWN reviews and notes; the round A request `:176`: "`test_stage4_miner_launch.py` (red until the launcher is committed: its check L-APPLY wants `gate12_launch.sh` equal to HEAD; rerun after the commit)" (item 45 changed that check: see 3) |
| `refit` | 36 | general uses (Chapter 6, other reviews); none about round A |

Also read: s798a's inputs (`base/READY_lw45.md`; in `ra/`: `READY_round_a_r5.md`, `REPORT_s760a.md` by section, `HAND_LANDING.md`, `PROOF_LIST_round_a.md`, `landing_paths.txt`, `landing_sha256.txt`, `land_copy_round_a.sh`, `APPLY_CHECK.txt`, `todo_edit.diff`, `READY_round_a_r3.md:138-149`), and Beta's review, lines 12, 27, 66, 107 and 110-118.

| Item raised here | Label |
|---|---|
| The two hunks of round A whose context moved behind item 45, refitted | NEW (documents only) |
| Round A's test keeps its WATCHER hunks word for word, so two of its strings must follow the refit | NEW; open for the lead |
| Package A-S: the Stage 4 test's launcher sum and the recorded patch follow round A's launcher | NEW; item 45's READY asks for this check at the next launcher landing (`READY_lw45.md` point 6) |
| Rows B227 (L21) and B228 (the other worker-kill lines) | ALREADY RECORDED as text (r5 L21; `READY_round_a_r3.md` "To-do row, as text"; `REPORT_s760a.md` open item 2); numbered here as the brief says |
| Main's earlier sums of the launcher and WATCHER in five files | ALREADY RECORDED as history (see 3); nothing to change |

CHANGES A RULING: none.

**Not searched:** VM101, SER8, the rigs, the private repository, `logs/`, the owner's ruling file, project files outside the repository, main after `ebb6f68`. No dataset, pointer, draw, ledger or key file was opened. No test, no python file of the repository and no program of the repository was run. No commit, push, branch, stash, remote, config or clone. No read or command was refused.

# s798a: round A refitted behind items 25, 7, 45 and 17 (documents only)

**Base: ebb6f688efc8799fb95d4d133ac5dfed2c719c78.** base ebb6f68, main ebb6f68 (the worktree's HEAD; main itself was not read). STOPPED-MEMORY: none. Proof and scratch folders: `/tmp/s798a.ji6T` (git archive trees and my scripts), removed at the end; none left.

One slip, corrected: my first command wrote a one-line note (`.s798a_tmp_path_DONOTCOMMIT`, holding the scratch path) into the worktree root, outside the folder I may write to. I deleted it right away; `git status --porcelain` was then empty.

## 1. The tree it lands on

`git archive HEAD` into `/tmp/s798a.ji6T`, `git init`, then `git apply -v` with `package_i25_on_item20.diff`, `package_i7_on_item25.diff`, `package_i45_land.diff`, `package_lw45.diff` and `package_i17_land.diff`, in that order. All five applied, each with exit 0 and no fuzz (log: `apply_base_log.txt`). These offsets were reported:

| Package | File | Offsets |
|---|---|---|
| item 25 | `chapter_13_orchestrator.py` | hunks 2-4 +9 lines, hunk 5 +19 |
| item 7 | `chapter_13_orchestrator.py` | hunks 2-3 +34 |
| item 45 | `agents/watcher_agent.py` | hunks 6-16 +30 |
| item 45 | `chapter_13_orchestrator.py` | hunk 1 +8 |
| item 45 | `tests/test_why_report_flags.py` | hunk 1 +32 |
| lw45 | (none) | one warning only: a nested diff line with trailing whitespace (`package_lw45.diff:21`), which item 45's READY describes |
| item 17 | `agents/watcher_loop.py` | hunks 6-10 +7 |

The packages were applied whole, including their few document files (`docs/WATCHER_POLICIES_REFERENCE.md`, `docs/WATCHER_HALT_RUNBOOK.md`, and lw45's recorded patch, which this task needs).

**Item 17 and round A, by file name:** item 17 changes `agents/watcher_loop.py`, `utils/dataset_release.py`, `tests/test_dataset_release.py`, `tests/test_b140_loop_staged_name.py` and `tests/test_release_status.py`. Round A changes none of these (its 11 paths are in `APPLY_CHECK_s798a.txt`). No round A file names `agents/watcher_loop.py`: every `watcher_loop` hit in them is the text `watcher_loopback`. So item 17's last round on `agents/watcher_loop.py` does not touch round A.

Round A and the base packages share four files, all from item 45: `agents/watcher_agent.py`, `gate12_launch.sh`, `tests/test_watcher_b109_loopback.py` and `tests/test_why_report_flags.py`.

## 2. Round A on it

| s749a diff on that tree | Result |
|---|---|
| `package_A-G_s749a.diff` | applies; `gate12_launch.sh` hunks 1-2 at offset +14 |
| `package_A-W_s749a.diff` | **fails**: `agents/watcher_agent.py` hunk 7 (`@@ -4051,27 +4204,59 @@`, `_loopback_refuse_start`) and `tests/test_why_report_flags.py` hunk 1 (`@@ -1059,6 +1059,538 @@`); the rest apply with offsets +1 and +21 |
| `hand_landed_s749a.diff` | **fails** on the same watcher hunk 7 |

**Why, by reading:** in each failing hunk only the trailing context moved.

- **Watcher hunk 7.** Item 45 put `_safety_ok` and `_write_shared_halt` right after `_loopback_refuse_start`. So the hunk's last two context lines, `def _loopback_log_unwritable(...)` and its docstring, are now `def _safety_ok(self):` and `if configured_halt():`. `_loopback_log_unwritable` is still in the file, at `:4115` on the tree.
- **Flags hunk 1.** Item 45 put its `B97_HUNKS` list and `_b97_undo` between `B143_B144_HUNKS` and `def _b143_b144_undo`. Round A's block is placed where its leading context is, right after `B143_B144_HUNKS`.

**Refitted** (2 hunks; the hand diff's watcher hunk is the same hunk as A-W's):

- `package_A-W_s798a.diff`, `package_A-G_s798a.diff` and `hand_landed_s798a.diff`, made with `git diff` on the tree.
- **Proof** (`PLUS_MINUS_PROOF.txt`): the ordered list of added and removed lines is identical, by sha256, for each diff and for each file: A-W `2146ed2b...` (2482 lines), A-G `69868b96...` (493), hand `8ec3db51...` (358). The hunk counts are the same (55, 4 and 24).
- Outside the `@@` headers, the diffs of the diffs show only the moved context: A-W 10 lines (the two places above), A-G 0, hand 4.
- On the tree, A-G then A-W and A-W then A-G apply with no offset and give the same tree. The hand diff gives the same two files (`APPLY_CHECK_s798a.txt`).

**What must be decided: round A's own record of its hunks.** `tests/test_why_report_flags.py` keeps round A's WATCHER hunks word for word (`B109_ROUND_A_HUNKS`, added lines of the test), and `test_argv_builders_unchanged` undoes them through `_b109_round_a_undo`. That function asserts that each hunk, with its context, is found once.

- **As delivered** (the context-only refit), recorded hunk 7 still carries the old two context strings. My own text check (`embedded_check_s798a.py.txt`, run with `python3 -I` on the trees; it imports nothing of the repository; output `EMBEDDED_CHECK.txt`) finds hunk 7 0 times. So that assert is expected to fire and the test to be red. Not run.
- **If** lines 1353-1354 of the test file become `'     def _safety_ok(self):'` and `'         if configured_halt():'`, all 22 hunks are found once and the undo gives item 45's WATCHER byte for byte.
- That changes two added lines, so I wrote no diff for it. The file's sha256 would be `bee74017...` instead of `bc5e7c7d...`. HAND_LANDING step 0 lists both.

## 3. Package A-S (new)

**`package_A-S_s798a.diff`**, applied after A-G and A-W, changes three things:
- `tests/test_stage4_miner_launch.py:43`: `BASE_SHA256` goes from `e86463d2...` (item 45's launcher) to `4e7b427e75bee4bcbba59c092ea5855b2eb82fbee97fcd917657c04b294e3e7a` (round A's launcher).
- Its two texts that name item 45 as the recorded base would be untrue, so they change. `:68` "differs from the recorded item 45 base" becomes "... B129 round A base"; `:69` "exact item 45 base" becomes "exact B129 round A base".
- `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff`: one header, `@@ -534,4 +563,4 @@` becomes `@@ -547,4 +576,4 @@`.

**The recorded patch on round A's launcher** (`STAGE4_CHECK.txt`):
- The old patch already applies with `patch --fuzz=0`; only its hunk 4 moves 13 lines. With the new header, `patch -s --fuzz=0` applies with no offset.
- The derived launcher before round A (sha256 `3169d553...`, equal to the derived-script sum in item 45's READY) and after (`57919d39...`) differ by exactly round A's own added and removed lines: the same 27 lines, the same sha256 `ad375373...` (`stage4_derived_before_after_round_a.diff`).
- `bash -n` passes on the derived launcher before and after, and on round A's launcher.
- An own text check of `g_structure`'s markers gives the same numbers on both derived launchers.

**Old sums elsewhere** (`OLD_SUM_SEARCH.txt`): I ran `git grep -n -I -F` on the tree with the five packages, for the sha256, its first 8 digits and the blob id of each of:
- the launcher of item 45 (`e86463d2...`, blob `081a1386...`) and main's launcher (`4c51bfa4...`, blob `fd16d4eb...`);
- the WATCHER of item 45 (`2e5cf0e3...`, blob `ffa01489...`) and main's WATCHER (`27bb23b7...`, blob `c3303308...`);
- the recorded patch (`132e65b8...`, blob `2c213d48...`) and the derived script (`3169d553...`).

| Sum | Where | What must happen |
|---|---|---|
| item 45's launcher `e86463d2...` | `tests/test_stage4_miner_launch.py:43` only | A-S changes it |
| item 45's WATCHER, the recorded patch, the derived script, and every blob id of item 45's files | nowhere | nothing |
| main's launcher `4c51bfa4...` / `fd16d4eb...` | `docs/drafts/scratch_records_v1/MANIFEST.txt:6353, 7535, 8718, 9901, 11089, 12272` (inventory of old scratch folders) | nothing: a dated record of old files |
| main's WATCHER `27bb23b7...` | `docs/drafts/b119_landing_set_20261223/HAND_LANDING.md:51`, `landing_sha256.txt:2`, `run_b119_proof.sh:226` (B119's landing set, landed) | nothing: B119's own record |
| main's WATCHER `27bb23b7...` | `docs/exchange/from_beta/X-B129-ROUND-A_R1_BETA_REVIEW.md:114` | nothing: a session never edits `from_beta/`. See 6 |

So **0 other places must change**. Five files (10 lines) hold main's earlier sums as history. The runbook literals that item 45's READY calls out of scope (`docs/drafts/pwc_backup_stage4_v1/SESSION_RUNBOOK.md:326`, `:363`, sums `4c2d41c8...` and `fe964b04...`) hold none of these sums.

## 4. The to-do edit

- `ROWS_B227_B228.md` holds rows B227 and B228 as text, with what changed in each.
- **B227** is s760a's L21 row. Its code line is updated to `:4663` on the landed tree (`:4612` on `6f70b93`).
- **B228** is READY r3's row for the other worker-kill lines, with today's line numbers beside the builder's quote. Item 45 added 14 lines above them: 203/205, 323/325, 351/353, 398/400 and 433/435 become 217/219, 337/339, 365/367, 412/414 and 447/449.
- `todo_edit.diff` is made on HEAD `ebb6f68` and applies there; it gives the to-do file `57eabdf1...`, 1151 lines. It contains: a new top line; HEAD's top line and row B204's "this commit" become `ebb6f68`; s760a's note on row B129 with B227 and B228 named; the two rows after B226.
- An own check of C2: only row B129 says "this commit" in a table row, as r5 expected.
- The other landings change the top lines, so at the landing the rows count, not the diff.

## 5. The set brought up to date

| File | What changed |
|---|---|
| `landing_paths.txt` | 132 paths: s760a's 11 code paths, then the test and the recorded patch (the two new), the to-do file, s760a's 93 record paths without its `PROOF_RECORD.md`, and this folder's 24 files, then `PROOF_RECORD.md` last (25 lines; the finisher adds that file) |
| `landing_sha256.txt` | 14 lines, from the tree with A-G, A-W and A-S; the to-do line is for `ebb6f68` only |
| `HAND_LANDING.md` | step 0 (the two strings); `B=` left for the lead; section 1 checks item 45's sums and the Stage 4 test's (`8026a691...`) and patch's (`132e65b8...`); both folders' `SHA256SUMS`; 14 OK lines; 132 files; A-S in the status list and the commit message |
| `land_copy_round_a.sh` | `LIST` is this folder's list. I read it once for every path it copies: all lines of `LIST`, `SRC` → `DST`, after a plain-relative-path check. Now it also reads each source's sha256 before the copy and each target's after, and stops on any difference (`sum check: OK (n files)`). `bash -n` passes, and so did a run on two scratch files under `/tmp` with the three paths rewritten. The delivered file was not run |
| `PROOF_LIST_round_a.md` | 113 files (107 Kamrui, 6 VM101). It adds the 5 files the same scan now finds: item 45's `test_watcher_halt_persistence.py` (names `gate12_launch.sh`), item 25's `test_watcher_trigger_approval.py`, and three test files on main since `6f70b93`. It also adds item 17's three test files on the brief's word; they name no round A path. Every test file in scope that names `gate12_launch.sh` is in it; the recorded patch is named only by `test_stage4_miner_launch.py`. Row 51 no longer waits for the landed commit: item 45's L-APPLY compares with the pinned sum, not HEAD |
| `READY_round_a_r6.md`, `CHANGES_r6.md` | r6 = r5 with 14 changes, each old and new sentence word for word in `CHANGES_r6.md`. Two new sections: "Open for the lead" and the pointer to the changes |

The attack (`attack_s756a/`), s749a's diffs and READYs r3 to r5 stay as they are, by path, in `docs/drafts/b129_round_a_land_20261224/`.

## 6. What in Beta's review rested on the old bytes

- **Line 114, "matched the test undo to pre-A WATCHER (`27bb23b7...`)":** this rested on main's old WATCHER. On the refit tree the WATCHER before round A is item 45's (`2e5cf0e3...`), and as delivered the undo does not match it at hunk 7 (section 2). With the two strings it matches byte for byte.
- **Line 114, "verified all 11 listed outputs" after "A-G then A-W":** this rested on the old bytes of four of them (WATCHER, launcher, `test_watcher_b109_loopback.py`, `test_why_report_flags.py`), which now hold item 45's lines too. The other seven are byte for byte the same.
- **Line 114, "`bash -n gate12_launch.sh` were clean":** run on the old launcher. On round A's launcher on the new tree, `bash -n` passes (s798a).
- **Line 107, finding 4 (section 5: witness, exit 1, no worker killed):** this rests on section 5's bytes. Round A's section 5 lines are unchanged and their context did not move. Item 45 changed other sections (a halt check at the top; section 4 starts WATCHER without `--clear-halt`), which Beta did not review here (line 12: "No review of ... other launcher sections").
- **Line 66, the disposition (no LIVE objection to A-W with the switch off or A-G in either position):** it names no bytes. It was given on the old base and has not been asked again for the refit.

## Files (this folder)

`apply_base_log.txt`, `APPLY_CHECK_s798a.txt`, `package_A-W_s798a.diff`, `package_A-G_s798a.diff`, `hand_landed_s798a.diff`, `package_A-S_s798a.diff`, `PLUS_MINUS_PROOF.txt`, `EMBEDDED_CHECK.txt`, `embedded_check_s798a.py.txt`, `STAGE4_CHECK.txt`, `stage4_derived_before_after_round_a.diff`, `OLD_SUM_SEARCH.txt`, `ROWS_B227_B228.md`, `todo_edit.diff`, `todo_edit_s798a.py.txt`, `landing_paths.txt`, `landing_sha256.txt`, `HAND_LANDING.md`, `land_copy_round_a.sh`, `PROOF_LIST_round_a.md`, `READY_round_a_r6.md`, `CHANGES_r6.md`, this report, `SHA256SUMS`. My scripts are kept as `.py.txt`, so this folder holds no `.py` file (Gate 22, proof list row 41).

Not measured here: any hit rate, any test result on the refit tree.
