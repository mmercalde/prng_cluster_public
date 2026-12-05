# READY: audit sign-off rows added to the to-do list (task s100r, 2026-12-04 night)

Documents only. Written in `/home/michael/tfm_worktrees/s99d` (= `/mnt/scratch/tfm_worktrees/s99d`, `readlink -f`),
the documents landing candidate: main `5fe26c7` plus the uncommitted edits by s99d and the lead, all kept. No git
write, no commit, no push, no relay, no GPU, no pipeline. Nothing deleted. No draw value, data file or key opened.
No sub-agent was used: the work was one file's edits, read from five lane files, and did not split. Every shell job
ran in the foreground and finished.

## Prior record

**Searches run** (2026-12-04 22:25, in s99d; the to-do list and backup record were searched as they stood before my
edits, copies `_tools_s100r/TODO_before_s100r.md` sha256 a9176a86, `_tools_s100r/BACKUP_RECORD_before_s100r.md`
sha256 e88857f3):

    SCOPE="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
           <TODO before> docs/BACKLOG.md docs/LEADS.md docs/exchange/ <BACKUP_RECORD before>"
    grep -rlE '<pattern>' $SCOPE
    patterns: 5e3e78c, zmq_chunk_payloads, E2E-NN-1[0-7], dsk_, "git bundle", cluster_controller,
              latest_working_backup, run4-prep/data, "Pass 3", tmp_item4c, s85_combined, a631d70, 4fbd3a6,
              "step2-wiring #", miner_ledger.db, hang.log, OWNER_YES_registry_part2

Also: `awk` listing of every row of section 0b (`TODO:111-269` before), the full text of the 25 rows and the §3(a)
row edited below, `grep -n run4-prep` in the to-do list.

**Documents found:**

| Hit | What it says | Bearing |
|---|---|---|
| `TW/s99v/SIGNOFF_AUDIT_20261204.md` "Every gap" (43 rows), "Wording out of date", "Weak spots" | the source of this task | input |
| `TW/s99v/lane1_branches_worktrees.md:358-379`, `lane2a_pass2_files.md:107-149`, `lane2b_pass2_git_objects.md:88-98`, `lane2c_pass2_rest.md:92-100`, `lane3_rechecks_guard.md:152-188` | proposed row text per gap | input |
| TODO (before) B10, B13, B14 | hold E2E-NN-15, -9, -2 only | gap 3 ALREADY RECORDED in part; B51 adds the rest |
| TODO (before) C31 `:235` | names `TW/run4-prep-tools`, not `run4-prep/data` | gap 20 NEW |
| TODO (before) C16 `:220` | names `~/backups` as "not searched" only | gap 23 extends C16 |
| TODO (before) C19 `:223`, C20 `:224`, C25 `:229`, C14 `:218`, A9 `:127`, C15 `:219`, B36 `:183` | the wording the sign-off calls out of date | fixed below |
| `docs/BACKUP_RECORD_20261204.md` §1 #1-#7, §4 | no "Pass 3" section; §4 names the 64,344 as unchecked | Pass 3 stub added; §4 gets a dated line |
| `docs/exchange/to_beta/X-STEP3-STALE-CHUNK_R1_ALPHA_REVIEW_REQUEST_code.md`, `from_beta/X-STEP3-STALE-CHUNK_R1_BETA_REVIEW.md` | `s85_combined/final` and `logs_v5` used as review evidence | not a backup or disposition record; C65 stays NEW |
| `miner_ledger.db` in 9 `docs/exchange/` files | ledger use in runs; none of the lines that name it mention a backup or copy (`grep -i 'backup\|copy'` on the context: 0) | gap 22 NEW |
| "Pass 3" in `TB_RULING_REQUEST_IPC_SERIALIZATION_S150.md:16`, `:162`; `X-STEP1-CREDIT-WAL_R2_ALPHA_REPLY.md:79` | sieve passes and a test pass, unrelated | none |
| `hang.log` | the pattern also matches "changelog" (keyword noise); no hit names `~/hang.log` | gap 27 NEW |
| 5e3e78c, zmq_chunk_payloads, dsk_, git bundle, cluster_controller, latest_working_backup, tmp_item4c, a631d70, 4fbd3a6, step2-wiring #, OWNER_YES_registry_part2 | 0 hits in scope | NEW |

**Labels:** every row and note added is `NEW` to the master list except where the table below says "extend"
(the subject's row is ALREADY RECORDED and the note adds the gap). Nothing here `CHANGES A RULING`. The sign-off's own
CHANGES-A-RULING items (the s91/s92 git objects settled; A9/C14 out of date) are carried as dated notes.

**Not searched:** the host (Zeus), SER8, the rigs, `.127`, the private repository, GitHub (`ls-remote` not run),
project files outside the repository, the archives' contents. The sign-off's facts were not re-measured except the
three re-runs named under "Checks re-run".

## What was done

1. 27 row gaps (21 "row" + 6 "row + copy"): 15 new rows (A25, B51-B56, C65-C72) and 12 gaps put into existing rows.
2. 22 copy gaps (16 "copy" + the 6 "row + copy"): each named in its row as "backup pass 3 (2026-12-04), see
   `docs/BACKUP_RECORD_20261204.md` section Pass 3", and listed in the new section 7 of that record (23 lines; gap 28
   is two files).
3. Wording out of date: A9, B36, C14 (two places), C15, C19, C20, C25 and the AUDIT_PASS2_REST :226 figure (in C63);
   weak spots in A11 and C63.
4. A dated update note above section 0 (`TODO:27`) says what this pass did and that copy items are NOT copied until
   the Pass 3 columns are filled.

House style kept: old text is not removed; each change is a dated bracket `[2026-12-04 night, s100r (sign-off s99v
gap N; lane ...): ...]`. Edits were made by `_tools_s100r/edit_todo.py` (each anchor asserted to occur exactly once;
32 edits). `diff` before/after: 26 lines changed (25 rows of 0b and the §3(a) row), 17 lines added (15 rows, the
update note, one blank line). Cell counts: the same 9 rows outside 0b had a cell-count mismatch before and after
(pre-existing; none in 0b).

## Gap → row → line (line numbers of `docs/TODO_CONSOLIDATED.md` after the edit, sha256 66ecf206)

| Gap | Missing | Subject | Row | New / extended | Line |
|---|---|---|---|---|---|
| 1 | row | 13 branch files still to read | C14 | extended (with the "53 → 13" wording fix) | 227 |
| 2 | row + copy | 136 WORK-NOT-ON-MAIN folders, 10 groups; `tmp_item4c` 234 files | C65 | new | 278 |
| 3 | row | E2E-NN-1..17 triage | B51 | new | 201 |
| 4 | row | Stage 2 owner questions Q1-Q4 | A5 | extended (lane 1 proposed A5) | 125 |
| 5 | row | `TODO(step2-wiring #1..#18)` anchors | A5 | extended | 125 |
| 6 | row | branch-only suites (stage2/3 wiring; selfplay_loop gates) | A5, A3 | extended both | 125, 123 |
| 7 | row | S171 dispatch throttle (on `s173_pre_split_backup`) | A9 | extended (same branch as A9; kept in 0b, not section 5) | 129 |
| 8 | copy | 9 launcher files | A20 | extended | 140 |
| 9 | copy | `e2e-grader/data` fixtures | C13 | extended | 226 |
| 10 | copy | `solo_item4b_results.json` | C60 | extended | 273 |
| 11 | row | loopback hang vs L-4 repair 80d2bb4 | §3(a) loopback row | extended (fits that row) | 388 |
| 12 | row | `LEADS.md:304`, `:381` stale | B52 | new (lane 3 proposed §3(e); placed in 0b per the task) | 202 |
| 13 | copy | `API/` top level, 54 files | C26 | extended | 239 |
| 14 | copy | 69 guard items, 5,838 files | C24 | extended (lane 3 proposed C24) | 237 |
| 15 | copy | `~/.claude/skills`, 22 files | C19 | extended (with wording fix) | 232 |
| 16 | copy | `tfm_state_backup.sh.bak-20261204-pre-roots` | C18 | extended | 231 |
| 17 | copy | `tfm_scratch/s38_U4`, `s38_U3/lw` | A1 | extended | 121 |
| 18 | row | `/mnt/scratch/dsk_*` | C66 | new | 279 |
| 19 | row + copy | `TW/_read` | C22 | extended (lane 2a proposed C22) | 235 |
| 20 | row | `TW/run4-prep/data` | C67 | new | 280 |
| 21 | copy | `w3_binding_design/data` | C59 | extended | 272 |
| 22 | copy | `~/miner_staging/miner_ledger.db` | C20 | extended | 233 |
| 23 | copy | `~/backups` | C16 | extended | 229 |
| 24 | row | home folders named by no row | C20 | extended (lane 2a proposed C20) | 233 |
| 25 | row | `~/cluster_controller` and four more | C68 | new | 281 |
| 26 | row | s40 dry-run `bare.git` | C18 | extended | 231 |
| 27 | row | home loose files, `~/hang.log` | C20 | extended | 233 |
| 28 | row + copy | two old archives (27.9 GB + 487 MB) | C69 | new | 282 |
| 29 | row | `~/Downloads` TFM files | C20 | extended | 233 |
| 30 | row | scratch disk 96 % full | C70 | new | 283 |
| 31 | row + copy | no `git bundle --all` | C71 | new (an owner action, kept apart from C24) | 284 |
| 32 | row | 12 uncited owner files | C72 | new | 285 |
| 33 | copy | `OWNER_RULING_s90_landing_20261204.txt` after 20:18 | C18 | extended | 231 |
| 34 | row + copy | `5e3e78c` `zmq_chunk_payloads` | A25 | new | 145 |
| 35 | copy | three s166 commits | A22 | extended | 142 |
| 36 | copy | blob 6aa35ac | A23 | extended | 143 |
| 37 | row | gc risk | B53 | new | 203 |
| 38 | row | superseded unreachable objects | B54 | new | 204 |
| 39 | row + copy | `land-s94` stash a631d70/6af6b03 | B55 | new | 205 |
| 40 | row | PWC stage 2b drafts D6-D8 | B56 | new | 206 |
| 41 | copy | U7 blobs | C8 | extended | 221 |
| 42 | row | card-run rule (lead's line) | B47 | extended (lane 2c proposed B47) | 197 |
| 43 | copy | 32,953 of the 64,344 | C24 | extended (rows C1-C22 name the folders) | 237 |

Count: 27 row gaps (15 new rows, 12 into existing rows: 1, 4, 5, 6, 7, 11, 19, 24, 26, 27, 29, 42); 22 copy gaps, each in
a row and in `BACKUP_RECORD` section 7 (P3-1 to P3-23).

Hashes such as `5e3e78c` are written without "commit", "at" or "landed" before them: the landing check's C3 resolves
those in section 0 (0b is parsed as section 0), and unreachable objects are not in this clone.

## Wording fixes (before → after; old words kept, a dated bracket added)

| Row | Before | After (added) |
|---|---|---|
| A9 (129) | "(`23919ad`, no remote copy)" | + "[… out of date: pushed to GitHub origin 2026-12-04 12:39 (main checkout reflog `origin/s173_pre_split_backup@{2026-12-04 12:39:26 -0800}: update by push`, `23919ad`)]" |
| C14 (227) | "`s173_pre_split_backup` is still local only" | + "[… out of date: pushed to GitHub origin 2026-12-04 12:39, `23919ad`, main checkout reflog]" |
| C14 (227) | "53 are not and are still to be read by the lead, file by file." | + "[… out of date: the lead's read record (`BRANCH_FILE_LINEAGE_20261204.md:123-143`) leaves 13 to read; listed at the end of this cell]" |
| B36 (186) | "`TFM_RIG_PROFILE=config` plus set id not refused" | + "[… out of date: main refuses it in all three shells, `ramdisk_preload.sh:25`, `run_step3_full_scoring.sh:70`, `run_scorer_meta_optimizer.sh:94` (`[s57f W-1a]`); the other parts of this row are still UNVERIFIED]" |
| C15 (228) | "NOT BUILT; lead to build." | prefixed "[… the next three words are out of date; see the BUILT, NOT LANDED note at the end of this cell]" |
| C19 (232) | "240 files with no other copy"; "ONE COPY on VM101" | + "[… out of date: the afternoon only-copy backup holds the skills; by sha256 22 of 259 files (1,730,790 B) still have no copy …; still not in the 2-hourly state backup]" |
| C20 (233) | "ONE COPY each"; "29, 14 and 30 files absent or different by a size-only check" | + "[… out of date: by sha256 all 243 files of the three folders have a copy …]" |
| C25 (238) | "6 files absent or different" | + "[… out of date: by sha256 all 525 files have a copy]" |
| C63 (276) | (in `AUDIT_PASS2_REST_20261204.md:226`) "83 more worktrees 25,858 / 286.7" | note in C63: "should read 26,158 files, 368.4 MB (`DATA_GAP_BY_WORKTREE.tsv`; the audit's totals are right; the audit file is left as written)" |

Weak spots recorded: A11 (131) tip `2d3e5ce` held on VM101 only by `refs/remotes/public/claude/project-status-review-r222oc`,
GitHub copy UNVERIFIED; C63 (276) `TW/registry-repair` (1,577 files, 110.3 MB) named by no other row.

The audit report `AUDIT_PASS2_REST_20261204.md` was not edited: it is another task's record (untracked in this clone,
`git ls-files` empty); the correction is in C63. If the lead wants the figure corrected in the audit itself, that is
one line at :226.

## Checks re-run by me (the rest is the sign-off's and its lanes')

- `GIT_OPTIONAL_LOCKS=0 git reflog show refs/remotes/origin/s173_pre_split_backup` in the main checkout:
  `23919ad … @{2026-12-04 12:39:26 -0800}: update by push`.
- `grep -rn 's57f W-1a'` in the main checkout: `ramdisk_preload.sh:25`, `run_step3_full_scoring.sh:70`,
  `run_scorer_meta_optimizer.sh:94`.
- `df -h /mnt/scratch` at 22:23: `388G 350G 19G 96%` (the sign-off said 95 %; C70 uses 96 %).
- `ls -d` of the Pass 3 source folders `TW/land-s94`, `tfm_scratch/s38_U4`, `s38_U3/lw`, `TW/_read`,
  `w3_binding_design/data`, `e2e-grader/data`, `run4-prep/data`: all present.
- Not re-checked: every count and size in the new rows and notes (the sign-off's), the `DATA_GAP_BY_WORKTREE.tsv`
  recount (not found under `~/tfm_only_copy_20261204/` at depth 3; taken from lane 2c S3-20), whether the card-run rule
  is the owner's own words (B47 says it is the lead's line).

## Landing check output

`python3 scripts/todo_landing_check.py` (s99d, checks C1-C6), before my edits and after:

    before:  todo landing check: pass against base HEAD      (exit 0)
    after:   todo landing check: pass against base HEAD      (exit 0)

The C7 guard (s98a's script, not on main) through the lead's wrapper `python3 _tools_s99d/run_c7.py`, which reads the
s99d to-do list (`_tools_s100r/c7_before.txt`, `c7_final.txt`):

| Run | items_total | items_named | Unnamed items |
|---|---|---|---|
| lead's earlier run (`_tools_s99d/c7_run2.txt`) | 310 | 307 | the 3 known root loose sets: `API/` top, `TW/` top (3 files), `SUB/` top |
| before my edits (22:2x) | 312 | 307 | those 3 (`TW/` top now 8 files: tonight's `s100b.launch.log`, `s100r.launch.log`, …), plus `TW/s100b` (1 file, tonight's pass-3 agent) and `TW/s99v` (19 files, the sign-off) |
| after my edits | 311 | 307 | the 3 root loose sets plus `TW/s100b` |

So the guard is no worse: `TW/s99v` is now named (the rows cite `TW/s99v/...`), and the only unnamed item beyond the
three known root sets is `TW/s100b`, another agent's folder started tonight (in-flight; the lead names or retires it
with the pass 3 record). Both runs exit 0 (the wrapper reports; it does not fail).

## Files changed (for the landing command)

    docs/TODO_CONSOLIDATED.md                                  sha256 66ecf206 (was a9176a86 after s99d and the lead)
    docs/BACKUP_RECORD_20261204.md                             sha256 68936cda (was e88857f3); new section 7, one dated line in section 4
    docs/drafts/item6_v1/READY_S100R_AUDIT_ROWS_20261204.md    this report (new)

Not for landing (working files, in s99d, untracked): `_tools_s100r/` (`edit_todo.py`, `edit_log.txt`, the two "before"
copies, the check outputs). The existing s99d edits to `AGENTS.md`, `CLAUDE.md` and the rest of the to-do list are
untouched.

## For the lead

- Fill `docs/BACKUP_RECORD_20261204.md` section 7 (archive name, sha256, locations, checked) after pass 3. Each row
  that says "backup pass 3" points there; until it is filled, those 22 gaps are open.
- P3-14 (`~/latest_working_backup.tar.gz`) may hold credentials per the source; the stub says the owner reviews it
  before it goes off-box.
- The owner's close condition (a re-check finds 0 gaps) needs a re-check after pass 3; this pass adds the rows only.
- Section 1 (summary counts) was not recounted, as in the earlier 0b passes.
