# READY s321a: one-dataset, the hand-start sentence on the ready_gone advice

Build agent s321a, Team Alpha. Written 2026-12-12 10:15 PST (`date`), updated after the last run (see Runs).
Worktree `/home/michael/.local/state/api-agents/worktrees/20261212-100104-s321a`, main `e8a4953`.
Nothing here measures hit rate. No commit, push, landing, pipeline, GPU or host access.

## Prior record

**Searches run** (worktree at `e8a4953` + s316a package applied):
- `/bin/grep -rlF -- PAT` with PAT = `ready_gone`, `start by hand`, `hand-start` over
  `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
  docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`docs/TB_RULING_REQUEST_*` is inside
  the `TB_RULING_*` glob; 11 files).
- Hits: `ready_gone` in `docs/TODO_CONSOLIDATED.md:5` (the s316a line), the Beta R2 review and the R2 reply;
  `start by hand` in TODO line 5 and the R1 review request; `hand-start` in the catalog `:155` and TODO `:607`,
  both about the RANGE-MINER fleet launcher (read: not this subject).
- Read: CLAUDE.md; Beta R2 review Q4 (`docs/exchange/from_beta/X-ONE-DATASET_R2_BETA_REVIEW.md:61`);
  s316a READY (`READY_s316a.md:45-54`, `:86-87`) and its length script.

**Documents that decide this:**
| Source | What it says |
|---|---|
| Beta R2 Q4 (`X-ONE-DATASET_R2_BETA_REVIEW.md:61`) | "For a hand start, say that localhost must still have verified copies. Another remote machine answering is insufficient." |
| Owner 2026-12-12 09:59 (brief) | "One-dataset: yes, add the hand-start sentence to the ready_gone message at :1035 too, as Beta asked." |
| s316a (`READY_s316a.md:50-54`) | put the sentence on the silent-rig advice only; noted ready_gone "fits: ends What to do at 522 of 600" |
| Owner 2026-12-11 07:10 (handoff A5, via s316a READY `:26`) | WATCHER keeps 600 characters of a line |

**Labels.** Hand-start sentence on ready_gone: ALREADY RECORDED (Beta R2 Q4; owner 09:59), built here.
Nothing else is raised. Nothing CHANGES A RULING.

**Not searched:** the hosts, ser8 archives, the private repository, project files outside the repository.
The handoff sections A2/A5/A7/A9 were not re-read here beyond what s316a's READY cites (UNVERIFIED by me).

## Inputs checked

- `package_s316a.diff` sha256 `75a3e17c...5e157d8`: matches the brief. `git apply --check` on `e8a4953`: clean;
  applied. After applying, every code and test file listed in `SHA256SUMS_s316a` matched its sha256 (15 files).
- R2 reply on main `docs/exchange/to_beta/X-ONE-DATASET_R2_ALPHA_REPLY_history_builder_and_step3_guard.md`:
  sha256 `f53d66f6...cc68`, unchanged.

## The change

1. `run_step3_full_scoring.sh:1035`, the ready_gone "What to do". Before (s316a):
   "see whether these machines restarted or their ramdisk was cleared or reloaded, then start Step 3 again,
   which copies the files afresh". Now:
   "see whether these machines restarted or their ramdisk was cleared or reloaded, then start Step 3 again to
   copy them afresh; a start by hand needs verified copies on localhost, not just another rig answering".
   - Same meaning as the silent-rig advice at `:1040` (s316a): a hand start goes ahead only while localhost holds
     verified copies; another rig answering is not enough. Shorter words, because of the 600 limit.
   - **One wording change besides the new sentence:** ", which copies the files afresh" became " to copy them
     afresh" (5 characters fewer). Reason: with the full s316a sentence the longest form ended "What to do" at
     611-630 of 600 (measured candidates). Now it ends at **595 of 600** (7 rigs, `alert_length_s321a.sh`).
     Margin is 5 characters. Any later growth of this line, or of the node-list format, must be re-measured.
   - Only line 1035 changed in the script. Line count 1536 before and after. **No reply citation moves**, so
     the reply digest stays `f53d66f6...`.
2. `tests/test_step3_history_guard.py`:
   - New `TODO_READY_GONE` constant and `check_ready_gone_names_the_hand_start` (added to `CHECKS`). It runs the
     ready-mark-removed fixture and asserts the exact advice; then builds the longest form (7 rigs) from the
     script's own text and asserts the hand-start sentence is in it and "What to do" ends at or before 600.
   - New mutant `ready_gone_todo_no_hand_start`: removes the sentence; the new check must go red.
   - The existing ready_gone assertions (`check_copies_gone_is_not_a_mismatch`, "restarted" and "afresh") still
     hold; their mutants are unchanged.
3. `docs/TODO_CONSOLIDATED.md:5`: one sentence added (no new line): "Round s321a (owner 2026-12-12 09:59) adds the
   same hand-start sentence to the ready_gone advice (`run_step3_full_scoring.sh:1035`), package
   `package_s321a.diff`, hashes in `SHA256SUMS_s321a`."
4. `docs/drafts/one_dataset_b2_20261210/alert_length_s321a.sh`: copy of s316a's length script, header line only
   changed. Output: every form inside 600; ready_gone 7 rigs 595 (was 522), no_answer 7 rigs 580 (unchanged).

## Package

`package_s321a.diff` against `e8a4953`: s287a..s316a plus this round. Files and sha256: `SHA256SUMS_s321a`.
- 15 files (the s316a set; the three that differ from s316a: `run_step3_full_scoring.sh`,
  `tests/test_step3_history_guard.py`, `docs/TODO_CONSOLIDATED.md`; the other 12 hash the same as in
  `SHA256SUMS_s316a`).
- sha256 `c85a3ff73bbdfd6705900e32847746e5b1619a50f929a3ae4d2dfe2d3c83c6fd`.
- Checked: `git apply --check` and apply on a clean `--shared` clone at `e8a4953`; all 15 files byte-equal (`cmp`)
  to this worktree. Clone removed.
- R2 reply digest unchanged: `f53d66f609c71180238c10bece7d84f04531c13cb76daf8790e77af6771ccc68`. No line number
  in the script moved, so no reply citation moves.

## Runs

One suite at a time, venv `~/venvs/torch`, `--basetemp` inside the worktree. Times PST 2026-12-12.

| Suite | Result | Peak processes |
|---|---|---|
| `tests/test_step3_history_guard.py` alone, final (10:19:29 to 10:34:19) | **140 passed** (14 min 48 s): 46 gates, 94 mutants killed (s316a: 138 = 45 + 93; +1 gate, +1 mutant) | 5 |
| `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | 11 passed | 1 |
| `tests/attack_s293a/test_s293a_attacks.py` | 4 passed, 1 failed: `test_a2_same_second_concurrent_start_shares_the_one_folder` = the expected A2 (owner-recorded limit; Beta R2 "Ran locally" `:73`) | 4 |
| `tests/test_s295a_lock_and_trap.py` | 3 passed | 4 |
| `tests/test_s297a_run_dir.py` | 8 passed | 4 |
| `tests/test_dataset_histories.py` | 60 passed | 2 |
| `tests/test_s50c_c5_c1.py` | 8 passed | 3 |

- Peak processes = the pytest process plus all its descendants, sampled every 0.3 s (`ps`). Peak **5**, inside 6.
- An earlier full run of the history guard (10:02 to 10:17, before the 7-rig length assertion was added to the new
  check) also gave 140 passed. I counted that one by working folder, which also caught my own tool shells;
  it read 9. That count is not the suite's own fan-out; the descendant count above is.
- A first attempt at the final run errored at setup (138 errors in 5 s): I had deleted the `--basetemp` parent.
  Recreated and rerun; the result above is the rerun.
- Not run, by the brief: the runtree proof, `tests/test_s57f_step23_fixup.py`. No fresh-copy proof (the lead's).
- Length script `alert_length_s321a.sh`: all forms inside 600; ready_gone 595, no_answer 580.

## Limits

- Synthetic fixtures only; no rig, no real Step 3 run. Says nothing about hit rate.
- The 600 margin on ready_gone is 5 characters at 7 rigs.
