# X-M1-ITEM21 R1: Alpha review request. CODE review before commit: record-only trigger requests for Chapter 13 runs outside the loop

## Prior record

**Searches run** (s709a, worktree at `665e8b4`). `/bin/grep -rlE -- "<term>" S`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` includes the requests). Counts are files.

| Term | Files | Opened for this request |
|---|---|---|
| `audit.only\|audit_only` | 26 | the to-do row, `CHAPTER_13_AUDIT.md`, Beta's grading-link R2 and item 7 plan R1 |
| `pending_approval` | 14 | the same places |
| `record.only` | 10 | the to-do list |
| `no_counted_grade` | 5 | none |
| `audit_request_dir`, `write_json_once`, `watcher_requests.*(symlink\|symbolic\|link)`, `M1 item 2[01]\|M1-ITEM2[01]\|item 6 P[24]` | 0 | |

Also: no file name under `docs/exchange/` holds `ITEM21`, so this is a new thread. `git diff --stat d1ec02e HEAD` over the four files of this package: no change.

**What already records the subject** (to-do line numbers are at the base `d1ec02e`; the row is `:176` on `665e8b4`).

| Where | What |
|---|---|
| `docs/TODO_CONSOLIDATED.md:174` | The open row. "Close before the counted route uses the orchestrator" |
| `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:60` | Your finding: a synthetic first miss reached `pending_approval` |
| `docs/exchange/from_beta/X-ITEM7-PLAN_R1_BETA_REVIEW.md:95` | "Keep independent Chapter 13 entry points outside the live workspace or close the applicable binding and audit-only gaps before use" |
| `docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md:65-69` | Watch file creation with an event watch; polls can miss a short-lived file |
| `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:354-364`, `:765` | The record at creation, landed for the loop; the general fix is P2 |
| `docs/CHAPTER_13_AUDIT.md:192` | The old stage rules are superseded; outside the loop a fired trigger still asks a person |

**Labels.**

| Item | Label |
|---|---|
| The fault; a separate record, written once, at creation | ALREADY RECORDED (`TODO:174`; item 6 plan v4) |
| Record-only for the daemon, for repeated cycles and for the hand-run command; refusal of an unknown mode; clearing the last request at cycle start | NEW |
| The first attack's B1, B2, G1 to G5, N1 to N5 | ALREADY RECORDED (`attack1/ATTACK_s676a.md`); NEW to you |
| The second attack's G1, N1, N2 | ALREADY RECORDED (`fixattack/ATTACK_l007a_item21.md`); NEW to you |
| The memory rerun used the first build, not this round's package (L16) | NEW as a stated limit |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling files under `logs/`, the hosts, SER8 archives, the private repository, project files not in the repository, the full text of the exchange threads, `docs/drafts/` as a whole, the builder's brief and its check `CHECK_s663a.md` (not among my inputs).

## Request

- **Review class: BEFORE COMMIT.** The master row places the counted route behind this fix.
- **Base commit:** `d1ec02ecf90452ad57f00c345e705af469f375f8`. The package also applies unchanged on `665e8b4` and gives the same four hashes.
- **Main when this was written:** `665e8b4d` (2026-12-23). Five commits lie between the base and main: `a5443553`, `a2a697f6` and `b6f5e60f` (exchange records), `9b2fe335` (documents), and `665e8b4d` (B156, the proof-lane runner and its tests). None of them touches a file of this package: `git log d1ec02e..665e8b4 -- <the four files>` prints nothing.
- **Review clone:** `~/tfm_worktrees/i21-beta-r1-20261223` on VM101. HEAD is the base, no remote, the package applied and not committed.
- **Records in that clone:** `docs/drafts/m1_item21_beta_r1_20261223/`, with `build/`, `attack1/`, `mem/` and `fixattack/`. Every record path below starts there.
- **Boundary:** write nothing except your review file. Run anything under a temporary directory. Synthetic data only.
- **Who did what:** built by s671a, attacked by s676a, fixed by s687a (fix round 1 of at most 2), attacked again by l007a. s688a reran two test files. The two attack reports are by jobs other than the builders'.

Nothing here measures hit rate.

## What it is

Outside the loop, a fired Chapter 13 trigger writes `pending_approval.json`, which `--approve` can act on. The loop already writes a harmless record instead. This package gives the other runs the same choice:

    python3 chapter_13_orchestrator.py --daemon --approval-requests audit_only --audit-request-dir /abs/existing/dir
    python3 chapter_13_triggers.py --request-approval --approval-requests audit_only --audit-request-path /abs/new_file.json

**The default stays `actionable`, so landing this does not close the master row** (`build/READY_i21.md:49`). The gap closes when record-only is made mandatory or the default, which is the owner's to decide (`build/READY_i21.md:203-204`).

Two changes are live with no new option: the shared write-once writer finishes a short write or fails, which also covers the loop's record and `--result-json`; and each cycle starts by clearing the previous cycle's request.

**Owner rulings, as the READY quotes them:**

| READY line | Text |
|---|---|
| `build/READY_i21.md:18` (row B129) | "Who may start work, and that request files in `watcher_requests/` obey the same switch, lock and limits" |
| `build/READY_i21.md:19` (`TODO:189`) | "The gate reads only `loop_runs/<cycle>/c13_request_audit_only.json`" |
| `build/READY_i21.md:12` | The "governing rule" the row cites "was superseded 2026-12-10, its own closing condition stands" |

The READY names no owner ruling that settles this package's own choices. Nine questions to the owner are open (`build/READY_i21.md:199-211`).

## Files

Hashes and line counts are after the package, on the base. s709a applied it to a clean tree and all four match `build/LANDING_HASHES.txt`.

| File | +/- | Lines | sha256 |
|---|---|---|---|
| `chapter_13_orchestrator.py` | 54/12 | 1455 | `def56e24e76b7e6cf8dbeb0ac70db24b398ba5ee6fb07959bcc890e0cc8faa8c` |
| `chapter_13_triggers.py` | 118/11 | 1187 | `1eb2ee76e2efe6fef82b294de49ede5b5384612ae611710523a3aff7d92dbe50` |
| `docs/COMPLETE_OPERATING_GUIDE_v2_0.md` | 2/0 | 1183 | `a02a439b4f5f8ea977ddd75475d982361f642eb040bd8c9f1f593781f10aa5d4` |
| `tests/test_m1_item21_record_only.py` (new) | 608/0 | 608 | `47def0483056b60d4da1c665482c84379f758a7281db4cfa792cca6af77d445b` |

| Record | sha256 |
|---|---|
| `build/package_i21_r2.diff` (what you review) | `419c9967b5530aa5ffd23807613587cbb5a7a8e9241b6840f2991aed92c3f7e2` |
| `build/READY_i21.md` | `7ca177a809fdb14d067e35d6ba14b0392ba3339f9e47fda97d0ce99cad76b46f` |
| `build/CHANGES.md` | `ac08f4e04f68cd8dcfc2e251d6015db09433a2d2b4be575bfbd2315a9895b33d` |
| `build/DELTA_FOR_ATTACK.md` (fix round alone) | `234da89a2d8f50d28fffb405bbfff1a046dc5ba05ed4ae3b8298af75915dcd81` |
| `build/LANDING_HASHES.txt` | `3175189952978e65e4a6db4c4f15af7817e945fcacdbc55defe35e58a934d004` |
| `build/todo_row.txt` | `399a0e47d97d001a1780e6a5c5ca710159931ca12f2792289360170c6b9a722a` |
| `attack1/ATTACK_s676a.md` | `88b176e566948d26ce8b78490a6d527feaeba547417be6080df8d94fbacd2f66` |
| `fixattack/ATTACK_l007a_item21.md` | `4786a792c608b113f270185f2594ba6955dcbc8ade7bf45a1a3a0ab3d14385ac` |
| `mem/RERUN_s688a.md` | `03e87340839a02b1875e0ad85e5d89260387da07dfab76758e06027cc6a47f37` |

`build/READY_i21.md:47` still says "READY FOR BETA: not yet". It was written before the second attack and the memory rerun.

**Where to look:** in `chapter_13_triggers.py`, the path rules `:90-131`, the writer `:134`, the settings check `:286`, the unknown-mode refusal `:569`, the record `:595-622`, the hand-run draw id `:1147`. In `chapter_13_orchestrator.py`, the clearing `:340`, the cycle and draw ids `:355-358`, the option checks `:1199`.

## What the attacks found and what the fix round did

**First attack, on the first build** (`attack1/ATTACK_s676a.md:1-2`): "BREAK: 2, GAP: 5, NIT: 5" and "READY FOR BETA: no, because a record cut short on disk is reported as written (B1), and the "not in watcher_requests" rule does not hold when that folder is a symlink (B2). Neither one opens the approval step."

**Second attack, on this package** (`fixattack/ATTACK_l007a_item21.md:24`): "BREAK 0, GAP 1, NIT 2. READY FOR BETA: yes. G1 is a missing test, not a fault in the code."

| First attack's finding | Fix round | Evidence |
|---|---|---|
| B1: a record cut short is reported as good | Fixed | Before: exit 0 and 700 bytes that do not parse (`fixattack/logs/p21_f21_short_write.log:2-4`). After: exit 99, no file (`p21_p21_short_write.log:2-3`) |
| B2: `watcher_requests` behind a link is accepted | Fixed | Before: daemon exit 0, the record is where WATCHER scans (`p21_f21_link_wr.log:2-3`). After: exit 2, no file (`p21_p21_link_wr.log:2-3`) |
| G1: a record names no draw or cycle | Fixed | `p21_p21_crash_after.log:5`. A killed and restarted daemon still writes two records for one draw (`:2`) |
| G2: a counted fire can be lost with no record | **Not fixed. L9 and question 1** | below |
| G3: the link rule was not tested | Fixed for the working directory; the rest is L13 | `build/logs/mut1.log`, `mut3.log` |
| G4: the hand-run command can write where the gate looks | Fixed for that command; L8 for the orchestrator | `p21_p21_single_wr.log:2-3`, exit 2 twice |
| G5: the real loop gates have not run | **Not closed. L10** | below |
| N1: short option names stopped working | Fixed | `p21_p21_abbrev.log:2-4` |
| N2, N4: help text, operating guide | Fixed, text only | `build/CHANGES.md` |
| N3: the result does not list the directory | Fixed | a named test, `tests/test_m1_item21_record_only.py:590` |
| N5: trailing slash | Fixed | `p21_p21_other_paths.log:6`, exit 2 |

The logs named `p21_*` are in `fixattack/logs/`.

## Test results

| Test file | Tree | Result | Read at |
|---|---|---|---|
| `tests/test_m1_item21_record_only.py` | plain | 29 failed, 2 passed | `build/logs/item21_base.log:821`; `fixattack/logs/lane2.txt:1` |
| | first build | 15 failed, 16 passed | `build/logs/item21_first_build.log:394`; `fixattack/logs/first_build21__new_tests.log:394` |
| | package | 31 passed | `build/logs/item21_new.log:2`; `fixattack/logs/lane.txt:1` |
| `tests/test_c13_audit_result_g.py` (default unchanged) | plain | 10 passed | `fixattack/logs/lane2.txt:3` |
| | package | 10 passed; 17/17 mutants killed | `build/logs/g_new.log:214`, `gmut_new.log:18`; `fixattack/logs/lane2.txt:2` |
| `tests/test_watcher_loop_lane_a.py` | package | 30 passed | `build/logs/lane_a.log:46` |
| `tests/test_outcome_known_k125.py` | package | 11 passed | `build/logs/k125.log:188` |

- s709a also ran the first two files on the package tree: 31 and 10 passed. GA2 of the second file needs `G_BASE_ROOT` set to a plain tree of the base; without it, it fails for that reason alone.
- The builder's 16 weakened copies of this round's lines are all caught (`build/logs/mut0.log` to `mut3.log`: 18 lines, two of them repeats; `build/READY_i21.md:102`). l007a read these logs and did not rerun them.
- The first build's own logs are not in the records. Its wider results can be read in s676a's: `attack1/logs/base/SUMMARY` and `attack1/logs/new/SUMMARY`.

**The memory stop and its rerun.** s676a ran two trees side by side in one 4 GB limit, and runs of two files were killed (`attack1/ATTACK_s676a.md:4-8`). s688a ran each file alone on VM101, on the plain tree and **with the first build's package** (`package_i21.diff`, sha256 `df9388ee...`, `mem/RERUN_s688a.md:35`):

| File | Plain | First build | Highest peak, all processes | Read at |
|---|---|---|---|---|
| `tests/test_grading_link.py` | 61 passed, G61 failed | the same; G58 passes in both | 0.89 GiB | `mem/logs/plain_grading.log:172`, `:175`; `pkg_grading.log:172`, `:175`; `SUMMARY:2`, `:4` |
| `tests/test_ll6_inference_bundle.py` | 16/16 gates, 17/17 mutants | the same | 2.44 GiB | `mem/logs/plain_ll6.log:228`; `pkg_ll6.log:228`; `SUMMARY:6`, `:8` |

Nothing was killed. G61 is a known red on main. Neither file has run with this round's package (L16).

## Stated limits (say if any is wrong)

L1 to L12 are the READY's own (`build/READY_i21.md:186-197`), in its order.

| # | Limit | Evidence |
|---|---|---|
| L1 | The default call still writes an actionable request | GA2 (above); `tests/test_m1_item21_record_only.py:171` |
| L2 | A request already waiting stays approvable | pinned by the test at `:319` |
| L3 | `request_selfplay` still writes `watcher_requests/*.json` in every mode | `chapter_13_triggers.py:943`; a search of the `.py` files finds the definition and no call, except as text in a documentation script |
| L4 | The walk-forward gate does not read the new records | `agents/walk_forward_gate.py:2983` reads one fixed file name |
| L5 | If a record cannot be written, the cycle is an error and the daemon clears the draw flag. The fire is then only in the log and the cycle history | `fixattack/logs/p21_p21_failed_sealed.log:2-4` |
| L6 | Two fires in one second share a `request_id`; file name and sha256 differ | by reading, `chapter_13_triggers.py:595-622` |
| L7 | The outcome text stays `pending_approval` in record-only mode | `fixattack/logs/v21_tiny_writes_p21.log:1-2`: that outcome, and no pending file |
| L8 | The orchestrator's `--once --audit-request-path` still accepts `watcher_requests/` and `loop_runs/`, as on main | l007a confirms it (`fixattack/ATTACK_l007a_item21.md:95`) |
| **L9 (G2)** | **A counted fire can be lost with no record** | **see question 1** |
| **L10 (G5)** | **The real loop gates have not run with this package.** Both loop files stop at set-up away from VM101. They must run there before landing | first build: 4/10 and 0/12, the same on the plain tree (`attack1/logs/base/SUMMARY:15-16`, `attack1/logs/new/SUMMARY:15-16`). Not run on this round's package |
| L11 | The link rule knows `watcher_requests` in two places only: the working directory and the program's directory | `chapter_13_triggers.py:90-98` |
| L12 | A disk that is really full was not tested; short writes were simulated or forced by a file-size limit | l007a simulated "no space left" part way: error, no record, no leftover (`fixattack/logs/v21_disk_full_midway_p21.log:1-2`) |
| L13 (l007a G1) | No test covers the second of those places, the one WATCHER scans (`agents/watcher_dispatch.py:641-644`). With that check removed all 31 tests stay green. The code is right today | `fixattack/logs/m21.txt:1`; repeated by s709a, 31 passed; the real case is refused (`v21_program_dir_p21.log:1`) |
| L14 (l007a N1) | The hand-run command accepts a record **file** named `watcher_requests` or `loop_runs`. By reading: in a workspace without that folder, WATCHER would then find no request folder there | `fixattack/logs/v21_file_named_p21.log:1-2` |
| L15 (l007a N2) | This package and M1 item 20's do not apply on top of each other. Whichever lands second needs a new diff and new hashes | repeated by s709a: `git apply --check` fails in both orders at `chapter_13_orchestrator.py`. l007a merged them by hand in a scratch tree: 72, 31 and 10 passed (`fixattack/logs/both.txt:1-3`) |
| L16 | The two memory-stopped files have run with the first build only | `mem/RERUN_s688a.md:35`; `build/READY_i21.md:122` |
| L17 | The other wider files (blind gate, Step 0, LL-7, LL-5, run 4 routing, soak) and the core list have not run on this round's lines either | `build/READY_i21.md:122`, `:180` |

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. G2, a counted fire lost with no record.** The advisor sends this one to you as a question (2026-12-23). What was seen:

- A sealed daemon killed after the grade is written and before the record: after the restart the outcome is `no_counted_grade`, with 0 records (`fixattack/logs/p21_p21_crash_window.log:2-4`; the first attack saw the same, `attack1/logs/probes/crash_window.log:2-4`).
- The record folder missing at the fire, then put back: `error`, then `no_counted_grade`, no record. The trigger is still in the history line (`fixattack/logs/p21_p21_failed_sealed.log:2-4`).
- The plain tree can lose its request in the same way. In l007a's five kills, one lost it (`kill2.log:2-3`), three had already written it (`p21_plain_crash_window_actionable.log:2-3`, `kill1.log:2-3`, `kill4.log:2-3`) and one restart ended in an error (`kill3.log:2-3`).

The grade itself is kept and nothing reaches the approval step. What is lost is the note that a trigger fired. As a prediction about hit rate: none on the grade; a regime-change signal could be missed. A repair needs an identity per grade and a rule for finding and repeating a missed fire. **Is this acceptable as a stated limit for this landing, with the default off? Must it be closed before a counted run uses this route, and is an identity per grade the right way?**

**Q2. The approval file.** Can any path in `run_cycle` or the two command lines, started record-only, still open `pending_approval.json`, including on a crash or a failed write?

**Q3. The record.** Can a record be reported as written when it is not whole on disk? Is the change to the shared writer safe for the loop's record and for `--result-json`?

**Q4. The path rules.** Can a record still land where WATCHER or the walk-forward gate reads, outside L8 and L11? Should the missing test (L13) and the file name case (L14) be closed before landing, or can they wait?

**Q5. Refusing early, and clearing.** Is it right that the directory must already exist, so that a mistyped path is refused before grading? Is clearing the previous request at cycle start safe for every caller of the class?

**Q6. After a failed record write** the daemon clears the draw flag (L5). Is that acceptable for a counted route, or must it stop?

**Q7. Evidence before counted use.** With the default left as it is, what should be required before a counted run uses the orchestrator outside the loop? Are the runs in L10 and L16 on VM101, with this package, enough for landing?

**Q8. The `--once` file option.** Should it also refuse `watcher_requests/` (L8)? The hand-run command now does.

**Q9. The stated limits.** Is any description wrong, or is any other limit a `LIVE` objection for this landing?

## Not asked

The nine owner questions (`build/READY_i21.md:199-211`), and M1 item 20, which has its own request after this one. Your review is independent and not binding; the owner decides.
