# X-M1-ITEM20B R1: Alpha review request. CODE review before commit: Chapter 13 takes one failed look at a file for an error, not for "no file", and a running daemon keeps the retrain it knew (M1 item 20 part b, row B224); no switch

## Prior record

**Searches run** (s824a, 2026-12-24, in a worktree at `7fae296`). `/bin/grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` includes the requests). Counts are files.

| Term | Files | Opened for this request |
|---|---|---|
| `M1-ITEM20B\|ITEM20B\|item 20 part b\|M1 item 20 part b` | 0 | |
| `l118a\|l112a\|l139a\|l104a` | 0 | |
| `chapter13_cooldown_state` | 2 | `docs/CHAPTER_13_AUDIT.md:109`, `:373` (read); `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md` (not opened) |
| `last_retrain_at` | 2 | the same two |
| `CooldownState` | 1 | `docs/CHAPTER_13_IMPLEMENTATION_PROGRESS_v1_2.md` (not opened) |
| `increment_run_counter` | 1 | `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md:67`, `:100` (a line list only) |
| `new_draw\.flag` | 9 | row B224; `X-M1-ITEM21_R1_BETA_REVIEW.md:96`; part a's request (the others are chapter and progress files, not opened) |

Also, in `docs/exchange/from_beta/` (`/bin/grep -rlE`): `cooldown` 7 files, `new_draw\.flag|draw flag|NEW_DRAW_FLAG` 1, `grade order|graded twice|counted twice` (`-i`) 1 (`X-M1-ITEM20_R1`). Each hit was read at its line (see "Earlier Beta answers"). No file name under `docs/exchange/` holds `ITEM20B`: this is a new thread. Part a's request and Beta's review of it were read; the review whole.

**What already records the subject.** Rows are named; their line numbers move with every landing that edits the to-do list (line at `7fae296` in brackets).

| Where | What |
|---|---|
| `docs/TODO_CONSOLIDATED.md` row B224 (`:546`) | the draw flag (B1) and the prediction pool (B2), each misread on one failed look, and the same `exists()` pattern at the halt files, the flag check and the other inputs; "OPEN 2026-12-24, not placed" |
| row B223 (`:224`) | part a, landed `496fa25` |
| `docs/exchange/from_beta/X-M1-ITEM20_R1_BETA_REVIEW.md:38`, `:61-74` | Beta's one LIVE objection to part a: one failed lookup of the previous file starts over; "Allow only genuine absence to start over" |
| `docs/CHAPTER_13_AUDIT.md:109`, `:373` | the cooldown is never reset on the daemon and `--approve` paths (B5, B7) |

**Labels.**

| Item | Label |
|---|---|
| No draw graded twice, no hit stored as a miss, no early retrain request because one look at a file failed | ALREADY RECORDED as the requirement (M1 item 20; row B224); the package is NEW to you |
| A running daemon keeps the retrain it knew; a retrain recorded by another program is taken | NEW (attack l112a B1, B2; READY_l118a section 2) |
| No request in a cycle in which another retrain was recorded | NEW code; whether it is a new rule is Q4 |
| G1 to G3, N1 to N5 of the read l139a | ALREADY RECORDED (`read/ATTACK_l139a.md:29-38`) |
| The findings of l112a | ALREADY RECORDED (`att/ATTACK_l112a.md:29-38`) |
| The simpler form of the read's section 7 | ALREADY RECORDED as a remark (`read/ATTACK_l139a.md:146-153`), not in this package |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling files under `logs/`, the hosts, VM101 outside the worktree, SER8 archives, the private repository, project files not in the repository, `docs/drafts/` as a whole, the briefs of l104a, l112a, l118a and l139a, and the probe and output folders of the attack and the read (not among s824a's inputs).

## Request

- **Review class: BEFORE COMMIT.** The package changes how Chapter 13 counts draws and when it asks for a retrain (`chapter_13_orchestrator.py`, `chapter_13_triggers.py`, `chapter_13_diagnostics.py`).
- **Base commit:** `376c101c1728cafae594f141fea78eb6b6101ff0`. Every "the base" below means this commit. It holds part a (`496fa25`).
- **Built on `cbe9799`** by l118a (READY_l118a:21), read by l139a on `7569cf9` (`read/ATTACK_l139a.md:25`). **Refitted to the base by the Alpha lead (Claude), because M1 item 25 part b (`1b618e0`) landed in between and rewrote two places of `chapter_13_triggers.py` that this package wraps:** `_save_trigger_history` (now with an atomic way of its own) and the end of `request_approval` (now `_write_person_request`). In both, the package's `with storage(...)` stands around what main does there now; no other program line of the package differs from `pkg/package_l118a.diff`. In the new test file three lines name the settings file (`--policies`, `policies_path`), because since item 25 part b the orchestrator and the trigger manager look for `watcher_policies.json` beside the program and no longer in the working folder; `chapter_13_diagnostics.py:1337` still takes it from the working folder. What you review is `pkg/package_i20b_on_main.diff`. **This refit has been read by nobody else yet; please look at these two places too.**
- **Review clone:** `/home/michael/tfm_inbox/vm/lead_20261224/beta_copies/i20b-beta-r1-20261224` on VM101, made by `mk_i20b_beta_r1.sh --base <the base>` (`git clone --shared`). HEAD is the base, no remote, the package applied and not committed: `git status` shows four changed files and one new one.
- **Records in that clone:** `docs/drafts/m1_item20b_beta_r1_20261224/`, with `pkg/` (the package, the delta of the last round, READY), `att/` (l112a) and `read/` (l139a). Every record path below starts there.
- **Boundary:** write nothing except your review file. Run anything under a temporary directory. Synthetic data only; no dataset, draw or pool of the project.
- **Who did what:** built by Claude agents, the last two rounds l104a and l118a (READY_l118a:22). Attacked by l063a and l078a (named by the read, not among these records) and l112a on l104a, and read by l139a on l118a; none of them wrote any of it. This request is by s824a, which ran no test and no program of the repository. The refit is by the Alpha lead.

Nothing here measures hit rate. It makes one failed look at a file an error that stops or holds the cycle, in place of "no file".

## What it is

On main, Chapter 13 asks `os.path.exists` before it reads the draw flag, the prediction pool, the halt files and the cooldown state. One storage error there answers "no file": a draw can be counted twice, a hit saved as a miss, or a retrain forgotten so that a request comes too early. With the package, only a file that is truly absent is absent; any other failed look raises, names the file and says what a person does. A running daemon also keeps the retrain it knew, and takes a retrain that another program records.

Line places are in the tree of the base with the package.

- **The look.** `look_up` (`chapter_13_diagnostics.py:97-108`): `None` only on `FileNotFoundError` or `NotADirectoryError`; any other `OSError` raises with the file's name. `storage` (`:115-129`) wraps a block so that a storage error keeps its kind (so exit codes stay) and its message names the file and the repair.
- **The pool.** `load_predictions` (`chapter_13_diagnostics.py:185-210`, the look at `:203`): a pool that is there but cannot be read stops the run, "this draw is not counted". Other inputs read with a default still use `os.path.exists` (`:141`; READY limit 8).
- **The halts.** `_check_safety` (`chapter_13_orchestrator.py:273-292`): a failed look at either halt file raises (`:283`, `:288`); the daemon then waits for the next poll and says that a waiting draw is not counted if a newer one comes first (`:795-801`).
- **The draw flag.** `run_daemon` (`chapter_13_orchestrator.py:790-841`) notes the flag it counted (inode, time, size, `:807-813`, `:833-837`); a flag still in place after its cycle was saved is removed, not counted again. `_clear_new_draw_flag` (`:357-361`) raises when its look or the removal fails. `_advise_not_saved` (`:363-384`) says, after a cycle that did not save, whether the daemon tries the draw again or a person must run it. The error path (`:851-866`) says what to do with a counted flag still in place.
- **The cooldown.** `CooldownState` (`chapter_13_triggers.py:206-294`). `load` (`:227-241`): absent is "no cooldown"; a file that cannot be looked up or read stops the run before it grades. `newest` (`:257-281`): the file's state is taken only if it is whole (both fields, `:240`) and not older (`_order`, `:243-246`: first `last_retrain_at` as text, then `runs_since_retrain`, `:270`); otherwise the held values stay, one log line gives them (`:276-280`). `save` (`:283-294`) notes at once what its own failed save left (`_stamp`, `:249-255`); a damaged file counts as the daemon's own only while that note still matches (`:264-268`).
- **When it is read.** At the start of each cycle (`chapter_13_orchestrator.py:473-477`; an error stops the cycle before the grade, the flag stays) and once more just before the count is saved (`increment_run_counter`, `chapter_13_triggers.py:967-996`, the read at `:979`). If the last read finds another retrain (`:982`), the existing cooldown check is asked on it (`_check_cooldown`, `:556-587`), and while that cooldown runs the cycle writes no request (`chapter_13_orchestrator.py:593-597`). If the last read fails, the draw is counted once, the file is not written, and the log gives the values it should hold (`chapter_13_triggers.py:986-992`).
- **Tests.** `tests/test_chapter13_storage_errors.py` (1126 lines, new, 174 cases); `tests/test_chapter13_previous_result.py` changes one wait (READY_l118a:59: 60 s, ending as soon as the thing happens).

**It has no switch and acts from its landing on.** There is no option and no setting; the new behaviour is the only behaviour once it lands (`read/ATTACK_l139a.md:128`). READY_l118a:179: "At landing, restart any running Chapter 13 daemon."

**Ordinary runs without a storage error are unchanged,** by the read's runs (`read/ATTACK_l139a.md:125`, `:128`): against main 25 of 25 the same; 33 of 40, and the other 7 also differ when main is compared with itself; 7 of 7 daemon runs; "outputs, exit codes and messages are the same as on main". Two differences without any storage error are named there and in the READY: the stop line can come up to one poll later (`:128`), and the cooldown is read once more per cycle (READY_l118a:101). A third is the purpose of the change: when **another program** writes the cooldown file while the daemon runs, main ignores it and the package takes it (`read/ATTACK_l139a.md:73-90`; "Against main nothing got worse", `:90`). Q6 asks whether anything else differs.

## Files

Hashes and line counts on the base, before and after `git apply` of `pkg/package_i20b_on_main.diff` (the lead).

| File | +/- | Lines before | Lines after | sha256 before | sha256 after |
|---|---|---|---|---|---|
| `chapter_13_diagnostics.py` | 82/17 | 1749 | 1814 | `6d067a5d92af92f32ded80e77b7ebdc3aa2d2ddd253e03c4cc3d06746876340c` | `eb91952c5a289439ec2aaf94fa55cd79198f563917fa8e87d11a8686653f1214` |
| `chapter_13_orchestrator.py` | 106/18 | 1593 | 1681 | `0e66480f71cf574f862ff00881abfa89fb4f6cfc35d914c712cae8579c3d886d` | `c40f0fc33fd8b1b38d9e22295cd17098ca00bb13fe5a234c99b329ee6c735000` |
| `chapter_13_triggers.py` | 102/16 | 1187 | 1273 | `a4b7ae86fb02ff126afc709c2faafcffc1ac6fa19c131bdea88a548272ca3ee8` | `95d2c99957bc69d1a653cb633c25947cf5b33ea3c80a74ca0e8cce523550c01d` |
| `tests/test_chapter13_previous_result.py` | 2/1 | 660 | 661 | `e001fe2c4d57ea2f984a0e59ece59f6cf63d2253e95c72a9675bdb1e7f89e51e` | `e9a95abab3db144ad7da9cc0daf5a0b2ead28f2227a301410768299ce234d2ea` |
| `tests/test_chapter13_storage_errors.py` | 1127/0 | new | 1127 | new | `c30b597a2d0491f98dd9af91080e6119863518fb95b89f476ed33f9eb0a684d6` |

| Record | sha256 |
|---|---|
| `pkg/package_i20b_on_main.diff` (what you review; applies on the base) | `a768bbfa7cc5d4355192c78ad376ab05dcf4a61ea08b7797ce457ad694e9dc04` |
| `pkg/package_l118a.diff` (as built and attacked, before the refit) | `c71eb6712e934277912b25e49ff55ad2461c269edb3ec03f9b14e50591d0a100` |
| `pkg/delta_l118a.diff` (the last round alone, without the refit) | `e8f5b2555a6cf98cb865f99724e63be17a8f77ca09f4c2d354fa5937b18fd852` |
| `pkg/READY_l118a.md` | `e0128c14292a08c035ff75dfa80b0de5ba7760488f9178901401a0a745a1b584` |
| `att/ATTACK_l112a.md` | `d4566ce6b160e8e35465cbd340d9b6c8e1d47859ac3fc2ed15f35616add7eee6` |
| `read/ATTACK_l139a.md` | `a3b05b1bd6c158373ccf7795bf2bed4e2f0c429fa6d179a474c530e5b55bd9b2` |

READY_l118a:21 names `cbe9799` as its base. That is the commit it was built and proved on; the base of this request is the one above.

## The attacks

### l112a, on package l104a

- **Result line,** `att/ATTACK_l112a.md:1`: "BREAK 2, GAP 5, NIT 3; ... a trigger too early yes; good runs unchanged yes; new faults caught 22 of 24; READY FOR BETA: no".
- **What became of its findings** (the read checked each, `read/ATTACK_l139a.md:42-53`):

| # | Finding, in short | Now |
|---|---|---|
| B1 | a running daemon forgets the cooldown when its file is gone, `{}`, older, or one look wrongly says "not found" | fixed, 4 of 4 cases |
| B2 | after its own failed save the daemon takes another program's damage for its own | fixed, save the forged case of the read's N1 |
| G1 | the package did not apply after item 45 | fixed (READY_l118a:43) |
| G2 | the moment in which a retrain is lost | changed: under 0.05 ms from the end of the last read to the start of the save, also with an 81 MB file (READY limit 13) |
| G3 | each failed save drops a draw | fixed: 8 of 8 counted after 4 failed saves |
| G4 | P11 and P17 stay green | fixed, both caught |
| G5 | wording of limit 8 | fixed in the text |
| N1 | a test red on a busy machine | fixed: green beside six busy processes |
| N2 | with item 45's setting the log lacks one warning | not fixed, not claimed |
| N3 | line number of the row | changed again (the read's N5) |

### l139a, the last read, on package l118a

- **Result line,** `read/ATTACK_l139a.md:1`: "BREAK 0, GAP 3, NIT 5; a known retrain forgotten no; a trigger lost for good no; foreign damage written over no (yes only when inode, size and time are all the same, N1); good runs unchanged yes; lines not needed 0; new faults caught 31 of 32; READY FOR BETA: yes".
- What becomes of its gaps: the package you review holds none of these changes. **G1** is meant to be closed in this same package after your answer to Q2, because a clock that was ahead once would stop every later retrain, on main as well; tell us if you see it otherwise. **G2:** the two missing tests come with that same change. **G3** is stated as a limit unless your answer to Q3 says that one of the three forms should count.
- **One line each** (places in the tree with the package):

| # | Finding, in short | Place |
|---|---|---|
| G1 | a held retrain time that lies ahead (the clock was ahead once) makes the daemon refuse every later retrain and write its old values over each new record; a restart does not help, the file is already overwritten; said once per refused retrain | `chapter_13_triggers.py:270`, `:279-280`; READY limit 14 |
| G2 | two changes turn no test red: (a) the read at the start of the cycle not taken; (b) the check whether the last retrain differs dropped (then the log says "A retrain was recorded during this cycle" at every cooling draw) | `chapter_13_orchestrator.py:477`; `chapter_13_triggers.py:982` |
| G3 | a retrain entered by hand is ignored when only the count is set to 0 (W6), the date is `02/02/2026` (W5), or local time with `-08:00` (W12); W6 is in neither the limits nor the row | `chapter_13_triggers.py:246`, `:270`; READY limit 14 |
| N1 | the mark for "my own damage" can match a foreign file (cut in place with the old time put back, or a new file on the same inode with the old time); WATCHER replaces the file as a whole and cannot cause it | `chapter_13_triggers.py:249-255`, `:265` |
| N2 | limit 10's "only if the daemon ends": also after a run `--once` saves in between (7 of 8; late, not early) | READY limit 10 |
| N3 | `last_retrain_at` of `0`, `false`, `[]` or `{}` passes the check for a wrong kind | `chapter_13_triggers.py:246` |
| N4 | the line says "holds an older state" when the file's retrain is the newer in truth; both states are shown | `chapter_13_triggers.py:274` |
| N5 | row B224's line number (now `:546` at `7fae296`) | READY_l118a:181 |

**An alternative that was tried and is not in this package.** The read's section 7 (`read/ATTACK_l139a.md:146-153`): save the cooldown to `<file>.tmp` and `os.replace` it, as WATCHER's `record_cooldown` already does (`agents/watcher_loop.py:2295-2303`, `write_json_atomic`). The daemon's own failed save then never damages the file, so `cut_short`, `_stamp` and the branch for own damage go (21 lines in all), and with them N1. In the read's trial it gave the same results in its section 2 table and the count of G3; of its 22 orders only W21 differed; eight tests of the package went red, by reading because they plant their fault on the old file name or expect the cut file; it also puts a real file in the place of a link. The read calls it "a remark, not a condition". It was not taken into this package.

## Earlier Beta answers on this subject

| Review | Answer | This package |
|---|---|---|
| `X-M1-ITEM20_R1_BETA_REVIEW.md:38`, `:72-74` (Q1, LIVE) | one failed lookup of the previous file starts over; "Allow only genuine absence to start over. Propagate other lookup failures" | follows, for the draw flag, the pool, the halt files and the cooldown (`look_up`, `chapter_13_diagnostics.py:97-108`). Departs for inputs read with a default: `load_json_safe` still asks `os.path.exists` (`:141`; READY limit 8: policies, confidence map, survivors) |
| `X-M1-ITEM20_R1_BETA_REVIEW.md:39`, `:80` (Q2, grade ordering, NO OBJECTION) | both saving entries take the lock before generation | follows: unchanged; the new cooldown read stands before the lock (`chapter_13_orchestrator.py:473-477`), the last read after the evaluation (`:593`) |
| `X-M1-ITEM20_R1_BETA_REVIEW.md:88` (Q3) | "L11 should say that A is lost if B becomes latest before the next successful read" | follows: the same limit for a failed halt look, said in the log (`chapter_13_orchestrator.py:798-800`; READY limit 1) |
| `X-F2-POINTER-READ_R1_BETA_REVIEW.md:67` | "Use an explicit stat at each decision. Preserve genuine absence, including the existing dangling-link result" | follows: `look_up` takes a missing target of a link for absent (READY limit 5 states the cost for the cooldown at start) |
| `X-ITEM7-PLAN_R2_BETA_REVIEW.md:73` | "evaluate before increment, and suppress trigger evaluation during cooldown" | follows: evaluation (`chapter_13_orchestrator.py:589`) before the count (`:593`); a cooldown found by the last read replaces the evaluation (`:594-597`) |
| `X-M1-ITEM21_R1_BETA_REVIEW.md:96` | a hand record named `new_draw.flag` is accepted as a draw; reserve the name | not changed: the flag reader keeps its test (`chapter_13_orchestrator.py:337-355`); the daemon now looks the flag up first (`:807`) |
| `X-B109-LIMITS_R1_BETA_REVIEW.md:52` (Q6), `X-ONE-DATASET_R1_BETA_REVIEW.md:41`, `:62` (Q7, LIVE) | the Chapter 13 wrapper starts the cooldown after a run that was refused or failed | not touched: those lines (`chapter_13_triggers.py:882`, `:953` here) are outside the package. By reading only: such a recorded cooldown, written by a process other than the daemon, is now taken by a running daemon (`newest`, `:270`), where main ignores it |
| `X-ITEM6-PLAN_R1_BETA_REVIEW.md:53`, `X-ITEM6-PLAN_R3_BETA_REVIEW.md:55`, `X-WF-GATE-RETRAIN_R1_BETA_REVIEW.md:68`, `X-RIG-GPU-FAULT_R2_BETA_REVIEW.md:6`, `:148` | the cooldown named as part of a workspace, a disposition after Step 6, a separate requirement, or a search term | no answer on the subject |

No Beta review answers the cooldown state of a running daemon, a retrain recorded by another program, or the order of two cooldown states.

## Test results

No test was rerun for this request. What READY_l118a:127-146 and the read (`read/ATTACK_l139a.md:116-126`) say:

| File | Result |
|---|---|
| `tests/test_chapter13_storage_errors.py` | 174 of 174 (READY; the read, alone and under load); its 36 new cases on the package before this round: 27 red |
| `tests/test_chapter13_previous_result.py` | 89 of 89 (READY; the read, alone and under load) |
| `test_watcher_halt_persistence`, `test_watcher_trigger_approval`, `test_b160_step1_run_identity`, `test_u5_grading_output`, `attack_s388a` | 59, 88, 20, 42 and 10 passed (the read) |
| older suites run by the builder only | READY_l118a:136-146 |
| planted faults | 24 of 24 (READY); the read: 31 of its 32 in this round's lines (Q11 is G2 a) |
| sweeps | 263 storage calls, each failing once and twice in a row: both draws counted once 263 of 263, no early request (READY, the read, under load too) |

All of these are on `cbe9799` (READY) or `7569cf9` (the read). **On the base with the refitted package (the lead, 2026-12-24, 7:14 to 7:25 PM, one file at a time, 4 GB): `test_chapter13_storage_errors` 174 passed (172 before the three lines above), `test_chapter13_previous_result` 89, `test_watcher_trigger_approval` 232, `test_watcher_halt_persistence` 59.** The read and READY note that test processes ran side by side, against their brief (READY_l118a:153, `read/ATTACK_l139a.md:225`). **Not run** (READY_l118a section 7): `test_loop_entry_replay`, `test_loop_wiring`, `test_hash_fields_b7_b9_b10_b11`, five files forbidden in an earlier round, the files that start a pipeline program; and by the read, `read/ATTACK_l139a.md:220`. These are for the landing proof.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. One failed look.** Can a single failed look or read, at any of the places of "What it is", still count a draw twice, lose a draw, or store a hit as a miss, beyond READY limits 1 to 6 (READY_l118a:163-168)? Places: `chapter_13_diagnostics.py:97-108`, `:141`, `:203`; `chapter_13_orchestrator.py:283`, `:288`, `:357-361`, `:807-841`; `chapter_13_triggers.py:979`, `:986-992`.

**Q2. "The newer state wins" when the clock was ahead once (the read's G1).** The order compares `last_retrain_at` as text, then the count (`chapter_13_triggers.py:243-246`, `:270`). A held time that lies ahead wins over every later real retrain; the held values are saved over the new record (`:279-280`, `:993`), and a restart then reads the overwritten file. Is this order right for a running daemon?

**Q3. A retrain entered by hand (the read's G3).** Only the count set to 0 (W6), a date written `02/02/2026` (W5), or local time with `-08:00` (W12) is not taken while the daemon runs (`chapter_13_triggers.py:246`, `:270`); the package before this round took all three, main takes none. Should any of the three count?

**Q4. No request in a cycle in which another retrain was recorded.** When the last read finds a retrain that differs from the one held (`chapter_13_triggers.py:982`), `_check_cooldown` (`:556-587`) is asked on it, and while it runs the cycle writes no request (`chapter_13_orchestrator.py:593-597`). The read calls this the existing cooldown asked once more (`read/ATTACK_l139a.md:100`). Is it that, or a new rule?

**Q5. The seventy lines.** This round adds a net 69 lines to `chapter_13_triggers.py` and removes 2 from `chapter_13_orchestrator.py` (READY_l118a:29; the read counted 1141 to 1210 and 1677 to 1675, `read/ATTACK_l139a.md:134`). Do they hold anything not needed for l112a's two breaks (`chapter_13_triggers.py:206-294`, `:967-996`; `chapter_13_orchestrator.py:473-477`, `:593-597`), and should the simpler form of the read's section 7 take the place of `cut_short`, `_stamp` and the own-damage branch (`chapter_13_triggers.py:215`, `:249-255`, `:264-268`, `:289-292`)?

**Q6. A run without a storage error.** Does anything differ from main in output, answers, files, log or timing when no storage error occurs, beyond the three differences named under "What it is" (the stop line up to one poll later; one more cooldown read per cycle, `chapter_13_orchestrator.py:473-477`; another program's cooldown write taken, `chapter_13_triggers.py:270`)? READY limit 8 (the approver setting read twice) and the log line of `:276-280` are among the places to look.

READY_l118a sections 5 and 7 hold the builder's limits and what the landing proof owes; they stand in the record and are not asked again here.

## Not asked

The landing proof (READY_l118a section 7), the restart of a running daemon at landing (READY_l118a:179), the text of row B224, the earlier rounds' hunks that the read did not change (`read/ATTACK_l139a.md:216`), and hit rate. Your review is independent and not binding; the owner decides.
